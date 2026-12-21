// Bind the fused TT-Train LayerNorm without moving PyTorch's autograd graph.
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include "metal/ops/layernorm_bw/layernorm_bw.hpp"
#include "metal/ops/layernorm_bw/device/layernorm_bw_device_operation.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"
#include "metal/ops/layernorm_fw/layernorm_fw.hpp"
#include "ops/linear_op.hpp"
#include "ttnn/operations/reduction/generic/device/reduce_op.hpp"
#include "ttnn/operations/reduction/generic/device/reduce_op_device_operation.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"
#include "ttnn/operations/data_movement/concat/device/concat_tiled_unaligned_program_factory.hpp"

#ifdef BLINKMIMIC_SEGMENTED_HISTORY
#include <nanobind/stl/variant.h>
#include "ttnn/operations/generic/device/generic_program_spec_device_operation.hpp"
#include "ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_2d_program_factory.hpp"

namespace {
ttnn::Tensor actor_history_projection(
    const std::vector<ttnn::Tensor>& fields,
    const ttnn::Tensor& tape,
    const ttnn::Tensor& weight,
    const ttnn::Tensor& bias,
    const ttnn::Tensor& output,
    const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig& schedule,
    const ttnn::DeviceComputeKernelConfig& compute) {
    namespace metal = tt::tt_metal;
    TT_FATAL(fields.size() == 12, "Actor history projection needs the latent, ten observations, and their tail");
    ttnn::prim::MatmulParams params{
        .program_config = schedule,
        .bcast_batch = false,
        .output_mem_config = output.memory_config(),
        .output_dtype = output.dtype(),
        .compute_kernel_config = compute,
        .transpose_b = true,
    };
    const ttnn::prim::MatmulInputs inputs{
        .input_tensors = {tape, weight},
        .optional_input_tensors = {bias},
        .optional_output_tensors = {output},
    };
    std::vector<ttnn::Tensor> outputs{output};
    auto program = ttnn::prim::MatmulMultiCoreReuseMcast2DProgramFactory::create_program_artifacts(
        params, inputs, outputs);
    auto sender = std::find_if(program.spec.kernels.begin(), program.spec.kernels.end(), [](const auto& kernel) {
        return kernel.unique_id == metal::KernelSpecName{"in0_sender"};
    });
    TT_FATAL(sender != program.spec.kernels.end(), "Actor history needs an interleaved 2D multicast sender");
    sender->compiler_options.defines.emplace("BLINKMIMIC_SEGMENTED_HISTORY", "1");
    for (size_t i = 0; i < fields.size(); ++i) {
        const auto name = i == 0 ? std::string{"latent"}
                        : i == 11 ? std::string{"history_tail"}
                                  : "history" + std::to_string(i - 1);
        const auto id = metal::TensorParamName{name};
        const auto& field = fields[i];
        program.spec.tensor_parameters.push_back({.unique_id = id, .spec = field.mesh_tensor().tensor_spec()});
        sender->tensor_bindings.push_back({.tensor_parameter_name = id, .accessor_name = name});
        program.run_params.tensor_args.insert({id, field.mesh_tensor()});
    }

    const auto receiver_name = std::string_view{"reader_bmm_tile_layout_in0_receiver_metal2.cpp"};
    for (auto& kernel : program.spec.kernels) {
        const auto* source = std::get_if<std::filesystem::path>(&kernel.source);
        if (source == nullptr || !source->native().ends_with(receiver_name)) {
            continue;
        }
        kernel.compiler_options.defines.emplace("BLINKMIMIC_SEGMENTED_HISTORY", "1");
        kernel.tensor_bindings.push_back({
            .tensor_parameter_name = metal::TensorParamName{"in0"}, .accessor_name = "history_tape",
        });
    }

    auto arguments = fields;
    arguments.insert(arguments.end(), {tape, weight, bias, output});
    return ttnn::prim::generic_op(arguments, program.spec, program.run_params);
}
}  // namespace
#endif

#ifdef BLINKMIMIC_TTML_GRADIENT_BATCH
namespace ttml::autograd {
void backward_with_gradient_batches(
    Tensor& tensor,
    const std::function<std::vector<ttnn::Tensor>(const std::vector<std::vector<ttnn::Tensor>>&)>& add);
}
#endif

namespace nb = nanobind;

NB_MODULE(_blinkmimic_norm, module) {
#ifdef BLINKMIMIC_SEGMENTED_HISTORY
    module.def("actor_history_projection", &actor_history_projection);
#endif
#ifdef BLINKMIMIC_TTML_GRADIENT_BATCH
    module.def("backward_with_gradient_batches", &ttml::autograd::backward_with_gradient_batches);
#endif
    module.def("linear_backward", &ttml::ops::ttnn_linear_backward);
    module.def("width_concat_descriptor", [](const std::vector<ttnn::Tensor>& inputs, ttnn::Tensor output)
            -> std::optional<tt::tt_metal::ProgramDescriptor> {
        const auto& memory = output.memory_config();
        if (!ttnn::prim::can_use_tiled_unaligned_concat(inputs, 3, 1, memory, true)) {
            return std::nullopt;
        }
        return ttnn::prim::ConcatTiledUnalignedProgramFactory::create_descriptor(
            {.dim = 3, .groups = 1, .output_mem_config = memory, .sub_core_grids = std::nullopt},
            {.input_tensors = inputs}, output);
    });
    module.def("finish_bias_partials", [](const ttnn::Tensor& partials, uint32_t width) {
        const auto config = ttnn::init_device_compute_kernel_config(
            partials.device()->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi4,
            /*default_approx_mode=*/false, /*default_fp32_acc=*/true);
        auto result = ttnn::prim::reduce(
            partials, tt::tt_metal::ReduceOpMath::SUM, tt::tt_metal::ReduceOpDim::H, 1.0f,
            partials.memory_config(), ttnn::DataType::FLOAT32, config, std::nullopt,
            /*negate=*/false, /*post_mul_scaler=*/1.0f, ttnn::prim::ScalerMode::None,
            /*row_major_w_dense_path=*/false, /*row_major_h_dense_path=*/true, /*use_sfpu_reduce=*/true);
        return ttnn::experimental::view(result, ttnn::Shape({1, 1, 1, width}), result.padded_shape());
    });
    module.def("column_view", [](const ttnn::Tensor& value, uint32_t width) {
        const auto& shape = value.logical_shape();
        return ttnn::experimental::view(
            value, ttnn::Shape({shape[0], shape[1], shape[2], width}), value.padded_shape());
    });
    module.def("bias_adjoint", [](const ttnn::Tensor& gradient) {
        return ttnn::operations::reduction::generic::detail::reduce(
            gradient,
            tt::tt_metal::ReduceOpMath::SUM,
            tt::tt_metal::ReduceOpDim::H,
            1.0f,
            gradient.memory_config(),
            ttnn::DataType::FLOAT32);
    });
    module.def("forward", [](const ttnn::Tensor& input, const ttnn::Tensor& weight,
                              const ttnn::Tensor& bias, float epsilon) {
        return ttml::metal::layernorm_fw(input, weight, bias, epsilon, true);
    });
    module.def("backward_into", [](const ttnn::Tensor& input, const ttnn::Tensor& weight,
                                    const ttnn::Tensor& mean, const ttnn::Tensor& rstd,
                                    const ttnn::Tensor& gradient, const ttnn::Tensor& destination,
                                    bool needs_weight, bool needs_bias) {
        auto result = ttnn::prim::ttml_layernorm_bw(
            input, weight, mean, rstd, gradient,
            {.grad_input = true, .grad_gamma = needs_weight}, destination);
        return std::vector<std::optional<ttnn::Tensor>>{
            result[0],
            needs_weight ? std::make_optional(ttml::ttnn_fixed::sum_over_leading_dims(result[1].value())) : std::nullopt,
            needs_bias ? std::make_optional(ttml::ttnn_fixed::sum_over_leading_dims(gradient)) : std::nullopt,
        };
    });
    module.def("backward", [](const ttnn::Tensor& input, const ttnn::Tensor& weight,
                               const ttnn::Tensor& mean, const ttnn::Tensor& rstd,
                               const ttnn::Tensor& gradient, bool needs_weight, bool needs_bias) {
        return ttml::metal::layernorm_bw(
            input, weight, mean, rstd, gradient,
            {.input = true, .gamma = needs_weight, .beta = needs_bias});
    });
}

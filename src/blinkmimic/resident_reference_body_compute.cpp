#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/transpose.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t in = 0, out = 16;
    const uint32_t tiles = get_arg_val<uint32_t>(0) * 32;
    compute_kernel_hw_startup(in, out);
    transpose_init(in);
    DataflowBuffer input(in), output(out);
    for (uint32_t i = 0; i < tiles; ++i) {
        input.wait_front(1);
        output.reserve_back(1);
        tile_regs_acquire();
        transpose_tile(in, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        tile_regs_release();
        output.push_back(1);
        input.pop_front(1);
    }
}

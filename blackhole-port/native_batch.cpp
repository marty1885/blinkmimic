#include <cstddef>
#include <cstdint>
#include <mujoco/mujoco.h>

extern "C" void blinkmimic_step_batch(
    const mjModel* const* models, mjData* const* worlds, const float* targets,
    const std::uint8_t* active, int begin, int end, int substeps) {
    for (int world = begin; world < end; ++world) {
        if (active && !active[world]) {
            continue;
        }
        const mjModel* model = models[world];
        mjData* data = worlds[world];
        const float* target = targets + std::size_t(world) * model->nu;
        for (int joint = 0; joint < model->nu; ++joint) {
            data->ctrl[joint] = target[joint];
        }
        for (int substep = 0; substep < substeps; ++substep) {
            mj_step(model, data);
        }
    }
}

extern "C" void blinkmimic_read_batch(
    const mjModel* model, mjData* const* worlds, int count, float* positions, float* velocities) {
    for (int world = 0; world < count; ++world) {
        const mjData* data = worlds[world];
        for (int component = 0; component < model->nq; ++component) {
            *positions++ = data->qpos[component];
        }
        for (int component = 0; component < model->nv; ++component) {
            *velocities++ = data->qvel[component];
        }
    }
}

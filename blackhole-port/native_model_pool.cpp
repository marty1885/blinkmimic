#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include <mujoco/mujoco.h>
#include <mujoco/mjxmacro.h>

namespace {

struct ModelPool {
    const mjModel* model_template;
    int fd = -1;
    std::vector<std::unique_ptr<mjModel>> models;

    ~ModelPool() {
        for (const auto& model : models) {
            munmap(model->buffer, model->nbuffer);
        }
        if (fd >= 0) {
            close(fd);
        }
    }
};

}  // namespace

extern "C" void* blinkmimic_create_model_pool(const mjModel* model, int count) {
    if (model->nplugin || model->nbuffer <= 0 || count < 1) {
        return nullptr;
    }
    try {
        auto pool = std::make_unique<ModelPool>();
        pool->model_template = model;
        pool->models.reserve(count);
        pool->fd = memfd_create("blinkmimic-mujoco-model", MFD_CLOEXEC);
        if (pool->fd < 0 || ftruncate(pool->fd, model->nbuffer) != 0) {
            return nullptr;
        }
        void* shared = mmap(nullptr, model->nbuffer, PROT_READ | PROT_WRITE, MAP_SHARED, pool->fd, 0);
        if (shared == MAP_FAILED) {
            return nullptr;
        }
        std::memcpy(shared, model->buffer, model->nbuffer);
        munmap(shared, model->nbuffer);
        return pool.release();
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

extern "C" void blinkmimic_destroy_model_pool(void* ptr) {
    delete static_cast<ModelPool*>(ptr);
}

extern "C" const mjModel* blinkmimic_model_pool_add(
    void* ptr, mjData* data, int body, double friction, double x, double y, double z) {
    auto& pool = *static_cast<ModelPool*>(ptr);
    if (pool.models.size() == pool.models.capacity()) {
        return nullptr;
    }
    const auto* source = pool.model_template;
    auto model = std::unique_ptr<mjModel>(new (std::nothrow) mjModel(*source));
    if (!model) {
        return nullptr;
    }
    void* mapping = mmap(nullptr, source->nbuffer, PROT_READ | PROT_WRITE, MAP_PRIVATE, pool.fd, 0);
    if (mapping == MAP_FAILED) {
        return nullptr;
    }
    auto* buffer = static_cast<std::byte*>(mapping);
    const auto base = reinterpret_cast<std::uintptr_t>(source->buffer);
    model->buffer = buffer;
    // MuJoCo puts the model arrays in a single aligned buffer. Rebase all the
    // pointers using the schema from the installed MuJoCo headers.
#define X(type, name, rows, cols)                                                    \
    if (source->name) {                                                             \
        auto offset = reinterpret_cast<std::uintptr_t>(source->name) - base;        \
        if (offset > static_cast<std::size_t>(source->nbuffer)) {                   \
            munmap(buffer, source->nbuffer);                                        \
            return nullptr;                                                         \
        }                                                                           \
        model->name = reinterpret_cast<type*>(buffer + offset);                     \
    }
    MJMODEL_POINTERS
#undef X
    for (int geom = 0; geom < model->ngeom; ++geom) {
        if (model->geom_bodyid[geom] != 0) {
            model->geom_friction[3 * geom] = friction;
        }
    }
    model->body_ipos[3 * body] += x;
    model->body_ipos[3 * body + 1] += y;
    model->body_ipos[3 * body + 2] += z;
    mj_setConst(model.get(), data);
    const auto* result = model.get();
    pool.models.push_back(std::move(model));
    return result;
}

extern "C" void blinkmimic_reset_models(
    const mjModel* const* models, mjData* const* worlds, const std::int64_t* ids, int count,
    const float* positions, const float* velocities, const float* targets) {
    for (int i = 0; i < count; ++i) {
        const auto* model = models[ids[i]];
        auto* data = worlds[ids[i]];
        mj_resetData(model, data);
        std::copy_n(positions + std::size_t(i) * model->nq, model->nq, data->qpos);
        std::copy_n(velocities + std::size_t(i) * model->nv, model->nv, data->qvel);
        std::copy_n(targets + std::size_t(i) * model->nu, model->nu, data->ctrl);
        mj_forward(model, data);
    }
}

extern "C" void blinkmimic_forward_models(const mjModel* const* models, mjData* const* worlds, int count) {
    for (int i = 0; i < count; ++i) {
        mj_forward(models[i], worlds[i]);
    }
}

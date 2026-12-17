// Persistent history only. Each execution binds these buffers to its own Gpu::Seq.
#pragma once

#include "backend/backend.h"

namespace tfi::detail {

struct GpuKV {
    std::shared_ptr<Gpu> gpu;
    struct Layer {
        std::unique_ptr<Gpu::Buffer> k, v;
    };
    std::vector<Layer> layers;
    std::vector<int64_t> starts;  // one region per sequence, followed by the end
    bool half = false;
    int64_t positions() const { return starts.back(); }
    int64_t base(int64_t r) const { return starts.at(r); }
    int64_t room(int64_t r) const { return base(r + 1) - base(r); }
};

}  // namespace tfi::detail

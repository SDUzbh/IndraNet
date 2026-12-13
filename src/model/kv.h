// Device storage for KVCache and KVBatch. A Seq owns the slot namespace, including the
// workspace used by gpu_lowering.cpp. Even a read-only suffix needs exclusive access.
#pragma once

#include "backend/backend.h"

namespace tfi::detail {

struct GpuKV {
    std::shared_ptr<Gpu> gpu;
    std::unique_ptr<Gpu::Seq> seq;
    std::vector<int64_t> starts;  // one region per sequence, followed by the end
    bool half = false;
    int64_t positions() const { return starts.back(); }
    int64_t base(int64_t r) const { return starts.at(r); }
    int64_t room(int64_t r) const { return base(r + 1) - base(r); }
    // Four slots per layer. The other two are inputs to the fused attention program.
    static constexpr int kSlot0 = 256;
    static int keys(int64_t layer) { return kSlot0 + 4 * static_cast<int>(layer); }
    static int values(int64_t layer) { return keys(layer) + 1; }
};

}  // namespace tfi::detail

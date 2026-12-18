// The GPU caches weights by address. Copies share the same immutable weights and lazy GPU.
#pragma once

#include <mutex>

#include "backend/backend.h"
#include "tfi/sparse.h"

namespace tfi {

struct SparseModel::Impl {
    Weight encoder, encoder_bias;
    Weight decoder;  // one contiguous row per feature for both dense and sparse decoding
    Tensor decoder_bias;
    std::mutex mutex;
    bool checked = false;
    std::unique_ptr<detail::Gpu> gpu;  // destroyed before the weights

    detail::Gpu* place(const Weight& w, int64_t count);
    Tensor encode(const Tensor& x, int64_t k, bool reconstruct);
};

}  // namespace tfi

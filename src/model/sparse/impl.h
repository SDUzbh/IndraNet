// The GPU caches weights by address. Copies share the same immutable weights and lazy GPU.
#pragma once

#include "model/affine.h"
#include "tfi/sparse.h"

namespace tfi {

struct SparseModel::Impl {
    Weight encoder, encoder_bias;
    Weight decoder;  // one contiguous row per feature for both dense and sparse decoding
    Tensor decoder_bias;
    detail::AffineDevice device;

    Tensor encode(const Tensor& x, int64_t k, bool reconstruct);
};

}  // namespace tfi

// Inference for a top-k sparse autoencoder (SAE) or transcoder on rows from named hooks.
#pragma once

#include <string>

#include "tfi/tensor.h"

namespace tfi {

class SparseModel {
  public:
    // A safetensors file with a version 1 "sparse" metadata object. F16 matrices expand to F32 on load.
    static SparseModel load(const std::string& path);

    const std::string& kind() const { return kind_; }
    const std::string& input_hook() const { return input_hook_; }
    const std::string& output_hook() const { return output_hook_; }
    int64_t d_in() const { return encoder_.shape[1]; }
    int64_t d_out() const { return decoder_.shape[1]; }
    int64_t width() const { return encoder_.shape[0]; }
    int64_t k() const { return k_; }

    // (rows, d_in) -> (rows, width). Keep up to k positive activations, breaking ties by lower feature index.
    Tensor encode(const Tensor& x) const;
    // (rows, width) -> (rows, d_out). Accepts edited features, including negative values.
    Tensor decode(const Tensor& z) const;
    // decode(encode(x)), accumulating only active features.
    Tensor reconstruct(const Tensor& x) const;
    // Add this (d_out,) vector at output_hook to change one feature by amount, preserving the residual error.
    Tensor feature_delta(int64_t index, float amount) const;

  private:
    SparseModel() = default;

    std::string kind_, input_hook_, output_hook_;
    int64_t k_ = 0;
    Tensor encoder_, encoder_bias_;
    Tensor decoder_, decoder_bias_;  // decoder transposed on load: one contiguous row per feature
};

}  // namespace tfi

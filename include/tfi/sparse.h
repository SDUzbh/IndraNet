// Inference for a top-k sparse autoencoder (SAE) or transcoder on rows from named hooks.
#pragma once

#include <memory>
#include <string>

#include "tfi/numerics.h"
#include "tfi/weight.h"

namespace tfi {

class SparseModel {
  public:
    // A safetensors file with a version 1 "sparse" metadata object. As with transformer weights,
    // fp16 keeps each matrix in half precision if all its values fit. Biases stay float32.
    static SparseModel load(const std::string& path, WeightFormat format = WeightFormat::fp32);

    const std::string& kind() const { return kind_; }
    const std::string& input_hook() const { return input_hook_; }
    const std::string& output_hook() const { return output_hook_; }
    int64_t d_in() const;
    int64_t d_out() const;
    int64_t width() const;
    int64_t k() const { return k_; }
    WeightFormat weight_format() const { return format_; }
    int64_t weight_bytes() const;  // actual storage of the two matrices and biases
    HalfCounts half_counts() const;  // GPU fp16 runs and fallbacks, shared by copies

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
    WeightFormat format_ = WeightFormat::fp32;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace tfi

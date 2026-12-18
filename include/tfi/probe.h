// Affine readouts of activation rows at a named transformer hook.
#pragma once

#include <memory>
#include <string>

#include "tfi/numerics.h"
#include "tfi/weight.h"

namespace tfi {

class ProbeModel {
  public:
    // Probe v1. In fp16 mode an out-of-range matrix stays float32. Biases are always float32.
    static ProbeModel load(const std::string& path, WeightFormat format = WeightFormat::fp32);

    const std::string& kind() const { return kind_; }  // linear, centroid or regression
    const std::string& input_hook() const { return input_hook_; }
    int64_t d_in() const;
    int64_t d_out() const;
    WeightFormat weight_format() const { return format_; }
    int64_t weight_bytes() const;
    HalfCounts half_counts() const;

    // (rows, d_in) -> (rows, d_out). Raw class scores or regression values.
    Tensor predict(const Tensor& x) const;

  private:
    ProbeModel() = default;
    std::string kind_, input_hook_;
    WeightFormat format_ = WeightFormat::fp32;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace tfi

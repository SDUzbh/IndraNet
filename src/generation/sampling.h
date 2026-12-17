// Shared stopping policy and the sampler's arithmetic, exposed for tests. Internal.
#pragma once

#include <set>
#include <span>

#include "tfi/generate.h"

namespace tfi::detail {

// A matching token is delivered before decoding stops.
class StopRules {
  public:
    StopRules(const TransformerModel& m, const GenerateOptions& options);
    bool contains(int64_t token) const { return tokens_.contains(token); }
    bool done(int64_t token, int64_t emitted) const { return contains(token) || emitted >= limit_; }

  private:
    std::set<int64_t> tokens_;
    int64_t limit_;
};

// The sampler's weights (Sampler, sampling.cpp): w[i] = exp((logits[i] - top) * scale) in float, for logits
// at most `top`; 0 where that exponent is below -87 (exp under fp32's smallest normal), and for NaN and
// -inf. The same bits on every platform: exp_weight's operations, four at a time on ARM.
float exp_weight(float x);  // exp(x) for x <= 0, 0 below -87 and for NaN
void exp_weights(std::span<const float> logits, float top, float scale, std::span<float> w);

}  // namespace tfi::detail

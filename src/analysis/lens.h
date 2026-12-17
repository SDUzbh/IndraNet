// What the logit lens and the Jacobian lens share. Internal.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "tfi/analysis.h"

namespace tfi::detail {

// Fill one residual row per label, including any transport by a fitted lens.
std::vector<LensEntry> decode_stages(const TransformerModel& m, const std::vector<std::string>& labels,
                                     const std::function<void(int64_t, float*)>& fill, int64_t target, int64_t k);

}  // namespace tfi::detail

// What the logit lens and the Jacobian lens share. Internal.
#pragma once

#include <string>
#include <vector>

#include "tfi/analysis.h"

namespace tfi::detail {

// Each row of `stack` (stages, d_model) decoded with the final norm and the unembedding: one entry per label.
std::vector<LensEntry> decode_stages(const TransformerModel& m, const std::vector<std::string>& labels,
                                     const Tensor& stack, int64_t target, int64_t k);

}  // namespace tfi::detail

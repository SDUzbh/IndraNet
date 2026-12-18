// Model readouts on residuals and directions supplied by analyses. Internal.
#pragma once

#include <cstdint>
#include <functional>
#include <span>

#include "tfi/transformer.h"

namespace tfi::detail {

// A group is one prompt's stages or one stage's positions. block preserves the original
// CPU multiply shape (zero means the whole group), independent of the workspace limit.
struct VocabularyRows {
    int64_t groups, rows;
    int64_t block = 0;
    bool serial = false;  // keep individual lens and generation trace readouts on the CPU
    bool independent = false;  // fill for the next chunk may run concurrently with done for this one
};

// Fill one d_model row at a time. Independent done callbacks can run in parallel.
void run_vocabulary(const TransformerModel& m, VocabularyRows layout,
                    const std::function<void(int64_t, float*)>& fill,
                    const std::function<void(int64_t, std::span<float>)>& done);

// Fill each (rows, d_model) batch with prepare(first, x), then call done(layer, x, x W_layer)
// in order. A null model weight gives an empty span. Results are borrowed until done returns.
void run_layer_projections(const TransformerModel& m, int64_t rows, std::span<const Weight* const> weights,
                           const std::function<void(int64_t, Tensor&)>& prepare,
                           const std::function<void(int64_t, const Tensor&, std::span<const float>)>& done);
// x W with a caller-owned matrix that need only live until this call returns.
Tensor project_external(const TransformerModel& m, const Tensor& x, const Weight& w);

}  // namespace tfi::detail

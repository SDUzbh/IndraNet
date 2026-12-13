// One planner batch, one prompt or one decoding step. Internal to the model layer.
#pragma once

#include <span>
#include <vector>

#include "model/ops.h"
#include "tfi/model.h"

namespace tfi::detail {

// Borrow tokens or residual rows until the pass returns, or supply the residual in own.
// A planner can assign a different starting block to each segment. Its hooks see local rows.
struct Segment {
    int64_t start = 0, len = 0;
    const float* input = nullptr;
    Tensor own{};
    const Tokens* tokens = nullptr;
    Hooks hooks{};
    int64_t layer = 0;
    ActivationCache* captured = nullptr;
    const std::vector<int64_t>* capture_rows = nullptr;  // local, null for all
};

enum class Output { last_logits, final_rows, none };

// The request owns the layout for the duration of the call, including asynchronous capture delivery.
// Preparation is also used by the gradient batches, which run their own mathematical program.
struct Forward {
    const Model& m;
    std::span<Segment> segments;
    Output output;
    RowBatch rows{};
    NameFilter capture{};

    void layout();
    Tensor input(const Hooks* hooks) const;
    Tensor run();

    // Compatibility entry for a caller that already has stacked residuals and a layout.
    static Tensor blocks(const Model& m, int64_t layer, Tensor x, const RowBatch& rows, const Hooks* hooks,
                         Output output);
};

}  // namespace tfi::detail

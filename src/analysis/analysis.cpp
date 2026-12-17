#include "tfi/analysis.h"

#include <format>
#include <memory>
#include <set>
#include <stdexcept>

#include "analysis/common.h"
#include "tfi/batch.h"

namespace tfi {

float logit_metric(const Tensor& logits, int64_t pos, int64_t target, int64_t other) {
    const int64_t V = logits.shape[1];
    const float* l = logits.ptr() + pos * V;
    return other >= 0 ? l[target] - l[other] : log_softmax_at(logits.row_view(pos), target);
}

float next_token_loss(const Tensor& logits, const Tokens& tokens) {
    const int64_t T = std::ssize(tokens);
    if (T < 2) throw std::invalid_argument("loss needs at least two tokens");
    double s = 0;
    for (int64_t t = 0; t + 1 < T; ++t) s -= log_softmax_at(logits.row_view(t), tokens[t + 1]);
    return static_cast<float>(s / (T - 1));
}

namespace detail {

// Value i of a per-prompt list given as none (`fill`), one value for all, or one per prompt.
int64_t per_prompt(const std::vector<int64_t>& v, size_t i, size_t n, int64_t fill, const char* what) {
    if (v.empty()) return fill;
    if (v.size() == 1) return v[0];
    if (v.size() != n) throw std::invalid_argument(std::format("{}: {} values for {} prompts", what, v.size(), n));
    return v[i];
}

// The activations at hook points `points`, at each prompt's position pos[i] (one row each), the prompts stacked.
std::vector<ActivationCache> rows_at(const TransformerModel& m, const std::vector<Tokens>& prompts,
                                     const std::vector<int64_t>& pos, const std::vector<std::string>& points,
                                     const char* what) {
    const size_t n = prompts.size();
    BatchOptions o;
    o.logits = BatchRows::none;
    o.capture_rows = BatchRows::positions;
    for (size_t i = 0; i < n; ++i) {
        const int64_t p = per_prompt(pos, i, n, -1, what), T = std::ssize(prompts[i]);
        check_pos(prompts[i], p < 0 ? p + T : p);
        o.positions.push_back({p});
    }
    auto wanted = std::make_shared<std::set<std::string>>(points.begin(), points.end());
    o.capture = [wanted](const std::string& name) { return wanted->contains(name); };
    return run_batch(m, prompts, o).activations;
}

}  // namespace detail

}  // namespace tfi

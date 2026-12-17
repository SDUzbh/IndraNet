#include "tfi/analysis.h"

#include <algorithm>
#include <set>
#include <span>
#include <stdexcept>

#include "analysis/common.h"
#include "model/transformer/jobs.h"

namespace tfi {

using detail::JobKind;
using detail::kNaN;
using detail::lp;
using detail::only;
using detail::same_floats;

// --- ablation -----------------------------------------------------------------------------

// The executor stacks reference sequences into batches, running independent batches in parallel.
// The batches depend only on the references, and the sums run in reference order, so the means are
// the same for any thread count.
HeadMeans head_means(const TransformerModel& m, const std::vector<Tokens>& reference, int64_t T) {
    if (reference.empty()) throw std::invalid_argument("mean ablation needs at least one reference sequence");
    const int64_t L = m.cfg().n_layers, R = std::ssize(reference);
    const bool per_position = std::ranges::all_of(reference, [T](const Tokens& r) { return std::ssize(r) == T; });
    HeadMeans means;
    std::vector<double> counts(L, 0.0);
    for (int64_t i = 0; i < L; ++i)
        means.layers.emplace_back(Shape{per_position ? T : 1, m.layer_cfg(i).n_heads, m.layer_cfg(i).head_dim()});
    std::vector<int64_t> all(R);
    for (int64_t n = 0; n < R; ++n) all[n] = n;
    detail::Job job{.kind = JobKind::ablation,
                    .items = {all},
                    .rows = [&](int64_t, int64_t n) { return std::ssize(reference[n]); }};
    job.pass = [&](int64_t, int64_t n) {  // reference n
        return detail::Segment{.start = 0, .len = std::ssize(reference[n]), .tokens = &reference[n]};
    };
    job.output = detail::Output::none;
    for (int64_t i = 0; i < L; ++i) job.captures.insert(lp(i) + "attn.hook_z");
    std::vector<std::vector<Tensor>> zs(R, std::vector<Tensor>(L));  // reference n, layer i: (len, H, D)
    detail::run_job(m, job, [&](detail::JobBatch& b, const Tensor&) {
        for (int64_t s = 0; s < b.size(); ++s)
            for (int64_t i = 0; i < L; ++i) zs[b.item(s)][i] = std::move(b.captured(s).at(lp(i) + "attn.hook_z"));
    });
    for (int64_t n = 0; n < R; ++n) {  // reduce in reference order: deterministic sums
        for (int64_t i = 0; i < L; ++i) {
            const Tensor& z = zs[n][i];
            Tensor& acc = means.layers[i];
            const int64_t row = acc.numel() / acc.shape[0];
            for (int64_t t = 0; t < z.shape[0]; ++t) {
                float* dst = acc.ptr() + (per_position ? t : 0) * row;
                for (int64_t j = 0; j < row; ++j) dst[j] += z.data[t * row + j];
            }
            counts[i] += per_position ? 1.0 : static_cast<double>(z.shape[0]);
        }
    }
    for (int64_t i = 0; i < L; ++i)
        for (float& v : means.layers[i].data) v = static_cast<float>(v / counts[i]);
    return means;
}

Hooks ablate_head(const TransformerModel& m, int64_t layer, int64_t head, Ablation mode, const HeadMeans* means) {
    if (layer < 0 || layer >= m.cfg().n_layers) throw std::out_of_range("layer index out of range");
    const int64_t Hl = m.layer_cfg(layer).n_heads, D = m.layer_cfg(layer).head_dim();
    if (head < 0 || head >= Hl) throw std::out_of_range("head index out of range");
    const Tensor* mean = nullptr;
    if (mode == Ablation::Mean) {
        if (!means || std::ssize(means->layers) != m.cfg().n_layers)
            throw std::invalid_argument("mean ablation needs reference means (see head_means)");
        mean = &means->layers[layer];
    }
    // An intervention, so that a pass on the GPU makes it there. Per-position means fit inputs of their length only.
    std::vector<float> values;  // zeros: none
    if (mean) {
        const int64_t rows = mean->shape[0];
        for (int64_t t = 0; t < rows; ++t)
            values.insert(values.end(), mean->ptr() + (t * Hl + head) * D, mean->ptr() + (t * Hl + head + 1) * D);
    }
    Hooks hooks;
    hooks.add_intervention(lp(layer) + "attn.hook_z", Intervention::set_head(head, D, std::move(values)));
    return hooks;
}

// Each pass starts at the ablated head's layer from the cached residual stream. A head whose output
// already equals its replacement at every position (zeros or its mean) has exactly zero effect.
Tensor head_ablation(const TransformerModel& m, const Tokens& tokens, Ablation mode,
                     const std::vector<Tokens>& reference) {
    const int64_t L = m.cfg().n_layers, H = m.max_heads(), T = std::ssize(tokens);
    const int64_t d = m.cfg().d_model, V = m.cfg().vocab_size;
    if (T < 2) throw std::invalid_argument("loss needs at least two tokens");
    if (mode == Ablation::Mean) detail::prepare_ablation_jobs(m, T, reference);
    const HeadMeans means = mode == Ablation::Mean ? head_means(m, reference, T) : HeadMeans{};
    std::set<std::string> needed;
    for (int64_t i = 0; i < L; ++i) {
        needed.insert(lp(i) + "hook_resid_pre");
        needed.insert(lp(i) + "attn.hook_z");
    }
    ActivationCache cache;
    const float base = next_token_loss(m.run_with_cache(tokens, cache, only(std::move(needed))), tokens);
    Tensor out({L, H}, kNaN);

    // The replacement for head h of layer i at position t (D floats).
    int64_t max_d = 0;
    for (int64_t i = 0; i < L; ++i) max_d = std::max(max_d, m.layer_cfg(i).head_dim());
    const std::vector<float> zeros(static_cast<size_t>(max_d), 0.f);
    auto replacement = [&](int64_t i, int64_t h, int64_t t) -> const float* {
        if (mode == Ablation::Zero) return zeros.data();
        const Tensor& mean = means.layers[i];
        const int64_t Hl = m.layer_cfg(i).n_heads, D = m.layer_cfg(i).head_dim();
        return mean.ptr() + ((mean.shape[0] == 1 ? 0 : t) * Hl + h) * D;
    };
    std::vector<std::vector<int64_t>> todo(L);
    std::vector<const Tensor*> start(L);
    for (int64_t i = 0; i < L; ++i) {
        start[i] = &cache.at(lp(i) + "hook_resid_pre");
        const Tensor& z = cache.at(lp(i) + "attn.hook_z");
        const int64_t Hl = m.layer_cfg(i).n_heads, D = m.layer_cfg(i).head_dim();
        for (int64_t h = 0; h < Hl; ++h) {
            bool same = true;
            for (int64_t t = 0; t < T && same; ++t)
                same = same_floats(std::span(z.data).subspan((t * Hl + h) * D, D), replacement(i, h, t));
            if (same) out.data[i * H + h] = 0.f;
            else todo[i].push_back(h);
        }
    }

    detail::Job job{
        .kind = JobKind::ablation, .items = std::move(todo), .rows = [T](int64_t, int64_t) { return T; }};
    // A pass per head (layer i, head h): the cached residual stream at layer i, every position, the head's output at
    // each set to its replacement.
    job.pass = [&](int64_t i, int64_t h) {
        const int64_t D = m.layer_cfg(i).head_dim();
        detail::Segment p{.start = 0, .len = T, .input = start[i]->ptr()};
        std::vector<float> values;
        for (int64_t t = 0; t < T; ++t) {
            const float* src = replacement(i, h, t);
            values.insert(values.end(), src, src + D);
        }
        p.hooks.add_intervention(lp(i) + "attn.hook_z", Intervention::set_head(h, D, std::move(values)));
        return p;
    };
    job.output = detail::Output::final_rows;
    // Logits are unembedded a few passes at a time: at most this many floats at once.
    constexpr int64_t kMaxLogits = int64_t(1) << 23;
    detail::run_job(m, job, [&](detail::JobBatch& b, const Tensor& fin) {
        // Next-token loss of each pass: rows 0..T-2 predict tokens 1..T-1.
        const int64_t S = b.size(), per = std::max<int64_t>(1, kMaxLogits / ((T - 1) * V));
        for (int64_t s0 = 0; s0 < S; s0 += per) {
            const int64_t n = std::min(per, S - s0);
            Tensor rows_in({n * (T - 1), d});
            for (int64_t s = 0; s < n; ++s)
                std::copy(fin.ptr() + b.first(s0 + s) * d, fin.ptr() + (b.first(s0 + s) + T - 1) * d,
                          rows_in.ptr() + s * (T - 1) * d);
            const Tensor logits = b.logits_from_final(rows_in);
            for (int64_t s = 0; s < n; ++s) {
                double loss = 0;
                for (int64_t t = 0; t + 1 < T; ++t)
                    loss -= log_softmax_at(logits.row_view(s * (T - 1) + t), tokens[t + 1]);
                out.data[b.layer(s0 + s) * H + b.item(s0 + s)] = static_cast<float>(loss / (T - 1)) - base;
            }
        }
    });
    return out;
}

}  // namespace tfi

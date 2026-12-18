#include "tfi/analysis.h"

#include <algorithm>
#include <format>
#include <span>
#include <stdexcept>

#include "analysis/common.h"
#include "analysis/lens.h"
#include "model/transformer/execution.h"
#include "model/transformer/projection.h"

namespace tfi {

using detail::check_pos;
using detail::check_token;
using detail::kNaN;
using detail::lp;
using detail::per_prompt;
using detail::rows_at;

// --- logit lens ---------------------------------------------------------------------

namespace {
// (label, hook point) of every stage the logit lens decodes.
std::vector<std::pair<std::string, std::string>> lens_stages(const TransformerModel& m) {
    std::vector<std::pair<std::string, std::string>> stages = {{"embed", "blocks.0.hook_resid_pre"}};
    for (int64_t i = 0; i < m.cfg().n_layers; ++i) {
        const std::string L = std::format("L{}", i);
        if (m.layer_cfg(i).has_mlp()) {
            stages.push_back({L + ".attn", lp(i) + "hook_resid_mid"});
            stages.push_back({L + ".mlp", lp(i) + "hook_resid_post"});
        } else {
            stages.push_back({L + ".attn", lp(i) + "hook_resid_post"});
        }
    }
    return stages;
}

LensEntry decode_stage(const std::string& label, std::span<float> p, int64_t target, int64_t k) {
    softmax_(p);
    LensEntry e;
    e.stage = label;
    e.top_tokens = topk(p, k);
    for (int64_t t : e.top_tokens) e.top_probs.push_back(p[t]);
    if (target >= 0) {
        e.target_prob = p[target];
        e.target_rank = rank_of(p, target);
    }
    return e;
}
}  // namespace

std::vector<LensEntry> detail::decode_stages(const TransformerModel& m, const std::vector<std::string>& labels,
                                             const std::function<void(int64_t, float*)>& fill, int64_t target, int64_t k) {
    std::vector<LensEntry> out(labels.size());
    run_vocabulary(m, {.groups = 1, .rows = std::ssize(labels), .serial = true}, fill,
                   [&](int64_t s, std::span<float> p) { out[s] = decode_stage(labels[s], p, target, k); });
    return out;
}

std::vector<std::string> lens_hook_points(const TransformerModel& m) {
    std::vector<std::string> out;
    for (const auto& [label, hook] : lens_stages(m)) out.push_back(hook);
    return out;
}

std::vector<LensEntry> logit_lens_from(const TransformerModel& m, const ActivationCache& cache, int64_t row,
                                       int64_t target, int64_t k) {
    if (target >= 0) check_token(m, target, "target");
    const std::vector<std::pair<std::string, std::string>> stages = lens_stages(m);
    const int64_t d = m.cfg().d_model;
    auto fill = [&](int64_t s, float* dst) {
        const Tensor& a = cache.at(stages[s].second);
        if (a.dim() != 2 || a.shape[1] != d || row < 0 || row >= a.shape[0])
            throw std::out_of_range(std::format("logit lens: row {} is outside {}", row, stages[s].second));
        std::copy_n(a.ptr() + row * d, d, dst);
    };
    std::vector<std::string> labels;
    for (const auto& [label, hook] : stages) labels.push_back(label);
    return detail::decode_stages(m, labels, fill, target, k);
}

std::vector<LensEntry> logit_lens(const TransformerModel& m, const Tokens& tokens, int64_t pos, int64_t target,
                                  int64_t k) {
    check_pos(tokens, pos);
    if (target >= 0) check_token(m, target, "target");
    // Only the stages decoded: later layers' resid_pre would just duplicate the previous resid_post.
    const std::vector<std::string> points = lens_hook_points(m);
    const auto cache = detail::capture_sequence(m, tokens, points, pos);
    return logit_lens_from(m, cache, 0, target, k);
}

LensGrid lens_grid(const TransformerModel& m, const Tokens& tokens, int64_t k) {
    const int64_t T = std::ssize(tokens);
    if (!T) throw std::invalid_argument("no tokens");
    const auto stages = lens_stages(m);
    const int64_t S = std::ssize(stages);
    const auto cache = detail::capture_sequence(m, tokens, lens_hook_points(m));
    LensGrid out;
    k = std::clamp<int64_t>(k, 1, m.cfg().vocab_size);
    out.k = k;
    for (const auto& [label, hook] : stages) out.stages.push_back(label);
    const int64_t count = shape_numel({S, T, k});
    out.top_tokens.resize(count);
    out.top_probs.resize(count);
    out.next_prob.assign(S * T, kNaN);
    out.next_rank.assign(S * T, -1);
    auto fill = [&](int64_t i, float* dst) {
        std::ranges::copy(cache.at(stages[i / T].second).row_view(i % T), dst);
    };
    // Each stage originally decoded at most 64 positions per multiply.
    const detail::VocabularyRows layout{.groups = S, .rows = T, .block = 64, .independent = true};
    detail::run_vocabulary(m, layout, fill, [&](int64_t i, std::span<float> p) {
        softmax_(p);
        const auto best = topk(p, k);
        for (int64_t j = 0; j < k; ++j) {
            out.top_tokens[i * k + j] = best[j];
            out.top_probs[i * k + j] = p[best[j]];
        }
        if (i % T + 1 < T) {
            const int64_t target = tokens[i % T + 1];
            out.next_prob[i] = p[target];
            out.next_rank[i] = rank_of(p, target);
        }
    });
    return out;
}

std::vector<std::vector<LensEntry>> logit_lens_batch(const TransformerModel& m, const std::vector<Tokens>& prompts,
                                                     const std::vector<int64_t>& pos, const std::vector<int64_t>& target,
                                                     int64_t k) {
    const size_t n = prompts.size();
    for (size_t i = 0; i < n; ++i)
        if (const int64_t t = per_prompt(target, i, n, -1, "logit_lens_batch"); t >= 0) check_token(m, t, "target");
    const std::vector<ActivationCache> acts = rows_at(m, prompts, pos, lens_hook_points(m), "logit_lens_batch");
    const auto stages = lens_stages(m);
    const int64_t S = std::ssize(stages);
    std::vector<std::vector<LensEntry>> out(n, std::vector<LensEntry>(S));
    auto fill = [&](int64_t i, float* dst) {
        std::copy_n(acts[i / S].at(stages[i % S].second).ptr(), m.cfg().d_model, dst);
    };
    const detail::VocabularyRows layout{.groups = std::ssize(acts), .rows = S, .independent = true};
    detail::run_vocabulary(m, layout, fill, [&](int64_t i, std::span<float> p) {
        const int64_t t = per_prompt(target, i / S, n, -1, "logit_lens_batch");
        out[i / S][i % S] = decode_stage(stages[i % S].first, p, t, k);
    });
    return out;
}

}  // namespace tfi

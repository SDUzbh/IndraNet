#include "tfi/analysis.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <span>
#include <stdexcept>

#include "analysis/common.h"
#include "model/transformer/execution.h"
#include "model/transformer/projection.h"

namespace tfi {

using detail::check_pos;
using detail::check_token;
using detail::head_label;
using detail::lp;
using detail::per_prompt;
using detail::rows_at;

// --- direct logit attribution --------------------------------------------------------

namespace {
// Unembedding direction for the metric: W_U[target] - W_U[other] (or W_U[target]).
std::vector<float> logit_direction(const TransformerModel& m, int64_t target, int64_t other) {
    const Weight& U = m.unembed();
    std::vector<float> u = U.row(target).data;
    if (other >= 0) {
        const Tensor uo = U.row(other);
        for (size_t j = 0; j < u.size(); ++j) u[j] -= uo.data[j];
    }
    return u;
}

void check_dla_model(const TransformerModel& m) {
    if (m.cfg().post_norm())
        throw std::runtime_error(
            "direct logit attribution needs an additive residual stream; post-norm models have none");
    for (int64_t i = 0; i < m.cfg().n_layers; ++i)  // a single post-norm layer (via layer_overrides) breaks it too
        if (m.layer_cfg(i).post_norm())
            throw std::runtime_error(
                std::format("direct logit attribution needs an additive residual stream; layer {} is post-norm", i));
}
}  // namespace

std::vector<std::string> dla_hook_points(const TransformerModel& m) {
    const int64_t L = m.cfg().n_layers;
    std::vector<std::string> out = {"hook_embed", "hook_final", lp(L - 1) + "hook_resid_post"};
    if (m.cfg().embedding_positional()) out.push_back("hook_pos_embed");
    for (int64_t i = 0; i < L; ++i) {
        const ModelConfig& c = m.layer_cfg(i);
        out.push_back(lp(i) + (c.sandwich_norm() ? "hook_attn_out" : "attn.hook_z"));
        if (c.has_mlp()) out.push_back(lp(i) + "hook_mlp_out");
    }
    return out;
}

namespace {

struct DlaRow {
    const ActivationCache& cache;
    int64_t row;
    DLAResult& result;
    float bias = 0;

    std::span<const float> at(const std::string& name, int64_t width) const {
        const Tensor& a = cache.at(name);
        if (a.dim() < 2 || row < 0 || row >= a.shape[0] || a.numel() / a.shape[0] != width)
            throw std::out_of_range(std::format("direct logit attribution: row {} is outside {}", row, name));
        return {a.ptr() + row * width, static_cast<size_t>(width)};
    }

    void push(std::string label, float value) {
        result.labels.push_back(std::move(label));
        result.values.push_back(value);
        result.sum += value;
    }

    // Each prompt has its own target and final norm. Fold the latter into the direction
    // once, so that every head can use the same row of w.
    void prepare(const TransformerModel& m, int64_t target, int64_t other, std::span<float> w) {
        const auto& cfg = m.cfg();
        const int64_t d = cfg.d_model;
        const auto u = logit_direction(m, target, other);
        result.actual = dot(u, at("hook_final", d));
        const auto resid = at(lp(cfg.n_layers - 1) + "hook_resid_post", d);
        if (cfg.has_norm()) {
            const Tensor& gamma = m.weight("ln_final.weight").f32();
            double mean = 0, sq = 0;
            if (cfg.layernorm()) {
                for (float v : resid) mean += v;
                mean /= d;
            }
            for (float v : resid) sq += (v - mean) * (v - mean);
            const float inv = 1.f / std::sqrt(static_cast<float>(sq / d) + static_cast<float>(cfg.norm_eps));
            for (int64_t j = 0; j < d; ++j) w[j] = u[j] * gamma.data[j] * inv;
            if (const Weight* beta = m.weight_or_null("ln_final.bias")) bias = dot(u, beta->f32().data);
            if (cfg.layernorm()) {
                double wm = 0;
                for (float v : w) wm += v;
                wm /= d;
                for (float& v : w) v -= static_cast<float>(wm);
            }
        } else std::ranges::copy(u, w.begin());
        push("embed", dot(w, at("hook_embed", d)));
        if (cache.contains("hook_pos_embed")) push("pos_embed", dot(w, at("hook_pos_embed", d)));
    }
};

using DlaTokens = std::pair<int64_t, int64_t>;  // target, other

// Stack the metric directions across prompts. Each layer reads W_O once per batch.
// On the GPU one submission projects all layers, with FP32 inputs even for half weights.
std::vector<DLAResult> attribute_rows(const TransformerModel& m, std::span<const ActivationCache> caches, int64_t row,
                                      std::span<const DlaTokens> tokens) {
    const int64_t n = std::ssize(caches), d = m.cfg().d_model, L = m.cfg().n_layers;
    std::vector<DLAResult> result(n);
    if (!n) return result;
    std::vector<const Weight*> projections(L);
    for (int64_t l = 0; l < L; ++l)
        if (!m.layer_cfg(l).sandwich_norm()) projections[l] = &m.weight(lp(l) + "attn.o_proj.weight");
    std::vector<DlaRow> rows;
    auto prepare = [&](int64_t first, Tensor& w) {
        rows.clear();
        rows.reserve(w.shape[0]);
        for (int64_t i = 0; i < w.shape[0]; ++i) {
            auto [target, other] = tokens[first + i];
            rows.push_back({caches[first + i], row, result[first + i]});
            rows.back().prepare(m, target, other, w.row_view(i));
        }
    };
    auto attribute = [&](int64_t l, const Tensor& w, std::span<const float> projected) {
        const ModelConfig& c = m.layer_cfg(l);
        const std::string prefix = lp(l);
        const int64_t H = c.n_heads, D = c.head_dim();
        const Weight* bo = m.weight_or_null(prefix + "attn.o_proj.bias");
        for (int64_t i = 0; i < w.shape[0]; ++i) {
            auto& r = rows[i];
            const auto dir = w.row_view(i);
            if (projected.empty()) {  // sandwich norm: only the whole attention output is additive
                r.push(std::format("L{}.attn", l), dot(dir, r.at(prefix + "hook_attn_out", d)));
            } else {
                const auto z = r.at(prefix + "attn.hook_z", H * D);
                const auto g = projected.subspan(i * H * D, H * D);
                for (int64_t h = 0; h < H; ++h)
                    r.push(head_label(l, h), dot(g.subspan(h * D, D), z.subspan(h * D, D)));
                if (bo) r.push(std::format("L{}.attn_bias", l), dot(dir, bo->f32().data));
            }
            if (c.has_mlp()) r.push(std::format("L{}.mlp", l), dot(dir, r.at(prefix + "hook_mlp_out", d)));
            if (l + 1 == L && r.bias != 0) r.push("final_norm_bias", r.bias);
        }
    };
    detail::run_layer_projections(m, n, projections, prepare, attribute);
    return result;
}

}  // namespace

DLAResult direct_logit_attribution_from(const TransformerModel& m, const ActivationCache& cache, int64_t row,
                                        int64_t target, int64_t other) {
    check_dla_model(m);
    check_token(m, target, "target");
    if (other >= 0) check_token(m, other, "other");
    const DlaTokens pair{target, other};
    auto results = attribute_rows(m, {&cache, 1}, row, {&pair, 1});
    return std::move(results.front());
}

DLAResult direct_logit_attribution(const TransformerModel& m, const Tokens& tokens, int64_t pos, int64_t target,
                                   int64_t other) {
    check_dla_model(m);
    check_pos(tokens, pos);
    check_token(m, target, "target");
    if (other >= 0) check_token(m, other, "other");
    const std::vector<std::string> points = dla_hook_points(m);
    const auto cache = detail::capture_sequence(m, tokens, points, pos);
    return direct_logit_attribution_from(m, cache, 0, target, other);
}

std::vector<DLAResult> direct_logit_attribution_batch(const TransformerModel& m, const std::vector<Tokens>& prompts,
                                                      const std::vector<int64_t>& pos, const std::vector<int64_t>& target,
                                                      const std::vector<int64_t>& other) {
    check_dla_model(m);
    const size_t n = prompts.size();
    if (target.empty()) throw std::invalid_argument("direct_logit_attribution_batch: no target");
    std::vector<DlaTokens> tokens(n);
    for (size_t i = 0; i < n; ++i) {
        auto& [t, o] = tokens[i];
        t = per_prompt(target, i, n, -1, "direct_logit_attribution_batch");
        o = per_prompt(other, i, n, -1, "direct_logit_attribution_batch");
        check_token(m, t, "target");
        if (o >= 0) check_token(m, o, "other");
    }
    const auto acts = rows_at(m, prompts, pos, dla_hook_points(m), "direct_logit_attribution_batch");
    return attribute_rows(m, acts, 0, tokens);
}

}  // namespace tfi

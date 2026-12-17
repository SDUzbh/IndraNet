#include "tfi/analysis.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <set>
#include <span>
#include <stdexcept>

#include "analysis/common.h"
#include "model/transformer/jobs.h"

namespace tfi {

using detail::check_pos;
using detail::check_token;
using detail::kNaN;
using detail::lp;
using detail::only;
using detail::same_floats;

// --- activation patching ----------------------------------------------------------------

bool PatchResult::normalized() const {
    const float scale = std::max({1.f, std::fabs(clean_metric), std::fabs(corrupt_metric)});
    return std::isfinite(gap()) && std::fabs(gap()) > 1e-5f * scale;
}

// Fill `values` from `effect`, or leave it all NaN when the gap is (numerically) zero.
static void normalize_patch(PatchResult& r) {
    r.values = Tensor(r.effect.shape, kNaN);
    if (!r.normalized()) return;
    for (int64_t i = 0; i < r.effect.numel(); ++i) r.values.data[i] = r.effect.data[i] / r.gap();
}

static void check_patch_inputs(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt, int64_t pos,
                               int64_t target, int64_t other) {
    if (clean.size() != corrupt.size())
        throw std::invalid_argument("clean and corrupted inputs must have the same length");
    check_pos(clean, pos);
    check_token(m, target, "target");
    if (other >= 0) check_token(m, other, "other");
}

// Exact patching needs one patched forward pass per site. It is made cheap in ways that change
// results by float rounding at most (and are the same for any thread count):
// - The metric at `pos` depends only on tokens 0..pos, so both inputs are cut to that prefix.
// - Sites that can't matter are not run; their effect is exactly 0: positions after `pos`, patches
//   that change nothing (clean and corrupted activations identical), and positions before `pos`
//   after the last layer's attention (nothing carries them to `pos`).
// - A patch at layer i leaves layers 0..i-1 as in the corrupted run, so its pass starts at layer i
//   from the cached corrupted residual stream.
// - Passes run together as a job (model/transformer/jobs.h): the executor stacks their rows into batches (passes of
//   several layers share a batch, each joining at its own layer), so every linear layer is one large matrix
//   multiply instead of one small one per pass.
//   With a BLAS (Accelerate) larger multiplies run faster per row, and they go to the GPU where placement
//   sends them (model/transformer/placement.h).
// - A residual-stream patch at position t recomputes only positions t..pos: earlier positions are
//   as in the corrupted run at every layer, and attention reads their keys and values from it. A head
//   patch likewise starts at the first position where the head's output differs between the runs.
// - Only `pos` is read at the end, so the last layer runs the other positions only as far as
//   attention's keys and values.
// - The batches run in parallel (set_num_threads). They are fixed by the sites alone.
namespace {

using Site = std::pair<int64_t, int64_t>;  // (layer, position) or (layer, head)

struct PatchRuns {
    ActivationCache clean_cache, corrupt_cache;  // inputs cut to positions 0..pos
    PatchResult result;
};

// The two patch inputs end at the predictor. Preserve every activation but unembed only
// that position, with the same multiply shape for exact, attribution and mixed patching.
float patch_metric(const TransformerModel& m, const Tokens& prefix, ActivationCache& cache, NameFilter filter,
                   int64_t target, int64_t other) {
    return logit_metric(m.run_with_cache(prefix, cache, std::move(filter), nullptr, true), 0, target, other);
}

// The clean and corrupted runs, caching `clean_hooks` and `corrupt_hooks` (plus every layer's input
// for the corrupted run).
PatchRuns prepare_patch(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt, int64_t pos,
                        int64_t target, int64_t other, std::set<std::string> clean_hooks,
                        std::set<std::string> corrupt_hooks) {
    PatchRuns p;
    const Tokens c(clean.begin(), clean.begin() + pos + 1), x(corrupt.begin(), corrupt.begin() + pos + 1);
    for (int64_t i = 0; i < m.cfg().n_layers; ++i) corrupt_hooks.insert(lp(i) + "hook_resid_pre");
    p.result.clean_metric =
        patch_metric(m, c, p.clean_cache, only(std::move(clean_hooks)), target, other);
    p.result.corrupt_metric =
        patch_metric(m, x, p.corrupt_cache, only(std::move(corrupt_hooks)), target, other);
    return p;
}

using detail::JobKind;

// A logit difference only needs the two selected rows. Log-probability still needs every logit.
void run_patch_job(const TransformerModel& m, detail::Job& job, PatchResult& result, int64_t target, int64_t other) {
    if (other >= 0) {
        job.logit_tokens = {target, other};
        target = 0;
        other = 1;
    }
    detail::run_job(m, job, [&](detail::JobBatch& b, const Tensor& logits) {
        for (int64_t s = 0; s < b.size(); ++s)
            result.effect.at({b.layer(s), b.item(s)}) = logit_metric(logits, s, target, other) - result.corrupt_metric;
    });
    normalize_patch(result);
}

// Exact patching of every site, or with `selected` only those sites: the others are left NaN
// (except positions after `pos`, whose effect is exactly 0 without running anything).
PatchResult exact_patch_residual(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt,
                                 const std::string& site, int64_t pos, int64_t target, int64_t other,
                                 const std::vector<Site>* selected, const PatchRuns* runs = nullptr) {
    static const std::vector<std::string> sites = {"resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out"};
    if (std::ranges::find(sites, site) == sites.end())
        throw std::invalid_argument(std::format("unknown patch site '{}'", site));
    check_patch_inputs(m, clean, corrupt, pos, target, other);
    const int64_t L = m.cfg().n_layers, T = std::ssize(clean), d = m.cfg().d_model, P = pos + 1;
    auto hook_name = [&](int64_t i) { return std::format("{}hook_{}", lp(i), site); };

    std::set<std::string> needed, corrupt_needed;
    for (int64_t i = 0; i < L; ++i) {
        needed.insert(hook_name(i));
        corrupt_needed.insert({hook_name(i), lp(i) + "attn.hook_k", lp(i) + "attn.hook_v"});
    }
    PatchRuns own;
    if (!runs) own = prepare_patch(m, clean, corrupt, pos, target, other, needed, corrupt_needed);
    const PatchRuns& p = runs ? *runs : own;
    PatchResult r = p.result;
    r.effect = Tensor({L, T}, kNaN);
    for (int64_t i = 0; i < L; ++i) r.row_labels.push_back(std::format("L{}", i));
    for (int64_t t = 0; t < T; ++t) r.col_labels.push_back(std::to_string(t));

    // Sites to run, per layer. A layer without the site (e.g. mlp_out on an attention-only layer) stays NaN.
    std::vector<const Tensor*> src(L, nullptr), start(L);
    std::vector<std::vector<int64_t>> todo(L);
    auto consider = [&](int64_t i, int64_t t) {
        const Tensor& cor = p.corrupt_cache.at(hook_name(i));
        if (same_floats(src[i]->row_view(t), cor.ptr() + t * d) || (i == L - 1 && site != "resid_pre" && t < pos))
            r.effect.data[i * T + t] = 0.f;
        else todo[i].push_back(t);
    };
    for (int64_t i = 0; i < L; ++i) {
        start[i] = &p.corrupt_cache.at(lp(i) + "hook_resid_pre");
        auto it = p.clean_cache.find(hook_name(i));
        if (it == p.clean_cache.end()) continue;
        src[i] = &it->second;
        for (int64_t t = P; t < T; ++t) r.effect.data[i * T + t] = 0.f;  // cannot reach `pos`
        if (!selected)
            for (int64_t t = 0; t < P; ++t) consider(i, t);
    }
    if (selected)
        for (const Site& s : *selected)
            if (s.first >= 0 && s.first < L && src[s.first] && s.second >= 0 && s.second < P)
                consider(s.first, s.second);

    detail::Job job{
        .kind = JobKind::patch_residual, .items = std::move(todo), .rows = [P](int64_t, int64_t t) { return P - t; }};
    // A pass per site (layer i, position t): the corrupted residual stream at layer i, positions t..pos, its first row
    // patched there to the clean activation at t.
    job.pass = [&](int64_t i, int64_t t) {
        detail::Segment p{.start = t, .len = P - t, .input = start[i]->ptr() + t * d};
        Intervention e;
        e.rows = {0};
        e.length = d;
        e.values.assign(src[i]->ptr() + t * d, src[i]->ptr() + (t + 1) * d);
        p.hooks.add_intervention(hook_name(i), std::move(e));
        return p;
    };
    job.baseline = &p.corrupt_cache;
    run_patch_job(m, job, r, target, other);
    return r;
}

PatchResult exact_patch_heads(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt, int64_t pos,
                              int64_t target, int64_t other, const std::vector<Site>* selected,
                              const PatchRuns* runs = nullptr) {
    check_patch_inputs(m, clean, corrupt, pos, target, other);
    const int64_t L = m.cfg().n_layers, H = m.max_heads(), d = m.cfg().d_model, P = pos + 1;
    std::set<std::string> needed, corrupt_needed;
    for (int64_t i = 0; i < L; ++i) {
        needed.insert(lp(i) + "attn.hook_z");
        corrupt_needed.insert({lp(i) + "attn.hook_z", lp(i) + "attn.hook_k", lp(i) + "attn.hook_v"});
    }
    PatchRuns own;
    if (!runs) own = prepare_patch(m, clean, corrupt, pos, target, other, needed, corrupt_needed);
    const PatchRuns& p = runs ? *runs : own;
    PatchResult r = p.result;
    r.effect = Tensor({L, H}, kNaN);
    for (int64_t i = 0; i < L; ++i) r.row_labels.push_back(std::format("L{}", i));
    for (int64_t h = 0; h < H; ++h) r.col_labels.push_back(std::format("H{}", h));

    std::vector<const Tensor*> src(L), start(L);
    std::vector<std::vector<int64_t>> todo(L);
    // Per layer and head, the first position whose output differs between the runs: the patched pass changes
    // nothing before it, so it recomputes only positions first..pos (as a residual-stream patch at `first` does).
    std::vector<std::vector<int64_t>> first(L);
    auto consider = [&](int64_t i, int64_t h) {  // run unless the head's output is the same in both runs
        const int64_t Hl = m.layer_cfg(i).n_heads, D = m.layer_cfg(i).head_dim();
        const Tensor& cor = p.corrupt_cache.at(lp(i) + "attn.hook_z");
        int64_t t = 0;
        while (t < P &&
               same_floats(std::span(src[i]->data).subspan((t * Hl + h) * D, D), cor.ptr() + (t * Hl + h) * D))
            ++t;
        if (t == P) r.effect.data[i * H + h] = 0.f;
        else {
            todo[i].push_back(h);
            first[i][h] = t;
        }
    };
    for (int64_t i = 0; i < L; ++i) {
        src[i] = &p.clean_cache.at(lp(i) + "attn.hook_z");  // (pos+1, H, D)
        start[i] = &p.corrupt_cache.at(lp(i) + "hook_resid_pre");
        first[i].assign(m.layer_cfg(i).n_heads, 0);
        if (!selected)
            for (int64_t h = 0; h < m.layer_cfg(i).n_heads; ++h) consider(i, h);
    }
    if (selected)
        for (const Site& s : *selected)
            if (s.first >= 0 && s.first < L && s.second >= 0 && s.second < m.layer_cfg(s.first).n_heads)
                consider(s.first, s.second);

    detail::Job job{.kind = JobKind::patch_heads,
                    .items = std::move(todo),
                    .rows = [&](int64_t i, int64_t h) { return P - first[i][h]; }};
    // A pass per head (layer i, head h): the corrupted residual stream at layer i, positions first..pos, the head's
    // output at each of them set to the clean run's.
    job.pass = [&](int64_t i, int64_t h) {
        const int64_t Hl = m.layer_cfg(i).n_heads, D = m.layer_cfg(i).head_dim(), t0 = first[i][h];
        detail::Segment p{.start = t0, .len = P - t0, .input = start[i]->ptr() + t0 * d};
        std::vector<float> values;
        for (int64_t t = t0; t < P; ++t)
            values.insert(values.end(), src[i]->ptr() + (t * Hl + h) * D, src[i]->ptr() + (t * Hl + h + 1) * D);
        p.hooks.add_intervention(lp(i) + "attn.hook_z", Intervention::set_head(h, D, std::move(values)));
        return p;
    };
    job.baseline = &p.corrupt_cache;
    run_patch_job(m, job, r, target, other);
    return r;
}

}  // namespace

PatchResult patch_residual(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt,
                           const std::string& site, int64_t pos, int64_t target, int64_t other) {
    return exact_patch_residual(m, clean, corrupt, site, pos, target, other, nullptr);
}

PatchResult patch_heads(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt, int64_t pos,
                        int64_t target, int64_t other) {
    return exact_patch_heads(m, clean, corrupt, pos, target, other, nullptr);
}

// --- attribution patching ----------------------------------------------------------------

namespace {

// dF/dlogits for F = logit_metric(pos, target, other).
Tensor metric_dlogits(const Tensor& logits, int64_t pos, int64_t target, int64_t other) {
    const int64_t V = logits.shape[1];
    Tensor dl(logits.shape, 0.f);
    float* row = dl.ptr() + pos * V;
    if (other >= 0) {
        row[target] += 1.f;
        row[other] -= 1.f;
    } else {  // d log_softmax(l)[target] / dl = onehot(target) - softmax(l)
        std::copy(logits.ptr() + pos * V, logits.ptr() + (pos + 1) * V, row);
        softmax_(std::span(row, V));
        for (int64_t j = 0; j < V; ++j) row[j] = -row[j];
        row[target] += 1.f;
    }
    return dl;
}

}  // namespace

float metric_gradients(const TransformerModel& m, const Tokens& tokens, int64_t pos, int64_t target, int64_t other,
                       ActivationCache& grads, NameFilter filter, ActivationCache* acts) {
    check_pos(tokens, pos);
    check_token(m, target, "target");
    if (other >= 0) check_token(m, other, "other");
    float metric = 0;
    m.run_with_gradients(
        tokens,
        [&](const Tensor& logits) {
            metric = logit_metric(logits, pos, target, other);
            return metric_dlogits(logits, pos, target, other);
        },
        grads, std::move(filter), acts);
    return metric;
}

namespace {

// Clean activations, corrupted activations and the metric's gradient at `names`, on the inputs cut
// to positions 0..pos (later positions cannot affect the metric). With steps = 1 the gradient is
// the corrupted run's; with more, it is averaged over runs whose token embeddings are interpolated
// from corrupted to clean, at alpha = 0, 1/steps, ..., (steps-1)/steps. All the runs are
// independent, so they run in parallel. `clean_extra` and `corrupt_extra` name more activations to
// cache, so that mixed patching can reuse the runs for exact patching.
struct AttributionRuns {
    PatchRuns runs;  // the clean and corrupted caches and metrics, as prepare_patch gives them
    ActivationCache grads;
};

AttributionRuns prepare_attribution(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt, int64_t pos,
                                    int64_t target, int64_t other, const std::set<std::string>& names, int64_t steps,
                                    std::set<std::string> clean_extra = {}, std::set<std::string> corrupt_extra = {}) {
    check_patch_inputs(m, clean, corrupt, pos, target, other);
    if (steps < 1) throw std::invalid_argument("attribution patching needs at least one step");
    AttributionRuns a;
    const Tokens c(clean.begin(), clean.begin() + pos + 1), x(corrupt.begin(), corrupt.begin() + pos + 1);
    clean_extra.insert(names.begin(), names.end());
    corrupt_extra.insert(names.begin(), names.end());
    // Token embeddings (hook_embed) of both inputs, for the interpolated runs.
    Tensor e_clean, e_corrupt;
    if (steps > 1) {
        Hooks grab;
        grab.add_capture([](const std::string& n) { return n == "hook_embed"; },
                         [&](const std::string&, Tensor& e) { (e_clean.numel() ? e_corrupt : e_clean) = e; });
        m.embed(c, &grab);
        m.embed(x, &grab);
    }
    // Step k's run: the corrupted input with its token embeddings moved k / steps of the way to the
    // clean ones (step 0 is the corrupted run itself).
    auto interpolate = [&](int64_t k) {
        Hooks hooks;
        if (k == 0) return hooks;
        const float alpha = static_cast<float>(k) / static_cast<float>(steps);
        hooks.add("hook_embed", [&, alpha](const std::string&, Tensor& e) {
            for (int64_t i = 0; i < e.numel(); ++i)
                e.data[i] = e_corrupt.data[i] + alpha * (e_clean.data[i] - e_corrupt.data[i]);
        });
        return hooks;
    };
    detail::GradientBaseline clean_run{c, only(std::move(clean_extra)), a.runs.clean_cache};
    detail::GradientBaseline corrupt_run{x, only(std::move(corrupt_extra)), a.runs.corrupt_cache};
    auto dlogits = [&](const Tensor& logits) { return metric_dlogits(logits, 0, target, other); };
    auto step_grads = detail::run_gradient_job(m, clean_run, corrupt_run, steps, interpolate, dlogits, only(names));
    a.runs.result.clean_metric = logit_metric(clean_run.logits, 0, target, other);
    a.runs.result.corrupt_metric = logit_metric(corrupt_run.logits, 0, target, other);
    a.grads = std::move(step_grads[0]);
    if (steps > 1)
        for (auto& [name, t] : a.grads) {  // average, summing in step order: deterministic
            for (int64_t k = 1; k < steps; ++k) add_(t, step_grads[k].at(name));
            t = scale(t, 1.f / static_cast<float>(steps));
        }
    return a;
}

std::set<std::string> residual_names(const TransformerModel& m, const std::string& site) {
    static const std::vector<std::string> sites = {"resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out"};
    if (std::ranges::find(sites, site) == sites.end())
        throw std::invalid_argument(std::format("unknown patch site '{}'", site));
    std::set<std::string> names;
    for (int64_t i = 0; i < m.cfg().n_layers; ++i) names.insert(std::format("{}hook_{}", lp(i), site));
    return names;
}

std::set<std::string> head_names(const TransformerModel& m) {
    std::set<std::string> names;
    for (int64_t i = 0; i < m.cfg().n_layers; ++i) names.insert(lp(i) + "attn.hook_z");
    return names;
}

// What exact patching caches beyond the patched activations: every layer's input and attention's keys and values in
// the corrupted run.
std::set<std::string> exact_corrupt_extra(const TransformerModel& m) {
    std::set<std::string> names;
    for (int64_t i = 0; i < m.cfg().n_layers; ++i)
        names.insert({lp(i) + "hook_resid_pre", lp(i) + "attn.hook_k", lp(i) + "attn.hook_v"});
    return names;
}

PatchResult attribution_residual_result(const TransformerModel& m, const AttributionRuns& a, const std::string& site,
                                        int64_t pos, int64_t T) {
    const int64_t L = m.cfg().n_layers, d = m.cfg().d_model;
    PatchResult r = a.runs.result;
    r.effect = Tensor({L, T}, kNaN);
    for (int64_t i = 0; i < L; ++i) r.row_labels.push_back(std::format("L{}", i));
    for (int64_t t = 0; t < T; ++t) r.col_labels.push_back(std::to_string(t));
    for (int64_t i = 0; i < L; ++i) {
        const std::string n = std::format("{}hook_{}", lp(i), site);
        if (!a.runs.clean_cache.contains(n)) continue;  // site doesn't exist in this layer: stays NaN
        const Tensor &cl = a.runs.clean_cache.at(n), &co = a.runs.corrupt_cache.at(n), &g = a.grads.at(n);
        for (int64_t t = 0; t < T; ++t) {
            double s = 0;
            if (t <= pos)
                for (int64_t j = 0; j < d; ++j)
                    s += double(cl.data[t * d + j] - co.data[t * d + j]) * g.data[t * d + j];
            r.effect.data[i * T + t] = static_cast<float>(s);
        }
    }
    normalize_patch(r);
    return r;
}

PatchResult attribution_heads_result(const TransformerModel& m, const AttributionRuns& a) {
    const int64_t L = m.cfg().n_layers, H = m.max_heads();
    PatchResult r = a.runs.result;
    r.effect = Tensor({L, H}, kNaN);
    for (int64_t i = 0; i < L; ++i) r.row_labels.push_back(std::format("L{}", i));
    for (int64_t h = 0; h < H; ++h) r.col_labels.push_back(std::format("H{}", h));
    for (int64_t i = 0; i < L; ++i) {
        const std::string n = lp(i) + "attn.hook_z";  // (pos+1, H, D)
        const Tensor &cl = a.runs.clean_cache.at(n), &co = a.runs.corrupt_cache.at(n), &g = a.grads.at(n);
        const int64_t Hl = m.layer_cfg(i).n_heads, D = m.layer_cfg(i).head_dim(), T = cl.shape[0];
        for (int64_t h = 0; h < Hl; ++h) {
            double s = 0;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t j = 0; j < D; ++j) {
                    const int64_t idx = (t * Hl + h) * D + j;
                    s += double(cl.data[idx] - co.data[idx]) * g.data[idx];
                }
            r.effect.data[i * H + h] = static_cast<float>(s);
        }
    }
    normalize_patch(r);
    return r;
}

}  // namespace

PatchResult attribution_patch_residual(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt,
                                       const std::string& site, int64_t pos, int64_t target, int64_t other,
                                       int64_t steps) {
    const std::set<std::string> names = residual_names(m, site);
    const AttributionRuns a = prepare_attribution(m, clean, corrupt, pos, target, other, names, steps);
    return attribution_residual_result(m, a, site, pos, std::ssize(clean));
}

PatchResult attribution_patch_heads(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt, int64_t pos,
                                    int64_t target, int64_t other, int64_t steps) {
    const AttributionRuns a = prepare_attribution(m, clean, corrupt, pos, target, other, head_names(m), steps);
    return attribution_heads_result(m, a);
}

// --- mixed patching ---------------------------------------------------------------------------

namespace {

// Rows x cols site of each of the `verify` largest finite |estimates|, ties broken by position in the
// table so the choice is deterministic. `usable(row, col)` excludes sites that need no measurement.
template <std::predicate<int64_t, int64_t> Usable>
std::vector<Site> top_sites(const Tensor& estimate, int64_t verify, Usable usable) {
    if (verify < 0) throw std::invalid_argument("mixed patching: verify must be >= 0");
    const int64_t cols = estimate.shape[1];
    std::vector<int64_t> idx;
    for (int64_t i = 0; i < estimate.numel(); ++i)
        if (!std::isnan(estimate.data[i]) && usable(i / cols, i % cols)) idx.push_back(i);
    std::ranges::stable_sort(idx, std::ranges::greater{}, [&](int64_t i) { return std::fabs(estimate.data[i]); });
    if (std::ssize(idx) > verify) idx.resize(static_cast<size_t>(verify));
    std::vector<Site> sites;
    for (int64_t i : idx) sites.emplace_back(i / cols, i % cols);
    return sites;
}

// Start from the estimates and overwrite the measured sites.
PatchResult merge_mixed(PatchResult atp, const PatchResult& exact, const std::vector<Site>& sites) {
    const int64_t cols = atp.effect.shape[1];
    atp.estimate = atp.effect;
    atp.exact.assign(static_cast<size_t>(atp.effect.numel()), 0);
    for (const Site& s : sites) {
        const int64_t i = s.first * cols + s.second;
        atp.effect.data[i] = exact.effect.data[i];
        atp.exact[i] = 1;
    }
    normalize_patch(atp);
    return atp;
}

}  // namespace

// Mixed patching reuses the attribution's clean and corrupted runs for exact patching (they are the
// same runs prepare_patch would do, so the exact values are the same bit for bit).
PatchResult mixed_patch_residual(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt,
                                 const std::string& site, int64_t pos, int64_t target, int64_t other, int64_t verify,
                                 int64_t steps) {
    const AttributionRuns a = prepare_attribution(m, clean, corrupt, pos, target, other, residual_names(m, site), steps,
                                                  {}, exact_corrupt_extra(m));
    PatchResult atp = attribution_residual_result(m, a, site, pos, std::ssize(clean));
    const std::vector<Site> sites = top_sites(atp.effect, verify, [pos](int64_t, int64_t t) { return t <= pos; });
    const PatchResult exact = exact_patch_residual(m, clean, corrupt, site, pos, target, other, &sites, &a.runs);
    return merge_mixed(std::move(atp), exact, sites);
}

PatchResult mixed_patch_heads(const TransformerModel& m, const Tokens& clean, const Tokens& corrupt, int64_t pos,
                              int64_t target, int64_t other, int64_t verify, int64_t steps) {
    const AttributionRuns a = prepare_attribution(m, clean, corrupt, pos, target, other, head_names(m), steps, {},
                                                  exact_corrupt_extra(m));
    PatchResult atp = attribution_heads_result(m, a);
    const std::vector<Site> sites = top_sites(atp.effect, verify, [](int64_t, int64_t) { return true; });
    const PatchResult exact = exact_patch_heads(m, clean, corrupt, pos, target, other, &sites, &a.runs);
    return merge_mixed(std::move(atp), exact, sites);
}

}  // namespace tfi

#include "tfi/batch.h"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "model/transformer/execution.h"
#include "model/transformer/impl.h"
#include "model/transformer/planner.h"

namespace tfi {

namespace {

using detail::Forward;
using detail::Output;
using detail::Segment;
using detail::StateUpdate;

void check_hooks(const TransformerModel& m, const Hooks* shared, const std::vector<const Hooks*>* own) {
    if (shared && shared->has_positions())
        throw std::invalid_argument("forward_cached: interventions given positions go in each sequence's own hooks "
                                    "in a batched pass (whose sequences' positions differ)");
    auto check = [&](const Hooks* hooks) {
        for (int64_t l = 0; hooks && l < m.cfg().n_layers; ++l)
            if (hooks->matches_unmasked(detail::layer_prefix(l) + "attn.hook_pattern"))
                throw std::invalid_argument("forward_cached: hook_pattern takes only masks (Intervention::mask) in a "
                                            "batched pass (each sequence has its own)");
    };
    check(shared);
    if (own)
        for (const Hooks* hooks : *own) check(hooks);
}

void check_prefixes(const KVBatch& batch, const std::vector<int64_t>& sources, int64_t count) {
    if (std::ssize(sources) != count) throw std::invalid_argument("run_batch: expected one prefix per prompt");
    for (int64_t i : sources)
        if (i < 0 || i >= batch.size())
            throw std::invalid_argument(std::format("forward_after: prefix {} of a batch of {}", i, batch.size()));
}

// Bound a capture-only pass by its last observation. External hooks may observe later rows,
// reject an edit, or have side effects. Prefill and other writers never take this path.
int64_t capture_stop(const TransformerModel& m, const BatchOptions& opt) {
    if (opt.logits != BatchRows::none || !opt.capture || (opt.hooks && !opt.hooks->empty()) ||
        std::ranges::any_of(opt.prompt_hooks, [](const Hooks* h) { return h && !h->empty(); }))
        return -1;
    int64_t stop = 0;
    for (const auto& name : m.hook_names()) {
        if (!opt.capture(name)) continue;
        if (name == "hook_final") return -1;
        stop = std::max(stop, detail::hook_layer(name) + 1);
    }
    return stop;
}

// Local rows, before the segment has a place in the stack.
std::optional<std::vector<int64_t>> kept(BatchRows mode, int64_t n, const std::vector<int64_t>* given) {
    if (mode == BatchRows::all) return std::nullopt;
    std::vector<int64_t> p;
    if (mode == BatchRows::last) p.push_back(n - 1);
    if (mode == BatchRows::positions)
        for (int64_t q : *given) p.push_back(q < 0 ? q + n : q);
    return p;
}

std::vector<int64_t> plan(const TransformerModel& m, const std::vector<Tokens>& prompts, int64_t limit, bool all,
                          KVBatch* prefill = nullptr) {
    std::vector<int64_t> lengths;
    for (const Tokens& tokens : prompts) {
        if (tokens.empty()) throw std::invalid_argument(std::format("empty prompt {}", lengths.size()));
        lengths.push_back(std::ssize(tokens));
    }
    auto starts = detail::plan_prompts(m, lengths, limit, all);
    if (prefill) prefill->reserve(std::move(lengths));
    return starts;
}

// Every token entry point uses the same active-segment order. The planner can take a slice
// without copying token lists or manufacturing empty passes for the other sequences.
template <class Configure>
std::vector<Segment> token_segments(const std::vector<Tokens>& prompts, int64_t first, int64_t last,
                                    const std::vector<int64_t>* sources, const std::vector<const Hooks*>* own,
                                    Configure configure) {
    std::vector<Segment> segments;
    segments.reserve(last - first);
    for (int64_t i = first; i < last; ++i) {
        if (prompts[i].empty()) continue;
        Segment& s = segments.emplace_back();
        s.tokens = &prompts[i];
        s.len = std::ssize(prompts[i]);
        s.source = sources ? (*sources)[i] : i;
        if (own && !own->empty() && (*own)[i]) s.hooks.extend(*(*own)[i]);
        configure(s, i);
    }
    return segments;
}

}  // namespace

std::vector<Tensor> TransformerModel::forward_cached(const std::vector<Tokens>& tokens, KVBatch& kb, const Hooks* hooks,
                                          bool last_only) const {
    return forward_cached(tokens, kb, hooks, last_only, nullptr);
}

std::vector<Tensor> TransformerModel::forward_cached(const std::vector<Tokens>& tokens, KVBatch& kb,
                                          const std::vector<const Hooks*>& per_sequence, const Hooks* hooks,
                                          bool last_only) const {
    return forward_cached(tokens, kb, hooks, last_only, nullptr, &per_sequence);
}

std::vector<Tensor> TransformerModel::forward_after(const std::vector<Tokens>& suffixes,
                                                    const std::vector<int64_t>& prefix_of, KVBatch& batch,
                                                    const Hooks* hooks, bool last_only,
                                                    const std::vector<std::vector<int64_t>>* pick,
                                                    const std::vector<const Hooks*>* per_suffix) const {
    return forward_cached(suffixes, batch, hooks, last_only, pick, per_suffix, &prefix_of);
}

std::vector<Tensor> TransformerModel::forward_cached(const std::vector<Tokens>& tokens, KVBatch& kb,
                                                     const Hooks* shared, bool last_only,
                                                     const std::vector<std::vector<int64_t>>* pick,
                                                     const std::vector<const Hooks*>* per_sequence,
                                                     const std::vector<int64_t>* prefix_of) const {
    const int64_t n_seq = kb.size();
    // Token lists: one per sequence, or (prefix_of: forward_after) one per suffix, each after a sequence's positions.
    const int64_t n_in = prefix_of ? std::ssize(*prefix_of) : n_seq;
    const char* what = prefix_of ? "suffixes" : "a batch of";
    if (per_sequence && !per_sequence->empty() && std::ssize(*per_sequence) != n_in)
        throw std::invalid_argument(
            std::format("forward_cached: {} sequences' hooks for {} {}", per_sequence->size(), what, n_in));
    if (pick && std::ssize(*pick) != n_in)
        throw std::invalid_argument(std::format("forward_cached: {} row lists for {} {}", pick->size(), what, n_in));
    if (std::ssize(tokens) != n_in)
        throw std::invalid_argument(std::format("forward_cached: {} token lists for {} {}", tokens.size(), what, n_in));
    if (prefix_of) check_prefixes(kb, *prefix_of, n_in);
    check_hooks(*this, shared, per_sequence);
    std::vector<Tensor> out(n_in);
    auto segments = token_segments(tokens, 0, n_in, prefix_of, per_sequence, [&](Segment& s, int64_t i) {
        s.result = &out[i];
        if (pick) s.pick = (*pick)[i];
        else if (last_only) s.pick = {s.len - 1};
    });
    if (segments.empty()) return out;
    Forward request{*this, segments, Output::logits};
    request.kind = Forward::Kind::prompts;
    request.shared = shared;
    request.use(kb, prefix_of ? StateUpdate::discard : StateUpdate::append);
    request.run();
    return out;
}

BatchResult run_batch(const TransformerModel& m, const std::vector<Tokens>& prompts, const BatchOptions& opt) {
    const int64_t n = std::ssize(prompts);
    const bool want_positions = opt.logits == BatchRows::positions ||
                                (opt.capture && opt.capture_rows == BatchRows::positions);
    if (want_positions && std::ssize(opt.positions) != n)
        throw std::invalid_argument(
            std::format("run_batch: {} position lists for {} prompts", opt.positions.size(), prompts.size()));
    for (int64_t i = 0; i < n; ++i) {
        const int64_t T = std::ssize(prompts[static_cast<size_t>(i)]);
        if (T == 0) throw std::invalid_argument(std::format("run_batch: prompt {} is empty", i));
        if (want_positions)
            for (int64_t q : opt.positions[static_cast<size_t>(i)])
                if (q < -T || q >= T)
                    throw std::invalid_argument(
                        std::format("run_batch: position {} of prompt {}, which has {} tokens", q, i, T));
    }
    if (!opt.prompt_hooks.empty() && std::ssize(opt.prompt_hooks) != n)
        throw std::invalid_argument(
            std::format("run_batch: {} prompts' hooks for {} prompts", opt.prompt_hooks.size(), prompts.size()));
    if (opt.prefix) check_prefixes(*opt.prefix, opt.prefix_of, n);
    else if (!opt.prefix_of.empty()) throw std::invalid_argument("run_batch: prefix_of without a prefix batch");
    const auto starts = plan(m, prompts, opt.max_rows, opt.logits == BatchRows::all);
    if (n) check_hooks(m, opt.hooks, &opt.prompt_hooks);
    bool patterns = false;
    for (int64_t l = 0; opt.capture && opt.capture_rows != BatchRows::none && l < m.cfg().n_layers; ++l)
        patterns = patterns || opt.capture(detail::layer_prefix(l) + "attn.hook_pattern");

    const int64_t stop = n ? capture_stop(m, opt) : -1;
    BatchResult out;
    out.logits.resize(n);
    out.activations.resize(n);
    for (size_t b = 1; b < starts.size(); ++b) {
        auto configure = [&](Segment& s, int64_t i) {
            s.result = &out.logits[i];
            const auto* given = want_positions ? &opt.positions[i] : nullptr;
            s.pick = kept(opt.logits, s.len, given);
            if (opt.capture) {
                s.capture_rows = kept(opt.capture_rows, s.len, given);
                s.captured = &out.activations[i];
            }
        };
        auto segments = token_segments(prompts, starts[b - 1], starts[b], opt.prefix ? &opt.prefix_of : nullptr,
                                       &opt.prompt_hooks, configure);
        Forward request{m, segments, Output::logits};
        request.kind = Forward::Kind::prompts;
        request.shared = opt.hooks;
        request.rows.stop = stop;
        request.capture = opt.capture;
        request.patterns = patterns;
        if (opt.prefix) request.use(*opt.prefix, StateUpdate::discard);
        request.run();
    }
    return out;
}

KVBatch prefill(const TransformerModel& m, const std::vector<Tokens>& prompts, int64_t max_rows) {
    KVBatch kb(std::ssize(prompts));
    const auto starts = plan(m, prompts, max_rows, false, &kb);
    for (size_t b = 1; b < starts.size(); ++b) {
        auto segments = token_segments(prompts, starts[b - 1], starts[b], nullptr, nullptr,
                                       [](Segment& s, int64_t) { s.pick.emplace(); });  // no logits
        Forward request{m, segments, Output::logits};
        request.kind = Forward::Kind::prompts;
        request.use(kb, StateUpdate::append);
        request.run();
    }
    return kb;
}

}  // namespace tfi

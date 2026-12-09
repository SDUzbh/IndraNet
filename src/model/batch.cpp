#include "tfi/batch.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string>

#include "core/buffers.h"
#include "model/planner.h"

namespace tfi {

namespace {

// Whether a hook point's activations have their rows second, (H, rows, D): attention's queries, keys and values.
bool heads_first(const std::string& name) {
    return name.ends_with("attn.hook_q") || name.ends_with("attn.hook_k") || name.ends_with("attn.hook_v");
}

// Rows `rows` (indices into the stacked dimension, in order) of an activation, along dimension 0 or, heads first,
// dimension 1.
Tensor take_rows(const Tensor& a, const std::vector<int64_t>& rows, bool heads) {
    const int64_t n = std::ssize(rows);
    if (!heads) {
        if (a.dim() < 1) throw std::runtime_error("run_batch: an activation with no rows");
        const int64_t w = a.shape[0] ? a.numel() / a.shape[0] : 0;
        Shape s = a.shape;
        s[0] = n;
        Tensor out = detail::tensor_to_fill(std::move(s));
        for (int64_t i = 0; i < n; ++i) std::copy_n(a.ptr() + rows[static_cast<size_t>(i)] * w, w, out.ptr() + i * w);
        return out;
    }
    if (a.dim() != 3) throw std::runtime_error("run_batch: expected (heads, rows, dim) queries, keys or values");
    const int64_t H = a.shape[0], R = a.shape[1], D = a.shape[2];
    Tensor out = detail::tensor_to_fill({H, n, D});
    for (int64_t h = 0; h < H; ++h)
        for (int64_t i = 0; i < n; ++i)
            std::copy_n(a.ptr() + (h * R + rows[static_cast<size_t>(i)]) * D, D, out.ptr() + (h * n + i) * D);
    return out;
}

// The positions `mode` keeps of a prompt of T tokens (`given`: BatchOptions::positions for it, checked).
std::vector<int64_t> kept(BatchRows mode, int64_t T, const std::vector<int64_t>* given) {
    std::vector<int64_t> p;
    switch (mode) {
    case BatchRows::all:
        for (int64_t t = 0; t < T; ++t) p.push_back(t);
        break;
    case BatchRows::last:
        p.push_back(T - 1);
        break;
    case BatchRows::positions:
        for (int64_t q : *given) p.push_back(q < 0 ? q + T : q);
        break;
    case BatchRows::none:
        break;
    }
    return p;
}

}  // namespace

BatchResult run_batch(const Model& m, const std::vector<Tokens>& prompts, const BatchOptions& opt) {
    const int64_t n = std::ssize(prompts);
    const bool want_positions = opt.logits == BatchRows::positions || (opt.capture && opt.capture_rows == BatchRows::positions);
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
    if (opt.prefix) {
        if (std::ssize(opt.prefix_of) != n)
            throw std::invalid_argument(
                std::format("run_batch: {} prefixes named for {} prompts", opt.prefix_of.size(), prompts.size()));
        for (int64_t p : opt.prefix_of)
            if (p < 0 || p >= opt.prefix->size())
                throw std::invalid_argument(
                    std::format("run_batch: prefix {} of a batch of {}", p, opt.prefix->size()));
    } else if (!opt.prefix_of.empty()) {
        throw std::invalid_argument("run_batch: prefix_of without a prefix batch");
    }
    if (!opt.prompt_hooks.empty() && std::ssize(opt.prompt_hooks) != n)
        throw std::invalid_argument(
            std::format("run_batch: {} prompts' hooks for {} prompts", opt.prompt_hooks.size(), prompts.size()));
    std::vector<int64_t> lengths(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) lengths[static_cast<size_t>(i)] = std::ssize(prompts[static_cast<size_t>(i)]);
    const std::vector<int64_t> starts =  // each pass's first prompt, then the end
        detail::plan_prompts(m, lengths, opt.max_rows, opt.logits == BatchRows::all);

    bool patterns = false;  // whether hook_pattern is captured
    for (int64_t l = 0; opt.capture && l < m.cfg().n_layers; ++l)
        patterns = patterns || opt.capture(std::format("blocks.{}.attn.hook_pattern", l));
    if (patterns && opt.capture_rows == BatchRows::none) patterns = false;

    BatchResult out;
    out.logits.resize(static_cast<size_t>(n));
    out.activations.resize(static_cast<size_t>(n));
    std::mutex mu;  // a GPU pass may hand captures over from another thread
    for (size_t pass = 0; pass + 1 < starts.size(); ++pass) {
        const int64_t first = starts[pass], last = starts[pass + 1], k = last - first;
        std::vector<Tokens> group(prompts.begin() + first, prompts.begin() + last);
        std::vector<int64_t> offset;  // each prompt's first row in the stacked pass
        for (int64_t i = 0, r = 0; i < k; r += std::ssize(group[static_cast<size_t>(i)]), ++i) offset.push_back(r);
        auto given = [&](int64_t i) { return want_positions ? &opt.positions[static_cast<size_t>(first + i)] : nullptr; };

        Hooks h;
        if (opt.hooks) h.extend(*opt.hooks);
        // The rows each prompt keeps of the captured activations, in the stacked pass's numbering.
        std::vector<std::vector<int64_t>> cap_rows(static_cast<size_t>(k));
        if (opt.capture) {
            for (int64_t i = 0; i < k; ++i)
                for (int64_t t : kept(opt.capture_rows, std::ssize(group[static_cast<size_t>(i)]), given(i)))
                    cap_rows[static_cast<size_t>(i)].push_back(offset[static_cast<size_t>(i)] + t);
            NameFilter filter = [&f = opt.capture](const std::string& name) {
                return !name.ends_with("hook_pattern") && f(name);
            };
            h.add_capture(filter, [&](const std::string& name, Tensor& act) {
                const bool heads = heads_first(name);
                for (int64_t i = 0; i < k; ++i) {
                    Tensor part = take_rows(act, cap_rows[static_cast<size_t>(i)], heads);
                    std::scoped_lock lock(mu);
                    out.activations[static_cast<size_t>(first + i)][name] = std::move(part);
                }
            });
        }
        KVBatch kb(opt.prefix ? 0 : k);
        if (!opt.prefix) {  // dropped after this pass: each prompt's region on the GPU holds its own tokens, no more
            std::vector<int64_t> room;
            for (const Tokens& t : group) room.push_back(std::ssize(t));
            kb.reserve(std::move(room));
        }
        std::vector<int64_t> prefix_of;  // this pass's prompts' prefixes, and their lengths
        std::vector<int64_t> before(static_cast<size_t>(k), 0);
        if (opt.prefix)
            for (int64_t i = 0; i < k; ++i) {
                prefix_of.push_back(opt.prefix_of[static_cast<size_t>(first + i)]);
                before[static_cast<size_t>(i)] = (*opt.prefix)[prefix_of.back()].size();
            }
        std::vector<const Hooks*> own;  // this pass's prompts' own hooks
        if (!opt.prompt_hooks.empty())
            own.assign(opt.prompt_hooks.begin() + first, opt.prompt_hooks.begin() + last);
        // Captures of hook_pattern: each prompt's kept rows of it over its own keys (Hooks::add_pattern_rows), in its
        // own hooks after the caller's.
        std::vector<Hooks> with_rows;
        if (patterns) {
            with_rows.resize(static_cast<size_t>(k));
            own.resize(static_cast<size_t>(k), nullptr);
            for (int64_t i = 0; i < k; ++i) {
                Hooks& w = with_rows[static_cast<size_t>(i)];
                if (own[static_cast<size_t>(i)]) w.extend(*own[static_cast<size_t>(i)]);
                std::vector<int64_t> at = kept(opt.capture_rows, std::ssize(group[static_cast<size_t>(i)]), given(i));
                for (int64_t& p : at) p += before[static_cast<size_t>(i)];  // positions in the sequence
                w.add_pattern_rows(
                    [&f = opt.capture](const std::string& name) { return name.ends_with("hook_pattern") && f(name); },
                    std::move(at),
                    [&, at = first + i](const std::string& name, Tensor& P) {
                        std::scoped_lock lock(mu);
                        out.activations[static_cast<size_t>(at)][name] = std::move(P);
                    });
                own[static_cast<size_t>(i)] = &w;
            }
        }
        auto run_pass = [&](bool last_only, const std::vector<std::vector<int64_t>>* pick) {
            return opt.prefix ? m.forward_after(group, prefix_of, *opt.prefix, &h, last_only, pick, &own)
                              : m.forward_cached(group, kb, &h, last_only, pick, &own);
        };
        std::vector<Tensor> logits;
        if (opt.logits == BatchRows::all || opt.logits == BatchRows::last) {
            logits = run_pass(opt.logits == BatchRows::last, nullptr);
        } else {
            std::vector<std::vector<int64_t>> pick(static_cast<size_t>(k));
            for (int64_t i = 0; i < k; ++i) pick[static_cast<size_t>(i)] = kept(opt.logits, std::ssize(group[static_cast<size_t>(i)]), given(i));
            logits = run_pass(false, &pick);
        }
        for (int64_t i = 0; i < k; ++i) out.logits[static_cast<size_t>(first + i)] = std::move(logits[static_cast<size_t>(i)]);
    }
    return out;
}

KVBatch prefill(const Model& m, const std::vector<Tokens>& prompts, int64_t max_rows) {
    const int64_t n = std::ssize(prompts);
    std::vector<int64_t> lengths(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        lengths[static_cast<size_t>(i)] = std::ssize(prompts[static_cast<size_t>(i)]);
        if (lengths[static_cast<size_t>(i)] == 0)
            throw std::invalid_argument(std::format("prefill: prompt {} is empty", i));
    }
    KVBatch kb(n);
    kb.reserve(lengths);
    const std::vector<int64_t> starts = detail::plan_prompts(m, lengths, max_rows, false);
    for (size_t pass = 0; pass + 1 < starts.size(); ++pass) {
        std::vector<Tokens> tokens(static_cast<size_t>(n));  // this pass's prompts; the others sit it out
        for (int64_t i = starts[pass]; i < starts[pass + 1]; ++i)
            tokens[static_cast<size_t>(i)] = prompts[static_cast<size_t>(i)];
        const std::vector<std::vector<int64_t>> none(static_cast<size_t>(n));  // no logits
        m.forward_cached(tokens, kb, nullptr, false, &none);
    }
    return kb;
}

}  // namespace tfi

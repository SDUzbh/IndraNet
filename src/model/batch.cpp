#include "tfi/batch.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string>

#include "support/settings.h"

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
        Tensor out(s);
        for (int64_t i = 0; i < n; ++i) std::copy_n(a.ptr() + rows[static_cast<size_t>(i)] * w, w, out.ptr() + i * w);
        return out;
    }
    if (a.dim() != 3) throw std::runtime_error("run_batch: expected (heads, rows, dim) queries, keys or values");
    const int64_t H = a.shape[0], R = a.shape[1], D = a.shape[2];
    Tensor out({H, n, D});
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
    int64_t max_rows = opt.max_rows > 0 ? opt.max_rows : detail::knob_int(detail::Knob::batch_max_rows);
    if (opt.logits == BatchRows::all && opt.max_rows <= 0)  // every row's logits: a bounded block of them per pass
        max_rows = std::clamp<int64_t>(detail::knob_int(detail::Knob::batch_logits_bytes) / (4 * m.cfg().vocab_size), 1,
                                       max_rows);

    BatchResult out;
    out.logits.resize(static_cast<size_t>(n));
    out.activations.resize(static_cast<size_t>(n));
    std::mutex mu;  // a GPU pass may hand captures over from another thread
    for (int64_t first = 0; first < n;) {
        // The prompts of this pass: as many as fit in max_rows, at least one.
        int64_t last = first, rows = 0;
        while (last < n && (last == first || rows + std::ssize(prompts[static_cast<size_t>(last)]) <= max_rows))
            rows += std::ssize(prompts[static_cast<size_t>(last++)]);
        const int64_t k = last - first;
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
        KVBatch kb(k);
        std::vector<Tensor> logits;
        if (opt.logits == BatchRows::all || opt.logits == BatchRows::last) {
            logits = m.forward_cached(group, kb, &h, opt.logits == BatchRows::last);
        } else {
            std::vector<std::vector<int64_t>> pick(static_cast<size_t>(k));
            for (int64_t i = 0; i < k; ++i) pick[static_cast<size_t>(i)] = kept(opt.logits, std::ssize(group[static_cast<size_t>(i)]), given(i));
            logits = m.forward_cached(group, kb, &h, false, &pick);
        }
        for (int64_t i = 0; i < k; ++i) out.logits[static_cast<size_t>(first + i)] = std::move(logits[static_cast<size_t>(i)]);
        first = last;
    }
    return out;
}

}  // namespace tfi

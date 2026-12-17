#include "model/transformer/execution.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <set>
#include <stdexcept>

#include "core/buffers.h"
#include "model/transformer/kv.h"
#include "model/transformer/impl.h"
#include "model/transformer/placement.h"

namespace tfi {

namespace {

// A contiguous segment or its selected local rows, keeping order and duplicates. Queries, keys
// and values are heads-first. This also separates a segment's final rows or logits.
Tensor take_rows(const Tensor& a, int64_t offset, int64_t n, const std::vector<int64_t>* pick, bool heads) {
    const int dim = heads ? 1 : 0;
    if (a.dim() <= dim || (heads && a.dim() != 3)) throw std::logic_error("forward: expected activation rows");
    const int64_t outer = heads ? a.shape[0] : 1, R = a.shape[dim], count = pick ? std::ssize(*pick) : n;
    if (offset + n > R) throw std::logic_error("forward: missing segment rows");
    Shape shape = a.shape;
    shape[dim] = count;
    Tensor out = detail::tensor_to_fill(std::move(shape));
    if (!count) return out;
    const int64_t width = a.numel() / (outer * R);
    for (int64_t h = 0; h < outer; ++h) {
        const float* src = a.ptr() + (h * R + offset) * width;
        float* dst = out.ptr() + h * count * width;
        if (!pick) std::copy_n(src, n * width, dst);
        else
            for (int64_t j = 0; j < count; ++j)
                std::copy_n(src + (*pick)[j] * width, width, dst + j * width);
    }
    return out;
}

bool per_row(const Intervention& e) {
    return e.length > 0 && (std::ssize(e.values) == std::ssize(e.rows) * e.length ||
                            (e.op == Intervention::Op::project && e.values.empty()));
}

// Both sets of rows are in the stack's coordinates, with no overlap. Their values travel with them.
bool combine(Intervention& a, const Intervention& b) {
    if (a.op != b.op || a.offset != b.offset || a.length != b.length || !per_row(a) ||
        a.values.empty() != b.values.empty() || a.basis != b.basis || a.complement != b.complement)
        return false;
    a.rows.insert(a.rows.end(), b.rows.begin(), b.rows.end());
    a.values.insert(a.values.end(), b.values.begin(), b.values.end());
    return true;
}

}  // namespace

// Keep an edit on a late segment out of earlier blocks, even when its filter
// matches every layer. Drop exact names before add_segments coalesces their rows.
void Hooks::from_layer(int64_t layer) {
    auto active = [layer](const std::string& n) { return n == "hook_final" || detail::hook_layer(n) >= layer; };
    std::erase_if(entries_, [&](const Entry& e) { return !e.name.empty() && !active(e.name); });
    for (Entry& e : entries_)
        if (e.name.empty())
            e.filter = [active, match = std::move(e.filter)](const std::string& n) {
                return active(n) && (!match || match(n));
            };
}

Hooks& Hooks::add_segments(const std::vector<const Hooks*>& per, const std::vector<int64_t>& offset,
                           const std::vector<int64_t>& len, int64_t rows, const std::vector<int64_t>* start) {
    if (per.size() != offset.size() || per.size() != len.size() || (start && start->size() != per.size()))
        throw std::logic_error("Hooks::add_segments: one hooks, offset and length per segment");
    // Only runs of independent named edits can move together. A callback, capture, mask, filter,
    // positional edit or a second edit in the same segment is an ordering barrier.
    size_t merge_from = entries_.size();
    for (size_t sg = 0; sg < per.size(); ++sg) {
        if (!per[sg]) continue;
        const int64_t off = offset[sg], n = len[sg];
        Hooks placed;  // interventions given positions, as rows of the segment
        const Hooks* own = per[sg];
        if (own->has_positions()) {
            placed = own->at_positions(start ? (*start)[sg] : 0, n);
            own = &placed;
        }
        const bool independent = own->entries_.size() == 1 && !own->entries_[0].name.empty() &&
                                 own->entries_[0].edit->op != Intervention::Op::mask &&
                                 own->entries_[0].edit->positions.empty();
        for (const Entry& e : own->entries_) {
            if ((e.edit && e.edit->op == Intervention::Op::mask) || e.positions) {  // positions: kept to the segment
                Entry m = e;
                m.segment = static_cast<int64_t>(sg);
                entries_.push_back(std::move(m));
            } else if (e.edit) {  // rows of the segment's (negative from its end): rows of the pass
                auto moved = std::make_shared<Intervention>(*e.edit);
                std::vector<int64_t> at;
                if (moved->rows.empty())
                    for (int64_t r = 0; r < n; ++r) at.push_back(off + r);
                for (int64_t q : moved->rows) {
                    const int64_t r = q < 0 ? q + n : q;
                    if (r < 0 || r >= n)
                        throw std::invalid_argument(
                            std::format("intervention: position {} of a sequence given {} tokens", q, n));
                    at.push_back(off + r);
                }
                moved->rows = std::move(at);
                if (independent && per_row(*moved)) {
                    bool merged = false;
                    for (size_t i = merge_from; i < entries_.size(); ++i) {
                        Entry& prev = entries_[i];
                        if (prev.name != e.name || !combine(*prev.edit, *moved)) continue;
                        merged = true;
                        break;
                    }
                    if (merged) continue;
                }
                Entry mapped = e;
                mapped.edit = std::move(moved);
                entries_.push_back(std::move(mapped));
            } else {  // a hook function, capture or store: on a copy of the segment's rows
                auto one = std::make_shared<Hooks>();
                one->entries_.push_back(e);
                const bool write = !e.capture && !e.store;
                entries_.push_back({e.filter,
                                    [one, off, n, rows, write](const std::string& name, Tensor& act) {
                                        const int dim = detail::heads_first_hook(name) ? 1 : 0;
                                        if (act.dim() <= dim || act.shape[dim] > rows)
                                            throw std::logic_error(name + ": not the batched pass's rows");
                                        const int64_t active = act.shape[dim];
                                        if (off >= active) return;  // this segment joins later
                                        Tensor part = take_rows(act, off, n, nullptr, dim == 1);
                                        const Shape shape = part.shape;
                                        one->run(name, part);
                                        if (!write) return;
                                        if (part.shape != shape)
                                            throw std::runtime_error(name + ": a hook changed the activation's shape");
                                        const int64_t outer = dim ? act.shape[0] : 1;
                                        const int64_t inner = act.numel() / (outer * active);
                                        for (int64_t o = 0; o < outer; ++o)
                                            std::copy_n(part.ptr() + o * n * inner, n * inner,
                                                        act.ptr() + (o * active + off) * inner);
                                    },
                                    !write});
            }
        }
        if (!independent) merge_from = entries_.size();
    }
    return *this;
}

namespace detail {

void Forward::layout() {
    const bool single = kind == Kind::sequence;
    if (segments.empty()) throw std::logic_error("forward: empty pass");
    const int64_t first = segments.front().layer;
    int64_t layer = first;
    if (single && segments.size() != 1) throw std::logic_error("forward: one segment expected");
    const StateUpdate update = rows.state.update;
    std::vector<bool> written;
    if (storage && !single && update != StateUpdate::discard) written.resize(caches.size());
    for (Segment& s : segments) {
        if (storage) {
            if (s.source < 0 || s.source >= std::ssize(caches)) throw std::out_of_range("forward: cache index");
            KVCache& c = caches[s.source];
            m.check_cache(c);
            if (!written.empty()) {
                if (written[s.source]) throw std::invalid_argument("forward: two writers for one cache region");
                written[s.source] = true;
            }
            if (update == StateUpdate::overwrite) {
                // The untouched blocks must already have KV at each repaired position.
                if (s.tokens || s.start < 0 || s.start > c.valid_ || s.len > c.len_ - s.start ||
                    (s.len > c.valid_ - s.start && s.layer > c.stale_from_))
                    throw std::invalid_argument("rerun_cached: repair stale rows in order from the affected block");
            } else if (update == StateUpdate::discard && !s.tokens) {
                // A residual patch may read a shorter prefix of an existing source.
                if (s.start > c.valid_) throw std::invalid_argument("forward: prefix exceeds valid cache");
            } else {
                if (s.layer != 0) throw std::logic_error("forward: append requires every block");
                if (c.valid_ != c.len_)
                    throw std::invalid_argument("forward_cached: replay or truncate stale positions before continuing");
                s.start = c.len_;
            }
            if (!single) rows.state.sources.push_back(s.source);
        }
        if (s.layer < layer || s.layer > m.cfg().n_layers || s.layer < 0 ||
            (s.layer == m.cfg().n_layers && (!single || storage)))
            throw std::out_of_range("forward: invalid layer join");
        if (s.start < 0 || s.len <= 0) throw std::invalid_argument("forward: invalid segment");
        if (s.tokens && (s.layer || s.len != std::ssize(*s.tokens)))
            throw std::logic_error("forward: tokens require a layer-zero segment of the same length");
        if (capture && !s.captured) throw std::logic_error("forward: missing activation destination");
        for (const auto* selection : {&s.pick, &s.capture_rows})
            if (*selection)
                for (int64_t r : **selection)
                    if (r < 0 || r >= s.len)
                        throw std::invalid_argument(std::format("forward: row {} of a segment of length {}", r, s.len));
        layer = s.layer;
        rows.add(s.start, s.len);
    }
    if (layer != first && kind != Kind::planned) throw std::logic_error("forward: joins need a planned batch");
    if (layer != first)
        for (const Segment& s : segments) rows.join.push_back(s.layer);
    rows.fp16 = m.weight_format() == WeightFormat::fp16;
    if (storage && rows.state.update != StateUpdate::discard)
        for (const Segment& s : segments) caches[s.source].half_ = rows.fp16;
}

Tensor Forward::input(const Hooks* hooks) const {
    const int64_t d = m.cfg().d_model;
    // Tokens enter at layer zero. Later entrants bring residuals, which do not
    // participate in the embedding hooks. Preserve the homogeneous fast paths.
    const auto first_residual = std::ranges::find_if(segments, [](const Segment& s) { return !s.tokens; });
    const size_t nt = static_cast<size_t>(first_residual - segments.begin());
    Tensor embedded;
    if (nt) {
        if (segments.size() == 1) return m.embed(*segments[0].tokens, hooks, segments[0].start);
        Tokens all;
        std::vector<int64_t> positions;
        const int64_t count = nt == segments.size() ? rows.rows() : rows.offset[nt];
        all.reserve(count);
        positions.reserve(count);
        for (const Segment& s : segments.first(nt)) {
            all.insert(all.end(), s.tokens->begin(), s.tokens->end());
            for (int64_t r = 0; r < s.len; ++r) positions.push_back(s.start + r);
        }
        embedded = m.embed_at(all, positions, hooks);
        if (nt == segments.size()) return embedded;
        if (embedded.shape != Shape{count, d})
            throw std::runtime_error("forward: a hook changed the embedded rows");
    }
    if (segments.size() == 1 && !segments[0].input && segments[0].own.shape == Shape{rows.rows(), d})
        return std::move(segments[0].own);
    Tensor x = tensor_to_fill({rows.rows(), d});
    if (nt) std::copy_n(embedded.ptr(), rows.offset[nt] * d, x.ptr());
    for (size_t i = nt; i < segments.size(); ++i) {
        const Segment& s = segments[i];
        if (s.tokens || (nt && !s.layer) || (!s.input && s.own.numel() != s.len * d))
            throw std::logic_error("forward: expected residual rows after token inputs");
        std::copy_n(s.input ? s.input : s.own.ptr(), s.len * d, x.ptr() + rows.offset[i] * d);
    }
    return x;
}

Tensor Forward::run() {
    layout();
    const Segment& first = segments.front();
    Hooks hooks;
    const Hooks* active = &hooks;
    if (kind == Kind::sequence && !storage) {
        rows.whole = true;
        if (first.layer < m.cfg().n_layers) rows.gpu = single_pass_gpu(m, first.layer, first.len);
    }
    if (kind == Kind::sequence && !first.capture_rows) {
        // Plain forward uses the caller's hooks in place. Full captures use the store
        // after any edits, retaining attention patterns and reusable cache buffers.
        if (first.tokens && shared && shared->has_positions()) hooks = shared->at_positions(first.start, first.len);
        else if (!storage && !first.captured) active = shared;
        else if (shared) hooks.extend(*shared);
        if (first.captured) hooks.add_store(capture, *first.captured);
    } else {
        if (shared) hooks.extend(*shared);
        auto collect = [&] {
            if (!capture) return;
            rows.capture = std::make_shared<CaptureRows>();
            rows.capture->segments = segments;
            rows.capture->entry = hooks.entries_.size();
            hooks.add_capture(
                [this](const std::string& name) { return !name.ends_with("hook_pattern") && capture(name); },
                [&](const std::string& name, Tensor& a) {
                    const bool heads = heads_first_hook(name);
                    for (size_t i = 0; i < segments.size(); ++i) {
                        const Segment& s = segments[i];
                        if (rows.offset[i] >= a.size(heads ? 1 : 0)) break;  // not joined yet
                        const auto* pick = s.capture_rows ? &*s.capture_rows : nullptr;
                        rows.capture->store(i, name, take_rows(a, rows.offset[i], s.len, pick, heads));
                    }
                });
        };
        // Prompt captures are shared hooks, before the prompt's edits. A job observes the edited rows.
        if (kind != Kind::planned) collect();
        std::vector<const Hooks*> per;
        std::vector<Hooks> local;
        if (patterns || !rows.join.empty()) local.reserve(segments.size());
        for (const Segment& s : segments) {
            const bool late = s.layer > first.layer && !s.hooks.empty();
            if (!patterns && !late) {
                per.push_back(s.hooks.empty() ? nullptr : &s.hooks);
                continue;
            }
            // Filters and capture closures belong to this pass. Never leave a
            // reference to its mutex or an old join layer in a reusable segment.
            Hooks& own = local.emplace_back(s.hooks);
            if (patterns) {
                std::vector<int64_t> at;
                if (s.capture_rows)
                    for (int64_t t : *s.capture_rows) at.push_back(s.start + t);
                else
                    for (int64_t t = 0; t < s.len; ++t) at.push_back(s.start + t);
                own.add_pattern_rows(
                    [this](const std::string& n) { return n.ends_with("hook_pattern") && capture(n); },
                    std::move(at), [this, dest = s.captured](const std::string& n, Tensor& a) {
                        std::scoped_lock lock(rows.capture->mutex);
                        (*dest)[n] = std::move(a);
                    });
            }
            if (s.layer > first.layer) own.from_layer(s.layer);
            per.push_back(&own);
        }
        hooks.add_segments(per, rows.offset, rows.len, rows.rows(), &rows.start);
        if (kind == Kind::planned) collect();
    }
    if (storage || kind == Kind::prompts) prepare_state(hooks);
    if (rows.capture && rows.gpu && std::ranges::any_of(segments, [](const Segment& s) {
            return s.capture_rows && std::ssize(*s.capture_rows) < s.len;
        })) {
        auto& plan = *rows.capture;
        for (size_t i = 0; i < segments.size(); ++i) {
            const Segment& s = segments[i];
            if (s.capture_rows)
                for (int64_t r : *s.capture_rows) plan.indices.push_back(rows.offset[i] + r);
            else
                for (int64_t r = 0; r < s.len; ++r) plan.indices.push_back(rows.offset[i] + r);
            plan.starts.push_back(std::ssize(plan.indices));
        }
    }
    Tensor x = input(active);
    if (rows.state.device && rows.state.update == StateUpdate::overwrite) {
        // A later hook can throw after earlier blocks have written their device slots. Even
        // then no continuation may observe a partially repaired position as valid.
        for (const Segment& s : segments) {
            KVCache& c = caches[s.source];
            c.invalidate(s.start, s.layer);
            c.cpu_len_ = std::min(c.cpu_len_, s.start);
        }
    }
    Tensor out = blocks(m, first.layer, std::move(x), rows, active, output, segments);
    commit_state();
    return out;
}

Tensor Forward::blocks(const TransformerModel& m, int64_t layer, Tensor x, const RowBatch& rows, const Hooks* hooks,
                       Output output, std::span<const Segment> segments) {
    if (layer < 0 || layer > m.cfg().n_layers || (layer == m.cfg().n_layers && !rows.whole))
        throw std::out_of_range("forward_rows: layer out of range");
    if (x.dim() != 2 || x.shape[1] != m.cfg().d_model || x.shape[0] != rows.rows())
        throw std::invalid_argument("forward_rows: residual must be (rows, d_model), got " + shape_str(x.shape));

    if (rows.stop >= 0) {
        if (rows.state.update != StateUpdate::discard || rows.stop > m.cfg().n_layers || !rows.join.empty())
            throw std::logic_error("forward: invalid capture range");
        // Skipped layers may still impose a context limit (dynamic RoPE or longrope).
        int64_t end = 0;
        for (const Segment& s : segments) end = std::max(end, s.start + s.len);
        for (int64_t i = rows.stop; i < m.cfg().n_layers; ++i) {
            const auto& c = m.layer_cfg(i);
            if (c.rope() && c.rope_scaling) check_rope_length(c, rope_table(c), end);
        }
        if (rows.stop > layer) m.run_rows(layer, std::move(x), rows, hooks);
        for (const Segment& s : segments) *s.result = Tensor({0, m.cfg().vocab_size});
        return {};
    }
    const bool logits = output == Output::logits;
    const bool prune = output == Output::last_logits || output == Output::last_final || output == Output::none;
    // Only a fused unembedding needs a global selection. The CPU retains the individual
    // multiply shapes of the original passes, including a zero-row result with no multiply.
    Tensor fused;
    std::vector<int64_t> select;
    const bool picked = rows.gpu && logits && std::ranges::any_of(segments, [](const Segment& s) {
        return s.pick.has_value();
    });
    if (picked)
        for (size_t i = 0; i < segments.size(); ++i) {
            const Segment& s = segments[i];
            if (s.pick)
                for (int64_t r : *s.pick) select.push_back(rows.offset[i] + r);
            else
                for (int64_t r = 0; r < s.len; ++r) select.push_back(rows.offset[i] + r);
        }
    x = m.run_rows(layer, std::move(x), rows, hooks, prune, logits ? &fused : nullptr, picked ? &select : nullptr);
    if (output == Output::none) return {};

    Tensor f;
    if (!fused.shape.empty()) final_softcap_(m.cfg(), fused);
    else {
        f = m.final_norm(x);
        if (output == Output::final_rows || output == Output::last_final) return f;
        if (output == Output::last_logits) return m.logits_from_final(f);
        hook(hooks, "hook_final", f);
    }
    int64_t offset = 0;
    for (size_t i = 0; i < segments.size(); ++i) {
        const Segment& s = segments[i];
        const int64_t n = s.pick ? std::ssize(*s.pick) : s.len;
        Tensor part;
        if (!fused.shape.empty()) {
            if (segments.size() == 1) part = std::move(fused);
            else part = take_rows(fused, offset, n, nullptr, false);
        } else if (!n) part = Tensor({0, m.cfg().vocab_size});
        else {
            Tensor local = segments.size() == 1 && !s.pick
                               ? std::move(f)
                               : take_rows(f, rows.offset[i], s.len, s.pick ? &*s.pick : nullptr, false);
            part = m.logits_from_final(local, &rows);
        }
        if (s.result) *s.result = std::move(part);
        else if (segments.size() == 1) return part;
        offset += n;
    }
    return {};
}

}  // namespace detail

Tensor TransformerModel::forward_rows_final(int64_t layer, Tensor x, const detail::RowBatch& batch,
                                            const Hooks* hooks) const {
    return detail::Forward::blocks(*this, layer, std::move(x), batch, hooks, detail::Output::final_rows);
}

Tensor TransformerModel::forward_rows(int64_t layer, Tensor x, const detail::RowBatch& batch,
                                      const Hooks* hooks) const {
    return detail::Forward::blocks(*this, layer, std::move(x), batch, hooks, detail::Output::last_logits);
}

namespace {
Tensor single_pass(const TransformerModel& m, detail::Segment s, const Hooks* hooks, bool last_only,
                   KVCache* cache = nullptr, NameFilter capture = {}) {
    if (last_only) s.pick = {s.len - 1};
    detail::Forward request{m, {&s, 1}, detail::Output::logits};
    request.kind = detail::Forward::Kind::sequence;
    request.shared = hooks;
    request.capture = std::move(capture);
    if (cache) request.use(*cache, s.tokens ? detail::StateUpdate::append : detail::StateUpdate::overwrite);
    return request.run();
}
}  // namespace

Tensor TransformerModel::forward(const Tokens& tokens, const Hooks* hooks, bool last_only) const {
    return single_pass(*this, {.len = std::ssize(tokens), .tokens = &tokens}, hooks, last_only);
}

Tensor TransformerModel::run_with_cache(const Tokens& tokens, ActivationCache& cache, NameFilter filter,
                                       const Hooks* hooks, bool last_only) const {
    return single_pass(*this, {.len = std::ssize(tokens), .tokens = &tokens, .captured = &cache},
                       hooks, last_only, nullptr, std::move(filter));
}

ActivationCache detail::capture_sequence(const TransformerModel& m, const Tokens& tokens,
                                         const std::vector<std::string>& points, int64_t pos) {
    ActivationCache cache;
    Segment s{.len = std::ssize(tokens), .tokens = &tokens, .captured = &cache};
    s.pick.emplace();  // No logits. Keep hook_final and the usual single-sequence placement.
    if (pos >= 0) s.capture_rows = {pos};
    const std::set<std::string> names(points.begin(), points.end());
    single_pass(m, std::move(s), nullptr, false, nullptr, [&](const std::string& n) { return names.contains(n); });
    return cache;
}

Tensor TransformerModel::forward_from(int64_t layer, Tensor x, const Hooks* hooks) const {
    if (x.dim() != 2 || x.shape[1] != cfg_.d_model)
        throw std::invalid_argument("forward_from: residual must be (T, d_model), got " + shape_str(x.shape));
    return single_pass(*this, {.len = x.shape[0], .own = std::move(x), .layer = layer}, hooks, false);
}

Tensor TransformerModel::forward_cached(const Tokens& tokens, KVCache& cache, const Hooks* hooks,
                                        bool last_only) const {
    return single_pass(*this, {.len = std::ssize(tokens), .tokens = &tokens}, hooks, last_only, &cache);
}

Tensor TransformerModel::rerun_cached(int64_t layer, int64_t pos, Tensor resid, KVCache& cache,
                                      const Hooks* hooks) const {
    if (layer < 0 || layer >= cfg_.n_layers)
        throw std::invalid_argument(std::format("rerun_cached: layer {} is not in 0..{}", layer, cfg_.n_layers - 1));
    if (resid.shape != Shape{1, cfg_.d_model}) throw std::invalid_argument("rerun_cached: resid must be (1, d_model)");
    return single_pass(*this, {.start = pos, .len = 1, .own = std::move(resid), .layer = layer}, hooks, false, &cache);
}

Tensor TransformerModel::rerun_final(int64_t pos, const Tensor& final_out, const KVCache& cache) const {
    if (pos < 0 || pos >= cache.valid_)
        throw std::invalid_argument(std::format("rerun_final: position {} is not in the cache", pos));
    if (final_out.shape != Shape{1, cfg_.d_model})
        throw std::invalid_argument("rerun_final: final_out must be (1, d_model)");
    check_cache(cache);
    detail::RowBatch rb;
    if (cache.gpu_ && cache.gpu_len_ > pos) {
        rb.gpu = cache.gpu_->gpu.get();
        rb.fp16 = format_ == WeightFormat::fp16;  // fp16 weights: fp16 multiplies on the GPU
        rb.whole = true;                          // on the GPU whatever the rows, as the pass was
    }
    return logits_from_final(final_out, rb.gpu ? &rb : nullptr);
}

}  // namespace tfi

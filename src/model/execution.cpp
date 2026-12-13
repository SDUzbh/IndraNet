#include "model/execution.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <stdexcept>

#include "core/buffers.h"
#include "model/model_impl.h"
#include "model/placement.h"

namespace tfi {

namespace {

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
                                        if (act.dim() <= dim || act.shape[dim] != rows)
                                            throw std::logic_error(name + ": not the batched pass's rows");
                                        const int64_t outer = dim ? act.shape[0] : 1;
                                        const int64_t inner = act.numel() / (outer * rows);
                                        Shape shape = act.shape;
                                        shape[dim] = n;
                                        Tensor part(shape);
                                        for (int64_t o = 0; o < outer; ++o)
                                            std::copy_n(act.ptr() + (o * rows + off) * inner, n * inner,
                                                        part.ptr() + o * n * inner);
                                        one->run(name, part);
                                        if (!write) return;
                                        if (part.shape != shape)
                                            throw std::runtime_error(name + ": a hook changed the activation's shape");
                                        for (int64_t o = 0; o < outer; ++o)
                                            std::copy_n(part.ptr() + o * n * inner, n * inner,
                                                        act.ptr() + (o * rows + off) * inner);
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
    if (segments.empty()) throw std::logic_error("forward: empty pass");
    const int64_t first = segments.front().layer;
    int64_t layer = first;
    for (const Segment& s : segments) {
        if (s.layer < layer || s.layer >= m.cfg().n_layers || s.layer < 0)
            throw std::out_of_range("forward: invalid layer join");
        if (s.start < 0 || s.len <= 0) throw std::invalid_argument("forward: invalid segment");
        if (s.tokens && (s.layer || s.len != std::ssize(*s.tokens)))
            throw std::logic_error("forward: tokens require a layer-zero segment of the same length");
        layer = s.layer;
        rows.add(s.start, s.len);
    }
    if (layer != first)
        for (const Segment& s : segments) rows.join.push_back(s.layer);
    rows.fp16 = m.weight_format() == WeightFormat::fp16;
}

Tensor Forward::input(const Hooks* hooks) const {
    const int64_t d = m.cfg().d_model;
    if (segments.front().tokens) {
        if (segments.size() == 1) return m.embed(*segments[0].tokens, hooks, segments[0].start);
        Tokens all;
        std::vector<int64_t> positions;
        all.reserve(rows.rows());
        positions.reserve(rows.rows());
        for (const Segment& s : segments) {
            if (!s.tokens) throw std::logic_error("forward: mixed tokens and residuals");
            all.insert(all.end(), s.tokens->begin(), s.tokens->end());
            for (int64_t r = 0; r < s.len; ++r) positions.push_back(s.start + r);
        }
        return m.embed_at(all, positions, hooks);
    }
    if (segments.size() == 1 && !segments[0].input && segments[0].own.shape == Shape{rows.rows(), d})
        return std::move(segments[0].own);
    Tensor x = tensor_to_fill({rows.rows(), d});
    for (size_t i = 0; i < segments.size(); ++i) {
        const Segment& s = segments[i];
        if (s.tokens || (!s.input && s.own.numel() != s.len * d))
            throw std::logic_error("forward: wrong residual size");
        std::copy_n(s.input ? s.input : s.own.ptr(), s.len * d, x.ptr() + rows.offset[i] * d);
    }
    return x;
}

// A contiguous segment or its selected local rows, keeping order and duplicates. Queries, keys
// and values are heads-first. This also separates a segment's final rows or logits.
static Tensor take_rows(const Tensor& a, int64_t offset, int64_t n, const std::vector<int64_t>* pick, bool heads) {
    const int dim = heads ? 1 : 0;
    if (a.dim() <= dim || (heads && a.dim() != 3)) throw std::logic_error("forward: expected activation rows");
    const int64_t outer = heads ? a.shape[0] : 1, R = a.shape[dim], count = pick ? std::ssize(*pick) : n;
    if (offset + n > R) throw std::logic_error("forward: missing segment rows");
    Shape shape = a.shape;
    shape[dim] = count;
    Tensor out = tensor_to_fill(std::move(shape));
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

Tensor Forward::run() {
    layout();
    Hooks hooks;
    std::vector<const Hooks*> per;
    for (const Segment& s : segments) per.push_back(s.hooks.empty() ? nullptr : &s.hooks);
    hooks.add_segments(per, rows.offset, rows.len, rows.rows(), &rows.start);
    std::mutex mu;  // captures may arrive from the GPU's delivery thread
    if (capture)
        hooks.add_capture(capture, [&](const std::string& name, Tensor& a) {
            const bool heads = heads_first_hook(name);
            for (size_t i = 0; i < segments.size(); ++i) {
                const Segment& s = segments[i];
                if (rows.offset[i] >= a.size(heads ? 1 : 0)) break;  // not joined yet
                Tensor part = take_rows(a, rows.offset[i], s.len, s.capture_rows, heads);
                std::scoped_lock lock(mu);
                (*s.captured)[name] = std::move(part);
            }
        });
    return blocks(m, segments.front().layer, input(&hooks), rows, &hooks, output);
}

Tensor Forward::blocks(const Model& m, int64_t layer, Tensor x, const RowBatch& rows, const Hooks* hooks, Output output) {
    if (layer < 0 || layer >= m.cfg().n_layers) throw std::out_of_range("forward_rows: layer out of range");
    if (x.dim() != 2 || x.shape[1] != m.cfg().d_model || x.shape[0] != rows.rows())
        throw std::invalid_argument("forward_rows: residual must be (rows, d_model), got " + shape_str(x.shape));
    x = m.run_rows(layer, std::move(x), rows, hooks, output != Output::final_rows);
    if (output == Output::none) return {};
    Tensor f = m.final_norm(x);
    if (output == Output::final_rows) return f;
    return m.logits_from_final(f);
}

}  // namespace detail

Tensor Model::forward_rows_final(int64_t layer, Tensor x, const detail::RowBatch& batch, const Hooks* hooks) const {
    return detail::Forward::blocks(*this, layer, std::move(x), batch, hooks, detail::Output::final_rows);
}

Tensor Model::forward_rows(int64_t layer, Tensor x, const detail::RowBatch& batch, const Hooks* hooks) const {
    return detail::Forward::blocks(*this, layer, std::move(x), batch, hooks, detail::Output::last_logits);
}

}  // namespace tfi

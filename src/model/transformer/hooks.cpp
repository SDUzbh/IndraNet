// Hook registration, intervention resolution, and mapping between segment and stacked rows.
#include "tfi/transformer.h"

#include <algorithm>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>

#include "core/buffers.h"
#include "model/transformer/impl.h"
#include "model/transformer/ops.h"
#include "support/parallel.h"

namespace tfi {

// --- hooks ---------------------------------------------------------------------

Hooks& Hooks::add(const std::string& name, HookFn fn) {
    entries_.push_back({[name](const std::string& n) { return n == name; }, std::move(fn), false});
    return *this;
}

Hooks& Hooks::add_filter(NameFilter filter, HookFn fn) {
    entries_.push_back({std::move(filter), std::move(fn), false});
    return *this;
}

Hooks& Hooks::add_capture(NameFilter filter, HookFn fn) {
    entries_.push_back({std::move(filter), std::move(fn), true});
    return *this;
}

Intervention Intervention::add(std::vector<float> v) {
    Intervention e;
    e.op = Op::add;
    e.length = std::ssize(v);
    e.values = std::move(v);
    return e;
}

Intervention Intervention::scale(float s) {
    Intervention e;
    e.op = Op::multiply;
    e.values = {s};
    return e;
}

Intervention Intervention::set_head(int64_t head, int64_t head_dim, std::vector<float> values,
                                    std::vector<int64_t> rows) {
    if (head < 0 || head_dim <= 0) throw std::invalid_argument("Intervention::set_head: a negative head or head size");
    Intervention e;
    e.op = Op::set;
    e.offset = head * head_dim;
    e.length = head_dim;
    e.values = values.empty() ? std::vector<float>{0.f} : std::move(values);
    e.rows = std::move(rows);
    return e;
}

Intervention Intervention::project(std::vector<float> basis, int64_t k, std::vector<float> targets, bool complement,
                                   std::vector<int64_t> rows) {
    if (k <= 0 || basis.empty() || std::ssize(basis) % k != 0)
        throw std::invalid_argument(
            std::format("Intervention::project: {} basis values for {} columns", basis.size(), k));
    Intervention e;
    e.op = Op::project;
    e.length = std::ssize(basis) / k;
    e.values = std::move(targets);
    e.rows = std::move(rows);
    e.basis = std::make_shared<const std::vector<float>>(std::move(basis));
    e.complement = complement;
    return e;
}

Intervention Intervention::mask(std::vector<std::array<int64_t, 4>> spans, std::vector<int64_t> heads) {
    Intervention e;
    e.op = Op::mask;
    e.spans = std::move(spans);
    e.heads = std::move(heads);
    return e;
}

void detail::masked_keys(const Intervention& e, int64_t start, int64_t len, int64_t H, std::vector<MaskedKeys>& out) {
    if (e.op != Intervention::Op::mask) throw std::logic_error("masked_keys: not a mask");
    for (int64_t h : e.heads)
        if (h < 0 || h >= H) throw std::invalid_argument(std::format("mask: head {} of {}", h, H));
    for (const auto& [q0, q1, k0, k1] : e.spans) {
        if (q0 < 0 || q1 <= q0 || k0 < 0 || k1 <= k0)
            throw std::invalid_argument(
                std::format("mask: the span ({}, {}, {}, {}): queries and keys from 0, each start before its end", q0,
                            q1, k0, k1));
        for (int64_t p = std::max(q0, start); p < std::min(q1, start + len); ++p) {
            if (k0 > p) continue;  // keys after the query have no weight
            const int64_t end = std::min(k1, p + 1);
            if (e.heads.empty())
                for (int64_t h = 0; h < H; ++h) out.push_back({p - start, h, k0, end});
            else
                for (int64_t h : e.heads) out.push_back({p - start, h, k0, end});
        }
    }
}

std::vector<detail::MaskedKeys> detail::masked_keys(const Hooks* hooks, const std::string& name, int64_t segment,
                                                    int64_t start, int64_t len, int64_t H) {
    std::vector<MaskedKeys> out;
    if (hooks)
        for (const Hooks::MaskStep& m : hooks->masks(name))
            if (m.segment < 0 || m.segment == segment) masked_keys(*m.mask, start, len, H, out);
    return out;
}

Hooks& Hooks::add_intervention(const std::string& name, Intervention edit) {
    add_intervention([name](const std::string& n) { return n == name; }, std::move(edit));
    entries_.back().name = name;
    return *this;
}

Hooks& Hooks::add_intervention(NameFilter filter, Intervention edit) {
    entries_.push_back({std::move(filter), nullptr, false, nullptr, std::make_shared<Intervention>(std::move(edit))});
    return *this;
}

Hooks& Hooks::add_store(NameFilter filter, ActivationCache& store) {
    entries_.push_back({std::move(filter), nullptr, true, &store});
    return *this;
}

Hooks& Hooks::add_pattern_rows(NameFilter filter, std::vector<int64_t> positions, HookFn fn) {
    for (int64_t p : positions)
        if (p < 0) throw std::invalid_argument(std::format("pattern rows: position {} (positions count from 0)", p));
    entries_.push_back({std::move(filter), std::move(fn), true, nullptr, nullptr, -1,
                        std::make_shared<const std::vector<int64_t>>(std::move(positions))});
    return *this;
}

Hooks& Hooks::extend(const Hooks& other) {
    entries_.insert(entries_.end(), other.entries_.begin(), other.entries_.end());
    return *this;
}

bool Hooks::has_positions() const {
    return std::ranges::any_of(entries_, [](const Entry& e) { return e.edit && !e.edit->positions.empty(); });
}

Hooks Hooks::at_positions(int64_t start, int64_t n) const {
    Hooks out;
    for (const Entry& e : entries_) {
        if (!e.edit || e.edit->positions.empty()) {
            out.entries_.push_back(e);
            continue;
        }
        if (!e.edit->rows.empty()) throw std::invalid_argument("intervention: both rows and positions given");
        auto at = std::make_shared<Intervention>(*e.edit);
        for (int64_t p : e.edit->positions) {
            if (p < 0) throw std::invalid_argument(std::format("intervention: position {}", p));
            if (p >= start && p < start + n) at->rows.push_back(p - start);
        }
        if (at->rows.empty()) continue;  // none of its positions in this pass
        Entry moved = e;
        moved.edit = std::move(at);
        out.entries_.push_back(std::move(moved));
    }
    return out;
}

// A store's entry for `name`: `act`'s values, in the entry's memory when the size matches.
static void store_copy(ActivationCache& store, const std::string& name, const Tensor& act) {
    Tensor& dst = store[name];
    if (dst.data.size() != act.data.size()) {  // memory of the size from the kept buffers (tfi::recycle), if any
        detail::keep_buffer(std::move(dst.data));
        dst.data = detail::take_buffer(act.data.size());
    }
    dst.shape = act.shape;
    dst.data.assign(act.data.begin(), act.data.end());
}

detail::ResolvedEdit detail::resolve_edit(const Intervention& e, const std::string& name, int64_t rows,
                                          int64_t width) {
    auto fail = [&](const std::string& why) {
        return std::invalid_argument(std::format("intervention at {}: {}", name, why));
    };
    if (name.ends_with("hook_pattern")) throw fail("hook_pattern takes only masks (Intervention::mask)");
    if (e.op == Intervention::Op::mask) throw fail("a mask goes at attn.hook_pattern only");
    if (e.offset < 0 || e.length < 0 || e.offset + e.length > width || e.offset > width)
        throw fail(std::format("values {} .. {} of a position's {}", e.offset, e.offset + e.length - 1, width));
    if (!e.positions.empty() && e.rows.empty())
        throw fail("positions (Intervention::positions) only in forward, forward_cached and the passes on them");
    ResolvedEdit r;
    r.length = e.length ? e.length : width - e.offset;
    std::vector<bool> seen(static_cast<size_t>(rows), false);
    for (int64_t q : e.rows) {
        const int64_t row = q < 0 ? q + rows : q;
        if (row < 0 || row >= rows) throw fail(std::format("position {} of {}", q, rows));
        if (seen[static_cast<size_t>(row)]) throw fail(std::format("position {} listed twice", q));
        seen[static_cast<size_t>(row)] = true;
        r.rows.push_back(row);
    }
    const int64_t n = std::ssize(e.values), edited = e.rows.empty() ? rows : std::ssize(e.rows);
    const int64_t listed = std::ssize(e.positions);  // given positions: a span's values for each, or one for all
    if (listed > 1 && edited < listed && r.length > 0 && n == listed * r.length)
        throw fail(std::format("values for each of {} positions, a pass running {} of them", listed, edited));
    if (e.op == Intervention::Op::project) {
        const int64_t nb = e.basis ? std::ssize(*e.basis) : 0;
        if (nb == 0 || r.length == 0 || nb % r.length != 0)
            throw fail(std::format("a basis of {} values for spans of {}", nb, r.length));
        r.k = nb / r.length;
        if (n == 0) r.values = ResolvedEdit::none;
        else if (n == r.length) r.values = ResolvedEdit::span;
        else if (n == edited * r.length) r.values = ResolvedEdit::per_row;
        else throw fail(std::format("{} targets for spans of {} at {} positions", n, r.length, edited));
        return r;
    }
    if (n == 1) r.values = ResolvedEdit::one;
    else if (n == r.length) r.values = ResolvedEdit::span;
    else if (n == edited * r.length) r.values = ResolvedEdit::per_row;
    else throw fail(std::format("{} values for spans of {} at {} positions", n, r.length, edited));
    return r;
}

namespace {
// An intervention made on the CPU, in place.
void apply_edit(const Intervention& e, const std::string& name, Tensor& act) {
    if (e.op == Intervention::Op::mask && name.ends_with("hook_pattern")) {
        // (H, rows, keys): rows are the last positions of the keys (a whole pass's, or a KV cache's new ones)
        if (act.dim() != 3 || act.shape[2] < act.shape[1])
            throw std::invalid_argument("intervention at " + name + ": not an attention pattern");
        const int64_t H = act.shape[0], R = act.shape[1], K = act.shape[2];
        std::vector<detail::MaskedKeys> keys;
        detail::masked_keys(e, K - R, R, H, keys);
        for (const detail::MaskedKeys& m : keys)
            std::fill(act.ptr() + (m.head * R + m.row) * K + m.k0, act.ptr() + (m.head * R + m.row) * K + m.k1, 0.f);
        return;
    }
    const bool heads = detail::heads_first_hook(name);
    if (act.dim() < (heads ? 3 : 1)) throw std::invalid_argument("intervention at " + name + ": no positions");
    const int64_t R = heads ? act.shape[1] : act.shape[0];
    const int64_t W = R ? act.numel() / R : 0, D = heads ? act.shape[2] : 0;
    const detail::ResolvedEdit r = detail::resolve_edit(e, name, R, W);
    const int64_t n = r.rows.empty() ? R : std::ssize(r.rows);
    auto at = [&](int64_t row, int64_t j) -> float& {
        const int64_t p = e.offset + j;  // the value's place in the position's values
        return act.data[heads ? ((p / D) * R + row) * D + p % D : row * W + p];
    };
    if (e.op == Intervention::Op::project) {  // c = Q^T (x - t); x - Q c, or with complement t + Q c
        const float* Q = e.basis->data();
        detail::side_by_side(n, [&](int64_t i) {  // positions apart
            std::vector<double> c(static_cast<size_t>(r.k));
            std::vector<float> x(static_cast<size_t>(r.length));
            const int64_t row = r.rows.empty() ? i : r.rows[static_cast<size_t>(i)];
            const float* t = r.values == detail::ResolvedEdit::none   ? nullptr
                             : r.values == detail::ResolvedEdit::span ? e.values.data()
                                                                      : e.values.data() + i * r.length;
            for (int64_t j = 0; j < r.length; ++j) x[static_cast<size_t>(j)] = at(row, j) - (t ? t[j] : 0.f);
            for (int64_t j = 0; j < r.length; ++j) {
                const double xj = x[static_cast<size_t>(j)];
                const float* q = Q + j * r.k;
                for (int64_t a = 0; a < r.k; ++a) c[static_cast<size_t>(a)] += q[a] * xj;
            }
            for (int64_t j = 0; j < r.length; ++j) {
                const float* q = Q + j * r.k;
                double u = 0;
                for (int64_t a = 0; a < r.k; ++a) u += q[a] * c[static_cast<size_t>(a)];
                float& v = at(row, j);
                v = e.complement ? (t ? t[j] : 0.f) + static_cast<float>(u) : v - static_cast<float>(u);
            }
        });
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        const int64_t row = r.rows.empty() ? i : r.rows[static_cast<size_t>(i)];
        for (int64_t j = 0; j < r.length; ++j) {
            float& x = at(row, j);
            const float v = e.values[r.values == detail::ResolvedEdit::one    ? 0
                                     : r.values == detail::ResolvedEdit::span ? j
                                                                             : i * r.length + j];
            x = e.op == Intervention::Op::add ? x + v : e.op == Intervention::Op::multiply ? x * v : v;
        }
    }
}
}  // namespace

void Hooks::run(const std::string& name, Tensor& act) const {
    for (const auto& e : entries_) {
        if (e.positions || (e.filter && !e.filter(name))) continue;
        if (e.store) store_copy(*e.store, name, act);
        else if (e.edit) apply_edit(*e.edit, name, act);
        else e.fn(name, act);
    }
}

void Hooks::run_owned(const std::string& name, Tensor&& act, size_t first, size_t last) const {
    last = std::min(last, entries_.size());
    size_t final_entry = last;  // the last entry that wants it: if a store, it takes it
    for (size_t i = first; i < last; ++i)
        if (!entries_[i].positions && (!entries_[i].filter || entries_[i].filter(name))) final_entry = i;
    const size_t taker = final_entry < last && entries_[final_entry].store ? final_entry : last;
    for (size_t i = first; i < last; ++i) {
        const Entry& e = entries_[i];
        if (e.positions || (e.filter && !e.filter(name))) continue;
        if (i == taker) {
            Tensor& dst = (*e.store)[name];
            detail::keep_buffer(std::move(dst.data));  // the entry it replaces, for later captures
            dst = std::move(act);
        }
        else if (e.store) store_copy(*e.store, name, act);
        else if (e.edit) apply_edit(*e.edit, name, act);
        else e.fn(name, act);
    }
}

void recycle(ActivationCache&& cache) {
    for (auto& [name, t] : cache) recycle(std::move(t));
    cache.clear();
}

Tensor* Hooks::store_entry(const std::string& name, size_t n, size_t first, size_t last) const {
    last = std::min(last, entries_.size());
    const Entry* only = nullptr;
    for (size_t i = first; i < last; ++i) {
        if (entries_[i].positions || (entries_[i].filter && !entries_[i].filter(name))) continue;
        if (only) return nullptr;
        only = &entries_[i];
    }
    if (!only || !only->store) return nullptr;
    const auto it = only->store->find(name);
    return it != only->store->end() && it->second.data.size() == n ? &it->second : nullptr;
}

std::optional<std::vector<Hooks::DeviceStep>> Hooks::device_steps(const std::string& name) const {
    std::vector<DeviceStep> steps;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& e = entries_[i];
        if (e.positions || (e.filter && !e.filter(name))) continue;
        if (!e.capture && !e.edit) return std::nullopt;
        steps.push_back({i, e.edit.get()});
    }
    return steps;
}

std::vector<Hooks::MaskStep> Hooks::masks(const std::string& name) const {
    std::vector<MaskStep> out;
    for (const auto& e : entries_)
        if (e.edit && e.edit->op == Intervention::Op::mask && (!e.filter || e.filter(name)))
            out.push_back({e.edit.get(), e.segment});
    return out;
}

bool Hooks::matches_unmasked(const std::string& name) const {
    for (const auto& e : entries_)
        if (!(e.edit && e.edit->op == Intervention::Op::mask) && !e.positions && (!e.filter || e.filter(name)))
            return true;
    return false;
}

std::vector<Hooks::PatternRowsStep> Hooks::pattern_rows(const std::string& name) const {
    std::vector<PatternRowsStep> out;
    for (const auto& e : entries_)
        if (e.positions && (!e.filter || e.filter(name))) out.push_back({e.positions.get(), &e.fn, e.segment});
    return out;
}

bool Hooks::matches(const std::string& name) const {
    for (const auto& e : entries_)
        if (!e.positions && (!e.filter || e.filter(name))) return true;
    return false;
}

bool Hooks::changes(const std::string& name) const {
    for (const auto& e : entries_)
        if (!e.capture && !e.positions && (!e.filter || e.filter(name))) return true;
    return false;
}

// A contiguous segment or its selected local rows, keeping order and duplicates. Queries, keys
// and values are heads-first. This also separates a segment's final rows or logits.
Tensor detail::take_rows(const Tensor& a, int64_t offset, int64_t n, const std::vector<int64_t>* pick, bool heads) {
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
                                        Tensor part = detail::take_rows(act, off, n, nullptr, dim == 1);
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

}  // namespace tfi

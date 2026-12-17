#include "model/transformer/kv.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <format>
#include <string_view>

#include "model/transformer/execution.h"
#include "model/transformer/impl.h"
#include "model/transformer/placement.h"
#include "support/half.h"
#include "support/settings.h"

namespace tfi {

namespace {
// Keys or values rounded to fp16 values in place, clamped to fp16's finite range: what a KV cache kept in
// fp16 holds (as the GPU's round_half does).
void round_to_half_(Tensor& t) {
    for (float& v : t.data) v = detail::half_to_float(detail::float_to_half(std::clamp(v, -65504.f, 65504.f)));
}
// Which layer's keys or values a hook point name is ("blocks.<l>.attn.hook_k" / "hook_v"), read from the
// name without building strings (every pass of a cached step asks at each hook point); layer -1: neither.
struct KVHook {
    int64_t layer = -1;
    bool value = false;
};
KVHook kv_hook(std::string_view n) {
    const bool value = n.ends_with(".attn.hook_v");
    if (!value && !n.ends_with(".attn.hook_k")) return {};
    return {detail::hook_layer(n), value};
}

void add_kv_rounding(Hooks& h, int64_t layers) {
    h.add_filter(
        [layers](const std::string& n) {
            const int64_t l = kv_hook(n).layer;
            return l >= 0 && l < layers;
        },
        [](const std::string&, Tensor& a) { round_to_half_(a); });
}
// Floats a KV slot needs for n values: n, or for fp16 values half that.
int64_t kv_floats(bool half, int64_t n) { return half ? (n + 1) / 2 : n; }
// Positions [from, to) of a CPU cache layer (H, c, D: float32 f, or for an fp16 cache fp16 bits h) into a GPU
// buffer (H, Tp, D) at position base + j, copied as they are (both copies hold the cache's type).
void upload_rows(detail::Gpu::Buffer& buffer, bool half, const float* f, const uint16_t* bits, int64_t H, int64_t c, int64_t D,
                 int64_t Tp, int64_t base, int64_t from, int64_t to) {
    const int64_t n = (to - from) * D;
    for (int64_t h = 0; h < H; ++h) {
        const int64_t src = (h * c + from) * D, at = (h * Tp + base + from) * D;
        if (half) std::copy_n(bits + src, n, reinterpret_cast<uint16_t*>(buffer.data()) + at);
        else std::copy_n(f + src, n, buffer.data() + at);
    }
}

}  // namespace

KVCache::KVCache(const KVCache& o) {
    o.sync_cpu();
    k_ = o.k_;
    v_ = o.v_;
    len_ = cpu_len_ = o.len_;
    valid_ = o.valid_;
    stale_from_ = o.stale_from_;
    half_ = o.half_;
}

KVCache& KVCache::operator=(const KVCache& o) {
    if (this == &o) return *this;
    o.sync_cpu();
    k_ = o.k_;
    v_ = o.v_;
    len_ = cpu_len_ = o.len_;
    valid_ = o.valid_;
    stale_from_ = o.stale_from_;
    half_ = o.half_;
    gpu_.reset();
    region_ = gpu_len_ = 0;
    return *this;
}

void KVCache::clear() {
    k_.clear();
    v_.clear();
    len_ = valid_ = cpu_len_ = gpu_len_ = 0;  // the GPU's buffers stay, for the next sequence
}

void KVCache::truncate(int64_t n) {
    if (n < 0 || n > len_) throw std::out_of_range(std::format("KVCache::truncate: {} is not in 0..{}", n, len_));
    if (n == 0) return clear();
    len_ = n;  // later positions are overwritten as the sequence continues, on either side
    valid_ = std::min(valid_, n);
    cpu_len_ = std::min(cpu_len_, n);
    gpu_len_ = std::min(gpu_len_, n);
}

void KVCache::invalidate(int64_t pos, int64_t layer) {
    stale_from_ = valid_ == len_ ? layer : std::min(stale_from_, layer);
    valid_ = pos;
}

void KVCache::shapes(const TransformerModel& m) {
    if (!k_.empty()) return;
    for (int64_t l = 0; l < m.cfg().n_layers; ++l) {
        const ModelConfig& c = m.layer_cfg(l);
        k_.push_back(Store{.H = c.kv_heads(), .D = c.head_dim()});
        v_.push_back(Store{.H = c.kv_heads(), .D = c.head_dim()});
    }
}

void KVCache::reserve_cpu(int64_t n) const {
    for (int pass = 0; pass < 2; ++pass)
        for (Store& t : pass ? v_ : k_) {
            if (n <= t.cap) continue;
            // geometrically, with room after a prompt, so that appending one position at a time stays linear
            const int64_t grown = std::max({n + std::max<int64_t>(16, n / 2), 2 * t.cap});
            auto regrow = [&](auto& old) {
                std::remove_reference_t<decltype(old)> g(static_cast<size_t>(t.H * grown * t.D));
                for (int64_t h = 0; h < t.H; ++h)
                    std::copy(old.begin() + h * t.cap * t.D, old.begin() + (h * t.cap + cpu_len_) * t.D,
                              g.begin() + h * grown * t.D);
                old = std::move(g);
            };
            if (half_) regrow(t.h);
            else regrow(t.f);
            t.cap = grown;
        }
}

void KVCache::put(Store& s, const Tensor& src, int64_t offset, int64_t n, int64_t at) const {
    for (int64_t h = 0; h < s.H; ++h) {
        const float* from = src.ptr() + (h * src.shape[1] + offset) * s.D;
        const int64_t to = (h * s.cap + at) * s.D;
        if (half_) detail::floats_to_halves(from, s.h.data() + to, n * s.D);  // fp16 values already (add_kv_rounding)
        else std::copy_n(from, n * s.D, s.f.data() + to);
    }
}

detail::KVRef KVCache::ref(int64_t layer, bool values) const {
    const Store& s = (values ? v_ : k_).at(static_cast<size_t>(layer));
    detail::KVRef r;
    if (half_) r.h = s.h.data();
    else r.f = s.f.data();
    r.H = s.H;
    r.T = s.cap;
    r.D = s.D;
    return r;
}

int64_t KVCache::clamped() const {
    if (!half_ || len_ == 0) return 0;
    sync_cpu();
    int64_t n = 0;
    for (int pass = 0; pass < 2; ++pass)
        for (const Store& s : pass ? v_ : k_)
            for (int64_t h = 0; h < s.H; ++h) {
                const uint16_t* p = s.h.data() + h * s.cap * s.D;
                for (int64_t i = 0; i < len_ * s.D; ++i) n += (p[i] & 0x7fff) == 0x7bff;  // +-65504
            }
    return n;
}

void KVCache::sync_cpu() const {
    if (cpu_len_ >= len_) return;
    if (!gpu_ || gpu_len_ < len_) throw std::logic_error("KVCache: positions held on neither side");
    reserve_cpu(len_);
    const int64_t Tp = gpu_->positions(), base = gpu_->base(region_);
    for (size_t l = 0; l < k_.size(); ++l) {
        const int64_t H = k_[l].H, c = k_[l].cap, D = k_[l].D;
        for (int64_t h = 0; h < H; ++h) {
            const int64_t from = (h * Tp + base + cpu_len_) * D, n = (len_ - cpu_len_) * D, to = (h * c + cpu_len_) * D;
            if (gpu_->half) {  // fp16 on both sides: copied as they are
                const uint16_t* gk = reinterpret_cast<const uint16_t*>(gpu_->layers[l].k->data()) + from;
                const uint16_t* gv = reinterpret_cast<const uint16_t*>(gpu_->layers[l].v->data()) + from;
                std::copy_n(gk, n, k_[l].h.data() + to);
                std::copy_n(gv, n, v_[l].h.data() + to);
            } else {
                float* dk = k_[l].f.data() + to;
                float* dv = v_[l].f.data() + to;
                const float* gk = gpu_->layers[l].k->data();
                const float* gv = gpu_->layers[l].v->data();
                std::copy_n(gk + from, n, dk);
                std::copy_n(gv + from, n, dv);
            }
        }
    }
    cpu_len_ = len_;
}

namespace {
std::atomic<int> g_check_kv{-1};  // -1: TFI_CHECK_KV decides
}  // namespace

void detail::set_check_kv(bool on) { g_check_kv = on ? 1 : 0; }
void detail::set_kv_side_by_side(int64_t values) {
    if (values > 0) set_knob(Knob::kv_side_by_side, static_cast<double>(values));
    else reset_knob(Knob::kv_side_by_side);
}

void KVCache::check() const {
    if (g_check_kv.load() < 0) {
        const char* e = std::getenv("TFI_CHECK_KV");
        g_check_kv = e && *e && std::string(e) != "0" ? 1 : 0;
    }
    if (g_check_kv.load() == 0) return;
    if (valid_ > len_ || cpu_len_ > len_ || gpu_len_ > len_ || std::max(cpu_len_, gpu_len_) != len_)
        throw std::logic_error(
            std::format("KVCache: up-to-date prefixes {} (CPU), {} (GPU) for {} positions", cpu_len_, gpu_len_, len_));
    const int64_t both = std::min(cpu_len_, gpu_len_);
    if (!gpu_ || both == 0) return;
    const int64_t Tp = gpu_->positions(), base = gpu_->base(region_);
    for (size_t l = 0; l < k_.size(); ++l) {
        const int64_t H = k_[l].H, c = k_[l].cap, D = k_[l].D;
        for (int64_t h = 0; h < H; ++h) {
            const int64_t from = (h * Tp + base) * D, to = h * c * D, n = both * D;
            bool same;
            if (gpu_->half) {  // bit for bit
                const uint16_t* gk = reinterpret_cast<const uint16_t*>(gpu_->layers[l].k->data()) + from;
                const uint16_t* gv = reinterpret_cast<const uint16_t*>(gpu_->layers[l].v->data()) + from;
                same = std::equal(gk, gk + n, k_[l].h.data() + to) && std::equal(gv, gv + n, v_[l].h.data() + to);
            } else {
                const float* gk = gpu_->layers[l].k->data() + from;
                const float* gv = gpu_->layers[l].v->data() + from;
                same = std::equal(gk, gk + n, k_[l].f.data() + to) && std::equal(gv, gv + n, v_[l].f.data() + to);
            }
            if (!same) throw std::logic_error(std::format("KVCache: the CPU and GPU copies differ in layer {}", l));
        }
    }
}

Tensor KVCache::read(int64_t layer, bool values) const {
    sync_cpu();
    if (layer < 0 || layer >= std::ssize(k_))
        throw std::out_of_range(
            std::format("KVCache: no layer {}{}", layer, (k_.empty() ? " (the cache is empty)" : "")));
    const detail::KVRef r = ref(layer, values);
    Tensor out({r.H, len_, r.D});
    for (int64_t h = 0; h < r.H; ++h) {  // positions [0, len_) of each head, as float32 (fp16 values widened exactly)
        if (r.h) detail::halves_to_floats(r.h + h * r.T * r.D, out.ptr() + h * len_ * r.D, len_ * r.D);
        else std::copy(r.f + h * r.T * r.D, r.f + (h * r.T + len_) * r.D, out.ptr() + h * len_ * r.D);
    }
    return out;
}
Tensor KVCache::keys(int64_t layer) const { return read(layer, false); }
Tensor KVCache::values(int64_t layer) const { return read(layer, true); }

void KVCache::prefix_refs(std::vector<detail::LayerKV>& layers) const {
    sync_cpu();
    layers.reserve(k_.size());
    for (int64_t l = 0; l < std::ssize(k_) && len_; ++l) layers.push_back({ref(l, false), ref(l, true)});
}

void TransformerModel::check_cache(const KVCache& cache) const {
    const int64_t L = cfg_.n_layers;
    if (cache.len_) {  // the cache must be this model's: a tensor per layer, each with the layer's heads
        bool ok = std::ssize(cache.k_) == L;
        for (int64_t l = 0; ok && l < L; ++l)
            ok = cache.k_[l].H == layer_cfgs_[l].kv_heads() && cache.k_[l].D == layer_cfgs_[l].head_dim();
        if (!ok) throw std::invalid_argument("forward_cached: the cache holds another model's keys and values");
    }
    // fp16 values for a model with fp16 weights; a cache keeps the precision of its first step.
    const bool half = format_ == WeightFormat::fp16;
    if ((cache.len_ || !cache.k_.empty()) && cache.half_ != half)
        throw std::invalid_argument(
            std::format("forward_cached: the cache holds {} keys and values; this model's are {}",
                        (cache.half_ ? "fp16" : "float32"), (half ? "fp16" : "float32")));
}

namespace detail {

void Forward::use(KVCache& cache, StateUpdate update) {
    caches = {&cache, 1};
    storage = &cache.gpu_;
    rows.state.update = update;
}

void Forward::use(KVBatch& batch, StateUpdate update) {
    caches = batch.caches_;
    storage = &batch.gpu_;
    if (update == StateUpdate::discard) prepare = batch.prepare_.get();
    room = batch.room_;
    rows.state.update = update;
}

void LayerKV::check_fp32(int64_t heads, int64_t width) const {
    if (!k.f || !v.f || k.H != heads || k.D != width || v.H != k.H || v.T != k.T || v.D != k.D)
        throw std::invalid_argument("forward_rows: prefix keys / values must be float32 (Hkv, T, D) for every layer");
}

std::shared_ptr<GpuKV> Forward::allocate(const TransformerModel& m, std::vector<int64_t> starts, bool half,
                                         int64_t first) {
    auto device = std::make_shared<GpuKV>();
    device->gpu = m.gpu_.gpu;
    device->half = half;
    device->starts = std::move(starts);
    device->layers.resize(m.cfg().n_layers);
    for (int64_t l = first; l < m.cfg().n_layers; ++l) {
        const ModelConfig& c = m.layer_cfg(l);
        const int64_t n = kv_floats(half, c.kv_heads() * device->positions() * c.head_dim());
        device->layers[l] = {device->gpu->buffer(n), device->gpu->buffer(n)};
    }
    return device;
}

std::shared_ptr<GpuKV> Forward::observed(const TransformerModel& m, std::span<const LayerKV> prefix, int64_t first) {
    const int64_t T = prefix[first].k.T;
    for (int64_t l = first; l < m.cfg().n_layers; ++l) {
        const auto& c = m.layer_cfg(l);
        prefix[l].check_fp32(c.kv_heads(), c.head_dim());
        if (prefix[l].k.T != T || T <= 0) throw std::invalid_argument("run_job: inconsistent baseline lengths");
    }
    // Observations are float32 even for half-weight models. They already have the
    // device's head-major layout, and live rows must not acquire cache rounding.
    auto device = allocate(m, {0, T}, false, first);
    for (int64_t l = first; l < m.cfg().n_layers; ++l) {
        const auto& [k, v] = prefix[l];
        const int64_t n = k.H * T * k.D;
        std::copy_n(k.f, n, device->layers[l].k->data());
        std::copy_n(v.f, n, device->layers[l].v->data());
    }
    return device;
}

// Single and batched device copies have the same regions, upload rules and validity.
// Reserve the full batch (including sequences sitting this pass out), upload only active histories.
void Forward::prepare_device() {
    auto& device = *storage;
    const bool fresh = !device || device->gpu.get() != rows.gpu || device->half != rows.fp16 ||
                       device->starts.size() != caches.size() + 1;
    std::vector<int64_t> need;
    for (const KVCache& c : caches) need.push_back(c.len_);
    if (rows.state.update == StateUpdate::append)
        for (const Segment& s : segments) need[s.source] += s.len;
    bool grow = fresh;
    for (size_t i = 0; !grow && i < need.size(); ++i) grow = need[i] > device->room(i);
    if (grow) {
        for (const KVCache& c : caches) c.sync_cpu();
        std::vector<int64_t> starts{0};
        for (size_t i = 0; i < need.size(); ++i) {
            const int64_t n = need[i], hint = i < room.size() ? room[i] : 0;
            int64_t cap = hint >= n ? hint : n + std::max<int64_t>(256, n / 2);
            if (!fresh) cap = std::max(cap, (kind == Kind::sequence ? 2 : 1) * device->room(i));
            starts.push_back(starts.back() + cap);
        }
        // Publish only after all allocations succeed. A concurrent suffix may still
        // be reading the previous storage through its own StateView.
        device = allocate(m, std::move(starts), rows.fp16, 0);
        for (size_t i = 0; i < caches.size(); ++i) {
            caches[i].gpu_ = device;
            caches[i].region_ = i;
            caches[i].gpu_len_ = 0;
        }
    }
    for (const Segment& s : segments) {
        KVCache& c = caches[s.source];
        if (c.gpu_len_ == c.len_) continue;
        // A repair also needs the position itself at unchanged earlier layers, and any later
        // rows retained for replay. Whenever the GPU lacks rows, the CPU has all of them.
        for (int64_t l = 0; l < m.cfg().n_layers; ++l) {
            auto upload = [&](Gpu::Buffer& buffer, const KVCache::Store& src) {
                upload_rows(buffer, device->half, src.f.data(), src.h.data(), src.H, src.cap, src.D, device->positions(),
                            device->base(s.source), c.gpu_len_, c.len_);
            };
            upload(*device->layers[l].k, c.k_[l]);
            upload(*device->layers[l].v, c.v_[l]);
        }
        c.gpu_len_ = c.len_;
    }
    rows.state.device = device;
}

// Select placement before adding storage hooks. A first step with an arbitrary pattern hook
// can still be a whole pass. Later such steps use rectangular attention on the CPU.
void Forward::prepare_state(Hooks& hooks) {
    const bool single = kind == Kind::sequence;
    const int64_t L = m.cfg().n_layers;
    bool pattern = false;
    for (int64_t l = 0; single && l < L && !hooks.empty() && !pattern; ++l)
        pattern = hooks.matches_unmasked(layer_prefix(l) + "attn.hook_pattern");
    const bool fresh = single && caches.front().empty();
    rows.gpu = pattern ? nullptr : cached_pass_gpu(m, rows.rows(), fresh);
    rows.fused = rows.gpu != nullptr;
    // Only preparing the mirrors mutates a shared prefix. Callbacks, GPU recording,
    // execution and capture delivery all run outside this lock.
    std::unique_lock<std::mutex> lock;
    if (prepare) lock = std::unique_lock(*prepare);
    if (rows.fused) {
        rows.round_kv = rows.fp16;
        if (storage) prepare_device();
        return;
    }
    if (fresh) {
        rows.whole = true;
        rows.gpu = single_pass_gpu(m, 0, rows.rows());
    } else if (storage) {
        rows.cached = single;
        rows.state.host.resize(caches.size());
        for (const Segment& s : segments) {
            auto& prefix = rows.state.host[s.source];
            if (prefix.empty()) caches[s.source].prefix_refs(prefix);
        }
    }
    // Even a discarded suffix must attend to K/V at the cache's precision.
    if (rows.fp16) add_kv_rounding(hooks, L);
    if (rows.state.update == StateUpdate::discard) return;
    k.resize(L);
    v.resize(L);
    hooks.add_capture(
        [first = segments.front().layer, L](const std::string& name) {
            const int64_t l = kv_hook(name).layer;
            return l >= first && l < L;
        },
        [this](const std::string& name, Tensor& act) {
            const KVHook kv = kv_hook(name);
            (kv.value ? v : k)[kv.layer] = act;
        });
}

void Forward::commit_state() {
    if (!storage) return;
    const StateUpdate update = rows.state.update;
    const int64_t first = segments.front().layer, L = m.cfg().n_layers;
    if (update == StateUpdate::discard) {
        std::unique_lock<std::mutex> lock;
        if (prepare) lock = std::unique_lock(*prepare);
        for (const Segment& s : segments) caches[s.source].check();
        return;
    }
    if (!rows.state.device) {
        // Validate every layer before making any part of the pass visible.
        for (int64_t l = first; l < L; ++l) {
            const Shape want{m.layer_cfg(l).kv_heads(), rows.rows_at(l), m.layer_cfg(l).head_dim()};
            if (k[l].shape != want || v[l].shape != want)
                throw std::runtime_error(std::format("forward_cached: {}attn's keys or values are not {}",
                                                     layer_prefix(l), shape_str(want)));
        }
    }
    for (size_t i = 0; i < segments.size(); ++i) {
        const Segment& s = segments[i];
        KVCache& c = caches[s.source];
        c.shapes(m);
        const int64_t end = s.start + s.len;
        if (rows.state.device) {
            c.cpu_len_ = std::min(c.cpu_len_, s.start);
            c.gpu_len_ = std::max(c.len_, end);
        } else {
            c.reserve_cpu(end);
            for (int64_t l = s.layer; l < L; ++l) {
                c.put(c.k_[l], k[l], rows.offset[i], s.len, s.start);
                c.put(c.v_[l], v[l], rows.offset[i], s.len, s.start);
            }
            c.gpu_len_ = std::min(c.gpu_len_, s.start);
            c.cpu_len_ = std::max(c.len_, end);
        }
        if (update == StateUpdate::append) c.len_ = end;
        else if (!rows.state.device) c.invalidate(s.start, s.layer);
        c.valid_ = end;
        c.check();
    }
}

}  // namespace detail
}  // namespace tfi

// GPU matrix multiplies through Metal Performance Shaders (see gpu.h).
#include "gpu.h"

#ifdef TFI_USE_ACCELERATE

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#if !defined(__MAC_26_0)
#error "macOS builds need the macOS 26 SDK (Xcode 26): the GPU code uses Metal 4"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace tfi {
namespace detail {

namespace {
constexpr int64_t kDefaultMinRows = 256;  // tuned on an M5 Pro
constexpr size_t kPoolFloor = size_t(256) << 20;  // free buffers a pass ending may always leave pooled (Gpu::Seq)
constexpr double kDefaultMinWork = 6e10;  // tuned on an M5 Pro (models of 1-85M parameters)
std::atomic<int64_t> g_min_rows{0};
std::atomic<double> g_min_work{0};
}  // namespace

int64_t gpu_min_rows() {
    if (gpu_only()) return 1;  // GPU-only: no threshold
    const int64_t r = g_min_rows.load();
    return r > 0 ? r : kDefaultMinRows;
}
void set_gpu_min_rows(int64_t rows) { g_min_rows = rows; }
double gpu_min_work() {
    if (gpu_only()) return 0;  // GPU-only: no threshold
    const double w = g_min_work.load();
    return w > 0 ? w : kDefaultMinWork;
}
void set_gpu_min_work(double multiply_adds) { g_min_work = multiply_adds; }
namespace {
std::atomic<bool> g_attn_tensor{true};
std::atomic<int64_t> g_split_dispatches{0}, g_split_chunks{0};  // Gpu::Seq::split_counts
std::atomic<bool> g_half_outputs{true};
std::atomic<int64_t> g_half_written{0}, g_f32_skipped{0};  // Gpu::Seq::half_output_counts
}  // namespace
void set_gpu_attention_tensor(bool on) { g_attn_tensor = on; }
void set_gpu_half_outputs(bool on) { g_half_outputs = on; }

// Kernels of Gpu::Seq, compiled when first needed. The math is src/support/vmath.h's (same polynomials),
// so GPU and CPU agree to float rounding.
const char* const kKernelSource = R"(
#include <metal_stdlib>
using namespace metal;

static float pow2i(int n) { return as_type<float>((n + 127) << 23); }

static float vexp(float x) {
    const float xc = x > -104.f ? (x < 88.8f ? x : 88.8f) : -104.f;
    const float n = (xc * 1.44269504088896341f + 12582912.f) - 12582912.f;
    const float r = (xc - n * 0.693359375f) - n * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.f;
    const int ni = int(n), h = ni / 2;
    float y = p * pow2i(h) * pow2i(ni - h);
    y = x > 88.7228394f ? INFINITY : y;
    y = x < -103.98f ? 0.f : y;
    return x != x ? x : y;
}

static float verf(float x) {
    const float a = fabs(x);
    const float s = x * x;
    float p = -6.37348276e-4f;
    p = p * s + 5.06145647e-3f;
    p = p * s + -2.68091038e-2f;
    p = p * s + 1.12828925e-1f;
    p = p * s + -3.76125902e-1f;
    p = p * s + 1.12837911f;
    const float small = x * p;
    const float ac = a < 4.f ? a : 4.f;
    const float t = 1.f / (1.f + ac);
    float q = -0.514288127f;
    q = q * t + 1.09394825f;
    q = q * t + -0.410534561f;
    q = q * t + -0.74236536f;
    q = q * t + 0.463124543f;
    q = q * t + 0.528218627f;
    q = q * t + 0.567896247f;
    q = q * t + -0.000157813804f;
    const float big = 1.f - vexp(-ac * ac) * q;
    const float y = a < 0.84375f ? small : (x < 0.f ? -big : big);
    return x != x ? x : y;
}

static float vtanh(float x) {
    const float a = fabs(x);
    const float s = x * x;
    float p = -5.69752231e-3f;
    p = p * s + 2.06303075e-2f;
    p = p * s + -5.37358634e-2f;
    p = p * s + 1.33313656e-1f;
    p = p * s + -3.33332747e-1f;
    p = p * s + 1.f;
    const float small = x * p;
    const float ac = a < 10.f ? a : 10.f;
    const float big = 1.f - 2.f / (vexp(2.f * ac) + 1.f);
    const float y = a < 0.625f ? small : (x < 0.f ? -big : big);
    return x != x ? x : y;
}

// An output that a half-precision multiply reads next, written straight as fp16 (`half_out` below): the value
// as fp16, and `flag` set for one that fp16 can't hold (or NaN), as half_k would.
static void put_half(device half* h, ulong i, float v, device atomic_uint* flag) {
    h[i] = half(v);
    if (!(fabs(v) <= 65504.f)) atomic_store_explicit(flag, 1u, memory_order_relaxed);
}

// GpuAct order: relu, gelu, gelu_tanh, silu, tanh, relu2.
static float act(float v, int kind, float k) {
    switch (kind) {
        case 0: return v > 0 ? v : 0.f;
        case 1: return 0.5f * v * (1.f + verf(v * 0.70710678118654752440f));
        case 2: return 0.5f * v * (1.f + vtanh(k * (v + 0.044715f * v * v * v)));
        case 3: return v / (1.f + vexp(-v));
        case 4: return vtanh(v);
        default: return v > 0 ? v * v : 0.f;
    }
}

// d act(v) / dv, as detail::activation_grad_.
static float act_grad(float v, int kind, float k) {
    switch (kind) {
        case 0: return v > 0 ? 1.f : 0.f;
        case 1: return 0.5f * (1.f + verf(v * 0.70710678118654752440f)) + v * 0.398942280401432678f * vexp(-0.5f * v * v);
        case 2: {
            const float th = vtanh(k * (v + 0.044715f * v * v * v));
            return 0.5f * (1.f + th) + 0.5f * v * (1.f - th * th) * k * (1.f + 3.f * 0.044715f * v * v);
        }
        case 3: {
            const float s = 1.f / (1.f + vexp(-v));
            return s * (1.f + v * (1.f - s));
        }
        case 4: {
            const float th = vtanh(v);
            return 1.f - th * th;
        }
        default: return v > 0 ? 2.f * v : 0.f;
    }
}

// half_out: also write the result as fp16 to `h` (put_half); skip_f32: and not as float32 (nothing reads it).
struct ActArgs { uint n; int kind; float k; uint half_out, skip_f32; };

kernel void act_bwd_k(device const float* dpost [[buffer(0)]], device const float* pre [[buffer(1)]],
                      device float* dpre [[buffer(2)]], constant ActArgs& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) dpre[i] = dpost[i] * act_grad(pre[i], a.kind, a.k);
}

kernel void glu_bwd_k(device const float* dpost [[buffer(0)]], device const float* pre [[buffer(1)]],
                      device const float* up [[buffer(2)]], device float* dpre [[buffer(3)]], device float* dup [[buffer(4)]],
                      constant ActArgs& a [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    const float p = pre[i], g = dpost[i];
    dpre[i] = (g * up[i]) * act_grad(p, a.kind, a.k);
    dup[i] = g * act(p, a.kind, a.k);
}

kernel void act_k(device float* x [[buffer(0)]], constant ActArgs& a [[buffer(1)]], device half* h [[buffer(2)]],
                  device atomic_uint* flag [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    const float v = act(x[i], a.kind, a.k);
    if (a.skip_f32 == 0) x[i] = v;
    if (a.half_out != 0) put_half(h, i, v, flag);
}

kernel void glu_k(device float* g [[buffer(0)]], device const float* u [[buffer(1)]], constant ActArgs& a [[buffer(2)]],
                  device half* h [[buffer(3)]], device atomic_uint* flag [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    const float v = act(g[i], a.kind, a.k) * u[i];
    if (a.skip_f32 == 0) g[i] = v;
    if (a.half_out != 0) put_half(h, i, v, flag);
}

kernel void add_k(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]],
                  constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = a[i] + b[i];
}

kernel void copy_k(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = x[i];
}

// y (S, d): for each segment of T consecutive rows of x, the sum of its rows first .. last - 1.
struct SegSumArgs { uint T, first, last, d; };
kernel void segment_sum_k(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                          constant SegSumArgs& a [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    device const float* col = x + ulong(at.y) * a.T * a.d + at.x;
    float t = 0;
    for (uint r = a.first; r < a.last; ++r) t += col[ulong(r) * a.d];
    y[at.y * a.d + at.x] = t;
}

// rows of keys or values (rows, heads * D) into a cache (heads, cap, D) at positions start, start + 1, ...
struct KvArgs { uint rows, heads, D, cap, start; };
template <typename PT>
kernel void kv_append_kt(device const float* src [[buffer(0)]], device PT* dst [[buffer(1)]], constant KvArgs& a [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= a.rows * a.heads * a.D) return;
    const uint d = i % a.D, t = i / a.D, g = t % a.heads, r = t / a.heads;
    dst[(ulong(g) * a.cap + a.start + r) * a.D + d] = PT(src[i]);
}
template [[host_name("kv_append_k")]] kernel decltype(kv_append_kt<float>) kv_append_kt<float>;
template [[host_name("kv_append_k_h")]] kernel decltype(kv_append_kt<half>) kv_append_kt<half>;

// x = x rounded to fp16 (clamped to its finite range), in place: what a KV cache kept in fp16 will hold,
// before attention reads it, so that every position's keys and values are the same rounded values.
kernel void round_half_k(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] = float(half(clamp(x[i], -65504.0f, 65504.0f)));
}

struct BiasArgs { uint n, cols; };

kernel void bias_k(device float* y [[buffer(0)]], device const float* b [[buffer(1)]], constant BiasArgs& a [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < a.n) y[i] += b[i % a.cols];
}

// fp16 copy of x for a half-precision multiply; flags any value outside fp16's range (or NaN).
kernel void half_k(device const float* x [[buffer(0)]], device half* h [[buffer(1)]], device atomic_uint* flag [[buffer(2)]],
                   constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float v = x[i];
    h[i] = half(v);
    if (!(fabs(v) <= 65504.f)) atomic_store_explicit(flag, 1u, memory_order_relaxed);
}

// Sum over the threadgroup; every thread gets the same value (summed in the same order).
static float tg_sum(float v, threadgroup float* part, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.f;
    for (uint i = 0; i < nsg; ++i) t += part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

struct NormArgs { uint d; float eps; uint layernorm; uint has_b; uint half_out, skip_f32; };  // as ActArgs

static float tg_max(float v, threadgroup float* part, uint lane, uint sg, uint nsg) {
    v = simd_max(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = -INFINITY;
    for (uint i = 0; i < nsg; ++i) t = max(t, part[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// RoPE, rotate-half, out of place (inverse: the transpose, RoPE's backward pass), with cos and sin times
// `scale` (RoPE scaling's attention factor; 1 otherwise): one thread per (row, head, i < half).
struct RopeArgs { uint heads, D, nhalf, n, inverse; float scale; };
kernel void rope_k(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], device const float* inv [[buffer(2)]],
                   device const uint* meta [[buffer(3)]], constant RopeArgs& a [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    if (t >= a.n) return;
    const uint i = t % a.nhalf, rh = t / a.nhalf;  // rh = row * heads + head
    const uint row = rh / a.heads;
    const float ang = float(meta[4 * row]) * inv[i];
    const float c = precise::cos(ang) * a.scale, s = (a.inverse != 0 ? -precise::sin(ang) : precise::sin(ang)) * a.scale;
    device const float* v = x + ulong(rh) * a.D;
    device float* o = y + ulong(rh) * a.D;
    const float x1 = v[i], x2 = v[i + a.nhalf];
    o[i] = x1 * c - x2 * s;
    o[i + a.nhalf] = x2 * c + x1 * s;
}

// The values of each head that RoPE leaves alone (rot <= j < D): copied, one thread each.
struct PassArgs { uint D, rot, n; };
kernel void rope_pass_k(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant PassArgs& a [[buffer(2)]],
                        uint t [[thread_position_in_grid]]) {
    if (t >= a.n) return;
    const uint w = a.D - a.rot, rh = t / w, j = a.rot + t % w;
    y[ulong(rh) * a.D + j] = x[ulong(rh) * a.D + j];
}

// Causal attention, one threadgroup per (row, head): the row's allowed keys in tiles of 1024 with a
// running softmax (max m, sum l), the weighted values accumulated per dimension (at most 4 per thread).
// half_out, skip_f32: z as ActArgs says.
struct AttnArgs { uint H, Hkv, D, Tp, window, has_slopes, has_lse, has_kbase; float scale, cap; uint half_out, skip_f32; };
// The attention kernels read earlier positions' keys and values (pk, pv) as PT: float, or half for a KV
// cache kept in fp16 (the _h variants). Written once, instantiated for both.
#define ATTN_K_PARAMS(PT) device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]], device float* z [[buffer(3)]], device const PT* pk [[buffer(4)]], device const PT* pv [[buffer(5)]], device const uint* meta [[buffer(6)]], device const float* slopes [[buffer(7)]], constant AttnArgs& a [[buffer(8)]], device float* lse [[buffer(9)]], device const uint* kbase [[buffer(10)]], device half* zh [[buffer(11)]], device atomic_uint* flag [[buffer(12)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tg [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]
template <typename PT>
kernel void attn_kt(ATTN_K_PARAMS(PT)) {
    threadgroup float qs[512];
    threadgroup float ss[1024];
    threadgroup float part[32];
    const uint D = a.D, r = tgid / a.H, h = tgid % a.H, g = h / (a.H / a.Hkv);
    const uint pos = meta[4 * r], start = meta[4 * r + 1], off = meta[4 * r + 2];
    const uint kb = a.has_kbase != 0 ? kbase[r] : 0;  // where the row's sequence starts in pk / pv (batched caches)
    device const float* qr = q + (ulong(r) * a.H + h) * D;
    for (uint d = tid; d < D; d += tg) qs[d] = qr[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lo = (a.window != 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
    const float slope = a.has_slopes != 0 ? slopes[h] : 0.f;
    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint c0 = lo; c0 <= pos; c0 += 1024) {
        const uint n = min(1024u, pos + 1 - c0);
        float cmax = -INFINITY;
        for (uint jj = tid; jj < n; jj += tg) {
            const uint j = c0 + jj;
            float s = 0.f;
            if (j < start) {
                device const PT* kr = pk + (ulong(g) * a.Tp + kb + j) * D;
                for (uint d = 0; d < D; ++d) s += qs[d] * float(kr[d]);
            } else {
                device const float* kr = k + (ulong(off + j - start) * a.Hkv + g) * D;
                for (uint d = 0; d < D; ++d) s += qs[d] * kr[d];
            }
            s *= a.scale;
            if (a.cap != 0.f) s = a.cap * vtanh(s / a.cap);
            if (slope != 0.f) s += -slope * float(pos - j);
            ss[jj] = s;
            cmax = max(cmax, s);
        }
        cmax = tg_max(cmax, part, lane, sg, nsg);
        const float mnew = max(m, cmax), keep = m == -INFINITY ? 0.f : vexp(m - mnew);
        float lsum = 0.f;
        for (uint jj = tid; jj < n; jj += tg) {
            const float p = vexp(ss[jj] - mnew);
            ss[jj] = p;
            lsum += p;
        }
        lsum = tg_sum(lsum, part, lane, sg, nsg);
        l = l * keep + lsum;
        uint t = 0;
        for (uint d = tid; d < D; d += tg, ++t) {
            float s = acc[t] * keep;
            for (uint jj = 0; jj < n; ++jj) {
                const uint j = c0 + jj;
                s += ss[jj] * (j < start ? float(pv[(ulong(g) * a.Tp + kb + j) * D + d]) : v[(ulong(off + j - start) * a.Hkv + g) * D + d]);
            }
            acc[t] = s;
        }
        m = mnew;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ulong z0 = (ulong(r) * a.H + h) * D;
    uint t = 0;
    for (uint d = tid; d < D; d += tg, ++t) {
        const float o = acc[t] / l;
        if (a.skip_f32 == 0) z[z0 + d] = o;
        if (a.half_out != 0) put_half(zh, z0 + d, o, flag);
    }
    if (a.has_lse != 0 && tid == 0) lse[ulong(r) * a.H + h] = m + log(l);
}
template [[host_name("attn_k")]] kernel void attn_kt<float>(ATTN_K_PARAMS(float));
template [[host_name("attn_k_h")]] kernel void attn_kt<half>(ATTN_K_PARAMS(half));

// Split-key attention for few rows over many keys (a generated token's pass): the row's allowed keys
// in chunks of kSplitKeys (Gpu::Seq::kSplitKeys), one threadgroup per (row, head, chunk), each writing its
// chunk's max m, sum l and weighted values (D) to `part`; attn_combine_k merges each (row, head)'s chunks
// into z. The same scores, masks and softmax as attn_k, so many threadgroups share a long context instead
// of one.
constant uint kSplitKeys = 256;
#define ATTN_SPLIT_PARAMS(PT) device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]], device float* part [[buffer(3)]], device const PT* pk [[buffer(4)]], device const PT* pv [[buffer(5)]], device const uint* meta [[buffer(6)]], device const float* slopes [[buffer(7)]], constant AttnArgs& a [[buffer(8)]], constant uint& nsplit [[buffer(9)]], device const uint* kbase [[buffer(10)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tg [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]
template <typename PT>
kernel void attn_split_kt(ATTN_SPLIT_PARAMS(PT)) {
    threadgroup float qs[512];
    threadgroup float ss[kSplitKeys];
    threadgroup float red[32];
    const uint D = a.D, split = tgid % nsplit, rh = tgid / nsplit, r = rh / a.H, h = rh % a.H, g = h / (a.H / a.Hkv);
    const uint pos = meta[4 * r], start = meta[4 * r + 1], off = meta[4 * r + 2];
    const uint kb = a.has_kbase != 0 ? kbase[r] : 0;  // where the row's sequence starts in pk / pv (batched caches)
    const uint lo = (a.window != 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
    const uint c0 = lo + split * kSplitKeys;
    device float* out = part + ulong(tgid) * (D + 2);
    if (c0 > pos) {  // past this row's keys: an empty chunk
        if (tid == 0) {
            out[0] = -INFINITY;
            out[1] = 0.f;
        }
        return;
    }
    device const float* qr = q + (ulong(r) * a.H + h) * D;
    for (uint d = tid; d < D; d += tg) qs[d] = qr[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float slope = a.has_slopes != 0 ? slopes[h] : 0.f;
    const uint n = min(kSplitKeys, pos + 1 - c0);
    float cmax = -INFINITY;
    for (uint jj = tid; jj < n; jj += tg) {
        const uint j = c0 + jj;
        float sc = 0.f;
        if (j < start) {
            device const PT* kr = pk + (ulong(g) * a.Tp + kb + j) * D;
            for (uint d = 0; d < D; ++d) sc += qs[d] * float(kr[d]);
        } else {
            device const float* kr = k + (ulong(off + j - start) * a.Hkv + g) * D;
            for (uint d = 0; d < D; ++d) sc += qs[d] * kr[d];
        }
        sc *= a.scale;
        if (a.cap != 0.f) sc = a.cap * vtanh(sc / a.cap);
        if (slope != 0.f) sc += -slope * float(pos - j);
        ss[jj] = sc;
        cmax = max(cmax, sc);
    }
    cmax = tg_max(cmax, red, lane, sg, nsg);
    float lsum = 0.f;
    for (uint jj = tid; jj < n; jj += tg) {
        const float p = vexp(ss[jj] - cmax);
        ss[jj] = p;
        lsum += p;
    }
    lsum = tg_sum(lsum, red, lane, sg, nsg);  // (its barriers also make every ss visible)
    for (uint d = tid; d < D; d += tg) {
        float acc = 0.f;
        for (uint jj = 0; jj < n; ++jj) {
            const uint j = c0 + jj;
            acc += ss[jj] * (j < start ? float(pv[(ulong(g) * a.Tp + kb + j) * D + d]) : v[(ulong(off + j - start) * a.Hkv + g) * D + d]);
        }
        out[2 + d] = acc;
    }
    if (tid == 0) {
        out[0] = cmax;
        out[1] = lsum;
    }
}
template [[host_name("attn_split_k")]] kernel void attn_split_kt<float>(ATTN_SPLIT_PARAMS(float));
template [[host_name("attn_split_k_h")]] kernel void attn_split_kt<half>(ATTN_SPLIT_PARAMS(half));

// attn_split_k's chunks of one (row, head) per threadgroup: rescaled to the largest max, summed, into z.
kernel void attn_combine_k(device const float* part [[buffer(0)]], device float* z [[buffer(1)]], constant AttnArgs& a [[buffer(2)]],
                           constant uint& nsplit [[buffer(3)]], device half* zh [[buffer(4)]],
                           device atomic_uint* flag [[buffer(5)]], uint rh [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint tg [[threads_per_threadgroup]]) {
    const uint D = a.D, stride = D + 2;
    device const float* p = part + ulong(rh) * nsplit * stride;
    float m = -INFINITY;
    for (uint c = 0; c < nsplit; ++c) m = max(m, p[c * stride]);
    float l = 0.f;
    for (uint c = 0; c < nsplit; ++c)
        if (p[c * stride] != -INFINITY) l += p[c * stride + 1] * vexp(p[c * stride] - m);
    const ulong z0 = ulong(rh) * D;
    for (uint d = tid; d < D; d += tg) {
        float acc = 0.f;
        for (uint c = 0; c < nsplit; ++c)
            if (p[c * stride] != -INFINITY) acc += p[c * stride + 2 + d] * vexp(p[c * stride] - m);
        const float o = acc / l;
        if (a.skip_f32 == 0) z[z0 + d] = o;
        if (a.half_out != 0) put_half(zh, z0 + d, o, flag);
    }
}

// Attention's backward pass, from dz and what the forward pass kept: q, k, v, z and each (row,
// head)'s log-sum-exp of its scores (lse), so that the pattern is recomputed instead of stored. With
// p = exp(score - lse), dp = dz . v and delta = dz . z (= sum of p dp):
// dscore = p (dp - delta) x the softcap's derivative x scale; dq = sum over keys of dscore k,
// dk = sum over queries of dscore q, dv = sum over queries of p dz. No earlier positions (Tp = 0).
// meta has 4 uint32 per row: position, segment start (0), segment's first row, segment's rows.

// delta of each (row, head): one thread each.
kernel void attn_delta_k(device const float* dz [[buffer(0)]], device const float* z [[buffer(1)]], device float* delta [[buffer(2)]],
                         constant uint2& a [[buffer(3)]], uint t [[thread_position_in_grid]]) {  // a: D, rows * H
    if (t >= a.y) return;
    device const float* x = dz + ulong(t) * a.x;
    device const float* y = z + ulong(t) * a.x;
    float s = 0.f;
    for (uint d = 0; d < a.x; ++d) s += x[d] * y[d];
    delta[t] = s;
}

// The score of query row i (position pos_i, head h) and key j (position pos_j) as the forward pass
// computed it from raw = q . k, and the derivative of the softcap (1 when there is none).
static float attn_score(float raw, constant AttnArgs& a, float slope, uint pos_i, uint pos_j, thread float& dcap) {
    float s = raw * a.scale;
    dcap = 1.f;
    if (a.cap != 0.f) {
        const float th = vtanh(s / a.cap);
        s = a.cap * th;
        dcap = 1.f - th * th;
    }
    if (slope != 0.f) s += -slope * float(pos_i - pos_j);
    return s;
}

// One whole sequence (rows at positions 0..T-1): the attention pattern P (H, T, T) from q, k and the
// forward pass's lse, as Model::attend's hook_pattern (entries a row may not attend to are 0), one
// thread per entry; and z (T, H D) = P v, one thread per value.
kernel void attn_pattern_k(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* lse [[buffer(2)]],
                           device const float* slopes [[buffer(3)]], constant AttnArgs& a [[buffer(4)]], device float* P [[buffer(5)]],
                           constant uint& T [[buffer(6)]], uint t [[thread_position_in_grid]]) {
    if (t >= a.H * T * T) return;
    const uint j = t % T, i = (t / T) % T, h = t / (T * T), g = h / (a.H / a.Hkv);
    const uint lo = (a.window != 0 && i + 1 > a.window) ? i + 1 - a.window : 0;
    float p = 0.f;
    if (j <= i && j >= lo) {
        device const float* qr = q + (ulong(i) * a.H + h) * a.D;
        device const float* kr = k + (ulong(j) * a.Hkv + g) * a.D;
        float raw = 0.f;
        for (uint d = 0; d < a.D; ++d) raw += qr[d] * kr[d];
        float dcap;
        p = vexp(attn_score(raw, a, a.has_slopes != 0 ? slopes[h] : 0.f, i, j, dcap) - lse[ulong(i) * a.H + h]);
    }
    P[t] = p;
}
kernel void attn_apply_k(device const float* P [[buffer(0)]], device const float* v [[buffer(1)]], device float* z [[buffer(2)]],
                         constant AttnArgs& a [[buffer(3)]], constant uint& T [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    if (t >= T * a.H * a.D) return;
    const uint d = t % a.D, h = (t / a.D) % a.H, i = t / (a.D * a.H), g = h / (a.H / a.Hkv);
    device const float* pr = P + (ulong(h) * T + i) * T;
    float s = 0.f;
    for (uint j = 0; j < T; ++j) s += pr[j] * v[(ulong(j) * a.Hkv + g) * a.D + d];
    z[t] = s;
}

// Attention's backward pass from an explicit pattern P (H, T, T) of one whole sequence, z = P v, as grad.cpp's
// attention_backward takes it (a hook may have edited P, masked entries included): dP = dz v^T at every entry,
// one thread each (also hook_pattern's gradient); the scores' gradient dS = P (dP - delta) x the softcap's
// derivative where P != 0 x scale; then dq = dS k (attn_apply_k), dk = dS^T q and dv = P^T dz (attn_apply_t_k).
kernel void attn_dpattern_k(device const float* dz [[buffer(0)]], device const float* v [[buffer(1)]],
                            device float* dP [[buffer(2)]], constant AttnArgs& a [[buffer(3)]],
                            constant uint& T [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    if (t >= a.H * T * T) return;
    const uint j = t % T, i = (t / T) % T, h = t / (T * T), g = h / (a.H / a.Hkv);
    device const float* x = dz + (ulong(i) * a.H + h) * a.D;
    device const float* y = v + (ulong(j) * a.Hkv + g) * a.D;
    float s = 0.f;
    for (uint d = 0; d < a.D; ++d) s += x[d] * y[d];
    dP[t] = s;
}
kernel void attn_dscore_k(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                          device const float* P [[buffer(2)]], device const float* dP [[buffer(3)]],
                          device const float* delta [[buffer(4)]], device float* dS [[buffer(5)]],
                          constant AttnArgs& a [[buffer(6)]], constant uint& T [[buffer(7)]],
                          uint t [[thread_position_in_grid]]) {
    if (t >= a.H * T * T) return;
    const uint j = t % T, i = (t / T) % T, h = t / (T * T), g = h / (a.H / a.Hkv);
    const float p = P[t];
    float ds = p * (dP[t] - delta[ulong(i) * a.H + h]);
    if (a.cap != 0.f && p != 0.f) {
        device const float* qr = q + (ulong(i) * a.H + h) * a.D;
        device const float* kr = k + (ulong(j) * a.Hkv + g) * a.D;
        float raw = 0.f;
        for (uint d = 0; d < a.D; ++d) raw += qr[d] * kr[d];
        const float th = vtanh(raw * a.scale / a.cap);
        ds *= 1.f - th * th;
    }
    dS[t] = ds * a.scale;
}
// out (T, Hkv D): out[j, g] = sum over kv head g's query heads h and rows i of M[h, i, j] x[i, h], a thread
// per value.
kernel void attn_apply_t_k(device const float* M [[buffer(0)]], device const float* x [[buffer(1)]],
                           device float* out [[buffer(2)]], constant AttnArgs& a [[buffer(3)]],
                           constant uint& T [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    if (t >= T * a.Hkv * a.D) return;
    const uint d = t % a.D, g = (t / a.D) % a.Hkv, j = t / (a.D * a.Hkv), rep = a.H / a.Hkv;
    float s = 0.f;
    for (uint h = g * rep; h < (g + 1) * rep; ++h)
        for (uint i = 0; i < T; ++i) s += M[(ulong(h) * T + i) * T + j] * x[(ulong(i) * a.H + h) * a.D + d];
    out[t] = s;
}

// dq: one threadgroup per (row, head), its keys in tiles of 1024 (as attn_k).
kernel void attn_bwd_dq_k(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
                          device const float* dz [[buffer(3)]], device const float* lse [[buffer(4)]], device const float* delta [[buffer(5)]],
                          device const uint* meta [[buffer(6)]], device const float* slopes [[buffer(7)]], constant AttnArgs& a [[buffer(8)]],
                          device float* dq [[buffer(9)]],
                          uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tg [[threads_per_threadgroup]]) {
    threadgroup float qs[512];
    threadgroup float gs[512];
    threadgroup float ds[1024];
    const uint D = a.D, r = tgid / a.H, h = tgid % a.H, g = h / (a.H / a.Hkv);
    const uint pos = meta[4 * r], off = meta[4 * r + 2];
    for (uint d = tid; d < D; d += tg) {
        qs[d] = q[(ulong(r) * a.H + h) * D + d];
        gs[d] = dz[(ulong(r) * a.H + h) * D + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lo = (a.window != 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
    const float slope = a.has_slopes != 0 ? slopes[h] : 0.f;
    const float L = lse[ulong(r) * a.H + h], dl = delta[ulong(r) * a.H + h];
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint c0 = lo; c0 <= pos; c0 += 1024) {
        const uint n = min(1024u, pos + 1 - c0);
        for (uint jj = tid; jj < n; jj += tg) {
            const uint j = c0 + jj;
            device const float* kr = k + (ulong(off + j) * a.Hkv + g) * D;
            device const float* vr = v + (ulong(off + j) * a.Hkv + g) * D;
            float raw = 0.f, dp = 0.f;
            for (uint d = 0; d < D; ++d) {
                raw += qs[d] * kr[d];
                dp += gs[d] * vr[d];
            }
            float dcap;
            const float p = vexp(attn_score(raw, a, slope, pos, j, dcap) - L);
            ds[jj] = p * (dp - dl) * dcap * a.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint t = 0;
        for (uint d = tid; d < D; d += tg, ++t) {
            float s = acc[t];
            for (uint jj = 0; jj < n; ++jj) s += ds[jj] * k[(ulong(off + c0 + jj) * a.Hkv + g) * D + d];
            acc[t] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint t = 0;
    for (uint d = tid; d < D; d += tg, ++t) dq[(ulong(r) * a.H + h) * D + d] = acc[t];
}

// dk, dv: one threadgroup per (key row, kv head), over the query heads that share it and the
// segment's later rows that attend to it, in tiles of 1024.
kernel void attn_bwd_dkv_k(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
                           device const float* dz [[buffer(3)]], device const float* lse [[buffer(4)]], device const float* delta [[buffer(5)]],
                           device const uint* meta [[buffer(6)]], device const float* slopes [[buffer(7)]], constant AttnArgs& a [[buffer(8)]],
                           device float* dk [[buffer(9)]], device float* dv [[buffer(10)]],
                           uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tg [[threads_per_threadgroup]]) {
    threadgroup float ks[512];
    threadgroup float vs[512];
    threadgroup float ps[1024];
    threadgroup float ds[1024];
    const uint D = a.D, r = tgid / a.Hkv, g = tgid % a.Hkv, rep = a.H / a.Hkv;
    const uint pos = meta[4 * r], off = meta[4 * r + 2], len = meta[4 * r + 3];
    for (uint d = tid; d < D; d += tg) {
        ks[d] = k[(ulong(r) * a.Hkv + g) * D + d];
        vs[d] = v[(ulong(r) * a.Hkv + g) * D + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint hi = len;  // query positions pos..hi-1 attend to this key
    if (a.window != 0) hi = min(hi, pos + a.window);
    float ak[4] = {0.f, 0.f, 0.f, 0.f}, av[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint h = g * rep; h < (g + 1) * rep; ++h) {
        const float slope = a.has_slopes != 0 ? slopes[h] : 0.f;
        for (uint c0 = pos; c0 < hi; c0 += 1024) {
            const uint n = min(1024u, hi - c0);
            for (uint ii = tid; ii < n; ii += tg) {
                const ulong qh = ulong(off + c0 + ii) * a.H + h;
                device const float* qr = q + qh * D;
                device const float* gr = dz + qh * D;
                float raw = 0.f, dp = 0.f;
                for (uint d = 0; d < D; ++d) {
                    raw += qr[d] * ks[d];
                    dp += gr[d] * vs[d];
                }
                float dcap;
                const float p = vexp(attn_score(raw, a, slope, c0 + ii, pos, dcap) - lse[qh]);
                ps[ii] = p;
                ds[ii] = p * (dp - delta[qh]) * dcap * a.scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint t = 0;
            for (uint d = tid; d < D; d += tg, ++t) {
                float sk = ak[t], sv = av[t];
                for (uint ii = 0; ii < n; ++ii) {
                    const ulong qh = ulong(off + c0 + ii) * a.H + h;
                    sk += ds[ii] * q[qh * D + d];
                    sv += ps[ii] * dz[qh * D + d];
                }
                ak[t] = sk;
                av[t] = sv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint t = 0;
    for (uint d = tid; d < D; d += tg, ++t) {
        dk[(ulong(r) * a.Hkv + g) * D + d] = ak[t];
        dv[(ulong(r) * a.Hkv + g) * D + d] = av[t];
    }
}


// Tiled causal attention on the matrix units (flash attention), for head sizes that are multiples of 8 up to
// 128: one threadgroup of kAttnSG simdgroups per block of up to 8 kAttnSG consecutive query rows of one segment,
// for one head; simdgroup i takes rows 8i..8i+7, its queries held in registers. Each tile of AK keys and values
// is loaded once into threadgroup memory for all the block's rows, and the scores (Q K^T) and outputs (P V) are
// 8x8 matrix products, with the softmax kept online (a running max and sum per row). A simdgroup skips the
// products of a tile that none of its rows may attend to (past its last row, or before its first row's window).
// MT is the type the products take: float, or half in fp16 runs (queries, keys, values and probabilities rounded
// to fp16, accumulated in float, as the fp16 multiplies); a query, key or value outside fp16's range then sets
// `flag`, and the run is repeated in fp32. The head size and simdgroups per block are function constants, so that
// the loops over them unroll and the 8x8 blocks stay in registers. blk: 4 uint32 per block (first row, rows,
// segment start position, segment's first row).
//
// In an 8x8 simdgroup matrix, lane l holds the elements at row 4*b4 + 2*b2 + b1 and columns
// 4*b3 + 2*b0 and the next one (bi: bit i of l), so a row's 8 values are spread over the 4 lanes
// differing in bits 0 and 3: row reductions are shuffles by 1 and 8.
constant uint kAttnD [[function_constant(0)]];   // head size
constant uint kAttnSG [[function_constant(1)]];  // simdgroups per block
#define AD 128
#define ATTN_MMA_PARAMS(PT) device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]], device float* z [[buffer(3)]], device const PT* pk [[buffer(4)]], device const PT* pv [[buffer(5)]], device const uint* blk [[buffer(6)]], device const float* slopes [[buffer(7)]], constant AttnArgs& a [[buffer(8)]], device float* lse [[buffer(9)]], device const uint* kbase [[buffer(10)]], device atomic_uint* flag [[buffer(11)]], device half* zh [[buffer(12)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <typename PT, typename MT>
kernel void attn_mma_kt(ATTN_MMA_PARAMS(PT)) {
    constexpr bool kHalf = sizeof(MT) == 2;
    constexpr uint AK = kHalf ? 32 : 16;  // keys per tile: 16 KB of threadgroup memory either way
    threadgroup MT Ks[AK * AD], Vs[AK * AD];
    const uint D = kAttnD, nd = D / 8, D4 = D / 4, NT = 32 * kAttnSG;
    const uint b = tgid / a.H, h = tgid % a.H, g = h / (a.H / a.Hkv);
    const uint off = blk[4 * b], nq = blk[4 * b + 1], start = blk[4 * b + 2], seg = blk[4 * b + 3];
    const uint kb = a.has_kbase != 0 ? kbase[off] : 0;  // a block's rows are one segment's
    const uint pos0 = start + (off - seg);   // position of the block's first row
    const uint last = pos0 + nq - 1;
    const uint lo = (a.window != 0 && pos0 + 1 > a.window) ? pos0 + 1 - a.window : 0;
    const uint fm = 4 * ((lane >> 4) & 1) + 2 * ((lane >> 2) & 1) + ((lane >> 1) & 1);  // this lane's row
    const uint fn = 4 * ((lane >> 3) & 1) + 2 * (lane & 1);                              // and first column
    const uint qi = 8 * sg + fm;             // this lane's query row in the block
    const uint pos = pos0 + qi;
    const bool live = qi < nq;
    const uint row_lo = (a.window != 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
    // The keys this simdgroup's rows may attend to: from its first row's window start to its last row.
    const bool sg_live = 8 * sg < nq;
    const uint sg_first = pos0 + 8 * sg, sg_last = pos0 + min(8 * sg + 7, nq - 1);
    const uint sg_lo = (a.window != 0 && sg_first + 1 > a.window) ? sg_first + 1 - a.window : 0;
    const float slope = a.has_slopes != 0 ? slopes[h] : 0.f;
    bool bad = false;  // a value outside fp16's range (half products)
    simdgroup_matrix<MT, 8, 8> Q[AD / 8];
    simdgroup_float8x8 O[AD / 8];
    device const float* qr = q + (ulong(off + min(qi, nq - 1)) * a.H + h) * D + fn;
    for (uint t = 0; t < nd; ++t) {
        const float2 x = live ? *(device const float2*)(qr + 8 * t) : float2(0.f);
        if (kHalf) bad = bad || !(fabs(x.x) <= 65504.f) || !(fabs(x.y) <= 65504.f);
        Q[t].thread_elements()[0] = MT(x.x);
        Q[t].thread_elements()[1] = MT(x.y);
        O[t] = simdgroup_float8x8(0.f);
    }
    float m = -INFINITY, l = 0.f;
    for (uint j0 = lo; j0 <= last; j0 += AK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the previous tile is no longer read
        for (uint e = tid; e < AK * D4; e += NT) {
            const uint jj = e / D4, d = 4 * (e % D4), j = j0 + jj;
            float4 kv = float4(0.f), vv = float4(0.f);
            if (j <= last) {
                if (j < start) {
                    const ulong src = (ulong(g) * a.Tp + kb + j) * D + d;
                    kv = float4(*(device const vec<PT, 4>*)(pk + src));
                    vv = float4(*(device const vec<PT, 4>*)(pv + src));
                } else {
                    const ulong src = (ulong(seg + j - start) * a.Hkv + g) * D + d;
                    kv = *(device const float4*)(k + src);
                    vv = *(device const float4*)(v + src);
                }
                if (kHalf) bad = bad || any(!(fabs(kv) <= 65504.f)) || any(!(fabs(vv) <= 65504.f));
            }
            *(threadgroup vec<MT, 4>*)(Ks + jj * D + d) = vec<MT, 4>(kv);
            *(threadgroup vec<MT, 4>*)(Vs + jj * D + d) = vec<MT, 4>(vv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg_live || j0 > sg_last || j0 + AK <= sg_lo) continue;  // nothing here for this simdgroup's rows
        simdgroup_float8x8 S[AK / 8];
        for (uint c = 0; c < AK / 8; ++c) {
            S[c] = simdgroup_float8x8(0.f);
            for (uint t = 0; t < nd; ++t) {
                simdgroup_matrix<MT, 8, 8> Kt;
                simdgroup_load(Kt, Ks, D, ulong2(8 * t, 8 * c), true);  // keys 8c.. as columns, dims 8t.. as rows
                simdgroup_multiply_accumulate(S[c], Q[t], Kt, S[c]);
            }
        }
        // Scale, softcap, ALiBi and mask this lane's scores, then the online softmax for its row.
        float sc[AK / 4];
        float tmax = -INFINITY;
        for (uint c = 0; c < AK / 8; ++c)
            for (uint u = 0; u < 2; ++u) {
                const uint j = j0 + 8 * c + fn + u;
                float x = -INFINITY;
                if (live && j <= pos && j >= row_lo) {
                    x = S[c].thread_elements()[u] * a.scale;
                    if (a.cap != 0.f) x = a.cap * vtanh(x / a.cap);
                    if (slope != 0.f) x += -slope * float(pos - j);
                }
                sc[2 * c + u] = x;
                tmax = max(tmax, x);
            }
        tmax = max(tmax, simd_shuffle_xor(tmax, 1));
        tmax = max(tmax, simd_shuffle_xor(tmax, 8));
        const float mnew = max(m, tmax);
        const float keep = m == -INFINITY ? 0.f : vexp(m - mnew);
        simdgroup_matrix<MT, 8, 8> P[AK / 8];
        float psum = 0.f;
        for (uint c = 0; c < AK / 8; ++c)
            for (uint u = 0; u < 2; ++u) {
                const MT p = MT(sc[2 * c + u] == -INFINITY ? 0.f : vexp(sc[2 * c + u] - mnew));
                P[c].thread_elements()[u] = p;
                psum += float(p);  // the weights the products use
            }
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 8);
        l = l * keep + psum;
        m = mnew;
        for (uint t = 0; t < nd; ++t) {
            O[t].thread_elements() *= keep;  // both of this lane's elements are in its row
            for (uint c = 0; c < AK / 8; ++c) {
                simdgroup_matrix<MT, 8, 8> Vb;
                simdgroup_load(Vb, Vs, D, ulong2(8 * t, 8 * c));
                simdgroup_multiply_accumulate(O[t], P[c], Vb, O[t]);
            }
        }
    }
    if (kHalf && bad) atomic_store_explicit(flag, 1u, memory_order_relaxed);
    if (!live) return;
    const ulong z0 = (ulong(off + qi) * a.H + h) * D + fn;
    for (uint t = 0; t < nd; ++t) {
        const float2 o = float2(O[t].thread_elements()[0], O[t].thread_elements()[1]) / l;
        if (a.skip_f32 == 0) *(device float2*)(z + z0 + 8 * t) = o;
        if (a.half_out != 0) {
            put_half(zh, z0 + 8 * t, o.x, flag);
            put_half(zh, z0 + 8 * t + 1, o.y, flag);
        }
    }
    if (a.has_lse != 0 && fn == 0) lse[ulong(off + qi) * a.H + h] = m + log(l);
}
template [[host_name("attn_mma_k")]] kernel void attn_mma_kt<float, float>(ATTN_MMA_PARAMS(float));
template [[host_name("attn_mma_k_h")]] kernel void attn_mma_kt<half, float>(ATTN_MMA_PARAMS(half));
template [[host_name("attn_mma_hk")]] kernel void attn_mma_kt<float, half>(ATTN_MMA_PARAMS(float));
template [[host_name("attn_mma_hk_h")]] kernel void attn_mma_kt<half, half>(ATTN_MMA_PARAMS(half));

// One threadgroup per block: the sum of squares of a bm x bn block of a matrix with row stride ld.
struct BlockArgs { uint ld, bm, bn, nbc; };
kernel void block_sumsq_k(device const float* c [[buffer(0)]], device float* out [[buffer(1)]],
                          constant BlockArgs& a [[buffer(2)]], uint blk [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint tg [[threads_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float part[32];
    const uint bi = blk / a.nbc, bj = blk % a.nbc;
    device const float* base = c + ulong(bi) * a.bm * a.ld + ulong(bj) * a.bn;
    float s = 0.f;
    for (uint r = 0; r < a.bm; ++r)
        for (uint j = tid; j < a.bn; j += tg) {
            const float v = base[ulong(r) * a.ld + j];
            s += v * v;
        }
    s = tg_sum(s, part, lane, sg, nsg);
    if (tid == 0) out[blk] = s;
}

// One threadgroup per row: the index of the row's largest value, the first on ties.
struct ArgmaxArgs { uint n, ld; };
kernel void row_argmax_k(device const float* c [[buffer(0)]], device uint* out [[buffer(1)]],
                         constant ArgmaxArgs& a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint tg [[threads_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float pv[32];
    threadgroup uint pi[32];
    device const float* r = c + ulong(row) * a.ld;
    float best = -INFINITY;
    uint idx = 0xFFFFFFFFu;
    for (uint j = tid; j < a.n; j += tg) {
        const float v = r[j];
        if (idx == 0xFFFFFFFFu || v > best) {
            best = v;
            idx = j;
        }
    }
    const float m = simd_max(best);
    const uint i = simd_min(best == m ? idx : 0xFFFFFFFFu);
    if (lane == 0) {
        pv[sg] = m;
        pi[sg] = i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = pv[0];
        uint bix = pi[0];
        for (uint s = 1; s < nsg; ++s)
            if (pv[s] > bv || (pv[s] == bv && pi[s] < bix)) {
                bv = pv[s];
                bix = pi[s];
            }
        out[row] = bix;
    }
}

// One threadgroup per row.
kernel void norm_k(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], device const float* w [[buffer(2)]],
                   device const float* b [[buffer(3)]], constant NormArgs& a [[buffer(4)]], device half* yh [[buffer(5)]],
                   device atomic_uint* flag [[buffer(6)]],
                   uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint tg [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float part[32];
    const uint d = a.d;
    device const float* xi = x + ulong(row) * d;
    device float* yi = y + ulong(row) * d;
    float mean = 0.f;
    if (a.layernorm) {
        float s = 0.f;
        for (uint j = tid; j < d; j += tg) s += xi[j];
        mean = tg_sum(s, part, lane, sg, nsg) / float(d);
    }
    float q = 0.f;
    for (uint j = tid; j < d; j += tg) {
        const float t = xi[j] - mean;
        q += t * t;
    }
    const float inv = 1.0f / precise::sqrt(tg_sum(q, part, lane, sg, nsg) / float(d) + a.eps);
    for (uint j = tid; j < d; j += tg) {
        const float v = (xi[j] - mean) * inv * w[j];
        const float o = a.has_b ? v + b[j] : v;
        if (a.skip_f32 == 0) yi[j] = o;
        if (a.half_out != 0) put_half(yh, ulong(row) * d + j, o, flag);
    }
}

// Backward of norm_k (without its bias): dx from x and dy, one threadgroup per row.
kernel void norm_bwd_k(device const float* x [[buffer(0)]], device const float* dy [[buffer(1)]],
                       device const float* w [[buffer(2)]], device float* dx [[buffer(3)]], constant NormArgs& a [[buffer(4)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint tg [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float part[32];
    const uint d = a.d;
    device const float* xi = x + ulong(row) * d;
    device const float* dyi = dy + ulong(row) * d;
    device float* dxi = dx + ulong(row) * d;
    if (a.layernorm) {  // dx = inv * (g - mean(g) - xhat * mean(g * xhat)), g = dy * w
        float s = 0.f;
        for (uint j = tid; j < d; j += tg) s += xi[j];
        const float mean = tg_sum(s, part, lane, sg, nsg) / float(d);
        float q = 0.f;
        for (uint j = tid; j < d; j += tg) {
            const float t = xi[j] - mean;
            q += t * t;
        }
        const float inv = 1.0f / precise::sqrt(tg_sum(q, part, lane, sg, nsg) / float(d) + a.eps);
        float gs = 0.f, gx = 0.f;
        for (uint j = tid; j < d; j += tg) {
            const float g = dyi[j] * w[j];
            gs += g;
            gx += g * (xi[j] - mean) * inv;
        }
        const float gm = tg_sum(gs, part, lane, sg, nsg) / float(d);
        const float gxm = tg_sum(gx, part, lane, sg, nsg) / float(d);
        for (uint j = tid; j < d; j += tg) dxi[j] = inv * (dyi[j] * w[j] - gm - (xi[j] - mean) * inv * gxm);
    } else {  // rmsnorm: dx = inv * g - x * inv^3 * mean(g * x)
        float ms = 0.f, gx = 0.f;
        for (uint j = tid; j < d; j += tg) {
            ms += xi[j] * xi[j];
            gx += dyi[j] * w[j] * xi[j];
        }
        const float inv = 1.0f / precise::sqrt(tg_sum(ms, part, lane, sg, nsg) / float(d) + a.eps);
        const float gxm = tg_sum(gx, part, lane, sg, nsg) / float(d);
        for (uint j = tid; j < d; j += tg) dxi[j] = inv * dyi[j] * w[j] - xi[j] * inv * inv * inv * gxm;
    }
}
)";

// Causal attention on the neural accelerators of Apple10 GPUs (M5): Metal 4's tensor operations
// (MetalPerformancePrimitives' matmul2d). Compiled on first use for one head size, TD, defined before
// this source, after the math helpers of kKernelSource (its text up to kMathEnd). The same rows, blocks and
// arguments as attn_mma_kt (rows, blocks of a segment's rows, earlier positions' keys and values in pk / pv,
// window, softcap, ALiBi, lse), with the products' inputs of type MT: half in fp16 runs (q, k, v, pk, pv then
// fp16 copies, converted by the caller, which flags values outside fp16's range), float otherwise.
// Each simdgroup takes 16 of its block's rows on its own, over tiles of 32 keys: the scores (16 x 32) are a
// cooperative tensor, masked and softmaxed online in registers (reductions across a row are reduce_rows, which
// needs a single simdgroup), and the weights go straight into the product with the values. A product's result
// is written to its cooperative destination (not added to it), so each tile's P V is added to the output here.
const char* const kTensorKernelSource = R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
struct AttnArgs { uint H, Hkv, D, Tp, window, has_slopes, has_lse, has_kbase; float scale, cap; uint half_out, skip_f32; };
constant constexpr int SQ = 16, BK = 32;
template <typename T>
using dtensor = tensor<device T, dextents<int32_t, 2>, tensor_inline>;

template <typename MT>
kernel void attn_tensor_kt(device MT* q [[buffer(0)]], device MT* k [[buffer(1)]], device MT* v [[buffer(2)]],
                           device float* z [[buffer(3)]], device MT* pk [[buffer(4)]], device MT* pv [[buffer(5)]],
                           device const uint* blk [[buffer(6)]], device const float* slopes [[buffer(7)]],
                           constant AttnArgs& a [[buffer(8)]], device float* lse [[buffer(9)]],
                           device const uint* kbase [[buffer(10)]], device half* zh [[buffer(11)]],
                           device atomic_uint* flag [[buffer(12)]], uint tgid [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    const int D = TD;
    const uint b = tgid / a.H, h = tgid % a.H, g = h / (a.H / a.Hkv);
    const uint off = blk[4 * b], nq = blk[4 * b + 1], start = blk[4 * b + 2], seg = blk[4 * b + 3];
    if (sg * SQ >= nq) return;
    const uint r0 = off + sg * SQ, nr = min(uint(SQ), nq - sg * SQ);  // this simdgroup's rows
    const uint pos0 = start + (r0 - seg), last = pos0 + nr - 1;        // and their positions
    const uint kb = a.has_kbase != 0 ? kbase[off] : 0;
    const uint lo = (a.window != 0 && pos0 + 1 > a.window) ? pos0 + 1 - a.window : 0;
    const float slope = a.has_slopes != 0 ? slopes[h] : 0.f;
    auto tQ = dtensor<MT>(q + (ulong(r0) * a.H + h) * D, ext(D, int(nr)), array<int32_t, 2>{1, int(a.H * D)});
    // Earlier positions' keys and values (Hkv, Tp, D) up to the segment's start, then the segment's own rows up
    // to the block's last: reads past either end are bounds-checked (zeros), and masked.
    auto pK = dtensor<MT>(pk + (ulong(g) * a.Tp + kb) * D, ext(D, int(start)), array<int32_t, 2>{1, D});
    auto pV = dtensor<MT>(pv + (ulong(g) * a.Tp + kb) * D, ext(D, int(start)), array<int32_t, 2>{1, D});
    auto nK = dtensor<MT>(k + (ulong(seg) * a.Hkv + g) * D, ext(D, int(off + nq - seg)), array<int32_t, 2>{1, int(a.Hkv * D)});
    auto nV = dtensor<MT>(v + (ulong(seg) * a.Hkv + g) * D, ext(D, int(off + nq - seg)), array<int32_t, 2>{1, int(a.Hkv * D)});
    constexpr auto d1 = matmul2d_descriptor(SQ, BK, TD, false, true);   // S = Q K^T
    constexpr auto d2 = matmul2d_descriptor(SQ, TD, BK, false, false);  // O += P V
    matmul2d<d1, execution_simdgroup> op1;
    matmul2d<d2, execution_simdgroup> op2;
    auto sK = nK.slice(0, 0);
    auto sV = nV.slice(0, 0);
    using PIn = decltype(op2.template get_left_input_cooperative_tensor<MT, MT, float>());
    auto O = op2.template get_destination_cooperative_tensor<PIn, decltype(sV), float>();
    for (int i = 0; i < O.get_capacity(); ++i) O[i] = 0.f;
    auto m = op1.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(sK), float>();
    auto l = op1.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(sK), float>();
    for (int i = 0; i < m.get_capacity(); ++i) {
        m[i] = -INFINITY;
        l[i] = 0.f;
    }
    for (uint j0 = lo; j0 <= last;) {
        const bool pre = j0 < start;
        const uint jend = pre ? min(start, last + 1) : last + 1;  // this part's keys end here
        sK = pre ? pK.slice(0, int(j0)) : nK.slice(0, int(j0 - start));
        sV = pre ? pV.slice(0, int(j0)) : nV.slice(0, int(j0 - start));
        auto S = op1.template get_destination_cooperative_tensor<decltype(tQ), decltype(sK), float>();
        for (int i = 0; i < S.get_capacity(); ++i) S[i] = 0.f;
        op1.run(tQ, sK, S);
        for (int i = 0; i < S.get_capacity(); ++i) {
            if (!S.is_valid_element(i)) continue;
            const auto idx = S.get_multidimensional_index(i);
            const uint j = j0 + idx[0], rr = idx[1], pos = pos0 + rr;
            const uint row_lo = (a.window != 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
            float x = -INFINITY;
            if (rr < nr && j < jend && j <= pos && j >= row_lo) {
                x = S[i] * a.scale;
                if (a.cap != 0.f) x = a.cap * vtanh(x / a.cap);
                if (slope != 0.f) x += -slope * float(pos - j);
            }
            S[i] = x;
        }
        auto rmax = op1.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(sK), float>();
        for (int i = 0; i < rmax.get_capacity(); ++i) rmax[i] = -INFINITY;
        reduce_rows(S, rmax, reduction_operation::max, -INFINITY);
        auto keep = op1.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(sK), float>();
        for (int i = 0; i < m.get_capacity(); ++i) {
            const float mn = max(m[i], rmax[i]);
            keep[i] = m[i] == -INFINITY ? 0.f : vexp(m[i] - mn);
            m[i] = mn;
        }
        for (auto it = S.begin(); it != S.end(); it++) {
            const auto r = m.map_iterator(it);
            *it = *it == -INFINITY ? 0.f : float(MT(vexp(*it - *r)));  // the weight the product uses
        }
        auto rs = op1.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(sK), float>();
        for (int i = 0; i < rs.get_capacity(); ++i) rs[i] = 0.f;
        reduce_rows(S, rs, reduction_operation::sum, 0.f);
        for (int i = 0; i < l.get_capacity(); ++i) l[i] = l[i] * keep[i] + rs[i];
        auto Ot = op2.template get_destination_cooperative_tensor<PIn, decltype(sV), float>();
        for (int i = 0; i < Ot.get_capacity(); ++i) Ot[i] = 0.f;
        if constexpr (sizeof(MT) == 2) {
            auto Sh = op1.template get_destination_cooperative_tensor<decltype(tQ), decltype(sK), MT>();
            for (int i = 0; i < S.get_capacity(); ++i) Sh[i] = MT(S[i]);
            auto P = op2.template get_left_input_cooperative_tensor<MT, MT, float>(Sh);
            op2.run(P, sV, Ot);
        } else {
            auto P = op2.template get_left_input_cooperative_tensor<MT, MT, float>(S);
            op2.run(P, sV, Ot);
        }
        for (auto it = O.begin(), jt = Ot.begin(); it != O.end(); it++, jt++) {
            const auto f = keep.map_iterator(it);
            *it = *it * *f + *jt;
        }
        j0 = pre && j0 + BK >= start ? max(start, lo) : j0 + BK;  // from the earlier positions' last tile to the segment's first key
    }
    for (auto it = O.begin(); it != O.end(); it++) {
        const auto f = l.map_iterator(it);
        *it /= *f;
    }
    if (a.skip_f32 == 0)
        O.store(dtensor<float>(z + (ulong(r0) * a.H + h) * D, ext(D, int(nr)), array<int32_t, 2>{1, int(a.H * D)}));
    if (a.half_out != 0)
        for (int i = 0; i < O.get_capacity(); ++i) {
            if (!O.is_valid_element(i)) continue;
            const auto at = O.get_multidimensional_index(i);  // (column, row), as the store's extents
            if (at[1] < int(nr)) put_half(zh, (ulong(r0 + at[1]) * a.H + h) * D + at[0], O[i], flag);
        }
    if (a.has_lse != 0)
        for (int i = 0; i < l.get_capacity(); ++i) {
            if (!l.is_valid_element(i)) continue;
            const uint rr = l.get_multidimensional_index(i)[0];
            if (rr < nr) lse[ulong(r0 + rr) * a.H + h] = m[i] + log(l[i]);
        }
}
template [[host_name("attn_tensor_k")]] kernel void attn_tensor_kt<float>(device float*, device float*, device float*, device float*, device float*, device float*, device const uint*, device const float*, constant AttnArgs&, device float*, device const uint*, device half*, device atomic_uint*, uint, uint);
template [[host_name("attn_tensor_hk")]] kernel void attn_tensor_kt<half>(device half*, device half*, device half*, device float*, device half*, device half*, device const uint*, device const float*, constant AttnArgs&, device float*, device const uint*, device half*, device atomic_uint*, uint, uint);

// Attention's backward pass on the neural accelerators, as attn_bwd_dq_k and attn_bwd_dkv_k (the scores recomputed
// from q, k and the forward pass's lse; delta = dz . z from attn_delta_k), float products, for attn_tensor_kt's
// blocks of a segment's rows with no earlier positions (segments start at position 0). Each simdgroup takes 16 of
// its block's rows on its own. dq: for its 16 query rows of head h, over tiles of 32 keys, S = Q K^T and
// dP = dZ V^T, then dQ += dS K. dk, dv: for its 16 key rows of kv head g, over the query heads that share it and
// tiles of 32 of the segment's queries that attend to those keys, S^T = K Q^T and dP^T = V dZ^T, then
// dV += P^T dZ and dK += dS^T Q. A product writes its cooperative destination, so each tile's is added here.

// Whether the query at position qpos attends to the key at kpos.
static bool attn_sees(uint qpos, uint kpos, uint window) {
    return kpos <= qpos && (window == 0 || qpos - kpos < window);
}

// (p, dscore) from a raw score q . k, dp = dz . v, the row's lse and delta: as attn_score and attn_bwd_dq_k.
static float2 attn_p_ds(float raw, float dp, float L, float dl, constant AttnArgs& a, float slope, uint qpos,
                        uint kpos) {
    float s = raw * a.scale, dcap = 1.f;
    if (a.cap != 0.f) {
        const float th = vtanh(s / a.cap);
        s = a.cap * th;
        dcap = 1.f - th * th;
    }
    if (slope != 0.f) s += -slope * float(qpos - kpos);
    const float p = vexp(s - L);
    return float2(p, p * (dp - dl) * dcap * a.scale);
}

kernel void attn_bwd_dq_tk(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
                           device float* v [[buffer(2)]], device float* dz [[buffer(3)]],
                           device const float* lse [[buffer(4)]], device const float* delta [[buffer(5)]],
                           device const uint* blk [[buffer(6)]], device const float* slopes [[buffer(7)]],
                           constant AttnArgs& a [[buffer(8)]], device float* dq [[buffer(9)]],
                           uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    const int D = TD;
    const uint b = tgid / a.H, h = tgid % a.H, g = h / (a.H / a.Hkv);
    const uint off = blk[4 * b], nq = blk[4 * b + 1], seg = blk[4 * b + 3];
    if (sg * SQ >= nq) return;
    const uint r0 = off + sg * SQ, nr = min(uint(SQ), nq - sg * SQ);  // this simdgroup's rows
    const uint pos0 = r0 - seg, last = pos0 + nr - 1;                  // and their positions
    const uint lo = (a.window != 0 && pos0 + 1 > a.window) ? pos0 + 1 - a.window : 0;
    const float slope = a.has_slopes != 0 ? slopes[h] : 0.f;
    const array<int32_t, 2> qs{1, int(a.H * D)}, ks{1, int(a.Hkv * D)};
    auto tQ = dtensor<float>(q + (ulong(r0) * a.H + h) * D, ext(D, int(nr)), qs);
    auto tG = dtensor<float>(dz + (ulong(r0) * a.H + h) * D, ext(D, int(nr)), qs);
    // The segment's keys up to the last row's.
    auto tK = dtensor<float>(k + (ulong(seg) * a.Hkv + g) * D, ext(D, int(last + 1)), ks);
    auto tV = dtensor<float>(v + (ulong(seg) * a.Hkv + g) * D, ext(D, int(last + 1)), ks);
    constexpr auto d1 = matmul2d_descriptor(SQ, BK, TD, false, true);   // S = Q K^T, dP = dZ V^T
    constexpr auto d2 = matmul2d_descriptor(SQ, TD, BK, false, false);  // dQ += dS K
    matmul2d<d1, execution_simdgroup> op1;
    matmul2d<d2, execution_simdgroup> op2;
    auto sK = tK.slice(0, 0);
    auto sV = tV.slice(0, 0);
    using SIn = decltype(op2.template get_left_input_cooperative_tensor<float, float, float>());
    auto acc = op2.template get_destination_cooperative_tensor<SIn, decltype(sK), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;
    for (uint j0 = lo; j0 <= last; j0 += BK) {
        sK = tK.slice(0, int(j0));
        sV = tV.slice(0, int(j0));
        auto S = op1.template get_destination_cooperative_tensor<decltype(tQ), decltype(sK), float>();
        auto P = op1.template get_destination_cooperative_tensor<decltype(tQ), decltype(sK), float>();
        for (int i = 0; i < S.get_capacity(); ++i) S[i] = P[i] = 0.f;
        op1.run(tQ, sK, S);
        op1.run(tG, sV, P);
        for (int i = 0; i < S.get_capacity(); ++i) {
            if (!S.is_valid_element(i)) continue;
            const auto idx = S.get_multidimensional_index(i);
            const uint j = j0 + idx[0], rr = idx[1], pos = pos0 + rr;
            float ds = 0.f;
            if (rr < nr && attn_sees(pos, j, a.window)) {
                const ulong row = ulong(r0 + rr) * a.H + h;
                ds = attn_p_ds(S[i], P[i], lse[row], delta[row], a, slope, pos, j).y;
            }
            S[i] = ds;
        }
        auto dS = op2.template get_left_input_cooperative_tensor<float, float, float>(S);
        auto t = op2.template get_destination_cooperative_tensor<SIn, decltype(sK), float>();
        for (int i = 0; i < t.get_capacity(); ++i) t[i] = 0.f;
        op2.run(dS, sK, t);
        for (int i = 0; i < acc.get_capacity(); ++i) acc[i] += t[i];
    }
    acc.store(dtensor<float>(dq + (ulong(r0) * a.H + h) * D, ext(D, int(nr)), qs));
}

kernel void attn_bwd_dkv_tk(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
                            device float* v [[buffer(2)]], device float* dz [[buffer(3)]],
                            device const float* lse [[buffer(4)]], device const float* delta [[buffer(5)]],
                            device const uint* blk [[buffer(6)]], device const float* slopes [[buffer(7)]],
                            constant AttnArgs& a [[buffer(8)]], device float* dk [[buffer(9)]],
                            device float* dv [[buffer(10)]], device const uint* meta [[buffer(11)]],
                            uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    const int D = TD;
    const uint b = tgid / a.Hkv, g = tgid % a.Hkv, rep = a.H / a.Hkv;
    const uint off = blk[4 * b], nq = blk[4 * b + 1], seg = blk[4 * b + 3];
    if (sg * SQ >= nq) return;
    const uint r0 = off + sg * SQ, nr = min(uint(SQ), nq - sg * SQ);  // this simdgroup's key rows
    const uint pos0 = r0 - seg, last = pos0 + nr - 1;                  // and their positions
    uint hi = meta[4 * seg + 3];  // queries at positions pos0..hi-1 attend to some of these keys
    if (a.window != 0) hi = min(hi, last + a.window);
    const array<int32_t, 2> qs{1, int(a.H * D)}, ks{1, int(a.Hkv * D)};
    auto tK = dtensor<float>(k + (ulong(r0) * a.Hkv + g) * D, ext(D, int(nr)), ks);
    auto tV = dtensor<float>(v + (ulong(r0) * a.Hkv + g) * D, ext(D, int(nr)), ks);
    constexpr auto d1 = matmul2d_descriptor(SQ, BK, TD, false, true);   // S^T = K Q^T, dP^T = V dZ^T
    constexpr auto d2 = matmul2d_descriptor(SQ, TD, BK, false, false);  // dV += P^T dZ, dK += dS^T Q
    matmul2d<d1, execution_simdgroup> op1;
    matmul2d<d2, execution_simdgroup> op2;
    auto tQ = dtensor<float>(q + ulong(seg) * a.H * D, ext(D, int(hi)), qs);
    auto sQ = tQ.slice(0, 0);
    using SIn = decltype(op2.template get_left_input_cooperative_tensor<float, float, float>());
    auto aK = op2.template get_destination_cooperative_tensor<SIn, decltype(sQ), float>();
    auto aV = op2.template get_destination_cooperative_tensor<SIn, decltype(sQ), float>();
    for (int i = 0; i < aK.get_capacity(); ++i) aK[i] = aV[i] = 0.f;
    for (uint h = g * rep; h < (g + 1) * rep; ++h) {
        const float slope = a.has_slopes != 0 ? slopes[h] : 0.f;
        tQ = dtensor<float>(q + (ulong(seg) * a.H + h) * D, ext(D, int(hi)), qs);
        auto tG = dtensor<float>(dz + (ulong(seg) * a.H + h) * D, ext(D, int(hi)), qs);
        for (uint i0 = pos0; i0 < hi; i0 += BK) {
            sQ = tQ.slice(0, int(i0));
            auto sG = tG.slice(0, int(i0));
            auto S = op1.template get_destination_cooperative_tensor<decltype(tK), decltype(sQ), float>();
            auto P = op1.template get_destination_cooperative_tensor<decltype(tK), decltype(sQ), float>();
            for (int i = 0; i < S.get_capacity(); ++i) S[i] = P[i] = 0.f;
            op1.run(tK, sQ, S);
            op1.run(tV, sG, P);
            for (int i = 0; i < S.get_capacity(); ++i) {
                if (!S.is_valid_element(i)) continue;
                const auto idx = S.get_multidimensional_index(i);
                const uint pos = i0 + idx[0], kr = idx[1], kpos = pos0 + kr;
                float2 f = 0.f;
                if (kr < nr && pos < hi && attn_sees(pos, kpos, a.window)) {
                    const ulong row = ulong(seg + pos) * a.H + h;
                    f = attn_p_ds(S[i], P[i], lse[row], delta[row], a, slope, pos, kpos);
                }
                S[i] = f.x;
                P[i] = f.y;
            }
            auto Pt = op2.template get_left_input_cooperative_tensor<float, float, float>(S);
            auto t = op2.template get_destination_cooperative_tensor<SIn, decltype(sQ), float>();
            for (int i = 0; i < t.get_capacity(); ++i) t[i] = 0.f;
            op2.run(Pt, sG, t);
            for (int i = 0; i < aV.get_capacity(); ++i) aV[i] += t[i];
            auto dSt = op2.template get_left_input_cooperative_tensor<float, float, float>(P);
            for (int i = 0; i < t.get_capacity(); ++i) t[i] = 0.f;
            op2.run(dSt, sQ, t);
            for (int i = 0; i < aK.get_capacity(); ++i) aK[i] += t[i];
        }
    }
    aK.store(dtensor<float>(dk + (ulong(r0) * a.Hkv + g) * D, ext(D, int(nr)), ks));
    aV.store(dtensor<float>(dv + (ulong(r0) * a.Hkv + g) * D, ext(D, int(nr)), ks));
}
)";
// kKernelSource up to here holds the math helpers (vexp, vtanh, ...) that kTensorKernelSource uses too.
const char* const kMathEnd = "// GpuAct order";

struct ActArgs {
    uint32_t n;
    int32_t kind;
    float k;
    uint32_t half_out = 0, skip_f32 = 0;
};
struct BiasArgs {
    uint32_t n, cols;
};
struct NormArgs {
    uint32_t d;
    float eps;
    uint32_t layernorm, has_b;
    uint32_t half_out = 0, skip_f32 = 0;
};
struct RopeArgs {
    uint32_t heads, D, nhalf, n, inverse;
    float scale;
};
struct PassArgs {
    uint32_t D, rot, n;
};
struct KvArgs {
    uint32_t rows, heads, D, cap, start;
};
struct AttnArgs {
    uint32_t H, Hkv, D, Tp, window, has_slopes, has_lse, has_kbase;
    float scale, cap;
    uint32_t half_out = 0, skip_f32 = 0;
};

// Write src as fp16; false if a value is outside fp16's range (or not finite).
bool to_half(const float* src, __fp16* dst, int64_t n) {
    int64_t out_of_range = 0;
    for (int64_t i = 0; i < n; ++i) {
        out_of_range += !(std::fabs(src[i]) <= 65504.f);
        dst[i] = static_cast<__fp16>(src[i]);
    }
    return out_of_range == 0;
}

struct Gpu::Impl {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    std::mutex mutex;  // guards the weight caches and pool
    // By host address. Vectors (norm scales, biases): GPU copies. float32 matrices in fp16 runs: fp16
    // copies (nil for one outside fp16's range). Matrices (float32 or fp16): buffers over their own memory.
    std::unordered_map<const float*, id<MTLBuffer>> weights, weights_fp16;
    std::unordered_map<const void*, id<MTLBuffer>> shared;
    std::vector<id<MTLBuffer>> pool;  // free scratch buffers

    // Where a multiply reads a weight from, and whether those values are fp16.
    struct WBuf {
        id<MTLBuffer> buf = nil;
        bool half = false;
    };
    // A matrix is read in place, float32 or fp16. In an fp16 run, a float32 matrix gives an fp16
    // copy instead when every value fits.
    WBuf weight_for(const Weight& W, bool fp16) {
        if (W.dim() != 2) throw std::invalid_argument("linear weight must be 2-D");
        if (fp16 && !W.is_fp16())
            if (id<MTLBuffer> b = copy_buffer(W.f32_data(), W.numel(), true)) return {b, true};
        return {shared_buffer(W), W.is_fp16()};
    }

    id<MTLBuffer> shared_buffer(const Weight& W) {
        std::scoped_lock lock(mutex);
        auto it = shared.find(W.data());
        if (it != shared.end()) return it->second;
        // The buffer keeps the weight's memory alive (Weight allocates it page-aligned, in whole pages).
        std::shared_ptr<const void> keep = W.owner();
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:const_cast<void*>(W.data())
                                                    length:W.capacity()
                                                   options:MTLResourceStorageModeShared
                                               deallocator:^(void*, NSUInteger) { (void)keep; }];
        if (!b) b = [device newBufferWithBytes:W.data() length:W.capacity() options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("GPU: could not allocate a weight buffer");
        shared.emplace(W.data(), b);
        return b;
    }

    id<MTLBuffer> weight_buffer(const Tensor& W, bool fp16) { return copy_buffer(W.ptr(), W.numel(), fp16); }

    // A GPU copy of n floats at p (fp16 when asked: nil if a value doesn't fit), cached by address.
    id<MTLBuffer> copy_buffer(const float* p, int64_t n, bool fp16) {
        std::scoped_lock lock(mutex);
        auto& cache = fp16 ? weights_fp16 : weights;
        auto it = cache.find(p);
        if (it != cache.end()) return it->second;
        const NSUInteger bytes =
            static_cast<NSUInteger>(std::max<int64_t>(n, 1)) * (fp16 ? sizeof(__fp16) : sizeof(float));
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("GPU: could not allocate a weight buffer");
        if (!fp16) std::memcpy(b.contents, p, static_cast<size_t>(n) * sizeof(float));
        else if (!to_half(p, static_cast<__fp16*>(b.contents), n)) b = nil;
        cache.emplace(p, b);
        return b;
    }

    id<MTLBuffer> acquire(size_t bytes) {
        {
            // The smallest free buffer that fits, so small requests don't take large buffers.
            std::scoped_lock lock(mutex);
            size_t best = pool.size();
            for (size_t i = 0; i < pool.size(); ++i)
                if (pool[i].length >= bytes && (best == pool.size() || pool[i].length < pool[best].length)) best = i;
            if (best < pool.size()) {
                id<MTLBuffer> b = pool[best];
                pool.erase(pool.begin() + static_cast<std::ptrdiff_t>(best));
                return b;
            }
        }
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("GPU: could not allocate a buffer");
        return b;
    }

    void release(id<MTLBuffer> b) {
        std::scoped_lock lock(mutex);
        pool.push_back(b);
    }
    // Frees pooled buffers, oldest first, until those left hold at most `keep` bytes. A pass ending keeps about
    // its own buffers' worth for the next (Gpu::Seq::~Seq), so passes of one size reuse each other's while a
    // peak of several at once (attribution's steps side by side) is given back instead of held for good.
    void trim(size_t keep) {
        std::scoped_lock lock(mutex);
        size_t idle = 0;
        for (id<MTLBuffer> b : pool) idle += b.length;
        size_t n = 0;
        while (idle > keep && n < pool.size()) idle -= pool[n++].length;
        pool.erase(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(n));
    }

    std::atomic<int64_t> half_runs{0}, half_fell_back{0};  // Gpu::half_counts
    void count_half(bool fell_back) {
        half_runs += 1;
        half_fell_back += fell_back;
    }

    // Gpu::Seq's kernels, compiled on first use.
    std::once_flag kernels_once;
    id<MTLComputePipelineState> kv_append_k, attn_split_k, attn_combine_k;
    // ... with earlier positions' keys and values in fp16 (a KV cache kept in fp16), and the rounding to it
    id<MTLComputePipelineState> kv_append_k_h, attn_k_h, attn_split_k_h, round_half_k;
    id<MTLComputePipelineState> segment_sum_k;
    id<MTLComputePipelineState> act_k, glu_k, add_k, copy_k, bias_k, half_k, norm_k, norm_bwd_k, act_bwd_k, glu_bwd_k,
        block_sumsq_k, row_argmax_k, rope_k, rope_pass_k, attn_k, attn_delta_k, attn_bwd_dq_k, attn_bwd_dkv_k,
        attn_pattern_k, attn_apply_k, attn_dpattern_k, attn_dscore_k, attn_apply_t_k;

    id<MTLLibrary> lib;  // the kernels' library (load_kernels)
    // The tiled attention kernel for a head size, block size and the types of its products and of earlier
    // positions' keys and values, made on first use (its function constants give each its own pipeline).
    std::mutex attn_mma_mutex;
    std::map<std::tuple<int64_t, int64_t, bool, bool>, id<MTLComputePipelineState>> attn_mma;
    id<MTLComputePipelineState> attn_mma_kernel(int64_t D, int64_t block_rows, bool half_math, bool half_prefix) {
        std::scoped_lock lock(attn_mma_mutex);
        const auto key = std::make_tuple(D, block_rows, half_math, half_prefix);
        if (auto it = attn_mma.find(key); it != attn_mma.end()) return it->second;
        id<MTLComputePipelineState> p = nil;
        {
            @autoreleasepool {
                MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
                const uint32_t d = static_cast<uint32_t>(D), sg = static_cast<uint32_t>(block_rows / 8);
                [cv setConstantValue:&d type:MTLDataTypeUInt atIndex:0];
                [cv setConstantValue:&sg type:MTLDataTypeUInt atIndex:1];
                const char* name = half_math ? (half_prefix ? "attn_mma_hk_h" : "attn_mma_hk")
                                             : (half_prefix ? "attn_mma_k_h" : "attn_mma_k");
                NSError* err = nil;
                id<MTLFunction> f = [lib newFunctionWithName:@(name) constantValues:cv error:&err];
                p = f ? [device newComputePipelineStateWithFunction:f error:&err] : nil;
                if (!p) throw std::runtime_error(std::string("GPU: could not load kernel ") + name);
                if (p.maxTotalThreadsPerThreadgroup < static_cast<NSUInteger>(4 * block_rows))
                    throw std::runtime_error(std::format("GPU: the attention kernel needs {} threads", 4 * block_rows));
            }
        }
        attn_mma[key] = p;
        return p;
    }

    // The neural accelerators' attention kernels (kTensorKernelSource) for a head size; nil where they are not
    // available (not an Apple10 GPU, another head size, or a compile failure: then the tiled kernel above, or
    // the backward pass's attn_bwd_dq_k and attn_bwd_dkv_k, are used).
    std::mutex attn_tensor_mutex;
    std::map<int64_t, std::array<id<MTLComputePipelineState>, 4>> attn_tensor;
    id<MTLComputePipelineState> attn_tensor_kernel(int64_t D, bool half_math) {
        return attn_tensor_pipeline(D, half_math ? 1 : 0);
    }
    // The backward pass's kernels: dq, then dk and dv.
    std::pair<id<MTLComputePipelineState>, id<MTLComputePipelineState>> attn_tensor_bwd(int64_t D) {
        return {attn_tensor_pipeline(D, 2), attn_tensor_pipeline(D, 3)};
    }
    // [0] forward with float products, [1] half, [2] backward dq, [3] backward dk, dv.
    id<MTLComputePipelineState> attn_tensor_pipeline(int64_t D, int which) {
        if (D != 32 && D != 64 && D != 96 && D != 128) return nil;
        std::scoped_lock lock(attn_tensor_mutex);
        auto it = attn_tensor.find(D);
        if (it == attn_tensor.end()) {
            std::array<id<MTLComputePipelineState>, 4> p{nil, nil, nil, nil};
            if ([device supportsFamily:MTLGPUFamilyApple10]) {
                @autoreleasepool {
                    MTLCompileOptions* opt = [MTLCompileOptions new];
                    opt.languageVersion = MTLLanguageVersion4_0;
                    opt.mathMode = MTLMathModeSafe;
                    const std::string base = kKernelSource;
                    const std::string src = std::format("#define TD {}\n", D) +
                                            base.substr(0, base.find(kMathEnd)) + kTensorKernelSource;
                    NSError* err = nil;
                    id<MTLLibrary> l = [device newLibraryWithSource:@(src.c_str()) options:opt error:&err];
                    const char* names[4] = {"attn_tensor_k", "attn_tensor_hk", "attn_bwd_dq_tk", "attn_bwd_dkv_tk"};
                    for (int i = 0; i < 4 && l; ++i) {
                        id<MTLFunction> f = [l newFunctionWithName:@(names[i])];
                        p[i] = f ? [device newComputePipelineStateWithFunction:f error:&err] : nil;
                        if (p[i] && p[i].maxTotalThreadsPerThreadgroup < 256) p[i] = nil;
                    }
                }
            }
            it = attn_tensor.emplace(D, p).first;
        }
        return it->second[which];
    }

    void load_kernels() {
        std::call_once(kernels_once, [this] {
            @autoreleasepool {
                MTLCompileOptions* opt = [MTLCompileOptions new];
                opt.mathMode = MTLMathModeSafe;  // no fast-math rewrites: keep the CPU's arithmetic
                NSError* err = nil;
                lib = [device newLibraryWithSource:@(kKernelSource) options:opt error:&err];
                if (!lib)
                    throw std::runtime_error(std::string("GPU: kernels did not compile: ") +
                                             (err ? err.localizedDescription.UTF8String : "unknown error"));
                auto make = [&](const char* name) {
                    id<MTLFunction> f = [lib newFunctionWithName:@(name)];
                    id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:&err] : nil;
                    if (!p) throw std::runtime_error(std::string("GPU: could not load kernel ") + name);
                    return p;
                };
                act_k = make("act_k");
                glu_k = make("glu_k");
                add_k = make("add_k");
                copy_k = make("copy_k");
                segment_sum_k = make("segment_sum_k");
                kv_append_k = make("kv_append_k");
                kv_append_k_h = make("kv_append_k_h");
                round_half_k = make("round_half_k");
                bias_k = make("bias_k");
                half_k = make("half_k");
                norm_k = make("norm_k");
                norm_bwd_k = make("norm_bwd_k");
                act_bwd_k = make("act_bwd_k");
                glu_bwd_k = make("glu_bwd_k");
                block_sumsq_k = make("block_sumsq_k");
                row_argmax_k = make("row_argmax_k");
                rope_k = make("rope_k");
                rope_pass_k = make("rope_pass_k");
                attn_k = make("attn_k");
                attn_split_k = make("attn_split_k");
                attn_k_h = make("attn_k_h");
                attn_split_k_h = make("attn_split_k_h");
                attn_combine_k = make("attn_combine_k");
                attn_delta_k = make("attn_delta_k");
                attn_bwd_dq_k = make("attn_bwd_dq_k");
                attn_bwd_dkv_k = make("attn_bwd_dkv_k");
                attn_pattern_k = make("attn_pattern_k");
                attn_apply_k = make("attn_apply_k");
                attn_dpattern_k = make("attn_dpattern_k");
                attn_dscore_k = make("attn_dscore_k");
                attn_apply_t_k = make("attn_apply_t_k");
            }
        });
    }
};

Gpu::Gpu() : impl_(new Impl) {}
Gpu::~Gpu() = default;

std::unique_ptr<Gpu> Gpu::create() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !MPSSupportsMTLDevice(device)) return nullptr;
        std::unique_ptr<Gpu> gpu(new Gpu);
        gpu->impl_->device = device;
        gpu->impl_->queue = [device newCommandQueue];
        if (!gpu->impl_->queue) return nullptr;
        return gpu;
    }
}

bool Gpu::attention_tensor_available(int64_t D) { return impl_->attn_tensor_kernel(D, false) != nil; }
bool gpu_attention_tensor_available(Gpu& gpu, int64_t D) { return gpu.attention_tensor_available(D); }
bool Gpu::attention_backward_tensor_available(int64_t D) {
    const auto [dq, dkv] = impl_->attn_tensor_bwd(D);
    return dq != nil && dkv != nil;
}
bool gpu_attention_backward_accelerated(Gpu& gpu, int64_t D) {
    return g_attn_tensor.load() && gpu.attention_backward_tensor_available(D);
}

HalfCounts Gpu::half_counts() const { return {impl_->half_runs.load(), impl_->half_fell_back.load()}; }
void Gpu::count_half(bool fell_back) { impl_->count_half(fell_back); }

Tensor Gpu::linear(const Tensor& x, const Weight& W, const Weight* b, bool fp16) {
    return std::move(linear_many(x, {&W}, {b}, fp16)[0]);
}

std::vector<Tensor> Gpu::linear_many(const Tensor& x, const std::vector<const Weight*>& Ws,
                                     const std::vector<const Weight*>& bs, bool fp16) {
    if (!bs.empty() && bs.size() != Ws.size()) throw std::invalid_argument("linear_many: one bias per weight");
    const int64_t k = x.size(-1), m = k ? x.numel() / k : 0;
    std::vector<Tensor> ys;
    ys.reserve(Ws.size());
    for (const Weight* W : Ws) {
        if (W->dim() != 2) throw std::invalid_argument("linear weight must be 2-D");
        if (W->shape[1] != k)
            throw std::invalid_argument(
                std::format("linear: input {} vs weight {}", shape_str(x.shape), shape_str(W->shape)));
        Shape shape(x.shape.begin(), x.shape.end() - 1);
        shape.push_back(W->shape[0]);
        ys.emplace_back(std::move(shape));
    }
    if (m == 0) return ys;
    Impl& g = *impl_;
    const size_t nw = Ws.size();
    @autoreleasepool {
        // Each weight takes fp16 inputs if asked and both it and x fit, else fp32 inputs (with a
        // half-precision weight, fp32 x times its fp16 values: as exact as linear()).
        std::vector<Impl::WBuf> wb(nw);
        std::vector<bool> half(nw, false);  // fp16 inputs
        id<MTLBuffer> xh = nil, xf = nil;
        if (fp16) {
            bool any = false;
            for (size_t i = 0; i < nw; ++i)
                if (Ws[i]->numel()) any |= (wb[i] = g.weight_for(*Ws[i], true)).half;
            if (any) {
                xh = g.acquire(static_cast<size_t>(m * k) * sizeof(__fp16));
                if (!to_half(x.ptr(), static_cast<__fp16*>(xh.contents), m * k)) {
                    g.release(xh);
                    xh = nil;
                }
            }
            for (size_t i = 0; i < nw; ++i) half[i] = xh && wb[i].half;
            if (any) g.count_half(!xh);
        }
        for (size_t i = 0; i < nw; ++i) {
            if (half[i] || Ws[i]->numel() == 0) continue;
            wb[i] = g.weight_for(*Ws[i], false);
            if (!xf) {
                xf = g.acquire(static_cast<size_t>(m * k) * sizeof(float));
                std::memcpy(xf.contents, x.ptr(), static_cast<size_t>(m * k) * sizeof(float));
            }
        }
        std::vector<id<MTLBuffer>> yb(nw, nil);
        id<MTLCommandBuffer> cmd = [g.queue commandBuffer];
        for (size_t i = 0; i < nw; ++i) {
            const int64_t n = Ws[i]->shape[0];
            if (n == 0) continue;
            yb[i] = g.acquire(static_cast<size_t>(m * n) * sizeof(float));
            const MPSDataType in_type = half[i] ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
            const NSUInteger in_size = half[i] ? sizeof(__fp16) : sizeof(float);
            const MPSDataType w_type = wb[i].half ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
            const NSUInteger w_size = wb[i].half ? sizeof(__fp16) : sizeof(float);
            MPSMatrixDescriptor* dx = [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                                            columns:k
                                                                           rowBytes:k * in_size
                                                                           dataType:in_type];
            MPSMatrixDescriptor* dw = [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                                            columns:k
                                                                           rowBytes:k * w_size
                                                                           dataType:w_type];
            MPSMatrixDescriptor* dy = [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                                            columns:n
                                                                           rowBytes:n * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrix* mx = [[MPSMatrix alloc] initWithBuffer:(half[i] ? xh : xf) descriptor:dx];
            MPSMatrix* mw = [[MPSMatrix alloc] initWithBuffer:wb[i].buf descriptor:dw];
            MPSMatrix* my = [[MPSMatrix alloc] initWithBuffer:yb[i] descriptor:dy];
            // A kernel object per call: MPS kernels must not be shared between threads.
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:g.device
                                                                            transposeLeft:NO
                                                                           transposeRight:YES
                                                                               resultRows:m
                                                                            resultColumns:n
                                                                          interiorColumns:k
                                                                                    alpha:1.0
                                                                                     beta:0.0];
            [mm encodeToCommandBuffer:cmd leftMatrix:mx rightMatrix:mw resultMatrix:my];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        const bool ok = cmd.status == MTLCommandBufferStatusCompleted;
        for (size_t i = 0; i < nw; ++i) {
            if (!yb[i]) continue;
            if (ok) std::memcpy(ys[i].ptr(), yb[i].contents, static_cast<size_t>(ys[i].numel()) * sizeof(float));
            g.release(yb[i]);
        }
        if (xh) g.release(xh);
        if (xf) g.release(xf);
        if (!ok) throw std::runtime_error("GPU: matrix multiply failed");
    }
    for (size_t i = 0; i < nw; ++i) {
        const Weight* b = bs.empty() ? nullptr : bs[i];
        if (!b) continue;
        const int64_t n = Ws[i]->shape[0];
        const Tensor& bias = b->f32();
        if (bias.numel() != n) throw std::invalid_argument("linear: bias does not match the weight");
        float* y = ys[i].ptr();
        for (int64_t r = 0; r < m; ++r)
            for (int64_t j = 0; j < n; ++j) y[r * n + j] += bias.data[j];
    }
    return ys;
}

// --- Gpu::Seq ---------------------------------------------------------------------------

struct Gpu::Seq::Impl {
    Gpu::Impl& g;
    struct Slot {
        id<MTLBuffer> buf = nil, half = nil;  // half: fp16 copy for half-precision multiplies
        int64_t floats = 0;
    };
    struct Op {
        enum Kind {
            Linear,
            LinearT,
            Norm,
            NormBwd,
            Act,
            Glu,
            Add,
            Copy,
            ActBwd,
            GluBwd,
            Rope,
            Attention,
            AttentionBwd,
            Pattern,
            Apply,
            DPattern,
            PatternBwd,
            KvAppend,
            RoundHalf,
            SegSum
        } kind;
        int a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0, i = 0, j = -1;
        int kb = -1;                        // Attention: each row's start in pk / pv (uint), or none
        int more[4] = {0, 0, 0, 0};         // AttentionBwd: delta, dq, dk, dv
        Gpu::Seq::AttnShape attn{};         // Attention
        int64_t heads = 0, D = 0, rot = 0;  // Rope
        float scale = 1.f;                  // Rope
        int64_t rows = 0, n = 0;
        int64_t offset = 0;             // Copy, KvAppend: where in slot a it starts (floats)
        int64_t offset_y = 0;           // Copy: where in slot c it goes
        const Tensor* W = nullptr;      // Norm, NormBwd
        const Tensor* bias = nullptr;   // Norm
        const Weight* lw = nullptr;     // Linear, LinearT
        const Weight* lbias = nullptr;  // Linear
        GpuAct act = GpuAct::Relu;
        float eps = 0.f;
        bool layernorm = false;
        bool inverse = false;  // Rope
    };
    std::vector<Slot> slots;
    std::vector<Op> ops;
    id<MTLBuffer> flag = nil;   // set by half_k when an input does not fit fp16
    id<MTLBuffer> split = nil;  // split-key attention's partial results (attn_split_k)
    size_t split_bytes = 0;
    id<MTLBuffer> halves = nil;  // fp16 copies of attention's inputs for the neural accelerators (attn_tensor_hk)
    size_t halves_bytes = 0;
    std::vector<id<MTLBuffer>> retired;  // replaced during an attempt: released once its command buffers finish

    // Encoding state of one attempt.
    id<MTLCommandBuffer> cmd = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::vector<bool> half_valid;

    explicit Impl(Gpu::Impl& gpu) : g(gpu) {}

    Slot& slot(int i) {
        if (i < 0 || static_cast<size_t>(i) >= slots.size() || !slots[i].buf)
            throw std::logic_error(std::format("Gpu::Seq: slot {} was not reserved", i));
        return slots[i];
    }
    void need(int i, int64_t floats) {
        if (slot(i).floats < floats) throw std::logic_error(std::format("Gpu::Seq: slot {} is too small", i));
    }
    id<MTLComputeCommandEncoder> compute() {
        if (!enc) enc = [cmd computeCommandEncoder];
        return enc;
    }
    void end_compute() {
        if (enc) [enc endEncoding];
        enc = nil;
    }
    void dispatch(id<MTLComputePipelineState> p, int64_t n) {
        const NSUInteger tg = std::min<NSUInteger>(256, p.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(n), 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    static uint32_t u32(int64_t n) {
        if (n < 0 || n > static_cast<int64_t>(UINT32_MAX)) throw std::length_error("Gpu::Seq: operation too large");
        return static_cast<uint32_t>(n);
    }

    // y (m, n) = x (m, k) W^T, W (n, k); or without trans_w, y = x W, W (k, n).
    // The multiply kernel for a shape, made once per thread and device and shared by every Seq on the
    // thread: a KV cache's Seq is new for each generation, and making kernels costs more than a token's
    // pass. (MPS kernels are not shared across threads; each holds its device, so a device's address can't
    // be reused while its kernels are kept.)
    MPSMatrixMultiplication* mm(int64_t m, int64_t n, int64_t k, bool trans_w = true) {
        thread_local std::map<std::tuple<const void*, int64_t, int64_t, int64_t, bool>, MPSMatrixMultiplication*> made;
        const auto key = std::make_tuple((__bridge const void*)g.device, m, n, k, trans_w);
        auto it = made.find(key);
        if (it != made.end()) return it->second;
        MPSMatrixMultiplication* p = [[MPSMatrixMultiplication alloc] initWithDevice:g.device
                                                                       transposeLeft:NO
                                                                      transposeRight:trans_w ? YES : NO
                                                                          resultRows:m
                                                                       resultColumns:n
                                                                     interiorColumns:k
                                                                               alpha:1.0
                                                                                beta:0.0];
        made.emplace(key, p);
        return p;
    }

    // Slot i's fp16 buffer, for an operation that writes its first n values there itself (plan_half_outputs).
    id<MTLBuffer> half_out(int i, int64_t n) {
        Slot& s = slot(i);
        const size_t bytes = static_cast<size_t>(n) * sizeof(__fp16);
        if (s.half && s.half.length < bytes) {
            retired.push_back(s.half);  // earlier command buffers of this attempt may still read it
            s.half = nil;
        }
        if (!s.half) s.half = g.acquire(bytes);
        return s.half;
    }

    // The slot an operation writes that a multiply may read next, and how many values: Norm, Act, Glu and
    // Attention. -1 for the others.
    static std::pair<int, int64_t> multiply_input(const Op& op) {
        switch (op.kind) {
            case Op::Norm: return {op.c, op.rows * op.W->numel()};
            case Op::Act:
            case Op::Glu: return {op.a, op.n};
            case Op::Attention: return {op.c, op.attn.rows * op.attn.H * op.attn.D};
            default: return {-1, 0};
        }
    }
    static bool mentions(const Op& o, int t) {
        for (const int x : {o.a, o.b, o.c, o.d, o.e, o.f, o.g, o.h, o.i, o.j, o.kb, o.more[0], o.more[1], o.more[2],
                            o.more[3]})
            if (x == t) return true;
        return false;
    }
    // For an fp16 attempt, per operation: kHalfOut where its output (multiply_input) is read by a half-precision
    // multiply before anything overwrites it, so it writes that fp16 copy itself instead of half_k making one
    // from its float32 values; with kSkipF32 too where nothing else reads those float32 values: no other operation
    // names the slot before a multiply or a norm overwrites all of it, within this run, so neither later runs nor
    // the host (hooks and captures read the slots between runs, or copy them) see what it held.
    static constexpr uint8_t kHalfOut = 1, kSkipF32 = 2;
    std::vector<uint8_t> plan_half_outputs() {
        std::vector<uint8_t> plan(ops.size(), 0);
        for (size_t i = 0; i < ops.size(); ++i) {
            const auto [t, n] = multiply_input(ops[i]);
            if (t < 0 || n == 0) continue;
            bool half_reader = false, other_reader = false, overwritten = false;
            for (size_t j = i + 1; j < ops.size() && !other_reader && !overwritten; ++j) {
                const Op& o = ops[j];
                const bool multiply = o.kind == Op::Linear || o.kind == Op::LinearT;
                if (multiply && o.a == t && o.c != t) {
                    const int64_t reads = o.rows * (o.kind == Op::Linear ? o.lw->shape[1] : o.lw->shape[0]);
                    const Gpu::Impl::WBuf wb = g.weight_for(*o.lw, true);
                    if (wb.buf && wb.half && reads <= n) half_reader = true;
                    else other_reader = true;
                    continue;
                }
                // Multiplies, norms and attention write their output (c) whole, without reading it.
                const int64_t writes = multiply ? o.rows * (o.kind == Op::Linear ? o.lw->shape[0] : o.lw->shape[1])
                                       : o.kind == Op::Norm || o.kind == Op::Attention ? multiply_input(o).second
                                                                                       : 0;
                const bool reads_it = o.a == t || (o.kind == Op::Attention &&
                                                   std::ranges::any_of(std::array{o.b, o.d, o.e, o.f, o.g, o.h, o.i,
                                                                                  o.j, o.kb},
                                                                       [t](int x) { return x == t; }));
                if (o.c == t && writes >= n && !reads_it) overwritten = true;
                else if (mentions(o, t)) other_reader = true;
            }
            if (half_reader) plan[i] = kHalfOut | (!other_reader && overwritten ? kSkipF32 : 0);
        }
        return plan;
    }
    uint8_t out_plan = 0;  // the plan of the operation being encoded

    // Slot i's first n values as fp16, made on the GPU (once, until something writes the slot).
    id<MTLBuffer> half_copy(int i, int64_t n) {
        Slot& s = slot(i);
        if (half_valid[i]) return s.half;
        const size_t bytes = static_cast<size_t>(n) * sizeof(__fp16);
        if (s.half && s.half.length < bytes) {
            g.release(s.half);
            s.half = nil;
        }
        if (!s.half) s.half = g.acquire(bytes);
        const uint32_t cnt = u32(n);
        id<MTLComputeCommandEncoder> e = compute();
        [e setComputePipelineState:g.half_k];
        [e setBuffer:s.buf offset:0 atIndex:0];
        [e setBuffer:s.half offset:0 atIndex:1];
        [e setBuffer:flag offset:0 atIndex:2];
        [e setBytes:&cnt length:sizeof cnt atIndex:3];
        dispatch(g.half_k, n);
        half_valid[i] = true;
        return s.half;
    }

    void encode_linear(const Op& op, bool fp16) {
        const Weight& W = *op.lw;
        const int64_t m = op.rows, n = W.shape[0], k = W.shape[1];
        need(op.a, m * k);
        need(op.c, m * n);
        if (m == 0 || n == 0) return;
        if (k == 0) throw std::logic_error("Gpu::Seq: linear with an empty input");
        Gpu::Impl::WBuf wb = fp16 ? g.weight_for(W, true) : Gpu::Impl::WBuf{};
        const bool half = wb.buf && wb.half;  // fp16 inputs
        id<MTLBuffer> in = slot(op.a).buf;
        if (half) {
            in = half_copy(op.a, m * k);
        } else {
            wb = g.weight_for(W, false);
        }
        end_compute();
        const MPSDataType type = half ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        const NSUInteger size = half ? sizeof(__fp16) : sizeof(float);
        const MPSDataType w_type = wb.half ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        const NSUInteger w_size = wb.half ? sizeof(__fp16) : sizeof(float);
        MPSMatrixDescriptor* dx = [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                                        columns:k
                                                                       rowBytes:k * size
                                                                       dataType:type];
        MPSMatrixDescriptor* dw = [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                                        columns:k
                                                                       rowBytes:k * w_size
                                                                       dataType:w_type];
        MPSMatrixDescriptor* dy = [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                                        columns:n
                                                                       rowBytes:n * sizeof(float)
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrix* mx = [[MPSMatrix alloc] initWithBuffer:in descriptor:dx];
        MPSMatrix* mw = [[MPSMatrix alloc] initWithBuffer:wb.buf descriptor:dw];
        MPSMatrix* my = [[MPSMatrix alloc] initWithBuffer:slot(op.c).buf descriptor:dy];
        [mm(m, n, k) encodeToCommandBuffer:cmd leftMatrix:mx rightMatrix:mw resultMatrix:my];
        if (op.lbias) {
            if (op.lbias->numel() != n) throw std::invalid_argument("Gpu::Seq: bias does not match the weight");
            const BiasArgs args{u32(m * n), u32(n)};
            id<MTLComputeCommandEncoder> e = compute();
            [e setComputePipelineState:g.bias_k];
            [e setBuffer:slot(op.c).buf offset:0 atIndex:0];
            [e setBuffer:g.weight_buffer(op.lbias->f32(), false) offset:0 atIndex:1];
            [e setBytes:&args length:sizeof args atIndex:2];
            dispatch(g.bias_k, m * n);
        }
    }

    // dx (m, k) = dy (m, n) W, W (n, k).
    void encode_linear_t(const Op& op, bool fp16) {
        const Weight& W = *op.lw;
        const int64_t m = op.rows, n = W.shape[0], k = W.shape[1];
        need(op.a, m * n);
        need(op.c, m * k);
        if (m == 0 || k == 0) return;
        if (n == 0) throw std::logic_error("Gpu::Seq: linear_t with an empty input");
        Gpu::Impl::WBuf wb = fp16 ? g.weight_for(W, true) : Gpu::Impl::WBuf{};
        const bool half = wb.buf && wb.half;  // fp16 inputs
        id<MTLBuffer> in = slot(op.a).buf;
        if (half) in = half_copy(op.a, m * n);
        else wb = g.weight_for(W, false);
        end_compute();
        MPSMatrixDescriptor* ddy =
            [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                  columns:n
                                                 rowBytes:n * (half ? sizeof(__fp16) : sizeof(float))
                                                 dataType:half ? MPSDataTypeFloat16 : MPSDataTypeFloat32];
        MPSMatrixDescriptor* dw =
            [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                  columns:k
                                                 rowBytes:k * (wb.half ? sizeof(__fp16) : sizeof(float))dataType:wb.half
                                                              ? MPSDataTypeFloat16
                                                              : MPSDataTypeFloat32];
        MPSMatrixDescriptor* ddx = [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                                         columns:k
                                                                        rowBytes:k * sizeof(float)
                                                                        dataType:MPSDataTypeFloat32];
        MPSMatrix* mdy = [[MPSMatrix alloc] initWithBuffer:in descriptor:ddy];
        MPSMatrix* mw = [[MPSMatrix alloc] initWithBuffer:wb.buf descriptor:dw];
        MPSMatrix* mdx = [[MPSMatrix alloc] initWithBuffer:slot(op.c).buf descriptor:ddx];
        [mm(m, k, n, false) encodeToCommandBuffer:cmd leftMatrix:mdy rightMatrix:mw resultMatrix:mdx];
    }

    void encode(const Op& op, bool fp16) {
        using enum Op::Kind;
        switch (op.kind) {
            case Linear: encode_linear(op, fp16); break;
            case LinearT: encode_linear_t(op, fp16); break;
            case NormBwd: {
                const int64_t d = op.W->numel();
                need(op.a, op.rows * d);
                need(op.b, op.rows * d);
                need(op.c, op.rows * d);
                if (op.rows == 0 || d == 0) break;
                const NormArgs args{u32(d), op.eps, op.layernorm ? 1u : 0u, 0u};
                id<MTLBuffer> wb = g.weight_buffer(*op.W, false);
                id<MTLComputeCommandEncoder> e = compute();
                [e setComputePipelineState:g.norm_bwd_k];
                [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                [e setBuffer:slot(op.b).buf offset:0 atIndex:1];
                [e setBuffer:wb offset:0 atIndex:2];
                [e setBuffer:slot(op.c).buf offset:0 atIndex:3];
                [e setBytes:&args length:sizeof args atIndex:4];
                const NSUInteger tg = std::min<NSUInteger>(256, g.norm_bwd_k.maxTotalThreadsPerThreadgroup);
                [e dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(op.rows), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                break;
            }
            case ActBwd:
            case GluBwd: {
                const bool glu = op.kind == Op::GluBwd;
                need(op.a, op.n);
                need(op.b, op.n);
                need(op.c, op.n);
                if (glu) {
                    need(op.d, op.n);
                    need(op.e, op.n);
                }
                if (op.n == 0) break;
                const ActArgs args{u32(op.n), static_cast<int32_t>(op.act), std::sqrt(2.f / std::numbers::pi_v<float>)};
                id<MTLComputeCommandEncoder> e = compute();
                [e setComputePipelineState:glu ? g.glu_bwd_k : g.act_bwd_k];
                [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                [e setBuffer:slot(op.b).buf offset:0 atIndex:1];
                [e setBuffer:slot(op.c).buf offset:0 atIndex:2];
                if (glu) {
                    [e setBuffer:slot(op.d).buf offset:0 atIndex:3];
                    [e setBuffer:slot(op.e).buf offset:0 atIndex:4];
                }
                [e setBytes:&args length:sizeof args atIndex:glu ? 5 : 3];
                dispatch(glu ? g.glu_bwd_k : g.act_bwd_k, op.n);
                break;
            }
            case Norm: {
                const int64_t d = op.W->numel();
                need(op.a, op.rows * d);
                need(op.c, op.rows * d);
                if (op.rows == 0 || d == 0) break;
                if (op.bias && op.bias->numel() != d) throw std::invalid_argument("Gpu::Seq: norm bias does not match");
                NormArgs args{u32(d), op.eps, op.layernorm ? 1u : 0u, op.bias ? 1u : 0u};
                args.half_out = out_plan & kHalfOut ? 1u : 0u;
                args.skip_f32 = out_plan & kSkipF32 ? 1u : 0u;
                id<MTLBuffer> wb = g.weight_buffer(*op.W, false);
                id<MTLBuffer> hb = args.half_out ? half_out(op.c, op.rows * d) : slot(op.c).buf;
                id<MTLComputeCommandEncoder> e = compute();
                [e setComputePipelineState:g.norm_k];
                [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                [e setBuffer:slot(op.c).buf offset:0 atIndex:1];
                [e setBuffer:wb offset:0 atIndex:2];
                [e setBuffer:op.bias ? g.weight_buffer(*op.bias, false) : wb offset:0 atIndex:3];
                [e setBytes:&args length:sizeof args atIndex:4];
                [e setBuffer:hb offset:0 atIndex:5];
                [e setBuffer:flag offset:0 atIndex:6];
                const NSUInteger tg = std::min<NSUInteger>(256, g.norm_k.maxTotalThreadsPerThreadgroup);
                [e dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(op.rows), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                break;
            }
            case Act:
            case Glu: {
                need(op.a, op.n);
                if (op.kind == Op::Glu) need(op.b, op.n);
                if (op.n == 0) break;
                ActArgs args{u32(op.n), static_cast<int32_t>(op.act), std::sqrt(2.f / std::numbers::pi_v<float>)};
                args.half_out = out_plan & kHalfOut ? 1u : 0u;
                args.skip_f32 = out_plan & kSkipF32 ? 1u : 0u;
                id<MTLBuffer> hb = args.half_out ? half_out(op.a, op.n) : slot(op.a).buf;
                const int at = op.kind == Op::Act ? 1 : 2;  // ActArgs' index; the fp16 buffer and flag follow
                id<MTLComputeCommandEncoder> e = compute();
                [e setComputePipelineState:op.kind == Op::Act ? g.act_k : g.glu_k];
                [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                if (op.kind == Op::Glu) [e setBuffer:slot(op.b).buf offset:0 atIndex:1];
                [e setBytes:&args length:sizeof args atIndex:at];
                [e setBuffer:hb offset:0 atIndex:at + 1];
                [e setBuffer:flag offset:0 atIndex:at + 2];
                dispatch(op.kind == Op::Act ? g.act_k : g.glu_k, op.n);
                break;
            }
            case RoundHalf: {
                need(op.a, op.n);
                if (op.n == 0) break;
                const uint32_t cnt = u32(op.n);
                id<MTLComputeCommandEncoder> e = compute();
                [e setComputePipelineState:g.round_half_k];
                [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                [e setBytes:&cnt length:sizeof cnt atIndex:1];
                dispatch(g.round_half_k, op.n);
                break;
            }
            case KvAppend: {  // rows = rows, heads, D, n = cap, rot = start, inverse = an fp16 cache
                const int64_t n = op.rows * op.heads * op.D;
                need(op.a, op.offset + n);
                need(op.c,
                     op.inverse ? (op.heads * op.n * op.D + 1) / 2 : op.heads * op.n * op.D);  // inverse: an fp16 cache
                if (op.rot + op.rows > op.n) throw std::logic_error("Gpu::Seq: kv_append past the cache's capacity");
                if (n == 0) break;
                const KvArgs args{u32(op.rows), u32(op.heads), u32(op.D), u32(op.n), u32(op.rot)};
                id<MTLComputeCommandEncoder> e = compute();
                [e setComputePipelineState:op.inverse ? g.kv_append_k_h : g.kv_append_k];
                [e setBuffer:slot(op.a).buf offset:static_cast<NSUInteger>(op.offset) * sizeof(float) atIndex:0];
                [e setBuffer:slot(op.c).buf offset:0 atIndex:1];
                [e setBytes:&args length:sizeof args atIndex:2];
                dispatch(g.kv_append_k, n);
                break;
            }
            case Rope: {
                const int64_t half = op.rot / 2, rows = op.rows * op.heads;
                need(op.a, rows * op.D);
                need(op.c, rows * op.D);
                need(op.d, std::max<int64_t>(half, 1));
                need(op.e, 4 * op.rows);
                const int64_t n_rot = rows * half, n_pass = rows * (op.D - op.rot);
                if (n_rot) {
                    const RopeArgs args{u32(op.heads),        u32(op.D), u32(half), u32(n_rot),
                                        op.inverse ? 1u : 0u, op.scale};
                    id<MTLComputeCommandEncoder> e = compute();
                    [e setComputePipelineState:g.rope_k];
                    [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                    [e setBuffer:slot(op.c).buf offset:0 atIndex:1];
                    [e setBuffer:slot(op.d).buf offset:0 atIndex:2];
                    [e setBuffer:slot(op.e).buf offset:0 atIndex:3];
                    [e setBytes:&args length:sizeof args atIndex:4];
                    dispatch(g.rope_k, n_rot);
                }
                if (n_pass) {
                    const PassArgs args{u32(op.D), u32(op.rot), u32(n_pass)};
                    id<MTLComputeCommandEncoder> e = compute();
                    [e setComputePipelineState:g.rope_pass_k];
                    [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                    [e setBuffer:slot(op.c).buf offset:0 atIndex:1];
                    [e setBytes:&args length:sizeof args atIndex:2];
                    dispatch(g.rope_pass_k, n_pass);
                }
                break;
            }
            case Attention: {
                const Gpu::Seq::AttnShape& A = op.attn;
                if (A.D <= 0 || A.D > kMaxHeadDim)
                    throw std::invalid_argument(
                        std::format("Gpu::Seq: attention needs a head size of 1 to {}", kMaxHeadDim));
                if (A.Hkv <= 0 || A.H % A.Hkv)
                    throw std::invalid_argument("Gpu::Seq: attention heads must group evenly");
                need(op.a, A.rows * A.H * A.D);
                need(op.b, A.rows * A.Hkv * A.D);
                need(op.d, A.rows * A.Hkv * A.D);
                need(op.c, A.rows * A.H * A.D);
                const int64_t prefix = A.half_prefix ? (A.Hkv * A.Tp * A.D + 1) / 2 : A.Hkv * A.Tp * A.D;  // in floats
                need(op.e, std::max<int64_t>(prefix, 1));
                need(op.f, std::max<int64_t>(prefix, 1));
                need(op.g, 4 * A.rows);
                if (A.has_slopes) need(op.h, A.H);
                if (op.j >= 0) need(op.j, A.rows * A.H);
                if (op.kb >= 0) need(op.kb, A.rows);
                if (A.rows == 0) break;
                AttnArgs args{u32(A.H),
                              u32(A.Hkv),
                              u32(A.D),
                              u32(A.Tp),
                              u32(A.window),
                              A.has_slopes ? 1u : 0u,
                              op.j >= 0 ? 1u : 0u,
                              op.kb >= 0 ? 1u : 0u,
                              A.scale,
                              A.cap};
                args.half_out = out_plan & kHalfOut ? 1u : 0u;
                args.skip_f32 = out_plan & kSkipF32 ? 1u : 0u;
                id<MTLBuffer> zh = args.half_out ? half_out(op.c, A.rows * A.H * A.D) : slot(op.c).buf;
                // Few rows over more keys than one chunk, without lse (only gradient passes ask for it): split the
                // keys across threadgroups (flash-decoding), then merge. Sized by the rows' positions and the
                // window (meta, written before the run), not by the cache's capacity A.Tp.
                const int64_t nsplit =
                    op.j < 0 ? Gpu::Seq::attn_split_chunks(static_cast<const uint32_t*>(slot(op.g).buf.contents),
                                                           A.rows, A.window)
                             : 0;
                if (nsplit > 0) {
                    ++g_split_dispatches;
                    g_split_chunks += nsplit;
                    const size_t bytes = static_cast<size_t>(A.rows * A.H * nsplit * (A.D + 2)) * sizeof(float);
                    if (split_bytes < bytes) {
                        if (split)
                            retired.push_back(split);  // earlier command buffers of this attempt may still read it
                        split = g.acquire(bytes);
                        split_bytes = bytes;
                    }
                    const uint32_t ns = u32(nsplit);
                    id<MTLComputeCommandEncoder> e = compute();
                    [e setComputePipelineState:A.half_prefix ? g.attn_split_k_h : g.attn_split_k];
                    [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                    [e setBuffer:slot(op.b).buf offset:0 atIndex:1];
                    [e setBuffer:slot(op.d).buf offset:0 atIndex:2];
                    [e setBuffer:split offset:0 atIndex:3];
                    [e setBuffer:slot(op.e).buf offset:0 atIndex:4];
                    [e setBuffer:slot(op.f).buf offset:0 atIndex:5];
                    [e setBuffer:slot(op.g).buf offset:0 atIndex:6];
                    [e setBuffer:slot(A.has_slopes ? op.h : op.g).buf offset:0 atIndex:7];
                    [e setBytes:&args length:sizeof args atIndex:8];
                    [e setBytes:&ns length:sizeof ns atIndex:9];
                    [e setBuffer:slot(op.kb >= 0 ? op.kb : op.g).buf offset:0 atIndex:10];
                    const NSUInteger tg = std::min<NSUInteger>(256, g.attn_split_k.maxTotalThreadsPerThreadgroup);
                    [e dispatchThreadgroups:MTLSizeMake(NSUInteger(u32(A.rows * A.H * nsplit)), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    id<MTLComputeCommandEncoder> e2 = compute();
                    [e2 setComputePipelineState:g.attn_combine_k];
                    [e2 setBuffer:split offset:0 atIndex:0];
                    [e2 setBuffer:slot(op.c).buf offset:0 atIndex:1];
                    [e2 setBytes:&args length:sizeof args atIndex:2];
                    [e2 setBytes:&ns length:sizeof ns atIndex:3];
                    [e2 setBuffer:zh offset:0 atIndex:4];
                    [e2 setBuffer:flag offset:0 atIndex:5];
                    const NSUInteger tg2 = std::min<NSUInteger>(128, g.attn_combine_k.maxTotalThreadsPerThreadgroup);
                    [e2 dispatchThreadgroups:MTLSizeMake(NSUInteger(u32(A.rows * A.H)), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];
                    break;
                }
                const bool tiled = A.blocks > 0 && A.D <= 128 && A.D % 8 == 0;
                if (tiled) need(op.i, 4 * A.blocks);
                if (tiled && (A.block_rows < 8 || A.block_rows > 128 || A.block_rows % 8))
                    throw std::invalid_argument(std::format(
                        "Gpu::Seq: attention blocks hold 8 to 128 rows, a multiple of 8 (got {})", A.block_rows));
                // fp16 runs take half-precision products, unless lse is wanted (gradients, the pattern): it must
                // match the scores those recompute in float.
                const bool half_math = fp16 && op.j < 0;
                // The neural accelerators where available: in fp16 runs on fp16 copies of q, k, v and the earlier
                // positions' keys and values (made here, flagging values outside fp16's range); otherwise on the
                // float32 values, unless those keys and values are fp16 (the tiled kernel then).
                id<MTLComputePipelineState> tensor_k =
                    tiled && A.block_rows % 16 == 0 && g_attn_tensor.load() && (half_math || !A.half_prefix)
                        ? g.attn_tensor_kernel(A.D, half_math)
                        : nil;
                if (tensor_k) {
                    const int64_t nq = A.rows * A.H * A.D, nkv = A.rows * A.Hkv * A.D, np = A.Hkv * A.Tp * A.D;
                    const bool copy_prefix = half_math && !A.half_prefix && A.Tp > 0;
                    id<MTLComputeCommandEncoder> e = compute();
                    // Byte offsets of q, k, v and pk, pv in `halves` (16-byte aligned).
                    auto al = [](int64_t n) { return static_cast<NSUInteger>((n * 2 + 15) / 16 * 16); };
                    const NSUInteger oq = 0, ok = al(nq), ov = ok + al(nkv), op_k = ov + al(nkv),
                                     op_v = op_k + (copy_prefix ? al(np) : 0), end = op_v + (copy_prefix ? al(np) : 0);
                    if (half_math) {
                        if (halves_bytes < end) {
                            if (halves) retired.push_back(halves);  // earlier command buffers may still read it
                            halves = g.acquire(end);
                            halves_bytes = end;
                        }
                        auto to_half = [&](id<MTLBuffer> src, NSUInteger dst_off, int64_t n) {
                            const uint32_t n32 = u32(n);
                            [e setComputePipelineState:g.half_k];
                            [e setBuffer:src offset:0 atIndex:0];
                            [e setBuffer:halves offset:dst_off atIndex:1];
                            [e setBuffer:flag offset:0 atIndex:2];
                            [e setBytes:&n32 length:sizeof n32 atIndex:3];
                            dispatch(g.half_k, n);
                        };
                        to_half(slot(op.a).buf, oq, nq);
                        to_half(slot(op.b).buf, ok, nkv);
                        to_half(slot(op.d).buf, ov, nkv);
                        if (copy_prefix) {
                            to_half(slot(op.e).buf, op_k, np);
                            to_half(slot(op.f).buf, op_v, np);
                        }
                    }
                    [e setComputePipelineState:tensor_k];
                    if (half_math) {
                        [e setBuffer:halves offset:oq atIndex:0];
                        [e setBuffer:halves offset:ok atIndex:1];
                        [e setBuffer:halves offset:ov atIndex:2];
                    } else {
                        [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                        [e setBuffer:slot(op.b).buf offset:0 atIndex:1];
                        [e setBuffer:slot(op.d).buf offset:0 atIndex:2];
                    }
                    [e setBuffer:slot(op.c).buf offset:0 atIndex:3];
                    if (copy_prefix) {
                        [e setBuffer:halves offset:op_k atIndex:4];
                        [e setBuffer:halves offset:op_v atIndex:5];
                    } else {
                        [e setBuffer:slot(op.e).buf offset:0 atIndex:4];
                        [e setBuffer:slot(op.f).buf offset:0 atIndex:5];
                    }
                    [e setBuffer:slot(op.i).buf offset:0 atIndex:6];
                    [e setBuffer:slot(A.has_slopes ? op.h : op.g).buf offset:0 atIndex:7];
                    [e setBytes:&args length:sizeof args atIndex:8];
                    [e setBuffer:slot(op.j >= 0 ? op.j : op.c).buf offset:0 atIndex:9];
                    [e setBuffer:slot(op.kb >= 0 ? op.kb : op.g).buf offset:0 atIndex:10];
                    [e setBuffer:zh offset:0 atIndex:11];
                    [e setBuffer:flag offset:0 atIndex:12];
                    const NSUInteger threads = NSUInteger(2 * A.block_rows);  // a simdgroup per 16 rows
                    [e dispatchThreadgroups:MTLSizeMake(NSUInteger(u32(A.blocks * A.H)), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                    break;
                }
                id<MTLComputeCommandEncoder> e = compute();
                [e setComputePipelineState:tiled ? g.attn_mma_kernel(A.D, A.block_rows, half_math, A.half_prefix)
                                                 : (A.half_prefix ? g.attn_k_h : g.attn_k)];
                [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                [e setBuffer:slot(op.b).buf offset:0 atIndex:1];
                [e setBuffer:slot(op.d).buf offset:0 atIndex:2];
                [e setBuffer:slot(op.c).buf offset:0 atIndex:3];
                [e setBuffer:slot(op.e).buf offset:0 atIndex:4];
                [e setBuffer:slot(op.f).buf offset:0 atIndex:5];
                [e setBuffer:slot(tiled ? op.i : op.g).buf offset:0 atIndex:6];
                [e setBuffer:slot(A.has_slopes ? op.h : op.g).buf offset:0 atIndex:7];
                [e setBytes:&args length:sizeof args atIndex:8];
                [e setBuffer:slot(op.j >= 0 ? op.j : op.c).buf offset:0 atIndex:9];
                [e setBuffer:slot(op.kb >= 0 ? op.kb : op.g).buf offset:0 atIndex:10];
                [e setBuffer:flag offset:0 atIndex:tiled ? 11 : 12];
                [e setBuffer:zh offset:0 atIndex:tiled ? 12 : 11];
                if (tiled) {
                    [e dispatchThreadgroups:MTLSizeMake(NSUInteger(u32(A.blocks * A.H)), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(NSUInteger(4 * A.block_rows), 1, 1)];
                    break;
                }
                const NSUInteger tg = std::min<NSUInteger>(128, g.attn_k.maxTotalThreadsPerThreadgroup);
                [e dispatchThreadgroups:MTLSizeMake(NSUInteger(u32(A.rows * A.H)), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                break;
            }
            case Pattern:
            case Apply: {
                const Gpu::Seq::AttnShape& A = op.attn;
                if (A.Hkv <= 0 || A.H % A.Hkv)
                    throw std::invalid_argument("Gpu::Seq: attention heads must group evenly");
                const int64_t T = A.rows;
                const AttnArgs args{u32(A.H), u32(A.Hkv), u32(A.D), 0u,   u32(A.window), A.has_slopes ? 1u : 0u,
                                    0u,       0u,         A.scale,  A.cap};
                const uint32_t t32 = u32(T);
                id<MTLComputeCommandEncoder> e = compute();
                if (op.kind == Op::Pattern) {  // q a, k b, lse f, slopes h, P c
                    need(op.a, T * A.H * A.D);
                    need(op.b, T * A.Hkv * A.D);
                    need(op.f, T * A.H);
                    if (A.has_slopes) need(op.h, A.H);
                    need(op.c, A.H * T * T);
                    if (T == 0) break;
                    [e setComputePipelineState:g.attn_pattern_k];
                    [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                    [e setBuffer:slot(op.b).buf offset:0 atIndex:1];
                    [e setBuffer:slot(op.f).buf offset:0 atIndex:2];
                    [e setBuffer:slot(A.has_slopes ? op.h : op.f).buf offset:0 atIndex:3];
                    [e setBytes:&args length:sizeof args atIndex:4];
                    [e setBuffer:slot(op.c).buf offset:0 atIndex:5];
                    [e setBytes:&t32 length:sizeof t32 atIndex:6];
                    dispatch(g.attn_pattern_k, A.H * T * T);
                } else {  // P a, v d, z c
                    need(op.a, A.H * T * T);
                    need(op.d, T * A.Hkv * A.D);
                    need(op.c, T * A.H * A.D);
                    if (T == 0) break;
                    [e setComputePipelineState:g.attn_apply_k];
                    [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                    [e setBuffer:slot(op.d).buf offset:0 atIndex:1];
                    [e setBuffer:slot(op.c).buf offset:0 atIndex:2];
                    [e setBytes:&args length:sizeof args atIndex:3];
                    [e setBytes:&t32 length:sizeof t32 atIndex:4];
                    dispatch(g.attn_apply_k, T * A.H * A.D);
                }
                break;
            }
            case DPattern:
            case PatternBwd: {
                const Gpu::Seq::AttnShape& A = op.attn;
                if (A.Hkv <= 0 || A.H % A.Hkv)
                    throw std::invalid_argument("Gpu::Seq: attention heads must group evenly");
                const int64_t T = A.rows, nq = T * A.H * A.D, nkv = T * A.Hkv * A.D, np = A.H * T * T;
                const AttnArgs args{u32(A.H), u32(A.Hkv), u32(A.D), 0u,   u32(A.window), A.has_slopes ? 1u : 0u,
                                    0u,       0u,         A.scale,  A.cap};
                const uint32_t t32 = u32(T);
                // dP = dz v^T: DPattern's dz a, v d, dP c; PatternBwd's dz e, v d, dP g.
                const int dz = op.kind == Op::DPattern ? op.a : op.e, dP = op.kind == Op::DPattern ? op.c : op.g;
                need(dz, nq);
                need(op.d, nkv);
                need(dP, np);
                if (op.kind == Op::PatternBwd) {  // q a, k b, z c, P f, dS h; delta, dq, dk, dv in more
                    need(op.a, nq);
                    need(op.b, nkv);
                    need(op.c, nq);
                    need(op.f, np);
                    need(op.h, np);
                    need(op.more[0], T * A.H);
                    need(op.more[1], nq);
                    need(op.more[2], nkv);
                    need(op.more[3], nkv);
                }
                if (T == 0) break;
                id<MTLComputeCommandEncoder> e = compute();
                auto run_k = [&](id<MTLComputePipelineState> k, std::initializer_list<int> bufs, int64_t n) {
                    [e setComputePipelineState:k];
                    NSUInteger i = 0;
                    for (int b : bufs) [e setBuffer:slot(b).buf offset:0 atIndex:i++];
                    [e setBytes:&args length:sizeof args atIndex:i++];
                    [e setBytes:&t32 length:sizeof t32 atIndex:i];
                    dispatch(k, n);
                };
                run_k(g.attn_dpattern_k, {dz, op.d, dP}, np);
                if (op.kind == Op::DPattern) break;
                {
                    const uint32_t a2[2] = {u32(A.D), u32(T * A.H)};
                    [e setComputePipelineState:g.attn_delta_k];
                    [e setBuffer:slot(op.e).buf offset:0 atIndex:0];
                    [e setBuffer:slot(op.c).buf offset:0 atIndex:1];
                    [e setBuffer:slot(op.more[0]).buf offset:0 atIndex:2];
                    [e setBytes:a2 length:sizeof a2 atIndex:3];
                    dispatch(g.attn_delta_k, T * A.H);
                }
                run_k(g.attn_dscore_k, {op.a, op.b, op.f, op.g, op.more[0], op.h}, np);
                run_k(g.attn_apply_k, {op.h, op.b, op.more[1]}, nq);       // dq = dS k
                run_k(g.attn_apply_t_k, {op.h, op.a, op.more[2]}, nkv);    // dk = dS^T q
                run_k(g.attn_apply_t_k, {op.f, op.e, op.more[3]}, nkv);    // dv = P^T dz
                break;
            }
            case AttentionBwd: {
                const Gpu::Seq::AttnShape& A = op.attn;
                if (A.D <= 0 || A.D > kMaxHeadDim)
                    throw std::invalid_argument(
                        std::format("Gpu::Seq: attention needs a head size of 1 to {}", kMaxHeadDim));
                if (A.Hkv <= 0 || A.H % A.Hkv)
                    throw std::invalid_argument("Gpu::Seq: attention heads must group evenly");
                const int64_t nq = A.rows * A.H * A.D, nkv = A.rows * A.Hkv * A.D;
                need(op.a, nq);
                need(op.b, nkv);
                need(op.d, nkv);
                need(op.c, nq);
                need(op.e, nq);
                need(op.f, A.rows * A.H);
                need(op.g, 4 * A.rows);
                if (A.has_slopes) need(op.h, A.H);
                need(op.more[0], A.rows * A.H);
                need(op.more[1], nq);
                need(op.more[2], nkv);
                need(op.more[3], nkv);
                if (A.rows == 0) break;
                {
                    const uint32_t args[2] = {u32(A.D), u32(A.rows * A.H)};
                    id<MTLComputeCommandEncoder> e = compute();
                    [e setComputePipelineState:g.attn_delta_k];
                    [e setBuffer:slot(op.e).buf offset:0 atIndex:0];
                    [e setBuffer:slot(op.c).buf offset:0 atIndex:1];
                    [e setBuffer:slot(op.more[0]).buf offset:0 atIndex:2];
                    [e setBytes:args length:sizeof args atIndex:3];
                    dispatch(g.attn_delta_k, A.rows * A.H);
                }
                const AttnArgs args{u32(A.H), u32(A.Hkv), u32(A.D), 0u,   u32(A.window), A.has_slopes ? 1u : 0u,
                                    0u,       0u,         A.scale,  A.cap};
                // The neural accelerators where available, on the forward pass's blocks of rows.
                using Pipes = std::pair<id<MTLComputePipelineState>, id<MTLComputePipelineState>>;
                const auto [dq_k, dkv_k] = op.i >= 0 && A.blocks > 0 && A.block_rows % 16 == 0 && g_attn_tensor.load()
                                               ? g.attn_tensor_bwd(A.D)
                                               : Pipes{};
                if (dq_k && dkv_k) {
                    need(op.i, 4 * A.blocks);
                    const NSUInteger threads = NSUInteger(2 * A.block_rows);  // a simdgroup per 16 rows
                    for (int pass = 0; pass < 2; ++pass) {
                        id<MTLComputeCommandEncoder> e = compute();
                        [e setComputePipelineState:pass == 0 ? dq_k : dkv_k];
                        [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                        [e setBuffer:slot(op.b).buf offset:0 atIndex:1];
                        [e setBuffer:slot(op.d).buf offset:0 atIndex:2];
                        [e setBuffer:slot(op.e).buf offset:0 atIndex:3];
                        [e setBuffer:slot(op.f).buf offset:0 atIndex:4];
                        [e setBuffer:slot(op.more[0]).buf offset:0 atIndex:5];
                        [e setBuffer:slot(op.i).buf offset:0 atIndex:6];
                        [e setBuffer:slot(A.has_slopes ? op.h : op.g).buf offset:0 atIndex:7];
                        [e setBytes:&args length:sizeof args atIndex:8];
                        if (pass == 0) {
                            [e setBuffer:slot(op.more[1]).buf offset:0 atIndex:9];
                        } else {
                            [e setBuffer:slot(op.more[2]).buf offset:0 atIndex:9];
                            [e setBuffer:slot(op.more[3]).buf offset:0 atIndex:10];
                            [e setBuffer:slot(op.g).buf offset:0 atIndex:11];
                        }
                        const NSUInteger groups = NSUInteger(u32(A.blocks * (pass == 0 ? A.H : A.Hkv)));
                        [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                    }
                    break;
                }
                auto common = [&](id<MTLComputeCommandEncoder> e) {
                    [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                    [e setBuffer:slot(op.b).buf offset:0 atIndex:1];
                    [e setBuffer:slot(op.d).buf offset:0 atIndex:2];
                    [e setBuffer:slot(op.e).buf offset:0 atIndex:3];
                    [e setBuffer:slot(op.f).buf offset:0 atIndex:4];
                    [e setBuffer:slot(op.more[0]).buf offset:0 atIndex:5];
                    [e setBuffer:slot(op.g).buf offset:0 atIndex:6];
                    [e setBuffer:slot(A.has_slopes ? op.h : op.g).buf offset:0 atIndex:7];
                    [e setBytes:&args length:sizeof args atIndex:8];
                };
                {
                    id<MTLComputeCommandEncoder> e = compute();
                    [e setComputePipelineState:g.attn_bwd_dq_k];
                    common(e);
                    [e setBuffer:slot(op.more[1]).buf offset:0 atIndex:9];
                    const NSUInteger tg = std::min<NSUInteger>(128, g.attn_bwd_dq_k.maxTotalThreadsPerThreadgroup);
                    [e dispatchThreadgroups:MTLSizeMake(NSUInteger(u32(A.rows * A.H)), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
                {
                    id<MTLComputeCommandEncoder> e = compute();
                    [e setComputePipelineState:g.attn_bwd_dkv_k];
                    common(e);
                    [e setBuffer:slot(op.more[2]).buf offset:0 atIndex:9];
                    [e setBuffer:slot(op.more[3]).buf offset:0 atIndex:10];
                    const NSUInteger tg = std::min<NSUInteger>(128, g.attn_bwd_dkv_k.maxTotalThreadsPerThreadgroup);
                    [e dispatchThreadgroups:MTLSizeMake(NSUInteger(u32(A.rows * A.Hkv)), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
                break;
            }
            case SegSum: {  // x a, y c; S rows, segments of n rows, first offset, last offset_y, width D
                need(op.a, op.rows * op.n * op.D);
                need(op.c, op.rows * op.D);
                if (op.rows == 0 || op.D == 0) break;
                const uint32_t args[4] = {u32(op.n), u32(op.offset), u32(op.offset_y), u32(op.D)};
                id<MTLComputeCommandEncoder> e = compute();
                [e setComputePipelineState:g.segment_sum_k];
                [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                [e setBuffer:slot(op.c).buf offset:0 atIndex:1];
                [e setBytes:args length:sizeof args atIndex:2];
                const NSUInteger tg = std::min<NSUInteger>(256, g.segment_sum_k.maxTotalThreadsPerThreadgroup);
                [e dispatchThreads:MTLSizeMake(NSUInteger(op.D), NSUInteger(op.rows), 1)
                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                break;
            }
            case Add:
            case Copy: {
                need(op.a, op.n + op.offset);
                need(op.c, op.n + (op.kind == Op::Copy ? op.offset_y : 0));
                if (op.kind == Op::Add) need(op.b, op.n);
                if (op.n == 0) break;
                const uint32_t cnt = u32(op.n);
                id<MTLComputeCommandEncoder> e = compute();
                if (op.kind == Op::Add) {
                    [e setComputePipelineState:g.add_k];
                    [e setBuffer:slot(op.a).buf offset:0 atIndex:0];
                    [e setBuffer:slot(op.b).buf offset:0 atIndex:1];
                    [e setBuffer:slot(op.c).buf offset:0 atIndex:2];
                    [e setBytes:&cnt length:sizeof cnt atIndex:3];
                    dispatch(g.add_k, op.n);
                } else {
                    [e setComputePipelineState:g.copy_k];
                    [e setBuffer:slot(op.a).buf offset:static_cast<NSUInteger>(op.offset) * sizeof(float) atIndex:0];
                    [e setBuffer:slot(op.c).buf offset:static_cast<NSUInteger>(op.offset_y) * sizeof(float) atIndex:1];
                    [e setBytes:&cnt length:sizeof cnt atIndex:2];
                    dispatch(g.copy_k, op.n);
                }
                break;
            }
        }
        // Whatever the operation wrote no longer matches its fp16 copy.
        if (op.kind == Op::GluBwd) {
            half_valid[op.d] = false;
            half_valid[op.e] = false;
        } else if (op.kind == Op::AttentionBwd || op.kind == Op::PatternBwd) {  // delta, dq, dk, dv
            for (const int i : op.more) half_valid[i] = false;
        } else {
            half_valid[op.kind == Op::Act || op.kind == Op::Glu || op.kind == Op::RoundHalf ? op.a : op.c] = false;
        }
        if (out_plan & kHalfOut) {  // it wrote its fp16 copy itself (plan_half_outputs)
            half_valid[multiply_input(op).first] = true;
            ++g_half_written;
            if (out_plan & kSkipF32) ++g_f32_skipped;
        }
    }

    // One attempt; true if fp16 was asked for and an input did not fit.
    // One attempt; true if fp16 was asked for and an input did not fit. The work goes to the GPU in
    // several command buffers, one committed every commit_linears() linear layers, so that the GPU runs
    // the first while the CPU encodes the rest (encoding MPS's multiplies costs ~12 us each: a decode pass's
    // 113 took ~1.4 ms, which the GPU otherwise waited out). One queue runs them in order; the attempt
    // waits for all of them.
    bool attempt(bool fp16) {
        @autoreleasepool {
            *static_cast<uint32_t*>(flag.contents) = 0;
            cmd = [g.queue commandBuffer];
            half_valid.assign(slots.size(), false);
            std::vector<id<MTLCommandBuffer>> sent;
            auto wait_sent = [&] {
                bool ok = true;
                for (id<MTLCommandBuffer> c : sent) {
                    [c waitUntilCompleted];
                    ok = ok && c.status == MTLCommandBufferStatusCompleted;
                }
                for (id<MTLBuffer> b : retired) g.release(b);  // no command buffer reads them any more
                retired.clear();
                return ok;
            };
            const int64_t every = commit_linears();
            const std::vector<uint8_t> plan =
                fp16 && g_half_outputs.load() ? plan_half_outputs() : std::vector<uint8_t>(ops.size(), 0);
            try {
                int64_t linears = 0;
                for (size_t i = 0; i < ops.size(); ++i) {
                    const Op& op = ops[i];
                    out_plan = plan[i];
                    encode(op, fp16);
                    if ((op.kind == Op::Linear || op.kind == Op::LinearT) && ++linears % every == 0 &&
                        &op != &ops.back()) {
                        end_compute();
                        [cmd commit];
                        sent.push_back(cmd);
                        cmd = [g.queue commandBuffer];
                    }
                }
                end_compute();
            } catch (...) {
                end_compute();
                cmd = nil;
                wait_sent();  // what was committed still reads the slots
                throw;
            }
            [cmd commit];
            sent.push_back(cmd);
            cmd = nil;
            if (!wait_sent()) throw std::runtime_error("GPU: a batched layer failed");
            return fp16 && *static_cast<uint32_t*>(flag.contents) != 0;
        }
    }
};

Gpu::Seq::Seq(Gpu& gpu) : impl_(new Impl(*gpu.impl_)) {
    gpu.impl_->load_kernels();
    impl_->flag = gpu.impl_->acquire(sizeof(uint32_t));
}

Gpu::Seq::~Seq() {
    Impl& s = *impl_;
    size_t bytes = 0;  // what this pass gives back
    auto give = [&](id<MTLBuffer> b) {
        if (!b) return;
        bytes += b.length;
        s.g.release(b);
    };
    for (Impl::Slot& slot : s.slots) {
        give(slot.buf);
        give(slot.half);
    }
    give(s.flag);
    give(s.split);
    give(s.halves);
    s.g.trim(std::max(bytes, kPoolFloor));
}

float* Gpu::Seq::reserve(int slot, int64_t floats) {
    if (slot < 0) throw std::invalid_argument("Gpu::Seq: negative slot");
    Impl& s = *impl_;
    if (static_cast<size_t>(slot) >= s.slots.size()) s.slots.resize(static_cast<size_t>(slot) + 1);
    Impl::Slot& sl = s.slots[slot];
    if (!sl.buf || sl.floats < floats) {
        if (sl.buf) s.g.release(sl.buf);
        sl.buf = s.g.acquire(static_cast<size_t>(std::max<int64_t>(floats, 1)) * sizeof(float));
        sl.floats = floats;
    }
    return static_cast<float*>(sl.buf.contents);
}

float* Gpu::Seq::data(int slot) { return static_cast<float*>(impl_->slot(slot).buf.contents); }

void Gpu::Seq::linear(int x, int y, int64_t rows, const Weight& W, const Weight* b) {
    if (W.dim() != 2) throw std::invalid_argument("linear weight must be 2-D");
    if (b && b->is_fp16()) throw std::invalid_argument("Gpu::Seq: linear biases must be float32");
    Impl::Op op{Impl::Op::Linear};
    op.a = x;
    op.c = y;
    op.rows = rows;
    op.lw = &W;
    op.lbias = b;
    impl_->ops.push_back(op);
}

void Gpu::Seq::norm(int x, int y, int64_t rows, const Tensor& w, const Tensor* b, bool layernorm, float eps) {
    if (b && !layernorm) throw std::invalid_argument("Gpu::Seq: rmsnorm has no bias");
    Impl::Op op{Impl::Op::Norm};
    op.a = x;
    op.c = y;
    op.rows = rows;
    op.W = &w;
    op.bias = b;
    op.layernorm = layernorm;
    op.eps = eps;
    impl_->ops.push_back(op);
}

void Gpu::Seq::activate(int x, int64_t n, GpuAct act) {
    Impl::Op op{Impl::Op::Act};
    op.a = x;
    op.n = n;
    op.act = act;
    impl_->ops.push_back(op);
}

void Gpu::Seq::glu(int gate, int up, int64_t n, GpuAct act) {
    Impl::Op op{Impl::Op::Glu};
    op.a = gate;
    op.b = up;
    op.n = n;
    op.act = act;
    impl_->ops.push_back(op);
}

void Gpu::Seq::add(int a, int b, int out, int64_t n) {
    Impl::Op op{Impl::Op::Add};
    op.a = a;
    op.b = b;
    op.c = out;
    op.n = n;
    impl_->ops.push_back(op);
}

void Gpu::Seq::copy(int x, int y, int64_t n, int64_t x_offset, int64_t y_offset) {
    if (x_offset < 0 || y_offset < 0) throw std::invalid_argument("Gpu::Seq: negative copy offset");
    Impl::Op op{Impl::Op::Copy};
    op.a = x;
    op.c = y;
    op.n = n;
    op.offset = x_offset;
    op.offset_y = y_offset;
    impl_->ops.push_back(op);
}

void Gpu::Seq::segment_sum(int x, int y, int64_t segments, int64_t T, int64_t first, int64_t last, int64_t d) {
    if (first < 0 || first > last || last > T) throw std::invalid_argument("Gpu::Seq: segment_sum rows out of range");
    Impl::Op op{Impl::Op::SegSum};
    op.a = x;
    op.c = y;
    op.rows = segments;
    op.n = T;
    op.offset = first;
    op.offset_y = last;
    op.D = d;
    impl_->ops.push_back(op);
}

void Gpu::Seq::linear_t(int dy, int dx, int64_t rows, const Weight& W) {
    if (W.dim() != 2) throw std::invalid_argument("linear weight must be 2-D");
    Impl::Op op{Impl::Op::LinearT};
    op.a = dy;
    op.c = dx;
    op.rows = rows;
    op.lw = &W;
    impl_->ops.push_back(op);
}

void Gpu::Seq::norm_backward(int x, int dy, int dx, int64_t rows, const Tensor& w, bool layernorm, float eps) {
    Impl::Op op{Impl::Op::NormBwd};
    op.a = x;
    op.b = dy;
    op.c = dx;
    op.rows = rows;
    op.W = &w;
    op.layernorm = layernorm;
    op.eps = eps;
    impl_->ops.push_back(op);
}

void Gpu::Seq::round_half(int x, int64_t n) {
    Impl::Op op{Impl::Op::RoundHalf};
    op.a = x;
    op.n = n;
    impl_->ops.push_back(op);
}

void Gpu::Seq::kv_append(int src, int dst, int64_t rows, int64_t heads, int64_t D, int64_t cap, int64_t start,
                         int64_t src_row, bool half) {
    if (src == dst) throw std::invalid_argument("Gpu::Seq: kv_append into the slot it reads");
    if (src_row < 0) throw std::invalid_argument("Gpu::Seq: negative kv_append row");
    Impl::Op op{Impl::Op::KvAppend};
    op.inverse = half;
    op.offset = src_row * heads * D;
    op.a = src;
    op.c = dst;
    op.rows = rows;
    op.heads = heads;
    op.D = D;
    op.n = cap;
    op.rot = start;
    impl_->ops.push_back(op);
}

void Gpu::Seq::rope(int x, int y, int64_t rows, int64_t heads, int64_t D, int64_t rot, int inv_freq, int meta,
                    bool inverse, float scale) {
    if (rot < 0 || rot % 2 || rot > D)
        throw std::invalid_argument("Gpu::Seq: RoPE rotates an even number of values, at most D");
    if (x == y) throw std::invalid_argument("Gpu::Seq: RoPE works out of place");
    Impl::Op op{Impl::Op::Rope};
    op.a = x;
    op.c = y;
    op.d = inv_freq;
    op.e = meta;
    op.rows = rows;
    op.heads = heads;
    op.D = D;
    op.rot = rot;
    op.inverse = inverse;
    op.scale = scale;
    impl_->ops.push_back(op);
}

Gpu::Seq::SplitCounts Gpu::Seq::split_counts() { return {g_split_dispatches.load(), g_split_chunks.load()}; }
Gpu::Seq::HalfOutputCounts Gpu::Seq::half_output_counts() { return {g_half_written.load(), g_f32_skipped.load()}; }

void Gpu::Seq::attention(int q, int k, int v, int z, int pk, int pv, int meta, int slopes, const AttnShape& shape,
                         int blk, int lse, int kbase) {
    if (z == q || z == k || z == v) throw std::invalid_argument("Gpu::Seq: attention writes z to a slot of its own");
    if (lse >= 0 && (lse == q || lse == k || lse == v || lse == z))
        throw std::invalid_argument("Gpu::Seq: attention writes lse to a slot of its own");
    Impl::Op op{Impl::Op::Attention};
    op.a = q;
    op.b = k;
    op.c = z;
    op.d = v;
    op.e = pk;
    op.f = pv;
    op.g = meta;
    op.h = slopes;
    op.i = blk;
    op.j = lse;
    op.kb = kbase;
    op.attn = shape;
    impl_->ops.push_back(op);
}

void Gpu::Seq::attention_pattern(int q, int k, int lse, int slopes, int P, const AttnShape& shape) {
    if (P == q || P == k || P == lse) throw std::invalid_argument("Gpu::Seq: the pattern goes to a slot of its own");
    Impl::Op op{Impl::Op::Pattern};
    op.a = q;
    op.b = k;
    op.f = lse;
    op.h = slopes;
    op.c = P;
    op.attn = shape;
    impl_->ops.push_back(op);
}

void Gpu::Seq::attention_apply(int P, int v, int z, const AttnShape& shape) {
    if (z == P || z == v) throw std::invalid_argument("Gpu::Seq: attention writes z to a slot of its own");
    Impl::Op op{Impl::Op::Apply};
    op.a = P;
    op.d = v;
    op.c = z;
    op.attn = shape;
    impl_->ops.push_back(op);
}

void Gpu::Seq::attention_dpattern(int dz, int v, int dP, const AttnShape& shape) {
    if (dP == dz || dP == v) throw std::invalid_argument("Gpu::Seq: the pattern's gradient goes to a slot of its own");
    Impl::Op op{Impl::Op::DPattern};
    op.a = dz;
    op.d = v;
    op.c = dP;
    op.attn = shape;
    impl_->ops.push_back(op);
}

void Gpu::Seq::attention_backward_pattern(const AttnSlots& in, int P, int dP, int dS, int delta, int dq, int dk, int dv,
                                          const AttnShape& shape) {
    const int outs[] = {dP, dS, delta, dq, dk, dv};
    for (int o : outs) {
        for (int i : {in.q, in.k, in.v, in.z, in.dz, P})
            if (o == i) throw std::invalid_argument("Gpu::Seq: attention's backward pass writes to slots of its own");
        if (std::ranges::count(outs, o) != 1)
            throw std::invalid_argument("Gpu::Seq: attention's backward pass writes six different slots");
    }
    if (shape.Tp != 0) throw std::invalid_argument("Gpu::Seq: attention's backward pass takes no earlier positions");
    Impl::Op op{Impl::Op::PatternBwd};
    op.a = in.q;
    op.b = in.k;
    op.d = in.v;
    op.c = in.z;
    op.e = in.dz;
    op.f = P;
    op.g = dP;
    op.h = dS;
    op.more[0] = delta;
    op.more[1] = dq;
    op.more[2] = dk;
    op.more[3] = dv;
    op.attn = shape;
    impl_->ops.push_back(op);
}

void Gpu::Seq::attention_backward(const AttnSlots& in, int delta, int dq, int dk, int dv, const AttnShape& shape) {
    for (int o : {delta, dq, dk, dv})
        for (int i : {in.q, in.k, in.v, in.z, in.dz, in.lse, in.meta, in.slopes, in.blk})
            if (o == i) throw std::invalid_argument("Gpu::Seq: attention's backward pass writes to slots of its own");
    if (delta == dq || delta == dk || delta == dv || dq == dk || dq == dv || dk == dv)
        throw std::invalid_argument("Gpu::Seq: attention's backward pass writes four different slots");
    if (shape.Tp != 0) throw std::invalid_argument("Gpu::Seq: attention's backward pass takes no earlier positions");
    Impl::Op op{Impl::Op::AttentionBwd};
    op.a = in.q;
    op.b = in.k;
    op.d = in.v;
    op.c = in.z;
    op.e = in.dz;
    op.f = in.lse;
    op.g = in.meta;
    op.h = in.slopes;
    op.more[0] = delta;
    op.more[1] = dq;
    op.more[2] = dk;
    op.more[3] = dv;
    op.i = in.blk;
    op.attn = shape;
    impl_->ops.push_back(op);
}

void Gpu::Seq::act_backward(int dpost, int pre, int dpre, int64_t n, GpuAct act) {
    Impl::Op op{Impl::Op::ActBwd};
    op.a = dpost;
    op.b = pre;
    op.c = dpre;
    op.n = n;
    op.act = act;
    impl_->ops.push_back(op);
}

void Gpu::Seq::glu_backward(int dpost, int pre, int up, int dpre, int dup, int64_t n, GpuAct act) {
    Impl::Op op{Impl::Op::GluBwd};
    op.a = dpost;
    op.b = pre;
    op.c = up;
    op.d = dpre;
    op.e = dup;
    op.n = n;
    op.act = act;
    impl_->ops.push_back(op);
}

void Gpu::Seq::run(bool fp16) {
    Impl& s = *impl_;
    if (s.ops.empty()) return;
    struct Clear {
        std::vector<Impl::Op>& ops;
        ~Clear() { ops.clear(); }
    } clear{s.ops};
    const bool overflow = s.attempt(fp16);
    if (fp16 && std::ranges::any_of(s.ops, [](const Impl::Op& op) {
            return op.kind == Impl::Op::Linear || op.kind == Impl::Op::LinearT || op.kind == Impl::Op::Attention;
        }))
        s.g.count_half(overflow);
    if (overflow) s.attempt(false);
}

namespace {
std::atomic<int64_t> g_commit_linears{0};  // 0: the default
}  // namespace

int64_t commit_linears() {
    const int64_t n = g_commit_linears.load();
    return n > 0 ? n : 8;
}
void set_commit_linears(int64_t n) { g_commit_linears = n; }

// --- Gpu::Batch -------------------------------------------------------------------------

struct Gpu::Batch::Impl {
    Gpu::Impl& g;
    struct Buf {
        id<MTLBuffer> buf = nil;
        bool half = false;   // fp16 values (a weight)
        bool owned = false;  // from the pool (released at the end), not a weight's own memory
    };
    struct Op {
        enum Kind { MatMul, BlockSumsq, Argmax, ToHalf } kind;
        Mat a{0, 0, 0}, b{0, 0, 0}, c{0, 0, 0};
        int64_t m = 0, n = 0, k = 0, bm = 0, bn = 0;
        bool trans_b = false;
        int out = 0;
        int64_t out_offset = 0;
        double flops = 0;
    };
    std::vector<Buf> bufs;
    id<MTLBuffer> flag = nil;  // set by half_k when a value doesn't fit fp16
    std::vector<std::vector<Op>> groups;
    std::vector<Op> current;
    std::map<std::tuple<int64_t, int64_t, int64_t, bool>, MPSMatrixMultiplication*> mms;

    explicit Impl(Gpu::Impl& gpu) : g(gpu) {}

    Buf& at(int i) {
        if (i < 0 || static_cast<size_t>(i) >= bufs.size() || !bufs[i].buf)
            throw std::logic_error(std::format("Gpu::Batch: no buffer {}", i));
        return bufs[i];
    }
    static uint32_t u32(int64_t n) {
        if (n < 0 || n > static_cast<int64_t>(UINT32_MAX)) throw std::length_error("Gpu::Batch: operation too large");
        return static_cast<uint32_t>(n);
    }
    // Results go in the batch's own buffers, never in a model's weights (which the GPU uses in place).
    void writable(int i) {
        if (!at(i).owned) throw std::invalid_argument("Gpu::Batch: results go in a buffer(), not in a weight");
    }
    // Checks that rows x cols at m.offset with stride m.ld fit the buffer.
    void check(const Mat& m, int64_t rows, int64_t cols) {
        Buf& b = at(m.buf);
        const int64_t size = b.half ? 2 : 4;
        if (rows < 0 || cols < 0 || m.offset < 0 || (rows && m.ld < cols))
            throw std::invalid_argument("Gpu::Batch: bad matrix layout");
        if (rows && cols && static_cast<uint64_t>((m.offset + (rows - 1) * m.ld + cols) * size) > b.buf.length)
            throw std::out_of_range("Gpu::Batch: matrix runs past its buffer");
    }
    MPSMatrix* matrix(const Mat& m, int64_t rows, int64_t cols) {
        Buf& b = at(m.buf);
        const NSUInteger size = b.half ? sizeof(__fp16) : sizeof(float);
        MPSMatrixDescriptor* d =
            [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
                                                  columns:static_cast<NSUInteger>(cols)
                                                 rowBytes:static_cast<NSUInteger>(m.ld) * size
                                                 dataType:b.half ? MPSDataTypeFloat16 : MPSDataTypeFloat32];
        return [[MPSMatrix alloc] initWithBuffer:b.buf offset:static_cast<NSUInteger>(m.offset) * size descriptor:d];
    }
    MPSMatrixMultiplication* mm(int64_t m, int64_t n, int64_t k, bool trans_b) {
        const auto key = std::make_tuple(m, n, k, trans_b);
        auto it = mms.find(key);
        if (it != mms.end()) return it->second;
        MPSMatrixMultiplication* p = [[MPSMatrixMultiplication alloc] initWithDevice:g.device
                                                                       transposeLeft:NO
                                                                      transposeRight:trans_b ? YES : NO
                                                                          resultRows:static_cast<NSUInteger>(m)
                                                                       resultColumns:static_cast<NSUInteger>(n)
                                                                     interiorColumns:static_cast<NSUInteger>(k)
                                                                               alpha:1.0
                                                                                beta:0.0];
        mms.emplace(key, p);
        return p;
    }

    void encode(id<MTLCommandBuffer> cmd, const Op& op) {
        if (op.kind == Op::ToHalf) {
            if (op.n == 0) return;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            const uint32_t cnt = u32(op.n);
            [e setComputePipelineState:g.half_k];
            [e setBuffer:at(op.c.buf).buf offset:0 atIndex:0];
            [e setBuffer:at(op.out).buf offset:0 atIndex:1];
            [e setBuffer:flag offset:0 atIndex:2];
            [e setBytes:&cnt length:sizeof cnt atIndex:3];
            const NSUInteger tg = std::min<NSUInteger>(256, g.half_k.maxTotalThreadsPerThreadgroup);
            [e dispatchThreads:MTLSizeMake(NSUInteger(cnt), 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [e endEncoding];
            return;
        }
        if (op.kind == Op::MatMul) {
            if (op.m == 0 || op.n == 0) return;
            MPSMatrix* A = matrix(op.a, op.m, op.k);
            MPSMatrix* B = op.trans_b ? matrix(op.b, op.n, op.k) : matrix(op.b, op.k, op.n);
            MPSMatrix* C = matrix(op.c, op.m, op.n);
            [mm(op.m, op.n, op.k, op.trans_b) encodeToCommandBuffer:cmd leftMatrix:A rightMatrix:B resultMatrix:C];
            return;
        }
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        Buf& c = at(op.c.buf);
        Buf& out = at(op.out);
        if (op.kind == Op::BlockSumsq) {
            const uint32_t nbr = u32(op.m / op.bm), nbc = u32(op.n / op.bn);
            struct {
                uint32_t ld, bm, bn, nbc;
            } args{u32(op.c.ld), u32(op.bm), u32(op.bn), nbc};
            [e setComputePipelineState:g.block_sumsq_k];
            [e setBuffer:c.buf offset:static_cast<NSUInteger>(op.c.offset) * sizeof(float) atIndex:0];
            [e setBuffer:out.buf offset:static_cast<NSUInteger>(op.out_offset) * sizeof(float) atIndex:1];
            [e setBytes:&args length:sizeof args atIndex:2];
            const NSUInteger tg = std::min<NSUInteger>(256, g.block_sumsq_k.maxTotalThreadsPerThreadgroup);
            if (nbr && nbc)
                [e dispatchThreadgroups:MTLSizeMake(NSUInteger(nbr) * nbc, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        } else {
            struct {
                uint32_t n, ld;
            } args{u32(op.n), u32(op.c.ld)};
            [e setComputePipelineState:g.row_argmax_k];
            [e setBuffer:c.buf offset:static_cast<NSUInteger>(op.c.offset) * sizeof(float) atIndex:0];
            [e setBuffer:out.buf offset:static_cast<NSUInteger>(op.out_offset) * sizeof(uint32_t) atIndex:1];
            [e setBytes:&args length:sizeof args atIndex:2];
            const NSUInteger tg = std::min<NSUInteger>(256, g.row_argmax_k.maxTotalThreadsPerThreadgroup);
            if (op.m && op.n)
                [e dispatchThreadgroups:MTLSizeMake(NSUInteger(op.m), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [e endEncoding];
    }

    // run_chunks' Metal side: a chunk is one command buffer.
    struct Backend : ChunkBackend {
        Impl& s;
        std::vector<id<MTLCommandBuffer>> cmds;
        explicit Backend(Impl& impl) : s(impl) {}
        size_t submit(const Chunk& c) override {
            id<MTLCommandBuffer> cmd = [s.g.queue commandBuffer];
            for (size_t i = c.first; i < c.last; ++i)
                for (const Op& op : s.groups[i]) s.encode(cmd, op);
            [cmd commit];
            cmds.push_back(cmd);
            return cmds.size() - 1;
        }
        bool wait(size_t ticket) override {
            [cmds[ticket] waitUntilCompleted];
            return cmds[ticket].status == MTLCommandBufferStatusCompleted;
        }
    };
};

Gpu::Batch::Batch(Gpu& gpu) : impl_(new Impl(*gpu.impl_)) {
    gpu.impl_->load_kernels();
    impl_->flag = gpu.impl_->acquire(sizeof(uint32_t));
    *static_cast<uint32_t*>(impl_->flag.contents) = 0;
}

Gpu::Batch::~Batch() {
    for (Impl::Buf& b : impl_->bufs)
        if (b.buf && b.owned) impl_->g.release(b.buf);
    if (impl_->flag) impl_->g.release(impl_->flag);
}

int Gpu::Batch::buffer(int64_t count, bool fp16) {
    if (count < 0) throw std::invalid_argument("Gpu::Batch: negative buffer size");
    Impl::Buf b;
    b.buf =
        impl_->g.acquire(static_cast<size_t>(std::max<int64_t>(count, 1)) * (fp16 ? sizeof(__fp16) : sizeof(float)));
    b.half = fp16;
    b.owned = true;
    impl_->bufs.push_back(b);
    return static_cast<int>(impl_->bufs.size() - 1);
}

float* Gpu::Batch::floats(int buf) {
    Impl::Buf& b = impl_->at(buf);
    if (b.half) throw std::logic_error("Gpu::Batch: an fp16 buffer has no float32 values");
    return static_cast<float*>(b.buf.contents);
}

uint16_t* Gpu::Batch::halves(int buf) {
    Impl::Buf& b = impl_->at(buf);
    if (!b.half || !b.owned) throw std::logic_error("Gpu::Batch: halves() is for the batch's own fp16 buffers");
    return static_cast<uint16_t*>(b.buf.contents);
}

bool Gpu::Batch::is_fp16(int buf) { return impl_->at(buf).half; }

bool Gpu::Batch::overflowed() { return *static_cast<uint32_t*>(impl_->flag.contents) != 0; }

void Gpu::Batch::to_half(int src, int dst, int64_t n) {
    Impl& s = *impl_;
    if (s.at(src).half || !s.at(dst).half) throw std::invalid_argument("Gpu::Batch: to_half goes from float32 to fp16");
    s.writable(dst);
    s.check(Mat{src, 0, n}, n ? 1 : 0, n);
    s.check(Mat{dst, 0, n}, n ? 1 : 0, n);
    Impl::Op op{Impl::Op::ToHalf};
    op.c = Mat{src, 0, n};
    op.out = dst;
    op.n = n;
    op.flops = double(n);
    s.current.push_back(op);
}

int Gpu::Batch::weight(const Weight& W, bool fp16) {
    const Gpu::Impl::WBuf w = impl_->g.weight_for(W, fp16);
    Impl::Buf b;
    b.buf = w.buf;
    b.half = w.half;
    impl_->bufs.push_back(b);
    return static_cast<int>(impl_->bufs.size() - 1);
}

void Gpu::Batch::release(int buf) {
    Impl::Buf& b = impl_->at(buf);
    if (b.owned) impl_->g.release(b.buf);
    b = Impl::Buf();
}

void Gpu::Batch::matmul(Mat A, Mat B, Mat C, int64_t m, int64_t n, int64_t k, bool trans_b) {
    Impl& s = *impl_;
    s.check(A, m, k);
    if (trans_b) s.check(B, n, k);
    else s.check(B, k, n);
    s.check(C, m, n);
    s.writable(C.buf);
    if (s.at(C.buf).half) throw std::invalid_argument("Gpu::Batch: multiplies write float32 (to_half converts)");
    Impl::Op op{Impl::Op::MatMul};
    op.a = A;
    op.b = B;
    op.c = C;
    op.m = m;
    op.n = n;
    op.k = k;
    op.trans_b = trans_b;
    op.flops = 2.0 * double(m) * double(n) * double(k);
    s.current.push_back(op);
}

void Gpu::Batch::block_sumsq(Mat C, int64_t rows, int64_t cols, int64_t bm, int64_t bn, int out, int64_t out_offset) {
    Impl& s = *impl_;
    if (bm <= 0 || bn <= 0 || rows % bm || cols % bn)
        throw std::invalid_argument("Gpu::Batch: blocks must tile the matrix");
    s.check(C, rows, cols);
    s.check(Mat{out, out_offset, (rows / bm) * (cols / bn)}, rows ? 1 : 0, (rows / bm) * (cols / bn));
    if (s.at(C.buf).half) throw std::invalid_argument("Gpu::Batch: block sums read float32 values");
    s.writable(out);
    Impl::Op op{Impl::Op::BlockSumsq};
    op.c = C;
    op.m = rows;
    op.n = cols;
    op.bm = bm;
    op.bn = bn;
    op.out = out;
    op.out_offset = out_offset;
    op.flops = 2.0 * double(rows) * double(cols);
    s.current.push_back(op);
}

void Gpu::Batch::row_argmax(Mat C, int64_t rows, int64_t n, int out, int64_t out_offset) {
    Impl& s = *impl_;
    s.check(C, rows, n);
    s.check(Mat{out, out_offset, rows}, rows ? 1 : 0, rows);
    if (s.at(C.buf).half) throw std::invalid_argument("Gpu::Batch: argmaxes read float32 values");
    s.writable(out);
    Impl::Op op{Impl::Op::Argmax};
    op.c = C;
    op.m = rows;
    op.n = n;
    op.out = out;
    op.out_offset = out_offset;
    op.flops = double(rows) * double(n);
    s.current.push_back(op);
}

void Gpu::Batch::end_group() {
    Impl& s = *impl_;
    if (!s.current.empty()) s.groups.push_back(std::move(s.current));
    s.current.clear();
}

void Gpu::Batch::run() {
    Impl& s = *impl_;
    end_group();
    struct Clear {
        std::vector<std::vector<Impl::Op>>& groups;
        ~Clear() { groups.clear(); }
    } clear{s.groups};
    if (s.groups.empty()) return;
    std::vector<double> flops;
    for (const std::vector<Impl::Op>& group : s.groups) {
        double f = 0;
        for (const Impl::Op& op : group) f += op.flops;
        flops.push_back(f);
    }
    *static_cast<uint32_t*>(s.flag.contents) = 0;
    @autoreleasepool {
        Impl::Backend backend(s);
        run_chunks(backend, pack_chunks(flops, gpu_chunk_flops()));
    }
}

}  // namespace detail
}  // namespace tfi

#endif

#include "backend/backend.h"

#include <atomic>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string>

#include "backend/backend_impl.h"
#include "support/settings.h"

namespace tfi {
namespace detail {

// --- Settings and counters ------------------------------------------------------------------

namespace {
std::atomic<bool> g_attn_tensor{true};
std::atomic<bool> g_half_outputs{true};
std::atomic<int64_t> g_split_dispatches{0}, g_split_chunks{0};  // Gpu::Seq::split_counts
std::atomic<int64_t> g_half_written{0}, g_f32_skipped{0};       // Gpu::Seq::half_output_counts
}  // namespace

// The setting gpu.commit_linears (support/settings.h). The tests' setter overrides it, 0 or less resetting.
int64_t commit_linears() { return knob_int(Knob::commit_linears); }
void set_commit_linears(int64_t n) {
    if (n > 0) set_knob(Knob::commit_linears, static_cast<double>(n));
    else reset_knob(Knob::commit_linears);
}

void set_gpu_attention_tensor(bool on) { g_attn_tensor = on; }
bool gpu_attention_tensor_on() { return g_attn_tensor.load(); }
void set_gpu_half_outputs(bool on) { g_half_outputs = on; }
bool gpu_half_outputs_on() { return g_half_outputs.load(); }

void count_split(int64_t chunks) {
    ++g_split_dispatches;
    g_split_chunks += chunks;
}
void count_half_output(bool f32_skipped) {
    ++g_half_written;
    if (f32_skipped) ++g_f32_skipped;
}
Gpu::Seq::SplitCounts Gpu::Seq::split_counts() { return {g_split_dispatches.load(), g_split_chunks.load()}; }
Gpu::Seq::HalfOutputCounts Gpu::Seq::half_output_counts() { return {g_half_written.load(), g_f32_skipped.load()}; }

// --- Gpu: the backends --------------------------------------------------------------------------

namespace {
// The backends built into the library, in the order Gpu::create tries them.
struct Built {
    const char* name;
    std::unique_ptr<Gpu> (*make)();
};
constexpr Built kBuilt[] = {
#ifdef TFI_WITH_METAL
    {"metal", &make_metal_gpu},
#endif
    {nullptr, nullptr},  // the end (and an array that is never empty)
};
}  // namespace

std::unique_ptr<Gpu> Gpu::create() {
    const char* env = std::getenv("TFI_BACKEND");
    const std::string want = env ? env : "";
    if (want == "none") return nullptr;
    bool known = want.empty();
    for (const Built& b : kBuilt) {
        if (!b.name) break;
        if (!want.empty() && want != b.name) continue;
        known = true;
        if (std::unique_ptr<Gpu> g = b.make()) return g;
    }
    if (!known) throw std::runtime_error(std::format("TFI_BACKEND={}: no such GPU backend in this build", want));
    return nullptr;
}

bool Gpu::any_built() { return kBuilt[0].name != nullptr; }

Gpu::~Gpu() = default;

Tensor Gpu::linear(const Tensor& x, const Weight& W, const Weight* b, bool fp16) {
    return std::move(linear_many(x, {&W}, {b}, fp16)[0]);
}

bool gpu_attention_tensor_available(Gpu& gpu, int64_t D) { return gpu.attention_tensor_available(D); }
bool gpu_attention_backward_accelerated(Gpu& gpu, int64_t D) {
    return gpu_attention_tensor_on() && gpu.attention_backward_tensor_available(D);
}

// --- Gpu::Seq: recording ------------------------------------------------------------------------

Gpu::Seq::Seq(Gpu& gpu) : impl_(gpu.new_seq()) {}
Gpu::Seq::~Seq() = default;

float* Gpu::Seq::reserve(int slot, int64_t floats) {
    if (slot < 0) throw std::invalid_argument("Gpu::Seq: negative slot");
    return impl_->reserve(slot, floats);
}
float* Gpu::Seq::data(int slot) { return impl_->data(slot); }

void Gpu::Seq::bind(int slot, const Buffer& buffer, bool writable) {
    if (slot < 0) throw std::invalid_argument("Gpu::Seq: negative slot");
    impl_->bind(slot, buffer, writable);
}

void Gpu::Seq::linear(int x, int y, int64_t rows, const Weight& W, const Weight* b) {
    if (W.dim() != 2) throw std::invalid_argument("linear weight must be 2-D");
    if (b && b->is_fp16()) throw std::invalid_argument("Gpu::Seq: linear biases must be float32");
    ops_.push_back(Linear{x, y, rows, &W, b});
}

void Gpu::Seq::norm(int x, int y, int64_t rows, const Tensor& w, const Tensor* b, bool layernorm, float eps) {
    if (b && !layernorm) throw std::invalid_argument("Gpu::Seq: rmsnorm has no bias");
    ops_.push_back(Norm{x, y, rows, &w, b, layernorm, eps});
}

void Gpu::Seq::activate(int x, int64_t n, GpuAct act) { ops_.push_back(Act{x, n, act}); }

void Gpu::Seq::glu(int gate, int up, int64_t n, GpuAct act) { ops_.push_back(Glu{gate, up, n, act}); }

void Gpu::Seq::add(int a, int b, int out, int64_t n) { ops_.push_back(Add{a, b, out, n}); }

void Gpu::Seq::copy(int x, int y, int64_t n, int64_t x_offset, int64_t y_offset) {
    if (x_offset < 0 || y_offset < 0) throw std::invalid_argument("Gpu::Seq: negative copy offset");
    ops_.push_back(Copy{x, y, n, x_offset, y_offset});
}

void Gpu::Seq::gather(int x, int y, int64_t rows, int64_t width, std::span<const int64_t> indices) {
    if (x == y || rows < 0 || width <= 0 || rows > UINT32_MAX || width > UINT32_MAX ||
        rows > INT64_MAX / width || std::ssize(indices) > INT64_MAX / width)
        throw std::invalid_argument("Gpu::Seq: invalid gather shape or slots");
    if (indices.empty()) return;
    bool contiguous = true;
    for (int64_t i = 0; i < std::ssize(indices); ++i) {
        if (indices[i] < 0 || indices[i] >= rows) throw std::invalid_argument("Gpu::Seq: gather row outside input");
        contiguous = contiguous && indices[i] == indices.front() + i;
    }
    if (contiguous) return copy(x, y, std::ssize(indices) * width, indices.front() * width);
    ops_.push_back(Gather{x, y, rows, width,
                          std::make_shared<const std::vector<uint32_t>>(indices.begin(), indices.end())});
}

void Gpu::Seq::edit(int x, int64_t rows, int64_t width, int op_kind, int64_t offset, int64_t length,
                    std::vector<uint32_t> rows_listed, std::vector<float> values, int values_per) {
    if (op_kind < 0 || op_kind > 2 || values_per < 0 || values_per > 2 || offset < 0 || length < 0 ||
        offset + length > width || values.empty())
        throw std::invalid_argument("Gpu::Seq: a bad edit");
    const int64_t n_rows = rows_listed.empty() ? rows : std::ssize(rows_listed);
    const int64_t want = values_per == 0 ? 1 : values_per == 1 ? length : n_rows * length;
    if (std::ssize(values) != want) throw std::invalid_argument("Gpu::Seq: an edit's values don't match its span");
    for (uint32_t r : rows_listed)
        if (r >= rows) throw std::invalid_argument("Gpu::Seq: an edit's row outside the slot");
    ops_.push_back(Edit{x, rows, width, op_kind, offset, length, values_per,
                        std::make_shared<const std::vector<uint32_t>>(std::move(rows_listed)),
                        std::make_shared<const std::vector<float>>(std::move(values))});
}

void Gpu::Seq::project(int x, int64_t rows, int64_t width, int64_t offset, int64_t length,
                       std::vector<uint32_t> rows_listed, std::shared_ptr<const std::vector<float>> basis,
                       std::vector<float> targets, int targets_per, bool complement) {
    if (offset < 0 || length <= 0 || offset + length > width || !basis || basis->empty() ||
        std::ssize(*basis) % length != 0 || targets_per < 0 || targets_per > 2)
        throw std::invalid_argument("Gpu::Seq: a bad projection");
    const int64_t n_rows = rows_listed.empty() ? rows : std::ssize(rows_listed);
    const int64_t want = targets_per == 0 ? 0 : targets_per == 1 ? length : n_rows * length;
    if (std::ssize(targets) != want)
        throw std::invalid_argument("Gpu::Seq: a projection's targets don't match its span");
    for (uint32_t r : rows_listed)
        if (r >= rows) throw std::invalid_argument("Gpu::Seq: a projection's row outside the slot");
    const int64_t k = std::ssize(*basis) / length;
    ops_.push_back(Project{x, rows, width, offset, length, k, targets_per, complement,
                           std::make_shared<const std::vector<uint32_t>>(std::move(rows_listed)), std::move(basis),
                           std::make_shared<const std::vector<float>>(std::move(targets))});
}

void Gpu::Seq::segment_sum(int x, int y, int64_t segments, int64_t T, int64_t first, int64_t last, int64_t d) {
    if (first < 0 || first > last || last > T) throw std::invalid_argument("Gpu::Seq: segment_sum rows out of range");
    ops_.push_back(SegSum{x, y, segments, T, first, last, d});
}

void Gpu::Seq::linear_t(int dy, int dx, int64_t rows, const Weight& W) {
    if (W.dim() != 2) throw std::invalid_argument("linear weight must be 2-D");
    ops_.push_back(LinearT{dy, dx, rows, &W});
}

void Gpu::Seq::norm_backward(int x, int dy, int dx, int64_t rows, const Tensor& w, bool layernorm, float eps) {
    ops_.push_back(NormBwd{x, dy, dx, rows, &w, layernorm, eps});
}

void Gpu::Seq::round_half(int x, int64_t n) { ops_.push_back(RoundHalf{x, n}); }

void Gpu::Seq::kv_append(int src, int dst, int64_t rows, int64_t heads, int64_t D, int64_t cap, int64_t start,
                         int64_t src_row, bool half) {
    if (src == dst) throw std::invalid_argument("Gpu::Seq: kv_append into the slot it reads");
    if (src_row < 0) throw std::invalid_argument("Gpu::Seq: negative kv_append row");
    ops_.push_back(KvAppend{src, dst, rows, heads, D, cap, start, src_row * heads * D, half});
}

void Gpu::Seq::rope(int x, int y, int64_t rows, int64_t heads, int64_t D, int64_t rot, int inv_freq, int meta,
                    bool inverse, float scale) {
    if (rot < 0 || rot % 2 || rot > D)
        throw std::invalid_argument("Gpu::Seq: RoPE rotates an even number of values, at most D");
    if (x == y) throw std::invalid_argument("Gpu::Seq: RoPE works out of place");
    ops_.push_back(Rope{x, y, inv_freq, meta, rows, heads, D, rot, inverse, scale});
}

void Gpu::Seq::attention(int q, int k, int v, int z, int pk, int pv, int meta, int slopes, const AttnShape& shape,
                         int blk, int lse, int kbase) {
    if (z == q || z == k || z == v) throw std::invalid_argument("Gpu::Seq: attention writes z to a slot of its own");
    if (lse >= 0 && (lse == q || lse == k || lse == v || lse == z))
        throw std::invalid_argument("Gpu::Seq: attention writes lse to a slot of its own");
    ops_.push_back(Attention{q, k, v, z, pk, pv, meta, slopes, blk, lse, kbase, shape});
}

void Gpu::Seq::attention_mask(int q, int k, int v, int z, int pk, int pv, int meta, int slopes, const AttnShape& shape,
                              int kbase, std::vector<uint32_t> items, std::vector<uint32_t> spans) {
    if (z == q || z == k || z == v) throw std::invalid_argument("Gpu::Seq: attention writes z to a slot of its own");
    if (items.size() % 4 || spans.size() % 2) throw std::invalid_argument("Gpu::Seq: bad attention mask lists");
    for (size_t i = 0; i < items.size(); i += 4)
        if (items[i] >= shape.rows || items[i + 1] >= shape.H || items[i + 2] + items[i + 3] > spans.size() / 2)
            throw std::invalid_argument("Gpu::Seq: an attention mask's row, head or spans out of range");
    ops_.push_back(AttentionMask{q, k, v, z, pk, pv, meta, slopes, kbase, shape,
                                 std::make_shared<const std::vector<uint32_t>>(std::move(items)),
                                 std::make_shared<const std::vector<uint32_t>>(std::move(spans))});
}

void Gpu::Seq::attention_rows(int q, int k, int pk, int meta, int slopes, const AttnShape& shape, int kbase, int out,
                              std::vector<uint32_t> items) {
    if (out == q || out == k) throw std::invalid_argument("Gpu::Seq: attention_rows writes to a slot of its own");
    if (items.size() % 4) throw std::invalid_argument("Gpu::Seq: bad attention rows list");
    for (size_t i = 0; i < items.size(); i += 4)
        if (items[i] >= shape.rows || items[i + 1] >= shape.H)
            throw std::invalid_argument("Gpu::Seq: an attention row's row or head out of range");
    ops_.push_back(AttentionRows{q, k, pk, meta, slopes, kbase, out, shape,
                                 std::make_shared<const std::vector<uint32_t>>(std::move(items))});
}

void Gpu::Seq::attention_pattern(int q, int k, int lse, int slopes, int P, const AttnShape& shape) {
    if (P == q || P == k || P == lse) throw std::invalid_argument("Gpu::Seq: the pattern goes to a slot of its own");
    ops_.push_back(Pattern{q, k, lse, slopes, P, shape});
}

void Gpu::Seq::attention_apply(int P, int v, int z, const AttnShape& shape) {
    if (z == P || z == v) throw std::invalid_argument("Gpu::Seq: attention writes z to a slot of its own");
    ops_.push_back(Apply{P, v, z, shape});
}

void Gpu::Seq::attention_dpattern(int dz, int v, int dP, const AttnShape& shape) {
    if (dP == dz || dP == v) throw std::invalid_argument("Gpu::Seq: the pattern's gradient goes to a slot of its own");
    ops_.push_back(DPattern{dz, v, dP, shape});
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
    ops_.push_back(PatternBwd{in, P, dP, dS, delta, dq, dk, dv, shape});
}

void Gpu::Seq::attention_backward(const AttnSlots& in, int delta, int dq, int dk, int dv, const AttnShape& shape) {
    for (int o : {delta, dq, dk, dv})
        for (int i : {in.q, in.k, in.v, in.z, in.dz, in.lse, in.meta, in.slopes, in.blk})
            if (o == i) throw std::invalid_argument("Gpu::Seq: attention's backward pass writes to slots of its own");
    if (delta == dq || delta == dk || delta == dv || dq == dk || dq == dv || dk == dv)
        throw std::invalid_argument("Gpu::Seq: attention's backward pass writes four different slots");
    if (shape.Tp != 0) throw std::invalid_argument("Gpu::Seq: attention's backward pass takes no earlier positions");
    ops_.push_back(AttentionBwd{in, delta, dq, dk, dv, shape});
}

void Gpu::Seq::act_backward(int dpost, int pre, int dpre, int64_t n, GpuAct act) {
    ops_.push_back(ActBwd{dpost, pre, dpre, n, act});
}

void Gpu::Seq::glu_backward(int dpost, int pre, int up, int dpre, int dup, int64_t n, GpuAct act) {
    ops_.push_back(GluBwd{dpost, pre, up, dpre, dup, n, act});
}

namespace {
template <class... F>
struct Overloads : F... {
    using F::operator()...;
};
// The slots, without the -1s (none).
std::vector<int> slots_of(std::initializer_list<int> s) {
    std::vector<int> out;
    for (int x : s)
        if (x >= 0) out.push_back(x);
    return out;
}
}  // namespace

std::vector<int> Gpu::Seq::reads(const Op& op) {
    using S = Seq;
    return std::visit(
        Overloads{
            [](const S::Linear& o) { return slots_of({o.x}); },
            [](const S::LinearT& o) { return slots_of({o.dy}); },
            [](const S::Norm& o) { return slots_of({o.x}); },
            [](const S::NormBwd& o) { return slots_of({o.x, o.dy}); },
            [](const S::Act& o) { return slots_of({o.x}); },
            [](const S::Glu& o) { return slots_of({o.gate, o.up}); },
            [](const S::ActBwd& o) { return slots_of({o.dpost, o.pre}); },
            [](const S::GluBwd& o) { return slots_of({o.dpost, o.pre, o.up}); },
            [](const S::Add& o) { return slots_of({o.a, o.b}); },
            [](const S::Copy& o) { return slots_of({o.x}); },
            [](const S::Gather& o) { return slots_of({o.x}); },
            [](const S::Edit& o) { return slots_of({o.x}); },
            [](const S::Project& o) { return slots_of({o.x}); },
            [](const S::KvAppend& o) { return slots_of({o.src}); },
            [](const S::RoundHalf& o) { return slots_of({o.x}); },
            [](const S::SegSum& o) { return slots_of({o.x}); },
            [](const S::Rope& o) { return slots_of({o.x, o.inv_freq, o.meta}); },
            [](const S::Attention& o) {
                return slots_of({o.q, o.k, o.v, o.pk, o.pv, o.meta, o.slopes, o.blk, o.kbase});
            },
            [](const S::AttentionMask& o) {
                return slots_of({o.q, o.k, o.v, o.z, o.pk, o.pv, o.meta, o.slopes, o.kbase});
            },
            [](const S::AttentionRows& o) { return slots_of({o.q, o.k, o.pk, o.meta, o.slopes, o.kbase}); },
            [](const S::AttentionBwd& o) {
                return slots_of({o.in.q, o.in.k, o.in.v, o.in.z, o.in.dz, o.in.lse, o.in.meta, o.in.slopes, o.in.blk});
            },
            [](const S::Pattern& o) { return slots_of({o.q, o.k, o.lse, o.slopes}); },
            [](const S::Apply& o) { return slots_of({o.P, o.v}); },
            [](const S::DPattern& o) { return slots_of({o.dz, o.v}); },
            [](const S::PatternBwd& o) { return slots_of({o.in.q, o.in.k, o.in.v, o.in.z, o.in.dz, o.P}); },
        },
        op);
}

std::vector<int> Gpu::Seq::writes(const Op& op) {
    using S = Seq;
    return std::visit(Overloads{
                          [](const S::Linear& o) { return slots_of({o.y}); },
                          [](const S::LinearT& o) { return slots_of({o.dx}); },
                          [](const S::Norm& o) { return slots_of({o.y}); },
                          [](const S::NormBwd& o) { return slots_of({o.dx}); },
                          [](const S::Act& o) { return slots_of({o.x}); },
                          [](const S::Glu& o) { return slots_of({o.gate}); },
                          [](const S::ActBwd& o) { return slots_of({o.dpre}); },
                          [](const S::GluBwd& o) { return slots_of({o.dpre, o.dup}); },
                          [](const S::Add& o) { return slots_of({o.out}); },
                          [](const S::Copy& o) { return slots_of({o.y}); },
                          [](const S::Gather& o) { return slots_of({o.y}); },
                          [](const S::Edit& o) { return slots_of({o.x}); },
                          [](const S::Project& o) { return slots_of({o.x}); },
                          [](const S::KvAppend& o) { return slots_of({o.dst}); },
                          [](const S::RoundHalf& o) { return slots_of({o.x}); },
                          [](const S::SegSum& o) { return slots_of({o.y}); },
                          [](const S::Rope& o) { return slots_of({o.y}); },
                          [](const S::Attention& o) { return slots_of({o.z, o.lse}); },
                          [](const S::AttentionMask& o) { return slots_of({o.z}); },
                          [](const S::AttentionRows& o) { return slots_of({o.out}); },
                          [](const S::AttentionBwd& o) { return slots_of({o.delta, o.dq, o.dk, o.dv}); },
                          [](const S::Pattern& o) { return slots_of({o.P}); },
                          [](const S::Apply& o) { return slots_of({o.z}); },
                          [](const S::DPattern& o) { return slots_of({o.dP}); },
                          [](const S::PatternBwd& o) { return slots_of({o.dP, o.dS, o.delta, o.dq, o.dk, o.dv}); },
                      },
                      op);
}

void Gpu::Seq::run(bool fp16) {
    if (ops_.empty()) return;
    struct Clear {  // the next run starts empty, even after a failure
        std::vector<Op>& ops;
        ~Clear() { ops.clear(); }
    } clear{ops_};
    impl_->run(ops_, fp16);
    if (take_gpu_failure()) throw GpuFailure("GPU: simulated submission failure");
}

// --- Gpu::Batch ---------------------------------------------------------------------------------

Gpu::Batch::Batch(Gpu& gpu) : impl_(gpu.new_batch()) {}
Gpu::Batch::~Batch() = default;
int Gpu::Batch::buffer(int64_t count, bool fp16) {
    if (count < 0) throw std::invalid_argument("Gpu::Batch: negative buffer size");
    return impl_->buffer(count, fp16);
}
float* Gpu::Batch::floats(int buf) { return impl_->floats(buf); }
uint16_t* Gpu::Batch::halves(int buf) { return impl_->halves(buf); }
int Gpu::Batch::weight(const Weight& W, bool fp16) { return impl_->weight(W, fp16); }
bool Gpu::Batch::is_fp16(int buf) { return impl_->is_fp16(buf); }
void Gpu::Batch::release(int buf) { impl_->release(buf); }
void Gpu::Batch::matmul(Mat A, Mat B, Mat C, int64_t m, int64_t n, int64_t k, bool trans_b) {
    impl_->matmul(A, B, C, m, n, k, trans_b);
}
void Gpu::Batch::block_sumsq(Mat C, int64_t rows, int64_t cols, int64_t bm, int64_t bn, int out, int64_t out_offset) {
    impl_->block_sumsq(C, rows, cols, bm, bn, out, out_offset);
}
void Gpu::Batch::row_argmax(Mat C, int64_t rows, int64_t n, int out, int64_t out_offset) {
    impl_->row_argmax(C, rows, n, out, out_offset);
}
void Gpu::Batch::to_half(int src, int dst, int64_t n) { impl_->to_half(src, dst, n); }
bool Gpu::Batch::overflowed() { return impl_->overflowed(); }
void Gpu::Batch::end_group() { impl_->end_group(); }
void Gpu::Batch::run() { impl_->run(); }

}  // namespace detail
}  // namespace tfi

#include "backend/backend.h"

#include <atomic>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string>

#include "backend/backend_impl.h"
#include "backend/device.h"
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

// The settings (support/settings.h): placement.gpu_min_rows, placement.gpu_min_work, gpu.commit_linears. The tests'
// setters override them, 0 or less resetting.
int64_t gpu_min_rows() {
    if (gpu_only()) return 1;  // GPU-only: no threshold
    return knob_int(Knob::gpu_min_rows);
}
void set_gpu_min_rows(int64_t rows) {
    if (rows > 0) set_knob(Knob::gpu_min_rows, static_cast<double>(rows));
    else reset_knob(Knob::gpu_min_rows);
}
double gpu_min_work() {
    if (gpu_only()) return 0;  // GPU-only: no threshold
    return knob(Knob::gpu_min_work);
}
void set_gpu_min_work(double multiply_adds) {
    if (multiply_adds > 0) set_knob(Knob::gpu_min_work, multiply_adds);
    else reset_knob(Knob::gpu_min_work);
}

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

void Gpu::Seq::linear(int x, int y, int64_t rows, const Weight& W, const Weight* b) {
    if (W.dim() != 2) throw std::invalid_argument("linear weight must be 2-D");
    if (b && b->is_fp16()) throw std::invalid_argument("Gpu::Seq: linear biases must be float32");
    Op op{Op::Linear};
    op.a = x;
    op.c = y;
    op.rows = rows;
    op.lw = &W;
    op.lbias = b;
    ops_.push_back(op);
}

void Gpu::Seq::norm(int x, int y, int64_t rows, const Tensor& w, const Tensor* b, bool layernorm, float eps) {
    if (b && !layernorm) throw std::invalid_argument("Gpu::Seq: rmsnorm has no bias");
    Op op{Op::Norm};
    op.a = x;
    op.c = y;
    op.rows = rows;
    op.W = &w;
    op.bias = b;
    op.layernorm = layernorm;
    op.eps = eps;
    ops_.push_back(op);
}

void Gpu::Seq::activate(int x, int64_t n, GpuAct act) {
    Op op{Op::Act};
    op.a = x;
    op.n = n;
    op.act = act;
    ops_.push_back(op);
}

void Gpu::Seq::glu(int gate, int up, int64_t n, GpuAct act) {
    Op op{Op::Glu};
    op.a = gate;
    op.b = up;
    op.n = n;
    op.act = act;
    ops_.push_back(op);
}

void Gpu::Seq::add(int a, int b, int out, int64_t n) {
    Op op{Op::Add};
    op.a = a;
    op.b = b;
    op.c = out;
    op.n = n;
    ops_.push_back(op);
}

void Gpu::Seq::copy(int x, int y, int64_t n, int64_t x_offset, int64_t y_offset) {
    if (x_offset < 0 || y_offset < 0) throw std::invalid_argument("Gpu::Seq: negative copy offset");
    Op op{Op::Copy};
    op.a = x;
    op.c = y;
    op.n = n;
    op.offset = x_offset;
    op.offset_y = y_offset;
    ops_.push_back(op);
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
    Op op{Op::Edit};
    op.a = x;
    op.rows = rows;
    op.D = width;
    op.offset = offset;
    op.n = length;
    op.heads = op_kind;
    op.rot = values_per;
    op.rows_listed = std::make_shared<const std::vector<uint32_t>>(std::move(rows_listed));
    op.values = std::make_shared<const std::vector<float>>(std::move(values));
    ops_.push_back(op);
}

void Gpu::Seq::segment_sum(int x, int y, int64_t segments, int64_t T, int64_t first, int64_t last, int64_t d) {
    if (first < 0 || first > last || last > T) throw std::invalid_argument("Gpu::Seq: segment_sum rows out of range");
    Op op{Op::SegSum};
    op.a = x;
    op.c = y;
    op.rows = segments;
    op.n = T;
    op.offset = first;
    op.offset_y = last;
    op.D = d;
    ops_.push_back(op);
}

void Gpu::Seq::linear_t(int dy, int dx, int64_t rows, const Weight& W) {
    if (W.dim() != 2) throw std::invalid_argument("linear weight must be 2-D");
    Op op{Op::LinearT};
    op.a = dy;
    op.c = dx;
    op.rows = rows;
    op.lw = &W;
    ops_.push_back(op);
}

void Gpu::Seq::norm_backward(int x, int dy, int dx, int64_t rows, const Tensor& w, bool layernorm, float eps) {
    Op op{Op::NormBwd};
    op.a = x;
    op.b = dy;
    op.c = dx;
    op.rows = rows;
    op.W = &w;
    op.layernorm = layernorm;
    op.eps = eps;
    ops_.push_back(op);
}

void Gpu::Seq::round_half(int x, int64_t n) {
    Op op{Op::RoundHalf};
    op.a = x;
    op.n = n;
    ops_.push_back(op);
}

void Gpu::Seq::kv_append(int src, int dst, int64_t rows, int64_t heads, int64_t D, int64_t cap, int64_t start,
                         int64_t src_row, bool half) {
    if (src == dst) throw std::invalid_argument("Gpu::Seq: kv_append into the slot it reads");
    if (src_row < 0) throw std::invalid_argument("Gpu::Seq: negative kv_append row");
    Op op{Op::KvAppend};
    op.inverse = half;
    op.offset = src_row * heads * D;
    op.a = src;
    op.c = dst;
    op.rows = rows;
    op.heads = heads;
    op.D = D;
    op.n = cap;
    op.rot = start;
    ops_.push_back(op);
}

void Gpu::Seq::rope(int x, int y, int64_t rows, int64_t heads, int64_t D, int64_t rot, int inv_freq, int meta,
                    bool inverse, float scale) {
    if (rot < 0 || rot % 2 || rot > D)
        throw std::invalid_argument("Gpu::Seq: RoPE rotates an even number of values, at most D");
    if (x == y) throw std::invalid_argument("Gpu::Seq: RoPE works out of place");
    Op op{Op::Rope};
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
    ops_.push_back(op);
}


void Gpu::Seq::attention(int q, int k, int v, int z, int pk, int pv, int meta, int slopes, const AttnShape& shape,
                         int blk, int lse, int kbase) {
    if (z == q || z == k || z == v) throw std::invalid_argument("Gpu::Seq: attention writes z to a slot of its own");
    if (lse >= 0 && (lse == q || lse == k || lse == v || lse == z))
        throw std::invalid_argument("Gpu::Seq: attention writes lse to a slot of its own");
    Op op{Op::Attention};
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
    ops_.push_back(op);
}

void Gpu::Seq::attention_pattern(int q, int k, int lse, int slopes, int P, const AttnShape& shape) {
    if (P == q || P == k || P == lse) throw std::invalid_argument("Gpu::Seq: the pattern goes to a slot of its own");
    Op op{Op::Pattern};
    op.a = q;
    op.b = k;
    op.f = lse;
    op.h = slopes;
    op.c = P;
    op.attn = shape;
    ops_.push_back(op);
}

void Gpu::Seq::attention_apply(int P, int v, int z, const AttnShape& shape) {
    if (z == P || z == v) throw std::invalid_argument("Gpu::Seq: attention writes z to a slot of its own");
    Op op{Op::Apply};
    op.a = P;
    op.d = v;
    op.c = z;
    op.attn = shape;
    ops_.push_back(op);
}

void Gpu::Seq::attention_dpattern(int dz, int v, int dP, const AttnShape& shape) {
    if (dP == dz || dP == v) throw std::invalid_argument("Gpu::Seq: the pattern's gradient goes to a slot of its own");
    Op op{Op::DPattern};
    op.a = dz;
    op.d = v;
    op.c = dP;
    op.attn = shape;
    ops_.push_back(op);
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
    Op op{Op::PatternBwd};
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
    ops_.push_back(op);
}

void Gpu::Seq::attention_backward(const AttnSlots& in, int delta, int dq, int dk, int dv, const AttnShape& shape) {
    for (int o : {delta, dq, dk, dv})
        for (int i : {in.q, in.k, in.v, in.z, in.dz, in.lse, in.meta, in.slopes, in.blk})
            if (o == i) throw std::invalid_argument("Gpu::Seq: attention's backward pass writes to slots of its own");
    if (delta == dq || delta == dk || delta == dv || dq == dk || dq == dv || dk == dv)
        throw std::invalid_argument("Gpu::Seq: attention's backward pass writes four different slots");
    if (shape.Tp != 0) throw std::invalid_argument("Gpu::Seq: attention's backward pass takes no earlier positions");
    Op op{Op::AttentionBwd};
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
    ops_.push_back(op);
}

void Gpu::Seq::act_backward(int dpost, int pre, int dpre, int64_t n, GpuAct act) {
    Op op{Op::ActBwd};
    op.a = dpost;
    op.b = pre;
    op.c = dpre;
    op.n = n;
    op.act = act;
    ops_.push_back(op);
}

void Gpu::Seq::glu_backward(int dpost, int pre, int up, int dpre, int dup, int64_t n, GpuAct act) {
    Op op{Op::GluBwd};
    op.a = dpost;
    op.b = pre;
    op.c = up;
    op.d = dpre;
    op.e = dup;
    op.n = n;
    op.act = act;
    ops_.push_back(op);
}
void Gpu::Seq::run(bool fp16) {
    if (ops_.empty()) return;
    struct Clear {  // the next run starts empty, even after a failure
        std::vector<Op>& ops;
        ~Clear() { ops.clear(); }
    } clear{ops_};
    impl_->run(ops_, fp16);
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

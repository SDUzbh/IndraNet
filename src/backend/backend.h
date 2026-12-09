// The engine's GPU backend interface: what the model and the analyses ask of a GPU, whichever API runs it.
// A backend implements Gpu (its matrix multiplies and capabilities), the op programs that Gpu::Seq records
// (whole layers, the residual stream kept on the device) and Gpu::Batch's independent work; backend_impl.h is the
// side only backends see. Metal (backend/metal/) is the one backend today; Gpu::create picks one at run time, and
// with none built or no device it returns null and everything runs on the CPU.
// Compiles on every platform: no GPU API here. Internal, not part of the public API.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <variant>
#include <vector>

#include "backend/chunks.h"
#include "tfi/numerics.h"
#include "tfi/tensor.h"
#include "tfi/weight.h"

namespace tfi {
namespace detail {

// Activations of Gpu::Seq, the same functions as detail::activate_.
enum class GpuAct : int32_t { Relu, Gelu, GeluTanh, Silu, Tanh, Relu2 };

class Gpu {
  public:
    class Seq;
    class Batch;

    // The backend named by TFI_BACKEND ("metal", or "none" for no GPU; unset: the first one available), or
    // nullptr when there is none: none built, no device (e.g. some virtual machines), or "none". Callers then use
    // the CPU.
    static std::unique_ptr<Gpu> create();
    // Whether any GPU backend was built into the library (no device needed).
    static bool any_built();

    // What a backend offers, for the placement rules and the tests.
    struct Caps {
        const char* name = "";             // "metal"
        bool unified_memory = false;       // the CPU reads and writes device buffers in place (Seq::data, Batch)
        bool fp16_multiply = false;        // fp16-input multiplies with fp32 sums (the fp16 runs)
        int64_t max_buffer_bytes = 0;      // the largest single buffer
        int64_t working_set_bytes = 0;     // what the device should hold at once (0: not known)
    };
    virtual const Caps& caps() const = 0;

    // The largest head size the attention kernels take (their threadgroup arrays hold one head's
    // query or key / value row). Layers with wider heads keep attention on the CPU.
    static constexpr int64_t kMaxHeadDim = 512;
    virtual ~Gpu();
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    // linear(x, W, b) on the GPU: x (..., k), W (n, k). A float32 W is copied to the GPU the first
    // time it is used; a half-precision W (WeightFormat::fp16) is used where it is, without a copy.
    // Weights are identified by their address, so a Gpu must only see weights that outlive it and
    // never change (Model::gpu() keeps one per model). Thread-safe.
    // With fp16, x and W go in half precision (accumulation and output stay fp32): the multiply runs
    // several times faster, with relative errors around 1e-3. An x or a float32 W with a value outside
    // fp16's range (|v| > 65504) is multiplied in fp32 instead. Without fp16, x stays fp32; a
    // half-precision W is then multiplied as it is, exactly (each fp16 value is an fp32 value).
    Tensor linear(const Tensor& x, const Weight& W, const Weight* b, bool fp16 = false);

    // (gpu_attention_tensor_available, gpu_attention_backward_accelerated)
    virtual bool attention_tensor_available(int64_t D) = 0;
    virtual bool attention_backward_tensor_available(int64_t D) = 0;

    // linear(x, Ws[i], bs[i]) for every i in one GPU submission: x is copied to the GPU once and
    // the thread waits once, instead of once per weight. Results are identical to separate
    // linear() calls. bs[i] may be null; bs may be empty (no biases).
    virtual std::vector<Tensor> linear_many(const Tensor& x, const std::vector<const Weight*>& Ws,
                                            const std::vector<const Weight*>& bs, bool fp16 = false) = 0;

    // fp16 work since this Gpu was made (linear_many, Seq::run), and what a caller that tries fp16 and then float32
    // itself adds. Thread-safe.
    virtual HalfCounts half_counts() const = 0;
    virtual void count_half(bool fell_back) = 0;

    // The backend's side of a Seq and a Batch (backend_impl.h).
    struct SeqBackend;
    struct BatchBackend;
    virtual std::unique_ptr<SeqBackend> new_seq() = 0;
    virtual std::unique_ptr<BatchBackend> new_batch() = 0;

  protected:
    Gpu() = default;
};

// Operations on GPU-resident fp32 buffers ("slots"), recorded and then run as one GPU submission:
// how Model::forward_rows keeps a batched pass's residual stream on the GPU, with one round trip per
// layer (q, k, v come back for attention on the CPU, z goes in). Slots are numbered by the caller;
// the CPU reads and writes them through data() between runs. One per thread; the Gpu must outlive
// it. Weights are cached as in Gpu::linear.
class Gpu::Seq {
  public:
    explicit Seq(Gpu& gpu);
    ~Seq();
    Seq(const Seq&) = delete;
    Seq& operator=(const Seq&) = delete;

    // Make `slot` hold at least `floats` values and return it. It only grows; growing loses the contents.
    float* reserve(int slot, int64_t floats);
    float* data(int slot);  // a reserved slot's values

    // Record operations; sizes are checked against the slots when run() encodes them.
    void linear(int x, int y, int64_t rows, const Weight& W, const Weight* b);  // y = x W^T (+ b)
    // Over rows of w.numel() values: (x - mean) / sqrt(var + eps) * w (+ b), as Model::norm.
    // Without `layernorm` (rmsnorm), mean is 0 and b must be null.
    void norm(int x, int y, int64_t rows, const Tensor& w, const Tensor* b, bool layernorm, float eps);
    void activate(int x, int64_t n, GpuAct act);        // in place
    void glu(int gate, int up, int64_t n, GpuAct act);  // gate = act(gate) * up
    void add(int a, int b, int out, int64_t n);         // out = a + b; out may be a or b
    void copy(int x, int y, int64_t n, int64_t x_offset = 0,
              int64_t y_offset = 0);  // y[y_offset..][0, n) = x[x_offset..][0, n)
    // An edit of x (rows, width) in place: in each row listed (every row when rows_listed is empty), values
    // offset .. offset + length - 1 become x + v, x * v or v (op 0, 1, 2), v being values[0] (values_per 0),
    // values[j] (1: one span for every row) or values[i * length + j] (2: a span per row edited).
    void edit(int x, int64_t rows, int64_t width, int op, int64_t offset, int64_t length,
              std::vector<uint32_t> rows_listed, std::vector<float> values, int values_per);
    // A projection of x (rows, width) in place: in each row listed (every row when rows_listed is empty), the span
    // x of values offset .. offset + length - 1 becomes x - Q c, or with complement t + Q c, where c = Q^T (x - t),
    // Q = basis (length, k) and t is 0 (targets empty), targets (one span for every row: targets_per 1) or the
    // row's span of them (2: a span per row edited). Intervention::Op::project.
    void project(int x, int64_t rows, int64_t width, int64_t offset, int64_t length, std::vector<uint32_t> rows_listed,
                 std::shared_ptr<const std::vector<float>> basis, std::vector<float> targets, int targets_per,
                 bool complement);
    // A KV cache's new positions: rows src_row.. of `src` (rows, heads * D) into `dst` (heads, cap, D), as
    // positions start .. start + rows - 1 (start + rows <= cap).
    // With half, dst holds fp16 values (2 per float of the slot), each rounded as it is written.
    void kv_append(int src, int dst, int64_t rows, int64_t heads, int64_t D, int64_t cap, int64_t start,
                   int64_t src_row = 0, bool half = false);
    // x[0, n) rounded to fp16 values (clamped to fp16's finite range), in place.
    void round_half(int x, int64_t n);
    // y (segments, d): the sum of rows first .. last - 1 of each segment of T consecutive rows of x.
    void segment_sum(int x, int y, int64_t segments, int64_t T, int64_t first, int64_t last, int64_t d);
    // Backward passes: dx = dy W, linear()'s input gradient for W (out, in), with fp16 inputs in an fp16 run as
    // linear(); the rest float32 whatever run() is given:
    // norm()'s input gradient given its input x and output gradient dy (as grad.cpp's norm_backward);
    // dpre = dpost * act'(pre); and for a GLU, post = act(pre) * up: dpre = dpost * up * act'(pre),
    // dup = dpost * act(pre).
    void linear_t(int dy, int dx, int64_t rows, const Weight& W);
    void norm_backward(int x, int dy, int dx, int64_t rows, const Tensor& w, bool layernorm, float eps);
    void act_backward(int dpost, int pre, int dpre, int64_t n, GpuAct act);
    // RoPE ("rotate half") on the first `rot` values of each of `heads` heads of D per row, y = rope(x):
    // row r is at position meta[4 r] (uint32), and inv_freq holds the rot / 2 frequencies. cos and sin
    // are multiplied by `scale` (RoPE scaling's attention factor). inverse: the transpose (RoPE's backward
    // pass), which with scale 1 rotates back.
    void rope(int x, int y, int64_t rows, int64_t heads, int64_t D, int64_t rot, int inv_freq, int meta,
              bool inverse = false, float scale = 1.f);
    // Causal attention of every row's query, as Model::attend: z (rows, H D) from q (rows, H D) and
    // k, v (rows, Hkv D). meta has 4 uint32 per row: its position, its segment's start position, its
    // segment's first row and its segment's number of rows. Keys and values before the segment's start come from pk, pv
    // (Hkv, Tp, D), the rest from the segment's own rows. Scores are scaled, then softcapped (cap > 0), then ALiBi'd
    // (slopes: one per head, if has_slopes), within `window` keys if window > 0. Float32.
    // With `blocks` > 0 and D a multiple of 8 up to 128, slot `blk` divides the rows into that many
    // blocks of up to block_rows consecutive rows of one segment (4 uint32 each: first row, rows,
    // segment start position, segment's first row), and each block's keys are read once for all its
    // rows, on the matrix units (faster). In an fp16 run without lse, those products take fp16 inputs
    // (queries, keys, values and attention weights rounded to fp16, accumulated in float), like the fp16
    // multiplies; a value outside fp16's range repeats the run in fp32.
    struct AttnShape {
        int64_t rows, H, Hkv, D, Tp, window;
        float scale, cap;
        bool has_slopes;
        int64_t blocks = 0;
        bool half_prefix = false;  // pk / pv hold fp16 values (a KV cache kept in fp16), 2 per float of the slot
        int64_t block_rows = 32;   // the blocks' most rows: 8 to 128, a multiple of 8 (attn_block_rows)
    };
    // lse >= 0: also each (row, head)'s log of the sum of exp(score) into that slot (rows, H), for
    // attention_backward.
    // kbase >= 0: a slot of one uint per row, where its sequence's positions start in pk / pv (several
    // sequences' caches in one buffer, each in a region of its own: positions j at kbase + j).
    void attention(int q, int k, int v, int z, int pk, int pv, int meta, int slopes, const AttnShape& shape,
                   int blk = 0, int lse = -1, int kbase = -1);
    // attention()'s backward pass with no earlier positions (shape.Tp = 0): from dz (rows, H D) and
    // the forward pass's q, k, v, z and lse, dq into `dq` (rows, H D), dk and dv into `dk`, `dv`
    // (rows, Hkv D); `delta` is scratch (rows, H). With blk >= 0, the forward pass's blocks (attention()'s
    // `blk`, shape.blocks of them) let it run on the neural accelerators where they are available.
    struct AttnSlots {
        int q, k, v, z, dz, lse, meta, slopes;
        int blk = -1;
    };
    void attention_backward(const AttnSlots& in, int delta, int dq, int dk, int dv, const AttnShape& shape);
    // attention() again for chosen (row, head) pairs, with some keys' weights 0 after the softmax (not
    // renormalized; Intervention::mask): items holds 4 per pair (row, head, its first span, spans), spans a
    // (key_start, key_end) position pair each. Those pairs' z is written again; the rest as attention() took them
    // (with no lse, blocks or fp16 products: float32, one row at a time).
    void attention_mask(int q, int k, int v, int z, int pk, int pv, int meta, int slopes, const AttnShape& shape,
                        int kbase, std::vector<uint32_t> items, std::vector<uint32_t> spans);
    // attention()'s weights for chosen (row, head) pairs, as Model::attend's hook_pattern rows: items holds 4 per pair
    // (row, head, columns, where in `out` the row goes); its weights over keys 0 .. columns - 1 (those the row doesn't
    // see 0) go to out. Float32, from q and k as attention() reads them.
    void attention_rows(int q, int k, int pk, int meta, int slopes, const AttnShape& shape, int kbase, int out,
                        std::vector<uint32_t> items);
    // One whole sequence (shape.rows rows at positions 0..rows-1, Tp = 0): the attention pattern P
    // (H, rows, rows) from q, k and attention()'s lse, as Model::attend's hook_pattern; and z = P v.
    void attention_pattern(int q, int k, int lse, int slopes, int P, const AttnShape& shape);
    void attention_apply(int P, int v, int z, const AttnShape& shape);
    // The backward pass of attention_apply from such a pattern P (a hook may have edited it), as grad.cpp's
    // attention_backward takes it: from dz and the forward pass's q, k, v and z = P v, dq, dk, dv as
    // attention_backward gives them, with dP = dz v^T (H, rows, rows) into `dP` (hook_pattern's gradient) and
    // the scores' gradient into `dS` (scratch, the same size), where it is P (dP - dz . z) x the softcap's
    // derivative where P != 0 x scale. in.lse, meta, slopes and blk are not read.
    void attention_backward_pattern(const AttnSlots& in, int P, int dP, int dS, int delta, int dq, int dk, int dv,
                                    const AttnShape& shape);
    // dP = dz v^T (H, rows, rows) of one whole sequence, every entry: hook_pattern's gradient.
    void attention_dpattern(int dz, int v, int dP, const AttnShape& shape);
    // Rows per attention block (AttnShape::block_rows) for segments of at most `longest` rows: a bigger block
    // reads each key once for more rows, but leaves more of its simdgroups idle on a short segment (M5 Pro: 64
    // rows were as fast as or faster than 32 from 48 rows to 4096, and 128 no faster overall).
    static int64_t attn_block_rows(int64_t longest) { return longest > 32 ? 64 : 32; }
    // Split-key attention (flash-decoding): each row's keys in chunks of kSplitKeys, one threadgroup per chunk,
    // merged afterwards, so that a few rows share a long context among many threadgroups. With more than
    // kSplitRows rows in all, the usual kernels already have enough (row, head) threadgroups, and splitting
    // only adds the merge. From attention()'s meta (4 uint32 per row: position, segment start, segment's first
    // row, segment's rows) and the window: the chunks that the row with the most keys in its window needs, or 0
    // (the usual kernels) past kSplitRows rows or when every row's keys fit in one chunk. The keys a row reads are
    // its position + 1 at most, however large the cache holding them is.
    static constexpr int64_t kSplitKeys = 256, kSplitRows = 8;
    static int64_t attn_split_chunks(const uint32_t* meta, int64_t rows, int64_t window) {
        if (rows > kSplitRows) return 0;
        int64_t keys = 0;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t n = int64_t(meta[4 * r]) + 1;  // positions 0 .. pos
            keys = std::max(keys, window > 0 ? std::min(n, window) : n);
        }
        const int64_t chunks = (keys + kSplitKeys - 1) / kSplitKeys;
        return chunks > 1 ? chunks : 0;
    }
    // Split-key attention so far in this process: dispatches, and chunks over all of them (for the tests).
    struct SplitCounts {
        int64_t dispatches = 0, chunks = 0;
    };
    static SplitCounts split_counts();
    // In fp16 runs, an operation whose output a half-precision multiply reads next (a norm, an activation or
    // GLU, attention's z) writes that fp16 copy itself, flagging values fp16 can't hold as half_k would; and
    // writes no float32 values when nothing else reads them before the slot is overwritten in the same run
    // (hooks and captures do). So far in this process: fp16 copies written so, and float32 writes left out.
    struct HalfOutputCounts {
        int64_t half_written = 0, f32_skipped = 0;
    };
    static HalfOutputCounts half_output_counts();
    void glu_backward(int dpost, int pre, int up, int dpre, int dup, int64_t n, GpuAct act);

    // Run everything recorded since the last run in one submission and wait. With fp16, linear()
    // inputs and weights go in half precision, as in Gpu::linear; if any input is outside fp16's
    // range the whole run is repeated in fp32 (Gpu::half_counts). So the recorded operations must not
    // overwrite a slot that they read before writing it (anything the CPU or an earlier run left there).
    void run(bool fp16);

    // The operations as recorded, for backends (which encode them in run()): one struct per kind, its slots by role
    // (numbers of slots; -1: none) and its sizes, as the recording methods above take them.
    struct Linear {  // y = x W^T (+ b)
        int x, y;
        int64_t rows;
        const Weight* W;
        const Weight* b;
    };
    struct LinearT {  // dx = dy W
        int dy, dx;
        int64_t rows;
        const Weight* W;
    };
    struct Norm {  // y = norm(x) over rows of w->numel() values
        int x, y;
        int64_t rows;
        const Tensor* w;
        const Tensor* b;
        bool layernorm;
        float eps;
    };
    struct NormBwd {  // dx from x and dy
        int x, dy, dx;
        int64_t rows;
        const Tensor* w;
        bool layernorm;
        float eps;
    };
    struct Act {  // x = act(x), in place
        int x;
        int64_t n;
        GpuAct act;
    };
    struct Glu {  // gate = act(gate) * up, in place
        int gate, up;
        int64_t n;
        GpuAct act;
    };
    struct ActBwd {  // dpre = dpost * act'(pre)
        int dpost, pre, dpre;
        int64_t n;
        GpuAct act;
    };
    struct GluBwd {  // dpre = dpost * up * act'(pre), dup = dpost * act(pre)
        int dpost, pre, up, dpre, dup;
        int64_t n;
        GpuAct act;
    };
    struct Add {  // out = a + b
        int a, b, out;
        int64_t n;
    };
    struct Copy {  // y[y_offset..][0, n) = x[x_offset..][0, n)
        int x, y;
        int64_t n, x_offset, y_offset;
    };
    struct Edit {  // edit()'s, in place; op 0 add, 1 multiply, 2 set; values_per as edit() takes it
        int x;
        int64_t rows, width;
        int op;
        int64_t offset, length;
        int values_per;
        std::shared_ptr<const std::vector<uint32_t>> rows_listed;
        std::shared_ptr<const std::vector<float>> values;
    };
    struct Project {  // project()'s, in place; k = basis->size() / length
        int x;
        int64_t rows, width, offset, length, k;
        int targets_per;
        bool complement;
        std::shared_ptr<const std::vector<uint32_t>> rows_listed;
        std::shared_ptr<const std::vector<float>> basis, targets;
    };
    struct KvAppend {  // kv_append()'s; src_offset = src_row * heads * D floats
        int src, dst;
        int64_t rows, heads, D, cap, start, src_offset;
        bool half;
    };
    struct RoundHalf {  // x[0, n) rounded to fp16 values, in place
        int x;
        int64_t n;
    };
    struct SegSum {  // segment_sum()'s
        int x, y;
        int64_t segments, T, first, last, d;
    };
    struct Rope {  // y = rope(x), rope()'s
        int x, y, inv_freq, meta;
        int64_t rows, heads, D, rot;
        bool inverse;
        float scale;
    };
    struct Attention {  // attention()'s (slopes: meta when there are none)
        int q, k, v, z, pk, pv, meta, slopes, blk, lse, kbase;
        AttnShape shape;
    };
    struct AttentionMask {  // attention_mask()'s (slopes: meta when there are none; kbase -1 for none)
        int q, k, v, z, pk, pv, meta, slopes, kbase;
        AttnShape shape;
        std::shared_ptr<const std::vector<uint32_t>> items, spans;
    };
    struct AttentionRows {  // attention_rows()'s (slopes: meta when there are none; kbase -1 for none)
        int q, k, pk, meta, slopes, kbase, out;
        AttnShape shape;
        std::shared_ptr<const std::vector<uint32_t>> items;
    };
    struct AttentionBwd {  // attention_backward()'s
        AttnSlots in;
        int delta, dq, dk, dv;
        AttnShape shape;
    };
    struct Pattern {  // attention_pattern()'s (slopes: lse when there are none)
        int q, k, lse, slopes, P;
        AttnShape shape;
    };
    struct Apply {  // attention_apply()'s
        int P, v, z;
        AttnShape shape;
    };
    struct DPattern {  // attention_dpattern()'s
        int dz, v, dP;
        AttnShape shape;
    };
    struct PatternBwd {  // attention_backward_pattern()'s (in.lse, meta, slopes and blk unused)
        AttnSlots in;
        int P, dP, dS, delta, dq, dk, dv;
        AttnShape shape;
    };
    using Op = std::variant<Linear, LinearT, Norm, NormBwd, Act, Glu, ActBwd, GluBwd, Add, Copy, Edit, Project,
                            KvAppend, RoundHalf, SegSum, Rope, Attention, AttentionMask, AttentionRows, AttentionBwd,
                            Pattern, Apply, DPattern, PatternBwd>;
    // The slots an operation reads and those it writes (an in-place one's in both), for backends' scheduling.
    static std::vector<int> reads(const Op& op);
    static std::vector<int> writes(const Op& op);
    static bool is_multiply(const Op& op) {
        return std::holds_alternative<Linear>(op) || std::holds_alternative<LinearT>(op);
    }

  private:
    std::vector<Op> ops_;
    std::unique_ptr<SeqBackend> impl_;
};

// A KVCache's copy on the GPU (Model::forward_cached): every layer's keys and values in slots of a
// Gpu::Seq that lives with the cache, so that a generated token's pass neither copies the earlier
// positions to the GPU nor allocates. Layer l has four slots from kSlot0 + 4 l: its keys and values
// (heads, cap, D), RoPE frequencies and ALiBi slopes. Below kSlot0: the final norm's output, its last row and
// the logits.
struct GpuKV {
    static constexpr int kSlot0 = 256;  // above every slot run_rows uses
    static constexpr int kKBase = kSlot0 - 4, kFinal = kSlot0 - 3, kFinalLast = kSlot0 - 2, kLogits = kSlot0 - 1;
    std::shared_ptr<Gpu> gpu;  // kept alive with the cache
    std::unique_ptr<Gpu::Seq> seq;
    int64_t cap = 0;      // positions each sequence's region of a layer's slots holds (a single cache's)
    int64_t regions = 1;  // sequences (a KVBatch's), region r at positions r * cap .., or as `starts` says
    // A KVBatch's regions, each sized for its own sequence: region r at positions starts[r] .. starts[r + 1] - 1.
    std::vector<int64_t> starts;
    bool half = false;    // keys and values held as fp16 (a model with fp16 weights), 2 per float of a slot
    int64_t positions() const { return starts.empty() ? cap * regions : starts.back(); }  // a layer slot's, per head
    int64_t base(int64_t r) const { return starts.empty() ? r * cap : starts[static_cast<size_t>(r)]; }
    int64_t room(int64_t r) const {
        return starts.empty() ? cap : starts[static_cast<size_t>(r) + 1] - starts[static_cast<size_t>(r)];
    }
    static int keys(int64_t layer) { return kSlot0 + 4 * static_cast<int>(layer); }
    static int values(int64_t layer) { return keys(layer) + 1; }
    static int inv_freq(int64_t layer) { return keys(layer) + 2; }
    static int slopes(int64_t layer) { return keys(layer) + 3; }
};

// Independent GPU work whose results only come back to the CPU at the end (circuits). Operations
// are recorded in groups; run() hands them to run_chunks (chunks.h): whole groups per command
// buffer under gpu_chunk_flops(), all committed before one wait, a failed one run again, and
// GpuFailure if it keeps failing (the caller then computes the result on the CPU). So a group must
// never read a scratch value that another group wrote.
// One per thread; the Gpu must outlive it. Buffers stay until release() or the Batch's end.
class Gpu::Batch {
  public:
    explicit Batch(Gpu& gpu);
    ~Batch();
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;

    // A buffer of `count` float32 values (or with fp16, fp16 values) in memory shared with the
    // CPU: inputs the CPU writes through floats() or halves(), scratch, and outputs the CPU reads
    // after run().
    int buffer(int64_t count, bool fp16 = false);
    float* floats(int buf);
    uint16_t* halves(int buf);  // fp16 bit patterns
    const uint32_t* uints(int buf) { return reinterpret_cast<const uint32_t*>(floats(buf)); }
    // A 2-D model weight (float32 or fp16), used in place. With fp16, a float32 weight's fp16 copy
    // instead (kept by the Gpu), unless a value doesn't fit fp16: then the float32 weight.
    // The weight must outlive the Batch.
    int weight(const Weight& W, bool fp16 = false);
    bool is_fp16(int buf);
    void release(int buf);  // back to the GPU's pool; the number is not reused

    // A matrix inside a buffer: its first element and row stride, in elements.
    struct Mat {
        int buf;
        int64_t offset;
        int64_t ld;
    };
    // C (m, n) = A (m, k) B (k, n), or with trans_b A B^T for B (n, k). A and B are float32 or
    // (weights) fp16; C is float32.
    void matmul(Mat A, Mat B, Mat C, int64_t m, int64_t n, int64_t k, bool trans_b);
    // out[out_offset + i * (cols / bn) + j] = the sum of squares of block (i, j), bm x bn, of the
    // rows x cols matrix C (rows and cols multiples of bm and bn).
    void block_sumsq(Mat C, int64_t rows, int64_t cols, int64_t bm, int64_t bn, int out, int64_t out_offset);
    // uints(out)[out_offset + r] = the index of the largest of row r's n values (the first on ties).
    void row_argmax(Mat C, int64_t rows, int64_t n, int out, int64_t out_offset);
    // dst = src as fp16, n contiguous values from the buffers' starts. A value outside fp16's range
    // sets overflowed() (the caller then does the work again in float32).
    void to_half(int src, int dst, int64_t n);
    bool overflowed();  // since the last run() began
    void end_group();   // the operations since the previous end_group() form one group
    // Run every group recorded since the last run() and wait for all of them.
    void run();

  private:
    std::unique_ptr<BatchBackend> impl_;
};

// Gpu::Seq::run commits a command buffer every this many linear layers, so that the GPU starts on the
// first while the CPU encodes the rest. For tests and tuning: 0 restores the default.
int64_t commit_linears();
void set_commit_linears(int64_t n);
// Whether Gpu::Seq's tiled attention may run on the neural accelerators (Metal 4 tensor operations: Apple10 GPUs,
// e.g. M5) for head sizes 32, 64, 96 and 128; on (the default) uses them where they are available.
// For tests, which compare both kernels.
void set_gpu_attention_tensor(bool on);
// Whether fp16 runs write multiplies' inputs as fp16 in the operations that make them (Gpu::Seq::half_output_counts):
// on by default; off, half_k converts them, as before. The results are the same either way. For tests.
void set_gpu_half_outputs(bool on);
// Whether `gpu` has them, for a head size D.
bool gpu_attention_tensor_available(Gpu& gpu, int64_t D);
// Whether attention's backward pass (Gpu::Seq::attention_backward) for head size D runs on them: available, and
// not turned off with set_gpu_attention_tensor.
bool gpu_attention_backward_accelerated(Gpu& gpu, int64_t D);

}  // namespace detail
}  // namespace tfi

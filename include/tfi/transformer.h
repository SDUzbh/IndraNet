// Inference-only re-implementation of indranet.DecoderLM with named hook points.
//
// Hook names and activation semantics match indranet exactly (minus the batch dimension),
// e.g. "blocks.0.attn.hook_pattern" is (H, T, T) here and (1, H, T, T) in PyTorch.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "tfi/config.h"
#include "tfi/numerics.h"
#include "tfi/tensor.h"
#include "tfi/tokenizer.h"
#include "tfi/weight.h"

namespace tfi {

namespace detail {
struct Forward;        // internal (src/model/transformer/execution.h)
struct RowBatch;       // internal (src/model/transformer/ops.h)
struct GradientOptions;  // internal (src/model/transformer/ops.h)
struct PullBackOptions;  // internal (src/model/transformer/ops.h)
struct LayerKV;
struct KVRef;          // internal (src/model/transformer/ops.h): earlier keys or values for attention
struct TokenizerSlot;  // a stored tokenizer.json and, once parsed, the Tokenizer
                       // (src/model/transformer/transformer.cpp)
class Gpu;             // internal (src/backend/backend.h)
struct GpuKV;          // internal (src/model/transformer/kv.h): a KVCache's copy on the GPU

// A model's GPU context, created on first use. Copies start empty: each model has its own context
// (a copy shares the weights' memory, which each context uses in place).
struct GpuSlot {
    std::shared_ptr<Gpu> gpu;
    bool checked = false;
    GpuSlot() = default;
    GpuSlot(const GpuSlot&) {}
    GpuSlot& operator=(const GpuSlot&) {
        gpu.reset();
        checked = false;
        return *this;
    }
};
}  // namespace detail

using Tokens = std::vector<int64_t>;
using ActivationCache = std::map<std::string, Tensor>;
// Gives every activation's memory back for later captures (recycle, tfi/tensor.h); the cache is left empty.
void recycle(ActivationCache&& cache);
// Called with the hook name and the activation; may modify the activation in place.
using HookFn = std::function<void(const std::string& name, Tensor& act)>;
using NameFilter = std::function<bool(const std::string& name)>;

// An edit of an activation that the pass makes itself (Hooks::add_intervention): on the GPU it runs there, so the
// pass need not stop and copy the activation back as it does for a hook function. Positions are the activation's
// rows: its first dimension, or for attn.hook_q, hook_k and hook_v, which are (heads, rows, D), its second. Within a
// position, the span offset .. offset + length - 1 of its values in order is edited: hook_z's (H, D), say, has head h
// at offset h * D, length D (and hook_q, hook_k, hook_v the same). At attn.hook_pattern only Op::mask, which only
// goes there.
struct Intervention {
    // value + v, value * v, v; or project: each position's span x becomes x - P x + P t, P the orthogonal projection
    // onto the span of `basis`'s columns (or, with `complement`, onto its orthogonal complement) and t the position's
    // values (none: 0). So with no values the subspace's component is removed (or, with complement, only it is
    // kept), and with another run's activations as values that component is swapped in from there.
    // mask (at attn.hook_pattern): the attention weights of the queries and keys `spans` names set to 0 after the
    // softmax (the others not renormalized), in every head or those `heads` lists. In sequence positions, not rows:
    // a mask means the same in a whole pass, a KV cache's later pass or generation's steps, and each sequence of a
    // batched pass (positions from 0 each).
    enum class Op { add, multiply, set, project, mask };
    Op op = Op::set;
    std::vector<int64_t> rows;  // the positions (negative: from the end), in any order, none twice; empty: every one
    // Instead of rows: sequence positions (non-negative, in any order, none twice). A pass edits those it runs: a whole
    // pass from position 0, a KV cache's later pass at its positions, each sequence of a batched pass (a sequence's own
    // hooks) at its own; a pass that runs none leaves the activation as it is. Values per position (a span's for each
    // position listed) only for a pass that runs every one. In TransformerModel::forward and forward_cached and the
    // passes on them (run_with_cache, run_batch, generate, generate_batch), refused elsewhere. Not with rows.
    std::vector<int64_t> positions;
    int64_t offset = 0;         // the span's start in each position's values
    int64_t length = 0;         // the span's length; 0: to the end of the position's values
    // v: one value for every entry; or one span's values (length of them) for every position; or a span's for each
    // position edited, in order (those listed in rows, or every one: positions x length). For project: none, or
    // one span's, or a span's for each position edited.
    std::vector<float> values;
    // project: the subspace, (span length, k) row-major with orthonormal columns (as from a QR or SVD; not checked).
    // Shared, so copies of the intervention (one per pass of a job, say) don't copy it.
    std::shared_ptr<const std::vector<float>> basis;
    bool complement = false;  // project: onto the basis's orthogonal complement
    // mask: (query_start, query_end, key_start, key_end), ends excluded: the weights of keys key_start ..
    // key_end - 1 for queries query_start .. query_end - 1 (positions in their sequence).
    std::vector<std::array<int64_t, 4>> spans;
    std::vector<int64_t> heads;  // mask: the query heads masked (none: all)

    static Intervention add(std::vector<float> v);  // every position's values (from the first) + v
    static Intervention scale(float s);             // every value x s
    // Head `head` (of head_dim values) of every position, or of `rows`, set to `values` (one head's, or a head's
    // for each position edited), or to 0 when values is empty: zero ablation of a head at hook_z.
    static Intervention set_head(int64_t head, int64_t head_dim, std::vector<float> values = {},
                                 std::vector<int64_t> rows = {});
    // The span from the first value, of basis.size() / k values, of every position (or of `rows`) projected
    // (Op::project) with `basis` (that many rows, k orthonormal columns) and `targets`: none, one span's, or a span's
    // for each position edited.
    static Intervention project(std::vector<float> basis, int64_t k, std::vector<float> targets = {},
                                bool complement = false, std::vector<int64_t> rows = {});
    // An attention knock-out at attn.hook_pattern (Op::mask): spans as Intervention::spans, heads (none: all).
    static Intervention mask(std::vector<std::array<int64_t, 4>> spans, std::vector<int64_t> heads = {});
};

class Hooks {
  public:
    Hooks& add(const std::string& name, HookFn fn);   // exact hook name
    Hooks& add_filter(NameFilter filter, HookFn fn);  // every hook the filter accepts
    // An edit made in order with the other hooks, at the hook point `name` or every one the filter accepts.
    Hooks& add_intervention(const std::string& name, Intervention edit);
    Hooks& add_intervention(NameFilter filter, Intervention edit);
    // A hook that only reads (e.g. caches) the activations the filter accepts: on the GPU it may be
    // called after the pass has moved on, and out of order with other hooks, with a copy of the
    // activation as it was at the hook point, so the pass need not stop for it.
    Hooks& add_capture(NameFilter filter, HookFn fn);
    // A capture that stores the activations the filter accepts in `store`, by hook name (replacing an entry already
    // there, in its memory when the size matches). It costs one copy at most: the copy a GPU pass hands over moves
    // into the store. The store must outlive the passes, and only one pass at a time may fill it.
    Hooks& add_store(NameFilter filter, ActivationCache& store);
    // A capture of some rows of the attention pattern, at the hook_pattern points the filter accepts: fn gets
    // (heads, queries, keys), the weights of the queries at the sequence positions `positions` (in this order; those
    // a pass doesn't run left out) over the sequence's keys 0 .. its length so far - 1, with masks
    // (Intervention::mask) applied and before hook functions. Made from the queries and keys for those rows alone
    // (on the GPU too), so it works in batched passes, in a sequence's own hooks (run_batch's captures of
    // hook_pattern), where the whole pattern isn't available. Not in gradient passes on the GPU.
    Hooks& add_pattern_rows(NameFilter filter, std::vector<int64_t> positions, HookFn fn);
    Hooks& extend(const Hooks& other);
    void run(const std::string& name, Tensor& act) const;  // in registration order
    // run() for an activation that is the caller's own copy, no longer needed (a GPU pass's capture): the last
    // store that wants it takes it without copying. Internal: with first / last, only the entries first .. last - 1
    // (DeviceStep::entry numbers; all captures).
    void run_owned(const std::string& name, Tensor&& act, size_t first = 0, size_t last = SIZE_MAX) const;
    // Internal (a GPU pass's captures, before run_owned): the store entry that a copy of `name` of n values can be
    // written into in place, or null: when the one entry of first .. last - 1 that wants it is a store that already
    // holds n values for it (a cache filled again). Only looks the entry up.
    Tensor* store_entry(const std::string& name, size_t n, size_t first = 0, size_t last = SIZE_MAX) const;
    // Internal (a GPU pass): what wants `name`, in order, when it can all happen on the device: each entry's number
    // and its intervention, or null for a capture. Empty when nothing wants it; nullopt when a hook function that
    // may change the activation wants it (the pass must stop and hand it over).
    struct DeviceStep {
        size_t entry;
        const Intervention* edit;
    };
    std::optional<std::vector<DeviceStep>> device_steps(const std::string& name) const;
    // Internal: whether an intervention is given positions (Intervention::positions); and these hooks for a pass over
    // positions start .. start + n - 1 of a sequence: those interventions edit the rows of the positions the pass runs
    // (their positions kept, for the checks), and are left out where it runs none.
    bool has_positions() const;
    Hooks at_positions(int64_t start, int64_t n) const;
    bool matches(const std::string& name) const;           // whether run(name) would call anything (pattern rows
                                                           // are made by the attention instead)
    bool changes(const std::string& name) const;           // ... anything but captures
    bool empty() const { return entries_.empty(); }
    // Internal (attention): the masks (Op::mask) at `name`, each with the segment of a batched pass it is kept to
    // (-1: every one); and whether anything else wants `name` (a hook function or a capture needs the pattern).
    struct MaskStep {
        const Intervention* mask;
        int64_t segment;
    };
    std::vector<MaskStep> masks(const std::string& name) const;
    bool matches_unmasked(const std::string& name) const;
    // Internal (attention): the pattern rows (add_pattern_rows) wanted at `name`, each with its segment as masks'.
    struct PatternRowsStep {
        const std::vector<int64_t>* positions;
        const HookFn* fn;
        int64_t segment;
    };
    std::vector<PatternRowsStep> pattern_rows(const std::string& name) const;
    // Internal (TransformerModel::forward_cached on several sequences): adds hooks for a pass of stacked segments from
    // each segment's own (per[sg], or null), its rows offset[sg] .. offset[sg] + len[sg] - 1 of `rows`, at positions
    // start[sg] .. of its sequence (none: 0 ..; Intervention::positions): its interventions
    // on its rows (masks kept to its positions), as the pass's own (so a GPU pass runs them), and its other hooks
    // on a copy of its rows (a hook function's edit written back), in its order.
    Hooks& add_segments(const std::vector<const Hooks*>& per, const std::vector<int64_t>& offset,
                        const std::vector<int64_t>& len, int64_t rows, const std::vector<int64_t>* start = nullptr);

  private:
    friend struct detail::Forward;
    void from_layer(int64_t layer);  // skip per-segment hooks until the segment joins
    struct Entry {
        NameFilter filter;
        HookFn fn;
        bool capture;
        ActivationCache* store = nullptr;     // add_store's (fn unused)
        std::shared_ptr<Intervention> edit = nullptr;  // add_intervention's (fn unused)
        int64_t segment = -1;                 // a mask's or pattern rows' segment (add_segments)
        std::shared_ptr<const std::vector<int64_t>> positions = nullptr;  // add_pattern_rows' (not run() by run)
        std::string name{};  // exact-name interventions can be combined across disjoint segments
    };
    std::vector<Entry> entries_;
};

// The longest vocabulary entry at each point of text (indranet's character vocabularies).
std::vector<int64_t> tokenize_longest_match(const std::vector<std::string>& vocab, const std::string& text);

class TransformerModel;

// The keys and values every layer computed for the positions of a sequence run so far (after qk_norm
// and RoPE, as hook_k and hook_v see them), so that TransformerModel::forward_cached runs only new tokens. A copy
// continues on its own: several continuations of one prompt can share its prefill.
//
// With a model whose weights are fp16 (WeightFormat::fp16, the indra CLI's --fp16), the keys and values are
// rounded to fp16 where they are stored (after the hooks, clamped to fp16's finite range: clamped() counts them), and
// both copies below hold them in fp16: half the memory, at an error about that of fp16 weights (keys() and values()
// give them as float32). Float32 models keep them in float32, exactly.
//
// Two places may hold them: the CPU's tensors and (when steps run on a GPU) the GPU's buffers,
// so that a sequence generated on the GPU isn't kept twice. Both are prefixes of the sequence, since a
// cache only grows at its end or is truncated there: positions [0, cpu_len_) are up to date on the CPU,
// [0, gpu_len_) on the GPU, and every position on at least one side (max(cpu_len_, gpu_len_) == size()).
// GPU steps append on the GPU only; whatever reads the CPU side (a CPU step, keys() / values(), a copy, the
// GPU's buffers growing) first brings it up to date. A cache is not safe to use from two threads at once,
// keys() and values() included.
class KVCache {
  public:
    KVCache() = default;
    // A copy has the keys and values (on the CPU), not the GPU copy of them: it makes its own when it needs one.
    KVCache(const KVCache& o);
    KVCache& operator=(const KVCache& o);
    KVCache(KVCache&&) = default;
    KVCache& operator=(KVCache&&) = default;

    int64_t size() const { return len_; }  // positions held
    bool empty() const { return len_ == 0; }
    void clear();
    void truncate(int64_t n);  // keep positions 0..n-1 (0 <= n <= size()), e.g. to rerun from there
    // Layer `layer`'s keys or values, (Hkv, size(), D): what hook_k / hook_v gave for these positions.
    Tensor keys(int64_t layer) const;
    Tensor values(int64_t layer) const;
    // How many keys and values sit at fp16's limit, +-65,504, over every layer and position held. An fp16 cache cuts
    // keys and values beyond fp16's range off to that limit as it stores them (a key of 200,000 is kept as 65,504),
    // so a count above 0 says some were changed by far more than rounding; apart from those, only values within 16 of
    // the limit round to it. Always 0 for a float32 cache. Counted when asked, over the CPU's copy.
    int64_t clamped() const;

  private:
    friend class TransformerModel;
    friend struct detail::Forward;
    friend class KVBatch;
    // One layer's keys or values on the CPU, (H, cap, D): room to grow without copying each step. float32 (f),
    // or for an fp16 cache fp16 bit patterns (h): half the memory, as the GPU's copy.
    struct Store {
        int64_t H = 0, cap = 0, D = 0;
        std::vector<float> f{};
        std::vector<uint16_t> h{};
    };
    // Per layer. Mutable: reading the CPU side brings it up to date from the GPU first.
    mutable std::vector<Store> k_, v_;
    int64_t len_ = 0;
    // Physical rows after an overwrite remain available to replay. Only [0, valid_) can
    // supply a continuation. The next stale row must restart no higher than stale_from_.
    int64_t valid_ = 0, stale_from_ = 0;
    mutable int64_t cpu_len_ = 0;
    // The GPU's copy, if any (its region `region_` of the buffers: a KVBatch keeps every sequence's in one).
    std::shared_ptr<detail::GpuKV> gpu_;
    int64_t region_ = 0;
    int64_t gpu_len_ = 0;
    // fp16 values (a model with fp16 weights): keys and values rounded to fp16 where they are stored, and both
    // copies held in fp16 (half the memory). Set by the first step, before anything is stored: a model of the
    // other precision can't continue the cache.
    bool half_ = false;
    detail::KVRef ref(int64_t layer, bool values) const;  // layer's CPU copy, for attention on the CPU
    // Every layer's CPU copy (brought up to date first), as a step on the CPU reads its earlier keys and values;
    // none for an empty cache.
    void prefix_refs(std::vector<detail::LayerKV>& layers) const;
    Tensor read(int64_t layer, bool values) const;  // keys() or values()
    // Rows n of the CPU copy from position `at` (every head), from float32 values (fp16 ones, for an fp16 cache).
    void put(Store& s, const Tensor& src, int64_t offset, int64_t n, int64_t at) const;
    void sync_cpu() const;              // [cpu_len_, size()) from the GPU
    void reserve_cpu(int64_t n) const;  // CPU capacity for n positions, keeping [0, cpu_len_)
    void invalidate(int64_t pos, int64_t layer);  // before overwriting a speculative row
    void shapes(const TransformerModel& m);  // per-layer shapes, if none yet
    void check() const;  // with TFI_CHECK_KV set: the invariant, and both sides equal where both hold
};

// Several sequences' KV caches, continued together by TransformerModel::forward_cached's batched form: each call
// stacks the sequences given tokens into one pass, so the weights are read once for all of them. The
// caches are read-only from outside (a sequence's history changes only through the batch, which keeps a
// GPU copy of all of them, a region each). A copy has the keys and values, not the GPU copy.
class KVBatch {
  public:
    explicit KVBatch(int64_t n = 0) : caches_(static_cast<size_t>(n)) {}
    KVBatch(const KVBatch& o) : caches_(o.caches_) {}
    KVBatch& operator=(const KVBatch& o) {
        caches_ = o.caches_;
        gpu_.reset();
        return *this;
    }
    KVBatch(KVBatch&&) = default;
    KVBatch& operator=(KVBatch&&) = default;
    int64_t size() const { return std::ssize(caches_); }
    const KVCache& operator[](int64_t i) const { return caches_.at(static_cast<size_t>(i)); }
    // The positions each sequence will hold at most, if known (e.g. its prompt and the tokens to generate; a pass whose
    // cache is dropped after: its tokens): a GPU copy made from now on gives each sequence that much room, no more
    // (otherwise what it needs and as much again, at least 256). One per sequence; more is grown into as needed.
    void reserve(std::vector<int64_t> positions) { room_ = std::move(positions); }

  private:
    friend class TransformerModel;
    friend struct detail::Forward;
    // Concurrent suffixes share the lazy upload or CPU sync, then run independently.
    std::unique_ptr<std::mutex> prepare_ = std::make_unique<std::mutex>();
    std::vector<KVCache> caches_;
    std::vector<int64_t> room_;
    std::shared_ptr<detail::GpuKV> gpu_;  // every sequence's keys and values on the GPU, a region each
};

class TransformerModel {
  public:
    // `format` fp16 keeps the 2-D weights in half precision (see WeightFormat).
    TransformerModel(ModelConfig cfg, std::map<std::string, Tensor> weights, WeightFormat format = WeightFormat::fp32);
    // A safetensors file written by indranet.export. With fp16, each weight is converted as it is
    // read, so the float32 copy of the whole model never exists.
    static TransformerModel load(const std::string& path, WeightFormat format = WeightFormat::fp32);

    const ModelConfig& cfg() const { return cfg_; }
    const ModelConfig& layer_cfg(int64_t layer) const { return layer_cfgs_.at(layer); }

    // Logits (T, vocab) for one sequence, or with last_only just the last row's, (1, vocab): the other rows are not
    // unembedded (hook_final still sees every row). Hooks may read or overwrite activations.
    Tensor forward(const Tokens& tokens, const Hooks* hooks = nullptr, bool last_only = false) const;
    // Logits for `tokens` continuing the sequence held in `cache`, at positions cache.size() onwards: the
    // rows forward() on the whole sequence gives for them, (T, vocab), or with last_only just the last,
    // (1, vocab). `cache` then holds these positions too; if anything throws it is left as it was.
    // With an empty cache this is forward() (on the GPU when that is worth it). Later calls compute
    // only the new rows, so hooks see those: activations are (T, ...), hook_pattern is
    // (H, T, cache.size() + T), each new query over every key, and hook_pos_embed is the new positions'.
    // Whatever hook_k and hook_v leave is what later tokens attend to.
    // With a GPU: these calls go to it for a prompt (empty cache) whose single pass would, for later
    // chunks of tokens large enough, for single tokens of models of a few hundred million weights or more,
    // and always in GPU-only mode; then the cache keeps a copy of its keys and values on the GPU, appended
    // to there (a prompt's go straight in), and the pass, final norm and unembedding included, is one GPU
    // submission (with fp16 weights, fp16 multiplies: see WeightFormat). Not when a hook reads hook_pattern (masks,
    // Intervention::mask, are fine), or a layer's heads are too wide for the GPU's attention: the CPU then (a
    // prompt: forward()'s whole pass).
    Tensor forward_cached(const Tokens& tokens, KVCache& cache, const Hooks* hooks = nullptr,
                          bool last_only = false) const;
    // Several sequences in one pass: tokens[i] continues sequence i of `batch` (empty: it sits this call
    // out). Returns each sequence's logits as forward_cached would give them (an empty tensor for one that
    // sat out). The sequences' rows are stacked in order, so hooks see (rows of every sequence given
    // tokens, ...): hook_q / hook_k / hook_v (H, rows, D), the others (rows, ...). At hook_pattern only masks
    // (Intervention::mask; each sequence has its own pattern): another hook there is refused. On the GPU under the
    // same rules as forward_cached, the batch keeping every sequence's keys and values there.
    std::vector<Tensor> forward_cached(const std::vector<Tokens>& tokens, KVBatch& batch, const Hooks* hooks = nullptr,
                                       bool last_only = false) const;
    // The same with each sequence's own hooks too (per_sequence[i] for sequence i, or null; empty: none), after
    // `hooks`: they see only that sequence's rows (positions given as its own), and their interventions are the
    // pass's own (on the GPU they run there; a mask in the sequence's positions).
    std::vector<Tensor> forward_cached(const std::vector<Tokens>& tokens, KVBatch& batch,
                                       const std::vector<const Hooks*>& per_sequence, const Hooks* hooks = nullptr,
                                       bool last_only = false) const;
    // Internal (run_batch, tfi/batch.h): the same, unembedding only rows (*pick)[i] of sequence i (indices into
    // tokens[i], in the order given; none: no logits, (0, vocab)), or as last_only says when pick is null.
    std::vector<Tensor> forward_cached(const std::vector<Tokens>& tokens, KVBatch& batch, const Hooks* hooks,
                                       bool last_only, const std::vector<std::vector<int64_t>>* pick,
                                       const std::vector<const Hooks*>* per_sequence = nullptr,
                                       const std::vector<int64_t>* prefix_of = nullptr) const;
    // Suffixes run after sequences of `batch`, in one stacked pass, the batch left as it was: suffixes[j] continues
    // sequence prefix_of[j] (several suffixes may continue one sequence), its rows at that sequence's positions on,
    // attention reading the sequence's keys and values and the suffix's own. Each suffix's logits are what
    // forward_cached would give continuing the sequence alone (empty suffix: an empty tensor), rows as last_only or
    // pick (per suffix) say; hooks, and per_suffix's own (one per suffix, or empty), see only the suffixes' rows, at
    // their positions (masks and Hooks::add_pattern_rows take positions in the sequence, prefix included). The
    // prefix's work is done once (forward_cached, e.g. with no logits), the suffixes many times: patches, cuts and
    // captures at the last rows, each costing its own rows only. On the GPU as forward_cached, reading the batch's
    // copy there (one is made if none). Several suffix passes can read one batch concurrently.
    // Keep other uses of the batch, including updates and direct cache access, exclusive.
    std::vector<Tensor> forward_after(const std::vector<Tokens>& suffixes, const std::vector<int64_t>& prefix_of,
                                      KVBatch& batch, const Hooks* hooks = nullptr, bool last_only = false,
                                      const std::vector<std::vector<int64_t>>* pick = nullptr,
                                      const std::vector<const Hooks*>* per_suffix = nullptr) const;
    // Internal, for speculative decoding: position `pos` (< cache.size()) computed again from block `layer`
    // on, `resid` (1, d_model) being its input to that block (what blocks.<layer>.hook_resid_pre sees).
    // Blocks before `layer` keep the keys and values the cache has at `pos`; later blocks get new ones
    // there. Later positions stay stored but stale. Replay them in order from that block or
    // earlier, or truncate before continuing. Returns that position's logits, (1, vocab).
    // Hooks see blocks layer.. and hook_final. On the GPU under forward_cached's rules for one token.
    Tensor rerun_cached(int64_t layer, int64_t pos, Tensor resid, KVCache& cache, const Hooks* hooks = nullptr) const;
    // Internal, for speculative decoding: position `pos`'s logits, (1, vocab), from `final_out` (1, d_model),
    // what hook_final put out there, the blocks' work at pos standing: the unembedding (and final softcap)
    // only, on the GPU if the cache's copy there holds pos (the pass that computed it ran there).
    Tensor rerun_final(int64_t pos, const Tensor& final_out, const KVCache& cache) const;
    // Run only blocks layer..n_layers-1 (then the final norm and unembedding), starting from
    // `resid`, the (T, d_model) input to block `layer`: what hook_resid_pre of that block sees.
    // With a cached blocks.<layer>.hook_resid_pre this reproduces forward() exactly while skipping
    // the earlier layers, which is how ablation avoids recomputing them (patching uses forward_rows).
    Tensor forward_from(int64_t layer, Tensor resid, const Hooks* hooks = nullptr) const;
    // Internal, for patching: run blocks layer..n_layers-1 on several sequences' rows stacked into
    // one (rows, d_model) residual (see detail::RowBatch). Hooks see the stacked activations
    // (hook_pattern is not called). Returns the logits of each segment's last row: (segments, vocab).
    Tensor forward_rows(int64_t layer, Tensor resid, const detail::RowBatch& batch, const Hooks* hooks = nullptr) const;
    // Internal, for ablation: like forward_rows, but returns every row after the final norm,
    // (rows, d_model), for the caller to unembed (logits_from_final) in pieces.
    Tensor forward_rows_final(int64_t layer, Tensor resid, const detail::RowBatch& batch,
                              const Hooks* hooks = nullptr) const;
    // Internal, for attribution patching (needs batch.gpu): forward and backward passes of
    // several whole sequences stacked as in forward_rows (every segment starts at position 0), from
    // `x0`, the (rows, d_model) input to block 0, on the GPU: attention too in GPU-only mode, or where it and
    // its backward pass run on the neural accelerators (Apple10 GPUs, e.g. M5); otherwise attention on the CPU.
    // `dmetric(s, logits)` gives dF/d(logits) for segment s's scalar F, from the logits (1, vocab) of
    // its last row. Returns each segment's gradients, as run_with_gradients would, for the hook points
    // the filter accepts: all of them but hook_final, and attn.hook_pattern when several segments' attention
    // runs on the GPU.
    std::vector<ActivationCache> gradients_rows(const Tensor& x0, const detail::RowBatch& batch,
                                                const std::function<Tensor(int64_t, const Tensor&)>& dmetric,
                                                const NameFilter& filter) const;
    // ... and with options (detail::GradientOptions): hooks, dmetric on every row's logits (then hook_final's
    // gradient too), the logits handed back.
    std::vector<ActivationCache> gradients_rows(const Tensor& x0, const detail::RowBatch& batch,
                                                const std::function<Tensor(int64_t, const Tensor&)>& dmetric,
                                                const NameFilter& filter, const detail::GradientOptions& opt) const;
    // Internal: this model's GPU context for batched patching, created on first use and
    // kept with its copies of the weights; nullptr when no GPU backend finds a device.
    detail::Gpu* gpu() const;
    bool has_gpu() const;  // Internal: whether gpu() has created the context (its start-up is paid)
    double block_weight_count() const { return block_weights_; }  // Internal: the blocks' 2-D weights (placement)
    // The fp16 work done on this model's GPU so far, all threads' together (zeros without a GPU): see HalfWatch.
    HalfCounts half_counts() const;
    // Like forward, but also stores activations (after `hooks` ran) for hooks the filter accepts.
    Tensor run_with_cache(const Tokens& tokens, ActivationCache& cache, NameFilter filter = nullptr,
                          const Hooks* hooks = nullptr, bool last_only = false) const;
    std::vector<std::string> hook_names() const;

    // Forward pass, then a backward pass from a gradient on the logits: `dlogits(logits)` returns
    // dF/dlogits (T, vocab) for some scalar function F of the logits. For every hook point the
    // filter accepts, `grads` receives dF/d(activation), the activation's shape. Each hook point is
    // its own variable: e.g. hook_resid_pre's gradient counts every path from it, hook_attn_in's
    // only the path through attention (as PyTorch autograd on indranet's hook points gives).
    // The forward pass is forward()'s. `hooks` may edit activations; the backward pass then treats
    // each edited value as the activation itself (e.g. replacing hook_embed runs the model on other
    // embeddings). If `acts` is given it receives every activation. Returns the logits. With a GPU the
    // whole pass runs on the GPU where a single pass of the tokens would (forward()'s rule), with the same
    // results up to float rounding; the embeddings are made on the CPU. It multiplies in float32 there even
    // with fp16 weights, where forward() on the GPU rounds the multiplies' inputs to fp16: its activations then
    // differ from forward()'s by about 1e-3 relative.
    Tensor run_with_gradients(const Tokens& tokens, const std::function<Tensor(const Tensor& logits)>& dlogits,
                              ActivationCache& grads, NameFilter filter = nullptr, ActivationCache* acts = nullptr,
                              const Hooks* hooks = nullptr) const;

    // Internal, for the Jacobian lens (tfi/jlens.h): one forward pass, then the backward passes of many directions at
    // the last block's output. For each row u of U (N, d_model), F(u) = the sum over positions t in [first, last) of
    // u . hook_resid_post of the last block at t. Adds to into[i] (N, d_model), row n: opt.scale times the mean over
    // positions p in [first, last) of dF(u_n) / d(hook_resid_post of block layers[i]) at p. With U the identity
    // that is the Jacobian of the last block's output, summed over later positions, averaged over earlier ones.
    // The GPU, if any, does it where the work repays it; float32 but for opt.fp16.
    void pull_back(const Tokens& tokens, const Tensor& U, int64_t first, int64_t last,
                   const std::vector<int64_t>& layers, std::vector<Tensor>& into,
                   const detail::PullBackOptions& opt) const;

    const Weight& weight(const std::string& name) const;  // throws, naming the missing tensor
    const Weight* weight_or_null(const std::string& name) const;
    const Weight& unembed() const;  // (vocab, d_model); the embedding when tied
    int64_t num_parameters() const;
    int64_t max_heads() const;  // largest head count of any layer (layer_overrides may change n_heads)
    const std::map<std::string, Weight>& weights() const { return w_; }
    WeightFormat weight_format() const { return format_; }  // as requested at load
    int64_t weight_bytes() const;                           // memory the weights' values take
    // With WeightFormat::fp16: the 2-D weights kept in float32 because a value did not fit fp16.
    std::vector<std::string> fp32_weights() const;

    // Optional vocabulary (one string per token id), read from the file when indranet.export
    // was given one. Without it, tokens are plain ids.
    const std::vector<std::string>& vocab() const { return vocab_; }
    void set_vocab(std::vector<std::string> vocab);
    std::string token_str(int64_t id) const;  // the token's text, or its id
    // Optional tokenizer: a Hugging Face tokenizer.json (stored by indranet_hf), parsed on first use.
    bool has_tokenizer() const;
    const Tokenizer& tokenizer() const;  // throws std::runtime_error without one, or if it can't be read
    void set_tokenizer_json(std::string tokenizer_json);
    // Token ids for text: the model's tokenizer when it has one (add_special_tokens: its BOS and other
    // post-processor tokens, as Hugging Face adds by default), otherwise the longest vocabulary entry
    // at each point (indranet's character vocabularies; add_special_tokens has no effect).
    Tokens tokenize(const std::string& text, bool add_special_tokens = true) const;
    // Text for token ids: the tokenizer's decoding when the model has one (see Tokenizer::decode), else
    // the vocabulary's strings joined. Bytes, which may end inside a UTF-8 character. Throws without either.
    std::string decode(const Tokens& ids, bool skip_special_tokens = false) const;
    // Token ids that end a text (Hugging Face's eos_token_id, stored with converted models; empty for
    // others). generate() stops at them by default.
    const std::vector<int64_t>& eos_tokens() const { return eos_; }
    void set_eos_tokens(std::vector<int64_t> ids);

    // Building blocks reused by the analysis tools.
    Tensor norm(const std::string& prefix, const ModelConfig& c, const Tensor& x) const;  // over the last dim
    Tensor final_norm(const Tensor& resid) const;          // ln_final (identity for post-norm models)
    Tensor logits_from_final(const Tensor& normed) const;  // unembed + final softcap
    // The same, with the unembedding on the GPU when `batch` allows it (as in forward_rows).
    Tensor logits_from_final(const Tensor& normed, const detail::RowBatch* batch) const;
    // The input to block 0, (T, d_model): token (+ positional) embeddings, as hook_resid_pre of
    // block 0 sees it, for tokens at positions start, start + 1, ... Calls hook_embed and hook_pos_embed.
    Tensor embed(const Tokens& tokens, const Hooks* hooks = nullptr, int64_t start = 0) const;

  private:
    friend struct detail::Forward;
    TransformerModel(ModelConfig cfg, std::map<std::string, Weight> weights, WeightFormat format);
    void check_shapes();

    ModelConfig cfg_;
    std::vector<ModelConfig> layer_cfgs_;
    // Every block's hook point names ("blocks.3.hook_resid_pre", ...; impl.h's HookPoint order), built
    // once: each pass names them all, and building them each time cost a decoding step of a small model
    // several percent.
    std::vector<std::string> hook_names_;
    const std::string& hook_name(int64_t layer, int point) const;
    // The same for each block's parameters' names ("blocks.3.attn.q_proj.weight" and ".bias"; impl.h's
    // Param order), which the passes look up by name.
    std::vector<std::string> param_names_;
    const std::string& param_name(int64_t layer, int param, bool bias = false) const;
    // norm() with its weight and bias tensors' names.
    Tensor norm_named(const std::string& weight_name, const std::string& bias_name, const ModelConfig& c,
                      const Tensor& x) const;
    WeightFormat format_ = WeightFormat::fp32;
    std::map<std::string, Weight> w_;  // declared before gpu_, which may use their memory in place
    std::vector<std::string> vocab_;
    std::vector<int64_t> eos_;
    std::shared_ptr<detail::TokenizerSlot> tokenizer_;
    mutable detail::GpuSlot gpu_;
    double block_weights_ = 0;  // the 2-D weights of all blocks, counted once (check_shapes)

    // Attention with o_proj; with `keep`, o_proj and the result only for those rows (in that order).
    Tensor attention(int64_t layer, const Tensor& x, const Hooks* hooks, const detail::RowBatch* batch,
                     const std::vector<int64_t>* keep = nullptr) const;
    // Attention from the projections q (T, H*D), k and v (T, Hkv*D): qk_norm, RoPE, hook_q/k/v, the
    // pattern and hook_z. Returns z as (T, H*D), before o_proj.
    Tensor attend(int64_t layer, Tensor q, Tensor k, Tensor v, const Hooks* hooks, const detail::RowBatch* batch) const;
    // attend() reading q, k, v as row-major arrays of T rows and writing z (T, H*D) to z_out: the
    // batched GPU passes use it on their GPU buffers in place.
    void attend_into(int64_t layer, const float* q, const float* k, const float* v, int64_t T, const Hooks* hooks,
                     const detail::RowBatch* batch, float* z_out) const;
    // Blocks layer..n_layers-1 of a batched pass; returns the residual stream after the last one:
    // every row, or with last_rows only each segment's last row, (segments, d_model). With a fused
    // GPU submission and `logits`, the final norm (hook_final, every row) and the unembedding (of the
    // rows listed in logit_rows, in that order, or of every row without it) run in the same GPU submission, into
    // *logits, before any final softcap.
    Tensor run_rows(int64_t layer, Tensor x, const detail::RowBatch& batch, const Hooks* hooks, bool last_rows = false,
                    Tensor* logits = nullptr, const std::vector<int64_t>* logit_rows = nullptr) const;
    Tensor mlp(int64_t layer, const Tensor& x, const Hooks* hooks, const detail::RowBatch* batch) const;
    // With `keep`, every row through attention (its keys and values), then only those rows (in that order): the
    // result is (keep.size(), d_model), and no hook after attention may be set.
    Tensor block(int64_t layer, Tensor x, const Hooks* hooks, const detail::RowBatch* batch = nullptr,
                 const std::vector<int64_t>* keep = nullptr) const;
    Tensor positional_embedding(int64_t start, int64_t T) const;                  // positions start..start+T-1
    Tensor positional_embedding_at(const std::vector<int64_t>& positions) const;  // one row per position
    // embed() with each token's own position (several sequences stacked, each at its own place).
    Tensor embed_at(const Tokens& tokens, const std::vector<int64_t>& positions, const Hooks* hooks) const;
    void check_cache(const KVCache& cache) const;  // the cache, if not empty, is this model's
};

// The fp16 work on a model's GPU from here on: make one before a computation and ask it after, e.g. for
// NumericReport::half. Computations of the same model in other threads meanwhile are counted too. The model must
// outlive it.
class HalfWatch {
  public:
    explicit HalfWatch(const TransformerModel& model) : model_(model), start_(model.half_counts()) {}
    HalfCounts counts() const { return model_.half_counts() - start_; }

  private:
    const TransformerModel& model_;
    HalfCounts start_;
};

}  // namespace tfi

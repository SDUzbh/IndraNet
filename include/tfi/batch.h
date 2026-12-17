// Many prompts at once: run_batch stacks prompts of any lengths, without padding, into passes of up to
// batching.max_rows rows (tfi/settings.h), so the weights are read once per pass instead of once per prompt, and
// returns only what is asked for: the logits of every row, of the last, of chosen positions or none, and the
// activations of chosen hook points at those rows. Each prompt's results are what a pass over it alone gives (forward,
// run_with_cache), up to the rounding of the larger multiplies, and of the GPU's where the stacked pass goes there
// and the single one would not (about 1e-3 relative with fp16 weights).
#pragma once

#include <cstdint>
#include <vector>

#include "tfi/transformer.h"

namespace tfi {

// Which rows of each prompt a result keeps.
enum class BatchRows {
    all,        // every position, (T, ...)
    last,       // the last position, (1, ...)
    positions,  // BatchOptions::positions, in the order given, (n, ...)
    none,       // nothing, (0, ...) (logits: no unembedding at all)
};

struct BatchOptions {
    BatchRows logits = BatchRows::last;
    // Keep the selected points at `capture_rows` for each prompt (null selects none). Ordinary captures
    // follow shared hooks and precede prompt_hooks. attn.hook_pattern keeps the selected queries' weights
    // after masks, shaped (H, rows, keys) with prefix keys included (Hooks::add_pattern_rows).
    NameFilter capture;
    BatchRows capture_rows = BatchRows::all;
    // Per prompt, the positions BatchRows::positions keeps: indices into the prompt, negative ones counting from its
    // end (-1: the last token). Needed (one list per prompt) only if logits or capture_rows asks for positions.
    std::vector<std::vector<int64_t>> positions;
    // Run on each stacked pass, as TransformerModel::forward_cached's batched form runs them: activations hold every
    // prompt of the pass, rows stacked in order (hook_q / hook_k / hook_v: (H, rows, D)); at hook_pattern only masks
    // (Intervention::mask, in each prompt's positions).
    const Hooks* hooks = nullptr;
    // Each prompt's own hooks (empty, or one per prompt, each may be null), after `hooks`: they see only that
    // prompt's rows, and its interventions run as the pass's own (on the GPU there; a mask in its positions).
    std::vector<const Hooks*> prompt_hooks;
    // Rows per pass; 0: the setting batching.max_rows (with every row's logits, fewer: batching.logits_bytes). A
    // longer prompt runs alone.
    int64_t max_rows = 0;
    // Prompts as suffixes (TransformerModel::forward_after): prompt i continues sequence prefix_of[i] of `prefix` (e.g.
    // from prefill), at its positions on, the batch left as it was. Positions and rows count in the suffix;
    // hook_pattern's keys and the positions of masks and other hooks are the sequence's, prefix included.
    KVBatch* prefix = nullptr;
    std::vector<int64_t> prefix_of;
};

struct BatchResult {
    std::vector<Tensor> logits;                // per prompt: (rows kept, vocab)
    std::vector<ActivationCache> activations;  // per prompt: each captured hook point at the rows kept
};

// The prompts' logits and activations, each prompt in its own position 0.. (or after its prefix), stacked into as
// few passes as max_rows allows (in order). A prompt may not be empty.
BatchResult run_batch(const TransformerModel& m, const std::vector<Tokens>& prompts, const BatchOptions& opt = {});

// Every prompt's keys and values, run in as few stacked passes as max_rows allows (0: the setting batching.max_rows),
// no logits: prefixes for run_batch's suffixes (BatchOptions::prefix). On the GPU, the batch keeps its copy there,
// each prompt's region its own size.
KVBatch prefill(const TransformerModel& m, const std::vector<Tokens>& prompts, int64_t max_rows = 0);

}  // namespace tfi

# Model execution audit

The reference is `0f49e33e813aa1f83c88e6336d68a4d0023f9332`. The audited checkout
`d1620f4` also supports interventions by absolute position and the gated MLP's
`mlp.hook_up`. Both are part of the compatibility target.

## Before

```text
forward -> embed -> run_from                  -> CPU block loop or run_rows (GPU)
forward_from ------> run_from
run_with_cache -> add_store -> forward
generation -> forward_cached(single) -> StepKV -> run_from (fresh, no device KV)
                                               -> run_rows (continuation or device KV)
           -> rerun_cached -> StepKV -> run_rows (one position, layers b..end)
           -> rerun_final -> logits_from_final
run_batch -> plan_prompts -> forward_after ----+
prefill   -> plan_prompts --------------------+-> forward_cached(batch) -> StepKV -> run_rows
generate_batch -------------------------------+
exact residual / head / mixed patching, ablation, means
  -> run_job -> plan_job -> JobRunner -> BatchEdits -> forward_rows[_final] -> run_rows
attribution steps -> plan_gradient_steps -> JobRunner::gradients -> gradients_rows
```

## What overlaps

* `run_from`, single and batched continuation and speculative replay each arrange
  normalization, final hooks, selected logits and softcap handling. The block math
  already converges on `block` and the GPU lowering in `run_rows`.
* `run_batch` calculates offsets and prefix lengths for captures that the cached
  overload computes again. It also builds a throwaway KV batch. Prefill creates
  empty entries for every inactive sequence in every planner slice.
* The two cached paths separately validate caches, reserve GPU slots, synchronize
  histories and commit K/V. CPU batching splits the captured K/V into temporary
  tensors before copying them into each cache. Read-only suffixes still collect
  those tensors. `forward_after` already delegates to the batch overload.
* `RowBatch` stores shared and per-segment K and V in four vectors, plus a second
  mapping to device offsets. Residual and head patching independently extract the
  same corrupted activations. No extra pass is needed to use them.
* Jobs stack residuals twice in separate forward and gradient routines.
  `BatchEdits` and `Hooks::add_segments` both expand local edit rows and
  translate them. Only jobs coalesce compatible named edits. Only segment hooks
  handle arbitrary functions, masks, pattern captures and positional filtering.
  Job and prompt captures both separate stacked activations.

## Differences to preserve

* The planner keeps prompts in order, packs patch sites by cost with layer joins,
  and schedules gradient steps separately. A patch starts at the affected block
  and token. Baseline K/V are already observed in float32. A cached model with
  fp16 weights rounds its new K/V after the user's hooks, including for suffixes.
* A single continuation can expose a rectangular full attention pattern and use
  grouped KV heads. A stacked pass has distinct key domains. Its pattern masks
  and selected queries remain segment-local. Shared batch captures precede
  per-sequence edits. Analysis captures follow the job's edits.
* A speculative repair preserves the stored later rows for replay. Generation
  tracks the earliest stale block, confirms hooks, and truncates rejected rows.
  A final-only change cannot alter history. PromptCache owns the matching text
  and moves its KVCache through generation.
* GPU slots are local to a Gpu::Seq. Its persistent K/V, transient residuals and
  recorded operations must be addressable by the same submissions. Reading a
  prefix still mutates workspace. Joining a cached fused pass would need different
  buffer scheduling. Backward and Jacobian passes need their own saved activations.

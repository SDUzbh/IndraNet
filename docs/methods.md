# Methods and their limits

[Back to the README](../README.md)

## Walkthrough: the 2-layer induction circuit

The [quick start](../README.md#quick-start) exports the model used here
(2 layers × 4 heads, attention-only, RoPE). The transcripts show one training
run, trimmed for length. Run `build/indra` in a checkout or put `build/` on
your `PATH`. Positions, head indices and ranks start at zero.

**Which heads form the circuit?** The textbook scores (attention to t−1, to the token after the
earlier copy) stay near zero. The lag-independent two-hop score finds the circuit anyway:

```
$ indra heads induction.safetensors --seg 20 --samples 16
previous token (t-1):
      L0  0.001  0.010  0.001  0.003
two-hop induction (reader attends to r, writer at r attends to the token to copy; any lag):
  L0H2 -> L1H3   0.920
  L0H0 -> L1H3   0.916
  L0H2 -> L1H1   0.914
```

**Where does the answer appear?** Layer 1 does the induction step:

```
$ indra lens induction.safetensors --repeat-random 20 --seed 1 --pos 30
stage     p(target)  rank
embed     0.0000     114
L0.attn   0.0017     112
L1.attn   0.4076     0
```

**Who writes it?** The layer-1 heads write it directly. The parts sum exactly to the real logit difference:

```
$ indra dla induction.safetensors --repeat-random 20 --seed 1 --pos 31 --target 101 --other 99
actual 7.2142   sum of parts 7.2142   (final norm scale frozen)
L1H3                2.4083  +########################################
L1H0                2.2056  +####################################
L1H1                1.8915  +###############################
```

**How does the information move?** Corrupt the source token (position 12) and patch activations back in:

```
$ indra patch induction.safetensors --clean ... --corrupt ... --pos 31 --target 101 --other 55 --site resid_pre
              ...     12  ...     21  ...
      L0       0  1.000    0       0
      L1       0      0    0   1.000
$ indra patch ... --site heads
             H0     H1     H2     H3
      L0  0.475 -0.009  0.549  0.001
```

The source token's information sits at position 12 before layer 0 and at position 21 = 12 + 9
before layer 1. The layer-0 heads H0 and H2 carry it with a lag of 9 (0.48 + 0.55 ≈ 1).

**Can the weights alone confirm it?** No single head copies tokens, but writer→reader OV paths do:

```
$ indra circuits induction.safetensors
OV copying: fraction of tokens a head's direct path maps back to themselves (chance 0.0078)
      L0  0.000  0.000  0.008  0.000
      L1  0.000  0.000  0.000  0.000
two-head OV path copying (writer OV, then reader OV):
  L0H2 -> L1H0   0.969
  L0H0 -> L1H0   0.953
```

Five methods, two of them weight-only, agree on one mechanism: lag-9 heads (L0H0, L0H2) shift each
token's information forward, and layer-1 heads match on it and copy the answer.

## Attribution and mixed patching

`indra patch` requires equal-length token sequences. The metric at `--pos`
is the log probability of `--target`, or the target logit minus the
`--other` logit if both IDs are given. Use `--raw` to see changes in that
metric. A position names the predictor, one row before the token being scored.

Exact patching is the default. Both baselines end at the predictor and
unembed only that row. Each residual intervention replaces one position at
one block. A head intervention replaces that head's `hook_z` at all positions
through the predictor. The executor skips sites with known zero effect,
reuses the corrupted history and batches the remaining interventions, which
can start at different layers. A residual patch at position t recomputes
only positions t through the predictor from the affected block onward.

Attribution patching (Nanda 2023, Syed et al. 2023) estimates site effects
from the clean and corrupted activations and a backward pass.

```
effect ≈ (clean activation − corrupted activation) · ∂metric/∂activation   (gradient on the corrupted run)
```

This first-order estimate is exact for a metric that is affine in the
intervened activation. Nonlinearities can make it miss a large effect or
overstate a small one. `--steps N` averages gradients along the embedding
path from corrupt to clean at fractions `0/N` through `(N-1)/N`. This
integrated-gradients variant follows EAP-IG (Hanna et al. 2024). Each
additional step needs another forward and backward evaluation. `--compare`
also runs exact patching and reports agreement.

```
$ indra patch induction.safetensors --clean ... --corrupt ... --pos 31 --target 101 --other 55 \
      --site heads --method attribution --steps 8 --compare
             H0     H1     H2     H3
      L0  0.335 -0.008  0.491 -0.002
      L1  0.219  0.260  0.128  0.258
...
agreement over 8 sites: correlation 0.980, largest error 0.140 at L0 H0 (estimate 0.335, exact 0.475)
```

Agreement with exact patching on the two example models:

| Model, site | Plain (1 step) | `--steps 8` |
|---|---|---|
| Induction, `resid_pre` (80 sites) | r = 0.989, worst error 0.64 | r = 0.994, worst error 0.18 |
| Induction, heads (8) | r = 0.737, worst error 0.42 | r = 0.980, worst error 0.14 |
| Arithmetic carry, `resid_pre` (56 sites) | r = 0.971, worst error 0.89 | r = 0.977, worst error 0.47 |
| Arithmetic carry, heads (32) | r = 0.943, worst error 0.86 | r = 0.982, worst error 0.43 |

The estimates find the right sites, but their sizes are only rough. On the arithmetic carry, plain
attribution gives the carry head L0H1 0.13 where exact patching gives 0.99. With `--steps 8` it
gives 0.56 and ranks L0H1 first.

`--method mixed` verifies up to `--verify K` eligible sites ranked by absolute
estimated effect (default 10). The exact jobs reuse the attribution baselines.
The CLI marks verified entries with `*`. In [Python](api.md#analysis) use
`result["exact"]` to locate them and `result["estimate"]` to inspect the
original estimates. Other entries retain their estimates.

```
$ indra patch arith.safetensors --clean-text "58291+76834=+5" --corrupt-text "58297+76834=+1" \
      --pos 13 --target 2 --other 3 --site heads --method mixed --verify 5
* = measured by exact patching (the 5 largest estimates); other entries are attribution estimates

             H0      H1      H2      H3      H4      H5      H6      H7
      L0 -0.001   0.989*  0.132* -0.000   0.001   0.000   0.003  -0.004
      L1  0.003  -0.000  -0.007  -0.001   0.021* -0.001  -0.004   0.016*
      L2 -0.001  -0.002  -0.000   0.000  -0.005   0.003   0.013* -0.008
      L3  0.000   0.002   0.011  -0.002   0.001   0.001   0.002   0.001

the exactly measured sites' estimates were off by up to 0.855 (L0 H1: estimate 0.134, exact 0.989)
largest estimate left unverified: 0.011 (L3 H2)
```

The carry head's estimate was badly low, but it still ranked first, so it was measured exactly.
Against full exact patching, this table has a correlation of 0.999 and a largest error of 0.004.

The risk is a site whose estimate is so low that it falls below the cut. With plain attribution
and K = 3–5, that happens to induction head L0H0, estimated at 0.05 but really 0.48. `--steps 8`
ranks sites better and fixes it. Largest error against full exact patching:

| Model, site | K = 3 | K = 5 | K = 3, `--steps 8` | K = 10, `--steps 8` |
|---|---|---|---|---|
| Induction, `resid_pre` (80 sites) | 0.000 | 0.000 | 0.000 | 0.000 |
| Induction, heads (8) | 0.421 | 0.421 | 0.017 | 0.000 |
| Arithmetic carry, `resid_pre` (56) | 0.893 | 0.009 | 0.471 | 0.001 |
| Arithmetic carry, heads (32) | 0.008 | 0.004 | 0.028 | 0.012 |
| Arithmetic carry chain, `resid_pre` (60) | 0.961 | 0.006 | 0.398 | 0.014 |
| Arithmetic carry chain, heads (32) | 0.005 | 0.005 | 0.039 | 0.004 |

The output reports how far off the measured sites' estimates were and the largest estimate left
unmeasured. When the estimates were far off, unmeasured sites may be too. Exact patching (the
default) has no such risk.

`TransformerModel::run_with_gradients` and `metric_gradients` calculate activation
gradients only. A public C++ gradient callback receives the full logit
matrix. An attribution patch step seeds the gradient at the predictor and
backpropagates through earlier tokens. The backward pass uses the activation
left by an editing hook. It does not differentiate the hook function.

With `--fp16` weights, ordinary GPU activation-gradient passes use float32
multiplies. Their activations can differ from an FP16 forward pass. The
patching code keeps the clean and corrupted baselines on matching forward
paths. For device choices see [placement](architecture.md#cpu-or-gpu).

## Jacobian lens

The logit lens decodes a layer's residual stream as if it were the last layer's. The Jacobian lens
(J-lens; Gurnee et al. 2026, *Verbalizable Representations Form a Global Workspace in Language
Models*) first carries it there with the model's average Jacobian:

```
lens_l(h) = unembed(norm(J_l h)),   J_l = E[∂h_final / ∂h_l]
```

`h_l` is block l's output (`hook_resid_post`) and `h_final` the last block's. The fit follows the
paper's [reference implementation](https://github.com/anthropics/jacobian-lens). For each output
dimension, it takes the gradient of that dimension's sum over every valid target position, averages it over
the valid source positions, then over prompts. Leaving out the first 16 positions (attention
sinks) and the last one, and cutting prompts to 128 tokens, are its defaults too.

```bash
build/indra jlens-fit model.safetensors --fp16 --text-file prompts.txt --out lens.safetensors   # one prompt a line
build/indra lens model.safetensors --jlens lens.safetensors --text "..." --pos -2
python -m indranet_hf.jlens lens.pt lens.safetensors                                            # a published lens
```

- **Cost.** One prompt takes `d_model` backward passes, run in batches from one forward pass. It's slow
  on the CPU and meant for the GPU. The reference's README finds about 100 prompts usable; the paper
  uses 1,000. The CLI checkpoints every 5 minutes by default. Repeat the
  command with matching inputs to resume. In Python pass `checkpoint=`
  explicitly. With the default `skip_first=16`, a usable prompt must have
  at least 18 tokens after truncation.
  `JacobianLens::merge` joins lenses fitted on different prompts.
- **Precision.** With fp16 weights on the GPU, the backward passes' multiplies take fp16 inputs. On
  random models of 0.13B and 0.9B parameters that moved the Jacobians by about 1e-4 relative, less
  than saving them in fp16 does. `--fp32-multiplies` and `--save-fp32` avoid both.
- **Overflow.** A backward pass with a gradient beyond fp16's range is repeated in float32, so the lens
  is right but takes longer, and a matrix with a value beyond it is saved in float32. A prompt whose
  Jacobian has a NaN or an infinity is left out. `jlens-fit` reports all three. In Python, `save`
  returns the layers kept in float32 and left-out prompts give a `RuntimeWarning`; in C++ they are counted in
  `JacobianLensReport`. Gradients too small for fp16 round towards 0 with no warning.
- **Some tokens only.** `jacobian_token_vectors` computes selected rows of `W_U J_l` from
  prompts by batching backward passes across directions. With a fitted lens,
  `lens.token_vectors(model, layer, token_ids)` multiplies the selected unembedding rows
  by the stored Jacobian in one batch. Its shape is `(len(token_ids), d_model)`, preserving
  order and repeated IDs. `lens.token_vector(model, layer, token)` returns one flat vector.
- **Limits.** J is one linear map per layer, averaged over contexts, and a Jacobian only describes small
  changes. The tests check that it is the average Jacobian, against PyTorch's autograd. They don't
  check that its readout is meaningful on your model: compare it with the logit lens. Published
  results disagree on small models.

## Approximations and limits

- **DLA** freezes the final norm's scale and decomposes the logit or logit
  difference before any final softcap. It requires an additive residual
  stream. Post-norm models are unsupported. With sandwich norm it attributes
  whole attention layers, since per-head outputs pass through a norm.
- **Weight-based tools** fold each norm's weight into the adjacent matrices but ignore its scale
  and centering. Q/K composition ignores RoPE's position-dependent rotation (the tool prints a
  note). Compare composition scores with the printed random baseline, not against zero.
- **Head scores** use random repeated sequences, as is standard for finding induction heads.
- **Patching** reports `effect = patched - corrupt` and `values = effect / gap`
  where `gap = clean - corrupt`. The gap must be finite and its magnitude
  must exceed `1e-5 * max(1, abs(clean), abs(corrupt))`. Otherwise
  `PatchResult::normalized()` returns false, `values` contains NaNs and
  the CLI shows raw effects. A small gap amplifies rounding, including
  differences between a single-row readout and a full matrix product.
  A dot in the CLI table marks a missing site such as `mlp_out` in an
  attention-only block.
- **Attribution patching** can miss or misrank sites. Mixed patching verifies
  only the selected entries. Use exact patching to check sites below the cutoff.
- **Mean ablation** replaces a head's output with its average over *reference* sequences: per
  position when they match the input's length, otherwise one pooled mean. It never averages over
  the input being tested. That would copy later tokens into earlier positions and break causality;
  earlier versions did this and could misjudge head importance by several times. Pass references
  with `--reference-file` (one per line), `--reference-text`, `--reference`, or
  `--reference-random N` (only meaningful for models trained on random tokens). In C++, see
  `head_means` and `ablate_head`. `ablate` measures next-token loss over the whole sequence, so for
  formats with unpredictable parts (like the arithmetic prompts) the per-head numbers include that
  noise.
- **Batching.** The CLI patch command takes one clean and corrupted pair.
  The engine batches sites internally. For multiple prompts, the public
  `logit_lens_batch` and `direct_logit_attribution_batch` calls accept one
  predictor per prompt. Use [`run_batch`](api.md#batches-and-prefixes) for
  custom captures and interventions.

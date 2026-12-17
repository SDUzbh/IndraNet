# Sparse autoencoders and transcoders

[API](api.md#sparse-models) · [Python training](../python/indranet/sparse/) · [C++ interface](../include/tfi/sparse.h)

An SAE learns to reconstruct one activation. A transcoder learns to predict a
block's MLP output from the input handed to that MLP. Both models learn a
sparse set of features while the source transformer stays frozen.

| Model | Input | Target |
|---|---|---|
| `SAE(d_in, width, k, hook=...)` | Named activation | Same activation |
| `Transcoder(d_model, width, k, layer=i)` | `blocks.i.hook_mlp_in` | `blocks.i.hook_mlp_out` |

The two MLP hooks include the transformer's own normalization at the
boundaries defined by the block. Use the input as captured. Applying another
RMSNorm changes the learning problem. Attention-only blocks lack these hooks.

## Train and export

[Install the Python package and build TFI](api.md#build). This small example
checks the whole path with a random transformer. For research use a trained
source model, a representative stream of tokenized text and disjoint evaluation
prompts. The same training calls accept a native `tfi.TransformerModel` in place of
`source`.

```python
import torch
from indranet import DecoderLM
from indranet.export import export_model
from indranet.sparse import SAE, Transcoder

torch.manual_seed(7)
source = DecoderLM.from_preset("tiny").eval()
export_model(source, "tiny.safetensors")
d = source.cfg.d_model
prompts = torch.randint(0, source.cfg.vocab_size, (32, 12)).tolist()

sae = SAE(d, width=4*d, k=8, hook="blocks.0.hook_resid_mid")
tc = Transcoder(d, width=4*d, k=8, layer=0)
for learner, name in [(sae, "sae"), (tc, "transcoder")]:
    train = learner.fit(source, prompts[:24], batch_size=48, calibrate=True)
    heldout = learner.evaluate(source, prompts[24:])
    print(name, train, heldout)
    learner.export(name + ".safetensors")
```

Training uses PyTorch on the learner's device. Move the learner with
`.to("mps")` or `.to("cuda")` before constructing an optimizer if needed.
When the source is a native model, TFI can collect activations on Metal.
The training package works without the native extension.

- Each pass takes an iterable of unpadded token ID sequences. The stream
  preserves prompt order. Shuffle the training data upstream when desired.
  `prompt_batch_size` (default 8) bounds prompts per forward pass.
  `batch_size` (default 1024) bounds rows per optimization step, including
  a final partial batch. A very long prompt still needs its full context.
- Use `rows="all"` for every real token or `rows="last"` for the last
  token of each prompt. The latter trains on predictor positions only.
  Q, K, V and Z are flattened in head order per token. Use the actual
  number of heads times head width. Key and value heads can be fewer
  than query heads. Attention patterns have variable width and are excluded.
- `calibrate=True` sets fixed input and target centers and global RMS scales
  from the first batch. Use at least two nonconstant rows. For a larger
  calibration sample call `learner.calibrate(x, y)` before training. The
  default is no calibration. Calibration is folded into export, so pass
  raw hook values to TFI.
- `fit` performs one streaming pass with Adam at `lr=3e-4` by default.
  Pass the same `optimizer=` over successive passes to keep optimizer state.
  Set calibration once. Use the standard PyTorch model and optimizer
  `state_dict()` APIs for training checkpoints. Record the constructor
  arguments alongside them. The native export is an inference file.
- The encoder keeps at most `k` positive scores per row. Lower feature indices
  win exact ties. The decoder columns are normalized after each optimizer
  step. Optional `aux_weight` adds a loss for reconstructing the detached
  residual with features inactive for `dead_after` batches (default 100).
  This loss is off by default. Inactivity counters reset each pass.
- `fit` reports pre-update metrics over the pass. Use `evaluate` for the
  frozen result. Both return row and batch counts, MSE in original units,
  explained variance (one minus total squared error divided by total
  centered target energy, or `None` for constant targets), mean positive
  features per row and the count of unused features.

For already captured matrices, call `fit_batches(learner, pairs)` and
`evaluate_batches(learner, pairs)` from `indranet.sparse`. Each pair holds
two PyTorch matrices with aligned rows. For an SAE, pass `(x, x)`.
`activation_batches(source, prompts, learner)` exposes the same stream for
custom training loops. The learner supports `encode(x)`, `decode(z)`,
`learner(x)` and `feature_delta(index, amount)`.

## Edit a feature in the original transformer

This example continues from the training example. It removes one feature
only at the last prompt token. TFI loads the sparse file independently of
the transformer. Check the hook names, layer, width and source checkpoint
when reusing a file.

```python
import tfi

model = tfi.TransformerModel.load("tiny.safetensors")
sparse = tfi.SparseModel.load("transcoder.safetensors")
tokens = prompts[-1]
_, cache = model.run_batch([tokens], names=[sparse.input_hook],
                           logits="none", rows="last")
x = cache[0][sparse.input_hook]
z = sparse.encode(x)
j = int(z[0].argmax())
delta = sparse.feature_delta(j, -float(z[0, j]))
edit = tfi.Intervention("add", delta, rows=[-1])
clean = model.forward(tokens, last_only=True)
changed = model.forward(tokens, last_only=True, hooks={sparse.output_hook: edit})
print(j, float(abs(changed - clean).max()))
```

For a donor swap use `donor_z[0, j] - z[0, j]` as the amount. Adding the
decoder direction times this difference preserves the original reconstruction
error. Replacing the entire output with `sparse.reconstruct(x)` instead
measures the impact of the approximation. For a zero feature the ablation is a
no-op. Verify a feature's causal role by comparing the edited logits with
controls on held-out prompts. Reconstruction alone cannot establish that role.

## File format and runtime

A sparse safetensors file has a `sparse` metadata string encoding a JSON object
with `version` 1, `kind` (`sae` or `transcoder`), `input_hook`, `output_hook`,
`d_in`, `d_out`, `width` and `k`. The four tensors are `encoder.weight`
(width × d_in), `encoder.bias` (width), `decoder.weight` (d_out × width)
and `decoder.bias` (d_out). Biases are FP32. The default export stores FP32
matrices. Use `dtype="float16"` to reduce file size. Rounding can change
membership near the top-k cutoff. Nonfinite exports are rejected.

### Choosing inference precision

`tfi.SparseModel.load(path)` keeps both matrices in FP32. To reduce resident
memory, use `tfi.SparseModel.load(path, fp16=True)` or
`tfi::SparseModel::load(path, tfi::WeightFormat::fp16)`. This choice is
independent of the export dtype. A matrix containing any value outside
±65,504 stays in FP32. Biases, accumulators and results are always FP32.
Loading processes one incoming matrix at a time and can temporarily hold a
full FP32 copy of that matrix. The decoder is transposed once to store each
feature direction contiguously.

The Python property `fp16` gives the requested storage mode. `weight_bytes`
counts the actual bytes of matrix and bias values, including any FP32
fallbacks. The corresponding C++ getters are `weight_format()` and
`weight_bytes()`.

### Placement and batching

The [device setting](settings.md) controls the encoder projection and
dense decoder product. `cpu` uses FP32 arithmetic even with half weights.
`gpu` sends both products to the GPU for any nonempty input. The default
`both` uses the GPU when available if either the input row count reaches
`placement.gpu_min_rows` or the rows times the matrix element count reach
`placement.gpu_row_work_fp16` or `placement.gpu_row_work_fp32` for that
matrix. In `both` mode the CPU handles unavailable or failed GPU products.
Placement uses the whole input before it is split into batches.

With half weights, GPU products round the input to FP16. Inputs outside
the FP16 range trigger FP32 input arithmetic for that batch. The Python
property `half_counts` gives the number of GPU half-precision runs and
the number that needed this fallback. Rounding can change the winning
features when scores are close. Use CPU FP32 for a reference comparison.

- `encode` returns dense feature rows. `reconstruct` keeps only a bounded
  batch of encoder scores and reads at most `k` decoder rows per input.
  Top-k selection and sparse reconstruction run on the CPU in every mode,
  sharing groups of rows across up to `cpu.threads` workers.
- `decode` uses a dense matrix product, so signed edits and more than
  `k` nonzero features per row are supported. With half weights, GPU
  `decode(encode(x))` rounds the encoded scores again. Sparse
  `reconstruct(x)` uses their FP32 values directly.
- `batching.max_rows` (default 1,024) bounds encoder batches and GPU dense
  decoding batches. A batch uses at most 64 MiB per temporary score matrix
  or GPU input/output slot, or one row if that row alone is wider. The
  `gpu.chunk_flops` limit can reduce the batch further. This bound excludes
  the caller's input, returned arrays, weights and per-thread scratch.
  A single-batch `encode` reuses the score matrix as its output.
  `feature_delta` reads one decoder row on the CPU.

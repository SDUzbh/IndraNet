# Probes on transformer activations

[API](api.md#probes) · [Python training](../python/indranet/probe/) · [C++ inference](../include/tfi/probe.h)

A probe predicts a label or value from a named activation. Fit it on training
examples and evaluate on separate prompts. High accuracy shows that the
probe can read the information at that hook. To test whether the transformer
uses it, follow up with a [causal intervention](methods.md).

| Probe in `indranet.probe` | Target | One output row |
|---|---|---|
| `LinearProbe(d_in, n_classes, input_hook=...)` | Integer class ID | One logit per class |
| `RegressionProbe(d_in, d_out=1, input_hook=...)` | Scalar or vector | `d_out` predicted values |
| `CentroidProbe(d_in, n_classes, input_hook=...)` | Integer class ID | One score per class |

Use two classes for binary logistic regression. Class IDs start at zero.
For a centroid `m`, the score is `2 x·m − ‖m‖²`. Maximizing this score chooses
the nearest mean because the omitted term `−‖x‖²` is the same for every class.

## Fit on labeled prompts

[Install IndraNet](api.md#build) with PyTorch. This example uses a random
transformer to demonstrate the data flow. The target is the first token's
parity, read at the final position of each prompt.

```python
import torch
from indranet import DecoderLM
from indranet.probe import LinearProbe

torch.manual_seed(7)
source = DecoderLM.from_preset("tiny").eval()
prompts = torch.randint(0, source.cfg.vocab_size, (128, 6)).tolist()
labels = [p[0] % 2 for p in prompts]
probe = LinearProbe(d_in=source.cfg.d_model, n_classes=2,
                    input_hook="blocks.0.hook_resid_post")
optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)
for _ in range(3):
    probe.fit(source, prompts[:96], labels[:96], batch_size=32, optimizer=optimizer)
print(probe.evaluate(source, prompts[96:], labels[96:]))
probe.export("parity.safetensors")
```

`source` can also be a native `tfi.TransformerModel`. Only the probe learns.
To train on a GPU, move the probe to its PyTorch device before creating the
optimizer. The Python training package works without the native extension.
Each pass reads unpadded token sequences and their labels in the same order.
`prompt_batch_size` bounds prompts per source forward pass. `batch_size`
bounds labeled rows per probe update. A final partial batch is included.

| Row selection | Class labels per prompt of length T | Regression targets per prompt |
|---|---|---|
| `rows="last"` (default) | One ID | One scalar or a vector of length `d_out` |
| `rows="all"` | T IDs | T scalars or a `(T, d_out)` matrix |

Select the same hook, token positions and feature order at inference. For
attention Q, K, V and Z, flatten the heads of each token in head order.
Attention patterns vary in width with sequence length and are excluded.

## Fit on saved activations

Use `fit_batches(probe, batches)` and `evaluate_batches(probe, batches)` with
iterables of `(x, y)` tensors. Inputs have shape `(N, d_in)`. Supply class IDs
as `(N,)`, regression values as `(N, d_out)`, or scalar targets as `(N,)`.
`activation_batches(source, prompts, labels, probe, ...)` yields the same
pairs from a transformer. Regenerate a consumed iterator for each new pass.

`fit_batches` and `evaluate_batches` return `ProbeMetrics(rows, batches, loss,
accuracy)`. Linear classification uses cross-entropy. Regression reports mean
squared error across all output elements and `accuracy=None`. Training metrics
use predictions from before each update. By default each training call creates
an Adam optimizer with `lr=1e-3`. Pass an optimizer to keep its state across passes.

Centroid fitting sums each class in FP64 on the CPU in one pass, including
when the probe lives on a GPU. It takes no optimizer. Every class must appear
at least once. If a class is missing, the previous fit stays intact. Both
metrics are `None` during fitting. Use a separate evaluation pass to compute
cross-entropy and accuracy after the means are known.

## Run exported weights

With the [native bindings](api.md#build), the previous example continues as follows.

```python
import tfi

native = tfi.ProbeModel.load("parity.safetensors")
with torch.no_grad():
    _, cache = source.run_with_cache(torch.tensor(prompts[96:]), names=[native.input_hook])
    rows = cache[native.input_hook][:, -1].contiguous()
scores = native.predict(rows.numpy())
classes = scores.argmax(axis=1)
```

The version 1 safetensors file stores `linear.weight` with shape
`(d_out, d_in)`, `linear.bias` with shape `(d_out,)` and a `probe` JSON metadata
entry with `version`, `kind`, `input_hook`, `d_in` and `d_out`. Export with
`dtype="float16"` to round matrix entries on disk. Loading with `fp16=True`
requests half-precision matrix storage in memory. Biases stay FP32.
Native prediction uses the same CPU, GPU and automatic placement rules as
the [sparse encoder](sparse.md#choosing-inference-precision). In Python,
`native.weight_bytes` reports actual storage and `native.half_counts` reports
the number of half-precision GPU runs and fallbacks.

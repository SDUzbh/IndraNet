# Testing and CI

[Back to the README](../README.md)

## What is checked

- **Golden tests** ([test_golden.py](../python/tests/test_golden.py)) compare the C++ logits,
  activations, metric gradients and Jacobian lens matrices with PyTorch. The grid combines two
  norms, three norm placements, five positional encodings and three MLP choices. Extra cases
  cover GQA/MQA, sliding windows, softcaps, parallel residuals, RoPE scaling, per-layer
  overrides and presets. [tfi_golden](../tests/golden.cpp) checks each tensor's maximum
  absolute error divided by `max(1e-6, max_abs(reference))` against a tolerance of `1e-4`.
  Separate tests load float16 and bfloat16 exports with both fp32 and fp16 weights.
- **Hugging Face golden tests** (`python/tests/test_hf.py`, with `transformers` installed) build a
  tiny random model of each supported family, convert it, and check the engine reproduces
  transformers' logits and every layer's residual stream, from float32 and bf16 checkpoints.
- **Tokenizer tests** (also `test_hf.py`) check that tokenizers trained
  by Hugging Face's `tokenizers` library give the same ids in tfi on varied text (scripts, emoji,
  whitespace runs, decomposed accents, special tokens), with and without special tokens. The C++
  unit tests check UTF-8, NFC / NFD, the split-pattern regex and the BPE rules on their own.
- **Analysis and gradient tests** check causality, hooks and numerical invariants on
  random models. DLA parts must sum to the logit difference, and the last logit-lens
  stage must equal the model output. Tests compare composition scores with direct
  matrix products and gradients with finite differences. They check batched patching,
  ablation and reference means against individual passes. Attribution must match
  exact patching for a site with a linear effect. Mixed patching verifies the top-K
  estimates and reproduces exact patching when every site is verified. Baseline
  metrics must match a last-row pass ending at the predictor, even with a suffix.
  Lens tests compare token IDs, probabilities and ranks across chunk boundaries,
  including single-row chunks of a larger matrix product. Projection tests check
  every logit and callback count for groups with short direct-product tails.
  A failed consumer must propagate its error without replay. Capture tests compare
  edited full stores with explicit hooks and selected rows with full activations.
  Two-hop scores are checked against explicit sums over
  intermediate tokens, including tied pairs. Paired patch readouts are checked
  against full logits with softcaps, identical token IDs and both weight formats.
- **GPU tests** compare resident passes with CPU and per-layer execution across
  [the GPU model configurations](../tests/unit/common.h), including post-norm
  and per-layer sizes. They compare batched gradients, attribution and mixed patching
  with CPU results. Uneven chunks check DLA components, fitted token vectors,
  last-position logits, gradient callback order and gradient values against
  CPU references. Vocabulary tests hold a readout open until the next fill,
  compare all logits with one and two output buffers, and check callback
  counts after preparation, submission and readout failures. Attention tests
  cover long sequences, tiled and split-key
  kernels, and neural accelerators where available. `run_with_gradients` checks
  every reported activation and gradient with and without editing hooks.
- **Cache and generation tests** ([analysis.cpp](../tests/unit/analysis.cpp)) compare
  batched suffixes against whole prompts and check shared prefix reads, selected capture
  rows, layer joins, stale-tail rejection, repair and replay. They compare greedy speculative
  decoding with ordinary generation and check sampled distributions, hooks and traces.
  A staggered batch tests explicit stops, optional EOS and the length limit
  against single-stream decoding, including trace probabilities after edits.
- **fp16 tests** ([fp16.cpp](../tests/unit/fp16.cpp)) cover round trips, nearest-even
  rounding and hardware conversion on arm64. They compare forward and backward
  passes with a float32 model built from the same rounded weights. GPU tests check
  bitwise agreement for batched passes and gradients under matching multiply
  precision. Analysis tests also run with fp16 weights.
- **Jacobian lens tests** compare stacked pullbacks with one direction at a time
  and GPU results with CPU results. They verify checkpoint resumption, merging,
  handling of NaNs, counted fp16 fallbacks and agreement with the logit lens when
  the Jacobian is the identity.
- **Sparse model tests** check feature selection and ties, frozen-source
  training, calibration, activation row alignment and reconstruction metrics
  in [PyTorch](../python/tests/test_sparse.py). The bindings compare both
  export precisions and single-feature edits. [C++ tests](../tests/unit/sparse.cpp)
  exercise the file format and both sparse and dense decoding.
- **Probe tests** check classification and regression metrics, centroid fitting
  and label alignment for unequal prompt lengths in [PyTorch](../python/tests/test_probe.py).
  The [bindings tests](../python/tests/test_tfi.py) compare captured rows and exported
  predictions with PyTorch. [C++ tests](../tests/unit/probe.cpp) cover malformed
  files, chunked prediction, concurrent calls and GPU half-precision fallback.
- **Layer checks** run [check_layers.py](../tools/check_layers.py) as the CTest test `layers`
  when CMake finds Python. CI also links each layer on its own to enforce the
  [dependency rules](architecture.md#how-the-layers-are-checked).

## Tests

Run these commands from the repository root. The C++ suite needs a C++20
toolchain. For the Python suite, use Python 3.9 or newer and CMake 3.21 or newer.

```bash
make test
python -m pip install -e "python[dev]"
python -m pytest
```

Pytest collects tests from `python/tests`, `examples` and `algo/tests`. The
[commitment tests](../algo/tests/test_commit.py) check the search against full
curves and uncached transfers without using private panels. The golden tests build
the engine and CLI with make. The bindings tests run `make python` using the
active interpreter and skip if CMake or nanobind is missing. The Hugging Face
comparisons skip cases that require unavailable packages or model classes.

The [C++ runner](../tests/unit/main.cpp) accepts five groups. Each has a
corresponding source file in `tests/unit/`.

| Group | Covers |
|---|---|
| `core` | JSON, settings, safetensors, tokenizer, tensors, math, planner, attention and sampler |
| `analysis` | Hooks, caches, batching, generation, logit lens, DLA, patching, ablation and circuits |
| `grad` | Finite differences, attribution and mixed patching, pullbacks and Jacobian lens |
| `fp16` | Conversion, weights, KV precision and analysis invariants with fp16 weights |
| `gpu` | Backend selection, chunking, placement and, with a device, GPU kernels, cached passes, gradients and retries |

```bash
make test GROUPS=gpu,fp16
make test GROUPS=analysis FILTER="cached layer join"
build/tfi_tests --list --filter attention
python -m pytest python/tests/test_hf.py
```

`FILTER` matches a case-sensitive substring of the test name. A selection with
no matches exits with an error. To run the CMake suite, configure the top-level
project with tools enabled (the default for a standalone build).

```bash
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake --parallel
ctest --test-dir build-cmake --output-on-failure
ctest --test-dir build-cmake -R unit_gpu
```

## CI and releases

[CI](../.github/workflows/ci.yml) runs on pushes to `main`, on pull requests,
by manual dispatch and from the release workflow.

- **cpp** builds with make and CMake on Linux (GCC and Clang) and macOS 26
  (Clang). The make build uses `-pedantic -Werror`, with a GCC exception for
  `maybe-uninitialized`. CMake also checks layer linkage with `-DTFI_CHECK_LAYERS=ON`.
- **sanitizers** runs C++ unit tests and `python/tests/test_golden.py` (including
  CLI tests) under AddressSanitizer and UndefinedBehaviorSanitizer on Linux.
  A separate ThreadSanitizer build runs the C++ suite with `TFI_THREADS=8`.
- **python** runs pytest on Python 3.9 and 3.12 on Linux and macOS 26, then
  trains and exports an induction model and runs `indra heads` and `indra circuits`.

The [release workflow](../.github/workflows/release.yml) checks the version in
[python/pyproject.toml](../python/pyproject.toml). Commit the version change
and tag that commit with `v` followed by the exact version string. For example,
if the version is `0.2.0`, run the following commands to publish it.

```bash
git tag v0.2.0
git push origin v0.2.0
```

After the version check and CI pass, the workflow publishes a GitHub Release
with archives for Linux x86-64 and macOS arm64 containing `indra`, `libtfi.a`,
headers, the README and `docs/`. It also builds the **indranet** wheel and
sdist from `python/`. The **tfi** bindings are a separate package built from
the [root project](../pyproject.toml) with `python -m pip install .`.
Tags containing a hyphen, such as `v0.2.0-rc1`, become pre-releases.

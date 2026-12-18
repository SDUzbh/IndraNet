# IndraNet

[![CI](https://github.com/SDUzbh/IndraNet/actions/workflows/ci.yml/badge.svg)](https://github.com/SDUzbh/IndraNet/actions/workflows/ci.yml)

IndraNet is a toolkit for studying how decoder-only transformers make predictions.
Inspect attention heads, patch activations and measure how those changes affect
the next token or a generated sequence.

Run `indra` from the command line or use the `tfi` library in
[C++](docs/api.md#c-api) or [Python](docs/api.md#python-bindings).

## Quick start

Train a two-layer transformer on repeated token sequences, then find the pairs
of attention heads that help it copy the next token.

Run from the repository root with Make, a C++20 compiler and Python 3.9+.
The default macOS build requires macOS 26 and its SDK or newer.

```bash
make build/indra
python -m pip install "torch>=2.1" numpy
python examples/induction_heads.py --export induction.safetensors
build/indra heads induction.safetensors
```

Look for **two-hop induction** in the output. A score near 1 means that
following attention through both heads usually leads back to the correct
source token. The [induction walkthrough](docs/methods.md) shows how to
test the pair's role with activation patching.

To use an existing model, [convert a Hugging Face checkpoint](python/indranet_hf/README.md).
Run `build/indra --help` for the full command list.

## Documentation

- **API** · [Build and install](docs/api.md#build) · [Hooks](docs/api.md#hook-shapes) · [Batching and prefix reuse](docs/api.md#batches-and-prefixes)
- **Models** · [Train and export with PyTorch](python/README.md) · [Linear probes](docs/probes.md) · [Sparse autoencoders and transcoders](docs/sparse.md) · [File formats and tokenizers](docs/models.md)
- **Examples** · [Interpretability methods](docs/methods.md) · [Arithmetic](examples/arithmetic/README.md) · [Text generation](docs/generation.md)
- **Engine** · [Architecture](docs/architecture.md) · [Settings](docs/settings.md) · [Benchmarks](tools/bench/README.md) · [Testing](docs/testing.md)

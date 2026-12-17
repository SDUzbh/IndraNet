# Model files and tokenizer

[Back to the README](../README.md)

## File formats

Models built in PyTorch with the [indranet package](../python/README.md) are exported in one file:

```python
from indranet import DecoderLM
from indranet.export import export_model

model = DecoderLM.from_preset("attn_only_2l").eval()
export_model(model, "model.safetensors")                       # FP32
export_model(model, "model-f16.safetensors", dtype="float16")
export_model(model, "model-bf16.safetensors", dtype="bfloat16")
```

The example exports an untrained model in three formats. File format and
execution precision are separate choices. The default loader widens FP16
and BF16 values to float32. Widening preserves the stored values but cannot
recover precision lost at export. Use `--fp16`, `WeightFormat::fp16` or
`tfi.TransformerModel.load(path, fp16=True)` to request FP16 weights in memory.
Loading BF16 in that mode converts it to FP16. Very small values can round
and out-of-range matrices stay in float32. Norm scales and biases remain float32.

The CPU computes in float32. With FP16 weights, eligible GPU operations
round inputs to FP16 and accumulate matrix products in float32. Ordinary
activation gradients use float32 multiplies. [Jacobian lens fitting](methods.md#jacobian-lens)
has its own precision controls. An overflowing GPU run retries in float32.
This adds work and can change rounding. The CLI reports these retries.
In C++, use `HalfWatch` to measure a computation. In Python, subtract the
before and after values of `m.half_counts`, a cumulative pair of run and
fallback counts.

The KV cache of an fp16 model holds its keys and values in fp16 too. A value beyond fp16's range
(above 65,504 in size) can't be kept: it is cut off to ±65,504, which can change the output by far
more than rounding. Ordinary models rarely get there, but models without norms, models with outlier
activations, or a hook scaling `hook_k` or `hook_v` can. `KVCache::clamped()` (Python:
`KVCache.clamped`) counts the values at that limit. `indra generate` prints a warning when it isn't
0, and Python's `generate` and `generate_batch` give a `RuntimeWarning`.
Use `--fp32` for float32 cache storage. Exact patch jobs use the observed
float32 K/V from the baseline even when the model uses FP16 weights.

The engine memory-maps model files. A page-aligned matrix in the requested
type can be used directly, including by Metal. The Hugging Face converter
aligns matrices on 16 KiB boundaries. For FP16 inference, matching
`--dtype float16` at conversion with `--fp16` at load avoids conversion of
those matrices. BF16 matrices require conversion. Memory-mapped pages still
contribute to resident memory as the model reads them.

## Converting Hugging Face checkpoints

Check the converter's [supported model types](../python/indranet_hf/README.md#supported-models)
against `model_type` in the checkpoint's `config.json`. Local conversion
needs NumPy with `python/` on the import path. Hub downloads also need
`huggingface_hub`. From the repository root, the following commands use a local folder.

```bash
PYTHONPATH=python python -m indranet_hf path/to/checkpoint --config-only
PYTHONPATH=python python -m indranet_hf path/to/checkpoint model.safetensors
build/indra info model.safetensors
```

## Text input

Tokens are ids: `--tokens 5,17,3`, or `--repeat-random L` for a random segment repeated twice. Or
pass `--text "..."` (`--clean-text` / `--corrupt-text` for `patch`):

- **Converted files with a tokenizer** use the stored pipeline. Its
  post-processor determines which special tokens are inserted. Use
  `--no-special-tokens` or `m.tokenize(text, False)` to skip insertion.
  Inspect IDs with `build/indra tokenize model.safetensors --text "Hello"`.
- **indranet models exported with a vocabulary** (`export_model(model, path, vocab=[...])`): each
  step takes the longest matching vocabulary entry.

`--target` and `--other` also accept a token's text, and all output shows tokens as text. Run
`build/indra --help` for every option.

The engine's tokenizer reads `tokenizer.json`, and implements what these models use:
- BPE with merges, byte fallback, `ignore_merges` and unknown tokens;
- the NFC, NFD, Replace and Prepend normalizers;
- the ByteLevel, Split (regex or string, every behavior), Metaspace and Digits pre-tokenizers;
- added and special tokens;
- the template, ByteLevel, Roberta and Bert post-processors.

For unsupported tokenizers (including Unigram, WordPiece and NFKC), the
converter warns and omits the tokenizer. If it can still store a vocabulary,
`--text` uses longest match. Check `m.has_tokenizer` and `m.vocab` in Python.
With neither, or with `--no-vocab`, pass token IDs. Use IDs also when exact
tokenization matters and the source tokenizer uses unsupported features.
The engine's Unicode data is version 13.0, so newer characters can split differently.

Decoding (`generate`'s output, `TransformerModel::decode`) is worked out from the same pipeline: byte-level
tokens become their bytes, SentencePiece-style tokens get their spaces and `<0xNN>` bytes back, and
added tokens are their text. This gives what Hugging Face's decoders give for these models.

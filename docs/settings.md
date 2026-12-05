# Settings

[Back to the README](../README.md)

The engine's tunable parameters: the thresholds that choose between the CPU and the GPU, how many rows a batched
pass stacks, how GPU work is chunked, and the CPU's tile sizes. Every one is a number. They choose where and in what
batches work runs, never what it computes: a different value makes a command faster or slower and moves its results
at most by the CPU's and GPU's rounding (about 1e-3 relative with fp16 weights, much less with float32). Settings
that change results on purpose, such as `--fp16`, stay flags of their own.

Most defaults were tuned on an M5 Pro. On another machine, other values may be faster: put them in a config file
instead of editing the code. `build/tfi_tune` (in [tools/bench](../tools/bench/README.md), with the benchmark
`build/tfi_bench`) searches them on your machine and models and writes the fastest to your config file.

## Where the values come from

Lowest precedence first; each source overrides only the keys it sets:

1. the defaults, which [`config/tfi.json`](../config/tfi.json) lists;
2. the user's file, `$XDG_CONFIG_HOME/tfi/config.json`, else `~/.config/tfi/config.json`;
3. a file named in the `TFI_CONFIG` environment variable, for one project or one machine;
4. the environment: `TFI_THREADS` sets `cpu.threads`;
5. the API and the command line: `set_setting` (C++), `tfi.set_settings` (Python), `indra --set KEY=VALUE,...`, and
   the calls and flags that set one setting (`set_num_threads`, `--threads`).

The files and the environment are read at first use (`reload_settings` reads them again). An unknown key, a value
that isn't a number, a fraction for a whole-number setting, or a value out of range is an error that names the file
and the key, so that a typo can't silently do nothing.

A file holds sections of keys, and needs only the keys it changes:

```json
{
  "schema": 1,
  "placement": { "gpu_min_rows": 128 },
  "patching": { "batch_rows": 2048 }
}
```

`"schema"` is optional (1 if given), and an `"about"` object (notes, such as what a tuner measured on) is not read.

```bash
indra config                    # every setting, its value and which source set it
indra config --changed          # only those that differ from the defaults
indra config --json > ~/.config/tfi/config.json    # the values in effect, as a config file
indra patch model.safetensors ... --set placement.gpu_min_rows=128,patching.batch_rows=2048
```

```python
tfi.settings()                  # {key: {value, default, min, max, source, help}}
tfi.set_settings({"placement.gpu_min_rows": 128})
tfi.reset_setting("placement.gpu_min_rows")
```

In C++, `tfi/settings.h`: `settings()`, `setting(key)`, `set_setting(key, value)`, `reset_setting(key)`,
`reload_settings()`, `settings_json(only_changed)`.

## Every setting


### placement

| Key | Default | Range | What it does |
|---|---|---|---|
| `placement.gpu_min_rows` | 256 | 1 to 1e+12 | Passes and linear layers with at least this many rows use the GPU (smaller ones are faster on the CPU), fewer for models with large layers (gpu_row_work_fp16, _fp32). GPU-only mode: 1. |
| `placement.gpu_row_work_fp16` | 1e+09 | 0 to 1e+18 | ... a pass with fp16 multiplies uses the GPU from the rows whose product with one layer's weights reaches this, if fewer than gpu_min_rows. |
| `placement.gpu_row_work_fp32` | 1e+09 | 0 to 1e+18 | ... the same with float32 multiplies (fp32 weights, gradient passes). |
| `placement.gpu_unembed_rows_fp32` | 1000000000 | 1 to 1e+12 | Batched passes with float32 multiplies unembed on the GPU from this many rows (fp16: the rule above; a single pass that runs on the GPU always does). The CPU measured faster: off by default. |
| `placement.gpu_min_work` | 6e+10 | 0 to 1e+18 | A command uses the GPU only if the multiply-adds of its GPU-sized batches (rows x layers x each layer's weights; a gradient run counts 3 passes) reach this; below it the CPU finishes before the GPU would repay its start-up. GPU-only mode: 0. |
| `placement.single_pass_layer_weights` | 3e+06 | 0 to 1e+15 | Once the GPU is running, a single pass goes to it from 2 rows when a layer holds this many weights. |
| `placement.single_pass_row_work` | 5e+07 | 0 to 1e+18 | ... or when its rows x a layer's weights reach this. |
| `placement.decode_weights` | 3e+08 | 0 to 1e+15 | A generated token's pass goes to the GPU when the model's blocks hold at least this many weights (reading them then takes the CPU longer than the GPU's whole pass). |
| `placement.gpu_start` | 1 | 0 to 1 | 1 (auto): a model whose blocks hold at least decode_weights weights starts the GPU at its first pass that the GPU would take once running (a loop of short prompts then runs there from the start; the start costs 0.15 to 0.45 s once per process). 0: only a pass whose work repays the start starts it. |

### patching

| Key | Default | Range | What it does |
|---|---|---|---|
| `patching.batch_rows` | 1024 | 1 to 1e+09 | Rows stacked into one pass by residual-stream patching. Builds without a BLAS (whose multiply is no faster on more rows) use 1. |
| `patching.head_batch_rows` | 1024 | 1 to 1e+09 | Rows stacked into one pass by head patching. Builds without a BLAS use 1. |
| `patching.ablation_batch_rows` | 256 | 1 to 1e+09 | Rows stacked into one pass by ablation and reference means. Builds without a BLAS use 1. |
| `patching.shared_batch_rows` | 512 | 1 to 1e+09 | Exact patching fills a batch whose layer leaves room with the next layers' sites (each pass joining at its layer), up to this many rows: fewer than a one-layer batch, so that enough batches run side by side. |
| `patching.gradient_batch_rows` | 256 | 1 to 1e+09 | The most rows stacked into one gradient run by attribution patching (it aims for 8 batches, each at least a GPU batch). |

### batching

| Key | Default | Range | What it does |
|---|---|---|---|
| `batching.max_rows` | 1024 | 1 to 1e+09 | run_batch (tfi/batch.h) stacks prompts into passes of up to this many rows; a longer prompt runs alone. |
| `batching.logits_bytes` | 335544320 | 1 to 1e+15 | ... and, keeping every row's logits, of at most this many bytes of them (rows x vocabulary x 4). |

### memory

| Key | Default | Range | What it does |
|---|---|---|---|
| `memory.capture_pool_bytes` | 4294967296 | 0 to 1e+15 | Memory given back by recycle (tfi/tensor.h; the Python bindings give back the arrays of activations they returned) kept mapped for later captures of the same size, at most this many bytes. 0: freed at once. |

### gpu

| Key | Default | Range | What it does |
|---|---|---|---|
| `gpu.chunk_flops` | 1.5e+12 | 1 to 1e+18 | GPU work goes in chunks of at most this many floating-point operations (about 0.25 s on an M5 Pro); a failed chunk runs again on its own. |
| `gpu.commit_linears` | 8 | 1 to 1e+12 | A GPU pass commits a command buffer every this many linear layers, so that the GPU starts on the first while the CPU encodes the rest. |
| `gpu.circuits_run_bytes` | 536870912 | 1 to 1e+15 | The circuits computations on the GPU keep each run's inputs under this many bytes, splitting the work into several runs if needed. |

### cpu

| Key | Default | Range | What it does |
|---|---|---|---|
| `cpu.threads` | 0 | 0 to 1000000 | Threads for the independent passes of patching, ablation and means, and for the CPU's linear layers and attention. 0: every core. |
| `cpu.direct_max_rows` | 16 | 0 to 1000000 | Linear layers on up to this many rows multiply straight from the weights, without converting fp16 ones; more rows go to the matrix multiply. |
| `cpu.direct_query_rows` | 16 | 0 to 1000000 | Attention over an fp16 KV cache: up to this many query rows read the cached keys and values as they are; more rows widen tiles of them to float32. |
| `cpu.prefix_tile` | 512 | 1 to 1e+09 | ... in tiles of this many cached positions. |
| `cpu.causal_block_rows` | 128 | 1 to 1e+09 | A prompt's attention runs in blocks of this many query rows, each scored only against the keys up to its last row. |
| `cpu.kv_side_by_side` | 524288 | 1 to 1e+15 | An fp16 KV cache's heads run side by side on the CPU from this many cached values of one layer; under it waking the threads costs more than it saves. |

The settings are listed in `src/support/settings.h`. A new one goes there, in `config/tfi.json` (`indra config --json`
with no config file writes it) and in this table; the unit and Python tests check that the three agree.

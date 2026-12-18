# Settings

[Back to the README](../README.md)

These numeric settings control placement, batch sizes, GPU submissions, CPU
tiles and capture memory. Results can vary with floating-point rounding.
Small logit differences can affect sampling and normalized patch effects.
Choose weight precision separately with `--fp16` or `--fp32`.

Most defaults were tuned on an M5 Pro. To measure your own machine and models,
use [the benchmark and tuner](../tools/bench/README.md). `build/tfi_tune --plan`
lists the subset of placement thresholds and batch sizes the tuner can search.

## Where the values come from

The engine applies these sources in order. Each overrides only the keys it sets.

1. Compiled defaults, also listed in [config/tfi.json](../config/tfi.json).
2. The user file at `$XDG_CONFIG_HOME/tfi/config.json`, or `~/.config/tfi/config.json` when `XDG_CONFIG_HOME` is empty or unset.
3. The file named by `TFI_CONFIG`, if set.
4. A positive `TFI_THREADS` value for `cpu.threads`.
5. Process overrides from `set_setting` (C++), `tfi.set_settings` (Python) or `indra --set KEY=VALUE,...`.
   For model commands, the CLI applies `--threads` after `--set`.

The engine reads files and environment variables on first use. `reload_settings()`
rereads them while retaining process overrides. `reset_setting(key)` drops an
override, exposing the underlying value. `set_num_threads(0)` resets the thread
override. Device selection has [separate controls](architecture.md#backend-selection-and-verification).

Config files need only the sections and keys you change. Unknown keys, nonnumeric
values, fractions for integer settings and out-of-range values produce errors
that name the file and key.

```json
{
  "schema": 1,
  "placement": { "gpu_min_rows": 128 },
  "patching": { "batch_rows": 2048 }
}
```

`"schema"` is optional and must equal 1 when present. The engine ignores
`"about"`, which the tuner uses to record the settings it chose.

From a checkout, inspect or export values with `build/indra config`. Save the
output to a separate file because shell redirection truncates its destination
before the engine reads the configuration.

```bash
build/indra config                       # all values and their sources
build/indra config --changed             # values that differ from the defaults
build/indra config --json > tfi-effective.json
build/indra config --changed --set placement.gpu_min_rows=128,patching.batch_rows=2048
```

```python
import tfi

tfi.settings()                  # {key: {value, default, min, max, source, help}}
tfi.set_settings({"placement.gpu_min_rows": 128})
tfi.setting("placement.gpu_min_rows")
tfi.reset_setting("placement.gpu_min_rows")
```

The C++ API in [tfi/settings.h](../include/tfi/settings.h) provides `settings()`,
`setting(key)`, `set_setting(key, value)`, `reset_setting(key)`,
`reload_settings()` and `settings_json(only_changed)`.

## Every setting

### placement

These thresholds apply when the device policy allows GPU work and a GPU is
available. See [CPU or GPU](architecture.md#cpu-or-gpu) for how the rules combine.

| Key | Default | Range | What it does |
|---|---|---|---|
| `placement.gpu_min_rows` | 256 | 1 to 1e+12 | Upper limit on the model's row threshold. GPU-only mode uses 1. |
| `placement.gpu_row_work_fp16` | 1e+09 | 0 to 1e+18 | Row work threshold for fp16 multiplies. Divide by average matrix weights per block and round up to get the row count, bounded by 1 and `gpu_min_rows`. |
| `placement.gpu_row_work_fp32` | 1e+09 | 0 to 1e+18 | Same rule for float32 multiplies, including gradient batches. |
| `placement.gpu_unembed_rows_fp32` | 1000000000 | 1 to 1e+12 | Minimum rows for a separate batched float32 unembedding on the GPU. Whole GPU passes, fused logits and GPU-only mode bypass this threshold. |
| `placement.gpu_min_work` | 6e+10 | 0 to 1e+18 | Multiply-adds needed for a job to start the GPU. Only eligible batches count. A forward and backward pass for attribution count as three forward passes. GPU-only mode uses 0. |
| `placement.single_pass_layer_weights` | 3e+06 | 0 to 1e+15 | Once the GPU is running, a single pass of at least two rows can use it if the average matrix weight count per block reaches this value. |
| `placement.single_pass_row_work` | 5e+07 | 0 to 1e+18 | A single pass of at least two rows can also use a running GPU when rows times average matrix weights per block reaches this value. |
| `placement.decode_weights` | 3e+08 | 0 to 1e+15 | Total block matrix weights at which continuations and prompt batches can use the GPU even below the row threshold. |
| `placement.gpu_start` | 1 | 0 to 1 | With 1, models at or above `decode_weights` apply the rules for a running GPU from the first single pass. With 0, that pass must meet normal startup thresholds. |

### patching

| Key | Default | Range | What it does |
|---|---|---|---|
| `patching.batch_rows` | 1024 | 1 to 1e+09 | Target rows per residual-stream patching batch. |
| `patching.head_batch_rows` | 1024 | 1 to 1e+09 | Target rows per head patching batch. |
| `patching.ablation_batch_rows` | 256 | 1 to 1e+09 | Target rows per ablation or reference means batch. |
| `patching.shared_batch_rows` | 512 | 1 to 1e+09 | Additional row cap when exact patching combines sites from several layers. The smaller of this and the corresponding patching limit applies. |
| `patching.gradient_batch_rows` | 256 | 1 to 1e+09 | Row budget for attribution gradient batches. The planner aims for eight batches and keeps each step intact, even if one step exceeds the budget. |

Without Accelerate, the planner uses a row budget of 1 for the first three
settings. Each patch or ablation still runs all its rows together.

### batching

| Key | Default | Range | What it does |
|---|---|---|---|
| `batching.max_rows` | 1024 | 1 to 1e+09 | Default rows per pass for `run_batch` and `prefill`. A longer prompt runs alone. Also limits the rows projected at once for lenses and direct logit attribution. |
| `batching.logits_bytes` | 335544320 | 1 to 1e+15 | Limits logits storage for `run_batch` with all logits, lens readouts and last-position GPU gradients. Each row costs vocabulary size × 4 bytes. At least one row is allowed. Grid and batched lens readouts can overlap CPU and GPU work when two full chunks fit within this limit. |

For prompt batches a positive `max_rows` argument overrides both settings. With a prefix, only new
rows count toward the budget.

### memory

| Key | Default | Range | What it does |
|---|---|---|---|
| `memory.capture_pool_bytes` | 4294967296 | 0 to 1e+15 | Maximum bytes kept for same-size captures after `tfi::recycle` or release of Python activation arrays. Set to 0 to disable pooling. |

### gpu

| Key | Default | Range | What it does |
|---|---|---|---|
| `gpu.chunk_flops` | 1.5e+12 | 1 to 1e+18 | Floating-point operation budget per chunk of independent GPU work. An oversized group runs alone. A failed chunk retries separately. |
| `gpu.commit_linears` | 8 | 1 to 1e+12 | Number of linear operations between command buffer commits so the GPU can start while the CPU encodes the rest. |
| `gpu.circuits_run_bytes` | 536870912 | 1 to 1e+15 | Input budget for grouping layers into GPU circuit computations. A single layer can exceed it. |

### cpu

| Key | Default | Range | What it does |
|---|---|---|---|
| `cpu.threads` | 0 | 0 to 1000000 | Threads for independent passes, CPU linear layers and attention. Zero uses the hardware thread count. |
| `cpu.direct_max_rows` | 16 | 0 to 1000000 | Up to this many rows, linear layers can multiply directly from the stored weights. |
| `cpu.direct_query_rows` | 16 | 0 to 1000000 | Up to this many query rows, attention reads cached fp16 keys and values directly. Larger queries widen tiles to float32. |
| `cpu.prefix_tile` | 512 | 1 to 1e+09 | Cached positions per tile when widening fp16 keys and values. |
| `cpu.causal_block_rows` | 128 | 1 to 1e+09 | Query rows per causal attention block. Each block scores only keys through its last row. |
| `cpu.kv_side_by_side` | 524288 | 1 to 1e+15 | Cached values per layer at which a single fp16 continuation can parallelize CPU attention across KV heads. This path needs no mask edits or full pattern hooks. |

`cpu.threads` controls TFI workers. With one worker, FP16 matrix products keep
the caller's BLAS threading policy, so Accelerate may still use multiple cores.
On Apple silicon, eligible FP16 linear layers can use up to eight TFI workers.
Each worker converts and multiplies its own output columns and requests
single-threaded BLAS for that work.

When adding a setting, update [the registry](../src/support/settings.h),
[the defaults](../config/tfi.json) and this table.
[`test_settings`](../python/tests/test_tfi.py) compares the registered defaults
with the JSON file and checks that every key appears in this document.

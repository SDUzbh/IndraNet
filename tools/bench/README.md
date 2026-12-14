# tools/bench/

Build the benchmark and tuner separately from the repository root. They use
the public tfi API. CI skips these tools.

```bash
make
make -C tools/bench
build/tfi_bench --list
mkdir -p bench-results
build/tfi_bench model.safetensors --fp16 --json bench-results/model-fp16.json
build/tfi_bench model.safetensors --device cpu --only forward_16,forward_64
```

`tfi_bench` defaults to fp32 weights and `--device both`. It times model loading
and runs the selected workloads on seeded inputs. `--json FILE` writes to the
specified path. Create its parent directory first. Git ignores `bench-results/`.

Choose workloads that fit your model. The full suite includes a 1,024-token
forward pass and analyses that use token IDs 50 and 60. Use `--only` or `--skip`
with names from `--list`. The benchmark's `--quick` skips 128-token exact
patching and head ablation unless explicitly selected with `--only`.

## Tuning

```bash
build/tfi_tune --plan
build/tfi_tune big.safetensors --fp16 --quick --dry-run
build/tfi_tune model.safetensors --from-defaults --out bench-results/preset.json
build/tfi_tune small.safetensors big.safetensors   # updates the user config
build/indra config --changed
```

`--plan` lists settings, candidates and workloads without timing them.
`--dry-run` runs the search and prints the proposed file. The tuner tries both
precisions by default. Its `--quick` skips head ablation and eight-step
attribution. Use `--knobs gpu_min_rows,batch_rows` to narrow the search.

The tuner searches one setting at a time, carrying earlier winners forward.
It runs each candidate in a fresh `tfi_bench --warmup` process per model and
precision. The default two rounds rotate candidate order and retain the fastest
time per workload. A candidate must reduce the geometric mean of time ratios
by at least 3% (`--min-gain 0.03`), with no workload more than 5% slower.

The default output is `$XDG_CONFIG_HOME/tfi/config.json` or, when that variable
is empty or unset, `~/.config/tfi/config.json`. The tuner ignores `TFI_CONFIG`.
To tune independently of the user file, combine `--from-defaults` with `--out`
and choose a new file. The tuner preserves hand-set keys in an existing
output file unless you pass `--overwrite`. It omits default values for the
settings it tuned and records its choices in `about.tuned`. See
[settings](../../docs/settings.md) for how the engine loads the result.

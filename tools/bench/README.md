# tools/bench/

Tools for measuring and tuning the engine. They use only the public API; CI does not build them. Results (`--json`) go in `bench-results/`, which git ignores.

| Tool | Status | What it does |
|---|---|---|
| `bench.cpp` -> `build/tfi_bench` | Implemented | Times the engine's main workloads on a model (fp16 or fp32, CPU, GPU or both), with JSON output |
| `tune.cpp` -> `build/tfi_tune` | Implemented | Runs the benchmark's workloads, tries placement thresholds and batch sizes, and writes the fastest into `~/.config/tfi/config.json` |

```bash
make                     # the engine first, in the repo root
make -C tools/bench      # build/tfi_bench, build/tfi_tune
build/tfi_bench --list
build/tfi_bench model.safetensors --fp16 --json bench-results/model-fp16.json
build/tfi_tune --plan                              # the settings it searches, their candidates and workloads
build/tfi_tune small.safetensors big.safetensors   # both precisions; writes ~/.config/tfi/config.json
build/tfi_tune big.safetensors --fp16 --quick --dry-run
build/tfi_tune m.safetensors --from-defaults --out preset.json   # a preset, ignoring your own file
```

How tfi_tune decides: one setting at a time, each candidate in a fresh `tfi_bench --warmup` process, `--rounds`
(2) rounds in alternating order, the fastest time per workload. A candidate replaces the current value only if the
geometric mean of its times is at least 3% faster (`--min-gain`) and no workload is more than 5% slower. The file
keeps only values that differ from the defaults, plus an `about` record of what the tuner set. Values you set by hand
stay and are not tuned, unless `--overwrite`. `indra config --changed` shows what is in effect and from where.

Tune on the models you use: the placement thresholds depend on the layers' size, so a mix of small and large models
finds values that suit both (or none changes). The slow workloads (head ablation, 8-step attribution) take minutes
per candidate on 4B and 8B in fp32: `--quick` leaves them out.

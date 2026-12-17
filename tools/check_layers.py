#!/usr/bin/env python3
"""Check that every #include in the library respects its layers (docs/architecture.md).

The layers and what each may use come from CMakeLists.txt (TFI_LAYERS, tfi_deps_<layer>). A file in src/<layer>/
may include headers of its own layer and of the layers it depends on: internal ones ("model/transformer/ops.h", or a header
next to it) and public ones (include/tfi/*.h, each owned by the layer that implements it, PUBLIC_OWNER below).
Public headers are held to the same rule. A GPU API's headers (Metal, CUDA, ...) may be included only by a
backend's own folder, src/backend/<name>/, so that nothing else depends on one GPU API. The analyses (src/analysis/)
run their passes through the job executor (model/transformer/jobs.h) and name no row batch or row pass (EXECUTION). Prints each
line that breaks a rule; exits 1 if any does.
Run from the repository root (ctest does): python3 tools/check_layers.py
"""
import pathlib
import re
import sys

# The layer whose sources implement each public header.
PUBLIC_OWNER = {
    "json.h": "support",
    "numerics.h": "support",
    "settings.h": "support",
    "device.h": "support",  # set_num_threads in support; set_device in backend, which may read it
    "tokenizer.h": "text",
    "tensor.h": "core",
    "weight.h": "core",
    "config.h": "core",
    "safetensors.h": "core",
    "transformer.h": "model",
    "sparse.h": "model",
    "batch.h": "model",
    "analysis.h": "analysis",
    "jlens.h": "analysis",
    "generate.h": "generation",
    "runtime.h": "generation",
}


# Headers of GPU APIs, which only src/backend/<name>/ may include.
GPU_API = re.compile(r"\s*#\s*(?:include|import)\s+<(Metal|MetalKit|MetalPerformanceShaders|MetalPerformancePrimitives|"
                     r"Foundation|QuartzCore|cuda|cublas|cudnn|hip|rocblas)[/_.]")

# The platform macros: only the CPU's linear algebra (src/core/tensor.cpp) and src/backend/ may test them; everything
# else asks at runtime (detail::Gpu::create, Gpu::any_built, detail::gemm_prefers_batches).
PLATFORM_MACRO = re.compile(r"\s*#\s*(?:if|ifdef|ifndef|elif)\b.*\b(TFI_USE_ACCELERATE|TFI_WITH_METAL)\b")

# How a job's passes run: the analyses describe their passes to the job executor (model/transformer/jobs.h), which builds the
# row batches, places them and runs them. So src/analysis/ names none of these (outside comments).
EXECUTION = re.compile(r"\b(RowBatch|Forward|gradients_rows|run_rows|plan_job|plan_work|plan_together|"
                       r"plan_gradient_steps|plan_vocabulary|gradients_go_to_gpu|gpu_for_work)\b")


def read_layers(cmake: str):
    layers = re.search(r"set\(TFI_LAYERS ([^)]*)\)", cmake).group(1).split()
    deps = {}
    for layer in layers:
        m = re.search(rf"set\(tfi_deps_{layer}\b([^)]*)\)", cmake)
        if not m:
            sys.exit(f"CMakeLists.txt: no tfi_deps_{layer}")
        deps[layer] = set(m.group(1).split())
    return layers, deps


def layer_of(include: str, here: pathlib.Path, layers):
    if include.startswith("tfi/"):
        return PUBLIC_OWNER.get(include[4:], "?")
    first = include.split("/")[0]
    if first in layers:
        return first
    if "/" not in include and here.parts[0] == "src" and here.parts[1] in layers:
        return here.parts[1]  # a header next to the including file, also in a nested directory
    return "?"


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    layers, deps = read_layers((root / "CMakeLists.txt").read_text())
    files = []
    for layer in layers:
        files += [(layer, p) for p in sorted((root / "src" / layer).rglob("*")) if p.suffix in (".h", ".cpp", ".mm")]
    for p in sorted((root / "include" / "tfi").glob("*.h")):
        files.append((PUBLIC_OWNER.get(p.name, "?"), p))

    bad = 0
    for layer, path in files:
        rel = path.relative_to(root)
        if layer == "?":
            print(f"{rel}: not assigned to a layer (tools/check_layers.py PUBLIC_OWNER)")
            bad += 1
            continue
        in_backend = rel.parts[:2] == ("src", "backend") and len(rel.parts) > 3  # src/backend/<name>/...
        may_test_platform = rel.parts[:2] == ("src", "backend") or rel.as_posix() == "src/core/tensor.cpp"
        in_analysis = rel.parts[:2] == ("src", "analysis")
        for n, line in enumerate(path.read_text().splitlines(), 1):
            ex = EXECUTION.search(line.split("//")[0]) if in_analysis else None
            if ex:
                print(f"{rel}:{n}: names {ex.group(1)}: transformer execution and placement belong in model")
                bad += 1
                continue
            if GPU_API.match(line) and not in_backend:
                print(f"{rel}:{n}: a GPU API's header outside src/backend/<name>/")
                bad += 1
                continue
            pm = PLATFORM_MACRO.match(line)
            if pm and not may_test_platform:
                print(f"{rel}:{n}: tests {pm.group(1)} outside src/backend/ and src/core/tensor.cpp")
                bad += 1
                continue
            m = re.match(r'\s*#\s*include\s+"([^"]+)"', line)
            if not m:
                continue
            if in_analysis and m.group(1) in {"model/transformer/planner.h", "model/transformer/placement.h"}:
                print(f"{rel}:{n}: {m.group(1)}: analysis requests jobs or projections without planning them")
                bad += 1
                continue
            target = layer_of(m.group(1), rel, layers)
            if target == "?":
                print(f"{rel}:{n}: {m.group(1)} belongs to no layer")
                bad += 1
            elif target != layer and target not in deps[layer]:
                print(f"{rel}:{n}: {layer} includes {m.group(1)} from {target}, a layer it may not use")
                bad += 1
    if bad:
        print(f"{bad} line(s) break the layers")
        return 1
    print(f"layers: {len(files)} files, every include within its layer or below")
    return 0


if __name__ == "__main__":
    sys.exit(main())

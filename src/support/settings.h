// The engine's settings (tfi/settings.h), as the library reads them: one entry each, by an enum, so that a read is an
// atomic load. Internal.
#pragma once

#include <cstdint>

// X(id, key, integer, default, min, max, help), each section's keys together. docs/settings.md and config/tfi.json
// follow this list.
#define TFI_SETTINGS(X)                                                                                               \
    X(gpu_min_rows, "placement.gpu_min_rows", true, 256, 1, 1e12,                                                     \
      "Batched passes and linear layers with at least this many rows use the GPU (smaller ones are faster on the "    \
      "CPU). GPU-only mode: 1.")                                                                                      \
    X(gpu_min_work, "placement.gpu_min_work", false, 6e10, 0, 1e18,                                                   \
      "A command uses the GPU only if the multiply-adds of its GPU-sized batches (rows x layers x each layer's "      \
      "weights; a gradient run counts 3 passes) reach this; below it the CPU finishes before the GPU would repay "     \
      "its start-up. GPU-only mode: 0.")                                                                              \
    X(single_pass_layer_weights, "placement.single_pass_layer_weights", false, 3e6, 0, 1e15,                          \
      "Once the GPU is running, a single pass goes to it from 2 rows when a layer holds this many weights.")          \
    X(single_pass_row_work, "placement.single_pass_row_work", false, 5e7, 0, 1e18,                                    \
      "... or when its rows x a layer's weights reach this.")                                                         \
    X(decode_weights, "placement.decode_weights", false, 3e8, 0, 1e15,                                                \
      "A generated token's pass goes to the GPU when the model's blocks hold at least this many weights (reading "    \
      "them then takes the CPU longer than the GPU's whole pass).")                                                   \
    X(batch_rows, "patching.batch_rows", true, 1024, 1, 1e9,                                                          \
      "Rows stacked into one pass by residual-stream patching. Builds without a BLAS (whose multiply is no faster "   \
      "on more rows) use 1.")                                                                                         \
    X(head_batch_rows, "patching.head_batch_rows", true, 512, 1, 1e9,                                                 \
      "Rows stacked into one pass by head patching. Builds without a BLAS use 1.")                                    \
    X(ablation_batch_rows, "patching.ablation_batch_rows", true, 256, 1, 1e9,                                         \
      "Rows stacked into one pass by ablation and reference means. Builds without a BLAS use 1.")                     \
    X(gradient_batch_rows, "patching.gradient_batch_rows", true, 256, 1, 1e9,                                         \
      "The most rows stacked into one gradient run by attribution patching (it aims for 8 batches, each at least "    \
      "a GPU batch).")                                                                                                \
    X(chunk_flops, "gpu.chunk_flops", false, 1.5e12, 1, 1e18,                                                       \
      "GPU work goes in chunks of at most this many floating-point operations (about 0.25 s on an M5 Pro); a "        \
      "failed chunk runs again on its own.")                                                                          \
    X(commit_linears, "gpu.commit_linears", true, 8, 1, 1e12,                                                          \
      "A GPU pass commits a command buffer every this many linear layers, so that the GPU starts on the first "       \
      "while the CPU encodes the rest.")                                                                              \
    X(circuits_run_bytes, "gpu.circuits_run_bytes", true, 536870912, 1, 1e15,                                         \
      "The circuits computations on the GPU keep each run's inputs under this many bytes, splitting the work into "   \
      "several runs if needed.")                                                                                      \
    X(threads, "cpu.threads", true, 0, 0, 1e6,                                                                        \
      "Threads for the independent passes of patching, ablation and means, and for the CPU's linear layers and "      \
      "attention. 0: every core.")                                                                                    \
    X(direct_max_rows, "cpu.direct_max_rows", true, 16, 0, 1e6,                                                       \
      "Linear layers on up to this many rows multiply straight from the weights, without converting fp16 ones; "      \
      "more rows go to the matrix multiply.")                                                                         \
    X(direct_query_rows, "cpu.direct_query_rows", true, 16, 0, 1e6,                                                   \
      "Attention over an fp16 KV cache: up to this many query rows read the cached keys and values as they are; "     \
      "more rows widen tiles of them to float32.")                                                                    \
    X(prefix_tile, "cpu.prefix_tile", true, 512, 1, 1e9,                                                              \
      "... in tiles of this many cached positions.")                                                                  \
    X(causal_block_rows, "cpu.causal_block_rows", true, 128, 1, 1e9,                                                  \
      "A prompt's attention runs in blocks of this many query rows, each scored only against the keys up to its "     \
      "last row.")                                                                                                    \
    X(kv_side_by_side, "cpu.kv_side_by_side", true, 524288, 1, 1e15,                                                  \
      "An fp16 KV cache's heads run side by side on the CPU from this many cached values of one layer; under it "     \
      "waking the threads costs more than it saves.")

namespace tfi::detail {

enum class Knob : int {
#define TFI_KNOB_ID(id, ...) id,
    TFI_SETTINGS(TFI_KNOB_ID)
#undef TFI_KNOB_ID
        count
};

// The value in effect (the files are read at the first call).
double knob(Knob k);
inline int64_t knob_int(Knob k) { return static_cast<int64_t>(knob(k)); }
// set_setting / reset_setting by enum, for the library's own setters (set_num_threads, the tests' set_gpu_min_rows,
// ...): a value out of range is clamped to it (the tests' "very large" turns a threshold off), a fraction of a
// whole-number setting rounded.
void set_knob(Knob k, double value);
void reset_knob(Knob k);

}  // namespace tfi::detail

#include "model/transformer/placement.h"

#include <algorithm>
#include <atomic>
#include <cmath>

#include "backend/backend.h"
#include "backend/device.h"
#include "model/transformer/ops.h"
#include "support/settings.h"
#include "tfi/device.h"
#include "tfi/transformer.h"

namespace tfi::detail {

namespace {
std::atomic<bool> g_gpu_resident{true};
std::atomic<bool> g_gpu_attention{false};  // tests: GPU attention outside GPU-only mode
std::atomic<bool> g_attn_tiled{true};      // tests: false uses the per-row attention kernel
}  // namespace

void set_gpu_resident(bool on) { g_gpu_resident = on; }
void set_gpu_attention(bool on) { g_gpu_attention = on; }
void set_gpu_attention_tiled(bool on) { g_attn_tiled = on; }
bool gpu_attention_tiled() { return g_attn_tiled.load(); }

// The settings placement.gpu_min_rows and placement.gpu_min_work (support/settings.h). The tests' setters override
// them, 0 or less resetting.
int64_t gpu_min_rows() {
    if (gpu_only()) return 1;  // GPU-only: no threshold
    return knob_int(Knob::gpu_min_rows);
}
void set_gpu_min_rows(int64_t rows) {
    if (rows > 0) set_knob(Knob::gpu_min_rows, static_cast<double>(rows));
    else reset_knob(Knob::gpu_min_rows);
}
double gpu_min_work() {
    if (gpu_only()) return 0;  // GPU-only: no threshold
    return knob(Knob::gpu_min_work);
}
void set_gpu_min_work(double multiply_adds) {
    if (multiply_adds > 0) set_knob(Knob::gpu_min_work, multiply_adds);
    else reset_knob(Knob::gpu_min_work);
}

double block_weights(const TransformerModel& m) { return m.block_weight_count(); }

double block_weights_per_layer(const TransformerModel& m) {
    return block_weights(m) / static_cast<double>(std::max<int64_t>(1, m.cfg().n_layers));
}

bool single_pass_on_gpu(int64_t T, int64_t layers, double layer_weights, bool started, int64_t min_rows,
                        double min_work) {
    const double work = static_cast<double>(T) * static_cast<double>(layers) * layer_weights;
    if (work <= 0) return false;
    if (T >= min_rows && (started || work >= min_work)) return true;  // the batched passes' rule
    // Once the GPU has started, shorter passes too, where it measured faster (M5 Pro): from 2 rows (a
    // 1-row pass is a matrix-vector product, cheap on the CPU), when each layer's weights take the
    // CPU longer to read than the GPU's fixed cost per layer (about 0.4 ms), or the multiply-adds
    // take it longer to do.
    return started && T >= 2 &&
           (layer_weights >= knob(Knob::single_pass_layer_weights) ||
            static_cast<double>(T) * layer_weights >= knob(Knob::single_pass_row_work));
}

namespace {
// The device setting allows the GPU, and a GPU backend was built (without one, every pass runs on the CPU).
bool may_use_gpu() { return use_gpu() && Gpu::any_built(); }
// Whether the model's batched and single passes multiply on the GPU with fp16 inputs (fp16 weights).
bool fp16_passes(const TransformerModel& m) { return m.weight_format() == WeightFormat::fp16; }
}  // namespace

int64_t gpu_rows(const TransformerModel& m, bool fp16) {
    const int64_t most = gpu_min_rows();  // 1 in GPU-only mode
    const double per_layer = block_weights_per_layer(m);
    if (most <= 1 || per_layer <= 0) return most;
    const double rows = std::ceil(knob(fp16 ? Knob::gpu_row_work_fp16 : Knob::gpu_row_work_fp32) / per_layer);
    return std::clamp<int64_t>(static_cast<int64_t>(std::min(rows, 1e18)), 1, most);
}

bool staged_product_on_gpu(int64_t rows, int64_t weights, bool half) {
    // The cost depends on this matrix alone. With half weights the CPU also pays for conversion.
    return gpu_only() || (rows >= 2 && (double(rows) * weights >= knob(Knob::gpu_row_work_fp32) ||
                                       (half && weights >= knob(Knob::single_pass_layer_weights))));
}

Gpu* gpu_for_work(const TransformerModel& m, double work) {
    if (!may_use_gpu() || work <= 0 || (!m.has_gpu() && work < gpu_min_work())) return nullptr;
    return m.gpu();
}

Gpu* single_pass_gpu(const TransformerModel& m, int64_t layer, int64_t T) {
    if (!may_use_gpu()) return nullptr;
    // placement.gpu_start: a large model's passes are judged as if the GPU had started, which their first such pass
    // then does.
    const bool started =
        m.has_gpu() || (knob_int(Knob::gpu_start) == 1 && block_weights(m) >= knob(Knob::decode_weights));
    const bool on = single_pass_on_gpu(T, m.cfg().n_layers - layer, block_weights_per_layer(m), started,
                                       gpu_rows(m, fp16_passes(m)), gpu_min_work());
    return on ? m.gpu() : nullptr;
}

Gpu* cached_pass_gpu(const TransformerModel& m, int64_t rows, bool fresh) {
    if (!g_gpu_resident.load() || !may_use_gpu() || !gpu_attention_fits(m, 0)) return nullptr;
    if (fresh) return single_pass_gpu(m, 0, rows);
    if (gpu_only() || rows >= gpu_rows(m, fp16_passes(m)) || block_weights(m) >= knob(Knob::decode_weights))
        return m.gpu();
    return nullptr;
}

bool gpu_attention_fits(const TransformerModel& m, int64_t layer) {
    for (int64_t l = layer; l < m.cfg().n_layers; ++l)
        if (m.layer_cfg(l).head_dim() > Gpu::kMaxHeadDim) return false;
    return true;
}

bool linear_on_gpu(const TransformerModel& m, const RowBatch* batch, const Tensor& x) {
    return batch && batch->gpu && x.size(-1) && x.numel() / x.size(-1) >= gpu_rows(m, batch->fp16);
}

bool unembed_on_gpu(const TransformerModel& m, const RowBatch* batch, const Tensor& normed) {
    if (!batch || !batch->gpu || !normed.size(-1)) return false;
    if (batch->whole || gpu_only()) return true;
    const int64_t rows = normed.numel() / normed.size(-1);
    return rows >= (batch->fp16 ? gpu_rows(m, true) : knob_int(Knob::gpu_unembed_rows_fp32));
}

// A single pass (batch.whole) comes here only if single_pass_on_gpu chose the GPU for it.
bool blocks_on_gpu(const TransformerModel& m, const RowBatch& batch, int64_t R) {
    return g_gpu_resident.load() && batch.gpu && (batch.whole || batch.fused || R >= gpu_rows(m, batch.fp16));
}

// The CPU's attention is faster only while it overlaps the GPU's work on other batches; a single pass has none to
// overlap, so its attention runs on the GPU too, if the kernels take every layer's head size (GPU-only mode has no
// CPU to fall back on: the GPU says why it can't). So does a pass reading a KV cache on the GPU (forward_cached
// checks the head sizes).
bool batch_attention_on_gpu(const TransformerModel& m, const RowBatch& batch, int64_t layer) {
    return gpu_only() || batch.fused || ((g_gpu_attention.load() || batch.whole) && gpu_attention_fits(m, layer));
}

bool gradient_attention_on_gpu(const TransformerModel& m, Gpu& gpu) {
    bool accelerated = g_attn_tiled.load();
    for (int64_t l = 0; accelerated && l < m.cfg().n_layers; ++l)
        accelerated = gpu_attention_backward_accelerated(gpu, m.layer_cfg(l).head_dim());
    return gpu_only() || ((g_gpu_attention.load() || accelerated) && gpu_attention_fits(m, 0));
}

int64_t logits_row_limit(const TransformerModel& m) {
    return std::max<int64_t>(1, knob_int(Knob::batch_logits_bytes) / (4 * m.cfg().vocab_size));
}

int64_t gpu_unembed_rows(const TransformerModel& m, int64_t rows) {
    const double by_work = gpu_chunk_flops() / (2.0 * m.unembed().numel());
    return by_work < rows ? std::max<int64_t>(1, static_cast<int64_t>(by_work)) : rows;
}

int64_t gradient_unembed_rows(const TransformerModel& m, int64_t segments) {
    if (segments < 2) return 1;
    const double weights = static_cast<double>(m.unembed().numel());
    const int64_t rows = gpu_unembed_rows(m, std::min(segments, logits_row_limit(m)));
    // Two extra GPU submissions: on M5 Pro, worthwhile at 64 rows of 2048 x 128 or two rows of
    // 32768 x 256, but slower at 16 rows of 2048 x 128. Keep the single-row path regardless of size.
    return rows > 1 && rows * weights >= (1 << 24) ? rows : 1;
}

bool gradients_go_to_gpu(const TransformerModel& m, int64_t T) { return T > 0 && single_pass_gpu(m, 0, T) != nullptr; }

bool gradient_runs_use_gpu(const TransformerModel& m, int64_t rows) {
    if (!may_use_gpu()) return false;
    if (m.has_gpu()) return rows >= gpu_rows(m, false);
    return 3.0 * static_cast<double>(rows * m.cfg().n_layers) * block_weights_per_layer(m) >= gpu_min_work();
}

Gpu* pull_back_gpu(const TransformerModel& m, int64_t rows) {
    if (rows < gpu_rows(m, false) || (!gpu_only() && !gpu_attention_fits(m, 0))) return nullptr;
    return gpu_for_work(m, static_cast<double>(rows) * block_weights(m));
}

int64_t min_gradient_batch_rows(const TransformerModel& m) { return std::max<int64_t>(1, gpu_rows(m, false) / 4); }


}  // namespace tfi::detail

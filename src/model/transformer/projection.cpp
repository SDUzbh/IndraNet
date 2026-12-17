#include "model/transformer/projection.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

#include "backend/backend.h"
#include "model/transformer/impl.h"
#include "model/transformer/placement.h"
#include "model/transformer/planner.h"
#include "support/parallel.h"

namespace tfi::detail {

namespace {

// A submission owns the input in slot 0 until all projections finish. On a GPU failure
// replay the prepared chunk on the CPU before delivering any outputs. Never retry callbacks.
void projection_chunks(int64_t rows, int64_t width, int64_t batch, Gpu* gpu,
                       const auto& prepare, const auto& record, const auto& finish) {
    std::optional<Gpu::Seq> seq;
    for (int64_t first = 0; first < rows; first += batch) {
        const int64_t n = std::min(rows - first, batch);
        Tensor x({n, width});
        prepare(first, x);
        if (gpu) {
            try {
                if (!seq) seq.emplace(*gpu);
                std::ranges::copy(x.data, seq->reserve(0, x.numel()));
                record(*seq, n);
                seq->run(false);  // FP32 inputs even with FP16 weights
            } catch (const std::runtime_error&) {
                if (gpu_only()) throw;
                seq.reset();
                gpu = nullptr;
            }
        }
        finish(first, x, seq ? &*seq : nullptr);
    }
}

}  // namespace

void run_vocabulary(const TransformerModel& m, VocabularyRows layout,
                    const std::function<void(int64_t, float*)>& fill,
                    const std::function<void(int64_t, std::span<float>)>& done) {
    if (!layout.groups || !layout.rows) return;
    const int64_t rows = layout.rows, d = m.cfg().d_model, V = m.cfg().vocab_size;
    const VocabularyPlan plan = plan_vocabulary(m, layout);
    auto project = [&](int64_t offset, int64_t length, int64_t batch, Gpu* gpu, Unembed mode) {
        const int64_t total = layout.groups * length;
        if (!total) return;
        auto index = [&](int64_t i) { return i / length * rows + offset + i % length; };
        auto prepare = [&](int64_t first, Tensor& x) {
            for (int64_t i = 0; i < x.shape[0]; ++i) fill(index(first + i), x.ptr() + i * d);
            x = m.final_norm(x);
        };
        auto record = [&](Gpu::Seq& seq, int64_t n) { record_unembed(seq, 0, 1, n, m.unembed()); };
        auto finish = [&](int64_t first, const Tensor& x, Gpu::Seq* seq) {
            Tensor cpu;
            if (!seq) cpu = unembed_cpu(x, m.unembed(), mode);
            float* logits = seq ? seq->data(1) : cpu.ptr();
            auto consume = [&](int64_t i) {
                float* p = logits + i * V;
                final_softcap_(m.cfg(), p, V);
                done(index(first + i), {p, static_cast<size_t>(V)});
            };
            if (layout.serial) {
                for (int64_t i = 0; i < x.shape[0]; ++i) consume(i);
            } else parallel_for(x.shape[0], consume);
        };
        projection_chunks(total, d, batch, gpu, prepare, record, finish);
    };
    project(0, rows - plan.tail, plan.batch, plan.gpu, Unembed::gemm);
    project(rows - plan.tail, plan.tail, plan.direct_batch, nullptr, Unembed::automatic);
}

void run_layer_projections(const TransformerModel& m, int64_t rows, std::span<const Weight* const> weights,
                           const std::function<void(int64_t, Tensor&)>& prepare,
                           const std::function<void(int64_t, const Tensor&, std::span<const float>)>& done) {
    const int64_t d = m.cfg().d_model, layers = std::ssize(weights);
    int64_t columns = 0;
    for (const Weight* w : weights) {
        if (!w) continue;
        if (w->dim() != 2 || w->shape[0] != d) throw std::invalid_argument("layer projection needs d_model rows");
        columns += w->shape[1];
    }
    const int64_t batch = projection_rows(rows, d + columns);
    Gpu* gpu = projection_gpu(m, rows, batch, double(d) * columns);
    auto record = [&](Gpu::Seq& seq, int64_t n) {
        for (int64_t l = 0; l < layers; ++l) {
            if (!weights[l]) continue;
            seq.reserve(l + 1, n * weights[l]->shape[1]);
            seq.linear_t(0, l + 1, n, *weights[l]);
        }
    };
    auto finish = [&](int64_t, const Tensor& x, Gpu::Seq* seq) {
        for (int64_t l = 0; l < layers; ++l) {
            if (!weights[l]) done(l, x, {});
            else if (seq) done(l, x, {seq->data(l + 1), static_cast<size_t>(x.shape[0] * weights[l]->shape[1])});
            else done(l, x, matmul(x, *weights[l]).data);
        }
    };
    projection_chunks(rows, d, batch, gpu, prepare, record, finish);
}

Tensor project_external(const TransformerModel& m, const Tensor& x, const Weight& w) {
    if (x.dim() != 2 || w.dim() != 2 || x.shape[1] != w.shape[0])
        throw std::invalid_argument("project_external: incompatible matrix shapes");
    const int64_t n = x.shape[0], d = x.shape[1], k = w.shape[1];
    if (!n || !d || !k) return matmul(x, w);
    const int64_t rows = projection_rows(n, d + k);
    Gpu* gpu = external_projection_gpu(m, n, rows, w);
    if (!gpu) return matmul(x, w);
    try {
        // Stage once per call. The model's GPU weight cache would keep the caller's matrix alive.
        Gpu::Batch batch(*gpu);
        const int b = batch.buffer(w.numel(), w.is_fp16());
        if (w.is_fp16()) std::copy_n(w.f16(), w.numel(), batch.halves(b));
        else std::copy_n(w.f32_data(), w.numel(), batch.floats(b));
        const int a = batch.buffer(rows * d), c = batch.buffer(rows * k);
        Tensor out({n, k});
        for (int64_t i = 0; i < n; i += rows) {
            const int64_t count = std::min(rows, n - i);
            std::copy_n(x.ptr() + i * d, count * d, batch.floats(a));
            batch.matmul({a, 0, d}, {b, 0, k}, {c, 0, k}, count, k, d, false);
            batch.run();
            std::copy_n(batch.floats(c), count * k, out.ptr() + i * k);
        }
        return out;
    } catch (const std::runtime_error&) {
        if (gpu_only()) throw;
        return matmul(x, w);
    }
}

}  // namespace tfi::detail

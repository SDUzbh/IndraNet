#include "model/transformer/jobs.h"

#include <algorithm>
#include <mutex>
#include <optional>
#include <stdexcept>

#include "backend/backend.h"
#include "core/gemm.h"
#include "model/transformer/kv.h"
#include "model/transformer/impl.h"
#include "model/transformer/placement.h"
#include "support/parallel.h"
#include "support/settings.h"

namespace tfi::detail {

int64_t JobBatch::first(int64_t s) const { return rb_->offset.at(static_cast<size_t>(s)); }
int64_t JobBatch::rows(int64_t s) const { return rb_->len.at(static_cast<size_t>(s)); }
Tensor JobBatch::logits_from_final(const Tensor& normed) const { return m_->logits_from_final(normed, rb_); }

void run_job(const TransformerModel& m, const Job& job, const std::function<void(JobBatch&, const Tensor& out)>& done) {
    const Plan plan = plan_job(m, job.kind, job.items, job.rows);
    Weight selected;
    if (!job.logit_tokens.empty()) {
        if (job.output != Output::last_logits) throw std::logic_error("run_job: token selection requires last_logits");
        const Weight& w = m.unembed();
        Tensor rows({std::ssize(job.logit_tokens), m.cfg().d_model});
        for (int64_t i = 0; i < rows.shape[0]; ++i) {
            const int64_t t = job.logit_tokens[i];
            w.read_rows(t, t + 1, rows.ptr() + i * rows.shape[1]);
        }
        // Keep the original weight format and linear dispatch, including for small direct products.
        selected = w.is_fp16() ? Weight::fp16(rows) : Weight(std::move(rows));
    }
    std::vector<LayerKV> prefix;
    if (job.baseline)
        for (int64_t i = 0; i < m.cfg().n_layers; ++i) {
            const std::string p = layer_prefix(i) + "attn.";
            prefix.push_back({&job.baseline->at(p + "hook_k"), &job.baseline->at(p + "hook_v")});
        }
    // Only a batch using GPU attention needs a device mirror. CPU attention (also
    // in hybrid passes) continues to borrow the observations directly.
    std::once_flag upload;
    std::shared_ptr<GpuKV> observed;
    // Residency is independent of submission width. With multiple waves of parallel
    // batches, submit by block so concurrent batches can interleave their reads.
    const int threads = num_threads();
    const bool fuse = threads == 1 || std::ssize(plan.batches) <= threads;
    parallel_for(std::ssize(plan.batches), [&](int64_t j) {
        const PlanBatch& b = plan.batches[j];
        JobBatch out;
        out.m_ = &m;
        out.items_ = b.items;
        out.layers_ = b.item_layers;
        out.caches_.resize(b.items.size());
        std::vector<Segment> passes;
        passes.reserve(b.items.size());
        for (size_t i = 0; i < b.items.size(); ++i) {
            Segment& pass = passes.emplace_back(job.pass(b.item_layers[i], b.items[i]));
            pass.layer = b.item_layers[i];
            pass.captured = &out.caches_[i];
            if (pass.len != job.rows(pass.layer, b.items[i]))
                throw std::logic_error("run_job: a pass's rows differ from the job's");
        }
        Forward request{m, passes, job.logit_tokens.empty() ? job.output : Output::last_final};
        request.rows.gpu = plan.gpu;
        if (job.baseline && std::ranges::any_of(passes, [](const Segment& s) { return s.start > 0; })) {
            RowBatch& rows = request.rows;
            rows.fp16 = m.weight_format() == WeightFormat::fp16;
            if (blocks_on_gpu(m, rows, b.rows) && batch_attention_on_gpu(m, rows, b.layer)) {
                std::call_once(upload, [&] {
                    const int64_t first = std::ranges::min_element(plan.batches, {}, &PlanBatch::layer)->layer;
                    observed = Forward::observed(m, prefix, first);
                });
                for (const Segment& s : passes)
                    if (s.start > observed->positions()) throw std::invalid_argument("run_job: prefix exceeds baseline");
                rows.state.device = observed;
                rows.fused = fuse;
            } else rows.state.host.push_back(prefix);
        }
        if (!job.captures.empty()) request.capture = [&](const std::string& n) { return job.captures.contains(n); };
        out.rb_ = &request.rows;
        if (job.logit_tokens.empty()) done(out, request.run());
        else {
            Tensor logits = linear(request.run(), selected);
            final_softcap_(m.cfg(), logits);
            done(out, logits);
        }
    });
}

ActivationCache capture_sequence(const TransformerModel& m, const Tokens& tokens,
                                 const std::vector<std::string>& points, int64_t pos) {
    ActivationCache cache;
    Segment s{.len = std::ssize(tokens), .tokens = &tokens, .captured = &cache};
    // Empty selection retains hook_final and the sequence's normal precision/attention policy.
    s.pick.emplace();
    if (pos >= 0) s.capture_rows = {pos};
    Forward request{m, {&s, 1}, Output::logits};
    request.kind = Forward::Kind::sequence;
    const std::set<std::string> names(points.begin(), points.end());
    request.capture = [&](const std::string& n) { return names.contains(n); };
    request.run();
    return cache;
}

void run_gradient_batches(const TransformerModel& m, const GradientPlan& plan,
                          const std::function<Segment(int64_t step)>& pass,
                          const std::function<Tensor(int64_t step, const Tensor&)>& dlogits, const NameFilter& filter,
                          const std::function<void(int64_t step, ActivationCache&&)>& done) {
    // One after another: each holds every layer's activations and they share the GPU.
    for (const PlanBatch& b : plan.gpu_batches) {
        std::vector<Segment> passes;
        for (int64_t k : b.items) passes.push_back(pass(k));
        Forward request{m, passes, Output::none};
        request.layout();
        request.rows.gpu = plan.gpu;
        std::vector<ActivationCache> g = m.gradients_rows(
            request.input(nullptr), request.rows,
            [&](int64_t s, const Tensor& logits) { return dlogits(b.items[s], logits); }, filter);
        for (size_t s = 0; s < b.items.size(); ++s) done(b.items[s], std::move(g[s]));
    }
}

bool run_weights_job(const TransformerModel& m, double work, const std::function<bool(Gpu& gpu, bool fp16)>& run) {
    Gpu* gpu = plan_work(m, work);
    if (!gpu) return false;
    const bool half = m.weight_format() == WeightFormat::fp16;
    const bool overflow = run(*gpu, half);
    if (half) gpu->count_half(overflow);
    return !overflow || !run(*gpu, false);
}

void run_vocabulary(const TransformerModel& m, int64_t groups, int64_t rows, int64_t block,
                    const std::function<const float*(int64_t)>& read,
                    const std::function<void(int64_t, std::span<float>)>& done) {
    if (!groups || !rows) return;
    const int64_t d = m.cfg().d_model, V = m.cfg().vocab_size;
    const int64_t limit = std::min<int64_t>({256, knob_int(Knob::batch_max_rows),
                                            std::max<int64_t>(1, knob_int(Knob::batch_logits_bytes) / (4 * V))});
    // CPU direct dots and matrix multiplies round differently, enough to move ranks. Separate
    // originally direct groups (including a short tail per stage) before stacking like rows.
    const int64_t direct = knob_int(Knob::direct_max_rows);
    const int64_t tail = block <= direct ? rows : (rows % block <= direct ? rows % block : 0);
    auto project = [&](int64_t offset, int64_t length, bool small) {
        const int64_t total = groups * length;
        if (!total) return;
        auto index = [&](int64_t i) { return i / length * rows + offset + i % length; };
        int64_t batch = std::min(total, small ? std::min(limit, direct) : limit);
        const double weights = m.unembed().numel();
        Gpu* gpu = !small && batch >= gpu_rows(m, false) ? plan_work(m, total * weights) : nullptr;
        if (gpu) {
            const double by_work = gpu_chunk_flops() / (2 * weights);
            if (by_work < batch) batch = std::max<int64_t>(1, static_cast<int64_t>(by_work));
        }
        std::optional<Gpu::Seq> seq;
        for (int64_t first = 0; first < total; first += batch) {
            const int64_t n = std::min(total - first, batch);
            Tensor x({n, d});
            for (int64_t i = 0; i < n; ++i) std::copy_n(read(index(first + i)), d, x.ptr() + i * d);
            const Tensor normed = m.final_norm(x);
            if (gpu) {
                try {
                    if (!seq) seq.emplace(*gpu);
                    std::ranges::copy(normed.data, seq->reserve(0, n * d));
                    seq->reserve(1, n * V);
                    seq->linear(0, 1, n, m.unembed(), nullptr);
                    seq->run(false);  // FP32 inputs even with FP16 weights
                } catch (const std::runtime_error&) {
                    if (gpu_only()) throw;
                    seq.reset();
                    gpu = nullptr;
                }
            }
            Tensor cpu;
            if (!seq) cpu = small ? linear(normed, m.unembed()) : linear_gemm(normed, m.unembed());
            float* logits = seq ? seq->data(1) : cpu.ptr();
            parallel_for(n, [&](int64_t i) {
                float* p = logits + i * V;
                final_softcap_(m.cfg(), p, V);
                done(index(first + i), {p, static_cast<size_t>(V)});
            });
        }
    };
    project(0, rows - tail, false);
    project(rows - tail, tail, true);
}

// Bound the FP32 input and projected rows of one submission to 64 MiB, or one wider row.
static int64_t projection_rows(int64_t rows, int64_t width) {
    return std::min({rows, knob_int(Knob::batch_max_rows), std::max<int64_t>(1, (1 << 24) / width)});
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
    Gpu* gpu = batch >= gpu_rows(m, false) ? plan_work(m, double(rows) * d * columns) : nullptr;
    std::optional<Gpu::Seq> seq;
    for (int64_t first = 0; first < rows; first += batch) {
        const int64_t count = std::min(rows - first, batch);
        Tensor x({count, d});
        prepare(first, x);
        if (gpu) {
            try {
                if (!seq) seq.emplace(*gpu);
                std::ranges::copy(x.data, seq->reserve(0, x.numel()));
                for (int64_t l = 0; l < layers; ++l) {
                    if (!weights[l]) continue;
                    seq->reserve(l + 1, count * weights[l]->shape[1]);
                    seq->linear_t(0, l + 1, count, *weights[l]);
                }
                seq->run(false);
            } catch (const std::runtime_error&) {
                if (gpu_only()) throw;
                seq.reset();
                gpu = nullptr;  // replay this chunk on the CPU before handing back any results
            }
        }
        for (int64_t l = 0; l < layers; ++l) {
            if (!weights[l]) done(l, x, {});
            else if (seq) done(l, x, {seq->data(l + 1), static_cast<size_t>(count * weights[l]->shape[1])});
            else done(l, x, matmul(x, *weights[l]).data);
        }
    }
}

Tensor project_external(const TransformerModel& m, const Tensor& x, const Weight& w) {
    if (x.dim() != 2 || w.dim() != 2 || x.shape[1] != w.shape[0])
        throw std::invalid_argument("project_external: incompatible matrix shapes");
    const int64_t n = x.shape[0], d = x.shape[1], k = w.shape[1];
    if (!n || !d || !k) return matmul(x, w);
    const int64_t rows = projection_rows(n, d + k);
    Gpu* gpu = staged_product_on_gpu(rows, w.numel(), w.is_fp16()) ? plan_work(m, double(n) * w.numel()) : nullptr;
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

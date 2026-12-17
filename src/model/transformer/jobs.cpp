#include "model/transformer/jobs.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>

#include "backend/backend.h"
#include "model/transformer/kv.h"
#include "model/transformer/impl.h"
#include "model/transformer/placement.h"
#include "support/parallel.h"

namespace tfi::detail {

int64_t JobBatch::first(int64_t s) const { return rb_->offset.at(static_cast<size_t>(s)); }
Tensor JobBatch::logits_from_final(const Tensor& normed) const { return m_->logits_from_final(normed, rb_); }

void run_job(const TransformerModel& m, const Job& job, const std::function<void(JobBatch&, const Tensor& out)>& done) {
    const Plan plan = plan_job(m, job.kind, job.items, job.rows);
    Weight selected;
    if (!job.logit_tokens.empty()) {
        if (job.output != Output::last_logits) throw std::logic_error("run_job: token selection requires last_logits");
        selected = select_unembedding(m.unembed(), job.logit_tokens);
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
            Tensor logits = unembed_cpu(request.run(), selected);
            final_softcap_(m.cfg(), logits);
            done(out, logits);
        }
    });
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

}  // namespace tfi::detail

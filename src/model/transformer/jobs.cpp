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

void prepare_ablation_jobs(const TransformerModel& m, int64_t T, const std::vector<Tokens>& reference) {
    if (!use_gpu()) return;
    const int64_t L = m.cfg().n_layers;
    std::vector<std::vector<int64_t>> heads(L);
    for (int64_t i = 0; i < L; ++i)
        for (int64_t h = 0; h < m.layer_cfg(i).n_heads; ++h) heads[i].push_back(h);
    std::vector<int64_t> refs(reference.size());
    for (size_t n = 0; n < refs.size(); ++n) refs[n] = static_cast<int64_t>(n);
    plan_together(m, {{JobKind::ablation, heads}, {JobKind::ablation, {refs}}},
                  {[T](int64_t, int64_t) { return T; },
                   [&](int64_t, int64_t n) { return std::ssize(reference[n]); }});
}

std::vector<ActivationCache> run_gradient_job(const TransformerModel& m, GradientBaseline& clean,
                                              GradientBaseline& corrupt, int64_t steps,
                                              const std::function<Hooks(int64_t)>& interpolate,
                                              const std::function<Tensor(const Tensor&)>& dlogits,
                                              const NameFilter& filter) {
    const Tokens& x = corrupt.tokens;
    const int64_t P = std::ssize(x);
    const GradientPlan plan = plan_gradient_steps(m, steps, P);
    const auto& cpu_steps = plan.cpu_steps;
    const bool individual_zero = std::ranges::find(cpu_steps, 0) != cpu_steps.end();
    // The two baselines must use the same forward precision. A GPU gradient pass multiplies
    // in FP32 even with FP16 weights, so only a CPU step zero can supply the corrupted baseline.
    const bool reuse = individual_zero && !gradients_go_to_gpu(m, P);
    std::vector<ActivationCache> grads(steps);
    auto baseline = [&](GradientBaseline& b) {
        b.logits = m.run_with_cache(b.tokens, b.cache, std::move(b.filter), nullptr, true);
    };
    auto step = [&](int64_t k, ActivationCache* acts, const Hooks* hooks) {
        return gradient_pass(m, x, dlogits, grads[k], filter, acts, hooks, true);
    };
    // GPU batches share the device and retain every layer's activations. Run them in turn
    // beside the two baselines and any individual steps.
    const int64_t gpu_job = plan.gpu_batches.empty() ? 0 : 1;
    std::vector<int64_t> later;
    for (int64_t k : cpu_steps)
        if (k != 0) later.push_back(k);
    parallel_for(2 + gpu_job + std::ssize(later), [&](int64_t j) {
        if (j == 0) baseline(clean);
        else if (j == 1) {
            if (reuse) {
                ActivationCache all;
                corrupt.logits = step(0, &all, nullptr);
                for (auto& [name, act] : all)
                    if (!corrupt.filter || corrupt.filter(name)) corrupt.cache[name] = std::move(act);
            } else {
                baseline(corrupt);
                if (individual_zero) step(0, nullptr, nullptr);
            }
        } else if (j < 2 + gpu_job) {
            for (const PlanBatch& b : plan.gpu_batches) {
                std::vector<Segment> passes;
                passes.reserve(b.items.size());
                for (int64_t k : b.items) {
                    const Hooks hooks = interpolate(k);
                    passes.push_back({.len = P, .own = m.embed(x, &hooks)});
                }
                Forward request{m, passes, Output::none};
                request.layout();
                request.rows.gpu = plan.gpu;
                auto batch = m.gradients_rows(request.input(nullptr), request.rows,
                                              [&](int64_t, const Tensor& logits) { return dlogits(logits); }, filter);
                for (size_t s = 0; s < b.items.size(); ++s) grads[b.items[s]] = std::move(batch[s]);
            }
        } else {
            const int64_t k = later[j - 2 - gpu_job];
            const Hooks hooks = interpolate(k);
            step(k, nullptr, &hooks);
        }
    });
    return grads;
}

bool run_weights_job(const TransformerModel& m, double work, const std::function<bool(Gpu& gpu, bool fp16)>& run) {
    try {
        Gpu* gpu = plan_work(m, work);
        if (!gpu) return false;
        const bool half = m.weight_format() == WeightFormat::fp16;
        const bool overflow = run(*gpu, half);
        if (half) gpu->count_half(overflow);
        return !overflow || !run(*gpu, false);
    } catch (const GpuFailure&) {
        if (gpu_only()) throw;
        return false;
    }
}

}  // namespace tfi::detail

#include "model/jobs.h"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "backend/backend.h"
#include "model/ops.h"
#include "support/parallel.h"

namespace tfi::detail {

int64_t JobBatch::first(int64_t s) const { return rb_->offset.at(static_cast<size_t>(s)); }
int64_t JobBatch::rows(int64_t s) const { return rb_->len.at(static_cast<size_t>(s)); }
Tensor JobBatch::logits_from_final(const Tensor& normed) const { return m_->logits_from_final(normed, rb_); }

namespace {

// Interventions at a batch's hook points, its passes' merged where they can be (JobPass::edits).
class BatchEdits {
  public:
    // Pass edit `e` of a pass whose first row is `offset` in the batch, `len` rows.
    void add(const std::string& name, Intervention e, int64_t offset, int64_t len) {
        if (e.op == Intervention::Op::mask || !e.positions.empty())
            throw std::logic_error("run_job: masks or interventions given positions in a job's pass");
        if (e.rows.empty())
            for (int64_t r = 0; r < len; ++r) e.rows.push_back(r);
        for (int64_t& r : e.rows) {
            if (r < 0 || r >= len)
                throw std::logic_error(std::format("run_job: an intervention at {} outside its pass's rows", name));
            r += offset;
        }
        // Values for each row edited (or a projection's none) move with its rows.
        auto row_local = [](const Intervention& i) {
            return i.length > 0 && (std::ssize(i.values) == std::ssize(i.rows) * i.length ||
                                    (i.op == Intervention::Op::project && i.values.empty()));
        };
        if (row_local(e))
            for (auto& [n, f] : edits_)
                if (n == name && f.op == e.op && f.offset == e.offset && f.length == e.length && row_local(f) &&
                    f.values.empty() == e.values.empty() && f.basis == e.basis && f.complement == e.complement) {
                    f.rows.insert(f.rows.end(), e.rows.begin(), e.rows.end());
                    f.values.insert(f.values.end(), e.values.begin(), e.values.end());
                    return;
                }
        edits_.emplace_back(name, std::move(e));
    }
    void into(Hooks& hooks) {
        for (auto& [n, e] : edits_) hooks.add_intervention(n, std::move(e));
        edits_.clear();
    }

  private:
    std::vector<std::pair<std::string, Intervention>> edits_;
};

}  // namespace

// Builds and runs one batch of a job (a friend of JobBatch).
struct JobRunner {
    static void run(const Model& m, const Job& job, const PlanBatch& b, Gpu* gpu,
                    const std::function<void(JobBatch&, const Tensor&)>& done) {
        const int64_t d = m.cfg().d_model, S = std::ssize(b.items);
        RowBatch rb;
        if (job.baseline) {
            auto& prefix = rb.state.host.emplace_back();
            for (int64_t i = 0; i < m.cfg().n_layers; ++i) {
                const std::string p = std::format("blocks.{}.attn.", i);
                prefix.push_back({&job.baseline->at(p + "hook_k"), &job.baseline->at(p + "hook_v")});
            }
        }
        rb.gpu = gpu;
        rb.fp16 = m.weight_format() == WeightFormat::fp16;  // fp16 weights: the GPU's multiplies take fp16 inputs
        JobBatch out;
        out.m_ = &m;
        out.rb_ = &rb;
        out.items_ = b.items;
        out.layers_ = b.item_layers;
        out.caches_.resize(static_cast<size_t>(S));
        std::vector<JobPass> passes;
        passes.reserve(static_cast<size_t>(S));
        for (int64_t s = 0; s < S; ++s) {
            passes.push_back(job.pass(out.layer(s), out.item(s)));
            const JobPass& p = passes.back();
            if (p.len != job.rows(out.layer(s), out.item(s)))
                throw std::logic_error("run_job: a pass's rows differ from the job's");
            rb.add(p.start, p.len);
        }
        if (b.shared()) rb.join = b.item_layers;  // each pass joins at its own layer
        // The passes' inputs at their rows, and their interventions moved there.
        Tensor x({rb.rows(), d});
        BatchEdits edits;
        for (int64_t s = 0; s < S; ++s) {
            JobPass& p = passes[static_cast<size_t>(s)];
            const float* src = p.input ? p.input : p.own.ptr();
            if (!p.input && p.own.numel() != p.len * d) throw std::logic_error("run_job: a pass's input has the wrong size");
            std::copy_n(src, p.len * d, x.ptr() + rb.offset[static_cast<size_t>(s)] * d);
            for (auto& [name, e] : p.edits) edits.add(name, std::move(e), rb.offset[static_cast<size_t>(s)], p.len);
        }
        Hooks hooks;
        edits.into(hooks);
        for (const std::string& name : job.captures) {  // captures only read: a GPU pass need not stop for them
            auto keep = [&out, &rb, S](const std::string& n, Tensor& t) {
                if (t.dim() < 1 || t.shape[0] != rb.rows())
                    throw std::logic_error(std::format("run_job: capture of {} without the rows first", n));
                const int64_t row = t.numel() / t.shape[0];
                for (int64_t s = 0; s < S; ++s) {
                    Shape shape = t.shape;
                    shape[0] = rb.len[static_cast<size_t>(s)];
                    const float* from = t.ptr() + rb.offset[static_cast<size_t>(s)] * row;
                    out.caches_[static_cast<size_t>(s)][n] =
                        Tensor(std::move(shape), std::vector<float>(from, from + rb.len[static_cast<size_t>(s)] * row));
                }
            };
            hooks.add_capture([name](const std::string& n) { return n == name; }, keep);
        }
        Tensor result;
        if (job.output == JobOutput::final_rows) result = m.forward_rows_final(b.layer, std::move(x), rb, &hooks);
        else {
            result = m.forward_rows(b.layer, std::move(x), rb, &hooks);
            if (job.output == JobOutput::none) result = Tensor();
        }
        done(out, result);
    }

    static void gradients(const Model& m, const PlanBatch& b, Gpu* gpu, const std::function<JobPass(int64_t)>& pass,
                          const std::function<Tensor(int64_t, const Tensor&)>& dlogits, const NameFilter& filter,
                          const std::function<void(int64_t, ActivationCache&&)>& done) {
        const int64_t d = m.cfg().d_model;
        RowBatch rb;
        rb.gpu = gpu;
        std::vector<JobPass> passes;
        for (int64_t k : b.items) {
            passes.push_back(pass(k));
            if (passes.back().start != 0) throw std::logic_error("run_gradient_batches: a step not from position 0");
            rb.add(0, passes.back().len);
        }
        Tensor x0({rb.rows(), d});
        for (size_t s = 0; s < passes.size(); ++s) {
            const JobPass& p = passes[s];
            std::copy_n(p.input ? p.input : p.own.ptr(), p.len * d, x0.ptr() + rb.offset[s] * d);
        }
        std::vector<ActivationCache> g = m.gradients_rows(
            x0, rb, [&](int64_t s, const Tensor& logits) { return dlogits(b.items[static_cast<size_t>(s)], logits); },
            filter);
        for (size_t s = 0; s < b.items.size(); ++s) done(b.items[s], std::move(g[s]));
    }
};

void run_job(const Model& m, const Job& job, const std::function<void(JobBatch&, const Tensor& out)>& done) {
    const Plan plan = plan_job(m, job.kind, job.items, job.rows);
    parallel_for(std::ssize(plan.batches), [&](int64_t j) {
        JobRunner::run(m, job, plan.batches[static_cast<size_t>(j)], plan.gpu, done);
    });
}

void run_gradient_batches(const Model& m, const GradientPlan& plan, const std::function<JobPass(int64_t step)>& pass,
                          const std::function<Tensor(int64_t step, const Tensor& logits)>& dlogits,
                          const NameFilter& filter, const std::function<void(int64_t step, ActivationCache&&)>& done) {
    // One after another: they share the GPU, so side by side saves no time, and each holds every layer's activations.
    for (const PlanBatch& b : plan.gpu_batches) JobRunner::gradients(m, b, plan.gpu, pass, dlogits, filter, done);
}

bool run_weights_job(const Model& m, double work, const std::function<bool(Gpu& gpu, bool fp16)>& run) {
    Gpu* gpu = plan_work(m, work);
    if (!gpu) return false;
    const bool half = m.weight_format() == WeightFormat::fp16;
    const bool overflow = run(*gpu, half);
    if (half) gpu->count_half(overflow);
    return !overflow || !run(*gpu, false);
}

}  // namespace tfi::detail

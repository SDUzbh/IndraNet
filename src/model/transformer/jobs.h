// The job executor: runs a job of many passes for an analysis, which describes each pass in its own terms (where it
// starts, its input rows, its interventions on its own rows) and gets each pass's output back. The executor does the
// rest: the planner's batches (model/transformer/planner.h) and their device, fp16 multiplies for fp16 weights, the
// passes' rows stacked into each batch with their offsets, the layers where passes join a batch, the earlier positions'
// keys and values, interventions moved to the batch's rows, and the batches run in parallel. Analyses don't build
// row batches (RowBatch) or choose devices. Internal.
#pragma once

#include <cstdint>
#include <functional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "model/transformer/execution.h"
#include "model/transformer/planner.h"
#include "tfi/transformer.h"

namespace tfi::detail {

// A job of passes from several layers (a planner JobKind's items).
struct Job {
    JobKind kind = JobKind::patch_residual;
    std::vector<std::vector<int64_t>> items{};  // per layer: the items whose passes start there
    ItemRows rows{};                            // each item's rows (Segment::len), for the planner
    // Each item's pass, made where its batch runs (so in parallel).
    std::function<Segment(int64_t layer, int64_t item)> pass{};
    // Borrow the baseline's observed hook_k and hook_v for positions before each pass.
    const ActivationCache* baseline = nullptr;
    Output output = Output::last_logits;
    // For last_logits, project just these vocabulary rows in order. Empty means the full vocabulary.
    Tokens logit_tokens{};
    // Activations to capture, each pass's rows of them (JobBatch::captured). Names of activations with the rows
    // first (not attn.hook_q, hook_k, hook_v or hook_pattern).
    std::set<std::string> captures{};
};

// A batch as it ran, for the job's caller: its passes, where their rows are, and their captures or gradients.
class JobBatch {
  public:
    int64_t size() const { return std::ssize(items_); }
    int64_t layer(int64_t s) const { return layers_[static_cast<size_t>(s)]; }  // where pass s started
    int64_t item(int64_t s) const { return items_[static_cast<size_t>(s)]; }
    int64_t first(int64_t s) const;  // pass s's first row in the batch (Output::final_rows)
    int64_t rows(int64_t s) const;   // ... and its rows
    // Rows after the final norm unembedded (and softcapped), placed as this batch's passes were.
    Tensor logits_from_final(const Tensor& normed) const;
    // Pass s's captures (Job::captures: its rows, the first dimension) or gradients (run_gradient_batches).
    ActivationCache& captured(int64_t s) { return caches_[static_cast<size_t>(s)]; }

  private:
    friend void run_job(const TransformerModel&, const Job&, const std::function<void(JobBatch&, const Tensor&)>&);
    const TransformerModel* m_ = nullptr;
    const RowBatch* rb_ = nullptr;
    std::vector<int64_t> items_, layers_;
    std::vector<ActivationCache> caches_;
};

// Runs the job: done(batch, out) for each batch once it has run, batches in parallel (done too). `out` as
// Job::output says (empty for none).
void run_job(const TransformerModel& m, const Job& job, const std::function<void(JobBatch&, const Tensor& out)>& done);

// Single-sequence placement, capturing the requested non-pattern hooks without computing logits.
// pos < 0 keeps all rows; otherwise each activation contains just that position.
ActivationCache capture_sequence(const TransformerModel& m, const Tokens& tokens,
                                 const std::vector<std::string>& points, int64_t pos = -1);

// Decode groups of residual rows. Each group's original CPU multiplies were blocks of up to block
// rows (last one possibly shorter). read(i) borrows a d_model row, done(i, logits) runs in parallel.
void run_vocabulary(const TransformerModel& m, int64_t groups, int64_t rows, int64_t block,
                    const std::function<const float*(int64_t)>& read,
                    const std::function<void(int64_t, std::span<float>)>& done);

// Attribution patching's GPU batches of steps (plan_gradient_steps' gpu_batches), one after another: each step a
// whole sequence (pass(step), starting at position 0) with the metric's gradient on its logits (dlogits), the
// gradients the filter names handed to done(step, gradients).
void run_gradient_batches(const TransformerModel& m, const GradientPlan& plan,
                          const std::function<Segment(int64_t step)>& pass,
                          const std::function<Tensor(int64_t step, const Tensor& logits)>& dlogits,
                          const NameFilter& filter, const std::function<void(int64_t step, ActivationCache&&)>& done);

// Work with no row batches on the GPU (multiplies of weights only, as composition scores), when `work`
// multiply-adds repay starting it (plan_work): run(gpu, fp16) with fp16 inputs for a model with fp16 weights, and
// again in float32 if it returns true (a value too large for fp16; counted as the GPU's own fallbacks,
// Gpu::half_counts). False if the GPU did not run it (then the caller's CPU path does).
class Gpu;
bool run_weights_job(const TransformerModel& m, double work, const std::function<bool(Gpu& gpu, bool fp16)>& run);

// Fill each (rows, d_model) batch with prepare(first, x), then call done(layer, x, x W_layer)
// in order. A null model weight gives an empty span. Results are borrowed until done returns.
void run_layer_projections(const TransformerModel& m, int64_t rows, std::span<const Weight* const> weights,
                           const std::function<void(int64_t, Tensor&)>& prepare,
                           const std::function<void(int64_t, const Tensor&, std::span<const float>)>& done);
// x W with a caller-owned matrix that need only live until this call returns.
Tensor project_external(const TransformerModel& m, const Tensor& x, const Weight& w);

}  // namespace tfi::detail

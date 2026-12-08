// The job executor: runs a job of many passes for an analysis, which describes each pass in its own terms (where it
// starts, its input rows, its interventions on its own rows) and gets each pass's output back. The executor does the
// rest: the planner's batches (model/planner.h) and their device, fp16 multiplies for fp16 weights, the passes'
// rows stacked into each batch with their offsets, the layers where passes join a batch, the earlier positions'
// keys and values, interventions moved to the batch's rows, and the batches run in parallel. Analyses don't build
// row batches (RowBatch) or choose devices. Internal.
#pragma once

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "model/planner.h"
#include "tfi/model.h"

namespace tfi::detail {

struct RowBatch;

// One pass of a job: an item's rows from its layer to the last.
struct JobPass {
    int64_t start = 0;  // its first position (the earlier ones' keys and values come from the job's prefix)
    int64_t len = 0;    // its rows: positions start .. start + len - 1
    // Its residual stream where it starts, len rows of d_model: at `input`, which must stay valid until the batch has
    // run, or (input null) in `own`.
    const float* input = nullptr;
    Tensor own{};
    // Its interventions, by hook name, rows counted from its own first row (none negative; empty: every row of the
    // pass). Those of a batch's passes at one hook point with the same op and span (offset, and a length > 0) and a
    // span's values for each row edited (or projections with no values) merge into one; projections when they
    // share their basis too (the same Intervention::basis).
    std::vector<std::pair<std::string, Intervention>> edits{};
};

// What a job's batches give back: each segment's last row's logits (Model::forward_rows; JobBatch::out is
// (passes, vocab), pass s at row s), every row after the final norm (forward_rows_final; (rows, d_model), pass s at
// rows first(s) .. first(s) + rows(s) - 1), or nothing beyond the captures.
enum class JobOutput { last_logits, final_rows, none };

// A job of passes from several layers (a planner JobKind's items).
struct Job {
    JobKind kind = JobKind::patch_residual;
    std::vector<std::vector<int64_t>> items{};  // per layer: the items whose passes start there
    ItemRows rows{};                            // each item's rows (JobPass::len), for the planner
    // Each item's pass, made where its batch runs (so in parallel).
    std::function<JobPass(int64_t layer, int64_t item)> pass{};
    // Per layer, the keys and values of the positions before a pass's start ((Hkv, T, D) attn.hook_k / hook_v of
    // the run the passes branch from); empty when every pass starts at position 0.
    std::vector<const Tensor*> prefix_k{}, prefix_v{};
    JobOutput output = JobOutput::last_logits;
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
    int64_t first(int64_t s) const;  // pass s's first row in the batch (JobOutput::final_rows)
    int64_t rows(int64_t s) const;   // ... and its rows
    // Rows after the final norm unembedded (and softcapped), placed as this batch's passes were.
    Tensor logits_from_final(const Tensor& normed) const;
    // Pass s's captures (Job::captures: its rows, the first dimension) or gradients (run_gradient_batches).
    ActivationCache& captured(int64_t s) { return caches_[static_cast<size_t>(s)]; }

  private:
    friend struct JobRunner;
    const Model* m_ = nullptr;
    const RowBatch* rb_ = nullptr;
    std::vector<int64_t> items_, layers_;
    std::vector<ActivationCache> caches_;
};

// Runs the job: done(batch, out) for each batch once it has run, batches in parallel (done too). `out` as
// Job::output says (empty for none).
void run_job(const Model& m, const Job& job, const std::function<void(JobBatch&, const Tensor& out)>& done);

// Attribution patching's GPU batches of steps (plan_gradient_steps' gpu_batches), one after another: each step a
// whole sequence (pass(step), starting at position 0) with the metric's gradient on its logits (dlogits), the
// gradients the filter names handed to done(step, gradients).
void run_gradient_batches(const Model& m, const GradientPlan& plan, const std::function<JobPass(int64_t step)>& pass,
                          const std::function<Tensor(int64_t step, const Tensor& logits)>& dlogits,
                          const NameFilter& filter, const std::function<void(int64_t step, ActivationCache&&)>& done);

// Work with no row batches on the GPU (multiplies of weights only, as composition scores), when `work`
// multiply-adds repay starting it (plan_work): run(gpu, fp16) with fp16 inputs for a model with fp16 weights, and
// again in float32 if it returns true (a value too large for fp16; counted as the GPU's own fallbacks,
// Gpu::half_counts). False if the GPU did not run it (then the caller's CPU path does).
class Gpu;
bool run_weights_job(const Model& m, double work, const std::function<bool(Gpu& gpu, bool fp16)>& run);

}  // namespace tfi::detail

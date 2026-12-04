// The planner: the one place where jobs of many passes are cut into stacked row batches and given a device. A job is
// a set of items, each a run of rows that starts at a layer and goes to the last: a prompt of a list (run_batch), a
// patched site (a position or a head) of exact patching, a head of an ablation, a reference prompt of head means, a
// step of attribution patching. The planner packs them into batches of at most a job kind's rows (the settings
// patching.* and batching.*, tfi/settings.h), most expensive first so that parallel batches finish together, and
// asks the placement rules (model/placement.h) once per job whether its batches go to the GPU, so that every batch
// of a job, and the jobs meant to agree, are placed alike. Callers run the batches; they don't size or place them.
// Internal.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

namespace tfi {

class Model;

namespace detail {

class Gpu;

// What a job's items are, which sets its batches' rows.
enum class JobKind {
    patch_residual,  // exact patching of the residual stream (patching.batch_rows)
    patch_heads,     // exact patching of attention heads (patching.head_batch_rows)
    ablation,        // head ablation and reference means (patching.ablation_batch_rows)
};

// The most rows a batch of `kind` stacks: its setting, or 1 where larger multiplies are no faster
// (detail::gemm_prefers_batches: no BLAS), so that one pass per batch keeps every thread busy.
int64_t batch_rows(JobKind kind);
// For tests: residual patching's and heads' (also ablation's) rows per batch instead of the settings; 0 restores them.
void set_patch_batch_rows(int64_t residual, int64_t heads);

// A batch: items of one layer's passes, stacked.
struct PlanBatch {
    int64_t layer;                 // where its passes start
    std::vector<int64_t> items{};  // the items (positions, heads, prompts, steps), in increasing order
    int64_t rows = 0;              // stacked rows
    int64_t cost = 0;              // rows x layers run
};

// A job's batches and the device they run on (null: the CPU).
struct Plan {
    std::vector<PlanBatch> batches;
    Gpu* gpu = nullptr;
};

// The rows of item `item` of layer `layer`'s passes.
using ItemRows = std::function<int64_t(int64_t layer, int64_t item)>;

// Each layer's items in batches of at most max_rows rows, most expensive first. The batches depend only on the set
// of items, not on their order.
std::vector<PlanBatch> make_batches(std::vector<std::vector<int64_t>> items_per_layer, const ItemRows& rows,
                                    int64_t max_rows);
// Multiply-adds of the batches big enough for the GPU (placement's gpu_rows): each runs its rows from its layer to
// the last, through every block's weights.
double gpu_work(const Model& m, const std::vector<PlanBatch>& batches);

// A job of `kind`: its batches, on the GPU when the batches big enough for it add up to enough work to repay
// starting it (placement.gpu_min_work), or it has started already.
Plan plan_job(const Model& m, JobKind kind, std::vector<std::vector<int64_t>> items_per_layer, const ItemRows& rows);
// Several jobs that run one after another (mean ablation: the reference passes, then the ablations): starts the GPU
// now if their work together repays it, so that each job, planned on its own later, finds it running.
void plan_together(const Model& m, const std::vector<std::pair<JobKind, std::vector<std::vector<int64_t>>>>& jobs,
                   const std::vector<ItemRows>& rows);

// Attribution patching's steps (P rows each, forward and backward): the batches of steps that go to the GPU, and
// the steps run one at a time on the CPU (batches below detail::min_gradient_batch_rows, or every step when the
// GPU is not worth starting).
struct GradientPlan {
    std::vector<PlanBatch> gpu_batches;
    std::vector<int64_t> cpu_steps;
    Gpu* gpu = nullptr;
};
GradientPlan plan_gradient_steps(const Model& m, int64_t steps, int64_t P);

// Work with no row batches (multiplies of weights only, as composition scores): the GPU when `work` multiply-adds
// repay starting it, or null.
Gpu* plan_work(const Model& m, double work);

// A list of prompts (run_batch): consecutive prompts stacked while their rows fit in max_rows, a longer prompt alone.
// max_rows 0: the setting batching.max_rows, or with every row's logits kept (all_logits) fewer, so that a pass's
// logits stay within batching.logits_bytes. Returns each pass's first prompt, and the end.
std::vector<int64_t> plan_prompts(const Model& m, const std::vector<int64_t>& lengths, int64_t max_rows,
                                  bool all_logits);

}  // namespace detail
}  // namespace tfi

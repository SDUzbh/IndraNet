#include "model/transformer/planner.h"

#include <algorithm>
#include <atomic>
#include <utility>

#include "backend/backend.h"
#include "core/gemm.h"
#include "model/transformer/placement.h"
#include "model/transformer/projection.h"
#include "support/settings.h"
#include "tfi/device.h"
#include "tfi/transformer.h"

namespace tfi::detail {

namespace {

std::atomic<int64_t> g_batch_rows{0}, g_head_batch_rows{0};  // test overrides
std::atomic<bool> g_share_layers{true};

int64_t rows_setting(Knob k) { return gemm_prefers_batches() ? knob_int(k) : 1; }

// Attribution patching's gradient runs (steps sequences of P rows), tuned on an M5 Pro: aim for 8 batches running in
// parallel, at most patching.gradient_batch_rows rows each, and at least the rows of a batch that goes to the GPU
// (min_gradient_batch_rows).
int64_t gradient_batch_rows(const TransformerModel& m, int64_t steps, int64_t P) {
    if (g_head_batch_rows) return g_head_batch_rows.load();
    const int64_t min_rows = min_gradient_batch_rows(m);
    const int64_t most = knob_int(Knob::gradient_batch_rows);
    const int64_t per = std::min(std::max((steps + 7) / 8, (min_rows + P - 1) / P), std::max<int64_t>(1, most / P));
    return per * P;
}

}  // namespace

// The settings patching.batch_rows, head_batch_rows and ablation_batch_rows (tuned on an M5 Pro: head patching has
// few passes per layer and needs smaller batches to keep every thread busy, and ablation and reference means have
// fewer passes still: 256 rows is the GPU threshold and leaves several batches).
int64_t batch_rows(JobKind kind) {
    switch (kind) {
    case JobKind::patch_residual:
        return g_batch_rows ? g_batch_rows.load() : rows_setting(Knob::batch_rows);
    case JobKind::patch_heads:
        return g_head_batch_rows ? g_head_batch_rows.load() : rows_setting(Knob::head_batch_rows);
    case JobKind::ablation:
        return g_head_batch_rows ? g_head_batch_rows.load() : rows_setting(Knob::ablation_batch_rows);
    }
    return 1;
}

void set_patch_batch_rows(int64_t residual, int64_t heads) {
    g_batch_rows = residual;
    g_head_batch_rows = heads;
}

std::vector<PlanBatch> make_batches(std::vector<std::vector<int64_t>> items_per_layer, const ItemRows& rows,
                                    int64_t max_rows) {
    const int64_t L = std::ssize(items_per_layer);
    std::vector<PlanBatch> batches;
    for (int64_t i = 0; i < L; ++i) {
        std::ranges::sort(items_per_layer[i]);  // batches depend only on the set of items
        PlanBatch b{.layer = i};
        auto flush = [&] {
            b.cost = b.rows * (L - i);
            batches.push_back(std::move(b));
            b = PlanBatch{.layer = i};
        };
        for (int64_t item : items_per_layer[i]) {
            if (!b.items.empty() && b.rows + rows(i, item) > max_rows) flush();
            b.items.push_back(item);
            b.item_layers.push_back(i);
            b.rows += rows(i, item);
        }
        if (!b.items.empty()) flush();
    }
    std::ranges::stable_sort(batches, std::ranges::greater{}, &PlanBatch::cost);
    return batches;
}

std::vector<PlanBatch> make_shared_batches(std::vector<std::vector<int64_t>> items_per_layer, const ItemRows& rows,
                                           int64_t max_rows, int64_t shared_rows) {
    const int64_t L = std::ssize(items_per_layer);
    std::vector<PlanBatch> batches;
    PlanBatch b{.layer = -1};
    auto flush = [&] {
        if (b.items.empty()) return;
        batches.push_back(std::move(b));
        b = PlanBatch{.layer = -1};
    };
    for (int64_t i = 0; i < L; ++i) {
        std::ranges::sort(items_per_layer[i]);  // batches depend only on the set of items
        for (int64_t item : items_per_layer[i]) {
            const int64_t n = rows(i, item);
            // One layer's items up to max_rows; a batch of several layers' up to shared_rows.
            if (!b.items.empty() && b.rows + n > (b.layer < i ? std::min(shared_rows, max_rows) : max_rows)) flush();
            if (b.items.empty()) b.layer = i;
            b.items.push_back(item);
            b.item_layers.push_back(i);
            b.rows += n;
            b.cost += n * (L - i);
        }
    }
    flush();
    std::ranges::stable_sort(batches, std::ranges::greater{}, &PlanBatch::cost);
    return batches;
}

double gpu_work(const TransformerModel& m, const std::vector<PlanBatch>& batches) {
    const int64_t rows = gpu_rows(m, m.weight_format() == WeightFormat::fp16);
    double rows_x_layers = 0;
    for (const PlanBatch& b : batches)
        if (b.rows >= rows) rows_x_layers += static_cast<double>(b.cost);
    return rows_x_layers > 0 ? rows_x_layers * block_weights_per_layer(m) : 0.0;
}

namespace {
// Whether a job's batches take items of several layers (TransformerModel::run_rows lets them join at their own layer):
// patching, whose layers often hold too few sites to fill a batch (short prompts, chosen sites). Ablation's layers fill
// theirs.
bool shares_layers(JobKind kind) { return kind != JobKind::ablation && g_share_layers; }
}  // namespace

void set_share_layers(bool on) { g_share_layers = on; }

std::vector<PlanBatch> make_job_batches(JobKind kind, std::vector<std::vector<int64_t>> items_per_layer,
                                        const ItemRows& rows) {
    return shares_layers(kind) ? make_shared_batches(std::move(items_per_layer), rows, batch_rows(kind),
                                                     knob_int(Knob::shared_batch_rows))
                               : make_batches(std::move(items_per_layer), rows, batch_rows(kind));
}

Plan plan_job(const TransformerModel& m, JobKind kind, std::vector<std::vector<int64_t>> items_per_layer,
              const ItemRows& rows) {
    Plan p;
    p.batches = make_job_batches(kind, std::move(items_per_layer), rows);
    p.gpu = gpu_for_work(m, gpu_work(m, p.batches));
    return p;
}

void plan_together(const TransformerModel& m,
                   const std::vector<std::pair<JobKind, std::vector<std::vector<int64_t>>>>& jobs,
                   const std::vector<ItemRows>& rows) {
    double work = 0;
    for (size_t j = 0; j < jobs.size(); ++j)
        work += gpu_work(m, make_job_batches(jobs[j].first, jobs[j].second, rows[j]));
    if (work >= gpu_min_work()) m.gpu();
}

GradientPlan plan_gradient_steps(const TransformerModel& m, int64_t steps, int64_t P) {
    GradientPlan g;
    std::vector<int64_t> all(static_cast<size_t>(steps));
    for (int64_t k = 0; k < steps; ++k) all[static_cast<size_t>(k)] = k;
    if (!gradient_runs_use_gpu(m, steps * P)) {
        g.cpu_steps = std::move(all);
        return g;
    }
    for (PlanBatch& b : make_batches({all}, [P](int64_t, int64_t) { return P; }, gradient_batch_rows(m, steps, P))) {
        if (b.rows >= min_gradient_batch_rows(m) && (g.gpu || (g.gpu = m.gpu()))) g.gpu_batches.push_back(std::move(b));
        else g.cpu_steps.insert(g.cpu_steps.end(), b.items.begin(), b.items.end());
    }
    return g;
}

// Bound the FP32 input and projected rows of one submission to 64 MiB, or one wider row.
int64_t projection_rows(int64_t rows, int64_t width) {
    return std::min({rows, knob_int(Knob::batch_max_rows), std::max<int64_t>(1, (1 << 24) / width)});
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

VocabularyPlan plan_vocabulary(const TransformerModel& m, const VocabularyRows& layout) {
    const int64_t rows = layout.rows, block = layout.block ? layout.block : rows;
    const int64_t capacity = logits_row_limit(m);
    const int64_t limit = std::min<int64_t>({256, knob_int(Knob::batch_max_rows), capacity});
    // Direct dots and GEMM round differently. Separate short tails before stacking like rows.
    const int64_t direct = knob_int(Knob::direct_max_rows);
    VocabularyPlan plan;
    plan.tail = block <= direct ? rows : (rows % block <= direct ? rows % block : 0);
    plan.direct_batch = std::min({layout.groups * plan.tail, limit, direct});
    const int64_t total = layout.groups * (rows - plan.tail);
    plan.batch = std::min(total, limit);
    if (total && !layout.serial) {
        plan.gpu = projection_gpu(m, total, plan.batch, m.unembed().numel());
        if (plan.gpu) {
            plan.batch = gpu_unembed_rows(m, plan.batch);
            // Keep the full multiply size even when only one logits buffer fits.
            if (layout.independent && total > plan.batch && 2 * plan.batch <= capacity && num_threads() > 1)
                plan.buffers = 2;
        }
    }
    return plan;
}

Gpu* plan_work(const TransformerModel& m, double work) { return gpu_for_work(m, work); }

std::vector<int64_t> plan_prompts(const TransformerModel& m, const std::vector<int64_t>& lengths, int64_t max_rows,
                                  bool all_logits) {
    if (max_rows <= 0) {
        max_rows = knob_int(Knob::batch_max_rows);
        if (all_logits)  // every row's logits: a bounded block of them per pass
            max_rows = std::min(max_rows, logits_row_limit(m));
    }
    const int64_t n = std::ssize(lengths);
    std::vector<int64_t> starts;
    for (int64_t first = 0; first < n;) {
        starts.push_back(first);
        int64_t last = first, rows = 0;
        while (last < n && (last == first || rows + lengths[static_cast<size_t>(last)] <= max_rows))
            rows += lengths[static_cast<size_t>(last++)];
        first = last;
    }
    starts.push_back(n);
    return starts;
}

}  // namespace tfi::detail

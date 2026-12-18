// Unit tests, group "analysis": the analysis tools: lens, attribution, patching, ablation, circuits.
#include "tests.h"

#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>

#include "model/transformer/impl.h"
#include "model/transformer/jobs.h"  // internal: the job executor
#include "model/transformer/projection.h"

void test_cache_and_hooks(const std::string& name, const TransformerModel& m) {
    const Tokens t = seq(10, 3);
    ActivationCache cache;
    const Tensor logits = m.run_with_cache(t, cache);
    CHECK(cache.size() == m.hook_names().size());
    for (const auto& n : m.hook_names()) CHECK(cache.contains(n));
    CHECK(max_abs_diff(logits, m.forward(t)) == 0.f);

    // In a gated MLP, changing one row of the raw up branch scales the product at that same row.
    const std::string up = "blocks.0.mlp.hook_up", post = "blocks.0.mlp.hook_post";
    const bool gated = m.layer_cfg(0).has_mlp() && !m.layer_cfg(0).plain_mlp();
    CHECK(cache.contains(up) == gated);
    if (gated) {
        auto negate_first = [](const std::string&, Tensor& a) {
            for (int64_t j = 0; j < a.shape.back(); ++j) a.data[j] = -a.data[j];
        };
        Hooks edit_up, edit_product;
        edit_up.add(up, negate_first);
        edit_product.add(post, negate_first);
        ActivationCache edited;
        const Tensor actual = m.run_with_cache(t, edited, nullptr, &edit_up);
        CHECK(max_abs_diff(actual, m.forward(t, &edit_product)) < 1e-5f);
        CHECK(max_abs_diff(actual, logits) > 1e-6f);
        const Tensor& clean = cache.at(post);
        Tensor expected = clean;
        negate_first(post, expected);
        CHECK(max_abs_diff(edited.at(post), expected) < 1e-5f);
    }

    // Causality: changing the last token leaves earlier logits untouched.
    Tokens t2 = t;
    t2.back() = (t2.back() + 1) % m.cfg().vocab_size;
    const Tensor l2 = m.forward(t2);
    const int64_t V = m.cfg().vocab_size;
    CHECK(max_abs_diff(rows(logits, 0, 9), rows(l2, 0, 9)) == 0.f);
    CHECK(max_abs_diff(rows(logits, 9, 10), rows(l2, 9, 10)) > 0.f);

    // A zero-ablation hook changes the output.
    Hooks zero;
    zero.add("blocks.1.hook_attn_out", [](const std::string&, Tensor& a) { std::ranges::fill(a.data, 0.f); });
    CHECK(max_abs_diff(m.forward(t, &zero), logits) > 0.f);
    (void)V;
    (void)name;
}

void test_logit_lens(const TransformerModel& m) {
    const Tokens t = seq(9, 4);
    const auto lens = logit_lens(m, t, 8, 7, 3);
    CHECK(lens.front().stage == "embed");
    CHECK(lens.size() == 1 + 2 * 2 - (m.cfg().has_mlp() ? 0 : 2));
    // The last stage is the model's real output distribution.
    Tensor logits = m.forward(t);
    Tensor last = rows(logits, 8, 9);
    softmax_(last.data);
    CHECK_NEAR(lens.back().target_prob, last.data[7], 1e-5);
    CHECK(lens.back().top_tokens[0] == topk(last.data, 1)[0]);
}

// The full store observes edits and patterns, including with last-only logits. Selected
// captures skip logits and keep the same predictor as the full sequence.
void test_sequence_capture() {
    const auto m = random_model(tiny(), 9);
    const Tokens t = seq(11, 27);
    const std::string pattern = "blocks.0.attn.hook_pattern";
    auto filter = [&](const std::string& n) { return n == "hook_embed" || n == pattern || n == "hook_final"; };
    Hooks edit;
    Intervention zero = Intervention::scale(0.f);
    zero.positions = {3};
    edit.add_intervention("hook_embed", zero);
    const auto before = device();
    const bool have_gpu = m.gpu() != nullptr;
    for (const auto dev : {Device::Cpu, Device::Gpu}) {
        if (dev == Device::Gpu && !have_gpu) continue;
        set_device(dev);
        ActivationCache full, reference;
        Hooks original = edit;
        original.add_store(filter, reference);
        const auto expected = m.forward(t, &original, true);
        const auto logits = m.run_with_cache(t, full, filter, &edit, true);
        check_close(logits, expected);
        CHECK(full.size() == 3 && full.contains(pattern));
        for (const auto& [name, a] : reference) check_close(full.at(name), a);
        for (float v : full.at("hook_embed").row_view(3)) CHECK(v == 0);
        const std::vector<std::string> points{"hook_embed", "blocks.0.hook_resid_post", "hook_final"};
        const auto all = detail::capture_sequence(m, t, points);
        const auto picked = detail::capture_sequence(m, t, points, 3);
        CHECK(all.size() == points.size() && picked.size() == points.size());
        for (const auto& n : points) check_close(picked.at(n), rows(all.at(n), 3, 4));
        CHECK_THROWS(detail::capture_sequence(m, t, points, std::ssize(t)));
    }
    set_device(before);
}

// Reference the original 64-position products, independently of how the grid groups stages.
void test_lens_readouts() {
    const auto cfg = tiny([](ModelConfig& c) {
        c.max_seq_len = 80;
        c.tie_embeddings = false;
        c.final_logit_softcap = 4;
        c.layer_overrides[0] = json::parse(R"({"mlp":"none"})");
    });
    const auto before = device();
    for (const auto format : {WeightFormat::fp32, WeightFormat::fp16}) {
        const auto m = random_model(cfg, 31, format);
        const auto points = lens_hook_points(m);
        const bool have_gpu = m.gpu() != nullptr;
        for (const auto dev : {Device::Cpu, Device::Gpu}) {
            if (dev == Device::Gpu && !have_gpu) continue;
            set_device(dev);
            for (const int64_t T : {7, 67}) {
                const Tokens t = seq(T, 46);
                ActivationCache cache;
                m.run_with_cache(t, cache, [&](const auto& n) { return std::ranges::find(points, n) != points.end(); });
                set_setting("batching.logits_bytes", 17 * cfg.vocab_size * 4);
                const auto grid = lens_grid(m, t, 3);
                // Force a full matrix product split into single-row chunks, even on the scalar path.
                set_setting("cpu.direct_max_rows", 2);
                set_setting("batching.logits_bytes", 1);
                const auto lens = logit_lens_from(m, cache, 2, t[3], 3);
                Tensor stack({std::ssize(points), cfg.d_model});
                for (size_t s = 0; s < points.size(); ++s)
                    std::ranges::copy(cache.at(points[s]).row_view(2), stack.row_view(s).begin());
                Tensor expected = m.logits_from_final(m.final_norm(stack));
                reset_setting("cpu.direct_max_rows");
                reset_setting("batching.logits_bytes");
                CHECK(grid.k == 3);
                CHECK(grid.stages == std::vector<std::string>({"embed", "L0.attn", "L1.attn", "L1.mlp"}));
                CHECK(grid.top_tokens.size() == points.size() * T * 3);
                for (size_t s = 0; s < points.size(); ++s) {
                    auto p = expected.row_view(s);
                    softmax_(p);
                    CHECK(lens.at(s).stage == grid.stages[s]);
                    CHECK(lens.at(s).top_tokens == topk(p, 3));
                    CHECK(lens.at(s).target_rank == rank_of(p, t[3]));
                    CHECK_NEAR(lens.at(s).target_prob, p[t[3]], 1e-6);
                    const Tensor normed = m.final_norm(cache.at(points[s]));
                    for (int64_t p = 0; p < T; p += 64) {
                        Tensor logits = m.logits_from_final(rows(normed, p, std::min(T, p + 64)));
                        for (int64_t j = 0; j < logits.shape[0]; ++j) {
                            const size_t i = s * T + p + j;
                            auto v = logits.row_view(j);
                            softmax_(v);
                            const auto best = topk(v, 3);
                            for (size_t k = 0; k < best.size(); ++k) {
                                CHECK(grid.top_tokens.at(i * 3 + k) == best[k]);
                                CHECK_NEAR(grid.top_probs.at(i * 3 + k), v[best[k]], 1e-6);
                            }
                            if (p + j + 1 == T) {
                                CHECK(grid.next_rank.at(i) == -1 && std::isnan(grid.next_prob.at(i)));
                            } else {
                                const auto id = t[p + j + 1];
                                CHECK(grid.next_rank.at(i) == rank_of(v, id));
                                CHECK_NEAR(grid.next_prob.at(i), v[id], 1e-6);
                            }
                        }
                    }
                }
            }
            set_device(before);
        }
    }
}

// Two groups of five GEMM rows and two direct rows. A three-row workspace splits
// the GEMM into chunks of 3, 3, 3 and 1, followed by the two direct tails.
void test_vocabulary_rows(Device dev) {
    if (dev == Device::Gpu && !detail::Gpu::create()) return;
    const auto before = device();
    const int threads = static_cast<int>(setting("cpu.threads"));
    const auto cfg = tiny([](ModelConfig& c) { c.final_logit_softcap = 1.5f; });
    const int64_t two_buffers = 6 * cfg.vocab_size * 4;
    set_num_threads(2);
    set_setting("cpu.direct_max_rows", 2);
    set_setting("batching.max_rows", 3);
    for (const auto format : {WeightFormat::fp32, WeightFormat::fp16}) {
        set_device(dev);
        const auto m = random_model(cfg, 61, format);
        const Tensor input = m.embed(seq(14, 13));
        const detail::VocabularyRows layout{.groups = 2, .rows = 7, .block = 5, .independent = true};
        set_setting("batching.logits_bytes", two_buffers - 1);
        const auto plan = detail::plan_vocabulary(m, layout);
        CHECK(plan.buffers == 1 && plan.tail == 2 && plan.direct_batch == 2 && plan.batch == 3);
        CHECK((plan.gpu != nullptr) == (dev == Device::Gpu));

        enum class Fail { none, submit, consume, prepare };
        std::vector<int> outputs;
        auto run = [&](bool expect_overlap, Fail fail = Fail::none) {
            std::vector<int> fills(14);
            outputs.assign(14, 0);
            Tensor got({14, cfg.vocab_size});
            std::promise<void> second;
            auto ready = second.get_future();
            auto fill = [&](int64_t i, float* dst) {
                ++fills.at(i);
                if (i == 3) {
                    second.set_value();
                    if (fail == Fail::submit) detail::set_gpu_fail_chunks(1);
                    if (fail == Fail::prepare) throw std::runtime_error("prepare");
                }
                std::ranges::copy(input.row_view(i), dst);
            };
            detail::run_vocabulary(m, layout, fill, [&](int64_t i, std::span<float> logits) {
                ++outputs.at(i);
                // Hold the first readout open until the next input starts.
                if (i == 0 && expect_overlap && ready.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
                    throw std::logic_error("second fill did not overlap the first readout");
                if (i == 0 && fail == Fail::consume) throw std::runtime_error("consume");
                std::ranges::copy(logits, got.row_view(i).begin());
            });
            CHECK(fills == std::vector<int>(14, 1) && outputs == fills);
            return got;
        };
        const auto single = run(false);
        for (int64_t first : {0, 7}) {
            const auto normed = m.final_norm(rows(input, first, first + 7));
            check_close(rows(single, first, first + 5), m.logits_from_final(rows(normed, 0, 5)));
            check_close(rows(single, first + 5, first + 7), m.logits_from_final(rows(normed, 5, 7)));
        }
        if (dev == Device::Gpu) {
            set_setting("batching.logits_bytes", two_buffers);
            CHECK(run(true).data == single.data);
        }
        // Scheduling and failure handling are independent of weight precision.
        if (format == WeightFormat::fp32) continue;
        if (dev == Device::Cpu) {
            set_setting("batching.logits_bytes", 1);
            CHECK_THROWS(run(false, Fail::consume));
            CHECK(outputs[0] == 1 && std::all_of(outputs.begin() + 1, outputs.end(), [](int n) { return n == 0; }));
            continue;
        }

        CHECK(detail::plan_vocabulary(m, {2, 7, 5}).buffers == 1);
        CHECK(detail::plan_vocabulary(m, {.groups = 1, .rows = 3, .independent = true}).buffers == 1);
        set_num_threads(1);
        CHECK(detail::plan_vocabulary(m, layout).buffers == 1);
        set_num_threads(2);
        for (auto fail : {Fail::submit, Fail::prepare}) {
            CHECK_THROWS(run(true, fail));
            CHECK(outputs == std::vector<int>({1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
        }
        set_device(Device::Cpu);
        const auto cpu = run(false);
        set_device(Device::Both);
        detail::set_gpu_min_rows(1);
        const auto replay = run(true, Fail::submit);
        CHECK(rows(replay, 0, 3).data == rows(single, 0, 3).data);
        CHECK(rows(replay, 3, 14).data == rows(cpu, 3, 14).data);
        CHECK_THROWS(run(true, Fail::consume));
        CHECK(outputs[0] == 1 && std::all_of(outputs.begin() + 3, outputs.end(), [](int n) { return n == 0; }));
        detail::set_gpu_fail_chunks(0);
        detail::set_gpu_min_rows(0);
    }
    reset_setting("batching.max_rows");
    reset_setting("batching.logits_bytes");
    reset_setting("cpu.direct_max_rows");
    set_num_threads(threads);
    set_device(before);
}

void test_dla(const TransformerModel& m) {
    const Tokens t = seq(11, 5);
    const DLAResult r = direct_logit_attribution(m, t, 10, 3, 4);
    CHECK_NEAR(r.sum, r.actual, 1e-3 * std::max(1.f, std::fabs(r.actual)));
    // The actual value is the pre-softcap logit difference; without softcap it equals the logits.
    if (!m.cfg().final_logit_softcap) {
        const Tensor logits = m.forward(t);
        CHECK_NEAR(r.actual, logit_metric(logits, 10, 3, 4), 1e-4);
    }
    const DLAResult single = direct_logit_attribution(m, t, 10, 3);
    CHECK_NEAR(single.sum, single.actual, 1e-3 * std::max(1.f, std::fabs(single.actual)));
}

void test_batched_directions() {
    const auto m = random_model(tiny([](ModelConfig& c) { c.tie_embeddings = false; }), 42);
    const auto previous = device();
    const bool have_gpu = m.gpu() != nullptr;
    set_device(Device::Cpu);
    const std::vector<Tokens> prompts{{2, 1}, {3}, {4, 5, 6}, {9, 8}, {1, 2, 3}};
    const Tokens pos{-1, 0, 1, -2, -1}, target{7, 2, 7, 8, 1}, other{3, -1, 7, 2, -1};
    std::vector<DLAResult> ref;
    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto p = pos[i] < 0 ? pos[i] + std::ssize(prompts[i]) : pos[i];
        ref.push_back(direct_logit_attribution(m, prompts[i], p, target[i], other[i]));
    }
    const int64_t d = m.cfg().d_model;
    Tensor j({d, d}), u({std::ssize(target), d});
    for (int64_t i = 0; i < d * d; ++i) j.data[i] = std::sin(0.342f * i);
    for (size_t i = 0; i < target.size(); ++i) std::ranges::copy(m.unembed().row(target[i]).data, u.ptr() + i * d);
    set_setting("batching.max_rows", 3);
    for (auto dev : {Device::Cpu, Device::Gpu}) {
        if (dev == Device::Gpu && !have_gpu) continue;
        set_device(dev);
        const auto got = direct_logit_attribution_batch(m, prompts, pos, target, other);
        CHECK(got.size() == ref.size());
        for (size_t i = 0; i < got.size(); ++i) {
            CHECK(got[i].labels == ref[i].labels);
            CHECK_NEAR(got[i].actual, ref[i].actual, 1e-4);
            CHECK_NEAR(got[i].sum, ref[i].sum, 1e-4);
            CHECK(got[i].values.size() == ref[i].values.size());
            for (size_t k = 0; k < got[i].values.size(); ++k) CHECK_NEAR(got[i].values[k], ref[i].values[k], 1e-4);
        }
        for (bool half : {false, true}) {
            JacobianLens lens;
            lens.layers = {0};
            lens.J.push_back(half ? Weight::fp16(j) : Weight(j));
            const auto expected = matmul(u, lens.at(0).to_tensor());
            check_close(lens.token_vectors(m, 0, target), expected);
            CHECK(lens.token_vectors(m, 0, {}).shape == Shape({0, d}));
        }
    }
    reset_setting("batching.max_rows");
    set_device(previous);
}

void test_patching(const TransformerModel& m) {
    const HalfTolerance half_tolerance(m);  // fp16 weights: the GPU rounds its multiplies' inputs
    const Tokens clean = seq(8, 6);
    Tokens corrupt = clean;
    corrupt[3] = (corrupt[3] + 7) % m.cfg().vocab_size;
    const PatchResult r = patch_residual(m, clean, corrupt, "resid_pre", 7, 1, 2);
    // At layer 0 only position 3 differs, so patching it restores the clean run exactly.
    CHECK_NEAR(r.values.at({0, 3}), 1.0, 1e-4);
    for (int64_t p = 0; p < 8; ++p)
        if (p != 3) CHECK_NEAR(r.values.at({0, p}), 0.0, 1e-4);
    // Positions before the change are identical in both runs at every layer.
    for (int64_t l = 0; l < 2; ++l)
        for (int64_t p = 0; p < 3; ++p) CHECK_NEAR(r.values.at({l, p}), 0.0, 1e-4);
    const PatchResult heads = patch_heads(m, clean, corrupt, 7, 1, 2);
    CHECK(heads.values.shape == (Shape{2, 4}));
    CHECK_THROWS(patch_residual(m, clean, Tokens(7, 0), "resid_pre", 6, 1, 2));
    CHECK_THROWS(patch_residual(m, clean, corrupt, "nope", 7, 1, 2));

    // values = effect / gap wherever a site exists.
    CHECK(r.normalized());
    for (int64_t i = 0; i < r.values.numel(); ++i)
        if (!std::isnan(r.effect.data[i])) CHECK_NEAR(r.values.data[i], r.effect.data[i] / r.gap(), 1e-5);
}

void test_patching_edge_cases(const TransformerModel& m) {
    const bool has_mlp = m.layer_cfg(0).has_mlp();
    // Identical inputs: zero gap. No NaN effects, values undefined (all NaN), nothing claims to restore.
    const Tokens t = seq(8, 11);
    const std::vector<std::string> sites = {"resid_pre", "mlp_out"};
    for (const std::string& site : sites) {
        const PatchResult r = patch_residual(m, t, t, site, 7, 1, 2);
        CHECK(!r.normalized());
        CHECK(r.gap() == 0.f);
        for (float v : r.values.data) CHECK(std::isnan(v));
        for (float e : r.effect.data) {
            if (site == "mlp_out" && !has_mlp) CHECK(std::isnan(e));  // no such site: NaN effect
            else CHECK(e == 0.f);
        }
    }
    const PatchResult heads = patch_heads(m, t, t, 7, 1, 2);
    CHECK(!heads.normalized());
    for (float e : heads.effect.data) CHECK(e == 0.f);

    // A change after `pos` cannot affect it (causality): also a zero gap, not NaN effects.
    Tokens later = t;
    later[7] = (later[7] + 1) % m.cfg().vocab_size;
    const PatchResult causal = patch_residual(m, t, later, "resid_pre", 5, 1, 2);
    CHECK(!causal.normalized());
    for (int64_t l = 0; l < m.cfg().n_layers; ++l) CHECK(causal.effect.at({l, 0}) == 0.f);

    // Missing sites stay NaN in both tensors when normalized.
    if (!has_mlp) {
        Tokens corrupt = t;
        corrupt[2] = (corrupt[2] + 3) % m.cfg().vocab_size;
        const PatchResult r = patch_residual(m, t, corrupt, "mlp_out", 7, 1, 2);
        for (int64_t i = 0; i < r.values.numel(); ++i)
            CHECK(std::isnan(r.values.data[i]) && std::isnan(r.effect.data[i]));
    }
}

// cpu_parts false leaves out what doesn't involve the GPU (forward_from, the CPU's batched passes), for
// callers that already ran it on the same model and only change a GPU setting.
void test_optimized_patching_matches_naive(const TransformerModel& m, bool cpu_parts) {
    const HalfTolerance half_tolerance(m);  // fp16 weights: the GPU rounds its multiplies' inputs
    const Tokens t = seq(9, 51);
    if (cpu_parts) {  // forward_from reproduces forward exactly from any layer's cached input
        ActivationCache cache;
        const Tensor full = m.run_with_cache(t, cache);
        for (int64_t l = 0; l <= m.cfg().n_layers; ++l) {
            const Tensor start = l < m.cfg().n_layers ? cache.at(std::format("blocks.{}.hook_resid_pre", l))
                                                      : cache.at(std::format("blocks.{}.hook_resid_post", l - 1));
            CHECK(max_abs_diff(m.forward_from(l, start), full) == 0.f);
        }
        CHECK_THROWS(m.forward_from(-1, cache.at("blocks.0.hook_resid_pre")));
        CHECK_THROWS(m.forward_from(0, Tensor({9, m.cfg().d_model + 1})));
    }

    Tokens corrupt = t;
    corrupt[2] = (corrupt[2] + 5) % m.cfg().vocab_size;
    corrupt[6] = (corrupt[6] + 9) % m.cfg().vocab_size;
    const int64_t last = m.cfg().n_layers - 1;
    const NaiveRefs naive = naive_refs(m, t, corrupt);
    // A corruption late in the prompt: head passes recompute only the positions from it on, and before it (pos 3)
    // nothing differs, so every head's effect is exactly 0.
    Tokens late = t;
    late[7] = (late[7] + 3) % m.cfg().vocab_size;
    Tensor late_heads;
    {
        const Device before = device();
        set_device(Device::Cpu);
        late_heads = naive_patch_heads(m, t, late, 8, 1, 2);
        set_device(before);
    }
    std::vector<bool> gpu_modes;
    if (cpu_parts) gpu_modes.push_back(false);
    if (m.gpu()) gpu_modes.push_back(true);
    for (const bool gpu : gpu_modes) {
        detail::set_gpu_min_rows(gpu ? 1 : std::numeric_limits<int64_t>::max());
        detail::set_gpu_min_work(gpu ? 1 : 0);
        for (const auto& [residual, heads] : std::vector<std::pair<int64_t, int64_t>>{{1, 1}, {5, 9}, {0, 0}}) {
            detail::set_patch_batch_rows(residual, heads);
            for (int64_t pos : {8, 3}) {
                for (const std::string site : {"resid_pre", "resid_mid", "attn_out", "mlp_out", "resid_post"}) {
                    const PatchResult r = patch_residual(m, t, corrupt, site, pos, 1, 2);
                    check_close(r.effect, naive.residual.at({pos, site}));
                    // After the last layer's attention, earlier positions cannot reach `pos`: exactly 0.
                    if (site != "resid_pre" && !std::isnan(r.effect.at({last, 0})))
                        for (int64_t q = 0; q < pos; ++q) CHECK(r.effect.at({last, q}) == 0.f);
                }
                check_close(patch_heads(m, t, corrupt, pos, 1, 2).effect, naive.heads.at({pos, 2}));
                check_close(patch_heads(m, t, corrupt, pos, 1, -1).effect, naive.heads.at({pos, -1}));
            }
            check_close(patch_heads(m, t, late, 8, 1, 2).effect, late_heads);
            for (float v : patch_heads(m, t, late, 3, 1, 2).effect.data) CHECK(v == 0.f || std::isnan(v));
            check_ablation_matches_naive(m, t, naive.ablation);
        }
        // The thread count never changes a result.
        detail::set_patch_batch_rows(5, 9);
        set_num_threads(1);
        const Tensor p1 = patch_residual(m, t, corrupt, "attn_out", 8, 1, 2).effect;
        const Tensor h1 = patch_heads(m, t, corrupt, 8, 1, 2).effect;
        set_num_threads(4);
        CHECK(num_threads() == 4);
        CHECK(same_values(patch_residual(m, t, corrupt, "attn_out", 8, 1, 2).effect, p1));
        CHECK(same_values(patch_heads(m, t, corrupt, 8, 1, 2).effect, h1));
        set_num_threads(1);
        const std::vector<Tokens> refs = {seq(9, 61), seq(9, 62), seq(9, 63), seq(5, 64)};
        const Tensor a1 = head_ablation(m, t, Ablation::Mean, {refs.begin(), refs.begin() + 3});
        const Tensor pooled1 = head_means(m, refs, 9).layers.back();
        set_num_threads(4);
        CHECK(same_values(head_ablation(m, t, Ablation::Mean, {refs.begin(), refs.begin() + 3}), a1));
        CHECK(same_values(head_means(m, refs, 9).layers.back(), pooled1));
        set_num_threads(0);
        // Batches of several layers' sites (each joining at its layer) = batches of one layer's: the same passes.
        detail::set_patch_batch_rows(0, 0);
        const Tensor shared_r = patch_residual(m, t, corrupt, "resid_mid", 8, 1, 2).effect;
        const Tensor shared_h = patch_heads(m, t, corrupt, 8, 1, 2).effect;
        detail::set_share_layers(false);
        check_close(shared_r, patch_residual(m, t, corrupt, "resid_mid", 8, 1, 2).effect);
        check_close(shared_h, patch_heads(m, t, corrupt, 8, 1, 2).effect);
        detail::set_share_layers(true);
    }
    detail::set_patch_batch_rows(0, 0);
    // A copy of the model gets its own GPU context (the context caches weights by address) and the
    // same results.
    if (m.gpu()) {
        detail::set_gpu_min_rows(1);
        detail::set_gpu_min_work(1);
        const TransformerModel copy = m;
        CHECK(copy.gpu() != nullptr && copy.gpu() != m.gpu());
        check_close(patch_residual(copy, t, corrupt, "resid_pre", 8, 1, 2).effect,
                    patch_residual(m, t, corrupt, "resid_pre", 8, 1, 2).effect);
        // set_use_gpu(false) gives the CPU result bit for bit, even where the GPU would be used.
        detail::set_gpu_min_rows(std::numeric_limits<int64_t>::max());
        const Tensor cpu = patch_residual(m, t, corrupt, "resid_pre", 8, 1, 2).effect;
        const Tensor cpu_heads = patch_heads(m, t, corrupt, 8, 1, 2).effect;
        detail::set_gpu_min_rows(1);
        detail::set_gpu_min_work(1);
        set_use_gpu(false);
        CHECK(same_values(patch_residual(m, t, corrupt, "resid_pre", 8, 1, 2).effect, cpu));
        CHECK(same_values(patch_heads(m, t, corrupt, 8, 1, 2).effect, cpu_heads));
        set_use_gpu(true);

        // A model with fp16 weights: its GPU multiplies take fp16 inputs, really (they differ from its CPU passes,
        // whose arithmetic is float32), close to naive patching (errors around 1e-3 relative), the same for any thread
        // count; with the GPU off, its CPU passes.
        std::map<std::string, Tensor> w;
        for (const auto& [name, weight] : m.weights()) w[name] = weight.to_tensor();
        const TransformerModel m16(m.cfg(), w, WeightFormat::fp16);
        set_use_gpu(false);
        const Tensor cpu16 = patch_residual(m16, t, corrupt, "attn_out", 8, 1, 2).effect;
        set_use_gpu(true);
        CHECK(max_abs_diff(patch_residual(m16, t, corrupt, "attn_out", 8, 1, 2).effect, cpu16) > 0.f);
        auto check_fp16 = [](const Tensor& got, const Tensor& want) {
            CHECK(got.shape == want.shape);
            float scale = 1.f;
            for (float v : want.data)
                if (!std::isnan(v)) scale = std::max(scale, std::fabs(v));
            for (int64_t i = 0; i < got.numel() && got.shape == want.shape; ++i)
                if (std::isnan(want.data[i])) CHECK(std::isnan(got.data[i]));
                else CHECK_NEAR(got.data[i], want.data[i], 2e-2 * scale);
        };
        for (int64_t pos : {8, 3}) {
            for (const std::string site : {"resid_pre", "attn_out", "mlp_out"})
                check_fp16(patch_residual(m16, t, corrupt, site, pos, 1, 2).effect, naive.residual.at({pos, site}));
            check_fp16(patch_heads(m16, t, corrupt, pos, 1, 2).effect, naive.heads.at({pos, 2}));
        }
        set_num_threads(1);
        const Tensor f1 = patch_residual(m16, t, corrupt, "attn_out", 8, 1, 2).effect;
        set_num_threads(4);
        CHECK(same_values(patch_residual(m16, t, corrupt, "attn_out", 8, 1, 2).effect, f1));
        set_num_threads(0);
        set_use_gpu(false);
        CHECK(same_values(patch_residual(m16, t, corrupt, "attn_out", 8, 1, 2).effect, cpu16));
        set_use_gpu(true);
    }
    detail::set_gpu_min_rows(0);
    detail::set_gpu_min_work(0);
    set_use_gpu(false);
    CHECK(!use_gpu());
    set_use_gpu(true);
    CHECK(use_gpu());
}

void test_patch_readout() {
    const auto cfg = tiny([](ModelConfig& c) {
        c.tie_embeddings = false;
        c.final_logit_softcap = 1.25;
        c.vocab_size = 83;
    });
    const Tokens clean = seq(11, 72), corrupt = seq(11, 99);
    for (const auto format : {WeightFormat::fp16, WeightFormat::fp32}) {
        const auto m = random_model(cfg, 53, format);
        for (const int64_t other : {0, 82, -1}) {
            const auto r = patch_residual(m, clean, corrupt, "resid_pre", 8, 82, other);
            const auto h = patch_heads(m, clean, corrupt, 8, 82, other);
            check_close(r.effect, naive_patch(m, clean, corrupt, "resid_pre", 8, 82, other));
            check_close(h.effect, naive_patch_heads(m, clean, corrupt, 8, 82, other));
            if (other == 82) {
                for (const auto* result : {&r, &h}) {
                    CHECK(!result->normalized());
                    for (float e : result->effect.data) CHECK(e == 0);
                    for (float v : result->values.data) CHECK(std::isnan(v));
                }
            }
        }
    }
}

void test_patch_gap_threshold() {
    PatchResult r;
    r.clean_metric = 5.f, r.corrupt_metric = 5.f;
    CHECK(!r.normalized());
    r.corrupt_metric = 5.f - 1e-7f;  // float noise around a real metric
    CHECK(!r.normalized());
    r.corrupt_metric = 4.9f;  // small but genuine
    CHECK(r.normalized());
    r.clean_metric = 0.f, r.corrupt_metric = 1e-3f;
    CHECK(r.normalized());
    r.clean_metric = NAN;
    CHECK(!r.normalized());
}

void test_mean_ablation(const TransformerModel& m) {
    const int64_t V = m.cfg().vocab_size;
    const Tokens t = seq(10, 21);
    const std::vector<Tokens> refs = {seq(10, 31), seq(10, 32), seq(10, 33)};
    const HeadMeans means = head_means(m, refs, 10);
    CHECK(means.per_position());

    // No future leak: editing only the input's last token never moves earlier logits.
    Tokens t2 = t;
    t2.back() = (t2.back() + 1) % V;
    for (int64_t l = 0; l < m.cfg().n_layers; ++l) {
        const Hooks hk = ablate_head(m, l, 0, Ablation::Mean, &means);
        CHECK(max_abs_diff(rows(m.forward(t, &hk), 0, 9), rows(m.forward(t2, &hk), 0, 9)) == 0.f);
    }

    // Means come from the references: an input that is its own reference is left unchanged, exactly
    // (every head already equals its mean, so no pass runs).
    for (float v : head_ablation(m, t, Ablation::Mean, {t}).data)
        if (!std::isnan(v)) CHECK(v == 0.f);

    // References of other lengths give one pooled mean, written at every position.
    const std::vector<Tokens> other = {seq(6, 41), seq(9, 42)};
    const HeadMeans pooled = head_means(m, other, 10);
    CHECK(!pooled.per_position());
    const int64_t H = m.layer_cfg(0).n_heads, D = m.layer_cfg(0).head_dim();
    std::vector<double> expect(D, 0.0);
    for (const Tokens& r : other) {
        ActivationCache c;
        m.run_with_cache(r, c, [](const std::string& n) { return n == "blocks.0.attn.hook_z"; });
        const Tensor& z = c.at("blocks.0.attn.hook_z");
        for (int64_t p = 0; p < z.shape[0]; ++p)
            for (int64_t e = 0; e < D; ++e) expect[e] += z.data[(p * H + 1) * D + e] / 15.0;  // 6 + 9 positions
    }
    const Hooks hk = ablate_head(m, 0, 1, Ablation::Mean, &pooled);
    ActivationCache after;
    m.run_with_cache(t, after, [](const std::string& n) { return n == "blocks.0.attn.hook_z"; }, &hk);
    const Tensor& z = after.at("blocks.0.attn.hook_z");
    for (int64_t p = 0; p < 10; p += 3)
        for (int64_t e = 0; e < D; ++e) CHECK_NEAR(z.data[(p * H + 1) * D + e], expect[e], 1e-5);

    // Refusals: no references, or per-position means used on an input of another length.
    CHECK_THROWS(head_ablation(m, t, Ablation::Mean));
    CHECK_THROWS(ablate_head(m, 0, 0, Ablation::Mean));
    const Hooks wrong = ablate_head(m, 0, 0, Ablation::Mean, &means);
    CHECK_THROWS(m.forward(seq(7, 1), &wrong));
    CHECK_THROWS(ablate_head(m, 0, 99, Ablation::Zero));
}

void test_ablation_and_scores(const TransformerModel& m) {
    const Tensor abl = head_ablation(m, seq(12, 7), Ablation::Mean, {seq(12, 8), seq(12, 9)});
    CHECK(abl.shape == (Shape{2, 4}));
    for (float v : abl.data) CHECK(std::isfinite(v));
    const HeadScores s = head_scores(m, 6, 2, 0);
    CHECK(s.induction.shape == (Shape{2, 4}));
    for (float v : s.previous_token.data) CHECK(v >= 0.f && v <= 1.f + 1e-5f);
    CHECK(s.top_two_hop.size() == 5);
}

// Sum every path through the intermediate token, including positions with zero causal weight.
// Cross head and reduction tiles separately. A one-token window ties all the candidate pairs.
void test_two_hop_scores() {
    for (const int64_t seg : {3, 5, 65}) {
        const auto cfg = tiny([&](ModelConfig& c) {
            c.max_seq_len = 2 * seg;
            c.n_layers = 3;
            c.layer_overrides[0] = json::parse(R"({"n_heads":2})");
            if (seg == 3) {
                c.n_layers = 6;
                c.n_heads = 64;
                c.n_kv_heads = 1;
                c.d_head = 2;
                c.mlp = "none";
            }
            if (seg == 5) c.sliding_window = 1;
        });
        const auto m = random_model(cfg, 87);
        std::mt19937_64 rng(15);
        std::uniform_int_distribution<int64_t> tok(0, cfg.vocab_size - 1);
        std::vector<TwoHop> expected;
        for (int sample = 0; sample < 2; ++sample) {
            Tokens tokens(2 * seg);
            for (int64_t i = 0; i < seg; ++i) tokens[i] = tokens[i + seg] = tok(rng);
            ActivationCache cache;
            m.run_with_cache(tokens, cache, [](const auto& name) { return name.ends_with("hook_pattern"); });
            size_t index = 0;
            for (int a = 0; a < cfg.n_layers; ++a)
                for (int b = a + 1; b < cfg.n_layers; ++b) {
                    const auto& w = cache.at(std::format("blocks.{}.attn.hook_pattern", a));
                    const auto& r = cache.at(std::format("blocks.{}.attn.hook_pattern", b));
                    for (int64_t i = 0; i < w.shape[0]; ++i)
                        for (int64_t j = 0; j < r.shape[0]; ++j) {
                            double sum = 0;
                            for (int64_t t = seg; t < 2 * seg; ++t)
                                for (int64_t k = 0; k < 2 * seg; ++k)
                                    sum += double(r.at({j, t, k})) * w.at({i, k, t - seg + 1});
                            if (!sample)
                                expected.push_back({std::format("L{}H{}", a, i), std::format("L{}H{}", b, j), 0});
                            expected[index++].score += static_cast<float>(sum / (2 * seg));
                        }
                }
        }
        std::ranges::sort(expected, std::ranges::greater{}, &TwoHop::score);
        const auto scores = head_scores(m, seg, 2, 15);
        CHECK(scores.top_two_hop.size() == 5);
        for (size_t i = 0; i < scores.top_two_hop.size(); ++i) {
            const auto& pair = scores.top_two_hop[i];
            CHECK(pair.writer == expected[i].writer && pair.reader == expected[i].reader);
            CHECK_NEAR(pair.score, expected[i].score, 1e-7);
        }
    }
}

void test_composition_matches_direct(const TransformerModel& m) {
    // The low-rank formula must equal the direct d x d computation.
    const Composition c = composition_scores(m);
    const int64_t H = m.cfg().n_heads;
    for (int64_t a = 0; a < H; a += 3)
        for (int64_t b = 0; b < H; b += 2) {
            const HeadWeights w = head_weights(m, 0, a), r = head_weights(m, 1, b);
            const Tensor ov = ov_matrix(w), qk = qk_matrix(r), ov2 = ov_matrix(r);
            const float k = frobenius(matmul(qk, ov)) / (frobenius(qk) * frobenius(ov));
            const float q = frobenius(matmul(transpose2d(qk), ov)) / (frobenius(qk) * frobenius(ov));
            const float v = frobenius(matmul(ov2, ov)) / (frobenius(ov2) * frobenius(ov));
            const int64_t N = 2 * H, i = a, j = H + b;
            CHECK_NEAR(c.k.data[i * N + j], k, 1e-4);
            CHECK_NEAR(c.q.data[i * N + j], q, 1e-4);
            CHECK_NEAR(c.v.data[i * N + j], v, 1e-4);
        }
    CHECK(std::isnan(c.k.data[0]));  // same layer
    const float base = composition_random_baseline(m, 16);
    CHECK(base > 0.f && base < 1.f);
}

// circuits: factored OV paths = the direct product (up to rounding at near-ties); the all-pairs
// scores = one path at a time, bit for bit; nothing depends on the thread count.
void test_circuits_fast_paths(const TransformerModel& m) {
    const int64_t n = 40, H = m.cfg().n_heads, N = 2 * H;
    const Tensor single = ov_copying_scores(m, n), pair = ov_pair_copying_scores(m, n);
    CHECK(pair.shape == (Shape{N, N}));
    for (int64_t a = 0; a < N; ++a)
        for (int64_t b = 0; b < N; ++b) {
            const int64_t la = a / H, ha = a % H, lb = b / H, hb = b % H;
            if (la >= lb) {
                CHECK(std::isnan(pair.data[a * N + b]));
                continue;
            }
            CHECK(pair.data[a * N + b] == ov_path_copying(m, {{la, ha}, {lb, hb}}, n));
            CHECK_NEAR(pair.data[a * N + b], direct_ov_path(m, {{la, ha}, {lb, hb}}, n),
                       1.5 / n);  // a near-tie may flip
        }
    for (int64_t l = 0; l < 2; ++l)
        for (int64_t h = 0; h < H; ++h) {
            CHECK(single.at({l, h}) == ov_path_copying(m, {{l, h}}, n));
            CHECK_NEAR(single.at({l, h}), direct_ov_path(m, {{l, h}}, n), 1.5 / n);
        }
    auto same = [](const Tensor& x, const Tensor& y) {  // bit for bit, NaN where the other is NaN
        if (x.shape != y.shape) return false;
        for (size_t i = 0; i < x.data.size(); ++i)
            if (!(x.data[i] == y.data[i] || (std::isnan(x.data[i]) && std::isnan(y.data[i])))) return false;
        return true;
    };
    set_num_threads(1);
    const Composition c1 = composition_scores(m);
    const float base1 = composition_random_baseline(m, 8);
    const Tensor single1 = ov_copying_scores(m, n), pair1 = ov_pair_copying_scores(m, n);
    set_num_threads(4);
    const Composition c4 = composition_scores(m);
    CHECK(same(c1.q, c4.q) && same(c1.k, c4.k) && same(c1.v, c4.v));
    CHECK(composition_random_baseline(m, 8) == base1);
    CHECK(same(single1, single) && same(pair1, pair));
    set_num_threads(0);
    CHECK(composition_random_baseline(m, 8, 1) != base1);  // the seed matters
}

void test_copying_and_positional() {
    // A head whose OV circuit is the identity copies every token.
    TransformerModel m = random_model(tiny([](ModelConfig& c) {
        c.mlp = "none";
        c.norm = "none";
        c.positional = "learned";
        c.n_heads = 1;
        c.d_head = 16;
    }));
    std::map<std::string, Tensor> w;
    for (const auto& [name, weight] : m.weights()) w[name] = weight.to_tensor();
    for (int64_t l = 0; l < 2; ++l) {
        const std::string p = std::format("blocks.{}.attn.", l);
        Tensor I({16, 16});
        for (int64_t i = 0; i < 16; ++i) I.at({i, i}) = 1.f;
        w[p + "v_proj.weight"] = I;
        w[p + "o_proj.weight"] = I;
    }
    TransformerModel id(m.cfg(), w);
    const Tensor copy = ov_copying_scores(id);
    CHECK(copy.data[0] > 0.9f);
    CHECK_NEAR(ov_path_copying(id, {{0, 0}, {1, 0}}), copy.data[0], 1e-6);  // identity twice is still identity
    CHECK_THROWS(ov_path_copying(id, {{1, 0}, {0, 0}}));
    CHECK(ov_path_copying(random_model(tiny()), {{0, 1}}) < 0.5f);
    const Tensor pqk = positional_qk(id, 0, 0, 8);
    CHECK(pqk.shape == (Shape{8, 8}));
    CHECK_NEAR(pqk.at({0, 0}), 1.0, 1e-6);
    CHECK(pqk.at({2, 5}) == 0.f);
    CHECK_THROWS(positional_qk(random_model(tiny()), 0, 0, 8));
}

void test_post_norm_dla_refused() {
    TransformerModel m = random_model(tiny([](ModelConfig& c) {
        c.norm_position = "post";
        c.norm = "layernorm";
    }));
    CHECK_THROWS(direct_logit_attribution(m, seq(5, 1), 4, 1));
    // A single post-norm layer in a pre-norm model breaks additivity just the same.
    TransformerModel mixed = random_model(tiny([](ModelConfig& c) {
        c.norm = "layernorm";
        c.layer_overrides[1] = json::parse(R"({"norm_position": "post"})");
    }));
    CHECK_THROWS(direct_logit_attribution(mixed, seq(5, 1), 4, 1));
}

void test_nan_never_matches() {
    Tensor a({3}, {1.f, 2.f, 3.f}), b = a;
    b.data[1] = NAN;
    CHECK(std::isnan(max_abs_diff(a, b)));
    CHECK(std::isnan(max_abs_diff(b, a)));
    CHECK(std::isnan(max_abs_diff(b, b)));
    CHECK(!(max_abs_diff(a, b) <= 1e-4f));  // the golden test's comparison must fail
    Tensor inf = a;
    inf.data[0] = INFINITY;
    CHECK(max_abs_diff(inf, inf) == 0.f);
    CHECK(std::isinf(max_abs_diff(inf, a)));
}

// Layers with different head counts and head sizes: every per-head tool must use each layer's own count.
void test_heterogeneous_heads() {
    const ModelConfig c = tiny([](ModelConfig& c) {
        c.n_layers = 3;
        c.layer_overrides[0] = json::parse(R"({"n_heads": 2})");               // 2 heads of size 8
        c.layer_overrides[2] = json::parse(R"({"n_heads": 8, "d_head": 2})");  // 8 heads of size 2
    });
    const TransformerModel m = random_model(c, 3);
    CHECK(m.max_heads() == 8);
    const Tokens t = seq(10, 2);
    Tokens corrupt = t;
    corrupt[4] = (corrupt[4] + 1) % 50;
    auto check_layout = [](const Tensor& x) {
        CHECK(x.shape == (Shape{3, 8}));
        CHECK(std::isfinite(x.at({0, 1})));
        CHECK(std::isnan(x.at({0, 2})));  // layer 0 has only 2 heads
        CHECK(std::isnan(x.at({1, 4})));  // layer 1 has 4
        CHECK(std::isfinite(x.at({2, 7})));
    };
    const HeadScores s = head_scores(m, 5, 2, 0);
    check_layout(s.induction);
    check_layout(s.previous_token);
    CHECK(s.top_two_hop.size() == 5);
    check_layout(head_ablation(m, t, Ablation::Mean, {seq(10, 5), seq(10, 6)}));
    check_layout(head_ablation(m, t, Ablation::Zero));
    check_layout(patch_heads(m, t, corrupt, 9, 1, 2).values);
    check_layout(attribution_patch_heads(m, t, corrupt, 9, 1, 2).values);
    const PatchResult mixed = mixed_patch_heads(m, t, corrupt, 9, 1, 2, 1000);
    check_layout(mixed.values);
    for (int64_t i = 0; i < mixed.effect.numel(); ++i)  // every existing head measured, no missing one
        CHECK(mixed.exact[i] == (std::isnan(mixed.estimate.data[i]) ? 0 : 1));
    check_layout(ov_copying_scores(m, 32));

    const Composition comp = composition_scores(m);
    CHECK(comp.labels.size() == 14);
    CHECK(comp.labels[13] == "L2H7");
    CHECK(std::isnan(comp.k.at({0, 1})));  // same layer
    // L0H1 -> L2H3 (indices 1 and 9) matches the direct d x d computation despite different head sizes.
    const HeadWeights w = head_weights(m, 0, 1), r = head_weights(m, 2, 3);
    const Tensor ov = ov_matrix(w), qk = qk_matrix(r);
    CHECK_NEAR(comp.k.at({1, 9}), frobenius(matmul(qk, ov)) / (frobenius(qk) * frobenius(ov)), 1e-4);
    // Two-head OV paths use the same head order and handle different head sizes.
    const Tensor pair = ov_pair_copying_scores(m, 32);
    CHECK(pair.shape == (Shape{14, 14}));
    CHECK(std::isnan(pair.at({0, 1})) && std::isnan(pair.at({9, 2})));
    CHECK(pair.at({1, 9}) == ov_path_copying(m, {{0, 1}, {2, 3}}, 32));
    CHECK(pair.at({3, 13}) == ov_path_copying(m, {{1, 1}, {2, 7}}, 32));

    const DLAResult dla = direct_logit_attribution(m, t, 9, 1, 2);
    CHECK_NEAR(dla.sum, dla.actual, 1e-3 * std::max(1.f, std::fabs(dla.actual)));
    CHECK(std::ranges::find(dla.labels, "L2H7") != dla.labels.end());
    CHECK(std::ranges::find(dla.labels, "L0H2") == dla.labels.end());
}

// forward_cached, in chunks of every size, gives forward()'s rows; the cache holds hook_k / hook_v; a
// copy or a truncated cache continues on its own; hooks see the new rows and their edits carry over.
void test_forward_cached(const TransformerModel& m) {
    const int64_t T = 12, L = m.cfg().n_layers;
    const Tokens t = seq(T, 61);
    ActivationCache acts;
    const Tensor full = m.run_with_cache(t, acts);
    for (const std::vector<int64_t>& chunks : std::vector<std::vector<int64_t>>{
             {12}, {5, 1, 1, 1, 1, 1, 1, 1}, {3, 4, 5}, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}}) {
        KVCache cache;
        std::vector<Tensor> parts;
        int64_t at = 0;
        for (int64_t n : chunks) {
            const Tokens part(t.begin() + at, t.begin() + at + n);
            parts.push_back(m.forward_cached(part, cache));
            at += n;
            CHECK(cache.size() == at);
        }
        check_close(stack_rows(parts), full);
        for (int64_t l = 0; l < L; ++l) {
            check_close(cache.keys(l), acts.at(std::format("blocks.{}.attn.hook_k", l)));
            check_close(cache.values(l), acts.at(std::format("blocks.{}.attn.hook_v", l)));
        }
    }
    KVCache cache;
    check_close(m.forward_cached(Tokens(t.begin(), t.begin() + 7), cache, nullptr, true), rows(full, 6, 7));
    // A copy continues on its own, with other tokens; the original is untouched.
    KVCache branch = cache;
    Tokens other(t.begin(), t.begin() + 7);
    other.push_back((t[7] + 3) % m.cfg().vocab_size);
    check_close(m.forward_cached({other[7]}, branch), rows(m.forward(other), 7, 8));
    CHECK(branch.size() == 8 && cache.size() == 7);
    check_close(m.forward_cached(Tokens(t.begin() + 7, t.end()), cache), rows(full, 7, T));
    // Truncated back to 4 positions, then continued.
    cache.truncate(4);
    CHECK(cache.size() == 4);
    check_close(m.forward_cached(Tokens(t.begin() + 4, t.end()), cache), rows(full, 4, T));
    CHECK_THROWS(cache.truncate(13));
    CHECK_THROWS(cache.truncate(-1));
    CHECK_THROWS(m.forward_cached({}, cache));
    cache.truncate(0);
    CHECK(cache.empty());
    CHECK_THROWS(cache.keys(0));

    // Hooks on a cached step see its rows: the pattern of the new queries over every key.
    {
        KVCache c;
        m.forward_cached(Tokens(t.begin(), t.begin() + 9), c);
        ActivationCache seen;
        Hooks capture;
        capture.add_filter([](const std::string&) { return true; },
                           [&](const std::string& n, Tensor& a) { seen[n] = a; });
        m.forward_cached(Tokens(t.begin() + 9, t.end()), c, &capture);
        for (int64_t l = 0; l < L; ++l) {
            const std::string p = std::format("blocks.{}.", l);
            check_close(seen.at(p + "attn.hook_pattern"), pattern_rows(acts.at(p + "attn.hook_pattern"), 9, 3));
            check_close(seen.at(p + "hook_resid_post"), rows(acts.at(p + "hook_resid_post"), 9, T));
        }
        check_close(seen.at("hook_final"), rows(acts.at("hook_final"), 9, T));
        if (m.cfg().embedding_positional())
            check_close(seen.at("hook_pos_embed"), rows(acts.at("hook_pos_embed"), 9, T));
    }
    // rerun_cached: a cached position computed again from a block, from its input there, gives the same row,
    // keys and values, and the positions after it keep theirs; with hooks from that block on, the row, keys
    // and values are those of a step of that token with the hooks.
    {
        auto first_positions = [](const Tensor& k, int64_t n) {
            const int64_t H = k.shape[0], P = k.shape[1], D = k.shape[2];
            Tensor out({H, n, D});
            for (int64_t h = 0; h < H; ++h)
                std::copy(k.ptr() + h * P * D, k.ptr() + (h * P + n) * D, out.ptr() + h * n * D);
            return out;
        };
        KVCache c;
        m.forward_cached(t, c);
        const std::string top = std::format("blocks.{}.", L - 1);
        Hooks edit;
        edit.add(top + "attn.hook_k", [](const std::string&, Tensor& k) {
            for (float& x : k.data) x *= 1.5f;
        });
        edit.add(top + "hook_resid_post", [](const std::string&, Tensor& a) {
            for (float& x : a.data) x *= 0.5f;
        });
        for (int64_t b : {int64_t(0), L - 1})
            for (int64_t p : {int64_t(0), int64_t(4), T - 1}) {
                const Tensor in = rows(acts.at(std::format("blocks.{}.hook_resid_pre", b)), p, p + 1);
                KVCache r = c;
                check_close(m.rerun_cached(b, p, in, r), rows(full, p, p + 1));
                CHECK(r.size() == T);
                for (int64_t l = 0; l < L; ++l) {
                    check_close(r.keys(l), acts.at(std::format("blocks.{}.attn.hook_k", l)));
                    check_close(r.values(l), acts.at(std::format("blocks.{}.attn.hook_v", l)));
                }
                KVCache step = c;
                step.truncate(p);
                const Tensor want = m.forward_cached({t[static_cast<size_t>(p)]}, step, &edit);
                KVCache got = c;
                check_close(m.rerun_cached(b, p, in, got, &edit), want);
                for (int64_t l = 0; l < L; ++l) {
                    check_close(first_positions(got.keys(l), p + 1), step.keys(l));
                    check_close(first_positions(got.values(l), p + 1), step.values(l));
                }
                if (p + 3 > T)
                    continue;  // continued by a step of several tokens (the GPU, in that mode): it reads the new values
                got.truncate(p + 1);
                const Tokens rest(t.begin() + p + 1, t.end());
                check_close(m.forward_cached(rest, got), m.forward_cached(rest, step));
            }
        const Tensor in0 = rows(acts.at("blocks.0.hook_resid_pre"), 0, 1);
        KVCache r = c;
        CHECK_THROWS(m.rerun_cached(L, 0, in0, r));
        CHECK_THROWS(m.rerun_cached(-1, 0, in0, r));
        CHECK_THROWS(m.rerun_cached(0, T, in0, r));
        CHECK_THROWS(m.rerun_cached(0, 0, rows(acts.at("blocks.0.hook_resid_pre"), 0, 2), r));
        KVCache none;
        CHECK_THROWS(m.rerun_cached(0, 0, in0, none));
        // rerun_final: a position's logits from hook_final's output there, the cache left as it was.
        for (int64_t p : {int64_t(0), int64_t(4), T - 1}) {
            const KVCache before = c;
            check_close(m.rerun_final(p, rows(acts.at("hook_final"), p, p + 1), c), rows(full, p, p + 1));
            CHECK(c.size() == before.size());
            for (int64_t l = 0; l < L; ++l) check_close(c.keys(l), before.keys(l));
        }
        const Tensor f0 = rows(acts.at("hook_final"), 0, 1);
        CHECK_THROWS(m.rerun_final(T, f0, c));
        CHECK_THROWS(m.rerun_final(-1, f0, c));
        CHECK_THROWS(m.rerun_final(0, rows(acts.at("hook_final"), 0, 2), c));
        CHECK_THROWS(m.rerun_final(0, f0, none));
    }
    // Edits at every step = the same edits on the whole pass: zeroing a head's z, scaling keys (what
    // later tokens read from the cache) and editing the pattern.
    {
        Hooks edit;
        edit.add("blocks.0.attn.hook_z", [](const std::string&, Tensor& z) {
            const int64_t D = z.shape[2];
            for (int64_t r = 0; r < z.shape[0]; ++r) std::fill_n(z.ptr() + r * z.shape[1] * D, D, 0.f);
        });
        edit.add(std::format("blocks.{}.attn.hook_k", L - 1), [](const std::string&, Tensor& k) {
            for (float& x : k.data) x *= 1.5f;
        });
        edit.add("blocks.0.attn.hook_pattern", [](const std::string&, Tensor& P) {  // the first key's weight, doubled
            const int64_t nk = P.shape[2];
            for (int64_t r = 0; r < P.shape[0] * P.shape[1]; ++r) P.data[r * nk] *= 2.f;
        });
        const Tensor want = m.forward(t, &edit);
        KVCache c;
        std::vector<Tensor> parts{m.forward_cached(Tokens(t.begin(), t.begin() + 5), c, &edit)};
        for (int64_t i = 5; i < T; ++i) parts.push_back(m.forward_cached({t[i]}, c, &edit));
        check_close(stack_rows(parts), want);
    }
    // Another model's cache is refused; a failed call leaves the cache as it was.
    {
        KVCache c;
        m.forward_cached(Tokens(t.begin(), t.begin() + 3), c);
        const TransformerModel wider = random_model(tiny([](ModelConfig& cf) { cf.n_layers = 3; }), 1);
        CHECK_THROWS(wider.forward_cached({1}, c));
        Hooks bad;
        bad.add("blocks.0.attn.hook_k", [](const std::string&, Tensor& k) { k = Tensor({1, 1, 1}); });
        CHECK_THROWS(m.forward_cached({1, 2}, c, &bad));
        CHECK(c.size() == 3);
        check_close(m.forward_cached(Tokens(t.begin() + 3, t.end()), c), rows(full, 3, T));
    }
    if (m.cfg().positional == "learned") {  // positions past max_seq_len are refused, the cache unchanged
        KVCache c;
        m.forward_cached(seq(m.cfg().max_seq_len, 2), c);
        CHECK_THROWS(m.forward_cached({1}, c));
        CHECK(c.size() == m.cfg().max_seq_len);
    }
}

// forward_cached on a KVBatch: three sequences of different lengths, continued in uneven steps (one
// sitting a step out), each = its own whole pass; hooks see the stacked rows; hook_pattern is refused.
void test_forward_cached_batch(const TransformerModel& m) {
    const std::vector<Tokens> text = {seq(14, 81), seq(11, 82), seq(16, 83)};
    std::vector<Tensor> full;
    for (const Tokens& t : text) full.push_back(m.forward(t));
    KVBatch batch(3);
    std::vector<int64_t> at = {0, 0, 0};
    std::vector<std::vector<Tensor>> parts(3);
    const std::vector<std::vector<int64_t>> steps = {{5, 9, 1}, {1, 0, 1}, {1, 1, 4}, {3, 1, 1}, {4, 0, 9}};
    for (const auto& step : steps) {
        std::vector<Tokens> toks(3);
        int64_t rows = 0;
        for (int i = 0; i < 3; ++i) {
            toks[i] = Tokens(text[i].begin() + at[i], text[i].begin() + at[i] + step[i]);
            rows += step[i];
        }
        Hooks seen;
        int64_t got_rows = -1;
        seen.add_capture([](const std::string& n) { return n == "blocks.0.hook_resid_post"; },
                         [&](const std::string&, Tensor& a) { got_rows = a.shape[0]; });
        const std::vector<Tensor> lg = m.forward_cached(toks, batch, &seen);
        CHECK(got_rows == rows);
        for (int i = 0; i < 3; ++i) {
            CHECK(lg[i].empty() == (step[i] == 0));
            if (step[i]) parts[i].push_back(lg[i]);
            at[i] += step[i];
            CHECK(batch[i].size() == at[i]);
        }
    }
    for (int i = 0; i < 3; ++i) check_close(stack_rows(parts[i]), rows(full[i], 0, at[i]));
    // last_only: each sequence's last row
    KVBatch b2(2);
    const std::vector<Tensor> last =
        m.forward_cached({Tokens(text[0].begin(), text[0].begin() + 6), Tokens(text[1].begin(), text[1].begin() + 3)},
                         b2, nullptr, true);
    check_close(last[0], rows(full[0], 5, 6));
    check_close(last[1], rows(full[1], 2, 3));
    Hooks pattern;
    pattern.add_capture([](const std::string& n) { return n == "blocks.0.attn.hook_pattern"; },
                        [](const std::string&, Tensor&) {});
    CHECK_THROWS(m.forward_cached({Tokens{1}, Tokens{2}}, b2, &pattern));
    CHECK_THROWS(m.forward_cached({Tokens{1}}, b2));  // one token list per sequence
}

// run_batch: prompts of different lengths stacked into passes of at most max_rows rows (here 10: [7, 3], [12]
// alone, [1, 9]), each prompt's logits and activations = its own pass's, at every row, the last, chosen positions or
// none; hooks run on the stacked passes; bad arguments refused; the logit lens and DLA over prompt lists.
void test_run_batch(const TransformerModel& m) {
    const std::vector<Tokens> prompts = {seq(7, 101), seq(3, 102), seq(12, 103), seq(1, 104), seq(9, 105)};
    const std::vector<std::vector<int64_t>> where = {{0, -1, 3}, {2}, {-1, 0, 5, 5}, {0}, {}};
    const int64_t V = m.cfg().vocab_size;
    // Rows `pos` of a (T, ...) or, heads first, (H, T, D) activation.
    auto pick = [](const Tensor& a, std::vector<int64_t> pos, bool heads) {
        const int64_t T = heads ? a.shape[1] : a.shape[0];
        for (int64_t& p : pos) p = p < 0 ? p + T : p;
        Shape s = a.shape;
        s[heads ? 1 : 0] = std::ssize(pos);
        Tensor out(s);
        const int64_t H = heads ? a.shape[0] : 1, w = a.numel() / (H * T);
        for (int64_t h = 0; h < H; ++h)
            for (size_t i = 0; i < pos.size(); ++i)
                std::copy_n(a.ptr() + (h * T + pos[i]) * w, w, out.ptr() + (h * std::ssize(pos) + static_cast<int64_t>(i)) * w);
        return out;
    };
    const std::vector<std::string> names = {"hook_embed", "blocks.0.attn.hook_k", "blocks.0.attn.hook_z",
                                            "blocks.1.hook_resid_post", "hook_final"};
    std::vector<Tensor> full;
    std::vector<ActivationCache> caches;
    for (const Tokens& p : prompts) {
        ActivationCache c;
        full.push_back(m.run_with_cache(p, c));
        caches.push_back(std::move(c));
    }
    BatchOptions o;
    o.max_rows = 10;
    o.positions = where;
    o.capture = [&](const std::string& n) {
        return std::ranges::find(names, n) != names.end() || n == "blocks.0.attn.hook_pattern";
    };
    for (BatchRows rows : {BatchRows::all, BatchRows::last, BatchRows::positions, BatchRows::none}) {
        o.logits = rows;
        o.capture_rows = rows;
        const BatchResult r = run_batch(m, prompts, o);
        CHECK(r.logits.size() == prompts.size() && r.activations.size() == prompts.size());
        for (size_t i = 0; i < prompts.size() && r.logits.size() == prompts.size(); ++i) {
            const int64_t T = std::ssize(prompts[i]);
            const std::vector<int64_t> pos = rows == BatchRows::all    ? [&] {
                std::vector<int64_t> a;
                for (int64_t t = 0; t < T; ++t) a.push_back(t);
                return a;
            }()
                                             : rows == BatchRows::last ? std::vector<int64_t>{T - 1}
                                             : rows == BatchRows::positions ? where[i]
                                                                            : std::vector<int64_t>{};
            if (rows == BatchRows::none) CHECK(r.logits[i].shape == (Shape{0, V}));
            else check_close(r.logits[i], pick(full[i], pos, false));
            // and hook_pattern: the kept rows of the prompt's pattern
            const std::string pat = "blocks.0.attn.hook_pattern";
            CHECK(r.activations[i].size() == names.size() + (rows == BatchRows::none ? 0 : 1));
            if (rows != BatchRows::none && r.activations[i].contains(pat))
                check_close(r.activations[i].at(pat), pick(caches[i].at(pat), pos, true));
            for (const std::string& n : names) {
                CHECK(r.activations[i].contains(n));
                if (r.activations[i].contains(n))
                    check_close(r.activations[i].at(n), pick(caches[i].at(n), pos, n.ends_with("hook_k")));
            }
        }
    }
    // A hook on the stacked passes: zeroing block 0's MLP output, = each prompt's pass with the same hook.
    Hooks zero;
    zero.add("blocks.0.hook_mlp_out", [](const std::string&, Tensor& a) { std::ranges::fill(a.data, 0.f); });
    BatchOptions z;
    z.logits = BatchRows::all;
    z.hooks = &zero;
    const BatchResult zr = run_batch(m, prompts, z);  // the default max_rows: one pass
    for (size_t i = 0; i < prompts.size(); ++i) check_close(zr.logits[i], m.forward(prompts[i], &zero));
    BatchOptions bad;
    bad.logits = BatchRows::positions;
    CHECK_THROWS(run_batch(m, prompts, bad));                       // no positions
    bad.positions = {{0}, {3}, {0}, {0}, {0}};                      // prompt 1 has 3 tokens
    CHECK_THROWS(run_batch(m, prompts, bad));
    CHECK_THROWS(run_batch(m, {Tokens{1}, Tokens{}}));               // an empty prompt
    CHECK(run_batch(m, {}).logits.empty());

    // The logit lens and DLA over the prompt list = one prompt at a time.
    const std::vector<int64_t> at = {3, -1, 11, 0, -2}, target = {1, 2, 3, 4, 5};
    const std::vector<std::vector<LensEntry>> lenses = logit_lens_batch(m, prompts, at, target, 3);
    bool post = m.cfg().norm_position == "post";
    for (int64_t l = 0; l < m.cfg().n_layers; ++l) post = post || m.layer_cfg(l).norm_position == "post";
    std::vector<DLAResult> dlas;
    if (post) CHECK_THROWS(direct_logit_attribution_batch(m, prompts, at, target, {7}));
    else dlas = direct_logit_attribution_batch(m, prompts, at, target, {7});
    CHECK(lenses.size() == prompts.size());
    for (size_t i = 0; i < prompts.size() && lenses.size() == prompts.size(); ++i) {
        const int64_t p = at[i] < 0 ? at[i] + std::ssize(prompts[i]) : at[i];
        const std::vector<LensEntry> want = logit_lens(m, prompts[i], p, target[i], 3);
        CHECK(lenses[i].size() == want.size());
        for (size_t s = 0; s < want.size() && lenses[i].size() == want.size(); ++s) {
            CHECK(lenses[i][s].stage == want[s].stage);
            CHECK(lenses[i][s].target_rank == want[s].target_rank);
            CHECK_NEAR(lenses[i][s].target_prob, want[s].target_prob, 1e-4 + g_half_tol);
            CHECK_NEAR(lenses[i][s].top_probs[0], want[s].top_probs[0], 1e-4 + g_half_tol);
        }
        if (post) continue;
        const DLAResult d = direct_logit_attribution(m, prompts[i], p, target[i], 7);
        CHECK(dlas[i].labels == d.labels);
        check_close(Tensor({1, std::ssize(d.values)}, dlas[i].values), Tensor({1, std::ssize(d.values)}, d.values));
        CHECK_NEAR(dlas[i].actual, d.actual, 1e-4 * std::max(1.f, std::fabs(d.actual)) + g_half_tol);
    }
    CHECK_THROWS(logit_lens_batch(m, prompts, {0, 0}));  // a position list of the wrong length
    CHECK_THROWS(logit_lens_batch(m, prompts, {-8}));    // prompt 1 has 3 tokens
}

// Three independent streams end at an explicit stop, EOS, and the length limit.
// Drive the final residual so the expected sequence and the trace after the edit are both known.
void test_generation_stops() {
    const auto base = random_model(tiny([](ModelConfig& cfg) { cfg.norm = "none"; }), 27);
    std::map<std::string, Tensor> weights;
    for (const auto& [name, w] : base.weights()) weights[name] = w.to_tensor();
    // With tied one-hot embeddings the edited coordinate always wins by one logit.
    auto& embed = weights.at("embed.weight");
    std::ranges::fill(embed.data, 0.f);
    for (int i = 0; i < 3; ++i) embed.row_view(i)[i] = 1.f;
    TransformerModel m(base.cfg(), std::move(weights));
    const double prob = std::exp(1.) / (std::exp(1.) + m.cfg().vocab_size - 1);
    const std::vector<Tokens> prompts = {{1, 2}, {4, 5, 6}, {3}};
    const Tensor inputs = m.embed({0, 1, 2});
    m.set_eos_tokens({1});
    GenerateOptions opts;
    opts.stop_tokens = {0};
    opts.max_new_tokens = 4;
    opts.trace.dla = false;
    for (bool eos : {true, false}) {
        opts.stop_at_eos = eos;
        std::vector<Tokens> expected{{0}, {2, 1}, Tokens(4, 2)};
        if (!eos) expected[1].resize(4, 1);
        auto edits = [&](int stream) {
            Hooks h;
            h.add("blocks.1.hook_resid_post", [&, stream](const std::string&, Tensor& a) {
                const int source = stream == 1 && a.shape[0] > 1 ? 2 : stream;
                std::ranges::copy(inputs.row_view(source), a.row_view(a.shape[0] - 1).begin());
            });
            return h;
        };
        auto a = edits(0), b = edits(1), c = edits(2);
        std::vector<std::vector<TraceStep>> traces;
        CHECK(generate_batch(m, prompts, opts, {&a, &b, &c}, &traces) == expected);
        for (int i = 0; i < 3; ++i) {
            auto h = edits(i);
            std::vector<TraceStep> single;
            CHECK(generate(m, prompts[i], opts, &h, &single) == expected[i]);
            for (const auto* steps : {&single, &traces.at(i)}) {
                CHECK(steps->size() == expected[i].size());
                for (size_t k = 0; k < steps->size(); ++k) {
                    const auto& s = steps->at(k);
                    CHECK(s.token == expected[i].at(k) && s.position == std::ssize(prompts[i]) - 1 + int64_t(k));
                    CHECK_NEAR(s.prob, prob, 1e-5);
                    CHECK(!s.lens.empty());
                    if (!s.lens.empty()) CHECK_NEAR(s.lens.back().target_prob, s.prob, 1e-5);
                }
            }
        }
    }
}

// generate_batch = generate() on each prompt (seed + i), hooks reaching only their sequence, early
// stoppers sitting out, traces as generate()'s; bad arguments refused.
void test_generate_batch(const TransformerModel& m) {
    const std::vector<Tokens> prompts = {seq(5, 91), seq(8, 92), seq(3, 93)};
    GenerateOptions o;
    o.max_new_tokens = 6;
    // greedy: each token is the whole pass's argmax (up to a near tie)
    const std::vector<Tokens> greedy = generate_batch(m, prompts, o);
    for (size_t i = 0; i < prompts.size(); ++i) {
        CHECK(greedy[i].size() == 6);
        Tokens text = prompts[i];
        for (int64_t tkn : greedy[i]) {
            const Tensor lg = m.forward(text);
            const float* last = lg.ptr() + (lg.shape[0] - 1) * lg.shape[1];
            const int64_t want = std::max_element(last, last + lg.shape[1]) - last;
            CHECK(tkn == want || std::fabs(last[tkn] - last[want]) < 1e-4f);
            text.push_back(tkn);
        }
    }
    // sampling: sequence i = generate() with seed + i; a hook for sequence 1 only
    o.temperature = 1.0;
    o.seed = 3;
    Hooks halve;
    halve.add("blocks.0.hook_attn_out", [](const std::string&, Tensor& a) {
        for (float& v : a.data) v *= 0.5f;
    });
    const std::vector<Tokens> sampled = generate_batch(m, prompts, o, {nullptr, &halve, nullptr});
    for (size_t i = 0; i < prompts.size(); ++i) {
        GenerateOptions oi = o;
        oi.seed = o.seed + i;
        CHECK(sampled[i] == generate(m, prompts[i], oi, i == 1 ? &halve : nullptr));
    }
    // a sequence that stops early sits the rest out; the others go on
    o.temperature = 0;
    o.stop_tokens = {greedy[0][0]};
    const std::vector<Tokens> stopped = generate_batch(m, prompts, o);
    CHECK(stopped[0].size() == 1 && stopped[0][0] == greedy[0][0]);
    for (size_t i = 1; i < prompts.size(); ++i) {
        GenerateOptions oi = o;
        CHECK(stopped[i] == generate(m, prompts[i], oi));
    }
    o.stop_tokens.clear();
    // traces: as generate()'s
    if (m.cfg().norm_position != "post") {
        std::vector<std::vector<TraceStep>> traces;
        const std::vector<Tokens> traced = generate_batch(m, prompts, o, {}, &traces);
        CHECK(traced == greedy && traces.size() == prompts.size());
        for (size_t i = 0; i < prompts.size() && i < traces.size(); ++i) {
            std::vector<TraceStep> one;
            generate(m, prompts[i], o, nullptr, &one);
            CHECK(traces[i].size() == one.size());
            for (size_t k = 0; k < one.size() && k < traces[i].size(); ++k) {
                CHECK(traces[i][k].token == one[k].token && traces[i][k].position == one[k].position);
                CHECK_NEAR(traces[i][k].prob, one[k].prob, 1e-4);
                for (size_t s = 0; s < one[k].lens.size() && s < traces[i][k].lens.size(); ++s)
                    CHECK_NEAR(traces[i][k].lens[s].target_prob, one[k].lens[s].target_prob, 1e-4);
                for (size_t c = 0; c < one[k].dla.values.size() && c < traces[i][k].dla.values.size(); ++c)
                    CHECK_NEAR(traces[i][k].dla.values[c], one[k].dla.values[c],
                               1e-3 * std::max(1.f, std::fabs(one[k].dla.values[c])));
            }
        }
    }
    CHECK_THROWS(generate_batch(m, prompts, o, {nullptr}));  // hooks: none or one per prompt
    GenerateOptions cb = o;
    cb.on_token = [](int64_t) { return true; };
    CHECK_THROWS(generate_batch(m, prompts, cb));
    GenerateOptions att = o;
    att.trace.attention_top = 2;
    std::vector<std::vector<TraceStep>> t;
    CHECK_THROWS(generate_batch(m, prompts, att, {}, &t));
    CHECK(generate_batch(m, {}, o).empty());
}

// KVCache::clamped(): an fp16 cache counts the keys and values it cut off at fp16's limit as it stored them, from CPU
// and GPU steps alike (on the current device); truncating drops the dropped positions' counts. A float32 cache, or
// one whose values all fit, counts none. generate() and generate_batch() pass the count on (kv_clamped).
void test_kv_clamped(const TransformerModel& m16, const TransformerModel& m32) {
    const Tokens t = seq(7, 75);
    Hooks huge;
    huge.add("blocks.0.attn.hook_k", [](const std::string&, Tensor& a) {
        for (float& v : a.data) v *= 1e6f;
    });
    // Before rounding: values past 65520 (the first that rounds to infinity) must be cut off, and from 65488 up
    // they may round to 65504.
    int64_t must = 0, may = 0;
    Hooks seen;
    seen.extend(huge);
    seen.add_capture([](const std::string& n) { return n.ends_with(".hook_k") || n.ends_with(".hook_v"); },
                     [&](const std::string&, Tensor& a) {
                         for (float v : a.data) {
                             must += std::fabs(v) > 65520.f;
                             may += std::fabs(v) >= 65488.f;
                         }
                     });
    {
        const Device d = device();
        set_device(Device::Cpu);
        m16.forward(t, &seen);
        set_device(d);
    }
    KVCache c;
    m16.forward_cached(Tokens(t.begin(), t.begin() + 4), c, &huge);
    for (int64_t i : {4, 5, 6}) m16.forward_cached({t[i]}, c, &huge);
    const int64_t n = c.clamped();
    CHECK(must > 0 && must <= n && n <= may);
    int64_t at_limit = 0;
    for (int64_t l = 0; l < m16.cfg().n_layers; ++l)
        for (const Tensor& kv : {c.keys(l), c.values(l)})
            for (float v : kv.data) at_limit += std::fabs(v) == 65504.f;
    CHECK(at_limit == n);
    CHECK(KVCache(c).clamped() == n);
    c.truncate(4);
    CHECK(c.clamped() > 0 && c.clamped() < n);
    c.clear();
    CHECK(c.clamped() == 0);
    KVCache plain, c32;
    m16.forward_cached(t, plain);
    m32.forward_cached(t, c32, &huge);
    CHECK(plain.clamped() == 0 && c32.clamped() == 0);
    GenerateOptions o;
    o.max_new_tokens = 2;
    int64_t got = -1;
    o.kv_clamped = &got;
    generate(m16, t, o, &huge);
    CHECK(got > 0);
    generate(m16, t, o);
    CHECK(got == 0);
    got = -1;
    generate_batch(m16, {t, Tokens(t.begin(), t.begin() + 3)}, o, {nullptr, &huge});
    CHECK(got > 0);
    generate_batch(m16, {t, t}, o);
    CHECK(got == 0);
}

// generate(): greedy = argmax of forward() step by step; stop tokens, max_new_tokens, on_token; hooks
// apply at every step; sampling is reproducible from its seed and follows top_k / top_p.
void test_generate(const TransformerModel& m) {
    const Tokens prompt = seq(5, 71);
    GenerateOptions o;
    o.max_new_tokens = 8;
    const Tokens got = generate(m, prompt, o);
    CHECK(got.size() == 8);
    Tokens seqn = prompt;
    for (int64_t step = 0; step < 8; ++step) {
        const Tensor lg = m.forward(seqn);
        const int64_t V = lg.shape[1];
        const float* last = lg.ptr() + (lg.shape[0] - 1) * V;
        // The cached pass's argmax may differ from the full pass's only where two logits nearly tie.
        const int64_t want = std::max_element(last, last + V) - last;
        CHECK(got[step] == want || std::fabs(last[got[step]] - last[want]) < 1e-4f);
        seqn.push_back(got[step]);
    }
    // Stops at a stop token (returned) and when on_token says so.
    o.stop_tokens = {got[2]};
    const Tokens stopped = generate(m, prompt, o);
    CHECK(!stopped.empty() && stopped.back() == got[2] && stopped.size() <= 3);
    o.stop_tokens.clear();
    int calls = 0;
    o.on_token = [&](int64_t) { return ++calls < 4; };
    CHECK(generate(m, prompt, o).size() == 4 && calls == 4);
    o.on_token = nullptr;
    o.max_new_tokens = 0;
    CHECK(generate(m, prompt, o).empty());
    o.max_new_tokens = 8;
    // Hooks at every step: the same tokens as forward() with the hook, step by step.
    Hooks zero;
    zero.add("blocks.0.hook_attn_out", [](const std::string&, Tensor& a) { std::ranges::fill(a.data, 0.f); });
    const Tokens hooked = generate(m, prompt, o, &zero);
    seqn = prompt;
    for (int64_t step = 0; step < 8; ++step) {
        const Tensor lg = m.forward(seqn, &zero);
        const float* last = lg.ptr() + (lg.shape[0] - 1) * lg.shape[1];
        const int64_t want = std::max_element(last, last + lg.shape[1]) - last;
        CHECK(hooked[step] == want || std::fabs(last[hooked[step]] - last[want]) < 1e-4f);
        seqn.push_back(hooked[step]);
    }
    // Sampling: the same seed gives the same tokens; others differ somewhere.
    o.temperature = 1.0;
    o.seed = 5;
    const Tokens s1 = generate(m, prompt, o), s2 = generate(m, prompt, o);
    CHECK(s1 == s2);
    bool differs = false;
    o.temperature = 1e3;  // nearly uniform, whatever the logits' scale (models without norms reach ~100)
    const Tokens s3 = generate(m, prompt, o);
    for (uint64_t seed = 6; seed < 12 && !differs; ++seed) {
        o.seed = seed;
        differs = generate(m, prompt, o) != s3;
    }
    CHECK(differs);
    o.temperature = 1.0;
    o.top_k = 1;  // top_k 1 is greedy
    CHECK(generate(m, prompt, o) == got);
    o.top_k = 0;
    o.temperature = -1;
    CHECK_THROWS(generate(m, prompt, o));
    o.temperature = 1;
    o.top_p = 0;
    CHECK_THROWS(generate(m, prompt, o));
    o.top_p = 1;
    CHECK_THROWS(generate(m, {}, o));
}

// Two-digit layers: the cached pass recognizes each layer's keys and values by their hook names
// ("blocks.11.attn.hook_k"), in float32 and with the fp16 cache's rounding.
void test_forward_cached_many_layers() {
    const ModelConfig c = tiny([](ModelConfig& x) { x.n_layers = 12; });
    const TransformerModel m = random_model(c, 61);
    const Tokens t = seq(9, 62);
    const Tensor full = m.forward(t);
    KVCache cache;
    std::vector<Tensor> parts{m.forward_cached(Tokens(t.begin(), t.begin() + 5), cache)};
    for (size_t i = 5; i < t.size(); ++i) parts.push_back(m.forward_cached({t[i]}, cache));
    const Tensor got = stack_rows(parts);
    float worst = 0, scale = 1;
    for (size_t i = 0; i < full.data.size(); ++i) {
        worst = std::max(worst, std::fabs(got.data[i] - full.data[i]));
        scale = std::max(scale, std::fabs(full.data[i]));
    }
    CHECK(got.shape == full.shape && worst < 1e-4f * scale);
    CHECK(cache.keys(11).shape[1] == 9 && cache.values(10).shape[1] == 9);
    const TransformerModel m16 = random_model(c, 61, WeightFormat::fp16);
    const Device before = device();
    set_device(Device::Cpu);
    test_fp16_kv(m16, c);
    test_kv_clamped(m16, m);
    if (detail::Gpu::create()) {  // GPU steps round and clamp on the GPU
        set_device(Device::Gpu);
        test_kv_clamped(m16, m);
        CHECK(m16.has_gpu());
    }
    set_device(before);
}

// A prompt cache: each call reuses the longest prefix its prompt shares with the cache's text (at least the last
// token runs) and leaves the cache holding its prompt and new tokens; the output is a fresh call's (up to rounding:
// a differing token must be a near tie in the full pass's logits). A call stopped early leaves what it ran; another
// model starts the cache over; editing hooks are refused, capture-only hooks allowed; speculation keeps it.
void test_generate_prompt_cache(const TransformerModel& m, const TransformerModel& other) {
    GenerateOptions o;
    o.max_new_tokens = 6;
    o.stop_at_eos = false;
    GenerateOptions fresh = o;
    // got and want greedy from prompt: equal, or where they first differ, a near tie in the full pass.
    auto agree = [&](const Tokens& prompt, const Tokens& got, const Tokens& want) {
        CHECK(got.size() == want.size());
        Tokens text = prompt;
        for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
            if (got[i] != want[i]) {
                const Tensor lg = m.forward(text);
                const float* last = lg.ptr() + (lg.shape[0] - 1) * lg.shape[1];
                CHECK(std::fabs(last[got[i]] - last[want[i]]) <=
                      tol_for(m, 1e-4) * std::max(1.f, std::fabs(last[want[i]])));
                return;
            }
            text.push_back(got[i]);
        }
    };
    PromptCache pc;
    o.prompt_cache = &pc;
    const Tokens a = seq(7, 3);
    const Tokens out1 = generate(m, a, o);
    CHECK(pc.reused == 0 && pc.model == &m);
    agree(a, out1, generate(m, a, fresh));
    Tokens text = a;  // what the call ran: the prompt and its new tokens but the last
    text.insert(text.end(), out1.begin(), out1.end() - 1);
    CHECK(pc.tokens == text && pc.kv.size() == std::ssize(text));
    // The next turn: the earlier text, the last reply token and a new message.
    Tokens turn = a;
    turn.insert(turn.end(), out1.begin(), out1.end());
    turn.insert(turn.end(), {5, 9, 2});
    const Tokens out2 = generate(m, turn, o);
    CHECK(pc.reused == std::ssize(text));
    agree(turn, out2, generate(m, turn, fresh));
    // The same prompt again: all but its last token.
    agree(turn, generate(m, turn, o), out2);
    CHECK(pc.reused == std::ssize(turn) - 1);
    // A prompt that differs at position 4: positions 0..3; a shorter one: its prefix.
    Tokens branch = turn;
    branch[4] = (branch[4] + 1) % m.cfg().vocab_size;
    agree(branch, generate(m, branch, o), generate(m, branch, fresh));
    CHECK(pc.reused == 4);
    const Tokens head(branch.begin(), branch.begin() + 3);
    agree(head, generate(m, head, o), generate(m, head, fresh));
    CHECK(pc.reused == 2);
    // Stopped after two tokens: the prompt and the first (the second never ran).
    int calls = 0;
    o.on_token = [&](int64_t) { return ++calls < 2; };
    const Tokens two = generate(m, turn, o);
    o.on_token = nullptr;
    Tokens ran = turn;
    ran.push_back(two.at(0));
    CHECK(two.size() == 2 && pc.tokens == ran && pc.kv.size() == std::ssize(ran));
    // No new tokens: the cache is left as it was.
    o.max_new_tokens = 0;
    CHECK(generate(m, a, o).empty() && pc.tokens == ran);
    o.max_new_tokens = 6;
    // Another model starts it over.
    generate(other, turn, o);
    CHECK(pc.reused == 0 && pc.model == &other);
    // Editing hooks are refused (the cache untouched); capture-only hooks run on the positions computed.
    Hooks edit;
    edit.add("blocks.0.hook_attn_out", [](const std::string&, Tensor& t) { std::ranges::fill(t.data, 0.f); });
    CHECK_THROWS(generate(m, turn, o, &edit));
    CHECK(pc.model == &other);
    generate(m, turn, o);
    int64_t rows = 0;
    Hooks cap;
    cap.add_capture([](const std::string& n) { return n == "blocks.0.hook_resid_pre"; },
                    [&](const std::string&, Tensor& t) { rows += t.shape[0]; });
    agree(turn, generate(m, turn, o, &cap), generate(m, turn, fresh));
    CHECK(pc.reused == std::ssize(turn) - 1 && rows == 1 + 5);  // the prompt's last token, then 5 new ones
    // With speculation (prompt lookup): the same tokens as plain greedy.
    o.speculative.draft_tokens = 3;
    agree(branch, generate(m, branch, o), generate(m, branch, fresh));
    CHECK(pc.reused == 4);
    o.speculative.draft_tokens = 0;
}

void test_generate_trace(const TransformerModel& m) {
    const Tokens prompt = seq(6, 73);
    GenerateOptions o;
    o.max_new_tokens = 5;
    o.trace.top_k = 3;
    o.trace.attention_top = 2;
    const bool post = m.cfg().norm_position == "post";
    o.trace.dla = !post;
    Hooks zero;  // an intervention: the trace must show the model as edited
    zero.add("blocks.0.hook_attn_out", [](const std::string&, Tensor& a) {
        for (float& v : a.data) v *= 0.5f;
    });
    for (const Hooks* hooks : {static_cast<const Hooks*>(nullptr), static_cast<const Hooks*>(&zero)}) {
        std::vector<TraceStep> trace;
        const Tokens got = generate(m, prompt, o, hooks, &trace);
        CHECK(trace.size() == got.size());
        Tokens text = prompt;
        for (size_t i = 0; i < trace.size() && i < got.size(); ++i) {
            const TraceStep& st = trace[i];
            const int64_t pos = std::ssize(text) - 1;
            CHECK(st.token == got[i] && st.position == pos);
            ActivationCache acts;
            const Tensor lg = m.run_with_cache(text, acts, nullptr, hooks);
            Tensor p = rows(lg, pos, pos + 1);
            softmax_(p.data);
            CHECK_NEAR(st.prob, p.data[st.token], 1e-4);
            CHECK_NEAR(st.logprob, std::log(p.data[st.token]), 1e-3);
            CHECK(st.top_tokens.size() == 3 && st.top_probs[0] >= st.top_probs[2]);
            const std::vector<LensEntry> lens = logit_lens_from(m, acts, pos, st.token, 3);
            CHECK(st.lens.size() == lens.size());
            for (size_t s = 0; s < lens.size() && s < st.lens.size(); ++s) {
                CHECK(st.lens[s].stage == lens[s].stage);
                CHECK_NEAR(st.lens[s].target_prob, lens[s].target_prob, 1e-4);
                CHECK(std::abs(st.lens[s].target_rank - lens[s].target_rank) <= 1);  // near ties may swap
            }
            if (!post) {
                const DLAResult dla = direct_logit_attribution_from(m, acts, pos, st.token);
                CHECK(st.dla.labels == dla.labels);
                for (size_t k = 0; k < dla.values.size() && k < st.dla.values.size(); ++k)
                    CHECK_NEAR(st.dla.values[k], dla.values[k], 1e-3 * std::max(1.f, std::fabs(dla.values[k])));
                // Parts add up to the logit, unless the hook edited attention's output after the heads' z,
                // which DLA attributes from (the full pass then misses it the same way).
                if (!hooks) CHECK_NEAR(st.dla.sum, st.dla.actual, 1e-3 * std::max(1.f, std::fabs(st.dla.actual)));
            }
            size_t a = 0;  // the heads' most attended positions = the whole pass's pattern row
            for (int64_t l = 0; l < m.cfg().n_layers; ++l) {
                const Tensor& P = acts.at(std::format("blocks.{}.attn.hook_pattern", l));
                const int64_t H = P.shape[0], T = P.shape[1];
                for (int64_t h = 0; h < H && a < st.attention.size(); ++h, ++a) {
                    const TraceStep::Attention& at = st.attention[a];
                    CHECK(at.head == std::format("L{}H{}", l, h) && at.positions.size() == 2);
                    for (size_t j = 0; j < at.positions.size(); ++j)
                        CHECK_NEAR(at.weights[j], P.data[(h * T + pos) * T + at.positions[j]], 1e-4);
                }
            }
            CHECK(a == st.attention.size());
            text.push_back(got[i]);
        }
    }
    if (post) {  // DLA is refused up front on post-norm models, not mid-generation
        GenerateOptions bad = o;
        bad.trace.dla = true;
        std::vector<TraceStep> t;
        CHECK_THROWS(generate(m, prompt, bad, nullptr, &t));
    }
}

// Speculative decoding: greedy output = plain greedy's whatever proposes (prompt lookup, another model,
// the model itself), with hooks too; the trace = plain generation's; the counts; the position limit.
void test_generate_speculative(const TransformerModel& m, const TransformerModel& other) {
    const HalfTolerance half_tolerance(m);  // fp16 weights: the GPU rounds its multiplies' inputs
    Tokens prompt = seq(6, 81);
    prompt.insert(prompt.end(), prompt.begin(), prompt.end());  // repeated: prompt lookup finds matches
    GenerateOptions o;
    o.max_new_tokens = 14;
    o.stop_at_eos = false;
    const Tokens plain = generate(m, prompt, o);
    SpeculativeStats st;
    o.speculative.stats = &st;
    for (int64_t k : {1, 3, 8}) {
        o.speculative.draft_tokens = k;
        for (const TransformerModel* d : {static_cast<const TransformerModel*>(nullptr), &other, &m}) {
            o.speculative.draft = d;
            CHECK(generate(m, prompt, o) == plain);
            // Each pass gives the proposals it keeps and one token of the model's.
            CHECK(st.steps >= 1 && st.accepted <= st.drafted && st.steps + st.accepted == std::ssize(plain));
            if (d == &m)  // its own draft: the prompt's pass gives one token, then every proposal kept, k + 1 a step
                CHECK(st.accepted == st.drafted && st.steps == 1 + (13 + k) / (k + 1));
        }
    }
    o.speculative.draft = nullptr;
    o.speculative.ngram = 1;
    CHECK(generate(m, prompt, o) == plain);
    o.speculative.ngram = 3;
    // Hooks: the tokens of plain generation with the same hooks (the draft runs without them).
    Hooks half, head;
    half.add("blocks.0.hook_attn_out", [](const std::string&, Tensor& a) {
        for (float& v : a.data) v *= 0.5f;
    });
    head.add("blocks.0.attn.hook_z", [](const std::string&, Tensor& z) {  // one head, in every row
        const int64_t H = z.shape[1], D = z.shape[2];
        for (int64_t r = 0; r < z.shape[0]; ++r) std::fill(z.ptr() + r * H * D, z.ptr() + (r * H + 1) * D, 0.f);
    });
    o.speculative.draft_tokens = 0;
    const Tokens plain_hooked = generate(m, prompt, o, &half), plain_head = generate(m, prompt, o, &head);
    o.speculative.draft_tokens = 3;
    for (const TransformerModel* d : {static_cast<const TransformerModel*>(nullptr), &m}) {
        o.speculative.draft = d;
        CHECK(generate(m, prompt, o, &half) == plain_hooked);
        CHECK(generate(m, prompt, o, &head) == plain_head);
    }
    // hook_final zeroing its row now and then (all logits equal: greedy takes id 0): a guess it was predicted to
    // leave alone gets its logits computed again from the real output.
    {
        int calls = 0;
        Hooks zero;
        zero.add("hook_final", [&](const std::string&, Tensor& a) {
            const int k = calls++;
            if (k == 4 || k == 9 || k == 11) std::ranges::fill(a.data, 0.f);
        });
        o.speculative.draft_tokens = 0;
        const Tokens want = generate(m, prompt, o, &zero);
        CHECK(want != plain);
        o.speculative.draft_tokens = 4;
        for (const TransformerModel* d : {static_cast<const TransformerModel*>(nullptr), &m}) {
            o.speculative.draft = d;
            calls = 0;
            CHECK(generate(m, prompt, o, &zero) == want);
        }
    }
    // Greedy picks from top_k 1 at a temperature: proposals checked by id, as at temperature 0.
    o.speculative.draft = &other;
    o.temperature = 0.8;
    o.top_k = 1;
    CHECK(generate(m, prompt, o) == plain);
    o.temperature = 0;
    o.top_k = 0;
    // The trace: plain generation's steps, rejected proposals left out.
    const bool post = m.cfg().norm_position == "post";
    o.trace.top_k = 3;
    o.trace.attention_top = 2;
    o.trace.dla = !post;
    std::vector<TraceStep> t0, t1;
    o.speculative.draft_tokens = 0;
    generate(m, prompt, o, &half, &t0);
    o.speculative.draft_tokens = 3;
    o.speculative.draft = &other;
    generate(m, prompt, o, &half, &t1);
    // Tolerances as test_generate_trace's: on the GPU a step of several rows multiplies differently from
    // one of a single row, and models without norms have logits near 100.
    CHECK(t0.size() == t1.size());
    for (size_t i = 0; i < t0.size() && i < t1.size(); ++i) {
        const TraceStep &a = t0[i], &b = t1[i];
        CHECK(a.token == b.token && a.position == b.position && a.top_tokens == b.top_tokens);
        CHECK_NEAR(a.prob, b.prob, 1e-4);
        CHECK(a.lens.size() == b.lens.size());
        for (size_t j = 0; j < a.lens.size() && j < b.lens.size(); ++j)
            CHECK_NEAR(a.lens[j].target_prob, b.lens[j].target_prob, 1e-4);
        CHECK(a.dla.labels == b.dla.labels);
        for (size_t j = 0; j < a.dla.values.size() && j < b.dla.values.size(); ++j)
            CHECK_NEAR(a.dla.values[j], b.dla.values[j], 1e-3 * std::max(1.f, std::fabs(a.dla.values[j])));
        CHECK(a.attention.size() == b.attention.size());
        for (size_t j = 0; j < a.attention.size() && j < b.attention.size(); ++j) {
            CHECK(a.attention[j].head == b.attention[j].head && a.attention[j].positions == b.attention[j].positions);
            for (size_t q = 0; q < a.attention[j].weights.size() && q < b.attention[j].weights.size(); ++q)
                CHECK_NEAR(a.attention[j].weights[q], b.attention[j].weights[q], 1e-4);
        }
    }
    o.trace = {};
    o.speculative.draft = nullptr;
    // Learned positions: as far as plain generation goes (proposals stop at the last position), no further.
    if (m.cfg().positional == "learned") {
        const int64_t most = m.cfg().max_seq_len - std::ssize(prompt) + 1;  // the last from position max - 1
        int64_t got = 0;
        o.max_new_tokens = 100;  // stopped by on_token instead, so proposals aren't already limited by max_new_tokens
        o.on_token = [&](int64_t) { return ++got < most; };
        o.speculative.draft_tokens = 0;
        const Tokens longest = generate(m, prompt, o);
        CHECK(std::ssize(longest) == most);
        o.speculative.draft_tokens = 8;
        for (const TransformerModel* d : {static_cast<const TransformerModel*>(nullptr), &other}) {
            o.speculative.draft = d;
            got = 0;
            CHECK(generate(m, prompt, o) == longest);
        }
        o.on_token = nullptr;
        o.max_new_tokens = most + 1;
        CHECK_THROWS(generate(m, prompt, o));
        o.speculative.draft_tokens = 0;
        CHECK_THROWS(generate(m, prompt, o));
        o.max_new_tokens = 14;
    }
    // Stops at a stop token and when on_token says so, mid-step.
    o.speculative.draft = &m;
    o.speculative.draft_tokens = 8;
    o.stop_tokens = {plain[4]};
    const Tokens stopped = generate(m, prompt, o);
    CHECK(!stopped.empty() && stopped.back() == plain[4] && stopped.size() <= 5);
    o.stop_tokens.clear();
    int calls = 0;
    o.on_token = [&](int64_t) { return ++calls < 3; };
    CHECK(generate(m, prompt, o).size() == 3 && calls == 3);
    o.on_token = nullptr;
    o.max_new_tokens = 0;
    CHECK(generate(m, prompt, o).empty() && st.steps == 0);
    o.max_new_tokens = 1;
    CHECK(generate(m, prompt, o) == Tokens{plain[0]});
    CHECK_THROWS(generate_batch(m, {prompt}, o));
    o.speculative.draft_tokens = -1;
    CHECK_THROWS(generate(m, prompt, o));
    o.speculative.draft_tokens = 2;
    o.speculative.ngram = 0;
    CHECK_THROWS(generate(m, prompt, o));
}

// Speculative sampling draws from the model's distribution: the joint frequencies of three new tokens, over
// many seeds, against the exact probabilities (forward passes, Sampler::distribution), for prompt lookup and
// a draft model of another distribution (and another vocabulary size), with temperature, top_k and top_p.
void test_speculative_sampling() {
    const ModelConfig c = tiny([](ModelConfig& x) { x.vocab_size = 5; });
    const ModelConfig c6 = tiny([](ModelConfig& x) { x.vocab_size = 6; });
    const TransformerModel m = random_model(c, 3), draft = random_model(c6, 4);
    const Tokens prompt = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4};  // every token occurs earlier: prompt lookup always proposes
    const int n = 4000;
    int64_t rejected = 0;  // over all settings: the test weights differ between standard libraries
    for (int setting = 0; setting < 2; ++setting) {
        GenerateOptions o;
        o.max_new_tokens = 3;  // the first from the prompt's pass, the next two from a speculative step
        o.stop_at_eos = false;
        o.temperature = setting ? 5.0 : 3.0;
        o.top_k = setting ? 4 : 0;
        o.top_p = setting ? 0.9 : 1.0;
        std::vector<double> want(125, 0), p1, p2, p3;
        Sampler exact(o);
        const Tensor l1 = m.forward(prompt);
        exact.distribution(l1.row_view(l1.shape[0] - 1), p1);
        for (int64_t a = 0; a < 5; ++a) {
            Tokens t = prompt;
            t.push_back(a);
            const Tensor l2 = m.forward(t);
            exact.distribution(l2.row_view(l2.shape[0] - 1), p2);
            for (int64_t b = 0; b < 5; ++b) {
                Tokens u = t;
                u.push_back(b);
                const Tensor l3 = m.forward(u);
                exact.distribution(l3.row_view(l3.shape[0] - 1), p3);
                for (int64_t e = 0; e < 5; ++e) want[static_cast<size_t>((a * 5 + b) * 5 + e)] = p1[a] * p2[b] * p3[e];
            }
        }
        for (const TransformerModel* d : {static_cast<const TransformerModel*>(nullptr), &draft}) {
            o.speculative.draft = d;
            o.speculative.draft_tokens = 2;
            SpeculativeStats st;
            o.speculative.stats = &st;
            std::vector<double> got(125, 0);
            for (int i = 0; i < n; ++i) {
                o.seed = static_cast<uint64_t>(i);
                const Tokens t = generate(m, prompt, o);
                got[static_cast<size_t>((t[0] * 5 + t[1]) * 5 + t[2])] += 1.0 / n;
                rejected += st.drafted - st.accepted;
            }
            for (size_t j = 0; j < 125; ++j)
                CHECK_NEAR(got[j], want[j], 5 * std::sqrt(want[j] * (1 - want[j]) / n) + 1e-3);
        }
    }
    CHECK(rejected > n / 10);  // the rejection branch ran
}

// A draft with a smaller vocabulary: once the text holds a token it has no row for, the model continues
// alone, from the prompt on if the prompt holds one.
void test_speculative_small_draft() {
    const TransformerModel m = random_model(tiny(), 42),
                           draft = random_model(tiny([](ModelConfig& c) { c.vocab_size = 20; }), 43);
    GenerateOptions o;
    o.max_new_tokens = 8;
    o.stop_at_eos = false;
    SpeculativeStats st;
    auto speculate = [&](const Tokens& prompt) {
        GenerateOptions s = o;
        s.speculative.draft_tokens = 3;
        s.speculative.draft = &draft;
        s.speculative.stats = &st;
        return generate(m, prompt, s);
    };
    int left = 0;
    for (uint64_t seed = 0; seed < 20; ++seed) {
        const Tokens prompt = seq(6, seed, 20), plain = generate(m, prompt, o);
        left += std::ranges::any_of(plain.begin(), plain.end() - 1, [](int64_t t) { return t >= 20; });
        CHECK(speculate(prompt) == plain);
        CHECK(st.steps + st.accepted == std::ssize(plain));
    }
    CHECK(left > 0);                                // the case in question ran
    const Tokens outside = {1, 2, 3, 30, 1, 2, 3};  // repeated: falling back to prompt lookup would propose
    CHECK(speculate(outside) == generate(m, outside, o));
    CHECK(st.drafted == 0 && st.steps == o.max_new_tokens);
    o.temperature = 1.0;
    for (uint64_t seed = 0; seed < 20; ++seed) {
        o.seed = seed;
        CHECK(speculate(seq(6, seed, 20)).size() == 8);
        CHECK(speculate(outside).size() == 8);
    }
}

// A hook that changes what it does once predictions trust it: the guesses in that pass hold the wrong edit, and
// the real hook's output must replace it. The model is its own draft, so proposals survive until the edit starts.
void test_runtime_mispredictions(const TransformerModel& m) {
    Tokens prompt = seq(6, 81);
    prompt.insert(prompt.end(), prompt.begin(), prompt.end());
    GenerateOptions o;
    o.max_new_tokens = 40;
    if (m.cfg().positional == "learned")
        o.max_new_tokens = std::min<int64_t>(40, m.cfg().max_seq_len - std::ssize(prompt));
    o.stop_at_eos = false;
    const Tokens unhooked = generate(m, prompt, o);
    const std::string point = "blocks.0.hook_resid_post";
    int64_t reruns = 0;
    bool changed = false;
    for (int start : {9, 12, 15, 18, 23, 29})
        for (int stop_at : {0, 1, 5}) {  // the edit lasts, or stops again after 1 or 5 calls
            if (start >= o.max_new_tokens) continue;
            int calls = 0;
            std::vector<Shape> seen;
            Hooks h;
            h.add(point, [&](const std::string&, Tensor& a) {
                seen.push_back(a.shape);
                const int c = calls++;
                if (c >= start && (!stop_at || c < start + stop_at))
                    for (float& x : a.data) x = -x;
            });
            const Tokens want = generate(m, prompt, o, &h);
            const std::vector<Shape> want_calls = seen;
            changed = changed || want != unhooked;
            for (int64_t k : {2, 4, 8}) {
                GenerateOptions s = o;
                s.speculative.draft_tokens = k;
                s.speculative.draft = &m;
                SpeculativeStats st;
                s.speculative.stats = &st;
                calls = 0;
                seen.clear();
                CHECK(generate(m, prompt, s, &h) == want);
                CHECK(seen == want_calls);
                reruns += st.reruns;
            }
        }
    CHECK(changed);     // the edits matter
    CHECK(reruns > 0);  // and were mispredicted
}

// DecodeRuntime: whatever the proposals, hooks get exactly the calls of decoding without speculation, keep the
// same state, and the text is the same.
void test_runtime_hooks(const TransformerModel& m, const TransformerModel& other) {
    Tokens prompt = seq(6, 81);
    prompt.insert(prompt.end(), prompt.begin(), prompt.end());
    GenerateOptions o;
    o.max_new_tokens = 14;
    o.stop_at_eos = false;
    for (const auto& [name, setup] : runtime_hook_setups(m)) {
        RuntimeHookRun base;
        setup(base);
        const Tokens want = generate(m, prompt, o, &base.hooks);
        CHECK(base.calls.size() >= 14);
        for (int64_t k : {1, 3, 8})
            for (const TransformerModel* d : {static_cast<const TransformerModel*>(nullptr), &other, &m}) {
                GenerateOptions s = o;
                s.speculative.draft_tokens = k;
                s.speculative.draft = d;
                RuntimeHookRun run;
                setup(run);
                CHECK(generate(m, prompt, s, &run.hooks) == want);
                CHECK(run.calls == base.calls);
                CHECK(run.state.size() == base.state.size());
                for (size_t i = 0; i < run.state.size() && i < base.state.size(); ++i)
                    CHECK_NEAR(run.state[i], base.state[i], 2e-2 * std::max(1.f, std::fabs(base.state[i])));
            }
    }
}

void test_runtime_interface() {
    const TransformerModel m = random_model(tiny(), 42), other = random_model(tiny(), 43);
    const Tokens prompt = {5, 9, 13, 2, 7, 5, 9, 13};
    GenerateOptions o;
    o.max_new_tokens = 10;
    o.stop_at_eos = false;
    // Lazy: the prompt's call, then each token's call only when the token after it is asked for.
    for (int64_t k : {0, 4}) {
        GenerateOptions s = o;
        s.speculative.draft_tokens = k;
        s.speculative.draft = k ? &m : nullptr;
        int calls = 0;
        Hooks h;
        h.add("blocks.0.hook_resid_post", [&](const std::string&, Tensor&) { ++calls; });
        const Tokens want = generate(m, prompt, s, &h);
        CHECK(calls == 10);  // the last token ends the text and is never run
        calls = 0;
        DecodeRuntime rt(m, prompt, s, &h);
        CHECK(calls == 0);
        Tokens got;
        while (const auto t = rt.next()) {
            got.push_back(*t);
            CHECK(calls == static_cast<int>(got.size()));
        }
        CHECK(got == want && calls == 10);
        CHECK(!rt.next().has_value());
    }
    // A stop token is delivered and never reaches the hooks; proposals don't go past it.
    const Tokens plain = generate(m, prompt, o);
    size_t at = 1;
    while (at < plain.size() && std::find(plain.begin(), plain.begin() + static_cast<std::ptrdiff_t>(at), plain[at]) !=
                                    plain.begin() + static_cast<std::ptrdiff_t>(at))
        ++at;
    if (at < plain.size()) {
        GenerateOptions s = o;
        s.stop_tokens = {plain[at]};
        s.speculative.draft_tokens = 8;
        s.speculative.draft = &m;
        SpeculativeStats st;
        s.speculative.stats = &st;
        CHECK(generate(m, prompt, s) == Tokens(plain.begin(), plain.begin() + static_cast<std::ptrdiff_t>(at) + 1));
        CHECK(st.drafted <= static_cast<int64_t>(at));
    }
    // A failing hook ends the decoding.
    int n = 0;
    Hooks bad;
    bad.add("hook_final", [&](const std::string&, Tensor&) {
        if (++n == 3) throw std::runtime_error("hook failed");
    });
    GenerateOptions s = o;
    s.speculative.draft_tokens = 4;
    s.speculative.draft = &m;
    DecodeRuntime rt(m, prompt, s, &bad);
    bool threw = false;
    try {
        while (rt.next()) {}
    } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw && !rt.next().has_value());
    CHECK_THROWS(DecodeRuntime(m, Tokens{}, o));
    // Prompt lookup continues a repeating text past its end: after x y x y ... x it proposes y x y x ..., as many
    // as asked for, not only the token or two after the last occurrence.
    bool repeats = false;
    for (int64_t x = 0; x < 50 && !repeats; ++x)
        for (int64_t y = 0; y < 50 && !repeats; ++y) {
            Tokens xy;
            for (int i = 0; i < 4; ++i) xy.insert(xy.end(), {x, y});
            GenerateOptions g = o;
            g.max_new_tokens = 1;
            if (x == y || generate(m, xy, g) != Tokens{x}) continue;
            repeats = true;
            GenerateOptions s = o;
            s.max_new_tokens = 12;
            s.speculative.draft_tokens = 8;
            SpeculativeStats st;
            s.speculative.stats = &st;
            DecodeRuntime rt(m, xy, s);
            rt.next();
            rt.next();
            CHECK(st.drafted == 8);
        }
    CHECK(repeats);
    // Four blocks: an edit at the end of block 0 that is mispredicted means computing the token again from block
    // 1 (most of the model), so it is only speculated on once predictions have earned trust; at the end of block 2,
    // from block 3, so it always is.
    const TransformerModel m4 = random_model(tiny([](ModelConfig& c) { c.n_layers = 4; }), 42);
    const std::string low = "blocks.0.hook_resid_post", high = "blocks.2.hook_resid_post";
    // After a token is computed again from block 3, the guesses after it that its old values reached there are
    // computed again from there too, and their hooks from there on run only then: a capture of block 3 sees
    // what it sees without speculation (to rounding: float32 on the CPU), though the edit (now and then, small
    // enough for the draft's guesses to stay right) is predicted right on those tokens.
    {
        GenerateOptions p = o;
        p.max_new_tokens = 60;
        int c = 0;
        std::vector<float> seen;
        Hooks h;
        h.add(high, [&](const std::string&, Tensor& a) {
            const int k = c++;
            if (k == 9 || k == 20 || k == 26 || k == 37 || k == 45)
                for (int64_t r = 0; r < a.shape[0]; ++r) a.ptr()[r * a.shape[1]] += 0.05f;
        });
        h.add_capture([](const std::string& n) { return n == "blocks.3.hook_resid_post"; },
                      [&](const std::string&, Tensor& a) {
                          seen.insert(seen.end(), a.ptr() + a.numel() - a.shape[1], a.ptr() + a.numel());
                      });
        const Tokens text = generate(m4, prompt, p, &h);
        const std::vector<float> want = seen;
        c = 0;
        seen.clear();
        p.speculative.draft_tokens = 6;
        p.speculative.draft = &m4;
        SpeculativeStats st;
        p.speculative.stats = &st;
        CHECK(generate(m4, prompt, p, &h) == text);
        CHECK(seen.size() == want.size());
        float worst = 0;
        for (size_t i = 0; i < seen.size() && i < want.size(); ++i)
            worst = std::max(worst, std::fabs(seen[i] - want[i]));
        CHECK(worst < 1e-4f);
        CHECK(st.reruns > 0 && st.reruns < st.accepted && st.steps < 30);
    }
    // Hooks whose edits repeat keep speculating, including when they alternate: nearly nothing is recomputed.
    for (int period : {1, 2, 3, 12}) {
        GenerateOptions p = o;
        p.max_new_tokens = 96;
        int c = 0;
        Hooks small;  // edits small enough that the draft's proposals nearly always stay right
        small.add(low, [&](const std::string&, Tensor& a) {
            if (c++ % period == 0)
                for (float& x : a.data) x *= 1.0001f;
        });
        const Tokens text = generate(m4, prompt, p, &small);
        c = 0;
        p.speculative.draft_tokens = 4;
        p.speculative.draft = &m4;
        SpeculativeStats st;
        p.speculative.stats = &st;
        CHECK(generate(m4, prompt, p, &small) == text);
        CHECK(st.steps < 50 && st.reruns <= (period == 12 ? 4 : 2));
    }
    // Proposals that keep failing stop being made, and the draft stops running with them. The draft is the model
    // with its unembedding negated: it always proposes the token the model likes least.
    const ModelConfig untied = tiny([](ModelConfig& c) { c.tie_embeddings = false; });
    const TransformerModel base = random_model(untied, 42);
    std::map<std::string, Tensor> flipped;
    for (const auto& [name, w] : base.weights()) flipped[name] = w.to_tensor();
    for (float& x : flipped.at("unembed.weight").data) x = -x;
    const TransformerModel contrary(untied, flipped);
    GenerateOptions u = o;
    u.max_new_tokens = 60;
    const Tokens alone = generate(base, prompt, u);
    u.speculative.draft_tokens = 8;
    u.speculative.draft = &contrary;
    SpeculativeStats st;
    u.speculative.stats = &st;
    CHECK(generate(base, prompt, u) == alone);
    CHECK(st.accepted == 0 && st.drafted > 0 && st.drafted <= 30);
    // A hook whose edits can't be predicted: low in the model it isn't speculated on, so nothing is computed
    // twice; high, every confirmed guess is computed again from block 3, and passes still choose several tokens.
    std::mt19937 noise(1);
    for (const std::string& point : {low, high}) {
        Hooks random_edit;
        random_edit.add(point, [&](const std::string&, Tensor& a) {
            for (float& x : a.data) x += 0.05f * (static_cast<float>(noise() >> 8) * 0x1p-24f - 0.5f);
        });
        GenerateOptions r = o;
        r.max_new_tokens = 40;
        noise.seed(1);
        const Tokens noisy = generate(m4, prompt, r, &random_edit);
        noise.seed(1);
        r.speculative.draft_tokens = 8;
        r.speculative.draft = &m4;
        r.speculative.stats = &st;
        CHECK(generate(m4, prompt, r, &random_edit) == noisy);
        if (point == low) CHECK(st.drafted == 0 && st.reruns == 0);
        else CHECK(st.accepted > 20 && st.reruns == st.accepted && st.steps < 20);
    }
    // Edits from a small set in random order: each id is known but the next can't be predicted, so the predictions
    // lose trust instead of being recomputed over and over.
    std::mt19937 coin(2);
    Hooks random_choice;
    random_choice.add(low, [&](const std::string&, Tensor& a) {
        if (coin() & 256)
            for (float& x : a.data) x *= 1.0001f;
    });
    GenerateOptions c = o;
    c.max_new_tokens = 80;
    const Tokens chosen = generate(m4, prompt, c, &random_choice);
    coin.seed(2);
    c.speculative.draft_tokens = 8;
    c.speculative.draft = &m4;
    c.speculative.stats = &st;
    CHECK(generate(m4, prompt, c, &random_choice) == chosen);
    CHECK(st.reruns <= 8);

    // A hook's real edit is never taken for its prediction. hook_final zeroes every row (all logits equal, so greedy
    // takes id 0, and prompt lookup keeps proposing it), then writes 5e-10 instead, which breaks the tie: values
    // left alone or overwritten must match exactly.
    {
        GenerateOptions s = o;
        s.max_new_tokens = 16;
        const Tokens zeros(6, 0);
        int calls = 0;
        Hooks h;
        h.add("hook_final", [&](const std::string&, Tensor& a) {
            const bool nudge = ++calls > 8;
            for (float& v : a.data) v = nudge ? 5e-10f : 0.f;
        });
        const Tokens want = generate(m, zeros, s, &h);
        CHECK(want.front() == 0 && want.back() != 0);
        calls = 0;
        s.speculative.draft_tokens = 4;
        s.speculative.stats = &st;
        CHECK(generate(m, zeros, s, &h) == want);
        CHECK(st.accepted > 0);
    }
    // ... nor is an overwritten value that moves by one ulp: from the 9th call, every other call writes the float
    // after 1 instead of 1, and those tokens are computed again with it.
    {
        auto reruns = [&](bool nudge) {
            int calls = 0;
            Hooks h;
            h.add("blocks.1.hook_resid_post", [&](const std::string&, Tensor& a) {
                ++calls;
                a.data[0] = nudge && calls > 8 && calls % 2 ? std::nextafter(1.f, 2.f) : 1.f;
            });
            GenerateOptions g = o;
            g.max_new_tokens = 24;
            g.speculative.draft_tokens = 4;
            g.speculative.draft = &m;
            SpeculativeStats s2;
            g.speculative.stats = &s2;
            generate(m, prompt, g, &h);
            return s2.reruns;
        };
        CHECK(reruns(true) > reruns(false));
    }
    // Each token's hooks run on a copy of the caller's hooks, as each pass of ordinary decoding does: a mutable
    // lambda's count starts again at every token, and the caller's Hooks is left as it was.
    {
        GenerateOptions s = o;
        s.max_new_tokens = 12;
        Hooks h;
        h.add("blocks.1.hook_resid_post", [count = 0](const std::string&, Tensor& a) mutable {
            if (++count > 1)
                for (float& v : a.data) v = -v;
        });
        const Tokens want = generate(m, prompt, s, &h);
        s.speculative.draft_tokens = 4;
        s.speculative.draft = &m;
        CHECK(generate(m, prompt, s, &h) == want);
        CHECK(generate(m, prompt, s, &h) == want);  // the same Hooks again
        s.speculative = {};
        CHECK(generate(m, prompt, s, &h) == want);
    }
    // Filters are asked at every token, as each pass of ordinary decoding asks them: hook_final is negated only while
    // `on` is set, which the caller changes between tokens, next to a capture that is always on.
    {
        auto run = [&](int64_t k) {
            bool on = false;
            int finals = 0, embeds = 0;
            Hooks h;
            h.add_capture([](const std::string& n) { return n == "hook_embed"; },
                          [&](const std::string&, Tensor&) { ++embeds; });
            h.add_filter([&on](const std::string& n) { return on && n == "hook_final"; },
                         [&](const std::string&, Tensor& a) {
                             ++finals;
                             for (float& v : a.data) v = -v;
                         });
            GenerateOptions g = o;
            g.max_new_tokens = 12;
            g.speculative.draft_tokens = k;
            g.speculative.draft = k ? &m : nullptr;
            DecodeRuntime rt(m, prompt, g, &h);
            Tokens got;
            while (const auto t = rt.next()) {
                got.push_back(*t);
                const size_t i = got.size();
                on = i == 1 || i == 2 || i == 3 || i >= 7;
            }
            return std::make_tuple(got, finals, embeds);
        };
        const auto want = run(0);
        CHECK(std::get<1>(want) > 0);
        CHECK(run(4) == want);
    }
    // A mispredicted hook_final changes its row's logits only: the guesses after it in the pass still stand, and
    // only the tokens it got wrong are counted as computed again.
    {
        auto run = [&](int64_t k, SpeculativeStats* stats) {
            int c = 0;
            Hooks h;
            h.add("hook_final", [&](const std::string&, Tensor& a) {
                const int i = c++;
                if (i == 9 || i == 20 || i == 26 || i == 37 || i == 45)
                    for (int64_t r = 0; r < a.shape[0]; ++r) a.ptr()[r * a.shape[1]] += 0.05f;
            });
            GenerateOptions g = o;
            g.max_new_tokens = 60;
            g.speculative.draft_tokens = k;
            g.speculative.draft = k ? &m4 : nullptr;
            g.speculative.stats = stats;
            return generate(m4, prompt, g, &h);
        };
        SpeculativeStats s2;
        CHECK(run(6, &s2) == run(0, nullptr));
        CHECK(s2.reruns > 0 && s2.reruns <= 10 && s2.steps < 20);
    }
    // Sampler::greedy: whatever the logits, the most likely token.
    {
        GenerateOptions g;
        CHECK(Sampler(g).greedy());
        g.temperature = 0.8;
        CHECK(!Sampler(g).greedy());
        g.top_k = 1;
        CHECK(Sampler(g).greedy());
        g.top_k = 0;
        g.temperature = 1e-300;
        CHECK(Sampler(g).greedy());
    }
}
// Attention masks (Intervention::mask) = hook functions zeroing the same pattern entries: a whole pass (CPU and GPU),
// a KV cache's later chunk, stacked sequences with masks of their own (forward_cached, run_batch's prompt hooks,
// generate_batch = generate), gradients; bad ones refused.
void test_masks(const TransformerModel& m) {
    const HalfTolerance half_tolerance(m);
    const int64_t L = m.cfg().n_layers, T = 11, H0 = m.layer_cfg(0).n_heads, HL = m.layer_cfg(L - 1).n_heads;
    const Tokens t = seq(T, 85), u = seq(7, 86);
    const std::string first = "blocks.0.attn.hook_pattern", last = std::format("blocks.{}.attn.hook_pattern", L - 1);
    // The last query can't see keys 1..3 (every head); queries 3.. can't see keys 0, 1 in heads 0 and H - 1.
    const Intervention cut = Intervention::mask({{T - 1, T, 1, 4}});
    std::vector<int64_t> heads = {0};
    if (HL > 1) heads.push_back(HL - 1);
    const Intervention early = Intervention::mask({{3, 1000, 0, 2}}, heads);
    // The same as hook functions on the (H, rows, keys) pattern, rows the last positions.
    auto zero = [](Tensor& P, int64_t q0, int64_t q1, int64_t k0, int64_t k1, const std::vector<int64_t>& hs) {
        const int64_t H = P.shape[0], R = P.shape[1], K = P.shape[2];
        for (int64_t h = 0; h < H; ++h) {
            if (!hs.empty() && std::ranges::find(hs, h) == hs.end()) continue;
            for (int64_t r = 0; r < R; ++r) {
                const int64_t pos = K - R + r;
                if (pos < q0 || pos >= q1) continue;
                for (int64_t k = k0; k < std::min(k1, K); ++k) P.data[static_cast<size_t>((h * R + r) * K + k)] = 0.f;
            }
        }
    };
    Hooks masks, fns;
    masks.add_intervention(first, cut);
    masks.add_intervention(last, early);
    fns.add(first, [&](const std::string&, Tensor& P) { zero(P, T - 1, T, 1, 4, {}); });
    fns.add(last, [&](const std::string&, Tensor& P) { zero(P, 3, 1000, 0, 2, heads); });

    const Device dev = device();
    set_device(Device::Cpu);
    const Tensor want = m.forward(t, &fns);
    check_close(m.forward(t, &masks), want);
    CHECK(max_abs_diff(m.forward(t), want) > 0.f);
    {  // a pattern captured after the mask shows it
        ActivationCache seen;
        Hooks h = masks;
        h.add_store([&](const std::string& n) { return n == first; }, seen);
        m.forward(t, &h);
        const Tensor& P = seen.at(first);
        for (int64_t hh = 0; hh < H0; ++hh)
            for (int64_t k = 1; k < 4; ++k) CHECK(P.data[static_cast<size_t>((hh * T + T - 1) * T + k)] == 0.f);
    }
    auto rows_of = [](const Tensor& x, int64_t r0, int64_t n) {
        const int64_t w = x.shape[1];
        return Tensor({n, w}, std::vector<float>(x.ptr() + r0 * w, x.ptr() + (r0 + n) * w));
    };
    {  // a KV cache: the first 5 positions, then the rest (positions, not rows)
        KVCache c;
        const Tensor a = m.forward_cached(Tokens(t.begin(), t.begin() + 5), c, &masks);
        const Tensor b = m.forward_cached(Tokens(t.begin() + 5, t.end()), c, &masks);
        check_close(a, rows_of(want, 0, 5));
        check_close(b, rows_of(want, 5, T - 5));
    }
    // Refused: a mask off hook_pattern, bad spans or heads, another intervention at hook_pattern, a hook function
    // at hook_pattern in a batched pass.
    auto refused = [&](const std::string& name, Intervention e) {
        Hooks h;
        h.add_intervention(name, std::move(e));
        CHECK_THROWS(m.forward(t, &h));
    };
    refused("blocks.0.hook_resid_post", cut);
    refused(first, Intervention::mask({{2, 2, 0, 1}}));
    refused(first, Intervention::mask({{2, 3, 1, 1}}));
    refused(first, Intervention::mask({{-1, 3, 0, 1}}));
    refused(first, Intervention::mask({{2, 3, 0, 1}}, {H0}));
    refused(first, Intervention::scale(0.5f));
    {
        KVBatch kb(2);
        CHECK_THROWS(m.forward_cached({t, u}, kb, &fns));
    }
    set_device(dev);

    // Stacked sequences, each with masks of its own (the second: one at its own positions), against each alone.
    Hooks other, other_fns;
    other.add_intervention(first, Intervention::mask({{4, 7, 2, 4}}, {H0 - 1}));
    other_fns.add(first, [&](const std::string&, Tensor& P) { zero(P, 4, 7, 2, 4, {H0 - 1}); });
    set_device(Device::Cpu);
    const Tensor want_u = m.forward(u, &other_fns);
    set_device(dev);
    auto check_devices = [&](const std::function<void()>& f) {
        set_device(Device::Cpu);
        f();
        set_device(dev);
        if (!m.gpu()) return;
        detail::set_gpu_min_rows(1);
        detail::set_gpu_min_work(1);
        f();
        detail::set_gpu_resident(false);  // blocks on the CPU, multiplies on the GPU (a whole pass only)
        check_close(m.forward(t, &masks), want);
        detail::set_gpu_resident(true);
        detail::set_gpu_min_rows(0);
        detail::set_gpu_min_work(0);
    };
    check_devices([&] {
        check_close(m.forward(t, &masks), want);
        KVBatch kb(2);
        const std::vector<Tensor> got = m.forward_cached({t, u}, kb, {&masks, &other});
        check_close(got[0], want);
        check_close(got[1], want_u);
        // continued: a chunk of each
        KVBatch kc(2);
        m.forward_cached({Tokens(t.begin(), t.begin() + 6), Tokens(u.begin(), u.begin() + 2)}, kc, {&masks, &other});
        const std::vector<Tensor> more =
            m.forward_cached({Tokens(t.begin() + 6, t.end()), Tokens(u.begin() + 2, u.end())}, kc, {&masks, &other});
        check_close(more[0], rows_of(want, 6, T - 6));
        check_close(more[1], rows_of(want_u, 2, 5));
        // shared masks: the same positions in every sequence
        KVBatch ks(2);
        const std::vector<Tensor> shared = m.forward_cached({t, t}, ks, &masks);
        check_close(shared[0], want);
        check_close(shared[1], want);
        // run_batch: each prompt's own hooks, an intervention on its rows too
        Hooks steer, steer_fn;
        steer.add_intervention("blocks.0.hook_resid_post", Intervention::scale(0.5f));
        steer_fn.add("blocks.0.hook_resid_post", [](const std::string&, Tensor& a) {
            for (float& x : a.data) x *= 0.5f;
        });
        BatchOptions o;
        o.logits = BatchRows::all;
        o.prompt_hooks = {&masks, &steer, &other};
        const BatchResult r = run_batch(m, {t, u, u}, o);
        check_close(r.logits[0], want);
        check_close(r.logits[2], want_u);
        const Device here = device();
        set_device(Device::Cpu);
        const Tensor want_steer = m.forward(u, &steer_fn);
        set_device(here);
        check_close(r.logits[1], want_steer);
    });
    // generate_batch with a mask for one sequence = generate() with it alone
    {
        GenerateOptions o;
        o.max_new_tokens = 5;
        Hooks late;  // the third generated token's query (position T + 2) can't see the prompt's first half
        late.add_intervention(first, Intervention::mask({{T + 2, T + 3, 0, T / 2}}));
        const std::vector<Tokens> got = generate_batch(m, {t, u}, o, {&late, nullptr});
        CHECK(got[0] == generate(m, t, o, &late));
        CHECK(got[1] == generate(m, u, o));
    }
    // Gradients: the same as through the hook function's edited pattern.
    {
        set_device(Device::Cpu);
        auto grads = [&](const Hooks* h) {
            ActivationCache g;
            m.run_with_gradients(
                t, [](const Tensor& lg) {
                    Tensor d(lg.shape);
                    d.data[static_cast<size_t>(d.numel() - 1)] = 1.f;
                    return d;
                },
                g, [](const std::string& n) { return n.ends_with("hook_resid_pre"); }, nullptr, h);
            return g;
        };
        const ActivationCache b = grads(&fns), cpu = grads(&masks);
        for (const auto& [n, g] : b) check_close(cpu.at(n), g);
        set_device(dev);
        if (m.gpu()) {
            const ActivationCache a = grads(&masks);
            for (const auto& [n, g] : b) check_close(a.at(n), g);
        }
    }
}

// Pattern rows (Hooks::add_pattern_rows, run_batch's captures of hook_pattern) = those rows of the whole pattern, masks
// applied: a whole pass, a KV cache's later chunk, stacked prompts (run_batch, rows last and positions), CPU and GPU.
void test_pattern_rows(const TransformerModel& m) {
    const HalfTolerance half_tolerance(m);
    const int64_t L = m.cfg().n_layers;
    const std::vector<Tokens> prompts = {seq(11, 87), seq(7, 88), seq(1, 89), seq(9, 90)};
    const std::string first = "blocks.0.attn.hook_pattern", last = std::format("blocks.{}.attn.hook_pattern", L - 1);
    auto is_pattern = [&](const std::string& n) { return n == first || n == last; };
    // Masks for the first two prompts, in their positions.
    std::vector<Hooks> masks(prompts.size());
    masks[0].add_intervention(first, Intervention::mask({{5, 11, 1, 4}}));
    masks[0].add_intervention(last, Intervention::mask({{10, 11, 0, 3}}, {0}));
    masks[1].add_intervention(last, Intervention::mask({{2, 7, 0, 2}}));
    // The whole patterns, on the CPU, with the masks.
    const Device dev = device();
    set_device(Device::Cpu);
    std::vector<ActivationCache> whole(prompts.size());
    for (size_t i = 0; i < prompts.size(); ++i) m.run_with_cache(prompts[i], whole[i], is_pattern, &masks[i]);
    set_device(dev);
    auto rows_of = [](const Tensor& P, const std::vector<int64_t>& rows, int64_t keys) {  // P[:, rows, :keys]
        const int64_t H = P.shape[0], T = P.shape[1], K = P.shape[2], n = std::ssize(rows);
        Tensor out({H, n, keys});
        for (int64_t h = 0; h < H; ++h)
            for (int64_t i = 0; i < n; ++i)
                std::copy_n(P.ptr() + (h * T + rows[static_cast<size_t>(i)]) * K, keys, out.ptr() + (h * n + i) * keys);
        return out;
    };
    const std::vector<std::vector<int64_t>> where = {{-1, 0, 5}, {6}, {0}, {-2, -1}};
    auto check = [&] {
        std::vector<const Hooks*> own;
        for (const Hooks& h : masks) own.push_back(&h);
        BatchOptions o;
        o.capture = is_pattern;
        o.capture_rows = BatchRows::last;
        o.prompt_hooks = own;
        const BatchResult last_rows = run_batch(m, prompts, o);
        o.capture_rows = BatchRows::positions;
        o.positions = where;
        o.logits = BatchRows::none;
        const BatchResult chosen = run_batch(m, prompts, o);
        for (size_t i = 0; i < prompts.size(); ++i) {
            const int64_t T = std::ssize(prompts[i]);
            std::vector<int64_t> pos;
            for (int64_t q : where[i]) pos.push_back(q < 0 ? q + T : q);
            for (const std::string& n : {first, last}) {
                check_close(last_rows.activations[i].at(n), rows_of(whole[i].at(n), {T - 1}, T));
                check_close(chosen.activations[i].at(n), rows_of(whole[i].at(n), pos, T));
            }
        }
        // One sequence: a whole pass, and a KV cache's later chunk (its rows over every key so far).
        const Tokens& t = prompts[0];
        Tensor got, got_cached;
        Hooks h = masks[0];
        h.add_pattern_rows([&](const std::string& n) { return n == last; }, {2, 9, 10},
                           [&](const std::string&, Tensor& P) { got = P; });
        m.forward(t, &h);
        check_close(got, rows_of(whole[0].at(last), {2, 9, 10}, 11));
        Hooks hc = masks[0];
        hc.add_pattern_rows([&](const std::string& n) { return n == last; }, {2, 9, 10},
                            [&](const std::string&, Tensor& P) { got_cached = P; });
        KVCache c;
        m.forward_cached(Tokens(t.begin(), t.begin() + 6), c, &masks[0]);
        m.forward_cached(Tokens(t.begin() + 6, t.end()), c, &hc);
        check_close(got_cached, rows_of(whole[0].at(last), {9, 10}, 11));  // position 2 isn't in this pass
    };
    set_device(Device::Cpu);
    check();
    set_device(dev);
    if (m.gpu()) {
        detail::set_gpu_min_rows(1);
        detail::set_gpu_min_work(1);
        check();
        detail::set_gpu_min_rows(0);
        detail::set_gpu_min_work(0);
    }
    // Refused: a negative position.
    Hooks bad;
    CHECK_THROWS(bad.add_pattern_rows(is_pattern, {-1}, [](const std::string&, Tensor&) {}));
}

// Interventions given positions (Intervention::positions) = the same given rows of a whole pass: in a whole pass, a KV
// cache's chunks (each edits the positions it runs), each prompt of run_batch, and generate_batch's steps (a position
// of the prompt edits only the prompt's pass, as a hook function editing passes of more than one row); CPU and GPU.
// Refused: per-position values in a pass running some of them, positions in a batched pass's shared hooks, a pass
// that doesn't place them (forward_from), rows and positions both.
void test_intervention_positions(const TransformerModel& m) {
    const HalfTolerance half_tolerance(m);
    const int64_t d = m.cfg().d_model, V = m.cfg().vocab_size;
    const std::string at = "blocks.0.hook_resid_post";
    const Tokens t = seq(9, 81, V);
    std::vector<float> v(static_cast<size_t>(d)), two(static_cast<size_t>(2 * d));
    for (int64_t j = 0; j < d; ++j) {
        v[static_cast<size_t>(j)] = 0.2f * static_cast<float>(j % 5) - 0.4f;
        two[static_cast<size_t>(j)] = v[static_cast<size_t>(j)];
        two[static_cast<size_t>(d + j)] = -v[static_cast<size_t>(j)];
    }
    auto edit = [&](std::vector<float> values, std::vector<int64_t> rows, std::vector<int64_t> positions) {
        Intervention e;
        e.op = Intervention::Op::add;
        e.values = std::move(values);
        e.rows = std::move(rows);
        e.positions = std::move(positions);
        Hooks h;
        h.add_intervention(at, e);
        return h;
    };
    const Hooks by_rows = edit(v, {2, 7}, {}), by_pos = edit(v, {}, {2, 7, 30});  // 30: never run
    const Hooks each_rows = edit(two, {2, 6}, {}), each_pos = edit(two, {}, {2, 6});
    auto check = [&] {
        const Tensor whole = m.forward(t, &by_rows);
        check_close(m.forward(t, &by_pos), whole);
        check_close(m.forward(t, &each_pos), m.forward(t, &each_rows));
        KVCache c;  // chunks 0..3 and 4..8: each edits its own of positions 2 and 7
        const Tensor a = m.forward_cached(Tokens(t.begin(), t.begin() + 4), c, &by_pos);
        const Tensor b = m.forward_cached(Tokens(t.begin() + 4, t.end()), c, &by_pos);
        check_close(stack_rows({a, b}), whole);
        KVCache c2;  // values for each position, the pass running one of them
        CHECK_THROWS(m.forward_cached(Tokens(t.begin(), t.begin() + 4), c2, &each_pos));
        // run_batch: each prompt's own positions
        const std::vector<Tokens> prompts = {t, seq(4, 82, V), seq(7, 83, V)};
        BatchOptions o;
        o.logits = BatchRows::all;
        o.prompt_hooks = {&by_pos, &by_pos, nullptr};
        const BatchResult got = run_batch(m, prompts, o);
        check_close(got.logits[0], whole);
        check_close(got.logits[1], m.forward(prompts[1], &by_pos));  // position 2 only
        check_close(got.logits[2], m.forward(prompts[2]));
        BatchOptions shared;
        shared.hooks = &by_pos;
        CHECK_THROWS(run_batch(m, prompts, shared));
        // generate_batch: the prompt's last position edited in the prompt's pass only
        GenerateOptions g;
        g.max_new_tokens = 5;
        std::vector<Hooks> steer(prompts.size()), fn(prompts.size());
        std::vector<const Hooks*> sp, fp;
        for (size_t i = 0; i < prompts.size(); ++i) {
            steer[i] = edit(v, {}, {static_cast<int64_t>(prompts[i].size()) - 1});
            fn[i].add(at, [&v, d](const std::string&, Tensor& x) {
                if (x.shape[0] < 2) return;  // a generated token's step
                for (int64_t j = 0; j < d; ++j) x.ptr()[(x.shape[0] - 1) * d + j] += v[static_cast<size_t>(j)];
            });
            sp.push_back(&steer[i]);
            fp.push_back(&fn[i]);
        }
        CHECK(generate_batch(m, prompts, g, sp) == generate_batch(m, prompts, g, fp));
    };
    const Device dev = device();
    set_device(Device::Cpu);
    check();
    set_device(dev);
    if (m.gpu()) {
        detail::set_gpu_min_rows(1);
        detail::set_gpu_min_work(1);
        check();
        detail::set_gpu_min_rows(0);
        detail::set_gpu_min_work(0);
    }
    CHECK_THROWS(m.forward_from(0, m.embed(t), &by_pos));  // not placed in positions
    Hooks both = edit(v, {1}, {2});
    CHECK_THROWS(m.forward(t, &both));
}

// Suffixes after prefixes (prefill, run_batch with a prefix, TransformerModel::forward_after) = the whole prompts'
// passes: several suffixes of 1-3 tokens after each of three prefixes, each with its own interventions (a set at its
// last row, a mask of prefix keys) and captures at its last row (hook_resid_post, hook_pattern over every key); on the
// CPU and the GPU, the prefixes there or not. The batch is left as it was; bad ones refused.
void test_suffixes(const TransformerModel& m) {
    const HalfTolerance half_tolerance(m);
    const int64_t L = m.cfg().n_layers, d = m.cfg().d_model, V = m.cfg().vocab_size;
    const std::vector<Tokens> prefixes = {seq(9, 91, V), seq(4, 92, V), seq(12, 93, V)};
    const std::vector<Tokens> suffixes = {seq(1, 94, V), seq(3, 95, V), seq(2, 96, V), seq(1, 97, V), seq(1, 98, V)};
    const std::vector<int64_t> of = {0, 0, 2, 1, 2};
    const std::string resid = std::format("blocks.{}.hook_resid_post", L - 1);
    const std::string pattern = std::format("blocks.{}.attn.hook_pattern", L - 1);
    std::vector<Tokens> whole;
    std::vector<Hooks> own(suffixes.size());
    std::vector<float> v(static_cast<size_t>(d));
    for (int64_t j = 0; j < d; ++j) v[static_cast<size_t>(j)] = 0.1f * static_cast<float>(j % 7) - 0.3f;
    for (size_t i = 0; i < suffixes.size(); ++i) {
        Tokens t = prefixes[static_cast<size_t>(of[i])];
        t.insert(t.end(), suffixes[i].begin(), suffixes[i].end());
        whole.push_back(t);
        if (i % 2 == 0) {  // the suffix's last row set to v
            Intervention e;
            e.op = Intervention::Op::set;
            e.values = v;
            e.rows = {-1};
            own[i].add_intervention("blocks.0.hook_resid_post", e);
        }
        if (i != 3) own[i].add_intervention(pattern, Intervention::mask({{std::ssize(t) - 1, std::ssize(t), 1, 3}}));
    }
    std::vector<const Hooks*> hooks;
    for (const Hooks& h : own) hooks.push_back(&h);
    auto wanted = [&](const std::string& n) { return n == resid || n == pattern; };
    auto check = [&] {
        BatchOptions o;  // the whole prompts
        o.capture = wanted;
        o.capture_rows = BatchRows::last;
        o.prompt_hooks = hooks;
        const BatchResult ref = run_batch(m, whole, o);
        KVBatch pc = prefill(m, prefixes);
        std::vector<Tensor> keys_before;
        for (int64_t i = 0; i < pc.size(); ++i) keys_before.push_back(pc[i].keys(L - 1));
        o.prefix = &pc;
        o.prefix_of = of;
        const BatchResult got = run_batch(m, suffixes, o);
        for (size_t i = 0; i < suffixes.size(); ++i) {
            check_close(got.logits[i], ref.logits[i]);
            check_close(got.activations[i].at(resid), ref.activations[i].at(resid));
            check_close(got.activations[i].at(pattern), ref.activations[i].at(pattern));  // (H, 1, prefix + suffix)
        }
        // Every row's logits, through forward_after itself; the batch as it was.
        const std::vector<Tensor> rows = m.forward_after(suffixes, of, pc, nullptr, false, nullptr, &hooks);
        for (size_t i = 0; i < suffixes.size(); ++i) {
            const int64_t P = std::ssize(prefixes[static_cast<size_t>(of[i])]), T = std::ssize(whole[i]);
            CHECK(rows[i].shape[0] == T - P);
            check_close(rows[i], ::rows(m.forward(whole[i], &own[i]), P, T));
        }
        for (int64_t i = 0; i < pc.size(); ++i) {
            CHECK(pc[i].size() == std::ssize(prefixes[static_cast<size_t>(i)]));
            check_close(pc[i].keys(L - 1), keys_before[static_cast<size_t>(i)]);
        }
        // Bad: a prefix out of range, too few prefixes named, prefix_of without a prefix.
        BatchOptions bad = o;
        bad.prefix_of = {0, 0, 3, 1, 2};
        CHECK_THROWS(run_batch(m, suffixes, bad));
        bad.prefix_of = {0, 1};
        CHECK_THROWS(run_batch(m, suffixes, bad));
        bad.prefix = nullptr;
        bad.prefix_of = of;
        CHECK_THROWS(run_batch(m, suffixes, bad));
    };
    const Device dev = device();
    set_device(Device::Cpu);
    check();
    set_device(dev);
    if (m.gpu()) {
        detail::set_gpu_min_rows(1);
        detail::set_gpu_min_work(1);
        check();
        detail::set_gpu_min_rows(0);
        detail::set_gpu_min_work(0);
    }
}

// Projections (Intervention::project) = the same made by hook functions: removing a subspace, keeping it, swapping
// another run's component in (per-row targets of listed rows), a head's span at hook_z; on the CPU and the GPU (one
// pass, a KV cache, stacked passes of a job whose projections merge); bad ones refused.
void test_projections(const TransformerModel& m) {
    const HalfTolerance half_tolerance(m);
    const int64_t L = m.cfg().n_layers, d = m.cfg().d_model, T = 9, k = std::min<int64_t>(5, d);
    const int64_t H0 = m.layer_cfg(0).n_heads, D0 = m.layer_cfg(0).head_dim(), kh = std::min<int64_t>(3, D0);
    const Tokens t = seq(T, 83), other = seq(T, 84);
    // Orthonormal columns (n, k) by Gram-Schmidt of fixed pseudo-random ones.
    auto basis = [](int64_t n, int64_t cols, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd;
        std::vector<double> Q(static_cast<size_t>(n * cols));
        for (double& v : Q) v = nd(rng);
        auto q = [&](int64_t i, int64_t a) -> double& { return Q[static_cast<size_t>(i * cols + a)]; };
        for (int64_t a = 0; a < cols; ++a) {
            for (int pass = 0; pass < 2; ++pass)
                for (int64_t b = 0; b < a; ++b) {
                    double dot = 0;
                    for (int64_t i = 0; i < n; ++i) dot += q(i, a) * q(i, b);
                    for (int64_t i = 0; i < n; ++i) q(i, a) -= dot * q(i, b);
                }
            double norm = 0;
            for (int64_t i = 0; i < n; ++i) norm += q(i, a) * q(i, a);
            for (int64_t i = 0; i < n; ++i) q(i, a) /= std::sqrt(norm);
        }
        return std::vector<float>(Q.begin(), Q.end());
    };
    const std::vector<float> Q = basis(d, k, 7), Qh = basis(D0, kh, 8);
    // x - P x + P t at values offset .. offset + n - 1 of a row (P onto Q's span, or its complement).
    auto project = [](float* x, const float* tv, const std::vector<float>& B, int64_t n, bool complement) {
        const int64_t cols = std::ssize(B) / n;
        auto b = [&](int64_t i, int64_t a) { return double(B[static_cast<size_t>(i * cols + a)]); };
        std::vector<double> c(static_cast<size_t>(cols), 0.0);
        for (int64_t i = 0; i < n; ++i)
            for (int64_t a = 0; a < cols; ++a) c[static_cast<size_t>(a)] += b(i, a) * (x[i] - (tv ? tv[i] : 0.f));
        for (int64_t i = 0; i < n; ++i) {
            double u = 0;
            for (int64_t a = 0; a < cols; ++a) u += b(i, a) * c[static_cast<size_t>(a)];
            x[i] = complement ? float((tv ? tv[i] : 0.f) + u) : float(x[i] - u);
        }
    };
    const Device dev = device();
    set_device(Device::Cpu);
    ActivationCache donor;
    m.run_with_cache(other, donor);
    set_device(dev);
    const std::string mid = std::format("blocks.{}.hook_resid_post", L / 2);
    const std::vector<int64_t> swapped = {T - 1, 2};  // listed out of order
    std::vector<float> targets;
    for (int64_t r : swapped) {
        const float* from = donor.at(mid).ptr() + r * d;
        targets.insert(targets.end(), from, from + d);
    }
    Hooks edits, fns;
    edits.add_intervention("blocks.0.hook_resid_post", Intervention::project(Q, k));  // remove
    fns.add("blocks.0.hook_resid_post", [&](const std::string&, Tensor& a) {
        for (int64_t r = 0; r < T; ++r) project(a.ptr() + r * d, nullptr, Q, d, false);
    });
    edits.add_intervention(mid, Intervention::project(Q, k, targets, true, swapped));  // swap the complement in
    fns.add(mid, [&](const std::string&, Tensor& a) {
        for (size_t i = 0; i < swapped.size(); ++i)
            project(a.ptr() + swapped[i] * d, targets.data() + i * static_cast<size_t>(d), Q, d, true);
    });
    Intervention head = Intervention::project(Qh, kh, {}, true, {1, 3});  // keep a subspace of the last head
    head.offset = (H0 - 1) * D0;
    edits.add_intervention("blocks.0.attn.hook_z", head);
    fns.add("blocks.0.attn.hook_z", [&](const std::string&, Tensor& z) {  // (T, H, D)
        for (int64_t r : {1, 3}) project(z.ptr() + (r * H0 + H0 - 1) * D0, nullptr, Qh, D0, true);
    });

    set_device(Device::Cpu);
    const Tensor want = m.forward(t, &fns);
    check_close(m.forward(t, &edits), want);
    CHECK(max_abs_diff(m.forward(t), want) > 0.f);
    {  // after removal, Q^T x = 0 at that hook
        ActivationCache after;
        Hooks h;
        h.add_intervention("blocks.0.hook_resid_post", Intervention::project(Q, k));
        h.add_store([](const std::string& n) { return n == "blocks.0.hook_resid_post"; }, after);
        m.forward(t, &h);
        const Tensor& a = after.at("blocks.0.hook_resid_post");
        double worst = 0, scale = 0;
        for (int64_t r = 0; r < T; ++r)
            for (int64_t c = 0; c < k; ++c) {
                double dot = 0;
                for (int64_t i = 0; i < d; ++i) {
                    dot += double(Q[static_cast<size_t>(i * k + c)]) * a.data[static_cast<size_t>(r * d + i)];
                    scale = std::max(scale, std::fabs(double(a.data[static_cast<size_t>(r * d + i)])));
                }
                worst = std::max(worst, std::fabs(dot));
            }
        CHECK(worst <= 1e-5 * std::max(1.0, scale));
    }
    {  // a KV cache: the same as one pass
        KVCache c1, c2;
        check_close(m.forward_cached(t, c1, &edits), m.forward_cached(t, c2, &fns));
    }
    // Refused: a basis that doesn't fill whole rows of the span, targets that fit no layout.
    auto refused = [&](Intervention e) {
        Hooks h;
        h.add_intervention("blocks.0.hook_resid_pre", std::move(e));
        CHECK_THROWS(m.forward(t, &h));
    };
    Intervention bad = Intervention::project(Q, k);
    bad.length = d - 1;
    refused(bad);
    refused(Intervention::project(Q, k, std::vector<float>(static_cast<size_t>(d + 1), 0.f)));
    refused(Intervention::project(Q, k, std::vector<float>(static_cast<size_t>(2 * d), 0.f), false, {0, 1, 2}));
    CHECK_THROWS(Intervention::project(Q, k + 1));
    set_device(dev);

    if (!m.gpu()) return;
    detail::set_gpu_min_rows(1);
    detail::set_gpu_min_work(1);
    for (bool resident : {true, false}) {
        detail::set_gpu_resident(resident);
        check_close(m.forward(t, &edits), want);
    }
    detail::set_gpu_resident(true);
    {
        KVCache c1;
        check_close(m.forward_cached(t, c1, &edits), want);
    }
    // A job of three passes of the prompt from layer 0, each with its own per-row swap (one basis), which merge:
    // their last logits = each pass alone on the CPU.
    {
        ActivationCache cache;
        m.run_with_cache(t, cache);
        const Intervention one = Intervention::project(Q, k, targets, true, swapped);
        detail::Job job;
        job.items = {{0, 1, 2}};
        job.rows = [&](int64_t, int64_t) { return T; };
        job.pass = [&](int64_t, int64_t item) {
            detail::Segment p;
            p.len = T;
            p.input = cache.at("blocks.0.hook_resid_pre").ptr();
            if (item != 1) {  // the middle one unedited
                Intervention e = one;  // shares the basis
                p.hooks.add_intervention(mid, std::move(e));
            }
            return p;
        };
        std::vector<Tensor> got(3);
        std::mutex mu;
        job.output = detail::Output::last_logits;
        detail::run_job(m, job, [&](detail::JobBatch& b, const Tensor& out) {
            std::scoped_lock lock(mu);
            for (int64_t s = 0; s < b.size(); ++s) {
                const int64_t V = out.shape[1];
                got[static_cast<size_t>(b.item(s))] =
                    Tensor({1, V}, std::vector<float>(out.ptr() + s * V, out.ptr() + (s + 1) * V));
            }
        });
        Hooks single;
        single.add_intervention(mid, one);
        set_device(Device::Cpu);
        const Tensor plain = m.forward(t), edited = m.forward(t, &single);
        set_device(dev);
        const int64_t V = plain.shape[1];
        auto last = [&](const Tensor& x) {
            return Tensor({1, V}, std::vector<float>(x.ptr() + (T - 1) * V, x.ptr() + T * V));
        };
        check_close(got[0], last(edited));
        check_close(got[1], last(plain));
        check_close(got[2], last(edited));
    }
    detail::set_gpu_min_rows(0);
    detail::set_gpu_min_work(0);
}

// Interventions (Hooks::add_intervention) = the same edits made by hook functions, on the CPU exactly, on the GPU
// (one pass, stacked passes, a KV cache) to rounding; captures before and after an edit at the same hook point see
// it before and after; bad interventions are refused.
void test_interventions(const TransformerModel& m) {
    const HalfTolerance half_tolerance(m);  // fp16 weights: the GPU rounds its multiplies' inputs
    const int64_t L = m.cfg().n_layers, d = m.cfg().d_model, T = 9;
    const int64_t H0 = m.layer_cfg(0).n_heads, D0 = m.layer_cfg(0).head_dim();
    const int64_t Hk0 = m.layer_cfg(0).kv_heads();
    const Tokens t = seq(T, 81);
    std::vector<float> steer(static_cast<size_t>(d));
    for (int64_t j = 0; j < d; ++j) steer[static_cast<size_t>(j)] = 0.01f * static_cast<float>(j % 7) - 0.02f;
    std::vector<float> head_rows(static_cast<size_t>(2 * D0));
    for (size_t j = 0; j < head_rows.size(); ++j) head_rows[j] = 0.1f * static_cast<float>(j % 5);
    const std::string last = std::format("blocks.{}.", L - 1);

    // The interventions, and the same edits as functions.
    Hooks edits, fns;
    edits.add_intervention([](const std::string& n) { return n.ends_with("hook_resid_post"); },
                           Intervention::add(steer));
    fns.add_filter([](const std::string& n) { return n.ends_with("hook_resid_post"); },
                   [&](const std::string&, Tensor& a) {
                       for (int64_t r = 0; r < a.shape[0]; ++r)
                           for (int64_t j = 0; j < d; ++j) a.data[r * d + j] += steer[static_cast<size_t>(j)];
                   });
    edits.add_intervention("blocks.0.attn.hook_z", Intervention::set_head(H0 - 1, D0, head_rows, {1, -1}));
    fns.add("blocks.0.attn.hook_z", [&](const std::string&, Tensor& z) {  // (T, H, D)
        for (int64_t i = 0; i < 2; ++i)
            std::copy_n(head_rows.data() + i * D0, D0, z.ptr() + ((i == 0 ? 1 : T - 1) * H0 + H0 - 1) * D0);
    });
    Intervention q_span;  // a span across the first two heads of hook_k, positions 0 and 4: x 0.5
    q_span.op = Intervention::Op::multiply;
    q_span.values = {0.5f};
    q_span.rows = {4, 0};
    q_span.offset = D0 / 2;
    q_span.length = std::min(D0, Hk0 * D0 - D0 / 2);
    edits.add_intervention("blocks.0.attn.hook_k", q_span);
    fns.add("blocks.0.attn.hook_k", [&](const std::string&, Tensor& k) {  // (Hkv, T, D)
        for (int64_t r : {4, 0})
            for (int64_t j = 0; j < q_span.length; ++j) {
                const int64_t p = q_span.offset + j;
                k.data[((p / D0) * T + r) * D0 + p % D0] *= 0.5f;
            }
    });
    if (m.cfg().has_mlp()) {
        edits.add_intervention(last + "hook_mlp_out", Intervention::scale(1.5f));
        fns.add(last + "hook_mlp_out", [](const std::string&, Tensor& a) {
            for (float& v : a.data) v *= 1.5f;
        });
    }
    // Captures on either side of an edit at one hook point.
    ActivationCache before, after;
    Hooks probes;
    probes.add_store([](const std::string& n) { return n == "blocks.0.hook_resid_post"; }, before);
    Intervention plus_one;  // every value + 1
    plus_one.op = Intervention::Op::add;
    plus_one.values = {1.f};
    probes.add_intervention("blocks.0.hook_resid_post", plus_one);
    probes.add_store([](const std::string& n) { return n == "blocks.0.hook_resid_post"; }, after);

    const Device dev = device();
    set_device(Device::Cpu);
    const Tensor want = m.forward(t, &fns);
    CHECK(max_abs_diff(m.forward(t, &edits), want) == 0.f);
    CHECK(max_abs_diff(m.forward(t), want) > 0.f);
    m.forward(t, &probes);
    const Tensor b0 = before.at("blocks.0.hook_resid_post"), a0 = after.at("blocks.0.hook_resid_post");
    CHECK(a0.shape == b0.shape);
    for (size_t i = 0; i < a0.data.size() && a0.shape == b0.shape; ++i) CHECK(a0.data[i] == b0.data[i] + 1.f);
    set_device(dev);

    // Refused: a span past the position's end, values that fit no layout, a position twice or out of range,
    // hook_pattern.
    auto refused = [&](const std::string& name, Intervention e) {
        Hooks h;
        h.add_intervention(name, std::move(e));
        CHECK_THROWS(m.forward(t, &h));
    };
    Intervention bad;
    bad.values = {0.f};
    bad.offset = d - 1;
    bad.length = 2;
    refused("blocks.0.hook_resid_pre", bad);
    refused("blocks.0.hook_resid_pre", Intervention::add(std::vector<float>(static_cast<size_t>(d + 1), 0.f)));
    bad = Intervention::set_head(0, D0, std::vector<float>(static_cast<size_t>(3 * D0), 0.f), {0, 1});
    refused("blocks.0.attn.hook_z", bad);
    refused("blocks.0.attn.hook_z", Intervention::set_head(0, D0, {}, {2, 2}));
    refused("blocks.0.attn.hook_z", Intervention::set_head(0, D0, {}, {T}));
    refused("blocks.0.attn.hook_z", Intervention::set_head(H0, D0));
    refused("blocks.0.attn.hook_pattern", Intervention::scale(2.f));

    // A KV cache: the same as one pass.
    {
        KVCache c1, c2;
        Hooks steer_e, steer_f;
        steer_e.add_intervention("blocks.0.hook_resid_post", Intervention::add(steer));
        steer_f.add("blocks.0.hook_resid_post", [&](const std::string&, Tensor& a) {
            for (int64_t r = 0; r < a.shape[0]; ++r)
                for (int64_t j = 0; j < d; ++j) a.data[r * d + j] += steer[static_cast<size_t>(j)];
        });
        check_close(m.forward_cached(t, c1, &steer_e), m.forward_cached(t, c2, &steer_f));
    }

    // The GPU: one pass and stacked passes, the same to rounding.
    if (!m.gpu()) return;
    detail::set_gpu_min_rows(1);
    detail::set_gpu_min_work(1);
    for (bool resident : {true, false}) {
        detail::set_gpu_resident(resident);
        check_close(m.forward(t, &edits), want);
        before.clear();
        after.clear();
        m.forward(t, &probes);
        check_close(before.at("blocks.0.hook_resid_post"), b0);
        check_close(after.at("blocks.0.hook_resid_post"), a0);
    }
    detail::set_gpu_resident(true);
    // A hook function sees every earlier capture already stored (they are handed over on another thread).
    {
        ActivationCache store;
        Hooks h;
        h.add_store([](const std::string& n) { return n.ends_with("hook_resid_post"); }, store);
        int64_t seen = -1;
        h.add(std::format("blocks.{}.attn.hook_z", L - 1),
              [&](const std::string&, Tensor&) { seen = static_cast<int64_t>(store.size()); });
        m.forward(t, &h);
        CHECK(seen == L - 1);
        CHECK(static_cast<int64_t>(store.size()) == L);
    }
    // Stacked: two copies of the prompt, an edit of rows of the second only = a pass of the prompt with that edit.
    {
        ActivationCache cache;
        m.run_with_cache(t, cache);
        detail::RowBatch rb;
        rb.gpu = m.gpu();
        rb.add(0, T);
        rb.add(0, T);
        Tensor x({2 * T, d});
        for (int s = 0; s < 2; ++s) std::ranges::copy(cache.at("blocks.0.hook_resid_pre").data, x.ptr() + s * T * d);
        Hooks stacked, single;
        std::vector<float> vals(static_cast<size_t>(T * D0));
        for (size_t j = 0; j < vals.size(); ++j) vals[j] = 0.05f * static_cast<float>(j % 11);
        std::vector<int64_t> second(static_cast<size_t>(T));
        for (int64_t r = 0; r < T; ++r) second[static_cast<size_t>(r)] = T + r;
        stacked.add_intervention("blocks.0.attn.hook_z", Intervention::set_head(0, D0, vals, second));
        single.add_intervention("blocks.0.attn.hook_z", Intervention::set_head(0, D0, vals));
        const Tensor got = detail::Forward::blocks(m, 0, x, rb, &stacked, detail::Output::last_logits);
        set_device(Device::Cpu);
        const Tensor plain = m.forward(t), edited = m.forward(t, &single);
        set_device(dev);
        check_close(rows(got, 0, 1), rows(plain, T - 1, T));
        check_close(rows(got, 1, 2), rows(edited, T - 1, T));
    }
    detail::set_gpu_min_rows(0);
    detail::set_gpu_min_work(0);
}

// Exercise the execution policies together. Reference passes use the same model and precision,
// with one sequence or site at a time. Compare actual activations, cache entries and logits.
void test_execution_requests() {
    const Device before = device();
    const ModelConfig cfg = tiny([](ModelConfig& c) {
        c.n_layers = 3;
        c.n_kv_heads = 2;
    });
    const Tokens t = seq(9, 723);
    const int64_t T = std::ssize(t);
    for (auto format : {WeightFormat::fp32, WeightFormat::fp16}) {
        const TransformerModel m = random_model(cfg, 13, format);
        const HalfTolerance tol(m);
        for (Device dev : {Device::Cpu, Device::Gpu}) {
            if (dev == Device::Gpu && !m.gpu()) continue;
            set_device(dev);
            ActivationCache baseline;
            const Tensor plain = m.run_with_cache(t, baseline);
            check_close(m.forward_from(cfg.n_layers, baseline.at("blocks.2.hook_resid_post")), plain);

            // End after the last requested block, including embedding-only and pattern-only passes.
            // A later callback or the final norm must still see the entire sequence.
            for (const char* point : {"hook_embed", "blocks.0.attn.hook_pattern", "blocks.1.hook_resid_post",
                                      "hook_final"}) {
                BatchOptions capture;
                capture.logits = BatchRows::none;
                capture.capture = [point](const std::string& n) { return n == point; };
                const BatchResult result = run_batch(m, {t}, capture);
                CHECK(result.logits[0].shape == (Shape{0, cfg.vocab_size}));
                check_close(result.activations[0].at(point), baseline.at(point));
                int seen = 0;
                Hooks late;
                late.add("blocks.2.hook_resid_post", [&](const std::string&, Tensor&) { ++seen; });
                capture.prompt_hooks = {&late};
                run_batch(m, {t}, capture);
                CHECK(seen == 1);
            }

            // Mixed starts, one baseline. Captures at early blocks must exclude segments still waiting to join.
            detail::Job job;
            job.items = {{1}, {3}, {6}};
            job.baseline = &baseline;
            job.rows = [&](int64_t, int64_t pos) { return T - pos; };
            auto site = [](int64_t l) { return std::format("blocks.{}.hook_resid_pre", l); };
            for (int64_t l = 0; l < cfg.n_layers; ++l) job.captures.insert(site(l));
            auto edit = [&](int64_t row) {
                Intervention e = Intervention::add(std::vector<float>(cfg.d_model, 0.25f));
                e.rows = {row};
                return e;
            };
            job.pass = [&](int64_t layer, int64_t pos) {
                detail::Segment s{.start = pos, .len = T - pos,
                                  .input = baseline.at(site(layer)).ptr() + pos * cfg.d_model};
                s.hooks.add_intervention(site(layer), edit(0));
                return s;
            };
            // One item per layer. Parallel callbacks fill distinct slots and all
            // assertions run after run_job joins, since CHECK shares counters.
            struct LayerResult {
                Tensor logits;
                ActivationCache captures;
            };
            auto collect = [&] {
                std::vector<LayerResult> results(cfg.n_layers);
                detail::run_job(m, job, [&](detail::JobBatch& b, const Tensor& out) {
                    for (int64_t i = 0; i < b.size(); ++i)
                        results[b.layer(i)] = {rows(out, i, i + 1), std::move(b.captured(i))};
                });
                return results;
            };
            const HalfCounts before_job = m.half_counts();
            const auto full = collect();
            if (dev == Device::Gpu && format == WeightFormat::fp16) {
                // One wave of batches binds the observed FP32 prefix and submits its blocks together.
                const auto batches = detail::plan_job(m, job.kind, job.items, job.rows).batches;
                CHECK((m.half_counts() - before_job).runs == std::ssize(batches));

                // Three batches on two workers keep the same prefix resident but
                // interleave the 3 + 2 + 1 remaining blocks on the device.
                const int threads = num_threads();
                set_num_threads(2);
                detail::set_patch_batch_rows(1, 1);
                const HalfCounts before_split = m.half_counts();
                const auto split = collect();
                detail::set_patch_batch_rows(0, 0);
                set_num_threads(threads);
                CHECK((m.half_counts() - before_split).runs == 6);
                for (int64_t l = 0; l < cfg.n_layers; ++l) check_close(split[l].logits, full[l].logits);
            }
            for (int64_t l = 0; l < cfg.n_layers; ++l) {
                const int64_t pos = job.items[l][0];
                Hooks h;
                h.add_intervention(site(l), edit(pos));
                ActivationCache ref;
                check_close(full[l].logits, m.run_with_cache(t, ref, {}, &h, true));
                CHECK(std::ssize(full[l].captures) == cfg.n_layers - l);
                for (int64_t j = l; j < cfg.n_layers; ++j)
                    check_close(full[l].captures.at(site(j)), rows(ref.at(site(j)), pos, T));
            }

            // Each joining segment selects its own rows, including the empty selection.
            // Multiple capture banks must preserve the active segment count of each block.
            auto full_pass = job.pass;
            job.pass = [&](int64_t layer, int64_t pos) {
                auto s = full_pass(layer, pos);
                s.capture_rows = layer == 1 ? std::vector<int64_t>{} : std::vector<int64_t>{s.len - 1, 0};
                return s;
            };
            const auto picked = collect();
            for (int64_t l = 0; l < cfg.n_layers; ++l) {
                check_close(picked[l].logits, full[l].logits);
                CHECK(picked[l].captures.size() == full[l].captures.size());
                for (const auto& [name, ref] : full[l].captures) {
                    const auto& got = picked[l].captures.at(name);
                    CHECK(got.size(0) == (l == 1 ? 0 : 2));
                    if (l == 1) continue;
                    check_close(rows(got, 0, 1), rows(ref, ref.size(0) - 1, ref.size(0)));
                    check_close(rows(got, 1, 2), rows(ref, 0, 1));
                }
            }

            if (dev == Device::Gpu) {
                // Refuse a prefix outside the observation before a device read. A bad
                // layer must also fail before partially initialized storage is shared.
                detail::Job bad = job;
                bad.pass = [&](int64_t l, int64_t pos) {
                    auto s = full_pass(l, pos);
                    s.start = T + 1;
                    return s;
                };
                auto ignore = [](detail::JobBatch&, const Tensor&) {};
                CHECK_THROWS(detail::run_job(m, bad, ignore));
                ActivationCache wrong = baseline;
                wrong.at("blocks.2.attn.hook_v") = Tensor({1, T, 1});
                bad = job;
                bad.baseline = &wrong;
                CHECK_THROWS(detail::run_job(m, bad, ignore));
            }

            // Two suffixes share a region. The batch capture precedes the local edit, the
            // segment's store follows it. Negative/duplicate output rows keep their order.
            KVBatch prefix = prefill(m, {seq(3, 50), seq(5, 51)}, 4);
            const KVBatch saved = prefix;
            const std::vector<Tokens> suffix = {seq(3, 101), seq(2, 102), seq(4, 103)};
            // Force bank reuse with many sparse hooks. Q/K/V are heads-first, Z rows-first.
            BatchOptions sparse;
            sparse.prefix = &prefix;
            sparse.prefix_of = {1, 0, 1};
            sparse.capture = [](const std::string& n) { return !n.ends_with("hook_pattern"); };
            const auto all = run_batch(m, suffix, sparse);
            sparse.capture_rows = BatchRows::positions;
            sparse.positions = {{-1, -1}, {}, {2, 0}};
            const auto selected = run_batch(m, suffix, sparse);
            for (size_t i = 0; i < suffix.size(); ++i) {
                check_close(all.logits[i], selected.logits[i]);
                for (const auto& [name, ref] : all.activations[i]) {
                    const auto& got = selected.activations[i].at(name);
                    const bool heads = name.ends_with("hook_q") || name.ends_with("hook_k") || name.ends_with("hook_v");
                    const int64_t h = heads ? ref.size(0) : 1, n = std::ssize(suffix[i]);
                    const int64_t width = ref.numel() / (n * h), kept = std::ssize(sparse.positions[i]);
                    Shape shape = ref.shape;
                    shape[heads ? 1 : 0] = kept;
                    CHECK(got.shape == shape);
                    for (int64_t j = 0; j < kept; ++j) {
                        const int64_t r = (n + sparse.positions[i][j]) % n;
                        for (int64_t a = 0; a < h; ++a)
                            CHECK(std::equal(got.ptr() + (a * kept + j) * width, got.ptr() + (a * kept + j + 1) * width,
                                             ref.ptr() + (a * n + r) * width));
                    }
                }
            }
            BatchOptions opt;
            opt.prefix = &prefix;
            opt.prefix_of = {1, 0, 1};
            opt.logits = opt.capture_rows = BatchRows::positions;
            opt.positions = {{-1, 0, -1}, {0}, {-1, 1}};
            opt.capture = [&](const std::string& n) { return n == site(0); };
            std::vector<Hooks> own(suffix.size());
            std::vector<ActivationCache> post(suffix.size());
            for (size_t i = 0; i < suffix.size(); ++i) {
                own[i].add_intervention(site(0), edit(-1)).add_store(opt.capture, post[i]);
                opt.prompt_hooks.push_back(&own[i]);
            }
            const BatchResult result = run_batch(m, suffix, opt);
            for (size_t i = 0; i < suffix.size(); ++i) {
                KVCache copy = saved[opt.prefix_of[i]];
                ActivationCache pre, after;
                Hooks h;
                h.add_store(opt.capture, pre).add_intervention(site(0), edit(-1)).add_store(opt.capture, after);
                const Tensor logits = m.forward_cached(suffix[i], copy, &h);
                check_close(post[i].at(site(0)), after.at(site(0)));
                for (int64_t j = 0; j < std::ssize(opt.positions[i]); ++j) {
                    int64_t r = opt.positions[i][j];
                    if (r < 0) r += std::ssize(suffix[i]);
                    check_close(rows(result.logits[i], j, j + 1), rows(logits, r, r + 1));
                    check_close(rows(result.activations[i].at(site(0)), j, j + 1), rows(pre.at(site(0)), r, r + 1));
                }
            }
            for (int64_t i = 0; i < prefix.size(); ++i)
                for (int64_t l = 0; l < cfg.n_layers; ++l) {
                    CHECK(same_values(prefix[i].keys(l), saved[i].keys(l)));
                    CHECK(same_values(prefix[i].values(l), saved[i].values(l)));
                }

            // A cold shared prefix. Force both passes to be in flight at a mutable hook,
            // then consume the same history with different inputs and capture destinations.
            KVBatch cold = saved;
            std::mutex lock;
            std::condition_variable ready;
            int arrived = 0;
            auto reader = [&](int i) {
                Hooks pause;
                pause.add(site(1), [&](const std::string&, Tensor&) {
                    std::unique_lock guard(lock);
                    ++arrived;
                    ready.notify_all();
                    if (!ready.wait_for(guard, std::chrono::seconds(10), [&] { return arrived == 2; }))
                        throw std::runtime_error("prefix readers did not overlap");
                });
                BatchOptions b;
                b.prefix = &cold;
                b.prefix_of = {1, 0, 1};
                b.logits = b.capture_rows = BatchRows::all;
                b.capture = [](const std::string& n) { return n.ends_with("hook_k") || n == "hook_final"; };
                b.hooks = &pause;
                return run_batch(m, {suffix[i], suffix[1], suffix[2 - i]}, b);
            };
            auto one = std::async(std::launch::async, reader, 0);
            auto two = std::async(std::launch::async, reader, 2);
            for (int i : {0, 2}) {
                const BatchResult actual = i ? two.get() : one.get();
                const auto expected = m.forward_after({suffix[i], suffix[1], suffix[2 - i]}, {1, 0, 1}, prefix);
                for (int j = 0; j < 3; ++j) {
                    check_close(actual.logits[j], expected[j]);
                    KVCache copy = saved[opt.prefix_of[j]];
                    ActivationCache ref;
                    Hooks h;
                    h.add_store([](const std::string& n) { return n.ends_with("hook_k") || n == "hook_final"; }, ref);
                    m.forward_cached(suffix[i ? 2 - j : j], copy, &h);
                    for (const auto& [name, a] : ref) check_close(actual.activations[j].at(name), a);
                }
            }
            for (int64_t i = 0; i < cold.size(); ++i)
                for (int64_t l = 0; l < cfg.n_layers; ++l) {
                    CHECK(same_values(cold[i].keys(l), saved[i].keys(l)));
                    CHECK(same_values(cold[i].values(l), saved[i].values(l)));
                }

            // Repair a speculative row in place, then replay the tail. Both replay and truncation
            // have to agree with a fresh continuation. A copy must remember which rows are stale.
            KVCache c;
            m.forward_cached(t, c);
            KVCache reference = c;
            reference.truncate(4);
            Hooks change;
            change.add_intervention(site(0), edit(0));
            const Tensor want = m.forward_cached({t[4]}, reference, &change);
            auto input = [&](int64_t i) { return rows(baseline.at(site(0)), i, i + 1); };
            check_close(m.rerun_cached(0, 4, input(4), c, &change), want);
            CHECK(c.size() == T);
            CHECK_THROWS(m.forward_cached({t[0]}, c));
            CHECK_THROWS(m.rerun_cached(0, 6, input(6), c));
            CHECK_THROWS(m.rerun_cached(1, 5, input(5), c));
            CHECK_THROWS(m.rerun_final(5, rows(baseline.at("hook_final"), 5, 6), c));
            KVCache truncated = c;
            CHECK_THROWS(m.forward_cached({t[0]}, truncated));
            truncated.truncate(5);
            for (int64_t i = 5; i < T; ++i) {
                const Tensor next = m.forward_cached({t[i]}, reference);
                check_close(m.rerun_cached(0, i, input(i), c), next);
                check_close(m.forward_cached({t[i]}, truncated), next);
            }
            for (int64_t l = 0; l < cfg.n_layers; ++l) {
                check_close(c.keys(l), reference.keys(l));
                check_close(c.values(l), reference.values(l));
            }
            check_close(m.forward_cached({t[0]}, c), m.forward_cached({t[0]}, reference));
        }
    }
    set_device(before);
}

// Joined execution from resident histories. Compare with independent continuations
// and single-row repairs, including both the untouched and the overwritten KV.
void test_cached_join() {
    using detail::Forward;
    using detail::Output;
    using detail::Segment;
    using detail::StateUpdate;
    const Device before = device();
    const bool tiled_before = detail::gpu_attention_tiled();
    const ModelConfig cfg = tiny([](ModelConfig& c) {
        c.n_layers = 5;
        c.d_model = 32;
        c.n_kv_heads = 2;
        c.max_seq_len = 128;
    });
    const auto site = [](int64_t l) { return std::format("blocks.{}.hook_resid_pre", l); };
    const std::vector<Tokens> prompts = {seq(8, 131), seq(10, 132), seq(12, 133)};
    const std::vector<Tokens> suffix = {seq(2, 141), seq(35, 142), seq(3, 143)};
    for (auto format : {WeightFormat::fp32, WeightFormat::fp16}) {
        const TransformerModel m = random_model(cfg, 27, format);
        const HalfTolerance tolerance(m);
        for (Device dev : {Device::Cpu, Device::Gpu}) {
            if (dev == Device::Gpu && !m.gpu()) continue;
            set_device(dev);
            KVBatch prefix = prefill(m, prompts);
            const KVBatch saved = prefix;
            for (bool tiled : {false, true}) {
                if (dev == Device::Cpu && tiled) continue;
                detail::set_gpu_attention_tiled(tiled);
                std::vector<Segment> segments(3);
                std::vector<Tensor> got(3), want(3);
                std::vector<ActivationCache> captured(3), expected(3);
                auto capture = [](const std::string& n) {
                    return n.ends_with("hook_k") || n.ends_with("hook_v") || n.ends_with("hook_resid_pre") ||
                           n.ends_with("hook_pattern") || n == "hook_final";
                };
                for (int i = 0; i < 3; ++i) {
                    Segment& s = segments[i];
                    s.source = i == 1 ? 0 : 1;  // share a region, use different prefix lengths
                    s.start = i == 0 ? prefix[s.source].size() : 2 + i;
                    s.layer = 2 * i;
                    s.len = std::ssize(suffix[i]);
                    s.result = &got[i];
                    s.captured = &captured[i];
                    s.pick = {s.len - 1, 0, s.len - 1};
                    KVCache cache = saved[s.source];
                    cache.truncate(s.start);
                    ActivationCache input;
                    Hooks ref;
                    ref.add_store([&](const std::string& n) { return n == site(s.layer); }, input);
                    Intervention e = Intervention::add(std::vector<float>(cfg.d_model, 0.01f * (i + 1)));
                    e.rows = {-1};
                    // A filter matching earlier layers must wait for this segment's rows.
                    s.hooks.add_intervention([](const std::string& n) { return n.ends_with("hook_resid_pre"); }, e);
                    if (i) s.hooks.add_intervention(site(0), e);
                    for (int64_t l = s.layer; l < cfg.n_layers; ++l) ref.add_intervention(site(l), e);
                    const auto mask = Intervention::mask({{s.start, s.start + s.len, 0, 2}}, {0});
                    const std::string pattern = std::format("blocks.{}.attn.hook_pattern", s.layer);
                    s.hooks.add_intervention(pattern, mask);
                    ref.add_intervention(pattern, mask);
                    ref.add_store([&](const std::string& n) {
                        return n == "hook_final" || (capture(n) && !n.ends_with("hook_pattern") &&
                               detail::hook_layer(n) >= s.layer);
                    }, expected[i]);
                    std::vector<int64_t> positions;
                    for (int64_t r = 0; r < s.len; ++r) positions.push_back(s.start + r);
                    ref.add_pattern_rows([&](const std::string& n) {
                        return n.ends_with("hook_pattern") && detail::hook_layer(n) >= s.layer;
                    }, positions, [&](const std::string& n, Tensor& a) { expected[i][n] = a; });
                    want[i] = m.forward_cached(suffix[i], cache, &ref);
                    if (i == 0) s.tokens = &suffix[i];
                    else s.own = std::move(input.at(site(s.layer)));
                }
                Forward request{m, segments, Output::logits};
                request.use(prefix, StateUpdate::discard);
                request.capture = capture;
                request.patterns = true;
                const HalfCounts counts = m.half_counts();
                request.run();
                CHECK(segments[0].hooks.pattern_rows("blocks.0.attn.hook_pattern").empty());
                CHECK(segments[2].hooks.matches(site(0)));  // request filters never escape to the next pass
                CHECK(request.rows.rows_at(0) == 2 && request.rows.rows_at(2) == 37 && request.rows.rows_at(4) == 40);
                CHECK(request.rows.fused == (dev == Device::Gpu));
                if (dev == Device::Gpu && format == WeightFormat::fp16)
                    CHECK((m.half_counts() - counts).runs == 1);
                for (int i = 0; i < 3; ++i) {
                    for (int r = 0; r < 3; ++r) {
                        const int64_t at = (*segments[i].pick)[r];
                        check_close(rows(got[i], r, r + 1), rows(want[i], at, at + 1));
                    }
                    CHECK(captured[i].size() == expected[i].size());
                    for (const auto& [name, a] : expected[i]) check_close(captured[i].at(name), a);
                    for (int64_t l = 0; l < cfg.n_layers; ++l) {
                        CHECK(same_values(prefix[i].keys(l), saved[i].keys(l)));
                        CHECK(same_values(prefix[i].values(l), saved[i].values(l)));
                    }
                }
            }

            // Repair different layers and positions of three independent histories.
            // Compare a multi-row overwrite with single-row replay, then replay the tail.
            std::vector<KVCache> refs(3);
            std::vector<ActivationCache> inputs(3);
            for (int i = 0; i < 3; ++i) {
                Hooks save;
                save.add_store([&](const std::string& n) { return n == site(2 * i); }, inputs[i]);
                m.forward_cached(prompts[i], refs[i], &save);
            }
            auto repairs = [&](int64_t offset, int64_t len) {
                std::vector<Segment> segs(3);
                for (int i = 0; i < 3; ++i) {
                    Segment& s = segs[i];
                    s.layer = 2 * i;
                    s.start = refs[i].size() - 4 + offset;
                    s.len = len;
                    s.source = i;
                    s.own = rows(inputs[i].at(site(s.layer)), s.start, s.start + len);
                    if (!offset) s.own.data[0] += 0.7f;
                }
                return segs;
            };
            auto execute = [&](std::vector<Segment> segs, StateUpdate update, const Hooks* hooks = nullptr) {
                std::vector<Tensor> outputs(segs.size());
                for (size_t i = 0; i < segs.size(); ++i) segs[i].result = &outputs[i];
                Forward request{m, segs, Output::logits};
                request.use(prefix, update);
                request.shared = hooks;
                request.run();
                return outputs;
            };
            auto invalid = repairs(0, 1);
            CHECK_THROWS(execute(invalid, StateUpdate::append));
            invalid[1].source = 0;
            CHECK_THROWS(execute(invalid, StateUpdate::overwrite));
            invalid[1].start = 100;
            CHECK_THROWS(execute(invalid, StateUpdate::discard));
            Hooks fail;
            fail.add("hook_final", [](const std::string&, Tensor&) { throw std::runtime_error("late failure"); });
            CHECK_THROWS(execute(repairs(0, 1), StateUpdate::overwrite, &fail));
            if (dev == Device::Gpu)
                for (int i = 0; i < 3; ++i) {
                    KVCache copy = prefix[i];
                    CHECK_THROWS(m.forward_cached({1}, copy));
                }
            for (int offset : {0, 2}) {
                auto segs = repairs(offset, 2);
                const auto outputs = execute(segs, StateUpdate::overwrite);
                for (int i = 0; i < 3; ++i) {
                    const Segment& s = segs[i];
                    for (int r = 0; r < 2; ++r)
                        check_close(rows(outputs[i], r, r + 1),
                                    m.rerun_cached(s.layer, s.start + r, rows(s.own, r, r + 1), refs[i]));
                    for (int64_t l = 0; l < cfg.n_layers; ++l) {
                        check_close(prefix[i].keys(l), refs[i].keys(l));
                        check_close(prefix[i].values(l), refs[i].values(l));
                        if (l < s.layer) {
                            CHECK(same_values(prefix[i].keys(l), saved[i].keys(l)));
                            CHECK(same_values(prefix[i].values(l), saved[i].values(l)));
                        }
                    }
                }
                if (offset == 0) {
                    CHECK_THROWS(m.forward_cached(prompts, prefix));
                    CHECK_THROWS(execute(repairs(3, 1), StateUpdate::overwrite));
                    auto high = repairs(2, 1);
                    ++high[1].layer;
                    CHECK_THROWS(execute(high, StateUpdate::overwrite));
                }
            }
            const auto next = m.forward_cached({{2}, {3}, {4}}, prefix);
            for (int i = 0; i < 3; ++i) check_close(next[i], m.forward_cached({i + 2}, refs[i]));
        }
    }
    // Force retry after a late entry. Also stop inside a block before a join, so
    // the next recording must preserve the earlier recording's scratch inputs.
    ModelConfig bare = cfg;
    bare.norm = bare.mlp = "none";
    const TransformerModel m = random_model(bare, 42, WeightFormat::fp16);
    if (m.gpu()) {
        set_device(Device::Cpu);
        const KVBatch base = prefill(m, prompts);
        for (bool split : {false, true}) {
            KVBatch batch = base;
            std::vector<Segment> segments(3);
            std::vector<Tensor> actual(3), expected(3);
            std::vector<KVCache> refs(3);
            set_device(Device::Cpu);
            for (int i = 0; i < 3; ++i) {
                Segment& s = segments[i];
                s.len = 1;
                s.start = base[i].size() - 1;
                s.source = i;
                s.layer = 2 * i;
                s.own = Tensor({1, cfg.d_model});
                for (int64_t j = 0; j < cfg.d_model; ++j)
                    s.own.data[j] = 2e5f * std::sin(float(i + j));
                s.result = &actual[i];
                refs[i] = base[i];
                expected[i] = m.rerun_cached(s.layer, s.start, s.own, refs[i]);
            }
            set_device(Device::Gpu);
            Hooks stop;
            if (split) stop.add("blocks.1.hook_attn_out", [](const std::string&, Tensor&) {});
            Forward pass{m, segments, Output::logits};
            pass.use(batch, StateUpdate::overwrite);
            pass.shared = &stop;
            const HalfCounts counts = m.half_counts();
            pass.run();
            const HalfCounts delta = m.half_counts() - counts;
            CHECK(delta.fell_back > 0);
            CHECK(split ? delta.runs > 1 : delta.runs == 1);
            for (int i = 0; i < 3; ++i) {
                check_close(actual[i], expected[i]);
                for (int64_t l = 0; l < cfg.n_layers; ++l) {
                    check_close(batch[i].keys(l), refs[i].keys(l));
                    check_close(batch[i].values(l), refs[i].values(l));
                }
            }
        }
    }
    detail::set_gpu_attention_tiled(tiled_before);
    set_device(before);
}

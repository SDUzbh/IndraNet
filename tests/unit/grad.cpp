// Unit tests, group "grad": gradients (run_with_gradients) and attribution patching.
#include "tests.h"

// The backward pass against central finite differences of the metric, at every hook point. The
// direction mixes the computed gradient with noise, so a wrong gradient can't agree by accident.
void test_gradients(const TransformerModel& m) {
    const Tokens t = seq(7, 3);
    const int64_t pos = 5;
    for (const int64_t other : {int64_t(3), int64_t(-1)}) {  // logit difference, then log-probability
        ActivationCache grads, acts;
        const float metric = metric_gradients(m, t, pos, 7, other, grads, nullptr, &acts);
        CHECK(metric == logit_metric(m.forward(t), pos, 7, other));  // the same forward pass, bit for bit
        std::mt19937_64 rng(11);
        std::normal_distribution<float> normal(0.f, 1.f);
        for (const std::string& n : m.hook_names()) {
            CHECK(grads.contains(n));
            if (!grads.contains(n)) continue;
            const Tensor& g = grads.at(n);
            CHECK(g.shape == acts.at(n).shape);
            Tensor r(g.shape);
            for (float& v : r.data) v = normal(rng);
            const float gn = frobenius(g), rn = frobenius(r);
            Tensor v(g.shape);
            for (int64_t i = 0; i < v.numel(); ++i) v.data[i] = (gn > 0 ? g.data[i] / gn : 0.f) + 0.5f * r.data[i] / rn;
            auto f = [&](double e) {
                Hooks h;
                h.add(n, [&](const std::string&, Tensor& a) {
                    for (int64_t i = 0; i < a.numel(); ++i) a.data[i] += static_cast<float>(e) * v.data[i];
                });
                return double(logit_metric(m.forward(t, &h), pos, 7, other));
            };
            // Central differences at h and h/2, Richardson-extrapolated: error O(h^4) instead of O(h^2).
            const double h = 1e-2, fd1 = (f(h) - f(-h)) / (2 * h), fd2 = (f(h / 2) - f(-h / 2)) / h;
            const double fd = (4 * fd2 - fd1) / 3;
            const double an = dot(g.data, v.data);
            const bool ok = std::fabs(fd - an) <= 2e-3 * std::max({1.0, std::fabs(fd), std::fabs(an)});
            CHECK(ok);
            if (!ok)
                std::printf("    %s (other %lld): backward %.6g, finite differences %.6g\n", n.c_str(),
                            static_cast<long long>(other), an, fd);
        }
    }
}

void test_attribution_patching(const TransformerModel& m) {
    const HalfTolerance half_tolerance(m);  // fp16 weights: the GPU rounds its multiplies' inputs
    const Tokens clean = seq(8, 6);
    Tokens corrupt = clean;
    corrupt[3] = (corrupt[3] + 7) % m.cfg().vocab_size;
    const int64_t L = m.cfg().n_layers;
    for (const std::string site : {"resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out"}) {
        const PatchResult exact = patch_residual(m, clean, corrupt, site, 6, 1, 2);
        const PatchResult atp = attribution_patch_residual(m, clean, corrupt, site, 6, 1, 2);
        CHECK(atp.effect.shape == exact.effect.shape);
        CHECK(atp.clean_metric == exact.clean_metric);
        CHECK(atp.corrupt_metric == exact.corrupt_metric);
        for (int64_t i = 0; i < L; ++i)
            for (int64_t p = 0; p < 8; ++p) {
                const float e = atp.effect.at({i, p});
                CHECK(std::isnan(e) == std::isnan(exact.effect.at({i, p})));  // same missing sites
                if ((p < 3 || p == 7) && !std::isnan(e)) CHECK(e == 0.f);  // unchanged positions, and one after `pos`
            }
    }
    const PatchResult heads = attribution_patch_heads(m, clean, corrupt, 6, 1, 2);
    const PatchResult exact_heads = patch_heads(m, clean, corrupt, 6, 1, 2);
    CHECK(heads.effect.shape == exact_heads.effect.shape);
    for (int64_t i = 0; i < heads.effect.numel(); ++i)
        CHECK(std::isnan(heads.effect.data[i]) == std::isnan(exact_heads.effect.data[i]));
    const PatchResult same = attribution_patch_residual(m, clean, clean, "resid_pre", 6, 1, 2);
    CHECK(!same.normalized());
    for (float e : same.effect.data) CHECK(e == 0.f);
    CHECK_THROWS(attribution_patch_residual(m, clean, corrupt, "nope", 6, 1, 2));
    CHECK_THROWS(attribution_patch_heads(m, clean, Tokens(7, 0), 6, 1, 2));
    CHECK_THROWS(attribution_patch_residual(m, clean, corrupt, "resid_pre", 6, 1, 2, 0));

    // Integrated-gradient steps run in parallel; the result must not depend on the thread count.
    set_num_threads(1);
    const PatchResult one = attribution_patch_heads(m, clean, corrupt, 6, 1, -1, 5);
    set_num_threads(4);
    const PatchResult four = attribution_patch_heads(m, clean, corrupt, 6, 1, -1, 5);
    set_num_threads(0);
    for (int64_t i = 0; i < one.effect.numel(); ++i)
        CHECK(std::isnan(one.effect.data[i]) ? std::isnan(four.effect.data[i])
                                             : one.effect.data[i] == four.effect.data[i]);
}

// With no final norm and no MLP, the logits are linear in the last layer's outputs, so attribution
// patching there must equal exact patching.
void test_attribution_exact_when_linear() {
    const TransformerModel m = random_model(tiny([](ModelConfig& c) {
                                     c.mlp = "none";
                                     c.norm = "none";
                                     c.n_layers = 3;
                                 }),
                                 5);
    const Tokens clean = seq(9, 2);
    Tokens corrupt = clean;
    corrupt[2] = (corrupt[2] + 11) % 50;
    corrupt[6] = (corrupt[6] + 3) % 50;
    const PatchResult exact = patch_residual(m, clean, corrupt, "resid_post", 8, 4, 9);
    const PatchResult atp = attribution_patch_residual(m, clean, corrupt, "resid_post", 8, 4, 9);
    for (int64_t p = 0; p < 9; ++p)
        CHECK_NEAR(atp.effect.at({2, p}), exact.effect.at({2, p}),
                   1e-4 * std::max(1.f, std::fabs(exact.effect.at({2, p}))));
    const PatchResult eh = patch_heads(m, clean, corrupt, 8, 4, 9),
                      ah = attribution_patch_heads(m, clean, corrupt, 8, 4, 9);
    for (int64_t h = 0; h < 4; ++h)
        CHECK_NEAR(ah.effect.at({2, h}), eh.effect.at({2, h}), 1e-4 * std::max(1.f, std::fabs(eh.effect.at({2, h}))));
    // There the gradient is constant, so averaging it over interpolated inputs changes nothing.
    const PatchResult ig = attribution_patch_residual(m, clean, corrupt, "resid_post", 8, 4, 9, 4);
    for (int64_t p = 0; p < 9; ++p)
        CHECK_NEAR(ig.effect.at({2, p}), exact.effect.at({2, p}),
                   1e-4 * std::max(1.f, std::fabs(exact.effect.at({2, p}))));
    // Earlier layers feed attention patterns, which are nonlinear: there the estimate is only approximate.
    bool differs = false;
    for (int64_t p = 0; p < 9; ++p) differs |= std::fabs(atp.effect.at({0, p}) - exact.effect.at({0, p})) > 1e-3f;
    CHECK(differs);
}

void test_mixed_patching(const TransformerModel& m) {
    const HalfTolerance half_tolerance(m);  // fp16 weights: the GPU rounds its multiplies' inputs
    const Tokens clean = seq(8, 6);
    Tokens corrupt = clean;
    corrupt[3] = (corrupt[3] + 7) % m.cfg().vocab_size;
    const int64_t pos = 6;
    // Patch inputs end at the predictor, even when the original prompt has a suffix.
    // Check both a logit difference and a full-vocabulary log probability.
    for (int64_t other : {2, -1}) {
        const PatchResult heads = patch_heads(m, clean, corrupt, pos, 1, other);
        for (const Tokens* input : std::initializer_list<const Tokens*>{&clean, &corrupt}) {
            const float metric = input == &clean ? heads.clean_metric : heads.corrupt_metric;
            const Tokens prefix(input->begin(), input->begin() + pos + 1);
            CHECK(metric == logit_metric(m.forward(prefix, nullptr, true), 0, 1, other));
        }
    }
    for (const std::string site : {"resid_pre", "attn_out", "mlp_out"}) {
        const PatchResult atp = attribution_patch_residual(m, clean, corrupt, site, pos, 1, 2, 2);
        const PatchResult exact = patch_residual(m, clean, corrupt, site, pos, 1, 2);
        for (const int64_t verify : {int64_t(0), int64_t(3), int64_t(1000)})
            check_mixed(mixed_patch_residual(m, clean, corrupt, site, pos, 1, 2, verify, 2), atp, exact, verify,
                        pos + 1);
        // Verifying every site reproduces exact patching.
        const PatchResult all = mixed_patch_residual(m, clean, corrupt, site, pos, 1, 2, 1000, 2);
        for (int64_t i = 0; i < all.effect.numel(); ++i)
            CHECK(std::isnan(exact.effect.data[i]) ? std::isnan(all.effect.data[i])
                                                   : all.effect.data[i] == exact.effect.data[i]);
    }
    const PatchResult atp = attribution_patch_heads(m, clean, corrupt, pos, 1, -1);
    const PatchResult exact = patch_heads(m, clean, corrupt, pos, 1, -1);
    for (const int64_t verify : {int64_t(0), int64_t(2), int64_t(1000)})
        check_mixed(mixed_patch_heads(m, clean, corrupt, pos, 1, -1, verify), atp, exact, verify, -1);
    CHECK_THROWS(mixed_patch_heads(m, clean, corrupt, pos, 1, -1, -1));
}
// TransformerModel::pull_back on the CPU: several directions together = one at a time (kPullBackRows rows at once);
// with one valid position and one direction, the gradient at that position of run_with_gradients' backward pass;
// results added to what is there, and scaled.
void test_pull_back(const TransformerModel& m) {
    const int64_t d = m.cfg().d_model, L = m.cfg().n_layers, T = 12, N = 100;  // more than one group: 85 copies of 12
    const Tokens t = seq(T, 4);
    std::mt19937_64 rng(3);
    std::normal_distribution<float> normal(0.f, 1.f);
    Tensor U({N, d});
    for (float& v : U.data) v = normal(rng);
    std::vector<int64_t> layers = {0};
    if (L > 1) layers.push_back(L - 1);  // the last block's own output: the direction itself
    set_device(Device::Cpu);
    const std::vector<Tensor> zero(layers.size(), Tensor({N, d}));
    std::vector<Tensor> all = zero;
    m.pull_back(t, U, 3, T - 1, layers, all, {});
    if (L > 1) check_close(all[1], U);
    for (const int64_t n : {int64_t(0), int64_t(84), int64_t(85), N - 1}) {
        Tensor u({1, d}, std::vector<float>(U.ptr() + n * d, U.ptr() + (n + 1) * d));
        std::vector<Tensor> one(layers.size(), Tensor({1, d}));
        m.pull_back(t, u, 3, T - 1, layers, one, {});
        for (size_t i = 0; i < layers.size(); ++i)
            check_close(Tensor({1, d}, std::vector<float>(all[i].ptr() + n * d, all[i].ptr() + (n + 1) * d)), one[i]);
    }
    std::vector<Tensor> more = all;
    m.pull_back(t, U, 3, T - 1, layers, more, {.scale = 0.5f});
    for (size_t i = 0; i < layers.size(); ++i) check_close(more[i], scale(all[i], 1.5f));
    // Positions from `last` on change nothing.
    Tokens other = t;
    other.back() = (other.back() + 1) % m.cfg().vocab_size;
    std::vector<Tensor> same = zero;
    m.pull_back(other, U, 3, T - 1, layers, same, {});
    for (size_t i = 0; i < layers.size(); ++i) CHECK(same_values(same[i], all[i]));
    std::vector<Tensor> bad = zero;
    CHECK_THROWS(m.pull_back(t, U, 3, T + 1, layers, bad, {}));
    CHECK_THROWS(m.pull_back(t, U, 3, 3, layers, bad, {}));
    CHECK_THROWS(m.pull_back(t, Tensor({N, d + 1}), 3, 5, layers, bad, {}));
    CHECK_THROWS(m.pull_back(t, U, 3, 5, {L}, bad, {}));
    set_device(Device::Both);
}

// The Jacobian lens: fitting, the file, checkpoints, merging, tokens' vectors, applying.
void test_jacobian_lens(const TransformerModel& m) {
    const int64_t d = m.cfg().d_model, L = m.cfg().n_layers, V = m.cfg().vocab_size;
    if (L < 2) return;
    const std::string path = std::format("/tmp/tfi_unit_jlens_{}.safetensors", ::getpid()), ck = path + ".ck";
    std::remove(ck.c_str());
    std::vector<Tokens> prompts = {seq(12, 1), seq(4, 2), seq(9, 3), seq(12, 5)};  // the second is too short
    JacobianLensOptions o;
    o.skip_first = 3;
    o.max_len = 10;
    const JacobianLens lens = fit_jacobian_lens(m, prompts, o);
    CHECK(lens.n_prompts == 3 && std::ssize(lens.layers) == L - 1 && lens.d_model() == d);
    auto equal = [&](const JacobianLens& a, const JacobianLens& b, double tol) {
        CHECK(a.layers == b.layers && a.n_prompts == b.n_prompts && a.n_layers == b.n_layers);
        for (size_t i = 0; i < std::min(a.J.size(), b.J.size()); ++i) {
            const Tensor x = a.J[i].to_tensor(), y = b.J[i].to_tensor();
            CHECK(max_abs_diff(x, y) <= tol * std::max(1.f, max_abs(y)));
        }
    };
    // The file: every bit in float32; rounded in fp16.
    lens.save(path, true);
    equal(JacobianLens::load(path), lens, 0);
    lens.save(path);
    const JacobianLens half = JacobianLens::load(path);
    CHECK(half.J[0].is_fp16());
    equal(half, lens, 5e-4);
    half.save(path, true);  // fp16 values kept in float32
    equal(JacobianLens::load(path), half, 0);
    // A checkpoint: stopped after two prompts and resumed = all at once; not with other prompts or options.
    JacobianLensOptions c = o;
    c.checkpoint = ck;
    c.checkpoint_seconds = 0;
    struct Stop {};
    c.progress = [](int64_t done, int64_t) {
        if (done == 2) throw Stop{};
    };
    bool stopped = false;
    try {
        fit_jacobian_lens(m, prompts, c);
    } catch (const Stop&) { stopped = true; }
    CHECK(stopped);
    int64_t calls = 0;
    c.progress = [&](int64_t, int64_t) { ++calls; };
    equal(fit_jacobian_lens(m, prompts, c), lens, 0);
    CHECK(calls == 2);
    std::vector<Tokens> others = prompts;
    others[0][0] = (others[0][0] + 1) % V;
    CHECK_THROWS(fit_jacobian_lens(m, others, c));
    JacobianLensOptions c2 = c;
    c2.skip_first = 2;
    CHECK_THROWS(fit_jacobian_lens(m, prompts, c2));
    CHECK_THROWS(fit_jacobian_lens(random_model(m.cfg(), 999), prompts, c));
    std::remove(ck.c_str());
    // Merged from parts = all at once.
    equal(JacobianLens::merge({fit_jacobian_lens(m, {prompts[0], prompts[1]}, o),
                               fit_jacobian_lens(m, {prompts[2], prompts[3]}, o)}),
          lens, 1e-5);
    // Tokens' vectors: rows of W_U J, without the lens and from it.
    const Tensor vec = jacobian_token_vectors(m, prompts, {7, 3}, o);
    CHECK(vec.shape == (Shape{L - 1, 2, d}));
    for (int64_t l = 0; l < L - 1; ++l) {
        const Tensor want = lens.token_vector(m, l, 3);
        const Tensor got({d}, std::vector<float>(vec.ptr() + (2 * l + 1) * d, vec.ptr() + (2 * l + 2) * d));
        CHECK(max_abs_diff(got, want) <= tol_for(m, 1e-4) * std::max(1.f, max_abs(want)));
    }
    // Applying: the last stage is the model's output; each other one decodes J h; with J = the identity, the
    // logit lens at the same hook point.
    const Tokens t = prompts[0];
    const auto entries = jacobian_lens(m, lens, t, 6, 5, 3);
    CHECK(std::ssize(entries) == L && entries.back().stage == std::format("L{}", L - 1));
    ActivationCache cache;
    m.run_with_cache(t, cache, [](const std::string& n) { return n.ends_with("hook_resid_post"); });
    const Tensor& h = cache.at("blocks.0.hook_resid_post");
    const Tensor row({1, d}, std::vector<float>(h.ptr() + 6 * d, h.ptr() + 7 * d));
    const Tensor logits = m.logits_from_final(m.final_norm(lens.transport(0, row)));
    CHECK(entries[0].top_tokens == topk(std::span<const float>(logits.ptr(), static_cast<size_t>(V)), 3));
    CHECK(std::fabs(std::log(entries[0].target_prob) - log_softmax_at(logits.row_view(0), 5)) < 1e-3);
    JacobianLens id = lens;
    Tensor I({d, d});
    for (int64_t i = 0; i < d; ++i) I.data[i * d + i] = 1.f;
    for (Weight& J : id.J) J = Weight(I);
    const auto plain = logit_lens(m, t, 6, 5, 3);
    const auto same = jacobian_lens(m, id, t, 6, 5, 3);
    for (const LensEntry& e : same)
        for (const LensEntry& p : plain)
            if (p.stage == e.stage + (m.layer_cfg(std::stoll(e.stage.substr(1))).has_mlp() ? ".mlp" : ".attn")) {
                CHECK(p.top_tokens == e.top_tokens);
                CHECK_NEAR(p.target_prob, e.target_prob, 1e-5);
            }
    // A prompt whose Jacobian isn't finite (a token's embedding is NaN) is left out, and counted; as if it weren't
    // there. Not when the token is the last one, which no valid position sees.
    {
        std::map<std::string, Tensor> w;
        for (const auto& [name, weight] : m.weights()) w[name] = weight.to_tensor();
        const int64_t tk = 11;
        for (int64_t j = 0; j < d; ++j) w.at("embed.weight").data[tk * d + j] = std::numeric_limits<float>::quiet_NaN();
        const TransformerModel bad(m.cfg(), w, m.weight_format());
        std::vector<Tokens> clean = prompts;
        for (Tokens& t : clean)
            for (int64_t& x : t) x = x == tk ? tk + 1 : x;
        std::vector<Tokens> with_nan = clean, with_last = clean;
        with_nan.insert(with_nan.begin() + 1, Tokens(clean[0].size(), tk));
        with_last[2].back() = tk;  // 9 tokens: not cut
        JacobianLensReport r;
        JacobianLensOptions n = o;
        n.report = &r;
        const JacobianLens want = fit_jacobian_lens(bad, clean, n);
        CHECK(r.non_finite == 0 && r.too_short == 1);
        equal(fit_jacobian_lens(bad, with_nan, n), want, 0);
        CHECK(r.non_finite == 1 && r.too_short == 1);
        equal(fit_jacobian_lens(bad, with_last, n), want, 0);
        CHECK(r.non_finite == 0);
        // The count survives a checkpoint.
        JacobianLensOptions c3 = n;
        c3.checkpoint = ck;
        c3.checkpoint_seconds = 0;
        c3.progress = [](int64_t done, int64_t) {
            if (done == 3) throw Stop{};
        };
        try {
            fit_jacobian_lens(bad, with_nan, c3);
        } catch (const Stop&) {}
        c3.progress = nullptr;
        equal(fit_jacobian_lens(bad, with_nan, c3), want, 0);
        CHECK(r.non_finite == 1 && r.too_short == 1);
        std::remove(ck.c_str());
        CHECK_THROWS(fit_jacobian_lens(bad, {with_nan[1], seq(4, 2)}, n));
        CHECK(r.non_finite == 1 && r.too_short == 1);
    }
    // A value beyond fp16's range keeps its matrix in float32, and says so; a file with a NaN is refused.
    JacobianLens large = lens;
    Tensor big = lens.J[0].to_tensor();
    big.data[1] = 1e6f;
    large.J[0] = Weight(big);
    CHECK(large.save(path) == (std::vector<int64_t>{0}) && lens.save(path).empty());
    large.save(path);
    CHECK(same_values(JacobianLens::load(path).J[0].to_tensor(), big));
    big.data[1] = std::numeric_limits<float>::quiet_NaN();
    save_safetensors(path, {{"J.0", "F32", {d, d}, big.ptr()}}, {{"format", "indranet-jlens"}});
    CHECK_THROWS(JacobianLens::load(path));
    // Refused: no valid position, layers that don't exist, another model's lens, not a lens file.
    CHECK_THROWS(fit_jacobian_lens(m, {seq(4, 2)}, o));
    o.layers = {L - 1};
    CHECK_THROWS(fit_jacobian_lens(m, prompts, o));
    JacobianLens wrong = lens;
    wrong.n_layers = L + 1;
    CHECK_THROWS(jacobian_lens(m, wrong, t, 6));
    CHECK_THROWS(jacobian_lens(m, lens, t, std::ssize(t)));
    CHECK_THROWS(lens.at(L));
    save_safetensors(path, {{"J.0", "F32", {d, d}, I.ptr()}}, {{"format", "other"}});
    CHECK_THROWS(JacobianLens::load(path));
    std::remove(path.c_str());
}

// save_safetensors: what load_safetensors reads back, metadata with characters JSON escapes, and nothing left behind
// when the file can't be written.
void test_save_safetensors() {
    const std::string path = std::format("/tmp/tfi_unit_save_{}.safetensors", ::getpid());
    const Tensor a({2, 3}, {1.f, -2.f, 3.5f, 0.f, 1e-30f, -1e30f});
    const std::vector<uint16_t> h = {0x3C00, 0xC000};  // 1, -2
    const std::map<std::string, std::string> meta = {{"k", "a \"quoted\" \\ line\nbreak"}, {"empty", ""}};
    save_safetensors(path, {{"a", "F32", a.shape, a.ptr()}, {"h", "F16", {2}, h.data()}, {"none", "F32", {0}, nullptr}},
                     meta);
    const SafeTensors f = load_safetensors(path);
    CHECK(f.metadata == meta);
    CHECK(same_values(f.tensors.at("a"), a));
    CHECK(f.tensors.at("h").data == (std::vector<float>{1.f, -2.f}));
    CHECK(f.tensors.at("none").numel() == 0);
    CHECK_THROWS(save_safetensors(path, {{"x", "I8", {1}, h.data()}}, {}));
    CHECK(load_safetensors(path).tensors.size() == 3);  // the failed write left the file as it was
    CHECK_THROWS(save_safetensors("/nonexistent/folder/x.safetensors", {}, {}));
    std::remove(path.c_str());
}

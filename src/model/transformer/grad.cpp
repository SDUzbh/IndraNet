// Backward pass: gradients of a scalar function of the logits with respect to every hook point.
//
// The forward pass is TransformerModel::run_with_cache, so activations are exactly forward()'s. The backward
// pass reads them from the cache and recomputes the few intermediates that are not hook points
// (pre-norm values and pre-softcap scores). Only activation gradients are
// computed, no weight gradients, so it costs about as much as one forward pass.
#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

#include "model/transformer/execution.h"
#include "model/transformer/impl.h"
#include "model/transformer/ops.h"
#include "model/transformer/placement.h"
#include "support/parallel.h"
#include "support/vmath.h"
#include "tfi/transformer.h"

namespace tfi {

using detail::apply_rope_;
using detail::layer_prefix;
using detail::merge_heads;

namespace {

// dL/dx for y = x W^T (+ b), W (out, in): dy (..., out) -> (..., in).
Tensor linear_backward(const Tensor& dy, const Weight& W) {
    const int64_t out = W.shape[0], in = W.shape[1];
    Shape s = dy.shape;
    s.back() = in;
    Tensor dx = matmul(dy.reshape({-1, out}), W);
    return std::move(dx).reshape(s);
}

}  // namespace

namespace detail {

Tensor norm_backward(const TransformerModel& m, const std::string& prefix, const ModelConfig& c, const Tensor& x,
                     const Tensor& dy) {
    if (!c.has_norm()) return dy;
    const Tensor& w = m.weight(prefix + ".weight").f32();
    const int64_t d = x.size(-1), n = x.numel() / d;
    const float eps = static_cast<float>(c.norm_eps);
    Tensor dx(x.shape);
    std::vector<float> g(d);
    for (int64_t r = 0; r < n; ++r) {
        const float* xi = x.ptr() + r * d;
        const float* dyi = dy.ptr() + r * d;
        float* dxi = dx.ptr() + r * d;
        for (int64_t j = 0; j < d; ++j) g[j] = dyi[j] * w.data[j];
        if (c.layernorm()) {
            // y = xhat * w + b, xhat = (x - mean) * inv:  dx = inv * (g - mean(g) - xhat * mean(g * xhat))
            double mean = 0, var = 0;
            for (int64_t j = 0; j < d; ++j) mean += xi[j];
            mean /= d;
            for (int64_t j = 0; j < d; ++j) var += (xi[j] - mean) * (xi[j] - mean);
            var /= d;
            const float inv = 1.0f / std::sqrt(static_cast<float>(var) + eps);
            double gm = 0, gx = 0;
            for (int64_t j = 0; j < d; ++j) {
                const double xhat = (xi[j] - mean) * inv;
                gm += g[j];
                gx += g[j] * xhat;
            }
            gm /= d;
            gx /= d;
            for (int64_t j = 0; j < d; ++j) {
                const double xhat = (xi[j] - mean) * inv;
                dxi[j] = static_cast<float>(inv * (g[j] - gm - xhat * gx));
            }
        } else {  // rmsnorm: y = x * inv * w, inv = (mean(x^2) + eps)^-1/2:  dx = inv * g - x * inv^3 * mean(g * x)
            double ms = 0, gx = 0;
            for (int64_t j = 0; j < d; ++j) {
                ms += double(xi[j]) * xi[j];
                gx += double(g[j]) * xi[j];
            }
            const double inv = 1.0 / std::sqrt(static_cast<double>(static_cast<float>(ms / d) + eps));
            gx /= d;
            for (int64_t j = 0; j < d; ++j) dxi[j] = static_cast<float>(inv * g[j] - xi[j] * inv * inv * inv * gx);
        }
    }
    return dx;
}

// Add a (T, D) block into head g of an (Hg, T, D) tensor.
static void add_from(Tensor& dst, int64_t g, const Tensor& src) {
    float* d = dst.ptr() + g * src.numel();
    for (int64_t i = 0; i < src.numel(); ++i) d[i] += src.data[i];
}

AttentionGrads attention_backward(const TransformerModel& m, int64_t layer, const Tensor& dz, const Tensor& q,
                                  const Tensor& k, const Tensor& v, const Tensor& P, const Tensor* q0,
                                  const Tensor* k0) {
    const ModelConfig& c = m.layer_cfg(layer);
    const std::string p = layer_prefix(layer) + "attn.";
    const int64_t H = c.n_heads, Hkv = c.kv_heads(), D = c.head_dim(), rep = H / Hkv, T = q.shape[1];
    const float scale = static_cast<float>(c.attn_scale ? *c.attn_scale : 1.0 / std::sqrt(double(D)));
    Tensor dq({H, T, D}), dk({Hkv, T, D}), dv({Hkv, T, D}), dP({H, T, T});
    for (int64_t h = 0; h < H; ++h) {
        const int64_t g = h / rep;
        Tensor dzh({T, D});
        for (int64_t t = 0; t < T; ++t)
            std::copy(dz.ptr() + t * H * D + h * D, dz.ptr() + t * H * D + (h + 1) * D, dzh.ptr() + t * D);
        Tensor qh({T, D}, std::vector<float>(q.data.begin() + h * T * D, q.data.begin() + (h + 1) * T * D));
        Tensor kh({T, D}, std::vector<float>(k.data.begin() + g * T * D, k.data.begin() + (g + 1) * T * D));
        Tensor vh({T, D}, std::vector<float>(v.data.begin() + g * T * D, v.data.begin() + (g + 1) * T * D));
        Tensor Ph({T, T}, std::vector<float>(P.data.begin() + h * T * T, P.data.begin() + (h + 1) * T * T));

        Tensor dPh = matmul(dzh, vh, /*transpose_b=*/true);  // dz_h v^T
        std::ranges::copy(dPh.data, dP.ptr() + h * T * T);
        add_from(dv, g, matmul(transpose2d(Ph), dzh));  // P^T dz_h

        // Softmax backward, then the softcap's tanh and the scale. Masked entries have P = 0.
        Tensor dS({T, T});
        Tensor raw;  // q k^T, needed only for the softcap derivative
        if (c.attn_logit_softcap) raw = matmul(qh, kh, true);
        for (int64_t i = 0; i < T; ++i) {
            const float* pr = Ph.ptr() + i * T;
            const float* dpr = dPh.ptr() + i * T;
            double s = 0;
            for (int64_t j = 0; j < T; ++j) s += double(pr[j]) * dpr[j];
            for (int64_t j = 0; j < T; ++j) {
                float ds = pr[j] * static_cast<float>(dpr[j] - s);
                if (c.attn_logit_softcap && pr[j] != 0.f) {
                    const float cap = static_cast<float>(*c.attn_logit_softcap);
                    const float th = vm::tanh(raw.data[i * T + j] * scale / cap);
                    ds *= 1.f - th * th;
                }
                dS.data[i * T + j] = ds * scale;
            }
        }
        Tensor dqh = matmul(dS, kh);               // dS k
        Tensor dkh = matmul(transpose2d(dS), qh);  // dS^T q
        std::ranges::copy(dqh.data, dq.ptr() + h * T * D);
        add_from(dk, g, dkh);
    }
    AttentionGrads r;
    r.pattern = std::move(dP);
    r.q = dq;
    r.k = dk;
    r.v = dv;
    if (c.rope()) {
        apply_rope_(dq, c, /*inverse=*/true);
        apply_rope_(dk, c, /*inverse=*/true);
    }
    if (c.qk_norm) {
        if (!q0 || !k0) throw std::logic_error("attention_backward: qk_norm needs the projections before the norm");
        ModelConfig qc = c;
        if (!qc.has_norm()) qc.norm = "rmsnorm";
        dq = norm_backward(m, p + "q_norm", qc, *q0, dq);
        dk = norm_backward(m, p + "k_norm", qc, *k0, dk);
    }
    r.q_proj = merge_heads(dq);
    r.k_proj = merge_heads(dk);
    r.v_proj = merge_heads(dv);
    return r;
}

}  // namespace detail

using detail::norm_backward;

namespace {

struct Backward {
    const TransformerModel& m;
    const ActivationCache& a;
    ActivationCache& grads;
    const NameFilter& filter;
    // Gradients of this many functions of the same forward pass at once, their rows stacked (copies * T, width):
    // the linear layers then multiply larger matrices. (pull_back; hook points inside attention are not reported.)
    int64_t copies = 1;

    const Tensor& act(const std::string& name) const { return a.at(name); }
    void report(const std::string& name, const Tensor& g) const {
        if (!filter || filter(name)) grads[name] = g;
    }
    // A (T, width) value of the forward pass against the stacked gradients: each function's rows read the same.
    Tensor stacked(Tensor t) const {
        if (copies == 1) return t;
        Tensor out({copies * t.shape[0], t.shape[1]});
        for (int64_t c = 0; c < copies; ++c) std::ranges::copy(t.data, out.ptr() + c * t.numel());
        return out;
    }
    Tensor norm_bwd(const std::string& prefix, const ModelConfig& c, const Tensor& x, const Tensor& dy) const {
        if (!c.has_norm()) return dy;
        return copies == 1 ? norm_backward(m, prefix, c, x, dy) : norm_backward(m, prefix, c, stacked(x), dy);
    }

    // dL/d(attention input) from dL/d(attention output before any sandwich norm), (T, d_model).
    Tensor attention(int64_t layer, const Tensor& dout) const {
        const ModelConfig& c = m.layer_cfg(layer);
        const std::string p = layer_prefix(layer) + "attn.";
        const Tensor& q = act(p + "hook_q");  // (H, T, D)
        const int64_t H = c.n_heads, Hkv = c.kv_heads(), D = c.head_dim(), T = q.shape[1];

        Tensor dz = linear_backward(dout, m.weight(p + "o_proj.weight"));  // (T, H*D)
        if (copies == 1) report(p + "hook_z", dz.reshape({T, H, D}));
        Tensor q0, k0;  // the projections before qk_norm
        const Tensor& x = act(layer_prefix(layer) + "hook_attn_in");
        if (c.qk_norm) {
            q0 = detail::split_heads(linear(x, m.weight(p + "q_proj.weight"), m.weight_or_null(p + "q_proj.bias")), H,
                                     D);
            k0 = detail::split_heads(linear(x, m.weight(p + "k_proj.weight"), m.weight_or_null(p + "k_proj.bias")), Hkv,
                                     D);
        }
        const Tensor &k = act(p + "hook_k"), &v = act(p + "hook_v"), &P = act(p + "hook_pattern");
        detail::AttentionGrads g;
        if (copies == 1) {
            g = detail::attention_backward(m, layer, dz, q, k, v, P, &q0, &k0);
            report(p + "hook_pattern", g.pattern);
            report(p + "hook_q", g.q);
            report(p + "hook_k", g.k);
            report(p + "hook_v", g.v);
        } else {
            g.q_proj = Tensor({copies * T, H * D});
            g.k_proj = Tensor({copies * T, Hkv * D});
            g.v_proj = Tensor({copies * T, Hkv * D});
            detail::parallel_for(copies, [&](int64_t i) {
                const float* src = dz.ptr() + i * T * H * D;
                const Tensor dzi({T, H * D}, std::vector<float>(src, src + T * H * D));
                const detail::AttentionGrads gi = detail::attention_backward(m, layer, dzi, q, k, v, P, &q0, &k0);
                std::ranges::copy(gi.q_proj.data, g.q_proj.ptr() + i * T * H * D);
                std::ranges::copy(gi.k_proj.data, g.k_proj.ptr() + i * T * Hkv * D);
                std::ranges::copy(gi.v_proj.data, g.v_proj.ptr() + i * T * Hkv * D);
            });
        }
        Tensor dx = linear_backward(g.q_proj, m.weight(p + "q_proj.weight"));
        add_(dx, linear_backward(g.k_proj, m.weight(p + "k_proj.weight")));
        add_(dx, linear_backward(g.v_proj, m.weight(p + "v_proj.weight")));
        return dx;
    }

    // dL/d(MLP input) from dL/d(MLP output before any sandwich norm).
    Tensor mlp(int64_t layer, const Tensor& dout) const {
        const ModelConfig& c = m.layer_cfg(layer);
        const std::string p = layer_prefix(layer) + "mlp.";
        const std::string fn = c.mlp_activation();
        Tensor dpost = linear_backward(dout, m.weight(p + "down.weight"));
        report(p + "hook_post", dpost);
        const Tensor& pre = act(p + "hook_pre");
        Tensor dact = pre;
        detail::activation_grad_(dact, fn);
        dact = stacked(std::move(dact));
        if (c.plain_mlp()) {
            Tensor dpre = mul(dpost, dact);
            report(p + "hook_pre", dpre);
            return linear_backward(dpre, m.weight(p + "up.weight"));
        }
        // post = act(gate(x)) * up(x)
        const Tensor& up = act(p + "hook_up");
        Tensor activated = pre;
        detail::activate_(activated, fn);
        activated = stacked(std::move(activated));
        Tensor dpre = mul(mul(dpost, stacked(up)), dact);
        report(p + "hook_pre", dpre);
        Tensor dx = linear_backward(dpre, m.weight(p + "gate.weight"));
        Tensor dup = mul(dpost, activated);
        report(p + "hook_up", dup);
        add_(dx, linear_backward(dup, m.weight(p + "up.weight")));
        return dx;
    }

    // Sandwich norms sit after each sublayer: map dL/d(normed output) back to the raw output.
    Tensor sandwich_attn(int64_t layer, const Tensor& g) const {
        const ModelConfig& c = m.layer_cfg(layer);
        if (!c.sandwich_norm()) return g;
        const std::string p = layer_prefix(layer) + "attn.";
        const Tensor& z = act(p + "hook_z");
        const int64_t T = z.shape[0];
        const Tensor raw =
            linear(z.reshape({T, -1}), m.weight(p + "o_proj.weight"), m.weight_or_null(p + "o_proj.bias"));
        return norm_bwd(layer_prefix(layer) + "ln1_post", c, raw, g);
    }
    Tensor sandwich_mlp(int64_t layer, const Tensor& g) const {
        const ModelConfig& c = m.layer_cfg(layer);
        if (!c.sandwich_norm()) return g;
        const std::string p = layer_prefix(layer) + "mlp.";
        const Tensor raw = linear(act(p + "hook_post"), m.weight(p + "down.weight"), m.weight_or_null(p + "down.bias"));
        return norm_bwd(layer_prefix(layer) + "ln2_post", c, raw, g);
    }

    // dL/d(hook_resid_pre) from dL/d(hook_resid_post), mirroring TransformerModel::block.
    Tensor block(int64_t layer, const Tensor& g_post) const {
        const ModelConfig& c = m.layer_cfg(layer);
        const std::string p = layer_prefix(layer);
        const bool post = c.post_norm();
        const Tensor& x = act(p + "hook_resid_pre");
        report(p + "hook_resid_post", g_post);

        auto mlp_branch = [&](const Tensor& g_out) {  // dL/d(hook_mlp_in) from dL/d(hook_mlp_out)
            report(p + "hook_mlp_out", g_out);
            Tensor d_in = mlp(layer, sandwich_mlp(layer, g_out));
            report(p + "hook_mlp_in", d_in);
            return d_in;
        };
        auto attn_branch = [&](const Tensor& g_out) {  // dL/d(hook_attn_in) from dL/d(hook_attn_out)
            report(p + "hook_attn_out", g_out);
            Tensor d_in = attention(layer, sandwich_attn(layer, g_out));
            report(p + "hook_attn_in", d_in);
            return d_in;
        };

        if (c.parallel_residual) {  // mid = x + attn(ln1 x); out = mid + mlp(ln2 x)
            Tensor g_x = g_post;    // copy: g_mid is g_post, and g_x accumulates every path
            if (c.has_mlp()) add_(g_x, norm_bwd(p + "ln2", c, x, mlp_branch(g_post)));
            report(p + "hook_resid_mid", g_post);
            const Tensor d_attn_in = attn_branch(g_post);
            add_(g_x, post ? d_attn_in : norm_bwd(p + "ln1", c, x, d_attn_in));
            report(p + "hook_resid_pre", g_x);
            return g_x;
        }

        const Tensor& mid = act(p + "hook_resid_mid");
        Tensor g_mid = g_post;
        if (c.has_mlp()) {
            Tensor g_raw = g_post;  // gradient of mid + mlp_out
            if (post) g_raw = norm_bwd(p + "ln2", c, add(mid, act(p + "hook_mlp_out")), g_post);
            const Tensor d_mlp_in = mlp_branch(g_raw);
            g_mid = g_raw;
            add_(g_mid, post ? d_mlp_in : norm_bwd(p + "ln2", c, mid, d_mlp_in));
        }
        report(p + "hook_resid_mid", g_mid);
        Tensor g_x = g_mid;  // gradient of x + attn_out
        if (post) g_x = norm_bwd(p + "ln1", c, add(x, act(p + "hook_attn_out")), g_mid);
        const Tensor d_attn_in = attn_branch(g_x);
        add_(g_x, post ? d_attn_in : norm_bwd(p + "ln1", c, x, d_attn_in));
        report(p + "hook_resid_pre", g_x);
        return g_x;
    }
};

}  // namespace

Tensor TransformerModel::run_with_gradients(const Tokens& tokens,
                                            const std::function<Tensor(const Tensor& logits)>& dlogits_fn,
                                            ActivationCache& grads, NameFilter filter, ActivationCache* acts,
                                            const Hooks* hooks) const {
    return detail::gradient_pass(*this, tokens, dlogits_fn, grads, filter, acts, hooks, false);
}

Tensor detail::gradient_pass(const TransformerModel& m, const Tokens& tokens,
                             const std::function<Tensor(const Tensor&)>& dlogits_fn, ActivationCache& grads,
                             const NameFilter& filter, ActivationCache* acts, const Hooks* hooks, bool last_only) {
    if (Tensor logits; gradients_on_gpu(m, tokens, dlogits_fn, grads, filter, acts, hooks, logits, last_only))
        return logits;
    ActivationCache cache;
    Tensor logits = m.run_with_cache(tokens, cache, nullptr, hooks, last_only);
    Tensor dl = dlogits_fn(logits);
    const ModelConfig& cfg = m.cfg();
    final_softcap_grad_(cfg, logits, dl);
    grads.clear();
    const Backward bw{m, cache, grads, filter};
    Tensor g = matmul(dl, m.unembed());
    if (last_only && tokens.size() > 1) {
        // Only the last predictor seeds the backward pass. Earlier residuals can still
        // receive gradients through attention, so keep their rows in the block program.
        Tensor all({std::ssize(tokens), cfg.d_model}, 0.f);
        std::copy_n(g.ptr(), cfg.d_model, all.ptr() + (tokens.size() - 1) * cfg.d_model);
        g = std::move(all);
    }
    bw.report("hook_final", g);
    const int64_t L = cfg.n_layers;
    if (!cfg.post_norm())
        g = norm_backward(m, "ln_final", cfg, cache.at(layer_prefix(L - 1) + "hook_resid_post"), g);
    for (int64_t i = L - 1; i >= 0; --i) g = bw.block(i, g);
    bw.report("hook_embed", g);
    if (cfg.embedding_positional()) bw.report("hook_pos_embed", g);
    if (acts) *acts = std::move(cache);
    return logits;
}

void TransformerModel::pull_back(const Tokens& sequence, const Tensor& U, int64_t first, int64_t last,
                      const std::vector<int64_t>& layers, std::vector<Tensor>& into,
                      const detail::PullBackOptions& opt) const {
    const int64_t d = cfg_.d_model, N = U.dim() == 2 ? U.shape[0] : 0, L = cfg_.n_layers;
    if (U.dim() != 2 || U.shape[1] != d)
        throw std::invalid_argument("pull_back: directions must be (N, d_model), got " + shape_str(U.shape));
    if (first < 0 || last > std::ssize(sequence) || first >= last)
        throw std::invalid_argument(std::format("pull_back: positions [{}, {}) of {}", first, last, sequence.size()));
    if (into.size() != layers.size()) throw std::invalid_argument("pull_back: one result per layer");
    for (size_t i = 0; i < layers.size(); ++i) {
        if (layers[i] < 0 || layers[i] >= L) throw std::out_of_range("pull_back: layer out of range");
        if (into[i].shape != Shape{N, d}) throw std::invalid_argument("pull_back: results must be (N, d_model)");
    }
    if (N == 0 || layers.empty()) return;
    const Tokens tokens(sequence.begin(), sequence.begin() + last);  // causal: later positions change nothing
    const int64_t T = last;
    const int64_t bottom = *std::ranges::min_element(layers);  // blocks above it are all the backward pass crosses
    const float scale = opt.scale / static_cast<float>(last - first);
    if (detail::pull_back_on_gpu(*this, tokens, U, first, last, layers, scale, into, opt)) return;

    ActivationCache cache;
    run_with_cache(tokens, cache, [&](const std::string& name) {
        return name.starts_with("blocks.") && std::stoll(name.substr(7)) > bottom;
    });
    ActivationCache grads;
    const NameFilter none = [](const std::string&) { return false; };
    const int64_t per = std::max<int64_t>(1, detail::kPullBackRows / T);
    for (int64_t n0 = 0; n0 < N; n0 += per) {
        const int64_t C = std::min(per, N - n0);
        Tensor g({C * T, d});
        for (int64_t c = 0; c < C; ++c)
            for (int64_t t = first; t < last; ++t)
                std::copy_n(U.ptr() + (n0 + c) * d, d, g.ptr() + (c * T + t) * d);
        const Backward bw{*this, cache, grads, none, C};
        for (int64_t l = L - 1; l >= bottom; --l) {  // g: the gradient at block l's output
            for (size_t i = 0; i < layers.size(); ++i) {
                if (layers[i] != l) continue;
                for (int64_t c = 0; c < C; ++c) {
                    float* row = into[i].ptr() + (n0 + c) * d;
                    for (int64_t t = first; t < last; ++t) {
                        const float* src = g.ptr() + (c * T + t) * d;
                        for (int64_t j = 0; j < d; ++j) row[j] += scale * src[j];
                    }
                }
            }
            if (l > bottom) g = bw.block(l, g);
        }
    }
}

}  // namespace tfi

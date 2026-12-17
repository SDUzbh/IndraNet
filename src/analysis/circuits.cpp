#include "tfi/analysis.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <random>
#include <span>
#include <stdexcept>

#include "analysis/common.h"
#include "analysis/testing.h"
#include "backend/backend.h"
#include "backend/chunks.h"
#include "core/gemm.h"
#include "model/transformer/jobs.h"
#include "support/half.h"
#include "support/parallel.h"
#include "support/settings.h"

namespace tfi {

using detail::head_label;
using detail::kNaN;
using detail::lp;
using detail::parallel_for;

namespace {

// tr(A) for a square matrix.
float trace(const Tensor& A) {
    double s = 0;
    for (int64_t i = 0; i < A.shape[0]; ++i) s += A.data[i * A.shape[1] + i];
    return static_cast<float>(s);
}

// || L^T C R ||_F for L, R of shape (r, d) and C (r, r), computed through r x r Gram matrices:
// tr(C^T (L L^T) C (R R^T)).
float frob_lcr(const Tensor& GL, const Tensor& C, const Tensor& GR) {
    const Tensor M = matmul(matmul(transpose2d(C), GL), matmul(C, GR));
    return std::sqrt(std::max(0.f, trace(M)));
}

// Composition of writer (L0 index i) into reader j, given each head's weights and Gram matrices.
struct HeadCache {
    HeadWeights w;
    Tensor GQ, GK, GV, GOt;  // W_Q W_Q^T, W_K W_K^T, W_V W_V^T, W_O^T W_O, all (r, r)
    float qk_norm, ov_norm;  // ||W_Q^T W_K||_F, ||W_O W_V||_F
};

HeadCache cache_head(HeadWeights w) {
    HeadCache c;
    c.GQ = matmul(w.W_Q, w.W_Q, true);
    c.GK = matmul(w.W_K, w.W_K, true);
    c.GV = matmul(w.W_V, w.W_V, true);
    c.GOt = matmul(transpose2d(w.W_O), w.W_O);
    c.qk_norm = std::sqrt(std::max(0.f, trace(matmul(c.GQ, c.GK))));
    c.ov_norm = std::sqrt(std::max(0.f, trace(matmul(c.GOt, c.GV))));
    c.w = std::move(w);
    return c;
}

struct CompScores {
    float q, k, v;
};

CompScores compose(const HeadCache& writer, const HeadCache& reader) {
    // Q: W_QK^T W_OV = W_K^T (W_Q W_O) W_V;  K: W_QK W_OV = W_Q^T (W_K W_O) W_V;
    // V: W_OV' W_OV = W_O' (W_V' W_O) W_V, with W_O' = (W_O'^T)^T.
    const Tensor Cq = matmul(reader.w.W_Q, writer.w.W_O);
    const Tensor Ck = matmul(reader.w.W_K, writer.w.W_O);
    const Tensor Cv = matmul(reader.w.W_V, writer.w.W_O);
    const float denom_qk = reader.qk_norm * writer.ov_norm, denom_ov = reader.ov_norm * writer.ov_norm;
    return {frob_lcr(reader.GK, Cq, writer.GV) / denom_qk, frob_lcr(reader.GQ, Ck, writer.GV) / denom_qk,
            frob_lcr(reader.GOt, Cv, writer.GV) / denom_ov};
}

}  // namespace

// --- weight-based circuits -------------------------------------------------------------------

HeadWeights head_weights(const TransformerModel& m, int64_t layer, int64_t head) {
    const ModelConfig& c = m.layer_cfg(layer);
    const int64_t H = c.n_heads, D = c.head_dim(), rep = H / c.kv_heads(), g = head / rep;
    if (head < 0 || head >= H) throw std::out_of_range("head index out of range");
    const std::string p = lp(layer) + "attn.";
    HeadWeights w;
    w.W_Q = m.weight(p + "q_proj.weight").rows(head * D, (head + 1) * D);
    w.W_K = m.weight(p + "k_proj.weight").rows(g * D, (g + 1) * D);
    w.W_V = m.weight(p + "v_proj.weight").rows(g * D, (g + 1) * D);
    w.W_O = m.weight(p + "o_proj.weight").cols(head * D, (head + 1) * D);
    // The attention input is gamma * normalized(x) for pre/sandwich norm; fold gamma in.
    if (c.has_norm() && !c.post_norm()) {
        const Tensor& gamma = m.weight(lp(layer) + "ln1.weight").f32();
        for (Tensor* W : {&w.W_Q, &w.W_K, &w.W_V})
            for (int64_t r = 0; r < D; ++r)
                for (int64_t j = 0; j < c.d_model; ++j) W->data[r * c.d_model + j] *= gamma.data[j];
    }
    return w;
}

Tensor ov_matrix(const HeadWeights& h) { return matmul(h.W_O, h.W_V); }
Tensor qk_matrix(const HeadWeights& h) { return matmul(transpose2d(h.W_Q), h.W_K); }

void detail::set_circuits_run_bytes(int64_t bytes) {
    if (bytes > 0) set_knob(Knob::circuits_run_bytes, static_cast<double>(bytes));
    else reset_knob(Knob::circuits_run_bytes);
}

namespace {

int64_t circuits_run_bytes() { return detail::knob_int(detail::Knob::circuits_run_bytes); }  // gpu.circuits_run_bytes


// The circuits computations on the GPU below run through detail::run_weights_job, which chooses the GPU from their
// multiply-adds (the *_work functions) and runs them again in float32 when one returns true: a value too large for
// fp16 inputs.

// Multiply-adds of composition_gpu: the three compositions of every pair of layers.
double composition_work(const TransformerModel& m) {
    double work = 0;
    for (int64_t lb = 1; lb < m.cfg().n_layers; ++lb)
        for (int64_t la = 0; la < lb; ++la)
            work += 3.0 * double(m.layer_cfg(lb).n_heads * m.layer_cfg(lb).head_dim()) * double(m.cfg().d_model) *
                    double(m.layer_cfg(la).n_heads * m.layer_cfg(la).head_dim());
    return work;
}
// ... of ov_copying_gpu: per layer, W_U W_O, the tokens' logits and their values.
double ov_copying_work(const TransformerModel& m, int64_t max_tokens) {
    const int64_t d = m.cfg().d_model, V = m.cfg().vocab_size, n = std::min(V, max_tokens);
    double work = 0;
    for (int64_t l = 0; l < m.cfg().n_layers; ++l) {
        const ModelConfig& c = m.layer_cfg(l);
        const int64_t HD = c.n_heads * c.head_dim(), KV = c.kv_heads() * c.head_dim();
        work += double(HD) * d * V + double(n) * HD * V + double(n) * d * KV;
    }
    return work;
}
// ... of ov_pair_copying_gpu: per pair of layers.
double ov_pair_copying_work(const TransformerModel& m, int64_t max_tokens) {
    const int64_t d = m.cfg().d_model, V = m.cfg().vocab_size, n = std::min(V, max_tokens);
    double work = 0;
    for (int64_t lb = 0; lb < m.cfg().n_layers; ++lb) {
        const int64_t Hb = m.layer_cfg(lb).n_heads, Db = m.layer_cfg(lb).head_dim();
        for (int64_t la = 0; la < lb; ++la)
            work += double(m.layer_cfg(la).n_heads * Hb) * n * Db * V + double(Hb * Db) * d * V;
    }
    return work;
}

// Writes n float32 values into a batch buffer at `offset`: as they are, or into an fp16 buffer
// rounded, counting into `bad` the values that don't fit fp16.
void put(detail::Gpu::Batch& batch, int buf, int64_t offset, const float* src, int64_t n, std::atomic<int64_t>& bad) {
    if (batch.is_fp16(buf)) bad += detail::floats_to_halves(src, batch.halves(buf) + offset, n);
    else std::copy_n(src, n, batch.floats(buf) + offset);
}

// F with F F^T = G, for a symmetric positive semi-definite (r, r) G: its eigenvectors times the
// square roots of its eigenvalues (rounding's tiny negative ones clamped to 0).
Tensor gram_factor(const Tensor& G) {
    const int64_t r = G.shape[0];
    std::vector<float> a(G.data), w(static_cast<size_t>(r));  // symmetric: row-major = column-major
    if (!detail::symmetric_eigen(r, a.data(), w.data()))
        throw std::runtime_error("eigen-decomposition of a head's Gram matrix failed");
    Tensor F({r, r});
    for (int64_t j = 0; j < r; ++j) {  // column j of a (column-major) is eigenvector j
        const float s = std::sqrt(std::max(w[j], 0.f));
        for (int64_t i = 0; i < r; ++i) F.data[i * r + j] = a[j * r + i] * s;
    }
    return F;
}

// composition_scores' pairs on the GPU. A pair's score is sqrt(tr(C^T G_L C G_R)) over a norm, for
// its block C of W_reader W_O,writer (see compose). With F F^T = G for each Gram matrix that's the
// Frobenius norm of (F_L^T W_reader) (W_O,writer F_R): the factors fold into the weights once per
// head, one multiply per pair of layers gives every head pair's block, and the GPU sums each block's
// squares. With fp16 the factored weights go to the GPU as fp16 (its fast multiplies), the sums
// staying float32.
bool composition_gpu(detail::Gpu& gpu, const TransformerModel& m, const std::vector<std::pair<int64_t, int64_t>>& ids,
                       const std::vector<HeadCache>& heads, Composition& c, bool fp16) {
    const int64_t L = m.cfg().n_layers, d = m.cfg().d_model, N = std::ssize(ids);
    auto H = [&](int64_t l) { return m.layer_cfg(l).n_heads; };
    auto D = [&](int64_t l) { return m.layer_cfg(l).head_dim(); };
    std::vector<int64_t> first(L + 1, 0);  // layer l's heads are ids[first[l] .. first[l + 1])
    for (int64_t l = 0; l < L; ++l) first[l + 1] = first[l] + H(l);
    int64_t scratch = 0;
    for (int64_t lb = 1; lb < L; ++lb)
        for (int64_t la = 0; la < lb; ++la) {
            scratch = std::max(scratch, 3 * H(lb) * D(lb) * H(la) * D(la));
        }
    detail::Gpu::Batch batch(gpu);
    using Mat = detail::Gpu::Batch::Mat;
    std::atomic<int64_t> bad{0};  // values that don't fit fp16
    // Writer side of every layer: W_O F(G_V) per head, side by side: (d, H D).
    std::vector<int> wb(L);
    for (int64_t l = 0; l < L; ++l) wb[l] = batch.buffer(d * H(l) * D(l), fp16);
    parallel_for(N, [&](int64_t a) {
        const int64_t l = ids[a].first, h = ids[a].second, Dl = D(l), cols = H(l) * Dl;
        const Tensor B = matmul(heads[a].w.W_O, gram_factor(heads[a].GV));  // (d, D)
        for (int64_t r = 0; r < d; ++r) put(batch, wb[l], r * cols + h * Dl, B.ptr() + r * Dl, Dl, bad);
    });
    if (bad) return true;
    const int prod = batch.buffer(scratch);
    // Reader side, as many layers per run as fit circuits_run_bytes(): rows [Q, K, V][head][D] of
    // F^T W for F of G_K, G_Q and G_OV^T, (3 H D, d).
    for (int64_t lb = 1; lb < L;) {
        int64_t end = lb, bytes = 0;
        do {
            bytes += 3 * H(end) * D(end) * d * 4;
            ++end;
        } while (end < L && bytes + 3 * H(end) * D(end) * d * 4 <= circuits_run_bytes());
        std::vector<int> rb(L, -1), out(L, -1);
        for (int64_t l = lb; l < end; ++l) {
            rb[l] = batch.buffer(3 * H(l) * D(l) * d, fp16);
            out[l] = batch.buffer(3 * H(l) * first[l]);
        }
        parallel_for(first[end] - first[lb], [&](int64_t j) {
            const int64_t b = first[lb] + j, l = ids[b].first, h = ids[b].second, Dl = D(l);
            const HeadCache& r = heads[b];
            const Tensor* G[3] = {&r.GK, &r.GQ, &r.GOt};
            const Tensor* W[3] = {&r.w.W_Q, &r.w.W_K, &r.w.W_V};
            for (int kind = 0; kind < 3; ++kind) {
                const Tensor A = matmul(transpose2d(gram_factor(*G[kind])), *W[kind]);  // (D, d)
                put(batch, rb[l], ((kind * H(l) + h) * Dl) * d, A.ptr(), A.numel(), bad);
            }
        });
        if (bad) return true;
        for (int64_t l = lb; l < end; ++l)
            for (int64_t la = 0; la < l; ++la) {
                const int64_t R = 3 * H(l) * D(l), C = H(la) * D(la);
                batch.matmul(Mat{rb[l], 0, d}, Mat{wb[la], 0, C}, Mat{prod, 0, C}, R, C, d, false);
                batch.block_sumsq(Mat{prod, 0, C}, R, C, D(l), D(la), out[l], 3 * H(l) * first[la]);
                batch.end_group();
            }
        batch.run();
        for (int64_t l = lb; l < end; ++l) {
            const float* o = batch.floats(out[l]);
            for (int64_t la = 0; la < l; ++la)
                for (int64_t i = 0; i < H(l); ++i)
                    for (int64_t j = 0; j < H(la); ++j) {
                        const int64_t a = first[la] + j, b = first[l] + i;
                        const HeadCache &w = heads[a], &r = heads[b];
                        auto score = [&](int kind) {
                            return std::sqrt(std::max(0.f, o[3 * H(l) * first[la] + (kind * H(l) + i) * H(la) + j]));
                        };
                        c.q.data[a * N + b] = score(0) / (r.qk_norm * w.ov_norm);
                        c.k.data[a * N + b] = score(1) / (r.qk_norm * w.ov_norm);
                        c.v.data[a * N + b] = score(2) / (r.ov_norm * w.ov_norm);
                    }
            batch.release(rb[l]);
            batch.release(out[l]);
        }
        lb = end;
    }
    return false;
}

}  // namespace

// The heads' Gram matrices are computed in parallel, then the pairs. Each pair's arithmetic is the
// same as on one thread, so the scores don't depend on the thread count.
Composition composition_scores(const TransformerModel& m) {
    std::vector<std::pair<int64_t, int64_t>> ids;  // (layer, head)
    Composition c;
    for (int64_t i = 0; i < m.cfg().n_layers; ++i)
        for (int64_t h = 0; h < m.layer_cfg(i).n_heads; ++h) {
            ids.emplace_back(i, h);
            c.labels.push_back(head_label(i, h));
        }
    const int64_t N = std::ssize(ids);
    std::vector<HeadCache> heads(N);
    parallel_for(N, [&](int64_t a) { heads[a] = cache_head(head_weights(m, ids[a].first, ids[a].second)); });
    c.q = Tensor({N, N}, kNaN);
    c.k = Tensor({N, N}, kNaN);
    c.v = Tensor({N, N}, kNaN);
    std::vector<std::pair<int64_t, int64_t>> pairs;  // writer in an earlier layer than the reader
    for (int64_t a = 0; a < N; ++a)
        for (int64_t b = 0; b < N; ++b)
            if (ids[a].first < ids[b].first) pairs.emplace_back(a, b);
    if (detail::run_weights_job(m, composition_work(m), [&](detail::Gpu& gpu, bool half) {
            return composition_gpu(gpu, m, ids, heads, c, half);
        }))
        return c;
    parallel_for(std::ssize(pairs), [&](int64_t n) {
        const auto [a, b] = pairs[n];
        const CompScores s = compose(heads[a], heads[b]);
        c.q.data[a * N + b] = s.q;
        c.k.data[a * N + b] = s.k;
        c.v.data[a * N + b] = s.v;
    });
    return c;
}

// Each random pair draws from its own stream (seeded by seed and the pair's index), so the pairs run
// in parallel and the result doesn't depend on the thread count.
float composition_random_baseline(const TransformerModel& m, int64_t n_pairs, uint64_t seed) {
    const int64_t d = m.cfg().d_model, D = m.cfg().head_dim();
    std::vector<double> score(n_pairs);
    parallel_for(n_pairs, [&](int64_t n) {
        std::seed_seq seq{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32), static_cast<uint32_t>(n),
                          static_cast<uint32_t>(static_cast<uint64_t>(n) >> 32)};
        std::mt19937_64 rng(seq);
        std::normal_distribution<float> normal(0.f, 1.f);
        auto random = [&](Shape sh) {
            Tensor t(sh);
            for (float& v : t.data) v = normal(rng);
            return t;
        };
        auto random_head = [&]() {
            return cache_head({random({D, d}), random({D, d}), random({D, d}), random({d, D})});
        };
        const HeadCache writer = random_head(), reader = random_head();
        const CompScores s = compose(writer, reader);
        score[n] = (s.q + s.k + s.v) / 3.0;
    });
    double total = 0;
    for (double v : score) total += v;  // in pair order: deterministic
    return static_cast<float>(total / n_pairs);
}

namespace {

// OV paths through the sampled tokens. A head's OV circuit W_O W_V has rank D (head size) < d_model,
// so embed -> OV(a) -> ... -> OV(z) -> unembed is evaluated in factored form:
//   (X W_V(a)^T) (W_V(b) W_O(a))^T ... (U W_O(z))^T
// which is the same product as X W_V(a)^T W_O(a)^T ... W_O(z)^T U^T, with far fewer operations.
struct OvPaths {
    const TransformerModel& m;
    Tokens toks;  // the sampled tokens
    Tensor X;     // their embeddings (n, d)
    Tensor U;     // unembedding with the final norm's weight folded in (V, d)

    OvPaths(const TransformerModel& model, int64_t max_tokens) : m(model) {
        const ModelConfig& cfg = m.cfg();
        const int64_t V = cfg.vocab_size, d = cfg.d_model, n = std::min(V, max_tokens);
        toks.resize(n);
        for (int64_t i = 0; i < n; ++i) toks[i] = i * V / n;
        const Weight& E = m.weight("embed.weight");
        X = Tensor({n, d});
        for (int64_t i = 0; i < n; ++i) E.read_rows(toks[i], toks[i] + 1, X.ptr() + i * d);
        U = m.unembed().to_tensor();
        if (cfg.has_norm() && !cfg.post_norm()) {
            const Tensor& gamma = m.weight("ln_final.weight").f32();
            for (int64_t v = 0; v < V; ++v)
                for (int64_t j = 0; j < d; ++j) U.data[v * d + j] *= gamma.data[j];
        }
    }
    // The sampled tokens after the first head's W_V: (n, D).
    Tensor start(const HeadWeights& w) const { return matmul(X, w.W_V, true); }
    // Carry A (after `from`'s W_V) through from's W_O and `to`'s W_V: (n, D).
    static Tensor step(const Tensor& A, const HeadWeights& from, const HeadWeights& to) {
        return matmul(A, matmul(to.W_V, from.W_O), true);
    }
    // The unembedding seen through the last head's W_O: (V, D).
    Tensor finish(const HeadWeights& w) const { return matmul(U, w.W_O); }
    // Fraction of sampled tokens whose logits A UO^T rank the token itself first.
    float hits(const Tensor& A, const Tensor& UO) const {
        const int64_t n = A.shape[0], chunk = 256;
        int64_t hit = 0;
        for (int64_t s = 0; s < n; s += chunk) {
            const int64_t e = std::min(n, s + chunk);
            const Tensor logits = matmul(rows(A, s, e), UO, true);  // (chunk, V)
            for (int64_t r = 0; r < e - s; ++r) hit += topk(logits.row_view(r), 1)[0] == toks[s + r];
        }
        return float(hit) / float(n);
    }
};

}  // namespace

namespace {

// What OvPaths reads, without its float32 copy of the unembedding: the GPU uses the unembedding in
// place and folds the final norm's scale into each head's W_O instead.
struct OvInputs {
    Tokens toks;
    Tensor X;                   // the sampled tokens' embeddings (n, d)
    Tensor final_gamma;         // the final norm's scale, or empty
    std::vector<Tensor> gamma;  // each layer's ln1 scale (folded into W_V by head_weights), or empty
    OvInputs(const TransformerModel& m, int64_t max_tokens) {
        const ModelConfig& cfg = m.cfg();
        const int64_t V = cfg.vocab_size, d = cfg.d_model, n = std::min(V, max_tokens);
        toks.resize(n);
        for (int64_t i = 0; i < n; ++i) toks[i] = i * V / n;  // as OvPaths
        const Weight& E = m.weight("embed.weight");
        X = Tensor({n, d});
        for (int64_t i = 0; i < n; ++i) E.read_rows(toks[i], toks[i] + 1, X.ptr() + i * d);
        if (cfg.has_norm() && !cfg.post_norm()) final_gamma = m.weight("ln_final.weight").f32();
        for (int64_t l = 0; l < cfg.n_layers; ++l) {
            const ModelConfig& c = m.layer_cfg(l);
            gamma.push_back(c.has_norm() && !c.post_norm() ? m.weight(lp(l) + "ln1.weight").f32()
                                                                          : Tensor());
        }
    }
    // X with layer l's ln1 scale on each column: X W_V^T for the scaled W_V.
    Tensor x(int64_t l) const {
        Tensor out = X;
        const int64_t n = X.shape[0], d = X.shape[1];
        if (!gamma[l].empty())
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < d; ++j) out.data[i * d + j] *= gamma[l].data[j];
        return out;
    }
    // Layer l's W_O transposed, (H D, d), with the final norm's scale on each column.
    Tensor wo_t(const TransformerModel& m, int64_t l) const {
        const Tensor O = m.weight(lp(l) + "attn.o_proj.weight").to_tensor();  // (d, H D)
        const int64_t d = O.shape[0], HD = O.shape[1];
        Tensor out({HD, d});
        for (int64_t c = 0; c < HD; ++c)
            for (int64_t j = 0; j < d; ++j)
                out.data[c * d + j] = O.data[j * HD + c] * (final_gamma.empty() ? 1.f : final_gamma.data[j]);
        return out;
    }
};

using Mat = detail::Gpu::Batch::Mat;

// ov_copying_scores on the GPU, a layer per group: (U W_O)^T for all its heads in one multiply, X W_V^T
// likewise, then each head's logits (n, V) and their largest entries. With fp16 every multiply takes
// fp16 inputs: the products that feed another multiply are converted on the GPU, which reports a
// value too large (Overflow).
bool ov_copying_gpu(detail::Gpu& gpu, const TransformerModel& m, int64_t max_tokens, Tensor& out, bool fp16) {
    const int64_t L = m.cfg().n_layers, d = m.cfg().d_model, V = m.cfg().vocab_size, H = m.max_heads();
    const int64_t n = std::min(V, max_tokens);
    int64_t max_hd = 0, max_kv = 0;
    for (int64_t l = 0; l < L; ++l) {
        const ModelConfig& c = m.layer_cfg(l);
        const int64_t HD = c.n_heads * c.head_dim(), KV = c.kv_heads() * c.head_dim();
        max_hd = std::max(max_hd, HD);
        max_kv = std::max(max_kv, KV);
    }
    const OvInputs in(m, max_tokens);
    detail::Gpu::Batch batch(gpu);
    std::atomic<int64_t> bad{0};
    const int U = batch.weight(m.unembed(), fp16);
    if (fp16 && !batch.is_fp16(U)) return true;
    const int uo_t = batch.buffer(max_hd * V), xv = batch.buffer(n * max_kv), logits = batch.buffer(n * V);
    // fp16 copies of the products that feed the next multiply (the float32 ones without fp16).
    const int uo_h = fp16 ? batch.buffer(max_hd * V, true) : uo_t, xv_h = fp16 ? batch.buffer(n * max_kv, true) : xv;
    for (int64_t l0 = 0; l0 < L;) {  // as many layers per run as fit circuits_run_bytes()
        int64_t l1 = l0, bytes = 0;
        do {
            bytes += (m.layer_cfg(l1).n_heads * m.layer_cfg(l1).head_dim() * d + n * d) * 4;
            ++l1;
        } while (l1 < L && bytes + (m.layer_cfg(l1).n_heads * m.layer_cfg(l1).head_dim() * d + n * d) * 4 <=
                               circuits_run_bytes());
        std::vector<int> wo(L, -1), x(L, -1), idx(L, -1);
        for (int64_t l = l0; l < l1; ++l) {
            const ModelConfig& c = m.layer_cfg(l);
            const int64_t Hl = c.n_heads, D = c.head_dim(), HD = Hl * D, KV = c.kv_heads() * D, rep = Hl / c.kv_heads();
            wo[l] = batch.buffer(HD * d, fp16);
            x[l] = batch.buffer(n * d, fp16);
            idx[l] = batch.buffer(Hl * n);
            const Tensor wo_t = in.wo_t(m, l), xl = in.x(l);
            put(batch, wo[l], 0, wo_t.ptr(), wo_t.numel(), bad);
            put(batch, x[l], 0, xl.ptr(), xl.numel(), bad);
            const int Wv = batch.weight(m.weight(lp(l) + "attn.v_proj.weight"), fp16);
            if (bad || (fp16 && !batch.is_fp16(Wv))) return true;
            batch.matmul(Mat{wo[l], 0, d}, Mat{U, 0, d}, Mat{uo_t, 0, V}, HD, V, d, true);  // (H D, V)
            batch.matmul(Mat{x[l], 0, d}, Mat{Wv, 0, d}, Mat{xv, 0, KV}, n, KV, d, true);   // (n, Hkv D)
            if (fp16) {
                batch.to_half(uo_t, uo_h, HD * V);
                batch.to_half(xv, xv_h, n * KV);
            }
            for (int64_t h = 0; h < Hl; ++h) {
                batch.matmul(Mat{xv_h, (h / rep) * D, KV}, Mat{uo_h, h * D * V, V}, Mat{logits, 0, V}, n, V, D, false);
                batch.row_argmax(Mat{logits, 0, V}, n, V, idx[l], h * n);
            }
            batch.end_group();
        }
        batch.run();
        if (batch.overflowed()) return true;
        for (int64_t l = l0; l < l1; ++l) {
            const uint32_t* top = batch.uints(idx[l]);
            for (int64_t h = 0; h < m.layer_cfg(l).n_heads; ++h) {
                int64_t hit = 0;
                for (int64_t r = 0; r < n; ++r) hit += static_cast<int64_t>(top[h * n + r]) == in.toks[r];
                out.data[l * H + h] = float(hit) / float(n);
            }
            batch.release(wo[l]);
            batch.release(x[l]);
            batch.release(idx[l]);
        }
        l0 = l1;
    }
    return false;
}

// ov_pair_copying_scores on the GPU: a group per (reader layer, writer layer), each recomputing what
// it needs, so groups share no scratch. fp16 as in ov_copying_gpu.
bool ov_pair_copying_gpu(detail::Gpu& gpu, const TransformerModel& m, int64_t max_tokens,
                         const std::vector<std::pair<int64_t, int64_t>>& ids, Tensor& out, bool fp16) {
    const int64_t L = m.cfg().n_layers, d = m.cfg().d_model, V = m.cfg().vocab_size, N = std::ssize(ids);
    const int64_t n = std::min(V, max_tokens);
    auto H = [&](int64_t l) { return m.layer_cfg(l).n_heads; };
    auto D = [&](int64_t l) { return m.layer_cfg(l).head_dim(); };
    auto KV = [&](int64_t l) { return m.layer_cfg(l).kv_heads() * D(l); };
    std::vector<int64_t> first(L + 1, 0);
    for (int64_t l = 0; l < L; ++l) first[l + 1] = first[l] + H(l);
    int64_t max_hd = 0, max_kv = 0, max_m = 0, max_d = 0;
    for (int64_t lb = 0; lb < L; ++lb) {
        max_hd = std::max(max_hd, H(lb) * D(lb));
        max_kv = std::max(max_kv, KV(lb));
        max_d = std::max(max_d, D(lb));
        for (int64_t la = 0; la < lb; ++la) {
            max_m = std::max(max_m, KV(lb) * H(la) * D(la));
        }
    }
    const OvInputs in(m, max_tokens);
    detail::Gpu::Batch batch(gpu);
    std::atomic<int64_t> bad{0};
    const int U = batch.weight(m.unembed(), fp16);
    const int uo_t = batch.buffer(max_hd * V), xv = batch.buffer(n * max_kv),
              M = batch.buffer(std::max<int64_t>(max_m, 1));
    const int a2 = batch.buffer(n * max_d), logits = batch.buffer(n * V);
    const int uo_h = fp16 ? batch.buffer(max_hd * V, true) : uo_t, xv_h = fp16 ? batch.buffer(n * max_kv, true) : xv;
    const int M_h = fp16 ? batch.buffer(std::max<int64_t>(max_m, 1), true) : M,
              a2_h = fp16 ? batch.buffer(n * max_d, true) : a2;
    std::vector<int> wo(L), x(L), vs(L), wv(L), o(L);
    for (int64_t l = 0; l < L; ++l) {
        wo[l] = batch.buffer(H(l) * D(l) * d, fp16);
        const Tensor wo_t = in.wo_t(m, l), xl = in.x(l);
        put(batch, wo[l], 0, wo_t.ptr(), wo_t.numel(), bad);
        x[l] = batch.buffer(n * d, fp16);
        put(batch, x[l], 0, xl.ptr(), xl.numel(), bad);
        // W_V with ln1's scale on each column, (Hkv D, d): the reader side of W_V(b) W_O(a).
        vs[l] = batch.buffer(KV(l) * d, fp16);
        Tensor Wv = m.weight(lp(l) + "attn.v_proj.weight").to_tensor();
        if (!in.gamma[l].empty())
            for (int64_t r = 0; r < KV(l); ++r)
                for (int64_t j = 0; j < d; ++j) Wv.data[r * d + j] *= in.gamma[l].data[j];
        put(batch, vs[l], 0, Wv.ptr(), Wv.numel(), bad);
        wv[l] = batch.weight(m.weight(lp(l) + "attn.v_proj.weight"), fp16);
        o[l] = batch.weight(m.weight(lp(l) + "attn.o_proj.weight"), fp16);
        if (fp16 && !(batch.is_fp16(wv[l]) && batch.is_fp16(o[l]))) return true;
    }
    if (bad || (fp16 && !batch.is_fp16(U))) return true;
    // Each (writer, reader) pair's top tokens, at pair_index * n.
    std::vector<int64_t> slot(static_cast<size_t>(N * N), -1);
    int64_t pairs = 0;
    for (int64_t a = 0; a < N; ++a)
        for (int64_t b = 0; b < N; ++b)
            if (ids[a].first < ids[b].first) slot[a * N + b] = pairs++;
    const int idx = batch.buffer(std::max<int64_t>(pairs, 1) * n);
    for (int64_t lb = 1; lb < L; ++lb)
        for (int64_t la = 0; la < lb; ++la) {
            const int64_t Db = D(lb), Da = D(la), rep_b = H(lb) / m.layer_cfg(lb).kv_heads(),
                          rep_a = H(la) / m.layer_cfg(la).kv_heads(), ldm = H(la) * Da;
            batch.matmul(Mat{wo[lb], 0, d}, Mat{U, 0, d}, Mat{uo_t, 0, V}, H(lb) * Db, V, d,
                         true);  // reader's (U W_O)^T
            batch.matmul(Mat{x[la], 0, d}, Mat{wv[la], 0, d}, Mat{xv, 0, KV(la)}, n, KV(la), d,
                         true);  // writer's X W_V^T
            batch.matmul(Mat{vs[lb], 0, d}, Mat{o[la], 0, ldm}, Mat{M, 0, ldm}, KV(lb), ldm, d,
                         false);  // W_V(b) W_O(a)
            if (fp16) {
                batch.to_half(uo_t, uo_h, H(lb) * Db * V);
                batch.to_half(xv, xv_h, n * KV(la));
                batch.to_half(M, M_h, KV(lb) * ldm);
            }
            for (int64_t i = 0; i < H(la); ++i)
                for (int64_t j = 0; j < H(lb); ++j) {
                    const int64_t a = first[la] + i, b = first[lb] + j;
                    // A' = (X W_V(a)^T) (W_V(b) W_O(a))^T, (n, D_b); then its logits through b's (U W_O)^T.
                    batch.matmul(Mat{xv_h, (i / rep_a) * Da, KV(la)}, Mat{M_h, (j / rep_b) * Db * ldm + i * Da, ldm},
                                 Mat{a2, 0, Db}, n, Db, Da, true);
                    if (fp16) batch.to_half(a2, a2_h, n * Db);
                    batch.matmul(Mat{a2_h, 0, Db}, Mat{uo_h, j * Db * V, V}, Mat{logits, 0, V}, n, V, Db, false);
                    batch.row_argmax(Mat{logits, 0, V}, n, V, idx, slot[a * N + b] * n);
                }
            batch.end_group();
        }
    batch.run();
    if (batch.overflowed()) return true;
    const uint32_t* top = batch.uints(idx);
    for (int64_t a = 0; a < N; ++a)
        for (int64_t b = 0; b < N; ++b) {
            if (slot[a * N + b] < 0) continue;
            int64_t hit = 0;
            for (int64_t r = 0; r < n; ++r) hit += static_cast<int64_t>(top[slot[a * N + b] * n + r]) == in.toks[r];
            out.data[a * N + b] = float(hit) / float(n);
        }
    return false;
}

}  // namespace

float ov_path_copying(const TransformerModel& m, const std::vector<std::pair<int64_t, int64_t>>& path,
                      int64_t max_tokens) {
    if (path.empty()) throw std::invalid_argument("OV path needs at least one head");
    for (size_t i = 1; i < path.size(); ++i)
        if (path[i].first <= path[i - 1].first)
            throw std::invalid_argument("OV path heads must be in increasing layers");
    const OvPaths ov(m, max_tokens);
    std::vector<HeadWeights> w;
    for (const auto& [layer, head] : path) w.push_back(head_weights(m, layer, head));
    Tensor A = ov.start(w[0]);
    for (size_t i = 1; i < w.size(); ++i) A = OvPaths::step(A, w[i - 1], w[i]);
    return ov.hits(A, ov.finish(w.back()));
}

Tensor ov_copying_scores(const TransformerModel& m, int64_t max_tokens) {
    const int64_t L = m.cfg().n_layers, H = m.max_heads();
    Tensor out({L, H}, kNaN);
    if (detail::run_weights_job(m, ov_copying_work(m, max_tokens), [&](detail::Gpu& gpu, bool half) {
            return ov_copying_gpu(gpu, m, max_tokens, out, half);
        }))
        return out;
    const OvPaths ov(m, max_tokens);
    std::vector<std::pair<int64_t, int64_t>> ids;
    for (int64_t i = 0; i < L; ++i)
        for (int64_t h = 0; h < m.layer_cfg(i).n_heads; ++h) ids.emplace_back(i, h);
    parallel_for(std::ssize(ids), [&](int64_t j) {
        const auto [i, h] = ids[j];
        const HeadWeights w = head_weights(m, i, h);
        out.data[i * H + h] = ov.hits(ov.start(w), ov.finish(w));
    });
    return out;
}

Tensor ov_pair_copying_scores(const TransformerModel& m, int64_t max_tokens) {
    std::vector<std::pair<int64_t, int64_t>> ids;
    for (int64_t i = 0; i < m.cfg().n_layers; ++i)
        for (int64_t h = 0; h < m.layer_cfg(i).n_heads; ++h) ids.emplace_back(i, h);
    const int64_t N = std::ssize(ids);
    Tensor out({N, N}, kNaN);
    if (detail::run_weights_job(m, ov_pair_copying_work(m, max_tokens), [&](detail::Gpu& gpu, bool half) {
            return ov_pair_copying_gpu(gpu, m, max_tokens, ids, out, half);
        }))
        return out;
    const OvPaths ov(m, max_tokens);
    std::vector<HeadWeights> w(N);
    std::vector<Tensor> A(N);  // each head as the writer: (n, D)
    parallel_for(N, [&](int64_t a) {
        w[a] = head_weights(m, ids[a].first, ids[a].second);
        A[a] = ov.start(w[a]);
    });
    // One reader per job: its unembedding side (V, D) is computed once for all its writers.
    parallel_for(N, [&](int64_t b) {
        Tensor UO;
        for (int64_t a = 0; a < N; ++a) {
            if (ids[a].first >= ids[b].first) continue;
            if (UO.data.empty()) UO = ov.finish(w[b]);
            out.data[a * N + b] = ov.hits(OvPaths::step(A[a], w[a], w[b]), UO);
        }
    });
    return out;
}

Tensor positional_qk(const TransformerModel& m, int64_t layer, int64_t head, int64_t T) {
    if (!m.cfg().learned_positions()) throw std::runtime_error("positional QK needs learned positional embeddings");
    if (T > m.cfg().max_seq_len) throw std::out_of_range("T exceeds max_seq_len");
    const HeadWeights w = head_weights(m, layer, head);
    const Tensor P = m.weight("pos_embed.weight").rows(0, T);
    const Tensor S = matmul(matmul(P, w.W_Q, true), matmul(P, w.W_K, true), true);  // (T, T)
    const ModelConfig& c = m.layer_cfg(layer);
    const float scale = static_cast<float>(c.attn_scale ? *c.attn_scale : 1.0 / std::sqrt(double(c.head_dim())));
    Tensor pattern({T, T});
    for (int64_t i = 0; i < T; ++i) {
        for (int64_t j = 0; j < T; ++j) pattern.data[i * T + j] = j <= i ? S.data[i * T + j] * scale : -INFINITY;
        softmax_(pattern.row_view(i));
    }
    return pattern;
}

}  // namespace tfi

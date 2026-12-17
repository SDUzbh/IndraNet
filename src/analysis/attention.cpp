#include "tfi/analysis.h"

#include <algorithm>
#include <random>
#include <stdexcept>

#include "analysis/common.h"
#include "core/gemm.h"

namespace tfi {

using detail::head_label;
using detail::kNaN;
using detail::lp;

// --- head pattern scores --------------------------------------------------------------

namespace {

// (n_layers, widest layer's head count), `fill` where a head exists and NaN where a layer has
// fewer heads (layer_overrides may change n_heads per layer).
Tensor per_head_matrix(const TransformerModel& m, float fill) {
    const int64_t L = m.cfg().n_layers, H = m.max_heads();
    Tensor t({L, H}, kNaN);
    for (int64_t i = 0; i < L; ++i)
        for (int64_t h = 0; h < m.layer_cfg(i).n_heads; ++h) t.data[i * H + h] = fill;
    return t;
}

// Each writer/reader pair is a dot product over seg^2 (query t, intermediate r) entries.
// Tile both axes of the product and the reduction: at most two 8 MiB panels and 512 KiB
// of doubles, regardless of the number of heads or the length of the repeated segment.
void add_two_hop(const std::vector<const float*>& patterns, int64_t seg, int64_t samples,
                 std::vector<float>& scores) {
    const int64_t N = std::ssize(patterns), T = 2 * seg, K = seg * seg;
    const int64_t block = std::min<int64_t>(256, N), tile = std::min<int64_t>(4096, K);
    std::vector<double> writer(block * tile), reader(block * tile), product(block * block);
    auto pack = [&](int64_t h0, int64_t count, int64_t start, int64_t k, bool writing, double* dest) {
        for (int64_t h = h0; h < h0 + count; ++h) {
            const float* p = patterns[h];
            for (int64_t i = start; i < start + k;) {
                const int64_t t = seg + i / seg, src = t - seg + 1, r = src + i % seg;
                const int64_t n = std::min(t - r + 1, start + k - i);
                const float* data = p + (writing ? r * T + src : t * T + r);
                const int64_t stride = writing ? T : 1;
                for (int64_t j = 0; j < n; ++j) *dest++ = data[j * stride];
                i += n;
            }
        }
    };
    for (int64_t a = 0; a < N; a += block) {
        const int64_t m = std::min(block, N - a);
        for (int64_t b = a; b < N; b += block) {
            const int64_t n = std::min(block, N - b);
            for (int64_t start = 0; start < K; start += tile) {
                const int64_t k = std::min(tile, K - start);
                if (a == b || tile < K) pack(a, m, start, k, true, writer.data());
                pack(b, n, start, k, false, reader.data());
                detail::gemm_abt(m, n, k, writer.data(), reader.data(), product.data(), start != 0);
            }
            for (int64_t i = 0; i < m; ++i)
                for (int64_t j = 0; j < n; ++j)
                    scores[(a + i) * N + b + j] += float(product[i * n + j] / (double(seg) * samples));
        }
    }
}

}  // namespace

HeadScores head_scores(const TransformerModel& m, int64_t seg, int64_t n_samples, uint64_t seed) {
    const ModelConfig& cfg = m.cfg();
    if (cfg.learned_positions()) seg = std::min(seg, cfg.max_seq_len / 2);
    if (seg < 2) throw std::invalid_argument("segment length must be at least 2");
    const int64_t L = cfg.n_layers, H = m.max_heads(), T = 2 * seg;  // H: row stride; layer i has heads(i)
    auto heads = [&m](int64_t layer) { return m.layer_cfg(layer).n_heads; };
    HeadScores s;
    for (Tensor* t : {&s.previous_token, &s.induction, &s.duplicate_token, &s.first_token, &s.self})
        *t = per_head_matrix(m, 0.f);
    std::vector<int64_t> offset(L + 1);
    for (int64_t l = 0; l < L; ++l) offset[l + 1] = offset[l] + heads(l);
    const int64_t N = offset.back();
    std::vector<float> two_hop(N * N);

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int64_t> tok(0, cfg.vocab_size - 1);
    for (int64_t n = 0; n < n_samples; ++n) {
        Tokens tokens(T);
        for (int64_t t = 0; t < seg; ++t) tokens[t] = tokens[t + seg] = tok(rng);
        ActivationCache cache;
        m.run_with_cache(tokens, cache,
                         [](const std::string& name) { return name.find("hook_pattern") != std::string::npos; });
        std::vector<const float*> patterns;
        patterns.reserve(N);
        for (int64_t i = 0; i < L; ++i) {
            const auto& pattern = cache.at(lp(i) + "attn.hook_pattern");
            for (int64_t h = 0; h < heads(i); ++h) {
                const float* p = pattern.ptr() + h * T * T;
                patterns.push_back(p);
                double prev = 0, ind = 0, dup = 0, first = 0, self = 0;
                for (int64_t t = seg; t < T; ++t) {
                    prev += p[t * T + t - 1];
                    ind += p[t * T + t - seg + 1];
                    dup += p[t * T + t - seg];
                    first += p[t * T];
                    self += p[t * T + t];
                }
                const double norm = double(seg) * n_samples;
                s.previous_token.data[i * H + h] += float(prev / norm);
                s.induction.data[i * H + h] += float(ind / norm);
                s.duplicate_token.data[i * H + h] += float(dup / norm);
                s.first_token.data[i * H + h] += float(first / norm);
                s.self.data[i * H + h] += float(self / norm);
            }
        }
        if (L > 1) add_two_hop(patterns, seg, n_samples, two_hop);
    }
    // Keep six numeric candidates to detect ties through the fifth place. The original sort
    // isn't stable: on ties, reproduce its input order and comparison before formatting labels.
    struct Pair {
        int64_t writer, reader;
        float score;
    };
    auto pairs = [&](auto emit) {
        for (int64_t a = 0; a < L; ++a)
            for (int64_t b = a + 1; b < L; ++b)
                for (int64_t i = 0; i < heads(a); ++i)
                    for (int64_t j = 0; j < heads(b); ++j)
                        emit(Pair{a * H + i, b * H + j, two_hop[(offset[a] + i) * N + offset[b] + j]});
    };
    std::vector<Pair> best;
    best.reserve(7);
    pairs([&](Pair p) {
        if (best.size() == 6 && p.score <= best.back().score) return;
        best.insert(std::ranges::upper_bound(best, p.score, std::ranges::greater{}, &Pair::score), p);
        if (best.size() > 6) best.pop_back();
    });
    if (std::ranges::adjacent_find(best, std::ranges::equal_to{}, &Pair::score) != best.end()) {
        best.clear();
        pairs([&](Pair p) { best.push_back(p); });
        std::ranges::sort(best, std::ranges::greater{}, &Pair::score);
    }
    if (best.size() > 5) best.resize(5);
    for (const auto& p : best)
        s.top_two_hop.push_back({head_label(p.writer / H, p.writer % H), head_label(p.reader / H, p.reader % H),
                                 p.score});
    return s;
}

}  // namespace tfi

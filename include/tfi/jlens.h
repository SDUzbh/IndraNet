// The Jacobian lens (J-lens; Gurnee et al. 2026, "Verbalizable Representations Form a Global Workspace in Language
// Models"): a residual-stream vector at any layer, carried to the last layer by the model's average Jacobian and
// decoded with the model's own unembedding:
//     lens_l(h) = unembed(norm(J_l h)),   J_l = E[d h_final / d h_l].
// h_l is block l's output (hook_resid_post) and h_final the last block's. Fitted as the paper's reference
// implementation fits it (github.com/anthropics/jacobian-lens): for each output dimension, the gradient of its sum
// over every valid target position, averaged over the valid source positions of a prompt, then over prompts. The
// first positions (attention sinks) and the last one are not valid.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "tfi/analysis.h"
#include "tfi/transformer.h"
#include "tfi/weight.h"

namespace tfi {

// A fitted lens: J_l for some blocks l.
struct JacobianLens {
    std::vector<int64_t> layers;  // the blocks, ascending
    std::vector<Weight> J;        // one per layer: (d_model, d_model), h_final ~ J h
    int64_t n_layers = 0;         // the model's blocks (0: unknown)
    int64_t n_prompts = 0;        // prompts averaged over
    int64_t skip_first = 0, max_len = 0;  // how it was fitted (0: unknown)

    static JacobianLens load(const std::string& path);  // throws if a value is NaN or infinite
    // fp16 by default; `float32` keeps every bit. Returns the layers kept in float32 because a value is outside
    // fp16's range.
    std::vector<int64_t> save(const std::string& path, bool float32 = false) const;
    int64_t d_model() const { return J.empty() ? 0 : J.front().shape.at(0); }
    const Weight& at(int64_t layer) const;  // throws std::out_of_range, naming the fitted layers
    // J_l h for each row of h (rows, d_model).
    Tensor transport(int64_t layer, const Tensor& h) const;
    // Row `token` of W_U J_l: the direction at `layer` that raises this token's logit (its J-lens vector), (d_model).
    Tensor token_vector(const TransformerModel& model, int64_t layer, int64_t token) const;
    // Selected rows of W_U J_l in input order, including repeated IDs. Shape (tokens, d_model).
    Tensor token_vectors(const TransformerModel& model, int64_t layer, const Tokens& tokens) const;
    // Throws std::invalid_argument unless the lens fits the model (width, layers).
    void check(const TransformerModel& model) const;
    // The prompt-weighted mean of lenses fitted on different prompts (same layers).
    static JacobianLens merge(const std::vector<JacobianLens>& lenses);
};

// The prompts a fit left out.
struct JacobianLensReport {
    int64_t too_short = 0;   // no valid position
    int64_t non_finite = 0;  // their Jacobian has a NaN or an infinity (NumericReport::left_out)
};

struct JacobianLensOptions {
    std::vector<int64_t> layers;  // blocks to fit; empty: every block but the last
    int64_t max_len = 128;        // prompts are cut to this many tokens
    int64_t skip_first = 16;      // leading positions left out
    // A model with fp16 weights on the GPU: the backward passes' multiplies take fp16 inputs, as its forward
    // passes' do (over twice as fast; about 1e-4 relative off, less than a lens saved in fp16 rounds). Otherwise, and
    // with false, float32.
    bool fp16 = true;
    // A file to resume from and to save progress to (at most every checkpoint_seconds, and at the end). It must come
    // from the same model, options and first prompts; otherwise fitting throws. Fitting leaves the file in place.
    std::string checkpoint;
    double checkpoint_seconds = 300;
    // Called after each prompt: prompts done (the skipped too) out of all.
    std::function<void(int64_t done, int64_t total)> progress;
    JacobianLensReport* report = nullptr;  // if set, filled in, also when fitting throws for want of usable prompts
};

// Fit a lens on prompts. Prompts with no valid position (at most skip_first + 1 tokens), or whose Jacobian isn't
// finite, are left out (JacobianLensReport); throws std::invalid_argument if all are. Costs about d_model
// backward passes per prompt: use a GPU.
JacobianLens fit_jacobian_lens(const TransformerModel& model, const std::vector<Tokens>& prompts,
                               const JacobianLensOptions& options = {});

// Only some tokens' J-lens vectors, without fitting the whole lens: (layers, tokens, d_model), rows of W_U J_l, at
// one backward pass per token and prompt. Of `options`, checkpoint is not used.
Tensor jacobian_token_vectors(const TransformerModel& model, const std::vector<Tokens>& prompts,
                              const std::vector<int64_t>& token_ids, const JacobianLensOptions& options = {});

// The lens at position `pos`: each fitted layer's residual stream carried by J_l and decoded, then the model's own
// output (the last block's stage). Entries as logit_lens's; stages are named "L<block>".
std::vector<LensEntry> jacobian_lens(const TransformerModel& model, const JacobianLens& lens, const Tokens& tokens,
                                     int64_t pos, int64_t target = -1, int64_t k = 5);
// The hook points jacobian_lens reads, and the same from activations already taken, row `row` of each.
std::vector<std::string> jacobian_lens_hook_points(const TransformerModel& model, const JacobianLens& lens);
std::vector<LensEntry> jacobian_lens_from(const TransformerModel& model, const JacobianLens& lens,
                                          const ActivationCache& cache, int64_t row, int64_t target = -1,
                                          int64_t k = 5);

}  // namespace tfi

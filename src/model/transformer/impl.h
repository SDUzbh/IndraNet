// Shared transformer operations, hook names and parameter names. Internal.
#pragma once

#include <charconv>
#include <cstdint>
#include <format>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "backend/backend.h"
#include "core/gemm.h"
#include "support/vmath.h"
#include "tfi/transformer.h"

namespace tfi::detail {

inline void hook(const Hooks* hooks, const std::string& name, Tensor& act) {
    if (hooks) hooks->run(name, act);
}

inline std::string layer_prefix(int64_t layer) { return std::format("blocks.{}.", layer); }

// A named block hook, or -1 for the embedding and final hooks.
inline int64_t hook_layer(std::string_view name) {
    if (!name.starts_with("blocks.")) return -1;
    int64_t layer;
    const char* end = name.data() + name.size();
    const auto parsed = std::from_chars(name.data() + 7, end, layer);
    return parsed.ec == std::errc{} && parsed.ptr != end && *parsed.ptr == '.' ? layer : -1;
}

// Selected activation or output rows, optionally heads first.
Tensor take_rows(const Tensor& a, int64_t offset, int64_t n, const std::vector<int64_t>* pick, bool heads);

// Unembedding takes normalized rows. Preserve the original weight format for a selected vocabulary.
Weight select_unembedding(const Weight& w, const Tokens& tokens);

// Raw logits, before the common softcap below. Ordinary and selected products use linear's direct
// dots for short inputs. A chunk of a larger matrix product must stay on GEMM even for its tail.
enum class Unembed { automatic, gemm };
inline Tensor unembed_cpu(const Tensor& x, const Weight& w, Unembed mode = Unembed::automatic) {
    return mode == Unembed::gemm ? linear_gemm(x, w) : linear(x, w);
}

// The enclosing pass owns submission and input precision (always FP32 for readouts and gradients).
inline float* record_unembed(Gpu::Seq& seq, int src, int dst, int64_t rows, const Weight& w) {
    float* logits = seq.reserve(dst, rows * w.shape[0]);
    seq.linear(src, dst, rows, w, nullptr);
    return logits;
}

// The final logit softcap (ModelConfig::final_logit_softcap), in place: logits = cap * tanh(logits / cap). Nothing
// without one.
inline void final_softcap_(const ModelConfig& c, float* logits, int64_t n) {
    if (!c.final_logit_softcap) return;
    const float cap = static_cast<float>(*c.final_logit_softcap);
    for (int64_t i = 0; i < n; ++i) logits[i] = cap * vm::tanh(logits[i] / cap);
}
inline void final_softcap_(const ModelConfig& c, Tensor& logits) { final_softcap_(c, logits.ptr(), logits.numel()); }
// The gradient dl on softcapped logits taken back through the cap: logits = cap * tanh(raw / cap), so
// d/draw = 1 - (logits / cap)^2. dl must have the logits' shape.
inline void final_softcap_grad_(const ModelConfig& c, const Tensor& logits, Tensor& dl) {
    if (dl.shape != logits.shape)
        throw std::invalid_argument(std::format("dlogits must have the logits' shape {}, got {}",
                                                shape_str(logits.shape), shape_str(dl.shape)));
    if (!c.final_logit_softcap) return;
    const float cap = static_cast<float>(*c.final_logit_softcap);
    for (int64_t i = 0; i < dl.numel(); ++i) {
        const float th = logits.data[i] / cap;
        dl.data[i] *= 1.f - th * th;
    }
}

// An intervention checked against an activation at hook point `name` of `rows` positions of `width` values each:
// the positions it edits (listed, from 0; or all), the span's length, how its values are laid out and, for a
// projection, its basis's columns. Throws std::invalid_argument when it does not fit (or the hook point is
// hook_pattern).
struct ResolvedEdit {
    std::vector<int64_t> rows;  // empty: every position
    int64_t length = 0;
    // none: a projection's targets, 0 (Gpu::Seq::edit takes the others, numbered as here)
    enum Values { one, span, per_row, none } values = one;
    int64_t k = 0;                                          // Op::project: the basis's columns
};
ResolvedEdit resolve_edit(const Intervention& e, const std::string& name, int64_t rows, int64_t width);

// The attention weights masks knock out (Intervention::mask) in one segment of a pass, positions start ..
// start + len - 1, H heads: (the segment's row, head, keys k0 .. k1 - 1), keys up to the row's own position only.
// Throws std::invalid_argument for a bad mask (spans out of order, a head out of range).
struct MaskedKeys {
    int64_t row, head, k0, k1;
};
void masked_keys(const Intervention& mask, int64_t start, int64_t len, int64_t H, std::vector<MaskedKeys>& out);
// Every mask at hook point `name` (a layer's attn.hook_pattern) for segment `segment` of the pass.
std::vector<MaskedKeys> masked_keys(const Hooks* hooks, const std::string& name, int64_t segment, int64_t start,
                                    int64_t len, int64_t H);

// Whether a hook point's activation is (heads, rows, D): attn.hook_q, hook_k, hook_v.
inline bool heads_first_hook(const std::string& name) {
    return name.ends_with("attn.hook_q") || name.ends_with("attn.hook_k") || name.ends_with("attn.hook_v");
}

// TransformerModel::run_with_gradients on the GPU (gpu_lowering.cpp), where a single pass of the tokens would go there
// (placement.h: gradients_go_to_gpu); false, nothing done, otherwise. grad.cpp asks it first.
bool gradients_on_gpu(const TransformerModel& m, const Tokens& tokens,
                      const std::function<Tensor(const Tensor&)>& dlogits, ActivationCache& grads,
                      const NameFilter& filter, ActivationCache* acts, const Hooks* hooks, Tensor& logits,
                      bool last_only);

// TransformerModel::pull_back on the GPU (gpu_lowering.cpp), where placement.h sends it (pull_back_gpu); false, nothing
// done, otherwise. `scale` is per position.
bool pull_back_on_gpu(const TransformerModel& m, const Tokens& tokens, const Tensor& U, int64_t first, int64_t last,
                      const std::vector<int64_t>& layers, float scale, std::vector<Tensor>& into,
                      const PullBackOptions& opt);

// Names of a block's hook points and parameters, by index (`using namespace detail::names` brings them in).
namespace names {

// A block's hook points, in the order of TransformerModel::hook_names_.
enum HookPoint {
    kHookResidPre,
    kHookAttnIn,
    kHookAttnOut,
    kHookMlpIn,
    kHookMlpOut,
    kHookResidMid,
    kHookResidPost,
    kHookQ,
    kHookK,
    kHookV,
    kHookPattern,
    kHookZ,
    kHookPre,
    kHookUp,
    kHookPost,
    kHookPoints
};
inline constexpr const char* kHookSuffix[kHookPoints] = {
    "hook_resid_pre",    "hook_attn_in",    "hook_attn_out", "hook_mlp_in",  "hook_mlp_out",
    "hook_resid_mid",    "hook_resid_post", "attn.hook_q",   "attn.hook_k",  "attn.hook_v",
    "attn.hook_pattern", "attn.hook_z",     "mlp.hook_pre",  "mlp.hook_up", "mlp.hook_post"};
// A block's parameters, in the order of TransformerModel::param_names_.
enum Param {
    kParamQ,
    kParamK,
    kParamV,
    kParamO,
    kParamUp,
    kParamGate,
    kParamDown,
    kParamLn1,
    kParamLn1Post,
    kParamLn2,
    kParamLn2Post,
    kParamQNorm,
    kParamKNorm,
    kParams
};
inline constexpr const char* kParamPrefix[kParams] = {
    "attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj", "mlp.up",      "mlp.gate",   "mlp.down",
    "ln1",         "ln1_post",    "ln2",         "ln2_post",    "attn.q_norm", "attn.k_norm"};

}  // namespace names
}  // namespace tfi::detail

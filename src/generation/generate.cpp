#include "tfi/generate.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

#include "generation/sampling.h"
#include "generation/trace.h"
#include "tfi/runtime.h"

namespace tfi {

// Through a DecodeRuntime (runtime.cpp), which also speculates.
Tokens generate(const TransformerModel& model, const Tokens& prompt, const GenerateOptions& options, const Hooks* hooks,
                std::vector<TraceStep>* trace) {
    DecodeRuntime runtime(model, prompt, options, hooks, trace);
    Tokens out;
    while (const std::optional<int64_t> t = runtime.next()) {
        out.push_back(*t);
        if (options.on_token && !options.on_token(*t)) break;
    }
    if (options.kv_clamped) *options.kv_clamped = runtime.kv_clamped();
    return out;
}

std::vector<Tokens> generate_batch(const TransformerModel& model, const std::vector<Tokens>& prompts,
                                   const GenerateOptions& options, const std::vector<const Hooks*>& hooks,
                                   std::vector<std::vector<TraceStep>>* traces) {
    const size_t n = prompts.size();
    if (!hooks.empty() && hooks.size() != n)
        throw std::invalid_argument("generate_batch: hooks must be empty or one per prompt");
    if (options.on_token)
        throw std::invalid_argument(
            "generate_batch: on_token is not used here; give generate() one prompt to follow it");
    if (options.speculative.draft_tokens > 0)
        throw std::invalid_argument(
            "generate_batch: speculative decoding is not supported here; give generate() one prompt for it");
    if (traces && options.trace.attention_top > 0)
        throw std::invalid_argument(
            "generate_batch: a trace's attention needs each sequence's pattern; use generate() for that");
    for (const Tokens& p : prompts)
        if (p.empty()) throw std::invalid_argument("generate_batch needs every prompt to have at least one token");
    std::vector<Sampler> samplers;
    for (size_t i = 0; i < n; ++i) {
        GenerateOptions o = options;
        o.seed = options.seed + i;
        samplers.emplace_back(o);
    }
    const detail::StopRules stop(model, options);
    std::vector<Tokens> out(n);
    if (options.kv_clamped) *options.kv_clamped = 0;
    if (n == 0 || options.max_new_tokens == 0) return out;

    // Each sequence's hooks and its trace's captures: the batched pass runs them on its rows only (its
    // interventions as the pass's own, on the GPU there).
    std::vector<Hooks> own(n);
    std::vector<std::optional<detail::TraceRecorder>> recs(n);
    std::vector<const Hooks*> per(n, nullptr);
    for (size_t i = 0; i < n; ++i) {
        if (!hooks.empty() && hooks[i]) own[i].extend(*hooks[i]);
        if (traces) {
            recs[i].emplace(model, options.trace);
            recs[i]->attach(own[i]);
        }
        if (!own[i].empty()) per[i] = &own[i];
    }
    if (traces) traces->assign(n, {});

    KVBatch batch(static_cast<int64_t>(n));
    {  // each sequence's prompt and the tokens it may generate: its region of the GPU copy, sized once
        std::vector<int64_t> room;
        for (const Tokens& p : prompts) room.push_back(std::ssize(p) + options.max_new_tokens);
        batch.reserve(std::move(room));
    }
    std::vector<Tokens> step = prompts;
    for (;;) {
        if (std::ranges::all_of(step, [](const Tokens& t) { return t.empty(); })) {
            if (options.kv_clamped)
                for (int64_t i = 0; i < batch.size(); ++i) *options.kv_clamped += batch[i].clamped();
            return out;
        }
        const std::vector<Tensor> logits = model.forward_cached(step, batch, per, nullptr, /*last_only=*/true);
        for (size_t i = 0; i < n; ++i) {
            if (step[i].empty()) continue;
            const Tensor& lg = logits[i];
            const int64_t t = samplers[i](lg.data);
            if (traces) (*traces)[i].push_back(recs[i]->step(lg.data, t, batch[static_cast<int64_t>(i)].size() - 1));
            out[i].push_back(t);
            const bool more = !stop.done(t, std::ssize(out[i]));
            step[i] = more ? Tokens{t} : Tokens{};
        }
    }
}

}  // namespace tfi

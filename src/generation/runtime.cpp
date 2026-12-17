#include "tfi/runtime.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>

#include "generation/sampling.h"
#include "generation/speculative.h"
#include "generation/trace.h"

namespace tfi {

struct DecodeRuntime::Impl {
    const TransformerModel& model;
    const Tokens prompt;
    const GenerateOptions o;
    const Hooks* user;
    std::vector<TraceStep>* trace;
    Sampler sample;
    const detail::StopRules stop;
    std::optional<detail::TraceRecorder> rec;
    Hooks plain;
    PromptCache* const pc;
    bool took = false;  // prompt cache handed to this session
    KVCache cache;
    Tokens ctx;
    int64_t emitted = 0;
    bool started = false, finished = false;
    std::optional<detail::Speculative> speculative;

    Impl(const TransformerModel& m, const Tokens& t, const GenerateOptions& options, const Hooks* hooks,
         std::vector<TraceStep>* tr)
        : model(m), prompt(t), o(options), user(hooks), trace(tr), sample(o), stop(m, o), pc(o.prompt_cache), ctx(t) {
        if (prompt.empty()) throw std::invalid_argument("generate needs a prompt of at least one token");
        if (pc && user)
            for (const std::string& n : model.hook_names())
                if (user->changes(n))
                    throw std::invalid_argument(
                        "generate: a prompt cache can't be used with hooks that edit activations (" + n +
                        "): they change the keys and values");
        if (o.speculative.stats) *o.speculative.stats = {};
        if (o.max_new_tokens == 0) {
            finished = true;
            return;
        }
        if (trace) rec.emplace(model, o.trace);
        if (o.speculative.draft_tokens > 0)
            speculative.emplace(model, o, user, ctx, cache, sample, stop, rec ? &*rec : nullptr);
    }
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    std::optional<int64_t> next() {
        if (finished) return std::nullopt;
        try {
            int64_t t;
            if (!started) t = first_token();
            else if (speculative) t = speculative->advance(emitted, trace);
            else t = plain_token({ctx.back()});
            started = true;
            ctx.push_back(t);
            ++emitted;
            finished = stop.done(t, emitted);
            if (speculative && o.speculative.stats) *o.speculative.stats = speculative->stats();
            return t;
        } catch (...) {
            finished = true;  // a hook or the model failed partway: nothing to continue from
            throw;
        }
    }

    // The cache back to the prompt cache, holding the text so far: positions [0, n) are ctx's first n tokens (a
    // pass's later rows, for tokens not yet delivered, are dropped).
    ~Impl() {
        if (!took) return;
        try {
            const int64_t n = std::min<int64_t>(cache.size(), std::ssize(ctx));
            cache.truncate(n);
            pc->kv = std::move(cache);
            pc->tokens.assign(ctx.begin(), ctx.begin() + n);
        } catch (...) { pc->clear(); }
    }

    // The hooks of a pass without speculation: the caller's as they are now, and the trace.
    const Hooks* plain_pass() {
        plain = Hooks();
        if (user) plain.extend(*user);
        if (rec) rec->attach(plain);
        return plain.empty() ? nullptr : &plain;
    }

    // The prompt's pass, the same with and without speculation. With a prompt cache, from its keys and values for the
    // longest prefix the prompt shares with its text, but at least the last token.
    int64_t first_token() {
        int64_t from = 0;
        if (pc) {
            if (pc->model != &model) pc->clear();
            const int64_t most = std::min<int64_t>({std::ssize(pc->tokens), pc->kv.size(), std::ssize(prompt) - 1});
            while (from < most && pc->tokens[from] == prompt[from]) ++from;
            cache = std::move(pc->kv);
            pc->kv = KVCache();
            pc->tokens.clear();
            pc->model = &model;
            pc->reused = from;
            took = true;
            cache.truncate(from);
        }
        const int64_t t = from ? plain_token(Tokens(prompt.begin() + from, prompt.end())) : plain_token(prompt);
        if (rec && speculative) rec->all_rows = true;
        return t;
    }

    int64_t plain_token(const Tokens& input) {
        const Tensor logits = model.forward_cached(input, cache, plain_pass(), /*last_only=*/true);
        const int64_t t = sample(logits.data);
        if (trace) trace->push_back(rec->step(logits.data, t, cache.size() - 1));
        return t;
    }
};

DecodeRuntime::DecodeRuntime(const TransformerModel& model, const Tokens& prompt, const GenerateOptions& options,
                             const Hooks* hooks, std::vector<TraceStep>* trace)
    : impl_(std::make_unique<Impl>(model, prompt, options, hooks, trace)) {}
DecodeRuntime::~DecodeRuntime() = default;
std::optional<int64_t> DecodeRuntime::next() { return impl_->next(); }
int64_t DecodeRuntime::kv_clamped() const { return impl_->cache.clamped(); }

}  // namespace tfi

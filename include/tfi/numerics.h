// What limited precision did to a computation, and how to say it: the counts the engine's parts report (fp16 work
// that had to be done in float32, values cut off, input left out) and one wording of each for every caller.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tfi {

// GPU work with fp16 multiplies (a model with fp16 weights): runs, and those of them done in float32 instead because a
// value was beyond fp16's range. Their results are right, but they took longer. (A run is one submission, from a
// single layer's multiplies to a whole pass, so this tells whether and roughly how often, not the time it cost.)
struct HalfCounts {
    int64_t runs = 0, fell_back = 0;
    HalfCounts& operator+=(const HalfCounts& o) {
        runs += o.runs;
        fell_back += o.fell_back;
        return *this;
    }
    HalfCounts operator-(const HalfCounts& o) const { return {runs - o.runs, fell_back - o.fell_back}; }
};

struct NumericReport {
    HalfCounts half;         // TransformerModel::half_counts, HalfWatch (tfi/transformer.h)
    int64_t kv_clamped = 0;  // KVCache::clamped: the output may differ
    int64_t left_out = 0;    // JacobianLensReport::non_finite: prompts not used
};
// How the caller's user asks for float32: to avoid slow fallbacks, and to keep a KV cache's values.
struct NumericAdvice {
    std::string faster, exact;
};
struct NumericMessage {
    bool warning;  // the result may differ, or leaves something out; otherwise a note: only the time is affected
    std::string text;
};
std::vector<NumericMessage> numeric_messages(const NumericReport& report, const NumericAdvice& advice);

}  // namespace tfi

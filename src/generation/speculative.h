// Speculative passes after the prompt. Session state is borrowed from DecodeRuntime.
#pragma once

#include <memory>

#include "tfi/generate.h"

namespace tfi::detail {

class StopRules;
struct TraceRecorder;

class Speculative {
  public:
    Speculative(const TransformerModel& model, const GenerateOptions& options, const Hooks* hooks,
                const Tokens& context, KVCache& cache, Sampler& sample, const StopRules& stop, TraceRecorder* rec);
    ~Speculative();

    // Confirm one token, repairing mispredicted edits before returning it.
    int64_t advance(int64_t emitted, std::vector<TraceStep>* trace);
    const SpeculativeStats& stats() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tfi::detail

#include "tfi/numerics.h"

#include <format>

namespace tfi {

std::vector<NumericMessage> numeric_messages(const NumericReport& r, const NumericAdvice& advice) {
    std::vector<NumericMessage> out;
    if (r.left_out)
        out.push_back(
            {true, std::format("prompts left out because their Jacobian has a NaN or an infinity: {}", r.left_out)});
    if (r.kv_clamped)
        out.push_back({true, std::format("{} numbers in the KV cache were beyond fp16's range and were cut off at "
                                         "+-65504, so the output may differ from the model's; {} keeps them",
                                         r.kv_clamped, advice.exact)});
    if (r.half.fell_back)
        out.push_back({false, std::format("{} of {} GPU runs had values beyond fp16's range and were done in float32: "
                                          "the results are right, but took longer{}",
                                          r.half.fell_back, r.half.runs,
                                          2 * r.half.fell_back > r.half.runs
                                              ? std::format("; {} is probably faster", advice.faster)
                                              : "")});
    return out;
}

}  // namespace tfi

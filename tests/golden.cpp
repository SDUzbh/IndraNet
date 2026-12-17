// Compare the C++ forward pass with a PyTorch reference written by indranet.export.export_reference.
//
//   tfi_golden model.safetensors reference.safetensors [tolerance] [fp16]
//
// Checks the logits and every cached activation, and, when the reference was written with a
// metric, every hook point's gradient of it (PyTorch autograd vs. tfi's backward pass), and, when written with
// `jacobian`, the Jacobian lens's matrices. A reference
// with "partial" in its metadata checks only the tensors it holds. The tolerance is relative to each tensor's largest
// magnitude. With fp16 the model is loaded with WeightFormat::fp16. Exit code 0 means everything matched.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "tfi/analysis.h"
#include "tfi/jlens.h"
#include "tfi/json.h"
#include "tfi/transformer.h"
#include "tfi/safetensors.h"

using namespace tfi;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s model.safetensors reference.safetensors [tolerance] [fp16]\n", argv[0]);
        return 2;
    }
    const float tol = argc > 3 ? std::strtof(argv[3], nullptr) : 1e-4f;
    try {
        const bool fp16 = argc > 4 && std::string(argv[4]) == "fp16";
        const TransformerModel model = TransformerModel::load(argv[1], fp16 ? WeightFormat::fp16 : WeightFormat::fp32);
        const SafeTensors ref = load_safetensors(argv[2]);
        const IntTensor& tok = ref.int_tensors.at("tokens");
        ActivationCache cache;
        cache["logits"] = model.run_with_cache(tok.data, cache);
        // Gradients go in the same map under "grad.<hook>"; activations keep their bare names.
        if (auto meta = ref.metadata.find("metric"); meta != ref.metadata.end()) {
            const json::Value m = json::parse(meta->second);
            ActivationCache grads;
            metric_gradients(model, tok.data, static_cast<int64_t>(m.array.at(0).as_number()),
                             static_cast<int64_t>(m.array.at(1).as_number()),
                             static_cast<int64_t>(m.array.at(2).as_number()), grads);
            for (auto& [name, t] : grads) cache["grad." + name] = std::move(t);
        }
        // The Jacobian lens fitted on this one sequence, "jac.<layer>".
        if (auto meta = ref.metadata.find("jacobian"); meta != ref.metadata.end()) {
            JacobianLensOptions opt;
            opt.skip_first = std::stoll(meta->second);
            const JacobianLens lens = fit_jacobian_lens(model, {tok.data}, opt);
            for (size_t i = 0; i < lens.layers.size(); ++i)
                cache["jac." + std::to_string(lens.layers[i])] = lens.J[i].to_tensor();
        }

        int failures = 0, checked = 0;
        for (const auto& kv : ref.tensors) {
            std::string name = kv.first;
            if (name.starts_with("cache.")) name = name.substr(6);
            auto it = cache.find(name);
            if (it == cache.end()) {
                std::printf("MISSING  %s (in reference, not produced by tfi)\n", name.c_str());
                ++failures;
                continue;
            }
            ++checked;
            if (it->second.shape != kv.second.shape) {
                std::printf("SHAPE    %s: tfi %s vs reference %s\n", name.c_str(), shape_str(it->second.shape).c_str(),
                            shape_str(kv.second.shape).c_str());
                ++failures;
                continue;
            }
            const float diff = max_abs_diff(it->second, kv.second);
            const float rel = diff / std::max(1e-6f, max_abs(kv.second));
            if (!(rel <= tol)) {
                std::printf("DIFF     %s: max abs diff %.3g (relative %.3g)\n", name.c_str(), diff, rel);
                ++failures;
            }
        }
        // A partial reference (e.g. a Hugging Face model's logits and residual stream) checks only what it has.
        const bool partial = ref.metadata.contains("partial");
        for (const auto& [name, t] : cache) {
            if (partial) break;
            const bool bare = name == "logits" || name.starts_with("grad.") || name.starts_with("jac.");
            const std::string key = bare ? name : "cache." + name;
            if (!ref.tensors.contains(key)) {
                std::printf("EXTRA    %s (produced by tfi, not in reference)\n", name.c_str());
                ++failures;
            }
        }
        std::printf("%s: %d tensors checked, %d problems\n", failures ? "FAIL" : "OK", checked, failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}

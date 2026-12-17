// tfi_bench: times the engine's main workloads on one model, for comparing builds, devices, precisions and
// machines. Uses only the public API, so it runs on whatever backends the library was built with.
// Build it after `make` with `make -C tools/bench`, or:
//   c++ -O2 -std=c++20 -Iinclude -pthread -DTFI_USE_ACCELERATE -DACCELERATE_NEW_LAPACK tools/bench/bench.cpp build/libtfi.a \
//       -framework Accelerate -framework Metal -framework MetalPerformanceShaders -framework Foundation -o build/tfi_bench
//
//   build/tfi_bench MODEL [--fp16 | --fp32] [--device cpu|both|gpu] [--threads N] [--only a,b] [--skip a,b]
//                   [--quick] [--warmup] [--json FILE]
//
// Each workload prints one line (milliseconds; a mean over its repeats); --json also writes every result with the
// model's shape and the settings. Tokens are random (seeded), so results don't depend on a tokenizer. Workloads run in
// the order listed by --list: "loop_cold" first, before anything else has started the GPU, as a fresh process (a
// Python script, a one-off CLI call) meets it. --warmup runs every other workload once untimed first (so that a
// workload run alone isn't timed with the GPU's start-up; the tuner uses it).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "tfi/analysis.h"
#include "tfi/batch.h"
#include "tfi/device.h"
#include "tfi/generate.h"
#include "tfi/transformer.h"

using namespace tfi;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

// T random token ids, seeded: the same for every run, and away from the vocabulary's first (often special) ids.
Tokens random_tokens(const TransformerModel& m, int64_t T, uint64_t seed) {
    std::mt19937_64 g(seed);
    const int64_t lo = std::min<int64_t>(10, m.cfg().vocab_size - 1);
    const uint64_t span = static_cast<uint64_t>(std::max<int64_t>(1, std::min<int64_t>(m.cfg().vocab_size - lo, 20000)));
    Tokens t(static_cast<size_t>(T));
    for (int64_t& x : t) x = lo + static_cast<int64_t>(g() % span);
    return t;
}

std::vector<Tokens> random_prompts(const TransformerModel& m, int n, int64_t T, uint64_t seed) {
    std::vector<Tokens> ps;
    for (int i = 0; i < n; ++i) ps.push_back(random_tokens(m, T, seed + static_cast<uint64_t>(i)));
    return ps;
}

// A clean / corrupted pair differing in one token, a third of the way in.
std::pair<Tokens, Tokens> patch_pair(const TransformerModel& m, int64_t T) {
    Tokens clean = random_tokens(m, T, 5), corrupt = clean;
    const size_t at = static_cast<size_t>(T / 3);
    corrupt[at] = clean[at] + 1 < m.cfg().vocab_size ? clean[at] + 1 : clean[at] - 1;
    return {clean, corrupt};
}

struct Result {
    std::string name;
    double ms;    // per repeat
    int repeats;
    std::string per;  // what ms is per: "run", "prompt", "token", "step"
    double per_ms;    // ms per `per`
};

struct Workload {
    std::string name;
    std::string what;
    bool slow;  // left out by --quick
    // Runs the workload once and returns how many `per` units it did (prompts, tokens, ...), 1 for a whole run.
    std::function<double(const TransformerModel&)> run;
    std::string per = "run";
    int repeats = 1;
    bool warm = false;  // run once untimed first
};

std::vector<Workload> workloads() {
    auto rwc = [](const TransformerModel& m, const Tokens& t, NameFilter f) {
        ActivationCache c;
        m.run_with_cache(t, c, std::move(f));
    };
    auto resid_post = [](const std::string& n) { return n.ends_with("hook_resid_post"); };
    std::vector<Workload> w;
    w.push_back({"loop_cold", "16 prompts of 128 tokens, one at a time, resid_post cached, in a fresh process", false,
                 [=](const TransformerModel& m) {
                     for (const Tokens& p : random_prompts(m, 16, 128, 100)) rwc(m, p, resid_post);
                     return 16.0;
                 },
                 "prompt"});
    w.push_back({"forward_first", "first forward pass of 256 tokens after loop_cold (pays the GPU's start-up)", false,
                 [](const TransformerModel& m) {
                     m.forward(random_tokens(m, 256, 1));
                     return 1.0;
                 }});
    for (int64_t T : {1, 16, 64, 256, 1024})
        w.push_back({std::format("forward_{}", T), std::format("forward pass of {} token{}, all logits", T, T == 1 ? "" : "s"), false,
                     [T](const TransformerModel& m) {
                         m.forward(random_tokens(m, T, 2));
                         return 1.0;
                     },
                     "run", 3, true});
    w.push_back({"forward_last_128", "forward pass of 128 tokens, last row's logits only", false,
                 [](const TransformerModel& m) {
                     KVCache c;
                     m.forward_cached(random_tokens(m, 128, 2), c, nullptr, /*last_only=*/true);
                     return 1.0;
                 },
                 "run", 3, true});
    w.push_back({"cache_all_256", "run_with_cache of 256 tokens, every hook point", false,
                 [=](const TransformerModel& m) {
                     rwc(m, random_tokens(m, 256, 3), nullptr);
                     return 1.0;
                 },
                 "run", 2, true});
    w.push_back({"cache_resid_256", "run_with_cache of 256 tokens, resid_post only", false,
                 [=](const TransformerModel& m) {
                     rwc(m, random_tokens(m, 256, 3), resid_post);
                     return 1.0;
                 },
                 "run", 3, true});
    w.push_back({"steer_256", "forward pass of 256 tokens, a hook adding a vector to every layer's resid_post", false,
                 [](const TransformerModel& m) {
                     const std::vector<float> v(static_cast<size_t>(m.cfg().d_model), 0.01f);
                     Hooks h;
                     h.add_filter([](const std::string& n) { return n.ends_with("hook_resid_post"); },
                                  [&v](const std::string&, Tensor& a) {
                                      const int64_t d = std::ssize(v);
                                      for (int64_t r = 0; r < a.shape[0]; ++r)
                                          for (int64_t j = 0; j < d; ++j) a.data[r * d + j] += v[j];
                                  });
                     m.forward(random_tokens(m, 256, 2), &h);
                     return 1.0;
                 },
                 "run", 3, true});
    w.push_back({"zero_heads_256", "forward pass of 256 tokens, a hook zeroing head 0 in every layer's hook_z", false,
                 [](const TransformerModel& m) {
                     Hooks h;
                     h.add_filter([](const std::string& n) { return n.ends_with("attn.hook_z"); },
                                  [](const std::string&, Tensor& z) {  // (T, H, D)
                                      const int64_t H = z.shape[1], D = z.shape[2];
                                      for (int64_t t = 0; t < z.shape[0]; ++t)
                                          std::fill_n(z.ptr() + t * H * D, D, 0.f);
                                  });
                     m.forward(random_tokens(m, 256, 2), &h);
                     return 1.0;
                 },
                 "run", 3, true});
    w.push_back({"steer_edit_256", "steer_256 as an intervention", false,
                 [](const TransformerModel& m) {
                     Hooks h;
                     h.add_intervention([](const std::string& n) { return n.ends_with("hook_resid_post"); },
                                        Intervention::add(std::vector<float>(static_cast<size_t>(m.cfg().d_model), 0.01f)));
                     m.forward(random_tokens(m, 256, 2), &h);
                     return 1.0;
                 },
                 "run", 3, true});
    w.push_back({"zero_edit_256", "zero_heads_256 as an intervention", false,
                 [](const TransformerModel& m) {
                     Hooks h;
                     h.add_intervention([](const std::string& n) { return n.ends_with("attn.hook_z"); },
                                        Intervention::set_head(0, m.layer_cfg(0).head_dim()));
                     m.forward(random_tokens(m, 256, 2), &h);
                     return 1.0;
                 },
                 "run", 3, true});
    w.push_back({"loop_warm", "64 prompts of 128 tokens, one at a time, resid_post cached, GPU started", false,
                 [=](const TransformerModel& m) {
                     for (const Tokens& p : random_prompts(m, 64, 128, 100)) rwc(m, p, resid_post);
                     return 64.0;
                 },
                 "prompt"});
    w.push_back({"loop_stacked", "the same 64 prompts, 16 at a time in one pass (KVBatch), resid_post captured", false,
                 [=](const TransformerModel& m) {
                     const std::vector<Tokens> ps = random_prompts(m, 64, 128, 100);
                     Hooks h;
                     h.add_capture(resid_post, [](const std::string&, Tensor&) {});
                     for (size_t b = 0; b < ps.size(); b += 16) {
                         KVBatch kb(16);
                         m.forward_cached(std::vector<Tokens>(ps.begin() + b, ps.begin() + b + 16), kb, &h, true);
                     }
                     return 64.0;
                 },
                 "prompt"});
    w.push_back({"loop_short", "64 prompts of 16 tokens, one at a time, last row's logits, GPU started", false,
                 [=](const TransformerModel& m) {
                     for (const Tokens& p : random_prompts(m, 64, 16, 300)) {
                         KVCache c;
                         m.forward_cached(p, c, nullptr, true);
                     }
                     return 64.0;
                 },
                 "prompt"});
    w.push_back({"batch_short", "the same 64 short prompts through run_batch: last row's logits", false,
                 [=](const TransformerModel& m) {
                     run_batch(m, random_prompts(m, 64, 16, 300));
                     return 64.0;
                 },
                 "prompt"});
    w.push_back({"batch_cache", "the same 64 prompts through run_batch: every row's logits, resid_post at every row", false,
                 [=](const TransformerModel& m) {
                     BatchOptions o;
                     o.logits = BatchRows::all;
                     o.capture = resid_post;
                     run_batch(m, random_prompts(m, 64, 128, 100), o);
                     return 64.0;
                 },
                 "prompt"});
    w.push_back({"batch_last", "the same 64 prompts through run_batch: last row's logits, resid_post at the last row", false,
                 [=](const TransformerModel& m) {
                     BatchOptions o;
                     o.capture = resid_post;
                     o.capture_rows = BatchRows::last;
                     run_batch(m, random_prompts(m, 64, 128, 100), o);
                     return 64.0;
                 },
                 "prompt"});
    w.push_back({"lens_128", "logit lens at the last of 128 tokens", false,
                 [](const TransformerModel& m) {
                     logit_lens(m, random_tokens(m, 128, 4), 127, 50);
                     return 1.0;
                 },
                 "run", 3, true});
    w.push_back({"dla_128", "direct logit attribution at the last of 128 tokens", false,
                 [](const TransformerModel& m) {
                     direct_logit_attribution(m, random_tokens(m, 128, 4), 127, 50, 60);
                     return 1.0;
                 },
                 "run", 3, true});
    for (int64_t T : {32, 128}) {
        w.push_back({std::format("patch_resid_{}", T), std::format("exact patching, resid_pre, {} tokens", T), T > 32,
                     [T](const TransformerModel& m) {
                         const auto [clean, corrupt] = patch_pair(m, T);
                         patch_residual(m, clean, corrupt, "resid_pre", T - 1, 50, 60);
                         return 1.0;
                     }});
        w.push_back({std::format("patch_heads_{}", T), std::format("exact patching, heads, {} tokens", T), T > 32,
                     [T](const TransformerModel& m) {
                         const auto [clean, corrupt] = patch_pair(m, T);
                         patch_heads(m, clean, corrupt, T - 1, 50, 60);
                         return 1.0;
                     }});
    }
    for (int64_t steps : {1, 8})
        w.push_back({std::format("attribution_128_s{}", steps),
                     std::format("attribution patching, resid_pre, 128 tokens, {} step{}", steps, steps > 1 ? "s" : ""),
                     false, [steps](const TransformerModel& m) {
                         const auto [clean, corrupt] = patch_pair(m, 128);
                         attribution_patch_residual(m, clean, corrupt, "resid_pre", 127, 50, 60, steps);
                         return 1.0;
                     }});
    w.push_back({"ablation_64", "zero ablation of every head, 64 tokens", true, [](const TransformerModel& m) {
                     head_ablation(m, random_tokens(m, 64, 6), Ablation::Zero);
                     return 1.0;
                 }});
    w.push_back({"head_scores", "head pattern scores, 8 samples of 24 tokens", false, [](const TransformerModel& m) {
                     head_scores(m, 24, 8, 0);
                     return 1.0;
                 }});
    w.push_back({"generate", "64 tokens after a 128-token prompt, greedy", false,
                 [](const TransformerModel& m) {
                     GenerateOptions o;
                     o.max_new_tokens = 64;
                     o.stop_at_eos = false;
                     generate(m, random_tokens(m, 128, 7), o);
                     return 64.0;
                 },
                 "token"});
    w.push_back({"generate_batch", "8 sequences, 64 tokens each after 128, in one batch", false,
                 [](const TransformerModel& m) {
                     GenerateOptions o;
                     o.max_new_tokens = 64;
                     o.stop_at_eos = false;
                     generate_batch(m, random_prompts(m, 8, 128, 200), o);
                     return 64.0;
                 },
                 "step"});
    return w;
}

std::set<std::string> split_names(const std::string& s) {
    std::set<std::string> out;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, ',');)
        if (!x.empty()) out.insert(x);
    return out;
}

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if (static_cast<unsigned char>(c) < 0x20) o += std::format("\\u{:04x}", static_cast<int>(c));
        else o += c;
    }
    return o + "\"";
}

std::string machine_name() {
#ifdef __APPLE__
    char buf[256] = {};
    size_t n = sizeof buf - 1;
    if (sysctlbyname("machdep.cpu.brand_string", buf, &n, nullptr, 0) == 0) return buf;
#endif
    return "unknown";
}

const char* kUsage =
    "usage: tfi_bench MODEL [--fp16 | --fp32] [--device cpu|both|gpu] [--threads N]\n"
    "                 [--only a,b] [--skip a,b] [--quick] [--warmup] [--json FILE]\n"
    "       tfi_bench --list\n"
    "Times the engine's main workloads on one model (random tokens). --quick leaves out the slowest\n"
    "(exact patching of 128 tokens, ablation); --warmup runs each workload but the cold ones once untimed first;\n"
    "--json writes the results with the model's shape and settings.\n";

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.empty() || args[0] == "-h" || args[0] == "--help") {
        std::fputs(kUsage, args.empty() ? stderr : stdout);
        return args.empty() ? 2 : 0;
    }
    const std::vector<Workload> all = workloads();
    if (args[0] == "--list") {
        for (const Workload& w : all) std::printf("%-20s %s%s\n", w.name.c_str(), w.what.c_str(), w.slow ? " (slow)" : "");
        return 0;
    }
    try {
        std::string model, json, device = "both";
        std::set<std::string> only, skip;
        bool fp16 = false, fp32 = false, quick = false, warmup = false;
        for (size_t i = 0; i < args.size(); ++i) {
            const std::string& a = args[i];
            auto value = [&]() -> const std::string& {
                if (i + 1 >= args.size()) throw std::invalid_argument(a + " needs a value");
                return args[++i];
            };
            if (a == "--fp16") fp16 = true;
            else if (a == "--warmup") warmup = true;
            else if (a == "--fp32") fp32 = true;
            else if (a == "--quick") quick = true;
            else if (a == "--device") device = value();
            else if (a == "--threads") set_num_threads(std::stoi(value()));
            else if (a == "--only") only = split_names(value());
            else if (a == "--skip") skip = split_names(value());
            else if (a == "--json") json = value();
            else if (a.starts_with("--")) throw std::invalid_argument("unknown option " + a);
            else if (model.empty()) model = a;
            else throw std::invalid_argument("more than one model given: " + a);
        }
        if (model.empty()) throw std::invalid_argument("no model given");
        if (fp16 && fp32) throw std::invalid_argument("give --fp16 or --fp32, not both");
        for (const std::string& n : only)
            if (std::ranges::none_of(all, [&](const Workload& w) { return w.name == n; }))
                throw std::invalid_argument("no workload named '" + n + "' (see --list)");
        if (device == "cpu") set_device(Device::Cpu);
        else if (device == "both") set_device(Device::Both);
        else if (device == "gpu") set_device(Device::Gpu);
        else throw std::invalid_argument("--device must be cpu, both or gpu, got '" + device + "'");

        std::vector<Result> results;
        auto record = [&](Result r) {
            std::printf("%-20s %12.1f ms", r.name.c_str(), r.ms);
            if (r.per != "run") std::printf("   %10.2f ms/%s", r.per_ms, r.per.c_str());
            std::printf("\n");
            std::fflush(stdout);
            results.push_back(std::move(r));
        };
        const Clock::time_point t0 = Clock::now();
        const TransformerModel m = TransformerModel::load(model, fp16 ? WeightFormat::fp16 : WeightFormat::fp32);
        record({"load", ms_since(t0), 1, "run", ms_since(t0)});
        std::printf("# %s: %lld layers, d_model %lld, %.2fB parameters, %s weights, device %s, %d threads, %s\n",
                    model.c_str(), static_cast<long long>(m.cfg().n_layers), static_cast<long long>(m.cfg().d_model),
                    static_cast<double>(m.num_parameters()) / 1e9, fp16 ? "fp16" : "float32", device.c_str(),
                    num_threads(), machine_name().c_str());

        for (const Workload& w : all) {
            if ((!only.empty() && !only.contains(w.name)) || skip.contains(w.name) || (quick && w.slow && !only.contains(w.name)))
                continue;
            if (w.warm || (warmup && w.name != "loop_cold" && w.name != "forward_first")) w.run(m);
            double units = 0;
            const Clock::time_point t = Clock::now();
            for (int r = 0; r < w.repeats; ++r) units += w.run(m);
            const double total = ms_since(t);
            record({w.name, total / w.repeats, w.repeats, w.per, units > 0 ? total / units : 0});
        }

        if (!json.empty()) {
            std::ofstream f(json);
            if (!f) throw std::runtime_error("can't write " + json);
            f << "{\n  \"model\": " << json_str(model) << ",\n  \"layers\": " << m.cfg().n_layers
              << ",\n  \"d_model\": " << m.cfg().d_model << ",\n  \"parameters\": " << m.num_parameters()
              << ",\n  \"weights\": " << json_str(fp16 ? "fp16" : "float32") << ",\n  \"device\": " << json_str(device)
              << ",\n  \"threads\": " << num_threads() << ",\n  \"machine\": " << json_str(machine_name())
              << ",\n  \"results\": [\n";
            for (size_t i = 0; i < results.size(); ++i) {
                const Result& r = results[i];
                f << "    {\"name\": " << json_str(r.name) << ", \"ms\": " << std::format("{:.3f}", r.ms)
                  << ", \"repeats\": " << r.repeats << ", \"per\": " << json_str(r.per)
                  << ", \"per_ms\": " << std::format("{:.3f}", r.per_ms) << "}" << (i + 1 < results.size() ? "," : "")
                  << "\n";
            }
            f << "  ]\n}\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tfi_bench: %s\n\n%s", e.what(), kUsage);
        return 1;
    }
}

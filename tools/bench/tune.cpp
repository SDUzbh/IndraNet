// tfi_tune: searches the engine's settings (placement thresholds, batch sizes) on this machine and the given models,
// and writes the fastest values into the user's config file (~/.config/tfi/config.json), which the engine reads at
// start. Build it after `make` with `make -C tools/bench`.
//
//   build/tfi_tune MODEL... [--fp16] [--fp32] [--knobs a,b] [--quick] [--rounds N] [--from-defaults]
//                  [--overwrite] [--out FILE] [--dry-run] [--plan]
//
// How it searches. One setting at a time, in a fixed order, each with the earlier winners applied: it runs
// build/tfi_bench on the setting's workloads, as a fresh process per candidate value (the GPU's start-up then costs
// what it costs a new Python script; every workload but the cold-start ones runs once untimed first), in --rounds rounds that alternate the candidates' order, and keeps each
// workload's fastest time. A candidate wins if the geometric mean of its times against the current value's, over
// every model, precision and workload, is at least --min-gain (3%) faster and no workload is more than 5% slower.
// Otherwise the current value stays.
//
// What it writes. Only values that differ from the defaults, plus an "about" record (date, machine, models, and the
// keys the tuner set). A key in the file that the tuner did not set is a hand-set value: it is kept, and not tuned,
// unless --overwrite. --from-defaults starts from the defaults instead of the user's file (for a preset, with --out).
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "tfi/json.h"
#include "tfi/settings.h"

extern char** environ;

namespace fs = std::filesystem;
using namespace tfi;

namespace {

// A setting the tuner searches, the workloads that show its effect (per precision; none: not measured there), and
// its candidates: factors of the value in effect, or fixed values (the value in effect is always one).
struct Knob {
    std::string key;
    std::vector<std::string> fp16, fp32;
    std::vector<double> factors;
    std::vector<double> values;
};

const std::vector<Knob>& knobs() {
    static const std::vector<Knob> k = {
        // When a command starts the GPU: one-off prompts and the first pass after them.
        {"placement.gpu_min_work", {"loop_cold", "forward_first"}, {"loop_cold", "forward_first"}, {0.25, 0.5, 2, 4}, {}},
        // The rows from which batched passes use the GPU (small models; large ones go by the row work below).
        {"placement.gpu_min_rows",
         {"patch_resid_32", "patch_heads_32", "ablation_64", "attribution_128_s1"},
         {"patch_resid_32", "patch_heads_32", "ablation_64", "attribution_128_s1"},
         {0.25, 0.5, 2},
         {}},
        {"placement.gpu_row_work_fp16",
         {"loop_cold", "patch_resid_32", "patch_heads_32", "ablation_64"},
         {},
         {0.25, 0.5, 2, 4},
         {}},
        // Gradient passes multiply in float32 whatever the weights.
        {"placement.gpu_row_work_fp32",
         {"attribution_128_s1"},
         {"loop_cold", "patch_resid_32", "patch_heads_32", "ablation_64", "attribution_128_s1"},
         {0.25, 0.5, 2, 4},
         {}},
        {"placement.gpu_unembed_rows_fp32", {}, {"patch_heads_32", "ablation_64"}, {}, {64, 256, 1024, 1e9}},
        {"placement.decode_weights", {"generate"}, {"generate"}, {0.25, 0.5, 2, 4}, {}},
        {"patching.batch_rows", {"patch_resid_32"}, {"patch_resid_32"}, {0.25, 0.5, 2}, {}},
        {"patching.head_batch_rows", {"patch_heads_32"}, {"patch_heads_32"}, {0.25, 0.5, 2}, {}},
        {"patching.ablation_batch_rows", {"ablation_64"}, {"ablation_64"}, {0.25, 0.5, 2}, {}},
        {"patching.gradient_batch_rows",
         {"attribution_128_s1", "attribution_128_s8"},
         {"attribution_128_s1", "attribution_128_s8"},
         {0.25, 0.5, 2},
         {}},
    };
    return k;
}

// Workloads --quick leaves out: the slowest on large models.
const std::set<std::string> kSlow = {"ablation_64", "attribution_128_s8"};

struct Target {
    std::string model;
    bool fp16;
    std::string label() const { return fs::path(model).stem().string() + (fp16 ? " fp16" : " fp32"); }
};

using Values = std::map<std::string, double>;  // setting key -> value

std::string number(double v, bool integer) {
    return integer ? std::format("{}", static_cast<long long>(v)) : std::format("{}", v);
}

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += c;
    }
    return o + "\"";
}

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("can't read " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void write_file(const std::string& path, const std::string& text) {
    std::ofstream f(path);
    if (!f || !(f << text)) throw std::runtime_error("can't write " + path);
}

std::string user_file() {
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg) return std::string(xdg) + "/tfi/config.json";
    if (const char* home = std::getenv("HOME"); home && *home) return std::string(home) + "/.config/tfi/config.json";
    throw std::runtime_error("neither XDG_CONFIG_HOME nor HOME is set: give --out");
}

std::string machine_name() {
#ifdef __APPLE__
    char buf[256] = {};
    size_t n = sizeof buf - 1;
    if (sysctlbyname("machdep.cpu.brand_string", buf, &n, nullptr, 0) == 0) return buf;
#endif
    return "unknown";
}

std::string today() {
    const std::time_t t = std::time(nullptr);
    char buf[16];
    std::strftime(buf, sizeof buf, "%Y-%m-%d", std::localtime(&t));
    return buf;
}

// A config file's settings, flattened to "section.key", and the keys its "about" says the tuner set.
struct FileValues {
    Values values;
    std::set<std::string> tuned;
};

FileValues read_config(const std::string& path) {
    FileValues out;
    if (!fs::exists(path)) return out;
    const json::Value doc = json::parse(read_file(path));
    if (!doc.is_object()) throw std::runtime_error(path + ": expected a JSON object");
    for (size_t s = 0; s < doc.keys.size(); ++s) {
        const json::Value& body = doc.values[s];
        if (doc.keys[s] == "schema") continue;
        if (doc.keys[s] == "about") {
            if (const json::Value* t = body.is_object() ? body.find("tuned") : nullptr; t && t->is_array())
                for (const json::Value& k : t->array)
                    if (k.is_string()) out.tuned.insert(k.string);
            continue;
        }
        if (!body.is_object()) continue;  // the engine reports it
        for (size_t k = 0; k < body.keys.size(); ++k)
            if (body.values[k].is_number()) out.values[doc.keys[s] + "." + body.keys[k]] = body.values[k].number;
    }
    return out;
}

// A config file holding `values`, sections in the engine's order, with an optional "about" object (already JSON).
std::string config_json(const Values& values, const std::string& about) {
    std::string out = "{\n  \"schema\": 1";
    if (!about.empty()) out += ",\n  \"about\": " + about;
    std::string section;
    for (const Setting& s : settings()) {
        const auto it = values.find(s.key);
        if (it == values.end()) continue;
        const size_t dot = s.key.find('.');
        const std::string sec = s.key.substr(0, dot), name = s.key.substr(dot + 1);
        if (sec != section) {
            out += section.empty() ? ",\n" : "\n  },\n";
            out += std::format("  \"{}\": {{\n", sec);
            section = sec;
        } else {
            out += ",\n";
        }
        out += std::format("    \"{}\": {}", name, number(it->second, s.integer));
    }
    out += section.empty() ? "\n}\n" : "\n  }\n}\n";
    return out;
}

// Runs tfi_bench in a fresh process; the milliseconds of each workload.
class Bench {
public:
    Bench(std::string exe, std::string dir, std::optional<std::string> xdg)
        : exe_(std::move(exe)), dir_(std::move(dir)), xdg_(std::move(xdg)) {}

    std::map<std::string, double> run(const Target& t, const std::vector<std::string>& workloads, const Values& config) {
        const int id = runs_++;
        const std::string cfg = std::format("{}/config-{}.json", dir_, id), out = std::format("{}/result-{}.json", dir_, id),
                          log = std::format("{}/log-{}.txt", dir_, id);
        write_file(cfg, config_json(config, ""));
        std::string only;
        for (const std::string& w : workloads) only += (only.empty() ? "" : ",") + w;
        std::vector<std::string> args = {exe_, t.model, t.fp16 ? "--fp16" : "--fp32", "--warmup", "--only", only, "--json", out};
        std::vector<char*> argv;
        for (std::string& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        // The child's environment: ours, with TFI_CONFIG naming the candidate (and the user's file hidden with
        // --from-defaults).
        std::vector<std::string> env;
        for (char** e = environ; *e; ++e) {
            const std::string kv = *e;
            if (kv.starts_with("TFI_CONFIG=") || (xdg_ && kv.starts_with("XDG_CONFIG_HOME="))) continue;
            env.push_back(kv);
        }
        env.push_back("TFI_CONFIG=" + cfg);
        if (xdg_) env.push_back("XDG_CONFIG_HOME=" + *xdg_);
        std::vector<char*> envp;
        for (std::string& e : env) envp.push_back(e.data());
        envp.push_back(nullptr);

        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_addopen(&fa, 1, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        posix_spawn_file_actions_adddup2(&fa, 1, 2);
        pid_t pid = 0;
        const int rc = posix_spawn(&pid, exe_.c_str(), &fa, nullptr, argv.data(), envp.data());
        posix_spawn_file_actions_destroy(&fa);
        if (rc != 0) throw std::runtime_error(std::format("can't start {}: {}", exe_, std::strerror(rc)));
        int status = 0;
        while (waitpid(pid, &status, 0) < 0)
            if (errno != EINTR) throw std::runtime_error("waitpid failed");
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
            throw std::runtime_error(std::format("tfi_bench failed on {} (log: {})", t.label(), log));

        std::map<std::string, double> ms;
        const json::Value doc = json::parse(read_file(out));
        for (const json::Value& r : doc.at("results").array)
            if (const std::string& n = r.at("name").as_string(); std::ranges::find(workloads, n) != workloads.end())
                ms[n] = r.at("ms").as_number();  // not "load"
        for (const std::string& w : workloads)
            if (!ms.contains(w)) throw std::runtime_error(std::format("tfi_bench gave no {} (log: {})", w, log));
        return ms;
    }

private:
    std::string exe_, dir_;
    std::optional<std::string> xdg_;
    int runs_ = 0;
};

struct Options {
    std::vector<std::string> models;
    bool fp16 = false, fp32 = false, quick = false, from_defaults = false, overwrite = false, dry_run = false,
         plan = false;
    int rounds = 2;
    double min_gain = 0.03, max_loss = 0.05;
    std::set<std::string> only_knobs;
    std::string out, bench;
};

const char* kUsage =
    "usage: tfi_tune MODEL... [--fp16] [--fp32] [--knobs a,b] [--quick] [--rounds N] [--min-gain F]\n"
    "                [--from-defaults] [--overwrite] [--out FILE] [--dry-run] [--plan] [--bench EXE]\n"
    "Searches the engine's settings with tfi_bench on these models and writes the fastest values into the\n"
    "user's config file (~/.config/tfi/config.json, or --out). Precisions: --fp16, --fp32, or both if neither.\n"
    "  --knobs a,b      only these settings (full keys, or the part after the dot); --plan lists them\n"
    "  --quick          leave out the slowest workloads (ablation, 8-step attribution) and the settings only they show\n"
    "  --rounds N       times each candidate runs (alternating order; the fastest counts), default 2\n"
    "  --min-gain F     how much faster a candidate must be (geometric mean), default 0.03\n"
    "  --from-defaults  start from the defaults, not the user's file (for a preset, with --out)\n"
    "  --overwrite      tune and replace hand-set values too\n"
    "  --dry-run        print the file instead of writing it\n";

std::set<std::string> split(const std::string& s) {
    std::set<std::string> out;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, ',');)
        if (!x.empty()) out.insert(x);
    return out;
}

Options parse(const std::vector<std::string>& args, const std::string& argv0) {
    Options o;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto value = [&]() -> const std::string& {
            if (i + 1 >= args.size()) throw std::invalid_argument(a + " needs a value");
            return args[++i];
        };
        if (a == "--fp16") o.fp16 = true;
        else if (a == "--fp32") o.fp32 = true;
        else if (a == "--quick") o.quick = true;
        else if (a == "--from-defaults") o.from_defaults = true;
        else if (a == "--overwrite") o.overwrite = true;
        else if (a == "--dry-run") o.dry_run = true;
        else if (a == "--plan") o.plan = true;
        else if (a == "--rounds") o.rounds = std::stoi(value());
        else if (a == "--min-gain") o.min_gain = std::stod(value());
        else if (a == "--knobs") o.only_knobs = split(value());
        else if (a == "--out") o.out = value();
        else if (a == "--bench") o.bench = value();
        else if (a.starts_with("--")) throw std::invalid_argument("unknown option " + a);
        else o.models.push_back(a);
    }
    if (!o.fp16 && !o.fp32) o.fp16 = o.fp32 = true;
    if (o.rounds < 1) throw std::invalid_argument("--rounds must be at least 1");
    if (o.bench.empty()) o.bench = (fs::path(argv0).parent_path() / "tfi_bench").string();
    for (const std::string& k : o.only_knobs)
        if (std::ranges::none_of(knobs(), [&](const Knob& n) { return n.key == k || n.key.ends_with("." + k); }))
            throw std::invalid_argument("no tunable setting " + k + " (see --plan)");
    return o;
}

bool selected(const Options& o, const Knob& k) {
    if (o.only_knobs.empty()) return true;
    return std::ranges::any_of(o.only_knobs, [&](const std::string& s) { return k.key == s || k.key.ends_with("." + s); });
}

std::vector<std::string> workloads_for(const Options& o, const Knob& k, bool fp16) {
    std::vector<std::string> w;
    for (const std::string& n : fp16 ? k.fp16 : k.fp32)
        if (!o.quick || !kSlow.contains(n)) w.push_back(n);
    return w;
}

// The candidates for `k` around `current`, in range, whole numbers for whole-number settings, current first.
std::vector<double> candidates(const Knob& k, const Setting& s, double current) {
    std::vector<double> c = {current};
    std::vector<double> raw = k.values;
    for (double f : k.factors) raw.push_back(current * f);
    for (double v : raw) {
        if (s.integer) v = std::round(v);
        v = std::clamp(v, s.min, s.max);
        if (std::ranges::find(c, v) == c.end()) c.push_back(v);
    }
    return c;
}

struct Outcome {
    double value;
    double score;  // geometric mean of time ratios against the current value
    double worst;  // the largest ratio
};

int run(const Options& o) {
    // Our own settings: the defaults plus the user's file (or the defaults alone), never a TFI_CONFIG.
    if (std::getenv("TFI_CONFIG")) {
        std::fprintf(stderr, "note: TFI_CONFIG is set; the tuner ignores it (it overrides the tuned file when set)\n");
        unsetenv("TFI_CONFIG");
    }
    char tmpl[] = "/tmp/tfi_tune.XXXXXX";
    const char* dir = mkdtemp(tmpl);
    if (!dir) throw std::runtime_error("can't make a temporary directory");
    std::optional<std::string> xdg;
    if (o.from_defaults) {
        xdg = std::string(dir) + "/no-user-config";
        fs::create_directories(*xdg);
        setenv("XDG_CONFIG_HOME", xdg->c_str(), 1);
    }
    reload_settings();
    std::map<std::string, Setting> all;
    for (const Setting& s : settings()) all[s.key] = s;

    const std::string out = o.out.empty() ? (o.from_defaults ? std::string() : user_file()) : o.out;
    if (out.empty()) throw std::invalid_argument("--from-defaults writes a preset: give --out");
    // The file we update: its hand-set keys stay (and aren't tuned) unless --overwrite.
    const FileValues existing = read_config(out);
    std::set<std::string> hand_set;
    for (const auto& [k, v] : existing.values)
        if (!existing.tuned.contains(k) && !o.overwrite) hand_set.insert(k);

    std::vector<Target> targets;
    for (const std::string& m : o.models) {
        if (!fs::exists(m)) throw std::invalid_argument("no model file " + m);
        if (o.fp16) targets.push_back({m, true});
        if (o.fp32) targets.push_back({m, false});
    }

    std::vector<const Knob*> plan;
    for (const Knob& k : knobs()) {
        if (!selected(o, k)) continue;
        if (!all.contains(k.key)) throw std::logic_error("the engine has no setting " + k.key);
        const bool measured = std::ranges::any_of(targets, [&](const Target& t) { return !workloads_for(o, k, t.fp16).empty(); });
        std::string why;
        if (hand_set.contains(k.key)) why = "set by hand in " + out + " (--overwrite tunes it)";
        else if (!measured && !targets.empty()) why = "no workload for these precisions" + std::string(o.quick ? " with --quick" : "");
        if (o.plan || targets.empty()) {
            std::string c;
            for (double v : candidates(k, all[k.key], all[k.key].value)) c += (c.empty() ? "" : ", ") + number(v, all[k.key].integer);
            std::printf("%-34s now %-12s try %s\n", k.key.c_str(), number(all[k.key].value, all[k.key].integer).c_str(), c.c_str());
            std::string w16, w32;
            for (const std::string& w : workloads_for(o, k, true)) w16 += " " + w;
            for (const std::string& w : workloads_for(o, k, false)) w32 += " " + w;
            std::printf("%-34s fp16:%s\n%-34s fp32:%s\n", "", w16.empty() ? " -" : w16.c_str(), "",
                        w32.empty() ? " -" : w32.c_str());
            if (!why.empty()) std::printf("%-34s skipped: %s\n", "", why.c_str());
            continue;
        }
        if (!why.empty()) {
            std::printf("%-34s skipped: %s\n", k.key.c_str(), why.c_str());
            continue;
        }
        plan.push_back(&k);
    }
    if (o.plan) return 0;
    if (targets.empty()) throw std::invalid_argument("no model given");

    std::printf("tuning %zu settings on", plan.size());
    for (const Target& t : targets) std::printf(" [%s]", t.label().c_str());
    std::printf(", %d round%s; scratch files in %s\n\n", o.rounds, o.rounds > 1 ? "s" : "", dir);

    Bench bench(o.bench, dir, xdg);
    // The values every run starts from (over the user's file): the output file's, then this run's winners.
    Values chosen = existing.values;
    std::map<std::string, Outcome> outcomes;
    const auto start = std::chrono::steady_clock::now();
    for (const Knob* k : plan) {
        const Setting& s = all[k->key];
        const double current = chosen.contains(k->key) ? chosen[k->key] : s.value;
        const std::vector<double> cand = candidates(*k, s, current);
        std::printf("%s (now %s)\n", k->key.c_str(), number(current, s.integer).c_str());
        if (cand.size() < 2) {
            std::printf("  nothing to try\n\n");
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        // best[target][candidate][workload]: the fastest time over the rounds.
        std::vector<std::vector<std::map<std::string, double>>> best(targets.size(), std::vector<std::map<std::string, double>>(cand.size()));
        for (int r = 0; r < o.rounds; ++r)
            for (size_t ti = 0; ti < targets.size(); ++ti) {
                const std::vector<std::string> w = workloads_for(o, *k, targets[ti].fp16);
                if (w.empty()) continue;
                for (size_t j = 0; j < cand.size(); ++j) {
                    const size_t c = (j + static_cast<size_t>(r)) % cand.size();  // a different order each round
                    Values config = chosen;
                    config[k->key] = cand[c];
                    for (const auto& [name, ms] : bench.run(targets[ti], w, config)) {
                        double& b = best[ti][c].try_emplace(name, ms).first->second;
                        b = std::min(b, ms);
                    }
                }
            }
        // Score each candidate against the current value (candidate 0).
        Outcome win{current, 1.0, 1.0};
        for (size_t c = 0; c < cand.size(); ++c) {
            double log_sum = 0, worst = 0;
            int n = 0;
            std::string detail;
            for (size_t ti = 0; ti < targets.size(); ++ti)
                for (const auto& [name, ms] : best[ti][c]) {
                    const double ratio = ms / best[ti][0].at(name);
                    log_sum += std::log(ratio);
                    worst = std::max(worst, ratio);
                    ++n;
                    detail += std::format(" {}:{}={:.0f}ms", targets[ti].label(), name, ms);
                }
            const double score = n ? std::exp(log_sum / n) : 1.0;
            std::printf("  %-12s %6.3f (worst %5.3f)%s\n", number(cand[c], s.integer).c_str(), score, worst, detail.c_str());
            if (c > 0 && score <= 1.0 - o.min_gain && worst <= 1.0 + o.max_loss && score < win.score)
                win = {cand[c], score, worst};
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (win.value != current) {
            chosen[k->key] = win.value;
            std::printf("  -> %s: %.1f%% faster (%.0f s)\n\n", number(win.value, s.integer).c_str(), (1 - win.score) * 100, secs);
        } else {
            std::printf("  -> keeps %s (%.0f s)\n\n", number(current, s.integer).c_str(), secs);
        }
        outcomes[k->key] = win;
    }
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    // The file: the keys not tuned now as they were; the tuned ones at this run's values, dropped where they equal
    // the default.
    Values values;
    std::set<std::string> tuned;
    for (const auto& [k, v] : existing.values)
        if (!outcomes.contains(k)) {
            values[k] = v;
            if (existing.tuned.contains(k)) tuned.insert(k);
        }
    for (const auto& [k, oc] : outcomes) {
        const double v = chosen.contains(k) ? chosen[k] : all[k].value;
        if (v != all[k].default_value) {
            values[k] = v;
            tuned.insert(k);
        }
    }
    std::string about = std::format("{{\"tool\": \"tfi_tune\", \"date\": {}, \"machine\": {}, \"models\": [",
                                    json_str(today()), json_str(machine_name()));
    for (size_t i = 0; i < targets.size(); ++i) about += (i ? ", " : "") + json_str(targets[i].label());
    about += "], \"tuned\": [";
    bool first = true;
    for (const std::string& k : tuned) about += (std::exchange(first, false) ? "" : ", ") + json_str(k);
    about += "]}";
    const std::string text = config_json(values, about);

    // Check that the engine reads it before replacing anything.
    const std::string check = std::string(dir) + "/check.json";
    write_file(check, text);
    setenv("TFI_CONFIG", check.c_str(), 1);
    reload_settings();
    unsetenv("TFI_CONFIG");

    std::printf("tuned in %.0f s:", total);
    bool any = false;
    for (const auto& [k, oc] : outcomes)
        if (oc.score < 1.0) {
            std::printf(" %s=%s", k.c_str(), number(chosen[k], all[k].integer).c_str());
            any = true;
        }
    std::printf("%s\n", any ? "" : " every setting kept");
    if (o.dry_run) {
        std::printf("\n%s", text.c_str());
        return 0;
    }
    fs::create_directories(fs::path(out).parent_path());
    write_file(out + ".tmp", text);
    fs::rename(out + ".tmp", out);
    std::printf("wrote %s\n", out.c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args(argv + 1, argv + argc);
    if (args.empty() || args[0] == "-h" || args[0] == "--help") {
        std::fputs(kUsage, args.empty() ? stderr : stdout);
        return args.empty() ? 2 : 0;
    }
    try {
        return run(parse(args, argv[0]));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tfi_tune: %s\n", e.what());
        return 1;
    }
}

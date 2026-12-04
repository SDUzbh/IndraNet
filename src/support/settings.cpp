#include "support/settings.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <format>
#include <fstream>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

#include "tfi/json.h"
#include "tfi/settings.h"

namespace tfi {

namespace {

using detail::Knob;

struct Spec {
    const char* key;
    bool integer;
    double def, min, max;
    const char* help;
};
constexpr Spec kSpecs[] = {
#define TFI_KNOB_SPEC(id, key, integer, def, min, max, help) {key, integer, def, min, max, help},
    TFI_SETTINGS(TFI_KNOB_SPEC)
#undef TFI_KNOB_SPEC
};
constexpr int kCount = static_cast<int>(Knob::count);
static_assert(std::size(kSpecs) == kCount);

// The values from the defaults, the files and the environment, with where each came from.
struct Base {
    std::array<double, kCount> value{};
    std::array<std::string, kCount> source;
};

std::mutex g_mutex;  // guards everything below but g_value and g_loaded
Base g_base;
std::array<std::optional<double>, kCount> g_override;  // set_setting's
std::array<std::atomic<double>, kCount> g_value;       // in effect: what knob() reads
std::atomic<bool> g_loaded{false};

int index_of(const std::string& key) {
    for (int i = 0; i < kCount; ++i)
        if (key == kSpecs[i].key) return i;
    return -1;
}

// Why `v` can't be setting i's value, or empty.
std::string bad_value(int i, double v) {
    const Spec& s = kSpecs[i];
    if (!std::isfinite(v)) return "not a finite number";
    if (s.integer && v != std::floor(v)) return std::format("{} is not a whole number", v);
    if (v < s.min || v > s.max) return std::format("{} is outside [{}, {}]", v, s.min, s.max);
    return {};
}

bool file_exists(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

// Applies a config file's keys to `base`; every error names the file and the key.
void apply_file(const std::string& path, Base& base) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(std::format("settings: can't read {}", path));
    std::stringstream ss;
    ss << f.rdbuf();
    json::Value doc;
    try {
        doc = json::parse(ss.str());
    } catch (const std::exception& e) {
        throw std::runtime_error(std::format("settings: {}: {}", path, e.what()));
    }
    if (!doc.is_object()) throw std::runtime_error(std::format("settings: {}: expected a JSON object", path));
    for (size_t s = 0; s < doc.keys.size(); ++s) {
        const std::string& section = doc.keys[s];
        const json::Value& body = doc.values[s];
        if (section == "about") continue;  // the tuner's notes
        if (section == "schema") {
            if (!body.is_number() || body.number != 1)
                throw std::runtime_error(std::format("settings: {}: schema must be 1", path));
            continue;
        }
        if (!body.is_object())
            throw std::runtime_error(std::format("settings: {}: {} must be an object of settings", path, section));
        for (size_t k = 0; k < body.keys.size(); ++k) {
            const std::string key = section + "." + body.keys[k];
            const int i = index_of(key);
            if (i < 0) throw std::runtime_error(std::format("settings: {}: unknown setting {}", path, key));
            if (!body.values[k].is_number())
                throw std::runtime_error(std::format("settings: {}: {} must be a number", path, key));
            const double v = body.values[k].number;
            if (const std::string why = bad_value(i, v); !why.empty())
                throw std::runtime_error(std::format("settings: {}: {}: {}", path, key, why));
            base.value[i] = v;
            base.source[i] = path;
        }
    }
}

std::string user_file() {
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg) return std::string(xdg) + "/tfi/config.json";
    if (const char* home = std::getenv("HOME"); home && *home) return std::string(home) + "/.config/tfi/config.json";
    return {};
}

Base read_base() {
    Base b;
    for (int i = 0; i < kCount; ++i) b.value[i] = kSpecs[i].def, b.source[i] = "default";
    if (const std::string user = user_file(); !user.empty() && file_exists(user)) apply_file(user, b);
    if (const char* named = std::getenv("TFI_CONFIG"); named && *named) apply_file(named, b);
    if (const char* env = std::getenv("TFI_THREADS"))  // as before: a positive whole number, else ignored
        if (const int n = std::atoi(env); n > 0) {
            const int i = static_cast<int>(Knob::threads);
            b.value[i] = n;
            b.source[i] = "TFI_THREADS";
        }
    return b;
}

// With g_mutex held: g_value from g_base and the overrides.
void publish() {
    for (int i = 0; i < kCount; ++i) g_value[i].store(g_override[i].value_or(g_base.value[i]));
}

void ensure_loaded() {
    if (g_loaded.load(std::memory_order_acquire)) return;
    std::scoped_lock lock(g_mutex);
    if (g_loaded.load(std::memory_order_relaxed)) return;
    g_base = read_base();  // throws (and stays unloaded) on a bad file
    publish();
    g_loaded.store(true, std::memory_order_release);
}

int checked_index(const std::string& key) {
    const int i = index_of(key);
    if (i < 0) throw std::invalid_argument(std::format("unknown setting '{}' (indra config lists them)", key));
    return i;
}

void set_index(int i, double value, bool clamp) {
    if (clamp && std::isfinite(value)) {
        const Spec& s = kSpecs[i];
        value = std::clamp(s.integer ? std::round(value) : value, s.min, s.max);
    }
    if (const std::string why = bad_value(i, value); !why.empty())
        throw std::invalid_argument(std::format("setting {}: {}", kSpecs[i].key, why));
    ensure_loaded();
    std::scoped_lock lock(g_mutex);
    g_override[i] = value;
    publish();
}

void reset_index(int i) {
    ensure_loaded();
    std::scoped_lock lock(g_mutex);
    g_override[i].reset();
    publish();
}

std::string number_json(double v, bool integer) {
    return integer ? std::format("{}", static_cast<long long>(v)) : std::format("{}", v);
}

}  // namespace

double detail::knob(Knob k) {
    ensure_loaded();
    return g_value[static_cast<int>(k)].load(std::memory_order_relaxed);
}

void detail::set_knob(Knob k, double value) { set_index(static_cast<int>(k), value, /*clamp=*/true); }
void detail::reset_knob(Knob k) { reset_index(static_cast<int>(k)); }

std::vector<Setting> settings() {
    ensure_loaded();
    std::scoped_lock lock(g_mutex);
    std::vector<Setting> out;
    for (int i = 0; i < kCount; ++i) {
        const Spec& s = kSpecs[i];
        out.push_back({.key = s.key,
                       .value = g_value[i].load(),
                       .default_value = s.def,
                       .min = s.min,
                       .max = s.max,
                       .integer = s.integer,
                       .source = g_override[i] ? "set_setting" : g_base.source[i],
                       .help = s.help});
    }
    return out;
}

double setting(const std::string& key) {
    const int i = checked_index(key);
    ensure_loaded();
    return g_value[i].load();
}

void set_setting(const std::string& key, double value) { set_index(checked_index(key), value, /*clamp=*/false); }
void reset_setting(const std::string& key) { reset_index(checked_index(key)); }

void reload_settings() {
    Base b = read_base();  // throws before anything changes
    std::scoped_lock lock(g_mutex);
    g_base = std::move(b);
    publish();
    g_loaded.store(true, std::memory_order_release);
}

std::string settings_json(bool only_changed) {
    const std::vector<Setting> all = settings();
    std::string out = "{\n  \"schema\": 1";
    std::string section;  // the one open
    for (const Setting& s : all) {
        if (only_changed && s.value == s.default_value) continue;
        const size_t dot = s.key.find('.');
        const std::string sec = s.key.substr(0, dot), name = s.key.substr(dot + 1);
        if (sec != section) {
            out += section.empty() ? ",\n" : "\n  },\n";
            out += std::format("  \"{}\": {{\n", sec);
            section = sec;
        } else {
            out += ",\n";
        }
        out += std::format("    \"{}\": {}", name, number_json(s.value, s.integer));
    }
    out += section.empty() ? "\n}\n" : "\n  }\n}\n";
    return out;
}

}  // namespace tfi

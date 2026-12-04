// The engine's settings: its tunable parameters (placement thresholds, batch sizes, chunk sizes, CPU tiles), every
// one a number. They choose where and in what batches work runs, never what it computes: a different value makes a
// command faster or slower and moves its results at most by the CPU's and GPU's rounding. docs/settings.md lists
// them; config/tfi.json holds the defaults.
//
// Where the values come from, lowest precedence first, each source overriding only the keys it sets:
//   1. the defaults;
//   2. the user's file: $XDG_CONFIG_HOME/tfi/config.json, else ~/.config/tfi/config.json;
//   3. a file named in the TFI_CONFIG environment variable (for one project or one machine);
//   4. the environment: TFI_THREADS (cpu.threads);
//   5. set_setting, and the calls and flags that set one setting (set_num_threads, indra's --threads).
// The files and the environment are read at first use (reload_settings reads them again). A file holds sections of
// keys, {"placement": {"gpu_min_rows": 256}}, plus an optional "schema": 1 and an "about" object that is not read.
// An unknown key, a value that isn't a number, a fraction for a whole-number setting, or a value out of range is an
// error naming the file and the key.
#pragma once

#include <string>
#include <vector>

namespace tfi {

struct Setting {
    std::string key;     // "placement.gpu_min_rows"
    double value = 0;    // in effect
    double default_value = 0;
    double min = 0, max = 0;
    bool integer = false;  // a whole number
    std::string source;    // "default", a file's path, "TFI_THREADS", or "set_setting"
    std::string help;
};

// Every setting, in the order docs/settings.md lists them.
std::vector<Setting> settings();
// The value in effect for `key`; std::invalid_argument for an unknown key.
double setting(const std::string& key);
// Overrides `key` for this process (source 5 above); std::invalid_argument for an unknown key or a bad value.
void set_setting(const std::string& key, double value);
// Drops set_setting's override of `key`: the files, the environment or the default decide again.
void reset_setting(const std::string& key);
// Reads the files and the environment again (set_setting's overrides stay). Throws, keeping the previous values,
// if a file is unreadable or holds a bad key or value.
void reload_settings();
// The values in effect as a config file: every key, or only those that differ from the defaults.
std::string settings_json(bool only_changed = false);

}  // namespace tfi

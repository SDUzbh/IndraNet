#include "support/parallel.h"

#include "support/settings.h"

namespace tfi {

// The setting cpu.threads (TFI_THREADS sets it too); 0, its default, is every core.
void set_num_threads(int n) {
    if (n > 0) detail::set_knob(detail::Knob::threads, n);
    else detail::reset_knob(detail::Knob::threads);
}

int num_threads() {
    if (const int64_t n = detail::knob_int(detail::Knob::threads); n > 0) return static_cast<int>(n);
    static const int cores = [] {
        const unsigned n = std::thread::hardware_concurrency();
        return n ? static_cast<int>(n) : 1;
    }();
    return cores;
}

}  // namespace tfi

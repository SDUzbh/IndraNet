#include "core/buffers.h"

#include <iterator>
#include <list>
#include <mutex>
#include <utility>

#include "support/settings.h"

namespace tfi {

namespace detail {

namespace {

std::mutex g_mutex;
std::list<std::vector<float>> g_kept;  // most recently given back first
size_t g_bytes = 0;

}  // namespace

std::vector<float> take_buffer(size_t n) {
    if (n == 0) return {};
    std::lock_guard lock(g_mutex);
    for (auto it = g_kept.begin(); it != g_kept.end(); ++it)
        if (it->size() == n) {
            std::vector<float> out = std::move(*it);
            g_kept.erase(it);
            g_bytes -= n * sizeof(float);
            return out;
        }
    return {};
}

void keep_buffer(std::vector<float>&& buffer) {
    const size_t bytes = buffer.size() * sizeof(float);
    const auto most = static_cast<size_t>(knob_int(Knob::capture_pool_bytes));
    if (bytes == 0 || bytes > most) return;  // freed (as `buffer` goes out of the caller's scope)
    std::list<std::vector<float>> freed;     // freed after the lock is released
    {
        std::lock_guard lock(g_mutex);
        g_kept.push_front(std::move(buffer));
        g_bytes += bytes;
        while (g_bytes > most) {
            g_bytes -= g_kept.back().size() * sizeof(float);
            freed.splice(freed.end(), g_kept, std::prev(g_kept.end()));
        }
    }
}

Tensor tensor_to_fill(Shape s) {
    const auto n = static_cast<size_t>(shape_numel(s));
    std::vector<float> data = take_buffer(n);
    data.resize(n);
    return Tensor(std::move(s), std::move(data));
}

size_t kept_buffer_bytes() {
    std::lock_guard lock(g_mutex);
    return g_bytes;
}

}  // namespace detail

void recycle(Tensor&& t) {
    detail::keep_buffer(std::move(t.data));
    t = Tensor();
}

}  // namespace tfi

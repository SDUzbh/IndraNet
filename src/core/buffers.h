// The capture store's memory: float buffers given back (tfi::recycle: a dropped cache, a NumPy array of one) kept
// mapped for the next captures of their size, so that a loop caching the same hook points again faults no new pages
// in and frees none. Up to the setting memory.capture_pool_bytes are kept, the least recently given back freed first.
// Thread-safe. Internal.
#pragma once

#include <cstddef>
#include <vector>

#include "tfi/tensor.h"

namespace tfi::detail {

// A kept buffer of exactly n values (their contents stale), or an empty vector when none is kept.
std::vector<float> take_buffer(size_t n);
// Keeps `buffer` for take_buffer, or frees it if it would not fit in memory.capture_pool_bytes.
void keep_buffer(std::vector<float>&& buffer);
// A tensor of shape s for a capture to fill (its values unspecified): a kept buffer, or new memory.
Tensor tensor_to_fill(Shape s);
// The bytes kept (for tests).
size_t kept_buffer_bytes();

}  // namespace tfi::detail

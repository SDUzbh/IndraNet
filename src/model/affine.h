// Shared validation and affine products for models on activation rows. Internal.
#pragma once

#include <mutex>

#include "backend/backend.h"
#include "tfi/json.h"
#include "tfi/safetensors.h"

namespace tfi::detail {

struct AffineFile {
    std::string path, key;
    json::Value cfg;

    AffineFile(const std::string& path, const std::string& key);
    int64_t dimension(const std::string& name) const;
    void load(std::map<std::string, Shape> expected, const TensorSink& take) const;
};

void check_finite(const Tensor& t, const std::string& name);
void check_input(const Tensor& t, int64_t cols, const char* name);

// The GPU caches weights by address. Keep this member after all weights so it dies first.
class AffineDevice {
  public:
    Gpu* place(const Weight& w, int64_t rows, const char* model);
    HalfCounts half_counts() const;

  private:
    mutable std::mutex mutex;
    bool checked = false;
    std::unique_ptr<Gpu> gpu;
};

int64_t affine_batch_rows(const Weight& w, Gpu* gpu);
// A failed GPU product in Both mode switches the rest of this call to CPU.
Tensor affine_chunk(const Tensor& x, int64_t first, int64_t count, const Weight& w, const Weight& bias, Gpu*& gpu);

}  // namespace tfi::detail

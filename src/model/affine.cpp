#include "model/affine.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <set>
#include <stdexcept>

#include "support/settings.h"
#include "tfi/device.h"

namespace tfi::detail {

AffineFile::AffineFile(const std::string& path, const std::string& key) : path(path), key(key) {
    const auto metadata = read_safetensors_metadata(path);
    if (!metadata.contains(key)) throw std::runtime_error(path + ": missing " + key + " metadata");
    cfg = json::parse(metadata.at(key));
    if (!cfg.is_object() || cfg.at("version").as_number() != 1)
        throw std::runtime_error(path + ": expected " + key + " format version 1");
    if (std::set<std::string>(cfg.keys.begin(), cfg.keys.end()).size() != cfg.keys.size())
        throw std::runtime_error(path + ": duplicate " + key + " metadata field");
}

int64_t AffineFile::dimension(const std::string& name) const {
    const double n = cfg.at(name).as_number();
    // BLAS dimensions must fit an int.
    if (!(n >= 1 && n <= std::numeric_limits<int>::max() && n == std::floor(n)))
        throw std::runtime_error(path + ": invalid " + key + " dimension " + name);
    return static_cast<int64_t>(n);
}

void AffineFile::load(std::map<std::string, Shape> expected, const TensorSink& take) const {
    auto checked = [&](const std::string& name, Tensor&& t) {
        check_finite(t, name);
        take(name, std::move(t));
    };
    const auto file = load_safetensors(path, checked, [&](const std::string& name, const RawTensor& raw) {
        const auto it = expected.find(name);
        if (it == expected.end()) throw std::runtime_error(path + ": unexpected or duplicate tensor " + name);
        if (raw.shape != it->second)
            throw std::runtime_error(std::format("{}: {} expects {}, got {}", path, name, shape_str(it->second),
                                                 shape_str(raw.shape)));
        if (raw.dtype != "F32" && !(raw.shape.size() == 2 && raw.dtype == "F16"))
            throw std::runtime_error(path + ": invalid dtype for " + name);
        expected.erase(it);
        return false;  // The safetensors reader converts F16 to F32.
    });
    if (!file.int_tensors.empty()) throw std::runtime_error(path + ": unexpected integer tensor in " + key + " model");
    if (!expected.empty()) throw std::runtime_error(path + ": missing " + expected.begin()->first);
}

void check_finite(const Tensor& t, const std::string& name) {
    if (!std::ranges::all_of(t.data, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument(name + " contains a NaN or an infinity");
}

void check_input(const Tensor& t, int64_t cols, const char* name) {
    if (t.dim() != 2 || t.shape[1] != cols || t.shape[0] < 0 || t.shape[0] > std::numeric_limits<int>::max() ||
        t.numel() != shape_numel(t.shape))
        throw std::invalid_argument(std::format("{} expects (rows, {}), got {}", name, cols, shape_str(t.shape)));
    check_finite(t, name);
}

// Cap temporary scores and GPU input/output slots at 64 MiB each, or one wider row.
int64_t affine_batch_rows(const Weight& w, Gpu* gpu) {
    constexpr int64_t max_floats = (64 << 20) / sizeof(float);
    const int64_t cols = std::max(w.shape[0], w.shape[1]);
    int64_t rows = std::min(knob_int(Knob::batch_max_rows), max_floats / cols);
    if (gpu) {
        const double work = gpu_chunk_flops() / (2.0 * w.numel());
        if (work < rows) rows = static_cast<int64_t>(work);
    }
    return std::max<int64_t>(1, rows);
}

// Choose once per input, before splitting it into memory-bounded chunks.
Gpu* AffineDevice::place(const Weight& w, int64_t count, const char* model) {
    const auto mode = device();
    if (mode == Device::Cpu || !count) return nullptr;
    const auto work = w.is_fp16() ? Knob::gpu_row_work_fp16 : Knob::gpu_row_work_fp32;
    if (mode == Device::Both && count < knob_int(Knob::gpu_min_rows) &&
        static_cast<double>(count) * w.numel() < knob(work))
        return nullptr;
    std::scoped_lock lock(mutex);
    if (!checked) {
        gpu = Gpu::create();
        checked = true;
    }
    if (!gpu && mode == Device::Gpu) throw std::runtime_error(std::format("GPU-only: no GPU for {} inference", model));
    return gpu.get();
}

HalfCounts AffineDevice::half_counts() const {
    std::scoped_lock lock(mutex);
    return gpu ? gpu->half_counts() : HalfCounts{};
}

Tensor affine_chunk(const Tensor& x, int64_t first, int64_t count, const Weight& w, const Weight& bias, Gpu*& gpu) {
    Tensor part;
    if (count != x.shape[0]) part = rows(x, first, first + count);
    const Tensor& input = count == x.shape[0] ? x : part;
    if (gpu) {
        try {
            return gpu->linear(input, w, &bias, w.is_fp16());
        } catch (const std::runtime_error&) {
            if (device() == Device::Gpu) throw;
            gpu = nullptr;
        }
    }
    return linear(input, w, &bias);
}

}  // namespace tfi::detail

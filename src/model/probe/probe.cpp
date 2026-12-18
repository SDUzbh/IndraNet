#include "tfi/probe.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>

#include "backend/backend.h"
#include "support/settings.h"
#include "tfi/device.h"
#include "tfi/json.h"
#include "tfi/safetensors.h"

namespace tfi {
namespace {

using detail::Gpu;
using detail::Knob;

void check_finite(const Tensor& t, const std::string& name) {
    if (!std::ranges::all_of(t.data, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument(name + " contains a NaN or an infinity");
}

// Bound each input and score buffer to 64 MiB, or one wider row.
int64_t batch_rows(const Weight& w, Gpu* gpu) {
    constexpr int64_t max_floats = (64 << 20) / sizeof(float);
    int64_t rows = std::min(detail::knob_int(Knob::batch_max_rows), max_floats / std::max(w.shape[0], w.shape[1]));
    if (gpu) {
        const double work = detail::gpu_chunk_flops() / (2.0 * w.numel());
        if (work < rows) rows = static_cast<int64_t>(work);
    }
    return std::max<int64_t>(1, rows);
}

}  // namespace

struct ProbeModel::Impl {
    Weight weight, bias;
    std::mutex mutex;
    bool checked = false;
    std::unique_ptr<Gpu> gpu;  // The GPU caches weights by address and must be destroyed first.

    Gpu* place(int64_t count);
};

int64_t ProbeModel::d_in() const { return impl_->weight.shape[1]; }
int64_t ProbeModel::d_out() const { return impl_->weight.shape[0]; }
int64_t ProbeModel::weight_bytes() const { return impl_->weight.bytes() + impl_->bias.bytes(); }

HalfCounts ProbeModel::half_counts() const {
    std::scoped_lock lock(impl_->mutex);
    return impl_->gpu ? impl_->gpu->half_counts() : HalfCounts{};
}

ProbeModel ProbeModel::load(const std::string& path, WeightFormat format) {
    const auto metadata = read_safetensors_metadata(path);
    if (!metadata.contains("probe")) throw std::runtime_error(path + ": missing probe metadata");
    const auto cfg = json::parse(metadata.at("probe"));
    if (!cfg.is_object() || cfg.at("version").as_number() != 1)
        throw std::runtime_error(path + ": expected probe format version 1");
    if (std::set<std::string>(cfg.keys.begin(), cfg.keys.end()).size() != cfg.keys.size())
        throw std::runtime_error(path + ": duplicate probe metadata field");
    const auto dimension = [&](const std::string& name) {
        const double n = cfg.at(name).as_number();
        if (!(n >= 1 && n <= std::numeric_limits<int>::max() && n == std::floor(n)))
            throw std::runtime_error(path + ": invalid probe dimension " + name);
        return static_cast<int64_t>(n);
    };
    ProbeModel m;
    m.kind_ = cfg.at("kind").as_string();
    m.input_hook_ = cfg.at("input_hook").as_string();
    const int64_t in = dimension("d_in"), out = dimension("d_out");
    if (m.kind_ != "linear" && m.kind_ != "centroid" && m.kind_ != "regression")
        throw std::runtime_error(path + ": unknown probe kind");
    if (m.kind_ != "regression" && out < 2) throw std::runtime_error(path + ": a classifier needs two or more scores");
    if (m.input_hook_.find_first_not_of(" \t\r\n") == std::string::npos)
        throw std::runtime_error(path + ": empty probe hook name");
    m.format_ = format;
    m.impl_ = std::make_shared<Impl>();
    std::map<std::string, Shape> expected{{"linear.weight", {out, in}}, {"linear.bias", {out}}};
    auto take = [&](const std::string& name, Tensor&& t) {
        check_finite(t, name);
        if (name == "linear.bias") m.impl_->bias = Weight(std::move(t));
        else {
            const bool half = format == WeightFormat::fp16 && Weight::fits_fp16(t);
            m.impl_->weight = half ? Weight::fp16(t) : Weight(std::move(t));
        }
    };
    const auto file = load_safetensors(path, take, [&](const std::string& name, const RawTensor& raw) {
        const auto it = expected.find(name);
        if (it == expected.end()) throw std::runtime_error(path + ": unexpected or duplicate tensor " + name);
        if (raw.shape != it->second)
            throw std::runtime_error(std::format("{}: {} expects {}, got {}", path, name, shape_str(it->second),
                                                 shape_str(raw.shape)));
        if (raw.dtype != "F32" && !(name == "linear.weight" && raw.dtype == "F16"))
            throw std::runtime_error(path + ": invalid dtype for " + name);
        expected.erase(it);
        return false;
    });
    if (!file.int_tensors.empty()) throw std::runtime_error(path + ": unexpected integer tensor in probe model");
    if (!expected.empty()) throw std::runtime_error(path + ": missing " + expected.begin()->first);
    return m;
}

Gpu* ProbeModel::Impl::place(int64_t count) {
    const auto mode = device();
    if (mode == Device::Cpu || !count) return nullptr;
    const auto work = weight.is_fp16() ? Knob::gpu_row_work_fp16 : Knob::gpu_row_work_fp32;
    if (mode == Device::Both && count < detail::knob_int(Knob::gpu_min_rows) &&
        static_cast<double>(count) * weight.numel() < detail::knob(work))
        return nullptr;
    std::scoped_lock lock(mutex);
    if (!checked) {
        gpu = Gpu::create();
        checked = true;
    }
    if (!gpu && mode == Device::Gpu) throw std::runtime_error("GPU-only: no GPU for probe inference");
    return gpu.get();
}

Tensor ProbeModel::predict(const Tensor& x) const {
    if (x.dim() != 2 || x.shape[1] != d_in() || x.shape[0] < 0 || x.shape[0] > std::numeric_limits<int>::max() ||
        x.numel() != shape_numel(x.shape))
        throw std::invalid_argument(std::format("predict expects (rows, {}), got {}", d_in(), shape_str(x.shape)));
    check_finite(x, "predict");
    const int64_t n = x.shape[0];
    const auto& weight = impl_->weight;
    auto* gpu = impl_->place(n);
    const int64_t batch = batch_rows(weight, gpu);
    Tensor out = n && n <= batch ? Tensor() : Tensor({n, d_out()});
    for (int64_t first = 0; first < n; first += batch) {
        const int64_t count = std::min(batch, n - first);
        Tensor slice, part;
        if (count != n) slice = rows(x, first, first + count);
        const Tensor& input = count == n ? x : slice;
        if (gpu) {
            try {
                part = gpu->linear(input, weight, &impl_->bias, weight.is_fp16());
            } catch (const std::runtime_error&) {
                if (device() == Device::Gpu) throw;
                gpu = nullptr;
            }
        }
        if (!gpu) part = linear(input, weight, &impl_->bias);
        check_finite(part, "probe output");
        if (count == n) return part;
        std::ranges::copy(part.data, out.ptr() + first * d_out());
    }
    return out;
}

}  // namespace tfi

#include "model/sparse/impl.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

#include "support/parallel.h"
#include "support/settings.h"
#include "tfi/device.h"

namespace tfi {
namespace {

using detail::Gpu;
using detail::Knob;

void check_input(const Tensor& t, int64_t cols, const char* name) {
    if (t.dim() != 2 || t.shape[1] != cols || t.shape[0] < 0 || t.shape[0] > std::numeric_limits<int>::max() ||
        t.numel() != shape_numel(t.shape))
        throw std::invalid_argument(std::format("{} expects (rows, {}), got {}", name, cols, shape_str(t.shape)));
    if (!std::ranges::all_of(t.data, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument(std::format("{} contains a NaN or an infinity", name));
}

// Cap temporary scores and GPU input/output slots at 64 MiB each, or one wider row.
int64_t batch_rows(const Weight& w, Gpu* gpu) {
    constexpr int64_t max_floats = (64 << 20) / sizeof(float);
    const int64_t cols = std::max(w.shape[0], w.shape[1]);
    int64_t rows = std::min(detail::knob_int(Knob::batch_max_rows), max_floats / cols);
    if (gpu) {
        const double work = detail::gpu_chunk_flops() / (2.0 * w.numel());
        if (work < rows) rows = static_cast<int64_t>(work);
    }
    return std::max<int64_t>(1, rows);
}

// Keep only positive features. Lower indices win ties, as in topk. No final sort is needed.
void select(std::span<float> row, int64_t k, std::vector<int>& active, bool in_place) {
    active.clear();
    for (int i = 0; i < std::ssize(row); ++i) {
        if (!std::isfinite(row[i])) throw std::overflow_error("nonfinite sparse encoder activation");
        if (row[i] > 0) active.push_back(i);
        else if (in_place) row[i] = 0;
    }
    if (std::ssize(active) <= k) return;
    const auto cutoff = active.begin() + k;
    std::nth_element(active.begin(), cutoff, active.end(),
                     [&](int a, int b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
    if (in_place)
        for (auto i = cutoff; i != active.end(); ++i) row[*i] = 0;
    active.resize(k);
}

void add_bias(std::span<float> y, const Tensor& bias) {
    for (size_t i = 0; i < y.size(); ++i) {
        y[i] += bias.data[i];
        if (!std::isfinite(y[i])) throw std::invalid_argument("sparse decoder output contains a NaN or an infinity");
    }
}

// One recorder per call. linear_t computes z @ decoder, preserving the same feature-major
// storage used by reconstruct and feature_delta. Seq retries overflowing half inputs in fp32.
Tensor dense_gpu(Gpu& gpu, const Tensor& z, const Weight& decoder) {
    const int64_t n = z.shape[0], width = z.shape[1], out = decoder.shape[1];
    Tensor y({n, out});
    Gpu::Seq seq(gpu);
    const int64_t batch = batch_rows(decoder, &gpu);
    for (int64_t first = 0; first < n; first += batch) {
        const int64_t count = std::min(batch, n - first);
        std::copy_n(z.ptr() + first * width, count * width, seq.reserve(0, count * width));
        seq.reserve(1, count * out);
        seq.linear_t(0, 1, count, decoder);
        seq.run(decoder.is_fp16());
        std::copy_n(seq.data(1), count * out, y.ptr() + first * out);
    }
    return y;
}

}  // namespace

// Choose once per input, before splitting it into memory-bounded chunks.
Gpu* SparseModel::Impl::place(const Weight& w, int64_t count) {
    const auto mode = device();
    if (mode == Device::Cpu || !count) return nullptr;
    const auto work = w.is_fp16() ? Knob::gpu_row_work_fp16 : Knob::gpu_row_work_fp32;
    if (mode == Device::Both && count < detail::knob_int(Knob::gpu_min_rows) &&
        static_cast<double>(count) * w.numel() < detail::knob(work))
        return nullptr;
    std::scoped_lock lock(mutex);
    if (!checked) {
        gpu = Gpu::create();
        checked = true;
    }
    if (!gpu && mode == Device::Gpu) throw std::runtime_error("GPU-only: no GPU for sparse inference");
    return gpu.get();
}

HalfCounts SparseModel::half_counts() const {
    std::scoped_lock lock(impl_->mutex);
    return impl_->gpu ? impl_->gpu->half_counts() : HalfCounts{};
}

Tensor SparseModel::Impl::encode(const Tensor& x, int64_t k, bool reconstruct) {
    const int64_t n = x.shape[0], width = encoder.shape[0], out = decoder.shape[1];
    auto* backend = place(encoder, n);
    const int64_t batch = batch_rows(encoder, backend);
    // A single encode batch can return the projection's buffer directly.
    const bool in_place = !reconstruct && n > 0 && n <= batch;
    Tensor y = in_place ? Tensor() : Tensor({n, reconstruct ? out : width});
    for (int64_t first = 0; first < n; first += batch) {
        const int64_t count = std::min(batch, n - first);
        Tensor part;
        if (count != n) part = rows(x, first, first + count);
        const Tensor& input = count == n ? x : part;
        Tensor z;
        if (backend) {
            try {
                z = backend->linear(input, encoder, &encoder_bias, encoder.is_fp16());
            } catch (const std::runtime_error&) {
                if (device() == Device::Gpu) throw;
                backend = nullptr;
            }
        }
        if (!backend) z = linear(input, encoder, &encoder_bias);
        // Amortize thread and scratch setup across groups of rows. Each worker only widens
        // one selected decoder direction at a time, and each output row has a single writer.
        const int64_t work = width + (reconstruct ? k * out : 0);
        const int64_t grain = std::max<int64_t>(1, 65536 / work);
        const int64_t groups = std::min<int64_t>(num_threads(), (count + grain - 1) / grain);
        detail::parallel_for(groups, [&](int64_t g) {
            std::vector<int> active;
            std::vector<float> scratch(reconstruct && decoder.is_fp16() ? out : 0);
            for (int64_t i = g * count / groups; i < (g + 1) * count / groups; ++i) {
                auto scores = z.row_view(i);
                select(scores, k, active, in_place);
                if (in_place) continue;
                auto row = y.row_view(first + i);
                if (!reconstruct) {
                    for (int f : active) row[f] = scores[f];
                    continue;
                }
                for (int64_t f : active) {
                    const float* direction;
                    if (decoder.is_fp16()) {
                        decoder.read_rows(f, f + 1, scratch.data());
                        direction = scratch.data();
                    } else direction = decoder.f32_data() + f * out;
                    const float value = scores[f];
                    for (int64_t j = 0; j < out; ++j) row[j] += value * direction[j];
                }
                add_bias(row, decoder_bias);
            }
        });
        if (in_place) return z;
    }
    return y;
}

Tensor SparseModel::encode(const Tensor& x) const {
    check_input(x, d_in(), "encode");
    return impl_->encode(x, k_, false);
}

Tensor SparseModel::reconstruct(const Tensor& x) const {
    check_input(x, d_in(), "reconstruct");
    return impl_->encode(x, k_, true);
}

Tensor SparseModel::decode(const Tensor& z) const {
    check_input(z, width(), "decode");
    auto* gpu = impl_->place(impl_->decoder, z.shape[0]);
    Tensor y;
    if (gpu) {
        try {
            y = dense_gpu(*gpu, z, impl_->decoder);
        } catch (const std::runtime_error&) {
            if (device() == Device::Gpu) throw;
            gpu = nullptr;
        }
    }
    if (!gpu) y = matmul(z, impl_->decoder);
    for (int64_t i = 0; i < z.shape[0]; ++i) add_bias(y.row_view(i), impl_->decoder_bias);
    return y;
}

}  // namespace tfi

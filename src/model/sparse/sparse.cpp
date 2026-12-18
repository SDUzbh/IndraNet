#include "tfi/sparse.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

#include "model/sparse/impl.h"
#include "support/half.h"
#include "tfi/json.h"
#include "tfi/safetensors.h"

namespace tfi {

namespace {

void check_finite(const Tensor& t, const std::string& name) {
    if (!std::ranges::all_of(t.data, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument(name + " contains a NaN or an infinity");
}

// Transpose directly into the final allocation. Tiles keep writes local for wide dictionaries.
Weight decoder_rows(const Tensor& matrix, bool half) {
    const int64_t out = matrix.shape[0], width = matrix.shape[1];
    return Weight::filled({width, out}, half, [&](void* data) {
        constexpr int64_t tile = 32;
        for (int64_t f = 0; f < width; f += tile)
            for (int64_t j = 0; j < out; ++j)
                for (int64_t i = f; i < std::min(f + tile, width); ++i) {
                    const float v = matrix.data[j * width + i];
                    if (half) static_cast<uint16_t*>(data)[i * out + j] = detail::float_to_half(v);
                    else static_cast<float*>(data)[i * out + j] = v;
                }
    });
}

}  // namespace

int64_t SparseModel::d_in() const { return impl_->encoder.shape[1]; }
int64_t SparseModel::d_out() const { return impl_->decoder.shape[1]; }
int64_t SparseModel::width() const { return impl_->encoder.shape[0]; }

int64_t SparseModel::weight_bytes() const {
    return impl_->encoder.bytes() + impl_->encoder_bias.bytes() + impl_->decoder.bytes() +
           impl_->decoder_bias.numel() * sizeof(float);
}

SparseModel SparseModel::load(const std::string& path, WeightFormat format) {
    const auto metadata = read_safetensors_metadata(path);
    if (!metadata.contains("sparse")) throw std::runtime_error(path + ": missing sparse metadata");
    const auto cfg = json::parse(metadata.at("sparse"));
    if (!cfg.is_object() || cfg.at("version").as_number() != 1)
        throw std::runtime_error(path + ": expected sparse format version 1");
    if (std::set<std::string>(cfg.keys.begin(), cfg.keys.end()).size() != cfg.keys.size())
        throw std::runtime_error(path + ": duplicate sparse metadata field");
    const auto dimension = [&](const std::string& name) {
        const double n = cfg.at(name).as_number();
        // BLAS dimensions must fit an int.
        if (!(n >= 1 && n <= std::numeric_limits<int>::max() && n == std::floor(n)))
            throw std::runtime_error(path + ": invalid sparse dimension " + name);
        return static_cast<int64_t>(n);
    };
    SparseModel m;
    m.kind_ = cfg.at("kind").as_string();
    m.input_hook_ = cfg.at("input_hook").as_string();
    m.output_hook_ = cfg.at("output_hook").as_string();
    const int64_t in = dimension("d_in"), out = dimension("d_out"), width = dimension("width");
    m.k_ = dimension("k");
    if (m.k_ > width) throw std::runtime_error(path + ": k exceeds sparse width");
    if (m.kind_ != "sae" && m.kind_ != "transcoder") throw std::runtime_error(path + ": unknown sparse model kind");
    if (m.input_hook_.find_first_not_of(" \t\r\n") == std::string::npos ||
        m.output_hook_.find_first_not_of(" \t\r\n") == std::string::npos)
        throw std::runtime_error(path + ": empty sparse hook name");
    if (m.kind_ == "sae" && (in != out || m.input_hook_ != m.output_hook_))
        throw std::runtime_error(path + ": SAE input and output must have the same hook and dimension");
    if (m.kind_ == "transcoder" && m.input_hook_ == m.output_hook_)
        throw std::runtime_error(path + ": transcoder input and output hooks must differ");

    std::map<std::string, Shape> expected{{"encoder.weight", {width, in}}, {"encoder.bias", {width}},
                                          {"decoder.weight", {out, width}}, {"decoder.bias", {out}}};
    m.format_ = format;
    m.impl_ = std::make_shared<Impl>();
    // Only one incoming matrix at a time, even when converting both to half precision.
    auto take = [&](const std::string& name, Tensor&& t) {
        check_finite(t, name);
        auto& weights = *m.impl_;
        if (name == "encoder.bias") weights.encoder_bias = Weight(std::move(t));
        else if (name == "decoder.bias") weights.decoder_bias = std::move(t);
        else {
            const bool half = format == WeightFormat::fp16 && Weight::fits_fp16(t);
            if (name == "encoder.weight") weights.encoder = half ? Weight::fp16(t) : Weight(std::move(t));
            else weights.decoder = decoder_rows(t, half);
        }
    };
    const auto file = load_safetensors(path, take, [&](const std::string& name, const RawTensor& raw) {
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
    if (!file.int_tensors.empty()) throw std::runtime_error(path + ": unexpected integer tensor in sparse model");
    if (!expected.empty()) throw std::runtime_error(path + ": missing " + expected.begin()->first);
    return m;
}

Tensor SparseModel::feature_delta(int64_t index, float amount) const {
    if (index < 0 || index >= width()) throw std::out_of_range("sparse feature index out of range");
    if (!std::isfinite(amount)) throw std::invalid_argument("feature amount must be finite");
    Tensor delta = scale(impl_->decoder.row(index), amount);
    check_finite(delta, "feature delta");
    return delta;
}

}  // namespace tfi

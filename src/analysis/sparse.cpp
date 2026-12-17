#include "tfi/sparse.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

#include "tfi/json.h"
#include "tfi/safetensors.h"

namespace tfi {

namespace {

void check_finite(const Tensor& t, const std::string& name) {
    if (!std::ranges::all_of(t.data, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument(name + " contains a NaN or an infinity");
}

void check_input(const Tensor& t, int64_t cols, const std::string& name) {
    if (t.dim() != 2 || t.shape[1] != cols || t.shape[0] < 0 || t.shape[0] > std::numeric_limits<int>::max() ||
        t.numel() != shape_numel(t.shape))
        throw std::invalid_argument(std::format("{} expects (rows, {}), got {}", name, cols, shape_str(t.shape)));
    check_finite(t, name);
}

// The core topk leaves ties unspecified. Order tied features by index even at the cutoff.
void select(std::span<float> row, int64_t k, std::vector<int64_t>& active) {
    active.clear();
    for (int64_t i = 0; i < std::ssize(row); ++i) {
        if (!std::isfinite(row[i])) throw std::overflow_error("nonfinite sparse encoder activation");
        if (row[i] > 0) active.push_back(i);
        else row[i] = 0;
    }
    if (std::ssize(active) <= k) return;
    std::nth_element(active.begin(), active.begin() + k, active.end(),
                     [&](int64_t a, int64_t b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
    for (auto i = active.begin() + k; i != active.end(); ++i) row[*i] = 0;
    active.resize(k);
}

void add_bias(Tensor& y, const Tensor& bias) {
    for (int64_t i = 0; i < y.shape[0]; ++i) {
        auto out = y.row_view(i);
        for (int64_t j = 0; j < y.shape[1]; ++j) out[j] += bias.data[j];
    }
    check_finite(y, "sparse decoder output");
}

}  // namespace

SparseModel SparseModel::load(const std::string& path) {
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
    auto file = load_safetensors(path, nullptr, [&](const std::string& name, const RawTensor& raw) {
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
    for (const auto& [name, t] : file.tensors) check_finite(t, name);
    m.encoder_ = std::move(file.tensors.at("encoder.weight"));
    m.encoder_bias_ = std::move(file.tensors.at("encoder.bias"));
    m.decoder_ = transpose2d(file.tensors.at("decoder.weight"));
    m.decoder_bias_ = std::move(file.tensors.at("decoder.bias"));
    return m;
}

Tensor SparseModel::encode(const Tensor& x) const {
    check_input(x, d_in(), "encode");
    Tensor z = linear(x, encoder_, &encoder_bias_);
    std::vector<int64_t> active;
    for (int64_t i = 0; i < x.shape[0]; ++i) select(z.row_view(i), k_, active);
    return z;
}

Tensor SparseModel::decode(const Tensor& z) const {
    check_input(z, width(), "decode");
    Tensor y = matmul(z, decoder_);
    add_bias(y, decoder_bias_);
    return y;
}

Tensor SparseModel::reconstruct(const Tensor& x) const {
    check_input(x, d_in(), "reconstruct");
    Tensor y({x.shape[0], d_out()});
    // Limit temporary encoder scores to 4 MiB or one wide row.
    const int64_t batch = std::max<int64_t>(1, (1 << 20) / width());
    std::vector<int64_t> active;
    for (int64_t first = 0; first < x.shape[0]; first += batch) {
        const int64_t end = std::min(x.shape[0], first + batch);
        Tensor z = first == 0 && end == x.shape[0] ? linear(x, encoder_, &encoder_bias_)
                                                   : linear(rows(x, first, end), encoder_, &encoder_bias_);
        for (int64_t i = first; i < end; ++i) {
            auto scores = z.row_view(i - first);
            select(scores, k_, active);
            auto out = y.row_view(i);
            for (int64_t f : active) {
                const auto direction = decoder_.row_view(f);
                for (int64_t j = 0; j < d_out(); ++j) out[j] += scores[f] * direction[j];
            }
        }
    }
    add_bias(y, decoder_bias_);
    return y;
}

Tensor SparseModel::feature_delta(int64_t index, float amount) const {
    if (index < 0 || index >= width()) throw std::out_of_range("sparse feature index out of range");
    if (!std::isfinite(amount)) throw std::invalid_argument("feature amount must be finite");
    Tensor delta = scale(row(decoder_, index), amount);
    check_finite(delta, "feature delta");
    return delta;
}

}  // namespace tfi

#include "tfi/probe.h"

#include <algorithm>
#include <stdexcept>

#include "model/affine.h"

namespace tfi {

struct ProbeModel::Impl {
    Weight weight, bias;
    detail::AffineDevice device;
};

int64_t ProbeModel::d_in() const { return impl_->weight.shape[1]; }
int64_t ProbeModel::d_out() const { return impl_->weight.shape[0]; }
int64_t ProbeModel::weight_bytes() const { return impl_->weight.bytes() + impl_->bias.bytes(); }
HalfCounts ProbeModel::half_counts() const { return impl_->device.half_counts(); }

ProbeModel ProbeModel::load(const std::string& path, WeightFormat format) {
    const detail::AffineFile file(path, "probe");
    ProbeModel m;
    m.kind_ = file.cfg.at("kind").as_string();
    m.input_hook_ = file.cfg.at("input_hook").as_string();
    const int64_t in = file.dimension("d_in"), out = file.dimension("d_out");
    if (m.kind_ != "linear" && m.kind_ != "centroid" && m.kind_ != "regression")
        throw std::runtime_error(path + ": unknown probe kind");
    if (m.kind_ != "regression" && out < 2) throw std::runtime_error(path + ": a classifier needs two or more scores");
    if (m.input_hook_.find_first_not_of(" \t\r\n") == std::string::npos)
        throw std::runtime_error(path + ": empty probe hook name");
    m.format_ = format;
    m.impl_ = std::make_shared<Impl>();
    file.load({{"linear.weight", {out, in}}, {"linear.bias", {out}}}, [&](const std::string& name, Tensor&& t) {
        if (name == "linear.bias") m.impl_->bias = Weight(std::move(t));
        else m.impl_->weight = format == WeightFormat::fp16 && Weight::fits_fp16(t) ? Weight::fp16(t)
                                                                                   : Weight(std::move(t));
    });
    return m;
}

Tensor ProbeModel::predict(const Tensor& x) const {
    detail::check_input(x, d_in(), "predict");
    const int64_t n = x.shape[0];
    auto* gpu = impl_->device.place(impl_->weight, n, "probe");
    const int64_t batch = detail::affine_batch_rows(impl_->weight, gpu);
    Tensor out = n && n <= batch ? Tensor() : Tensor({n, d_out()});
    for (int64_t first = 0; first < n; first += batch) {
        const int64_t count = std::min(batch, n - first);
        Tensor part = detail::affine_chunk(x, first, count, impl_->weight, impl_->bias, gpu);
        detail::check_finite(part, "probe output");
        if (count == n) return part;
        std::ranges::copy(part.data, out.ptr() + first * d_out());
    }
    return out;
}

}  // namespace tfi

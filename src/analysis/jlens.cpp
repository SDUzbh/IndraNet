#include "tfi/jlens.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

#include "analysis/lens.h"
#include "model/transformer/jobs.h"
#include "model/transformer/projection.h"
#include "model/transformer/ops.h"
#include "support/half.h"
#include "tfi/safetensors.h"

namespace tfi {

namespace {

std::string resid_post(int64_t layer) { return std::format("blocks.{}.hook_resid_post", layer); }

std::string joined(const std::vector<int64_t>& v) {
    std::string out;
    for (const int64_t x : v) out += (out.empty() ? "" : ",") + std::to_string(x);
    return out;
}

// FNV-1a, for recognising a checkpoint's model and prompts.
struct Hash {
    uint64_t h = 14695981039346656037ull;
    void bytes(const void* p, size_t n) {
        for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ull;
    }
    void num(int64_t x) { bytes(&x, sizeof x); }
};

// Of the weights as loaded: names, shapes and some values of each.
std::string model_hash(const TransformerModel& m) {
    Hash h;
    for (const auto& [name, w] : m.weights()) {
        h.bytes(name.data(), name.size());
        for (const int64_t d : w.shape) h.num(d);
        if (w.numel() == 0) continue;
        const Tensor t = w.dim() == 2 ? w.row(w.shape[0] / 2) : w.f32();
        h.bytes(t.ptr(), static_cast<size_t>(t.numel()) * sizeof(float));
    }
    return std::format("{:016x}", h.h);
}

std::string prompts_hash(const std::vector<Tokens>& prompts, int64_t n, int64_t max_len) {
    Hash h;
    for (int64_t i = 0; i < n; ++i) {
        const Tokens& t = prompts[static_cast<size_t>(i)];
        const int64_t len = std::min<int64_t>(std::ssize(t), max_len);
        h.num(len);
        h.bytes(t.data(), static_cast<size_t>(len) * sizeof(int64_t));
    }
    return std::format("{:016x}", h.h);
}

std::vector<int64_t> layers_of(const TransformerModel& m, const JacobianLensOptions& o) {
    const int64_t L = m.cfg().n_layers;
    std::vector<int64_t> layers = o.layers;
    if (layers.empty()) {
        if (L < 2) throw std::invalid_argument("the Jacobian lens needs a model with at least 2 layers");
        layers.resize(static_cast<size_t>(L - 1));
        std::iota(layers.begin(), layers.end(), int64_t(0));
    }
    std::ranges::sort(layers);
    layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    if (layers.front() < 0 || layers.back() >= L - 1)
        throw std::invalid_argument(
            std::format("the Jacobian lens is fitted at layers 0 to {}, below the last", L - 2));
    return layers;
}

void check_options(const JacobianLensOptions& o) {
    if (o.skip_first < 0) throw std::invalid_argument("skip_first must be at least 0");
    if (o.max_len < o.skip_first + 2)
        throw std::invalid_argument("max_len must leave at least one position after skip_first and before the last");
}

bool half_multiplies(const TransformerModel& m, const JacobianLensOptions& o) {
    return o.fp16 && m.weight_format() == WeightFormat::fp16;
}

bool finite(const Tensor& t) {
    bool ok = true;
    for (const float v : t.data) ok &= std::fabs(v) <= std::numeric_limits<float>::max();  // false for NaN
    return ok;
}

// Adds a prompt's pullback of the directions U to `sum`, through `one` (the same shapes): false, and nothing added, if
// the prompt has no valid position or the result isn't finite.
bool add_prompt(const TransformerModel& m, const Tokens& prompt, const Tensor& U, const std::vector<int64_t>& layers,
                const JacobianLensOptions& o, std::vector<Tensor>& one, std::vector<Tensor>& sum,
                JacobianLensReport& report) {
    const Tokens t(prompt.begin(), prompt.begin() + std::min<int64_t>(std::ssize(prompt), o.max_len));
    if (std::ssize(t) < o.skip_first + 2) {
        ++report.too_short;
        return false;
    }
    for (Tensor& x : one) std::ranges::fill(x.data, 0.f);
    m.pull_back(t, U, o.skip_first, std::ssize(t) - 1, layers, one,
                {.scale = 1.f, .fp16 = half_multiplies(m, o)});
    if (!std::ranges::all_of(one, finite)) {
        ++report.non_finite;
        return false;
    }
    for (size_t i = 0; i < sum.size(); ++i) add_(sum[i], one[i]);
    return true;
}

// Throws if no prompt could be used.
void check_used(int64_t used, const JacobianLensReport& r, const JacobianLensOptions& o) {
    if (o.report) *o.report = r;
    if (used == 0)
        throw std::invalid_argument(
            std::format("no prompt can be used: {} too short (each needs at least {} tokens), {} with a Jacobian that "
                        "has a NaN or an infinity",
                        r.too_short, o.skip_first + 2, r.non_finite));
}

Tensor identity(int64_t d) {
    Tensor I({d, d});
    for (int64_t i = 0; i < d; ++i) I.data[i * d + i] = 1.f;
    return I;
}

// Progress of a fit: the sum of the prompts' Jacobians, and which prompts it covers.
struct Progress {
    std::vector<Tensor> sum;  // one (d, d) per layer
    int64_t used = 0;         // prompts in the sum
    int64_t next = 0;         // the first prompt not looked at
    JacobianLensReport report;
};

std::map<std::string, std::string> fit_metadata(const TransformerModel& m, const std::vector<int64_t>& layers,
                                                const JacobianLensOptions& o) {
    return {{"layers", joined(layers)},
            {"n_layers", std::to_string(m.cfg().n_layers)},
            {"skip_first", std::to_string(o.skip_first)},
            {"max_len", std::to_string(o.max_len)}};
}

void save_checkpoint(const TransformerModel& m, const std::vector<int64_t>& layers, const JacobianLensOptions& o,
                     const std::vector<Tokens>& prompts, const Progress& p) {
    std::map<std::string, std::string> meta = fit_metadata(m, layers, o);
    meta["format"] = "indranet-jlens-checkpoint";
    meta["model"] = model_hash(m);
    meta["prompts"] = prompts_hash(prompts, p.next, o.max_len);
    meta["used"] = std::to_string(p.used);
    meta["next"] = std::to_string(p.next);
    meta["non_finite"] = std::to_string(p.report.non_finite);
    meta["fp16"] = half_multiplies(m, o) ? "1" : "0";
    std::vector<TensorOut> out;
    for (size_t i = 0; i < layers.size(); ++i)
        out.push_back({std::format("sum.{}", layers[i]), "F32", p.sum[i].shape, p.sum[i].ptr()});
    save_safetensors(o.checkpoint, out, meta);
}

void load_checkpoint(const TransformerModel& m, const std::vector<int64_t>& layers, const JacobianLensOptions& o,
                     const std::vector<Tokens>& prompts, Progress& p) {
    SafeTensors f = load_safetensors(o.checkpoint);
    auto get = [&](const std::string& k) {
        const auto it = f.metadata.find(k);
        return it == f.metadata.end() ? std::string() : it->second;
    };
    auto differs = [&](const std::string& what) {
        return std::runtime_error(std::format(
            "{} is a checkpoint of a fit with {}; delete it or give another file to start over", o.checkpoint, what));
    };
    if (get("format") != "indranet-jlens-checkpoint")
        throw std::runtime_error(o.checkpoint + " is not a Jacobian lens checkpoint");
    for (const auto& [k, v] : fit_metadata(m, layers, o))
        if (get(k) != v) throw differs(std::format("{} {}, not {}", k, get(k), v));
    if (get("model") != model_hash(m)) throw differs("another model (or another weight format)");
    const bool fp16 = half_multiplies(m, o);
    if (get("fp16") != (fp16 ? "1" : "0")) throw differs(fp16 ? "fp32 multiplies" : "fp16 multiplies");
    p.used = std::stoll(get("used"));
    p.next = std::stoll(get("next"));
    p.report.non_finite = std::stoll(get("non_finite"));
    p.report.too_short = p.next - p.used - p.report.non_finite;
    if (p.next < 0 || p.next > std::ssize(prompts) || get("prompts") != prompts_hash(prompts, p.next, o.max_len))
        throw differs("other prompts");
    const int64_t d = m.cfg().d_model;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto it = f.tensors.find(std::format("sum.{}", layers[i]));
        if (it == f.tensors.end() || it->second.shape != Shape{d, d})
            throw std::runtime_error(o.checkpoint + ": bad or missing tensor for layer " + std::to_string(layers[i]));
        p.sum[i] = std::move(it->second);
    }
}

}  // namespace

// --- the lens -----------------------------------------------------------------------

const Weight& JacobianLens::at(int64_t layer) const {
    const auto it = std::ranges::find(layers, layer);
    if (it == layers.end())
        throw std::out_of_range(std::format("the lens has no layer {} (it has {})", layer, joined(layers)));
    return J[static_cast<size_t>(it - layers.begin())];
}

Tensor JacobianLens::transport(int64_t layer, const Tensor& h) const { return linear(h, at(layer)); }

namespace {

// Both a fitted lens and direct pullbacks start from the selected unembedding rows.
Tensor token_directions(const TransformerModel& m, const Tokens& ids) {
    const int64_t d = m.cfg().d_model;
    const Weight& unembed = m.unembed();
    Tensor u({std::ssize(ids), d});
    for (size_t i = 0; i < ids.size(); ++i) {
        const int64_t id = ids[i];
        if (id < 0 || id >= m.cfg().vocab_size) throw std::out_of_range("token is outside the vocabulary");
        unembed.read_rows(id, id + 1, u.ptr() + i * d);
    }
    return u;
}

}  // namespace

Tensor JacobianLens::token_vector(const TransformerModel& model, int64_t layer, int64_t token) const {
    return token_vectors(model, layer, {token}).reshape({d_model()});
}

Tensor JacobianLens::token_vectors(const TransformerModel& model, int64_t layer, const Tokens& tokens) const {
    check(model);
    const Weight& j = at(layer);
    if (j.shape != Shape{d_model(), d_model()}) throw std::invalid_argument("J must be a square d_model matrix");
    return detail::project_external(model, token_directions(model, tokens), j);
}

void JacobianLens::check(const TransformerModel& m) const {
    const int64_t d = m.cfg().d_model, L = m.cfg().n_layers;
    if (layers.empty() || layers.size() != J.size()) throw std::invalid_argument("the Jacobian lens is empty");
    if (d_model() != d)
        throw std::invalid_argument(std::format("the lens is for d_model {}, the model's is {}", d_model(), d));
    if ((n_layers && n_layers != L) || layers.front() < 0 || layers.back() >= L)
        throw std::invalid_argument(
            std::format("the lens is for another model: {} layers, fitted at {}; this one has {}",
                        n_layers ? std::to_string(n_layers) : "?", joined(layers), L));
}

std::vector<int64_t> JacobianLens::save(const std::string& path, bool float32) const {
    std::vector<int64_t> unfit;
    std::map<std::string, std::string> meta = {{"format", "indranet-jlens"},
                                               {"n_prompts", std::to_string(n_prompts)},
                                               {"n_layers", std::to_string(n_layers)},
                                               {"skip_first", std::to_string(skip_first)},
                                               {"max_len", std::to_string(max_len)}};
    std::vector<Weight> kept;  // what `out` points into
    kept.reserve(J.size());
    std::vector<TensorOut> out;
    for (size_t i = 0; i < J.size(); ++i) {
        kept.push_back(J[i]);
        if (!float32 && !kept.back().is_fp16()) {
            const Tensor t = J[i].to_tensor();
            if (Weight::fits_fp16(t)) kept.back() = Weight::fp16(t);
            else unfit.push_back(layers[i]);
        } else if (float32 && kept.back().is_fp16()) {
            kept.back() = Weight(J[i].to_tensor());
        }
        const Weight& w = kept.back();
        out.push_back({std::format("J.{}", layers[i]), w.is_fp16() ? "F16" : "F32", w.shape, w.data()});
    }
    save_safetensors(path, out, meta);
    return unfit;
}

JacobianLens JacobianLens::load(const std::string& path) {
    std::map<int64_t, Weight> found;
    const SafeTensors f = load_safetensors(
        path, [](const std::string&, Tensor&&) {},
        [&](const std::string& name, const RawTensor& t) {
            if (!name.starts_with("J.")) return false;
            size_t used = 0;
            int64_t layer = -1;
            try {
                layer = std::stoll(name.substr(2), &used);
            } catch (const std::exception&) {}
            if (layer < 0 || used != name.size() - 2) throw std::runtime_error(path + ": bad tensor name " + name);
            if (t.shape.size() != 2 || t.shape[0] != t.shape[1] || t.shape[0] < 1 ||
                (t.dtype != "F16" && t.dtype != "F32"))
                throw std::runtime_error(std::format("{}: {} must be a square F16 or F32 matrix", path, name));
            found[layer] = Weight::filled(t.shape, t.dtype == "F16", [&](void* dst) { t.read(0, t.bytes, dst); });
            return true;
        });
    auto num = [&](const std::string& k) {
        const auto it = f.metadata.find(k);
        return it == f.metadata.end() ? int64_t(0) : std::stoll(it->second);
    };
    const auto format = f.metadata.find("format");
    if (found.empty() || format == f.metadata.end() || format->second != "indranet-jlens")
        throw std::runtime_error(path + " is not a Jacobian lens file (convert published .pt lenses with "
                                        "python -m indranet_hf.jlens)");
    JacobianLens lens;
    lens.n_prompts = num("n_prompts");
    lens.n_layers = num("n_layers");
    lens.skip_first = num("skip_first");
    lens.max_len = num("max_len");
    for (auto& [layer, w] : found) {
        if (!lens.J.empty() && w.shape != lens.J.front().shape)
            throw std::runtime_error(path + ": matrices of different sizes");
        if (!finite(w.to_tensor()))
            throw std::runtime_error(std::format("{}: layer {}'s matrix has a NaN or an infinity", path, layer));
        lens.layers.push_back(layer);
        lens.J.push_back(std::move(w));
    }
    return lens;
}

JacobianLens JacobianLens::merge(const std::vector<JacobianLens>& lenses) {
    if (lenses.empty()) throw std::invalid_argument("merge: no lenses");
    JacobianLens out = lenses.front();
    int64_t total = 0;
    for (const JacobianLens& l : lenses) {
        if (l.layers != out.layers || l.d_model() != out.d_model() || l.n_layers != out.n_layers)
            throw std::invalid_argument("merge: the lenses have different layers or models");
        if (l.n_prompts < 1) throw std::invalid_argument("merge: a lens doesn't say how many prompts it has");
        if (l.skip_first != out.skip_first) out.skip_first = 0;
        if (l.max_len != out.max_len) out.max_len = 0;
        total += l.n_prompts;
    }
    for (size_t i = 0; i < out.J.size(); ++i) {
        Tensor sum(out.J[i].shape);
        for (const JacobianLens& l : lenses) {
            const Tensor t = l.J[i].to_tensor();
            const float w = static_cast<float>(double(l.n_prompts) / double(total));
            for (int64_t j = 0; j < sum.numel(); ++j) sum.data[j] += w * t.data[j];
        }
        out.J[i] = Weight(std::move(sum));
    }
    out.n_prompts = total;
    return out;
}

// --- fitting ------------------------------------------------------------------------

JacobianLens fit_jacobian_lens(const TransformerModel& m, const std::vector<Tokens>& prompts,
                               const JacobianLensOptions& o) {
    check_options(o);
    const std::vector<int64_t> layers = layers_of(m, o);
    const int64_t d = m.cfg().d_model, n = std::ssize(prompts);
    Progress p;
    p.sum.assign(layers.size(), Tensor({d, d}));
    if (!o.checkpoint.empty() && std::filesystem::exists(o.checkpoint)) load_checkpoint(m, layers, o, prompts, p);
    const Tensor I = identity(d);
    std::vector<Tensor> one(layers.size(), Tensor({d, d}));
    using Clock = std::chrono::steady_clock;
    auto saved = Clock::now();
    while (p.next < n) {
        if (add_prompt(m, prompts[static_cast<size_t>(p.next)], I, layers, o, one, p.sum, p.report)) ++p.used;
        ++p.next;
        if (!o.checkpoint.empty() &&
            (p.next == n || std::chrono::duration<double>(Clock::now() - saved).count() >= o.checkpoint_seconds)) {
            save_checkpoint(m, layers, o, prompts, p);
            saved = Clock::now();
        }
        if (o.progress) o.progress(p.next, n);
    }
    check_used(p.used, p.report, o);
    JacobianLens lens;
    lens.layers = layers;
    lens.n_layers = m.cfg().n_layers;
    lens.n_prompts = p.used;
    lens.skip_first = o.skip_first;
    lens.max_len = o.max_len;
    for (Tensor& t : p.sum) {
        for (float& v : t.data) v /= static_cast<float>(p.used);
        lens.J.push_back(Weight(std::move(t)));
    }
    return lens;
}

Tensor jacobian_token_vectors(const TransformerModel& m, const std::vector<Tokens>& prompts,
                              const std::vector<int64_t>& ids, const JacobianLensOptions& o) {
    check_options(o);
    const std::vector<int64_t> layers = layers_of(m, o);
    const int64_t d = m.cfg().d_model, N = std::ssize(ids);
    const Tensor U = token_directions(m, ids);
    std::vector<Tensor> sum(layers.size(), Tensor({N, d})), one = sum;
    JacobianLensReport report;
    int64_t used = 0, done = 0;
    for (const Tokens& t : prompts) {
        used += add_prompt(m, t, U, layers, o, one, sum, report);
        if (o.progress) o.progress(++done, std::ssize(prompts));
    }
    check_used(used, report, o);
    Tensor out({std::ssize(layers), N, d});
    for (size_t i = 0; i < layers.size(); ++i)
        for (int64_t j = 0; j < N * d; ++j)
            out.data[static_cast<int64_t>(i) * N * d + j] = sum[i].data[j] / static_cast<float>(used);
    return out;
}

// --- applying -----------------------------------------------------------------------

std::vector<std::string> jacobian_lens_hook_points(const TransformerModel& m, const JacobianLens& lens) {
    lens.check(m);
    std::vector<std::string> out;
    for (const int64_t l : lens.layers)
        if (l < m.cfg().n_layers - 1) out.push_back(resid_post(l));
    out.push_back(resid_post(m.cfg().n_layers - 1));
    return out;
}

std::vector<LensEntry> jacobian_lens_from(const TransformerModel& m, const JacobianLens& lens,
                                          const ActivationCache& cache, int64_t row, int64_t target, int64_t k) {
    if (target >= m.cfg().vocab_size) throw std::out_of_range("target token is outside the vocabulary");
    const std::vector<std::string> points = jacobian_lens_hook_points(m, lens);
    const int64_t d = m.cfg().d_model, S = std::ssize(points), last = m.cfg().n_layers - 1;
    auto layer_at = [&](int64_t s) { return s + 1 < S ? lens.layers[s] : last; };
    std::vector<std::string> labels;
    for (int64_t s = 0; s < S; ++s) labels.push_back(std::format("L{}", layer_at(s)));
    auto fill = [&](int64_t s, float* dst) {
        const std::string& point = points[static_cast<size_t>(s)];
        const Tensor& a = cache.at(point);
        if (a.dim() != 2 || a.shape[1] != d || row < 0 || row >= a.shape[0])
            throw std::out_of_range(std::format("Jacobian lens: row {} is outside {}", row, point));
        const int64_t layer = layer_at(s);
        if (layer == last) std::copy_n(a.ptr() + row * d, d, dst);
        else {
            Tensor h({1, d}, std::vector<float>(a.ptr() + row * d, a.ptr() + (row + 1) * d));
            std::ranges::copy(lens.transport(layer, h).data, dst);
        }
    };
    return detail::decode_stages(m, labels, fill, target, k);
}

std::vector<LensEntry> jacobian_lens(const TransformerModel& m, const JacobianLens& lens, const Tokens& tokens,
                                     int64_t pos, int64_t target, int64_t k) {
    if (pos < 0 || pos >= std::ssize(tokens))
        throw std::out_of_range(std::format("position {} is outside the sequence", pos));
    const std::vector<std::string> points = jacobian_lens_hook_points(m, lens);
    const auto cache = detail::capture_sequence(m, tokens, points, pos);
    return jacobian_lens_from(m, lens, cache, 0, target, k);
}

}  // namespace tfi

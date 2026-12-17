// Python bindings for the tfi engine (nanobind). Built by CMake with -DTFI_PYTHON=ON (make python),
// into python/tfi/, and imported through python/tfi/__init__.py.
//
// Arrays: activations, logits and results come back as float32 numpy arrays that take over the
// engine's buffers (no copy). Inputs (residuals, hook replacements) may be any float array; they are
// converted to C-contiguous float32.
//
// Threads: every engine call runs with the GIL released, so other Python threads (a web server's)
// keep running; Python hook functions take it back while they run.
#include <array>
#include <format>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "tfi/analysis.h"
#include "tfi/batch.h"
#include "tfi/generate.h"
#include "tfi/jlens.h"
#include "tfi/transformer.h"
#include "tfi/safetensors.h"
#include "tfi/settings.h"
#include "tfi/sparse.h"
#include "tfi/tokenizer.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace tfi;

namespace {

using FloatArray = nb::ndarray<nb::numpy, float>;
using IntArray = nb::ndarray<nb::numpy, int64_t>;
using FloatIn = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;

// A tensor as a numpy array that owns the tensor's buffer.
nb::object to_numpy(Tensor&& t) {
    auto* data = new std::vector<float>(std::move(t.data));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<float>*>(p); });
    std::vector<size_t> shape(t.shape.begin(), t.shape.end());
    return nb::cast(FloatArray(data->data(), shape.size(), shape.data(), owner));
}

nb::object to_numpy(std::vector<float>&& v, std::vector<size_t> shape) {
    auto* data = new std::vector<float>(std::move(v));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<float>*>(p); });
    return nb::cast(FloatArray(data->data(), shape.size(), shape.data(), owner));
}

nb::object to_numpy(std::vector<int64_t>&& v, std::vector<size_t> shape) {
    auto* data = new std::vector<int64_t>(std::move(v));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<int64_t>*>(p); });
    return nb::cast(IntArray(data->data(), shape.size(), shape.data(), owner));
}

Tensor from_numpy(const FloatIn& a) {
    Shape shape(a.ndim());
    for (size_t i = 0; i < a.ndim(); ++i) shape[i] = static_cast<int64_t>(a.shape(i));
    return Tensor(shape, std::vector<float>(a.data(), a.data() + a.size()));
}

// An activation as a numpy array whose buffer, once the array is gone, goes back to the engine (tfi::recycle) for the
// next captures of its size instead of being freed.
nb::object activation_to_numpy(Tensor&& t) {
    auto* data = new std::vector<float>(std::move(t.data));
    nb::capsule owner(data, [](void* p) noexcept {
        auto* v = static_cast<std::vector<float>*>(p);
        Tensor back;
        back.data = std::move(*v);
        tfi::recycle(std::move(back));
        delete v;
    });
    std::vector<size_t> shape(t.shape.begin(), t.shape.end());
    return nb::cast(FloatArray(data->data(), shape.size(), shape.data(), owner));
}

nb::dict cache_to_dict(ActivationCache&& cache) {
    nb::dict d;
    for (auto& [name, t] : cache) d[nb::str(name.c_str())] = activation_to_numpy(std::move(t));
    return d;
}

// One lazy lookup per Python call, shared by the filter and every prompt's dictionaries.
// Do not retain model-specific names or Python handles between calls.
struct HookNames {
    const TransformerModel& model;
    mutable std::set<std::string> known{};

    void check(const std::string& name) const {
        if (known.empty()) {
            const auto all = model.hook_names();
            known.insert(all.begin(), all.end());
        }
        if (!known.contains(name))
            throw std::invalid_argument(
                std::format("no hook point named '{}' (TransformerModel.hook_names() lists them)", name));
    }
};

// A filter accepting exactly `names` (all hook points when names is None).
NameFilter names_filter(const HookNames& points, const std::optional<std::vector<std::string>>& names) {
    if (!names) return nullptr;
    for (const auto& n : *names) points.check(n);
    auto wanted = std::make_shared<std::set<std::string>>(names->begin(), names->end());
    return [wanted](const std::string& n) { return wanted->count(n) > 0; };
}

// None, an int (one value for all) or a list of ints (one per prompt).
std::vector<int64_t> int_list(nb::handle v) {
    if (v.is_none()) return {};
    if (nb::isinstance<nb::int_>(v)) return {nb::cast<int64_t>(v)};
    return nb::cast<std::vector<int64_t>>(v);
}

BatchRows batch_rows(const std::string& s, const char* what) {
    if (s == "all") return BatchRows::all;
    if (s == "last") return BatchRows::last;
    if (s == "positions") return BatchRows::positions;
    if (s == "none") return BatchRows::none;
    throw std::invalid_argument(std::format("{} must be 'all', 'last', 'positions' or 'none', got '{}'", what, s));
}

// A RuntimeWarning for each way limited precision may have changed the result, as the CLI's warnings. Its notes, where
// only the time is affected, are left to TransformerModel.half_counts.
void warn_numerics(const NumericReport& r) {
    for (const NumericMessage& msg : numeric_messages(r, {"fp16=False", "loading with fp16=False"}))
        if (msg.warning && PyErr_WarnEx(PyExc_RuntimeWarning, msg.text.c_str(), 1) != 0) throw nb::python_error();
}

// Engine hooks calling Python functions fn(activation, name). Each gets a float32 copy of the
// activation. A hook's return value (an array of the same shape), or else the copy as it left it,
// replaces the activation. A capture only reads: its return value is ignored, and a pass on the GPU
// doesn't stop for it (it may be called when the pass has moved on, with the activation as it was).
// Hooks run first, then captures, so captures see what the hooks left. The dicts must outlive the
// hooks (they hold the references; the hooks only borrow them, so copying the hooks never touches
// reference counts without the GIL). None when neither is given.
std::optional<Hooks> python_hooks(const HookNames& points, const std::optional<nb::dict>& hooks,
                                  const std::optional<nb::dict>& captures = std::nullopt) {
    if (!hooks && !captures) return std::nullopt;
    Hooks h;
    auto each = [&](const nb::dict& fns, const char* what, auto&& add) {
        for (auto [key, value] : fns) {
            const std::string name = nb::cast<std::string>(key);
            points.check(name);
            if (std::string_view(what) == "hook" && nb::isinstance<Intervention>(value)) {  // made by the pass itself
                h.add_intervention(name, nb::cast<Intervention>(value));
                continue;
            }
            if (!PyCallable_Check(value.ptr()))
                throw std::invalid_argument(std::format("the {} for '{}' is not callable", what, name));
            add(name, nb::handle(value));
        }
    };
    if (hooks)
        each(*hooks, "hook", [&](const std::string& name, nb::handle fn) {
            h.add(name, [fn](const std::string& n, Tensor& act) {
                nb::gil_scoped_acquire gil;
                const Shape shape = act.shape;
                nb::object arr = to_numpy(Tensor(act));
                nb::object out = fn(arr, n);
                FloatIn result = nb::cast<FloatIn>(out.is_none() ? arr : out);
                Tensor t = from_numpy(result);
                if (t.shape != shape)
                    throw std::invalid_argument(std::format("the hook for '{}' returned shape {}, expected {}", n,
                                                            shape_str(t.shape), shape_str(shape)));
                act = std::move(t);
            });
        });
    if (captures)
        each(*captures, "capture", [&](const std::string& name, nb::handle fn) {
            h.add_capture([name](const std::string& n) { return n == name; },
                          [fn](const std::string& n, Tensor& act) {
                              nb::gil_scoped_acquire gil;
                              fn(to_numpy(Tensor(act)), n);
                          });
        });
    return h;
}

// Decoded bytes as a Python str; bytes that aren't valid UTF-8 (a character cut off) become U+FFFD.
nb::str utf8_str(const std::string& bytes) {
    PyObject* s = PyUnicode_DecodeUTF8(bytes.data(), static_cast<Py_ssize_t>(bytes.size()), "replace");
    if (!s) throw nb::python_error();
    return nb::steal<nb::str>(s);
}

int64_t resolve_pos(const Tokens& t, int64_t pos) {
    const int64_t T = std::ssize(t);
    if (pos < 0) pos += T;
    if (pos < 0 || pos >= T) throw std::out_of_range(std::format("pos is out of range for {} tokens", T));
    return pos;
}

Device parse_device(const std::string& s) {
    if (s == "cpu") return Device::Cpu;
    if (s == "both") return Device::Both;
    if (s == "gpu") return Device::Gpu;
    throw std::invalid_argument(std::format("device must be 'cpu', 'both' or 'gpu', not '{}'", s));
}

const char* device_name(Device d) { return d == Device::Cpu ? "cpu" : d == Device::Gpu ? "gpu" : "both"; }

// A generate() trace as Python: a dict per new token (see tfi.generate).
nb::list trace_list(std::vector<TraceStep>& steps, const TraceOptions& opt) {
    nb::list list;
    for (TraceStep& st : steps) {
        nb::dict d;
        d["token"] = st.token;
        d["position"] = st.position;
        d["prob"] = st.prob;
        d["logprob"] = st.logprob;
        d["top_tokens"] = st.top_tokens;
        d["top_probs"] = st.top_probs;
        if (opt.lens) {
            const size_t S = st.lens.size();
            std::vector<std::string> stages;
            std::vector<float> prob;
            std::vector<int64_t> rank, top;
            for (const LensEntry& e : st.lens) {
                stages.push_back(e.stage);
                prob.push_back(e.target_prob);
                rank.push_back(e.target_rank);
                top.push_back(e.top_tokens.empty() ? -1 : e.top_tokens[0]);
            }
            nb::dict lens;
            lens["stages"] = stages;
            lens["prob"] = to_numpy(std::move(prob), {S});
            lens["rank"] = to_numpy(std::move(rank), {S});
            lens["top"] = to_numpy(std::move(top), {S});
            d["lens"] = lens;
        }
        if (opt.dla) {
            nb::dict dla;
            const size_t n = st.dla.values.size();
            dla["labels"] = st.dla.labels;
            dla["values"] = to_numpy(std::move(st.dla.values), {n});
            dla["sum"] = st.dla.sum;
            dla["actual"] = st.dla.actual;
            d["dla"] = dla;
        }
        if (opt.attention_top > 0) {
            nb::dict att;
            for (const TraceStep::Attention& a : st.attention) {
                nb::dict one;
                one["positions"] = a.positions;
                one["weights"] = a.weights;
                att[nb::str(a.head.c_str())] = one;
            }
            d["attention"] = att;
        }
        list.append(d);
    }
    return list;
}

// Lens entries as dicts; target_prob and target_rank only with a target.
nb::list lens_list(const std::vector<LensEntry>& entries, int64_t target) {
    nb::list out;
    for (const LensEntry& e : entries) {
        nb::dict d;
        d["stage"] = e.stage;
        d["top_tokens"] = e.top_tokens;
        d["top_probs"] = e.top_probs;
        if (target >= 0) {
            d["target_prob"] = e.target_prob;
            d["target_rank"] = e.target_rank;
        }
        out.append(d);
    }
    return out;
}

// fit_jacobian_lens's options; a progress function may be None, and stops the fit by raising.
JacobianLensOptions jlens_options(const std::vector<int64_t>& layers, int64_t max_len, int64_t skip_first, bool fp16,
                                  const nb::object& progress) {
    JacobianLensOptions o;
    o.layers = layers;
    o.max_len = max_len;
    o.skip_first = skip_first;
    o.fp16 = fp16;
    if (!progress.is_none())
        o.progress = [f = progress.ptr()](int64_t done, int64_t total) {
            nb::gil_scoped_acquire acquire;
            nb::borrow<nb::object>(f)(done, total);
        };
    return o;
}

// The logit-lens stages, as logit_lens defines them: (label, hook point of the residual stream).
std::vector<std::pair<std::string, std::string>> lens_stages(const TransformerModel& m) {
    std::vector<std::pair<std::string, std::string>> stages = {{"embed", "blocks.0.hook_resid_pre"}};
    for (int64_t i = 0; i < m.cfg().n_layers; ++i) {
        const std::string L = std::format("L{}", i), p = std::format("blocks.{}.", i);
        if (m.layer_cfg(i).has_mlp()) {
            stages.push_back({L + ".attn", p + "hook_resid_mid"});
            stages.push_back({L + ".mlp", p + "hook_resid_post"});
        } else {
            stages.push_back({L + ".attn", p + "hook_resid_post"});
        }
    }
    return stages;
}

nb::dict patch_dict(PatchResult&& r) {
    nb::dict d;
    d["row_labels"] = r.row_labels;
    d["col_labels"] = r.col_labels;
    d["effect"] = to_numpy(std::move(r.effect));
    d["values"] = to_numpy(std::move(r.values));
    d["clean_metric"] = r.clean_metric;
    d["corrupt_metric"] = r.corrupt_metric;
    d["normalized"] = r.normalized();
    if (!r.estimate.empty()) {
        const size_t rows = r.row_labels.size(), cols = r.col_labels.size();
        d["estimate"] = to_numpy(std::move(r.estimate));
        std::vector<int64_t> exact(r.exact.begin(), r.exact.end());
        d["exact"] = to_numpy(std::move(exact), {rows, cols});
    }
    return d;
}

}  // namespace

NB_MODULE(_tfi, mod) {
    mod.doc() = "Python bindings for the tfi interpretability engine (see the tfi package).";

    // --- settings ------------------------------------------------------------------------
    mod.def(
        "set_device", [](const std::string& d) { set_device(parse_device(d)); }, "device"_a,
        "Where computations run: 'cpu', 'both' (default: the GPU for large batched work) or 'gpu'.");
    mod.def("device", [] { return std::string(device_name(device())); });
    mod.def("set_num_threads", &set_num_threads, "n"_a,
            "Threads for patching, ablation and means (0: the setting cpu.threads, TFI_THREADS, else every core).");
    mod.def("num_threads", &num_threads);
    mod.def(
        "settings",
        [] {
            nb::dict out;
            for (const Setting& s : settings()) {
                nb::dict d;
                d["value"] = s.integer ? nb::cast(static_cast<long long>(s.value)) : nb::cast(s.value);
                d["default"] = s.integer ? nb::cast(static_cast<long long>(s.default_value)) : nb::cast(s.default_value);
                d["min"] = s.min;
                d["max"] = s.max;
                d["source"] = s.source;
                d["help"] = s.help;
                out[s.key.c_str()] = d;
            }
            return out;
        },
        "The engine's settings (thresholds, batch sizes): {key: {value, default, min, max, source, help}}. They "
        "choose where and in what batches work runs, not what it computes. Sources: the defaults, "
        "~/.config/tfi/config.json, a file named in TFI_CONFIG, TFI_THREADS, then set_settings.");
    mod.def("setting", &setting, "key"_a, "The value in effect for a setting.");
    mod.def(
        "set_settings",
        [](const std::map<std::string, double>& values) {
            for (const auto& [k, v] : values) set_setting(k, v);
        },
        "values"_a, "Overrides settings for this process, e.g. {'placement.gpu_min_rows': 128}.");
    mod.def("reset_setting", &reset_setting, "key"_a,
            "Drops set_settings' override of a setting: the files, the environment or the default decide again.");
    mod.def("reload_settings", &reload_settings, "Reads the config files and the environment again.");
    mod.def("settings_json", &settings_json, "only_changed"_a = false,
            "The settings in effect as a config file (only those that differ from the defaults with only_changed).");
    mod.def("read_metadata", &read_safetensors_metadata, "path"_a, nb::call_guard<nb::gil_scoped_release>(),
            "The string metadata of a safetensors file's header (no tensor is read).");

    // --- tokenizer -----------------------------------------------------------------------
    nb::class_<Tokenizer>(mod, "Tokenizer", "A Hugging Face tokenizer.json, as the engine runs it.")
        .def_static("from_json", &Tokenizer::from_json, "tokenizer_json"_a)
        .def("encode", &Tokenizer::encode, "text"_a, "add_special_tokens"_a = true,
             nb::call_guard<nb::gil_scoped_release>())
        .def(
            "decode",
            [](const Tokenizer& t, const Tokens& ids, bool skip_special_tokens) {
                return utf8_str(t.decode(ids, skip_special_tokens));
            },
            "ids"_a, "skip_special_tokens"_a = false, "Text for token ids.");

    // --- interventions ---------------------------------------------------------------------
    auto float_values = [](const nb::handle& v) {
        if (PyFloat_Check(v.ptr()) || PyLong_Check(v.ptr())) return std::vector<float>{nb::cast<float>(v)};
        FloatIn a;
        if (nb::try_cast(v, a)) return std::vector<float>(a.data(), a.data() + a.size());
        std::vector<float> list;
        if (nb::try_cast(v, list)) return list;
        throw std::invalid_argument("values must be a number, a list of numbers or a float array");
    };
    nb::class_<Intervention>(
        mod, "Intervention",
        "An edit the pass makes itself, given in hooks= in place of a function: on the GPU it runs there without "
        "stopping the pass. op: 'add', 'multiply' or 'set' ('project': Intervention.project). Positions are the "
        "activation's rows (hook_q, hook_k, hook_v: its second dimension); rows lists some (negative from the end), "
        "or all when None. In each, the values offset .. offset + length - 1 (length 0: to the end; hook_z's head h "
        "is offset h * d_head) are edited with values: one number, one span's values, or a span's for each position "
        "edited (flattened). positions instead of rows: sequence positions (from 0); a pass edits those it runs (a "
        "KV cache's later pass, a generated token's step, a sequence of a batched pass at its own), none elsewhere: "
        "e.g. positions=[len(prompt) - 1] steers only the prompt's last token, not the generated ones.")
        .def(
            "__init__",
            [float_values](Intervention* e, const std::string& op, nb::handle values,
                           std::optional<std::vector<int64_t>> rows, int64_t offset, int64_t length,
                           std::optional<std::vector<int64_t>> positions) {
                new (e) Intervention();
                if (op == "add") e->op = Intervention::Op::add;
                else if (op == "multiply") e->op = Intervention::Op::multiply;
                else if (op == "set") e->op = Intervention::Op::set;
                else throw std::invalid_argument("op must be 'add', 'multiply' or 'set', got '" + op + "'");
                e->values = float_values(values);
                e->rows = rows.value_or(std::vector<int64_t>{});
                e->offset = offset;
                e->length = length;
                e->positions = positions.value_or(std::vector<int64_t>{});
                if (!e->rows.empty() && !e->positions.empty())
                    throw std::invalid_argument("Intervention: rows or positions, not both");
                for (int64_t p : e->positions)
                    if (p < 0) throw std::invalid_argument("Intervention: positions count from 0");
            },
            "op"_a, "values"_a, "rows"_a = nb::none(), "offset"_a = 0, "length"_a = 0, "positions"_a = nb::none())
        .def_static(
            "add", [float_values](nb::handle v) { return Intervention::add(float_values(v)); }, "vector"_a,
            "Every position's values (from the first) + vector: e.g. a steering vector at hook_resid_post.")
        .def_static("scale", &Intervention::scale, "factor"_a, "Every value x factor.")
        .def_static(
            "mask",
            [](nb::handle spans, std::optional<std::vector<int64_t>> heads) {
                std::vector<std::array<int64_t, 4>> out;
                for (nb::handle sp : spans) {
                    const std::vector<int64_t> v = nb::cast<std::vector<int64_t>>(sp);
                    if (v.size() == 3) out.push_back({v[0], v[0] + 1, v[1], v[2]});
                    else if (v.size() == 4) out.push_back({v[0], v[1], v[2], v[3]});
                    else
                        throw std::invalid_argument(
                            "Intervention.mask: each span is (query, key_start, key_end) or (query_start, query_end, "
                            "key_start, key_end)");
                }
                return Intervention::mask(std::move(out), heads.value_or(std::vector<int64_t>{}));
            },
            "spans"_a, "heads"_a = nb::none(),
            "At blocks.l.attn.hook_pattern: the attention weights from the query positions to the key positions of "
            "each span set to 0 after the softmax (not renormalized). A span is (query, key_start, key_end) or "
            "(query_start, query_end, key_start, key_end), ends exclusive, in the sequence's own positions (a KV "
            "cache's later chunk included); keys a query can't see are left alone. heads: the query heads (all "
            "without). In batched passes give each prompt its own (run_batch / generate_batch hooks lists).")
        .def_static(
            "set_head",
            [float_values](int64_t head, int64_t head_dim, std::optional<nb::handle> values,
                           std::optional<std::vector<int64_t>> rows) {
                return Intervention::set_head(head, head_dim,
                                              values && !values->is_none() ? float_values(*values) : std::vector<float>{},
                                              rows.value_or(std::vector<int64_t>{}));
            },
            "head"_a, "head_dim"_a, "values"_a = nb::none(), "rows"_a = nb::none(),
            "Head `head` of every position (or of rows) set to values, or to 0 without: zero ablation at hook_z.")
        .def_static(
            "project",
            [float_values](nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> basis,
                           std::optional<nb::handle> targets, bool complement, std::optional<std::vector<int64_t>> rows,
                           int64_t offset, std::optional<std::vector<int64_t>> positions) {
                const int64_t n = static_cast<int64_t>(basis.shape(0)), k = static_cast<int64_t>(basis.shape(1));
                if (n == 0 || k == 0) throw std::invalid_argument("Intervention.project: an empty basis");
                Intervention e = Intervention::project(
                    std::vector<float>(basis.data(), basis.data() + n * k), k,
                    targets && !targets->is_none() ? float_values(*targets) : std::vector<float>{}, complement,
                    rows.value_or(std::vector<int64_t>{}));
                e.offset = offset;
                e.positions = positions.value_or(std::vector<int64_t>{});
                if (!e.rows.empty() && !e.positions.empty())
                    throw std::invalid_argument("Intervention.project: rows or positions, not both");
                return e;
            },
            "basis"_a, "targets"_a = nb::none(), "complement"_a = false, "rows"_a = nb::none(), "offset"_a = 0,
            "positions"_a = nb::none(),
            "Each position's span x (from offset, basis.shape[0] values) becomes x - P x + P t: P projects onto the "
            "span of basis's columns ((n, k), orthonormal, e.g. from np.linalg.qr or svd; not checked), or with "
            "complement onto its orthogonal complement. t (targets): none (0), one span, or a span for each position "
            "edited ((positions, n), e.g. another run's activations). Without targets the subspace is removed (with "
            "complement: only it is kept); with another run's activations its component is swapped in.")
        .def_prop_ro("op",
                     [](const Intervention& e) {
                         return e.op == Intervention::Op::add        ? "add"
                                : e.op == Intervention::Op::multiply ? "multiply"
                                : e.op == Intervention::Op::project  ? "project"
                                : e.op == Intervention::Op::mask     ? "mask"
                                                                     : "set";
                     })
        .def_ro("complement", &Intervention::complement)
        .def_ro("heads", &Intervention::heads)
        .def_prop_ro("spans",
                     [](const Intervention& e) {
                         std::vector<std::vector<int64_t>> v;
                         for (const auto& s : e.spans) v.push_back({s[0], s[1], s[2], s[3]});
                         return v;
                     })
        .def_prop_ro("basis",
                     [](const Intervention& e) -> nb::object {
                         if (!e.basis || e.length <= 0) return nb::none();
                         const size_t k = e.basis->size() / static_cast<size_t>(e.length);
                         return to_numpy(std::vector<float>(*e.basis), {static_cast<size_t>(e.length), k});
                     })
        .def_ro("rows", &Intervention::rows)
        .def_ro("positions", &Intervention::positions)
        .def_ro("offset", &Intervention::offset)
        .def_ro("length", &Intervention::length)
        .def_prop_ro("values", [](const Intervention& e) {
            return to_numpy(std::vector<float>(e.values), {e.values.size()});
        });

    // --- KV cache ------------------------------------------------------------------------
    nb::class_<KVCache>(mod, "KVCache",
                        "Every layer's keys and values for the positions run so far (TransformerModel.forward_cached). "
                        "copy() continues separately, e.g. several continuations of one prompt.")
        .def(nb::init<>())
        .def_prop_ro("size", &KVCache::size, "Positions held.")
        .def("__len__", &KVCache::size)
        .def("clear", &KVCache::clear)
        .def("truncate", &KVCache::truncate, "n"_a, "Keep positions 0..n-1.")
        .def_prop_ro("clamped", &KVCache::clamped,
                     "Keys and values at fp16's limit, +-65504: with fp16 weights the cache cuts values beyond fp16's "
                     "range off to it (above 0: some changed by far more than rounding). Always 0 with float32.")
        .def(
            "keys", [](const KVCache& c, int64_t layer) { return to_numpy(c.keys(layer)); }, "layer"_a,
            "Layer's keys (kv_heads, size, d_head), as hook_k gave them.")
        .def(
            "values", [](const KVCache& c, int64_t layer) { return to_numpy(c.values(layer)); }, "layer"_a,
            "Layer's values (kv_heads, size, d_head), as hook_v gave them.")
        .def("copy", [](const KVCache& c) { return KVCache(c); })
        .def("__copy__", [](const KVCache& c) { return KVCache(c); })
        .def("__deepcopy__", [](const KVCache& c, nb::handle) { return KVCache(c); }, "memo"_a);

    nb::class_<KVBatch>(
        mod, "KVBatch",
        "Several sequences' keys and values (TransformerModel.prefill), read by run_batch's suffixes (prefix=). "
        "On the GPU it keeps its copy there until it is dropped.")
        .def_prop_ro("size", &KVBatch::size, "Sequences held.")
        .def("__len__", &KVBatch::size)
        .def_prop_ro(
            "lengths",
            [](const KVBatch& b) {
                std::vector<int64_t> n;
                for (int64_t i = 0; i < b.size(); ++i) n.push_back(b[i].size());
                return n;
            },
            "Positions each sequence holds.")
        .def(
            "keys", [](const KVBatch& b, int64_t i, int64_t layer) { return to_numpy(b[i].keys(layer)); }, "i"_a,
            "layer"_a, "Sequence i's keys in layer (kv_heads, positions, d_head), as hook_k gave them.")
        .def(
            "values", [](const KVBatch& b, int64_t i, int64_t layer) { return to_numpy(b[i].values(layer)); }, "i"_a,
            "layer"_a, "Sequence i's values in layer (kv_heads, positions, d_head), as hook_v gave them.");

    // --- model ---------------------------------------------------------------------------
    nb::class_<TransformerModel>(mod, "TransformerModel",
                                 "A transformer loaded from a safetensors file (indranet.export or indranet_hf).")
        .def_static(
            "load",
            [](const std::string& path, bool fp16) {
                nb::gil_scoped_release release;
                return TransformerModel::load(path, fp16 ? WeightFormat::fp16 : WeightFormat::fp32);
            },
            "path"_a, "fp16"_a = false, "Load a model; fp16 keeps the matrices in half precision (half the memory).")
        .def_prop_ro("n_layers", [](const TransformerModel& m) { return m.cfg().n_layers; })
        .def_prop_ro("d_model", [](const TransformerModel& m) { return m.cfg().d_model; })
        .def_prop_ro("vocab_size", [](const TransformerModel& m) { return m.cfg().vocab_size; })
        .def_prop_ro("max_seq_len", [](const TransformerModel& m) { return m.cfg().max_seq_len; })
        .def_prop_ro("max_heads", &TransformerModel::max_heads)
        .def_prop_ro(
            "layer_heads",
            [](const TransformerModel& m) {
                std::vector<int64_t> h;
                for (int64_t i = 0; i < m.cfg().n_layers; ++i) h.push_back(m.layer_cfg(i).n_heads);
                return h;
            },
            "Number of attention heads of each layer.")
        .def_prop_ro("num_parameters", &TransformerModel::num_parameters)
        .def_prop_ro("weight_bytes", &TransformerModel::weight_bytes)
        .def_prop_ro("fp16", [](const TransformerModel& m) { return m.weight_format() == WeightFormat::fp16; })
        .def_prop_ro("vocab", &TransformerModel::vocab, "One string per token id, or empty.")
        .def_prop_ro(
            "half_counts",
            [](const TransformerModel& m) {
                const HalfCounts c = m.half_counts();
                return nb::make_tuple(c.runs, c.fell_back);
            },
            "(runs, fell back): GPU runs with fp16 multiplies so far, and those of them done in float32 instead "
            "because a value was beyond fp16's range: right, but slower.")
        .def_prop_ro("has_tokenizer", &TransformerModel::has_tokenizer)
        .def("token_str", &TransformerModel::token_str, "id"_a, "The token's text, or its id.")
        .def("tokenize", &TransformerModel::tokenize, "text"_a, "add_special_tokens"_a = true,
             nb::call_guard<nb::gil_scoped_release>(),
             "Token ids: the model's tokenizer, or the longest vocabulary match.")
        .def(
            "decode",
            [](const TransformerModel& m, const Tokens& ids, bool skip_special_tokens) {
                return utf8_str(m.decode(ids, skip_special_tokens));
            },
            "ids"_a, "skip_special_tokens"_a = false,
            "Text for token ids: the model's tokenizer, or its vocabulary's strings joined.")
        .def_prop_rw("eos_tokens", &TransformerModel::eos_tokens, &TransformerModel::set_eos_tokens,
                     "Token ids that end a text (Hugging Face's eos_token_id for converted models).")
        .def("hook_names", &TransformerModel::hook_names)
        .def("weight_names",
             [](const TransformerModel& m) {
                 std::vector<std::string> n;
                 for (const auto& [name, w] : m.weights()) n.push_back(name);
                 return n;
             })
        .def(
            "weight",
            [](const TransformerModel& m, const std::string& name) {
                const Weight& w = m.weight(name);
                Tensor t = w.dim() == 2 ? w.to_tensor() : w.f32();
                return to_numpy(std::move(t));
            },
            "name"_a, "A weight's values as float32 (a copy).")
        .def(
            "forward",
            [](const TransformerModel& m, const Tokens& tokens, std::optional<nb::dict> hooks,
               std::optional<nb::dict> captures, bool last_only) {
                std::optional<Hooks> h = python_hooks({m}, hooks, captures);
                Tensor logits;
                {
                    nb::gil_scoped_release release;
                    logits = m.forward(tokens, h ? &*h : nullptr, last_only);
                }
                return to_numpy(std::move(logits));
            },
            "tokens"_a, "hooks"_a = nb::none(), "captures"_a = nb::none(), "last_only"_a = false,
            "Logits (T, vocab), or with last_only the last row's, (1, vocab) (faster: the other rows are not "
            "unembedded). hooks: {hook name: fn(activation, name)}; fn may edit the array or return a new one. "
            "captures: the same, only reading (the return value is ignored; a GPU pass doesn't stop for them).")
        .def(
            "forward_cached",
            [](const TransformerModel& m, const Tokens& tokens, KVCache& cache, std::optional<nb::dict> hooks,
               bool last_only, std::optional<nb::dict> captures) {
                std::optional<Hooks> h = python_hooks({m}, hooks, captures);
                Tensor logits;
                {
                    nb::gil_scoped_release release;
                    logits = m.forward_cached(tokens, cache, h ? &*h : nullptr, last_only);
                }
                return to_numpy(std::move(logits));
            },
            "tokens"_a, "cache"_a, "hooks"_a = nb::none(), "last_only"_a = false, "captures"_a = nb::none(),
            "Logits for tokens continuing the sequence in cache, which then holds them too: (T, vocab), or (1, vocab) "
            "with last_only. Hooks see only the new rows; hook_pattern is (H, T, cache.size + T).")
        .def(
            "run_with_cache",
            [](const TransformerModel& m, const Tokens& tokens, std::optional<std::vector<std::string>> names,
               std::optional<nb::dict> hooks, std::optional<nb::dict> captures, bool last_only) {
                HookNames points{m};
                NameFilter filter = names_filter(points, names);
                std::optional<Hooks> h = python_hooks(points, hooks, captures);
                ActivationCache cache;
                Tensor logits;
                {
                    nb::gil_scoped_release release;
                    logits = m.run_with_cache(tokens, cache, filter, h ? &*h : nullptr, last_only);
                }
                return nb::make_tuple(to_numpy(std::move(logits)), cache_to_dict(std::move(cache)));
            },
            "tokens"_a, "names"_a = nb::none(), "hooks"_a = nb::none(), "captures"_a = nb::none(),
            "last_only"_a = false,
            "(logits, {hook name: activation}) for the named hook points (all when names is None); logits as "
            "forward gives them (last_only: the last row's).")
        .def(
            "run_batch",
            [](const TransformerModel& m, const nb::list& prompts, const std::string& logits,
               std::optional<std::vector<std::string>> names, const std::string& rows,
               std::optional<std::vector<std::vector<int64_t>>> positions, nb::object hooks, int64_t max_rows,
               KVBatch* prefix, std::optional<std::vector<int64_t>> prefix_of) {
                std::vector<Tokens> toks;
                for (nb::handle p : prompts) {
                    if (nb::isinstance<nb::str>(p)) {
                        const std::string text = nb::cast<std::string>(p);
                        nb::gil_scoped_release release;
                        toks.push_back(m.tokenize(text));
                    } else {
                        toks.push_back(nb::cast<Tokens>(p));
                    }
                }
                BatchOptions o;
                o.logits = batch_rows(logits, "logits");
                o.capture_rows = batch_rows(rows, "rows");
                HookNames points{m};
                if (names) o.capture = names_filter(points, names);
                if (positions) o.positions = std::move(*positions);
                o.max_rows = max_rows;
                o.prefix = prefix;
                if (prefix_of) {
                    o.prefix_of = std::move(*prefix_of);
                } else if (prefix) {  // one prefix per prompt, in order
                    if (prefix->size() != std::ssize(toks))
                        throw std::invalid_argument("run_batch: prefix_of is needed unless prefix has one sequence per "
                                                    "prompt");
                    for (int64_t i = 0; i < prefix->size(); ++i) o.prefix_of.push_back(i);
                }
                // hooks: one dict for every prompt (run on the stacked passes), or a list with a dict (or None) per
                // prompt (each run on its prompt's rows).
                std::optional<Hooks> h;
                std::vector<std::optional<Hooks>> own;
                if (nb::isinstance<nb::dict>(hooks)) {
                    h = python_hooks(points, nb::cast<nb::dict>(hooks));
                    if (h) o.hooks = &*h;
                } else if (!hooks.is_none()) {
                    nb::list l = nb::cast<nb::list>(hooks);
                    if (l.size() != toks.size())
                        throw std::invalid_argument("run_batch: hooks: one dict per prompt (or one dict for all)");
                    own.resize(toks.size());
                    o.prompt_hooks.assign(toks.size(), nullptr);
                    for (size_t i = 0; i < toks.size(); ++i) {
                        if (!l[i].is_none()) own[i] = python_hooks(points, nb::cast<nb::dict>(l[i]));
                        if (own[i]) o.prompt_hooks[i] = &*own[i];
                    }
                }
                BatchResult r;
                {
                    nb::gil_scoped_release release;
                    r = run_batch(m, toks, o);
                }
                nb::list lg, acts;
                for (Tensor& t : r.logits) lg.append(to_numpy(std::move(t)));
                for (ActivationCache& c : r.activations) acts.append(cache_to_dict(std::move(c)));
                return nb::make_tuple(lg, acts);
            },
            "prompts"_a, "logits"_a = "last", "names"_a = nb::none(), "rows"_a = "all", "positions"_a = nb::none(),
            "hooks"_a = nb::none(), "max_rows"_a = 0, "prefix"_a = nb::none(), "prefix_of"_a = nb::none(),
            "Many prompts (token lists or strings) in as few passes as batching.max_rows allows, each in its own "
            "positions 0..: ([logits per prompt], [{hook name: activation} per prompt]). logits and rows choose the "
            "rows kept of the logits and of the activations of the hook points in names: 'all', 'last', 'positions' "
            "(positions: one list per prompt, negative from the end) or 'none'. names=None captures nothing. "
            "Ordinary captures follow shared hooks and precede per-prompt hooks. blocks.l.attn.hook_pattern "
            "keeps the selected queries' weights after masks, shaped (heads, rows, keys) including prefix keys. "
            "hooks: one dict, which "
            "sees the stacked passes (rows of every prompt), or a list with a dict (or None) per prompt, each seeing "
            "its prompt's rows, its Interventions run on the GPU there. "
            "At hook_pattern only Intervention.mask, in each prompt's own positions. prefix (a KVBatch from prefill): "
            "the prompts are suffixes, prompt i continuing sequence prefix_of[i] (default: i) at its positions on, "
            "only the suffixes' rows computed (many suffixes may share a prefix; the batch is left as it was). Rows "
            "and positions then count in the suffix; hook_pattern's keys, and masks' and hooks' positions, are the "
            "sequence's, prefix included.")
        .def(
            "prefill",
            [](const TransformerModel& m, const nb::list& prompts, int64_t max_rows) {
                std::vector<Tokens> toks;
                for (nb::handle p : prompts) {
                    if (nb::isinstance<nb::str>(p)) {
                        const std::string text = nb::cast<std::string>(p);
                        nb::gil_scoped_release release;
                        toks.push_back(m.tokenize(text));
                    } else {
                        toks.push_back(nb::cast<Tokens>(p));
                    }
                }
                nb::gil_scoped_release release;
                return prefill(m, toks, max_rows);
            },
            "prompts"_a, "max_rows"_a = 0,
            "Every prompt's keys and values (a KVBatch), in stacked passes, no logits: prefixes for run_batch(..., "
            "prefix=).")
        .def(
            "embed",
            [](const TransformerModel& m, const Tokens& tokens) {
                Tensor t;
                {
                    nb::gil_scoped_release release;
                    t = m.embed(tokens);
                }
                return to_numpy(std::move(t));
            },
            "tokens"_a, "The input to block 0, (T, d_model).")
        .def(
            "forward_from",
            [](const TransformerModel& m, int64_t layer, const FloatIn& resid) {
                Tensor r = from_numpy(resid), logits;
                {
                    nb::gil_scoped_release release;
                    logits = m.forward_from(layer, std::move(r));
                }
                return to_numpy(std::move(logits));
            },
            "layer"_a, "resid"_a, "Run blocks layer.. from their input resid (T, d_model); returns the logits.")
        .def(
            "final_norm",
            [](const TransformerModel& m, const FloatIn& resid) {
                Tensor r = from_numpy(resid), out;
                {
                    nb::gil_scoped_release release;
                    out = m.final_norm(r);
                }
                return to_numpy(std::move(out));
            },
            "resid"_a)
        .def(
            "logits_from_final",
            [](const TransformerModel& m, const FloatIn& normed) {
                Tensor r = from_numpy(normed), out;
                {
                    nb::gil_scoped_release release;
                    out = m.logits_from_final(r);
                }
                return to_numpy(std::move(out));
            },
            "normed"_a, "Unembedding (and final softcap) of final-normed rows (T, d_model).");

    // --- generation ----------------------------------------------------------------------
    nb::class_<PromptCache>(
        mod, "PromptCache",
        "Pass the complete prompt to generate(..., prompt_cache=cache). It reuses the longest matching prefix "
        "of cache.tokens up to the penultimate prompt token. The last prompt token runs to predict the first "
        "new token. Only processed positions are cached, so the last generated token can be absent. Reuse can "
        "change rounding. Changing models clears the cache. Editing hooks are refused. Use one call at a time.")
        .def(nb::init<>())
        .def_prop_ro(
            "tokens", [](const PromptCache& c) { return c.tokens; }, "The text the cache holds.")
        .def_prop_ro(
            "size", [](const PromptCache& c) { return c.kv.size(); }, "Positions held.")
        .def("__len__", [](const PromptCache& c) { return c.kv.size(); })
        .def_ro("reused", &PromptCache::reused, "Positions the last call took from the cache.")
        .def("clear", &PromptCache::clear);

    mod.def(
        "generate",
        [](const TransformerModel& m, nb::object prompt, int64_t max_new_tokens, double temperature, int64_t top_k,
           double top_p, uint64_t seed, std::optional<Tokens> stop_tokens, bool stop_at_eos,
           std::optional<nb::dict> hooks, nb::object on_token, std::optional<nb::dict> captures, bool trace,
           int64_t trace_top_k, bool trace_lens, bool trace_dla, int64_t trace_attention, int64_t speculate,
           const TransformerModel* draft, int64_t ngram, std::optional<nb::dict> stats,
           PromptCache* prompt_cache) -> nb::object {
            Tokens tokens;
            if (nb::isinstance<nb::str>(prompt)) {
                const std::string text = nb::cast<std::string>(prompt);
                nb::gil_scoped_release release;
                tokens = m.tokenize(text);
            } else {
                tokens = nb::cast<Tokens>(prompt);
            }
            GenerateOptions o;
            o.max_new_tokens = max_new_tokens;
            o.temperature = temperature;
            o.top_k = top_k;
            o.top_p = top_p;
            o.seed = seed;
            if (stop_tokens) o.stop_tokens = *stop_tokens;
            o.stop_at_eos = stop_at_eos;
            o.trace.top_k = trace_top_k;
            o.trace.lens = trace_lens;
            o.trace.dla = trace_dla;
            o.trace.attention_top = trace_attention;
            if (draft && speculate == 0) throw std::invalid_argument("draft needs speculate > 0");
            SpeculativeStats st;
            o.speculative.draft_tokens = speculate;
            o.speculative.draft = draft;
            o.speculative.ngram = ngram;
            o.speculative.stats = &st;
            int64_t clamped = 0;
            o.kv_clamped = &clamped;
            o.prompt_cache = prompt_cache;
            if (!on_token.is_none()) {
                if (!PyCallable_Check(on_token.ptr())) throw std::invalid_argument("on_token is not callable");
                nb::handle fn = on_token;  // borrowed: on_token outlives the call
                o.on_token = [fn](int64_t t) {
                    nb::gil_scoped_acquire gil;
                    nb::object r = fn(t);
                    return r.is_none() || nb::cast<bool>(r);
                };
            }
            std::optional<Hooks> h = python_hooks({m}, hooks, captures);
            std::vector<TraceStep> steps;
            Tokens out;
            {
                nb::gil_scoped_release release;
                out = generate(m, tokens, o, h ? &*h : nullptr, trace ? &steps : nullptr);
            }
            warn_numerics({.half = {}, .kv_clamped = clamped, .left_out = 0});
            if (stats) {
                (*stats)["steps"] = st.steps;
                (*stats)["drafted"] = st.drafted;
                (*stats)["accepted"] = st.accepted;
                (*stats)["reruns"] = st.reruns;
            }
            if (!trace) return nb::cast(out);
            nb::list list = trace_list(steps, o.trace);
            return nb::make_tuple(out, list);
        },
        "model"_a, "prompt"_a, "max_new_tokens"_a = 32, "temperature"_a = 0.0, "top_k"_a = 0, "top_p"_a = 1.0,
        "seed"_a = 0, "stop_tokens"_a = nb::none(), "stop_at_eos"_a = true, "hooks"_a = nb::none(),
        "on_token"_a = nb::none(), "captures"_a = nb::none(), "trace"_a = false, "trace_top_k"_a = 5,
        "trace_lens"_a = true, "trace_dla"_a = true, "trace_attention"_a = 0, "speculate"_a = 0,
        "draft"_a.none() = nb::none(), "ngram"_a = 3, "stats"_a = nb::none(), "prompt_cache"_a.none() = nb::none(),
        "New token ids continuing prompt (token ids, or text for the model's tokenizer), with a KV cache. Greedy at "
        "temperature 0; otherwise sampled from the top_k most likely and the fewest reaching top_p, reproducibly from "
        "seed. Stops at stop_tokens, the model's eos_tokens (unless stop_at_eos is False), or when on_token(token) "
        "returns False. hooks (editing) and captures (reading only) see the uncached prompt, then each new token "
        "used to predict another. With trace, returns (tokens, steps). Each step gives the position that predicted "
        "the token, its probability before sampling filters, the top tokens, (trace_lens) the logit lens at that "
        "position, (trace_dla) direct logit attribution of the chosen logit, "
        "(trace_attention > 0) each head's most attended positions. speculate=K: speculative decoding, each step "
        "proposing up to K tokens that the model checks in one pass, from draft (a smaller model with the same "
        "tokenizer) or else from earlier in the text (the tokens after the last occurrence of the last ngram tokens). "
        "Only the speed changes: greedy output is the same up to rounding, sampled output has the same distribution "
        "(a seed can give different tokens). After the prompt, hooks and captures see one row per "
        "call, kept tokens only, in order, so they can keep state or pick rows. Hooks whose edits can't be predicted "
        "get little or no speedup. A draft "
        "with a smaller vocabulary stops proposing once the text holds a token past it. A stats dict receives "
        "steps, drafted, accepted and reruns. Pass a PromptCache as prompt_cache to reuse matching processed "
        "positions. The last prompt token always runs when predicting a new token.");

    mod.def(
        "generate_batch",
        [](const TransformerModel& m, nb::list prompts, int64_t max_new_tokens, double temperature, int64_t top_k,
           double top_p, uint64_t seed, std::optional<Tokens> stop_tokens, bool stop_at_eos, nb::object hooks,
           nb::object captures, bool trace, int64_t trace_top_k, bool trace_lens, bool trace_dla) -> nb::object {
            std::vector<Tokens> ps;
            for (nb::handle p : prompts) {
                if (nb::isinstance<nb::str>(p)) {
                    const std::string text = nb::cast<std::string>(p);
                    nb::gil_scoped_release release;
                    ps.push_back(m.tokenize(text));
                } else {
                    ps.push_back(nb::cast<Tokens>(p));
                }
            }
            const size_t n = ps.size();
            // hooks / captures: one dict for every sequence, or a list with a dict (or None) per sequence.
            auto per_seq = [&](nb::object x, const char* what) {
                std::vector<std::optional<nb::dict>> v(n);
                if (x.is_none()) return v;
                if (nb::isinstance<nb::dict>(x)) {
                    for (auto& d : v) d = nb::cast<nb::dict>(x);
                    return v;
                }
                nb::list l = nb::cast<nb::list>(x);
                if (l.size() != n)
                    throw std::invalid_argument(std::string(what) + ": one per prompt (or one dict for all)");
                for (size_t i = 0; i < n; ++i)
                    if (!l[i].is_none()) v[i] = nb::cast<nb::dict>(l[i]);
                return v;
            };
            const std::vector<std::optional<nb::dict>> hs = per_seq(hooks, "hooks"), cs = per_seq(captures, "captures");
            std::vector<std::optional<Hooks>> built(n);
            std::vector<const Hooks*> ptrs(n, nullptr);
            bool any = false;
            HookNames points{m};
            for (size_t i = 0; i < n; ++i) {
                built[i] = python_hooks(points, hs[i], cs[i]);
                if (built[i]) {
                    ptrs[i] = &*built[i];
                    any = true;
                }
            }
            GenerateOptions o;
            o.max_new_tokens = max_new_tokens;
            o.temperature = temperature;
            o.top_k = top_k;
            o.top_p = top_p;
            o.seed = seed;
            if (stop_tokens) o.stop_tokens = *stop_tokens;
            o.stop_at_eos = stop_at_eos;
            o.trace.top_k = trace_top_k;
            o.trace.lens = trace_lens;
            o.trace.dla = trace_dla;
            int64_t clamped = 0;
            o.kv_clamped = &clamped;
            std::vector<std::vector<TraceStep>> traces;
            std::vector<Tokens> out;
            {
                nb::gil_scoped_release release;
                out = generate_batch(m, ps, o, any ? ptrs : std::vector<const Hooks*>{}, trace ? &traces : nullptr);
            }
            warn_numerics({.half = {}, .kv_clamped = clamped, .left_out = 0});
            if (!trace) return nb::cast(out);
            nb::list tl;
            for (auto& t : traces) tl.append(trace_list(t, o.trace));
            return nb::make_tuple(out, tl);
        },
        "model"_a, "prompts"_a, "max_new_tokens"_a = 32, "temperature"_a = 0.0, "top_k"_a = 0, "top_p"_a = 1.0,
        "seed"_a = 0, "stop_tokens"_a = nb::none(), "stop_at_eos"_a = true, "hooks"_a = nb::none(),
        "captures"_a = nb::none(), "trace"_a = false, "trace_top_k"_a = 5, "trace_lens"_a = true, "trace_dla"_a = true,
        "Several sequences at once, one stacked pass per step (the weights read once for all): sequence i continues "
        "prompts[i] (token ids, or text) as generate() would with seed + i. hooks / captures: one dict for every "
        "sequence, or a list with a dict (or None) per sequence, each seeing only its sequence's rows (hook_pattern is "
        "not available). Returns a list of new token lists, with trace=True (lists, per-sequence traces).");

    // --- analyses ------------------------------------------------------------------------
    mod.def(
        "logit_metric",
        [](const FloatIn& logits, int64_t pos, int64_t target, int64_t other) {
            return logit_metric(from_numpy(logits), pos, target, other);
        },
        "logits"_a, "pos"_a, "target"_a, "other"_a = -1);
    mod.def(
        "next_token_loss",
        [](const FloatIn& logits, const Tokens& tokens) { return next_token_loss(from_numpy(logits), tokens); },
        "logits"_a, "tokens"_a);

    mod.def(
        "logit_lens",
        [](const TransformerModel& m, const Tokens& tokens, int64_t pos, int64_t target, int64_t k) {
            std::vector<LensEntry> entries;
            {
                nb::gil_scoped_release release;
                entries = logit_lens(m, tokens, resolve_pos(tokens, pos), target, k);
            }
            return lens_list(entries, target);
        },
        "model"_a, "tokens"_a, "pos"_a = -1, "target"_a = -1, "k"_a = 5,
        "The residual stream after every sublayer decoded at pos with the final norm and unembedding.");

    mod.def(
        "logit_lens_batch",
        [](const TransformerModel& m, const std::vector<Tokens>& prompts, nb::object pos, nb::object target,
           int64_t k) {
            const std::vector<int64_t> p = int_list(pos), tg = int_list(target);
            std::vector<std::vector<LensEntry>> entries;
            {
                nb::gil_scoped_release release;
                entries = logit_lens_batch(m, prompts, p, tg, k);
            }
            nb::list out;
            for (size_t i = 0; i < entries.size(); ++i)
                out.append(lens_list(entries[i], tg.empty() ? -1 : tg.size() == 1 ? tg[0] : tg[i]));
            return out;
        },
        "model"_a, "prompts"_a, "pos"_a = -1, "target"_a = nb::none(), "k"_a = 5,
        "logit_lens for many prompts in stacked passes: pos and target are one value for all or a list per prompt "
        "(pos negative from each prompt's end). A list of logit_lens results.");

    mod.def(
        "lens_grid",
        [](const TransformerModel& m, const Tokens& tokens, int64_t k) {
            const auto stages = lens_stages(m);
            const int64_t T = std::ssize(tokens), V = m.cfg().vocab_size, S = std::ssize(stages);
            if (T == 0) throw std::invalid_argument("no tokens");
            k = std::max<int64_t>(1, std::min(k, V));
            std::vector<int64_t> top(S * T * k), rank(S * T, -1);
            std::vector<float> prob(S * T * k), next(S * T, std::numeric_limits<float>::quiet_NaN());
            {
                nb::gil_scoped_release release;
                std::set<std::string> needed;
                for (const auto& [label, hook] : stages) needed.insert(hook);
                ActivationCache cache;
                m.run_with_cache(tokens, cache, [&needed](const std::string& n) { return needed.contains(n); });
                const int64_t block = 64;  // rows unembedded at once: (block, V) logits at a time
                for (int64_t s = 0; s < S; ++s) {
                    const Tensor normed = m.final_norm(cache.at(stages[s].second));
                    for (int64_t r0 = 0; r0 < T; r0 += block) {
                        const int64_t r1 = std::min(T, r0 + block);
                        Tensor probs = m.logits_from_final(rows(normed, r0, r1));
                        for (int64_t p = r0; p < r1; ++p) {
                            const std::span<float> v = probs.row_view(p - r0);
                            softmax_(v);
                            const std::vector<int64_t> best = topk(v, k);
                            for (int64_t j = 0; j < k; ++j) {
                                top[(s * T + p) * k + j] = best[j];
                                prob[(s * T + p) * k + j] = v[best[j]];
                            }
                            if (p + 1 < T) {
                                next[s * T + p] = v[tokens[p + 1]];
                                rank[s * T + p] = rank_of(v, tokens[p + 1]);
                            }
                        }
                    }
                }
            }
            nb::dict d;
            std::vector<std::string> labels;
            for (const auto& [label, hook] : stages) labels.push_back(label);
            const size_t s = static_cast<size_t>(S), t = static_cast<size_t>(T), kk = static_cast<size_t>(k);
            d["stages"] = labels;
            d["top_tokens"] = to_numpy(std::move(top), {s, t, kk});
            d["top_probs"] = to_numpy(std::move(prob), {s, t, kk});
            d["next_prob"] = to_numpy(std::move(next), {s, t});
            d["next_rank"] = to_numpy(std::move(rank), {s, t});
            return d;
        },
        "model"_a, "tokens"_a, "k"_a = 5,
        "The logit lens at every position from one forward pass: stages, top_tokens and top_probs (stages, T, k), "
        "and next_prob / next_rank (stages, T): the probability and rank of the actual next token (NaN / -1 at the "
        "last position).");

    mod.def(
        "direct_logit_attribution",
        [](const TransformerModel& m, const Tokens& tokens, int64_t pos, int64_t target, int64_t other) {
            DLAResult r;
            {
                nb::gil_scoped_release release;
                r = direct_logit_attribution(m, tokens, resolve_pos(tokens, pos), target, other);
            }
            nb::dict d;
            d["labels"] = r.labels;
            const size_t n = r.values.size();
            d["values"] = to_numpy(std::move(r.values), {n});
            d["sum"] = r.sum;
            d["actual"] = r.actual;
            return d;
        },
        "model"_a, "tokens"_a, "pos"_a, "target"_a, "other"_a = -1,
        "The logit difference split into embeddings, heads, MLPs and norm bias; values sum to 'actual'.");

    mod.def(
        "direct_logit_attribution_batch",
        [](const TransformerModel& m, const std::vector<Tokens>& prompts, nb::object pos, nb::object target,
           nb::object other) {
            const std::vector<int64_t> p = int_list(pos), tg = int_list(target), ot = int_list(other);
            std::vector<DLAResult> rs;
            {
                nb::gil_scoped_release release;
                rs = direct_logit_attribution_batch(m, prompts, p, tg, ot);
            }
            nb::list out;
            for (DLAResult& r : rs) {
                nb::dict d;
                d["labels"] = r.labels;
                const size_t n = r.values.size();
                d["values"] = to_numpy(std::move(r.values), {n});
                d["sum"] = r.sum;
                d["actual"] = r.actual;
                out.append(d);
            }
            return out;
        },
        "model"_a, "prompts"_a, "pos"_a, "target"_a, "other"_a = nb::none(),
        "direct_logit_attribution for many prompts in stacked passes: pos, target and other are one value for all "
        "or a list per prompt. A list of its dicts.");

    mod.def(
        "head_scores",
        [](const TransformerModel& m, int64_t segment_len, int64_t n_samples, uint64_t seed) {
            HeadScores s;
            {
                nb::gil_scoped_release release;
                s = head_scores(m, segment_len, n_samples, seed);
            }
            nb::dict d;
            d["previous_token"] = to_numpy(std::move(s.previous_token));
            d["induction"] = to_numpy(std::move(s.induction));
            d["duplicate_token"] = to_numpy(std::move(s.duplicate_token));
            d["first_token"] = to_numpy(std::move(s.first_token));
            d["self"] = to_numpy(std::move(s.self));
            nb::list hops;
            for (const auto& h : s.top_two_hop) hops.append(nb::make_tuple(h.writer, h.reader, h.score));
            d["top_two_hop"] = hops;
            return d;
        },
        "model"_a, "segment_len"_a = 24, "n_samples"_a = 8, "seed"_a = 0,
        "Attention-head pattern scores on random repeated sequences, each (n_layers, max_heads).");

    mod.def(
        "patch",
        [](const TransformerModel& m, const Tokens& clean, const Tokens& corrupt, const std::string& site, int64_t pos,
           int64_t target, int64_t other, const std::string& method, int64_t steps, int64_t verify) {
            if (method != "exact" && method != "attribution" && method != "mixed")
                throw std::invalid_argument(
                    std::format("method must be 'exact', 'attribution' or 'mixed', not '{}'", method));
            PatchResult r;
            {
                nb::gil_scoped_release release;
                const int64_t p = resolve_pos(clean, pos);
                const bool heads = site == "heads";
                if (method == "exact")
                    r = heads ? patch_heads(m, clean, corrupt, p, target, other)
                              : patch_residual(m, clean, corrupt, site, p, target, other);
                else if (method == "attribution")
                    r = heads ? attribution_patch_heads(m, clean, corrupt, p, target, other, steps)
                              : attribution_patch_residual(m, clean, corrupt, site, p, target, other, steps);
                else
                    r = heads ? mixed_patch_heads(m, clean, corrupt, p, target, other, verify, steps)
                              : mixed_patch_residual(m, clean, corrupt, site, p, target, other, verify, steps);
            }
            return patch_dict(std::move(r));
        },
        "model"_a, "clean"_a, "corrupt"_a, "site"_a, "pos"_a, "target"_a, "other"_a = -1, "method"_a = "exact",
        "steps"_a = 1, "verify"_a = 10,
        "Activation patching clean -> corrupted. site: resid_pre, resid_mid, resid_post, attn_out, mlp_out (rows "
        "layers, "
        "columns positions) or heads (rows layers, columns heads). method: exact, attribution or mixed.");

    auto sparse_rows = [](Tensor (SparseModel::*method)(const Tensor&) const) {
        return [method](const SparseModel& m, const FloatIn& input) {
            Tensor result;
            {
                nb::gil_scoped_release release;
                result = (m.*method)(from_numpy(input));
            }
            return to_numpy(std::move(result));
        };
    };
    nb::class_<SparseModel>(mod, "SparseModel", "A top-k sparse autoencoder or transcoder.")
        .def_static(
            "load",
            [](const std::string& path, bool fp16) {
                nb::gil_scoped_release release;
                return SparseModel::load(path, fp16 ? WeightFormat::fp16 : WeightFormat::fp32);
            },
            "path"_a, "fp16"_a = false, "Load a sparse v1 file, optionally keeping matrices in fp16 when they fit.")
        .def_prop_ro("fp16", [](const SparseModel& m) { return m.weight_format() == WeightFormat::fp16; })
        .def_prop_ro("weight_bytes", &SparseModel::weight_bytes)
        .def_prop_ro("half_counts", [](const SparseModel& m) {
            const HalfCounts c = m.half_counts();
            return nb::make_tuple(c.runs, c.fell_back);
        })
        .def_prop_ro("kind", &SparseModel::kind)
        .def_prop_ro("input_hook", &SparseModel::input_hook)
        .def_prop_ro("output_hook", &SparseModel::output_hook)
        .def_prop_ro("d_in", &SparseModel::d_in)
        .def_prop_ro("d_out", &SparseModel::d_out)
        .def_prop_ro("width", &SparseModel::width)
        .def_prop_ro("k", &SparseModel::k)
        .def("encode", sparse_rows(&SparseModel::encode), "x"_a,
             "(rows, d_in) to (rows, width). Keep the k largest positive activations, lower indices first on ties.")
        .def("decode", sparse_rows(&SparseModel::decode), "z"_a, "Map (rows, width) features to (rows, d_out).")
        .def("reconstruct", sparse_rows(&SparseModel::reconstruct), "x"_a,
             "Map (rows, d_in) to (rows, d_out), decoding only active features.")
        .def(
            "feature_delta",
            [](const SparseModel& m, int64_t index, float amount) {
                Tensor delta;
                {
                    nb::gil_scoped_release release;
                    delta = m.feature_delta(index, amount);
                }
                return to_numpy(std::move(delta));
            },
            "index"_a, "amount"_a, "The (d_out,) vector to add at output_hook to shift one feature by amount.");

    nb::class_<JacobianLens>(mod, "JacobianLens",
                             "A fitted Jacobian lens: for each layer l of `layers`, J_l (d_model, d_model), the "
                             "model's average Jacobian from block l's output to the last block's.")
        .def_static("load", &JacobianLens::load, "path"_a, nb::call_guard<nb::gil_scoped_release>(),
                    "A lens file from fit_jacobian_lens, indra jlens-fit or python -m indranet_hf.jlens.")
        .def("save", &JacobianLens::save, "path"_a, "float32"_a = false, nb::call_guard<nb::gil_scoped_release>(),
             "Write the lens, in fp16 unless float32. Returns the layers kept in float32 because a value doesn't fit "
             "fp16.")
        .def_static("merge", &JacobianLens::merge, "lenses"_a, nb::call_guard<nb::gil_scoped_release>(),
                    "The prompt-weighted mean of lenses fitted on different prompts.")
        .def_ro("layers", &JacobianLens::layers)
        .def_ro("n_prompts", &JacobianLens::n_prompts)
        .def_prop_ro("d_model", &JacobianLens::d_model)
        .def(
            "jacobian", [](const JacobianLens& l, int64_t layer) { return to_numpy(l.at(layer).to_tensor()); },
            "layer"_a, "J_l, (d_model, d_model).")
        .def(
            "transport",
            [](const JacobianLens& l, int64_t layer, const FloatIn& h) {
                Tensor t = from_numpy(h);
                const bool one = t.dim() == 1;
                if (one) t = std::move(t).reshape({1, static_cast<int64_t>(h.size())});
                if (t.dim() != 2 || t.shape[1] != l.d_model())
                    throw std::invalid_argument("transport takes (d_model,) or (rows, d_model)");
                Tensor out = l.transport(layer, t);
                if (one) out = std::move(out).reshape({l.d_model()});
                return to_numpy(std::move(out));
            },
            "layer"_a, "h"_a, "J_l h, for one residual-stream vector or each row.")
        .def(
            "token_vector",
            [](const JacobianLens& l, const TransformerModel& m, int64_t layer, int64_t token) {
                return to_numpy(l.token_vector(m, layer, token));
            },
            "model"_a, "layer"_a, "token"_a, "The token's J-lens vector at a layer: row `token` of W_U J_l.")
        .def(
            "token_vectors",
            [](const JacobianLens& l, const TransformerModel& m, int64_t layer, const Tokens& ids) {
                Tensor out;
                {
                    nb::gil_scoped_release release;
                    out = l.token_vectors(m, layer, ids);
                }
                return to_numpy(std::move(out));
            },
            "model"_a, "layer"_a, "token_ids"_a, "Selected token vectors from this fitted lens, (tokens, d_model).");

    mod.def(
        "fit_jacobian_lens",
        [](const TransformerModel& m, const std::vector<Tokens>& prompts, const std::vector<int64_t>& layers,
           int64_t max_len, int64_t skip_first, bool fp16, const std::string& checkpoint, double checkpoint_seconds,
           const nb::object& progress) {
            JacobianLensOptions o = jlens_options(layers, max_len, skip_first, fp16, progress);
            o.checkpoint = checkpoint;
            o.checkpoint_seconds = checkpoint_seconds;
            JacobianLensReport report;
            o.report = &report;
            JacobianLens lens;
            {
                nb::gil_scoped_release release;
                lens = fit_jacobian_lens(m, prompts, o);
            }
            warn_numerics({.half = {}, .kv_clamped = 0, .left_out = report.non_finite});
            return lens;
        },
        "model"_a, "prompts"_a, "layers"_a = std::vector<int64_t>{}, "max_len"_a = 128, "skip_first"_a = 16,
        "fp16"_a = true, "checkpoint"_a = "", "checkpoint_seconds"_a = 300.0, "progress"_a = nb::none(),
        "Fit a JacobianLens on prompts (lists of token ids), at `layers` or every one but the last: about d_model "
        "backward passes per prompt. progress(done, total) is called after each prompt. With a checkpoint file, saves "
        "progress there and resumes from it. Prompts whose Jacobian has a NaN or an infinity are left out, with a "
        "RuntimeWarning.");

    mod.def(
        "jacobian_token_vectors",
        [](const TransformerModel& m, const std::vector<Tokens>& prompts, const std::vector<int64_t>& token_ids,
           const std::vector<int64_t>& layers, int64_t max_len, int64_t skip_first, bool fp16,
           const nb::object& progress) {
            JacobianLensOptions o = jlens_options(layers, max_len, skip_first, fp16, progress);
            JacobianLensReport report;
            o.report = &report;
            Tensor t;
            {
                nb::gil_scoped_release release;
                t = jacobian_token_vectors(m, prompts, token_ids, o);
            }
            warn_numerics({.half = {}, .kv_clamped = 0, .left_out = report.non_finite});
            return to_numpy(std::move(t));
        },
        "model"_a, "prompts"_a, "token_ids"_a, "layers"_a = std::vector<int64_t>{}, "max_len"_a = 128,
        "skip_first"_a = 16, "fp16"_a = true, "progress"_a = nb::none(),
        "Some tokens' J-lens vectors without fitting the whole lens: (layers, tokens, d_model), one backward pass per "
        "token and prompt.");

    mod.def(
        "jacobian_lens",
        [](const TransformerModel& m, const JacobianLens& lens, const Tokens& tokens, int64_t pos, int64_t target,
           int64_t k) {
            std::vector<LensEntry> entries;
            {
                nb::gil_scoped_release release;
                entries = jacobian_lens(m, lens, tokens, resolve_pos(tokens, pos), target, k);
            }
            return lens_list(entries, target);
        },
        "model"_a, "lens"_a, "tokens"_a, "pos"_a = -1, "target"_a = -1, "k"_a = 5,
        "The Jacobian lens at pos: each fitted layer decoded after its Jacobian, then the model's own output.");

    mod.def(
        "metric_gradients",
        [](const TransformerModel& m, const Tokens& tokens, int64_t pos, int64_t target, int64_t other,
           std::optional<std::vector<std::string>> names) {
            NameFilter filter = names_filter({m}, names);
            ActivationCache grads;
            float metric;
            {
                nb::gil_scoped_release release;
                metric = metric_gradients(m, tokens, resolve_pos(tokens, pos), target, other, grads, filter);
            }
            return nb::make_tuple(metric, cache_to_dict(std::move(grads)));
        },
        "model"_a, "tokens"_a, "pos"_a, "target"_a, "other"_a = -1, "names"_a = nb::none(),
        "(metric, {hook name: d metric / d activation}).");

    mod.def(
        "head_ablation",
        [](const TransformerModel& m, const Tokens& tokens, const std::string& mode,
           const std::vector<Tokens>& reference) {
            if (mode != "zero" && mode != "mean") throw std::invalid_argument("mode must be 'zero' or 'mean'");
            Tensor t;
            {
                nb::gil_scoped_release release;
                t = head_ablation(m, tokens, mode == "zero" ? Ablation::Zero : Ablation::Mean, reference);
            }
            return to_numpy(std::move(t));
        },
        "model"_a, "tokens"_a, "mode"_a = "zero", "reference"_a = std::vector<Tokens>{},
        "Increase in next-token loss when each head is ablated: (n_layers, max_heads).");

    mod.def(
        "composition_scores",
        [](const TransformerModel& m) {
            Composition c;
            {
                nb::gil_scoped_release release;
                c = composition_scores(m);
            }
            nb::dict d;
            d["labels"] = c.labels;
            d["q"] = to_numpy(std::move(c.q));
            d["k"] = to_numpy(std::move(c.k));
            d["v"] = to_numpy(std::move(c.v));
            return d;
        },
        "model"_a, "Q/K/V composition scores between heads (Elhage et al. 2021).");
    mod.def("composition_random_baseline", &composition_random_baseline, "model"_a, "n_pairs"_a = 64, "seed"_a = 0,
            nb::call_guard<nb::gil_scoped_release>());
    mod.def(
        "ov_copying_scores",
        [](const TransformerModel& m, int64_t max_tokens) {
            Tensor t;
            {
                nb::gil_scoped_release release;
                t = ov_copying_scores(m, max_tokens);
            }
            return to_numpy(std::move(t));
        },
        "model"_a, "max_tokens"_a = 1024,
        "How often each head's OV circuit copies a token to itself: (n_layers, max_heads).");
    mod.def(
        "head_weights",
        [](const TransformerModel& m, int64_t layer, int64_t head) {
            HeadWeights h;
            {
                nb::gil_scoped_release release;
                h = head_weights(m, layer, head);
            }
            nb::dict d;
            d["W_Q"] = to_numpy(std::move(h.W_Q));
            d["W_K"] = to_numpy(std::move(h.W_K));
            d["W_V"] = to_numpy(std::move(h.W_V));
            d["W_O"] = to_numpy(std::move(h.W_O));
            return d;
        },
        "model"_a, "layer"_a, "head"_a,
        "One head's W_Q, W_K, W_V (d_head, d_model) and W_O (d_model, d_head), norm folded in.");
}

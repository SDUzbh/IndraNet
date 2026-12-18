#include "tests.h"
#include "support/parallel.h"
#include "tfi/probe.h"

namespace {

const std::string classifier = R"({"version":1,"kind":"linear","input_hook":"hook_final","d_in":3,"d_out":2})";

}  // namespace

void test_probes() {
    const std::string path = std::format("/tmp/tfi_probe_{}.safetensors", ::getpid());
    Tensor w({2, 3}, {1, 2, -1, 0, -1, 1}), b({2}, {0.25f, -2.f});
    std::vector<TensorOut> weights{{"linear.weight", "F32", w.shape, w.ptr()}, {"linear.bias", "F32", b.shape, b.ptr()}};
    auto load = [&](const std::string& cfg) {
        save_safetensors(path, weights, {{"probe", cfg}});
        return ProbeModel::load(path, WeightFormat::fp16);
    };
    const auto before = device();
    set_device(Device::Cpu);
    const auto m = load(classifier);
    CHECK(m.kind() == "linear" && m.input_hook() == "hook_final");
    CHECK(m.d_in() == 3 && m.d_out() == 2 && m.weight_bytes() == 20);
    CHECK(m.weight_format() == WeightFormat::fp16);
    Tensor x({3, 3}, {1, 2, 3, -1, 1, 2, 4, 2, 0});
    set_setting("batching.max_rows", 2);
    check_close(m.predict(x), Tensor({3, 2}, {2.25f, -1, -0.75f, -1, 8.25f, -4}));
    reset_setting("batching.max_rows");
    check_close(m.predict(Tensor({0, 3})), Tensor({0, 2}));
    CHECK_THROWS(m.predict(Tensor({3})));
    CHECK_THROWS(m.predict(Tensor({1, 2})));
    CHECK_THROWS(m.predict(Tensor({1, 3}, std::numeric_limits<float>::quiet_NaN())));
    w.data[0] = 70000;
    const auto wide = load(classifier);
    CHECK(wide.weight_bytes() == 32 && wide.predict(x).data[0] == 70001.25f);
    CHECK_THROWS(wide.predict(Tensor({1, 3}, std::numeric_limits<float>::max())));
    w.data[0] = std::numeric_limits<float>::infinity();
    CHECK_THROWS(load(classifier));
    w.data[0] = 1;
    save_safetensors(path, weights, {});
    CHECK_THROWS(ProbeModel::load(path));
    CHECK_THROWS(load(classifier.substr(0, classifier.size() - 1) + R"(,"kind":"linear"})"));
    for (auto [key, bad] : std::vector<std::pair<std::string, std::string>>{{"version", "2"}, {"kind", R"("invalid")"},
                                                             {"input_hook", R"(" ")"}, {"d_in", "3.5"},
                                                             {"d_out", "1"}, {"d_in", "1e30"}}) {
        const size_t start = classifier.find(key) + key.size() + 2;
        CHECK_THROWS(load(classifier.substr(0, start) + bad + classifier.substr(classifier.find_first_of(",}", start))));
    }
    weights[0].shape = {3, 2};
    CHECK_THROWS(load(classifier));
    weights[0].shape = w.shape;
    weights[1].dtype = "F16";
    CHECK_THROWS(load(classifier));
    weights.pop_back();
    CHECK_THROWS(load(classifier));
    std::remove(path.c_str());
    set_device(before);
}

void test_probe_gpu() {
    if (!detail::Gpu::create()) {
        std::printf("     (no GPU device: GPU path not tested)\n");
        return;
    }
    const auto before = device();
    const std::string path = std::format("/tmp/tfi_probe_gpu_{}.safetensors", ::getpid());
    Tensor w({2, 3}, {1, 2, -1, 0, -1, 1}), b({2}, {0.25f, -2.f}), x({7, 3}, 1.f);
    save_safetensors(path, {{"linear.weight", "F32", w.shape, w.ptr()}, {"linear.bias", "F32", b.shape, b.ptr()}},
                     {{"probe", classifier}});
    auto m = ProbeModel::load(path, WeightFormat::fp16);
    const auto full = ProbeModel::load(path);
    std::remove(path.c_str());
    set_setting("batching.max_rows", 3);
    set_setting("placement.gpu_min_rows", 7);
    set_device(Device::Cpu);
    const auto expected = m.predict(x);
    CHECK(m.half_counts().runs == 0);
    set_device(Device::Both);
    const auto copy = m;
    std::vector<Tensor> results(3);
    detail::parallel_for(3, [&](int64_t i) { results[i] = copy.predict(x); });
    for (const auto& y : results) check_close(y, expected);
    CHECK(m.half_counts().runs == 9);
    m = full;
    set_device(Device::Gpu);
    x.at({6, 0}) = 70000;
    check_close(copy.predict(x), full.predict(x));
    CHECK(copy.half_counts().fell_back == 1 && full.half_counts().runs == 0);
    reset_setting("placement.gpu_min_rows");
    reset_setting("batching.max_rows");
    set_device(before);
}

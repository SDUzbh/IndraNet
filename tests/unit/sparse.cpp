#include "tests.h"
#include "tfi/sparse.h"

void test_sparse_models() {
    const std::string path = std::format("/tmp/tfi_unit_sparse_{}.safetensors", ::getpid());
    const std::string sae = R"({"version":1,"kind":"sae","input_hook":"hook_final","output_hook":"hook_final",)"
                            R"("d_in":2,"d_out":2,"width":4,"k":2})";
    const std::string transcoder = R"({"version":1,"kind":"transcoder","input_hook":"blocks.0.hook_mlp_in",)"
                                   R"("output_hook":"blocks.0.hook_mlp_out","d_in":2,"d_out":3,"width":4,"k":4})";
    Tensor encoder({4, 2}, {1, 0, 0, 1, 1, 0, 0, 1});
    Tensor bias({4}, {0, 1, 0, -1});
    Tensor decoder({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    Tensor output_bias({3}, {-1, 2, -3});
    std::vector<TensorOut> weights{{"encoder.weight", "F32", encoder.shape, encoder.ptr()},
                                   {"encoder.bias", "F32", bias.shape, bias.ptr()},
                                   {"decoder.weight", "F32", {2, 4}, decoder.ptr()},
                                   {"decoder.bias", "F32", {2}, output_bias.ptr()}};
    auto load = [&](const std::string& meta) {
        save_safetensors(path, weights, {{"sparse", meta}});
        return SparseModel::load(path);
    };
    auto m = load(sae);
    CHECK(m.kind() == "sae" && m.input_hook() == "hook_final" && m.output_hook() == m.input_hook());
    CHECK(m.d_in() == 2 && m.d_out() == 2 && m.width() == 4 && m.k() == 2);
    // Three tied positive features, two ties for the last slot, one positive and none.
    Tensor x({4, 2}, {2, 1, 2, 2, -1, 0, -1, -2});
    Tensor z({4, 4}, {2, 2, 0, 0, 2, 3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0});
    Tensor y({4, 2}, {5, 24, 7, 30, 1, 8, -1, 2});
    check_close(m.encode(x), z);
    check_close(m.decode(z), y);
    check_close(m.reconstruct(x), y);
    check_close(m.feature_delta(2, -2), Tensor({2}, {-6, -14}));
    check_close(m.decode(Tensor({1, 4}, {0, 0, -2, 0})), Tensor({1, 2}, {-7, -12}));
    check_close(m.reconstruct(Tensor({0, 2})), Tensor({0, 2}));
    CHECK_THROWS(m.encode(Tensor({2})));
    CHECK_THROWS(m.reconstruct(Tensor({2, 3})));
    CHECK_THROWS(m.decode(x));
    CHECK_THROWS(m.feature_delta(-1, 1));
    CHECK_THROWS(m.feature_delta(4, 1));
    CHECK_THROWS(m.feature_delta(1, std::numeric_limits<float>::infinity()));
    CHECK_THROWS(m.encode(Tensor({1, 2}, std::numeric_limits<float>::quiet_NaN())));

    // File, schema, dtype and shape checks.
    save_safetensors(path, weights, {});
    CHECK_THROWS(SparseModel::load(path));
    CHECK_THROWS(load("invalid"));
    CHECK_THROWS(load(transcoder));  // decoder has only two outputs
    const std::map<std::string, std::string> invalid{{"version", "2"}, {"kind", R"("other")"},
                                                     {"input_hook", R"(" ")"}, {"output_hook", R"("x")"},
                                                     {"d_in", "0"}, {"d_out", "1.5"}, {"width", "1e40"}, {"k", "5"}};
    for (const auto& [field, value] : invalid) {
        const std::string key = std::format("\"{}\":", field);
        const size_t at = sae.find(key) + key.size();
        CHECK_THROWS(load(sae.substr(0, at) + value + sae.substr(sae.find_first_of(",}", at))));
    }
    weights[0].shape = {2, 4};
    CHECK_THROWS(load(sae));
    weights[0].shape = encoder.shape;
    bias.data[1] = std::numeric_limits<float>::infinity();
    CHECK_THROWS(load(sae));
    bias.data[1] = 1;
    weights[1].dtype = "F16";
    CHECK_THROWS(load(sae));
    weights[1].dtype = "F32";

    std::vector<uint16_t> a(encoder.numel()), b(decoder.numel());
    detail::floats_to_halves(encoder.ptr(), a.data(), encoder.numel());
    detail::floats_to_halves(decoder.ptr(), b.data(), decoder.numel());
    weights[0] = {"encoder.weight", "F16", encoder.shape, a.data()};
    weights[2] = {"decoder.weight", "F16", decoder.shape, b.data()};
    weights[3].shape = output_bias.shape;
    auto t = load(transcoder);
    CHECK(t.kind() == "transcoder" && t.input_hook() == "blocks.0.hook_mlp_in");
    CHECK(t.output_hook() == "blocks.0.hook_mlp_out" && t.d_in() == 2 && t.d_out() == 3);
    auto features = linear(x, encoder, &bias);
    for (auto& f : features.data) f = std::max(0.f, f);
    check_close(t.encode(x), features);
    check_close(t.reconstruct(x), linear(features, decoder, &output_bias));
    check_close(t.decode(features), t.reconstruct(x));
    check_close(t.feature_delta(3, 0.5f), Tensor({3}, {2, 4, 6}));
    weights.pop_back();
    CHECK_THROWS(load(transcoder));
    std::remove(path.c_str());
}

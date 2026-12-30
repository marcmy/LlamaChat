#include "llama-model.h"

#include <cstdio>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

struct fixture {
    std::unique_ptr<llama_model> model;
    ggml_tensor output{};
    ggml_tensor input{};
    llama_meta_device_get_split_state_userdata ud{};

    fixture(llm_arch arch, uint32_t heads, uint32_t kv_heads, uint32_t head_k, uint32_t head_v, size_t devices) :
        model(llama_model_create(arch, llama_model_default_params())) {
        auto & hp = model->hparams;
        hp = {};
        hp.n_layer_all = 1;
        hp.n_head_arr[0] = heads;
        hp.n_head_kv_arr[0] = kv_heads;
        hp.n_embd_head_k_full = head_k;
        hp.n_embd_head_v_full = head_v;
        hp.is_recr_impl[0] = arch == LLM_ARCH_GLM5_NEXT;
        hp.n_embd_head_kda = arch == LLM_ARCH_GLM5_NEXT ? head_k : 0;
        hp.ssm_d_conv = 4;
        hp.kv_source_impl[0] = 0;
        output.type = GGML_TYPE_F32;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            output.ne[i] = 1;
            input.ne[i] = 1;
        }
        input.type = GGML_TYPE_F32;
        model->tensors_by_name.emplace_back("blk.0.attn_output.weight", &output);
        ud = {devices, model.get()};
    }

    ggml_backend_meta_split_state split(const char * name, int64_t width, int axis = 0) {
        ggml_set_name(&input, name);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            input.ne[i] = 1;
        }
        input.ne[axis] = width;
        return llama_meta_device_get_split_state(&input, &ud);
    }
};

static void expect_segments(const ggml_backend_meta_split_state & split, size_t devices, int axis,
        const std::vector<std::pair<int64_t, uint32_t>> & segments, const std::vector<int64_t> & granularity) {
    GGML_ASSERT(split.axis == axis && split.n_segments == segments.size());
    for (size_t i = 0; i < segments.size(); ++i) {
        GGML_ASSERT(split.nr[i] == segments[i].second);
        int64_t low = 0;
        for (size_t dev = 0; dev < devices; ++dev) {
            int64_t high = segments[i].first * (dev + 1) / devices;
            if (dev + 1 != devices) {
                high -= high % granularity[i];
            }
            GGML_ASSERT(split.ne[i * devices + dev] == high - low);
            low = high;
        }
    }
}

static void test_glm(uint32_t heads, uint32_t dim, uint32_t conv, size_t devices, bool replay) {
    fixture f(LLM_ARCH_GLM5_NEXT, heads, 0, dim, dim, devices);
    f.model->hparams.ssm_d_conv = conv;
    const int64_t inner = int64_t(heads) * dim;
    const int64_t gran = std::lcm(int64_t{128}, int64_t(dim));
    const int64_t state = inner * (conv - 1);
    if (replay) {
        // Pending columns use the same whole-head granularity, not a conv-window stride.
        // Replay retains the full window and at least the pending sequence slots.
        const uint32_t cols = 3 * (conv - 1 + 2);
        expect_segments(f.split("cache_r_l0", inner * cols), devices, 0, {{inner, cols}}, {gran});
        for (const auto * name : {"cache_spk_l0", "cache_spv_l0", "cache_spgb_l0"}) {
            expect_segments(f.split(name, inner * 3), devices, 0, {{inner, 3}}, {gran});
        }
    } else {
        expect_segments(f.split("cache_r_l0", state * 3), devices, 0, {{state, 3}}, {gran * (conv - 1)});
    }
}

static void test_qkv(llm_arch arch, uint32_t heads, uint32_t kv, uint32_t k, uint32_t v, bool gate) {
    fixture f(arch, heads, kv, k, v, 2);
    const int64_t qwidth = int64_t(heads) * k * (gate ? 2 : 1);
    const int64_t kwidth = int64_t(kv) * k;
    const int64_t vwidth = int64_t(kv) * v;
    const int64_t gq = int64_t(heads / kv) * k;
    const int64_t gk = k;
    const int64_t gv = v;
    const std::vector<std::pair<int64_t, uint32_t>> segments = k == v
        ? std::vector<std::pair<int64_t, uint32_t>>{{qwidth, 1}, {kwidth, 2}}
        : std::vector<std::pair<int64_t, uint32_t>>{{qwidth, 1}, {kwidth, 1}, {vwidth, 1}};
    const std::vector<int64_t> grans = k == v
        ? std::vector<int64_t>{gq * (gate ? 2 : 1), gk}
        : std::vector<int64_t>{gq, gk, gv};
    expect_segments(f.split("blk.0.attn_qkv.bias", qwidth + kwidth + vwidth), 2, 0, segments, grans);
    expect_segments(f.split("blk.0.attn_qkv.weight", qwidth + kwidth + vwidth, 1), 2, 1, segments, grans);
}

static void expect_rejected(fixture & f, const char * name, int64_t width) {
    bool rejected = false;
    try {
        f.split(name, width);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    GGML_ASSERT(rejected);
}

int main(int argc, char ** argv) {
    const std::string which = argc > 1 ? argv[1] : "all";
    auto run = [&](const char * name, auto fn) {
        if (which == "all" || which == name) {
            std::printf("%s\n", name);
            std::fflush(stdout);
            fn();
        }
    };
    run("controls", [] {
        test_glm(32, 128, 4, 3, false);
        test_glm(32, 128, 4, 3, true);
        test_glm(32, 128, 2, 3, true);
        test_glm(32, 128, 5, 2, true);
        test_qkv(LLM_ARCH_QWEN35, 16, 4, 64, 64, true);
        test_qkv(LLM_ARCH_FALCON, 16, 4, 64, 64, false);
        test_qkv(LLM_ARCH_MIMO2, 16, 4, 64, 32, false);
    });
    // These are synthetic shape descriptors only. No tensor storage is allocated.
    run("glm-conv-width", [] { test_glm(65536, 128, 65537, 3, false); });
    run("glm-inner-width", [] { test_glm(65537, 65536, 4, 2, false); });
    run("glm-replay-width", [] { test_glm(65537, 65536, 4, 2, true); });
    run("qkv-gated-width", [] {
        test_qkv(LLM_ARCH_QWEN35, 65536, 8, 32768, 32768, true);
        test_qkv(LLM_ARCH_QWEN35, 65536, 8, 65536, 65536, true);
    });
    run("qkv-width", [] { test_qkv(LLM_ARCH_MIMO2, 65536, 8, 65536, 32768, false); });
    run("undersized-replay", [] {
        fixture f(LLM_ARCH_GLM5_NEXT, 32, 0, 128, 128, 2);
        // One column short of the non-replay history is not a replay layout.
        expect_rejected(f, "cache_r_l0", int64_t{32} * 128 * 3 * 2);
    });
    run("invalid-head-ratio", [] {
        fixture f(LLM_ARCH_FALCON, 1, 2, 128, 128, 2);
        expect_rejected(f, "blk.0.attn_qkv.bias", 640);
    });
    run("invalid-dimensions", [] {
        fixture f(LLM_ARCH_GLM5_NEXT, UINT32_MAX, 0, UINT32_MAX, 1, 2);
        expect_rejected(f, "cache_r_l0", 384);
        fixture zero(LLM_ARCH_GLM5_NEXT, 0, 0, 128, 1, 2);
        expect_rejected(zero, "cache_spk_l0", 384);
        fixture kernel(LLM_ARCH_GLM5_NEXT, 4, 0, 128, 1, 2);
        kernel.model->hparams.ssm_d_conv = 0;
        expect_rejected(kernel, "cache_r_l0", 384);
        fixture empty_window(LLM_ARCH_GLM5_NEXT, 4, 0, 128, 1, 2);
        empty_window.model->hparams.ssm_d_conv = 1;
        expect_rejected(empty_window, "cache_r_l0", 0);
        fixture repeats(LLM_ARCH_GLM5_NEXT, 1, 0, 128, 1, 2);
        expect_rejected(repeats, "cache_spk_l0", int64_t{128} * (int64_t{UINT32_MAX} + 1));
        fixture truncated(LLM_ARCH_FALCON, 65536, 65536, 65536, 65536, 2);
        expect_rejected(truncated, "blk.0.attn_qkv.bias", int64_t{1} << 32);
    });
    return 0;
}

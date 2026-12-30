#include "models/models.h"
#include "llama-memory-recurrent.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cinttypes>
#include <cstring>
#include <cstdio>
#include <set>
#include <vector>

static void test_graph(bool version7, bool fused, bool qrwkv, uint32_t n_embd, uint32_t head_size,
                       uint32_t n_seq_tokens, uint32_t n_seqs, uint32_t cache_head, bool compute = false) {
    const llm_arch arch = version7 ? LLM_ARCH_RWKV7 : qrwkv ? LLM_ARCH_RWKV6QWEN2 : LLM_ARCH_RWKV6;
    std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
    model->hparams = {};
    auto & hp = model->hparams;
    hp.n_layer_all = 1;
    hp.n_embd = n_embd;
    hp.wkv_head_size = head_size;
    hp.token_shift_count = qrwkv ? 1 : 2;
    hp.n_head_arr[0] = n_embd / head_size;
    hp.n_head_kv_arr[0] = qrwkv ? hp.n_head_arr[0] / 2 : hp.n_head_arr[0];
    model->layers.resize(1);

    llama_ubatch ubatch = {};
    ubatch.n_seq_tokens = n_seq_tokens;
    ubatch.n_seqs = ubatch.n_seqs_unq = n_seqs;
    GGML_ASSERT(uint64_t(n_seq_tokens) * n_seqs <= UINT32_MAX);
    ubatch.n_tokens = n_seq_tokens * n_seqs;

    // Boundary cases construct metadata only; the small control also computes on CPU.
    llama_memory_recurrent mem(*model, !compute, GGML_TYPE_F32, GGML_TYPE_F32, false,
                               cache_head + n_seqs, cache_head + n_seqs, 0, false, nullptr);
    mem.head = cache_head;
    mem.n = n_seqs;
    llama_memory_recurrent_context mctx(&mem, {ubatch});
    llama_adapter_loras loras;
    llm_graph_result result(1024);
    llm_graph_params params = {};
    params.model = model.get();
    params.ubatch = ubatch;
    params.mctx = &mctx;
    params.loras = &loras;
    params.res = &result;

    auto * ctx = result.get_ctx();
    auto & layer = model->layers[0];
    auto weight = [&](int64_t n) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n); };
    auto matrix = [&](int64_t n, int64_t m) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, m); };

    layer.time_mix_receptance = matrix(n_embd, n_embd);
    const int64_t n_kv = int64_t(hp.n_head_kv_arr[0]) * head_size;
    layer.time_mix_key = matrix(n_embd, n_kv);
    layer.time_mix_value = matrix(n_embd, n_kv);
    layer.time_mix_output = matrix(n_embd, n_embd);
    if (version7) {
        layer.time_mix_w0 = weight(n_embd);
        layer.time_mix_w1 = matrix(n_embd, 1);
        layer.time_mix_w2 = matrix(1, n_embd);
        layer.time_mix_a0 = weight(n_embd);
        layer.time_mix_a1 = matrix(n_embd, 1);
        layer.time_mix_a2 = matrix(1, n_embd);
        layer.time_mix_k_k = weight(n_embd);
        layer.time_mix_k_a = weight(n_embd);
        layer.time_mix_r_k = weight(n_embd);
        if (fused) {
            layer.time_mix_g1 = matrix(n_embd, 1);
            layer.time_mix_g2 = matrix(1, n_embd);
            layer.time_mix_ln = weight(n_embd);
            layer.time_mix_ln_b = weight(n_embd);
        }
        layer.time_mix_lerp_fused = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd, 1, 1, fused ? 6 : 5);
    } else {
        layer.time_mix_w1 = matrix(n_embd, 5);
        layer.time_mix_w2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_embd, 5);
        layer.time_mix_lerp_x = weight(n_embd);
        if (fused) {
            layer.time_mix_lerp_fused = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd, 1, 1, 5);
        } else {
            layer.time_mix_lerp_w = weight(n_embd);
            layer.time_mix_lerp_k = weight(n_embd);
            layer.time_mix_lerp_v = weight(n_embd);
            layer.time_mix_lerp_r = weight(n_embd);
            layer.time_mix_lerp_g = weight(n_embd);
        }
        if (!qrwkv) {
            layer.time_mix_first = matrix(head_size, n_embd/head_size);
        }
        layer.time_mix_decay = weight(n_embd);
        layer.time_mix_decay_w1 = matrix(n_embd, 1);
        layer.time_mix_decay_w2 = matrix(1, n_embd);
        layer.time_mix_gate = matrix(n_embd, n_embd);
        layer.time_mix_ln = weight(n_embd);
        layer.time_mix_ln_b = weight(n_embd);
    }

    auto * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_seq_tokens, n_seqs);
    auto * prev = ggml_dup_tensor(ctx, cur);
    llm_graph_input_rs * inp = nullptr;
    if (version7) {
        llm_build_rwkv7_base builder(params);
        ggml_tensor * first = nullptr;
        inp = builder.build_rs_inp();
        cur = builder.build_rwkv7_time_mix(inp, cur, prev, first, ubatch, 0);
    } else {
        llm_build_rwkv6_base builder(params);
        inp = builder.build_rs_inp();
        cur = builder.build_rwkv6_time_mix(inp, cur, prev, ubatch, 0);
    }
    ggml_build_forward_expand(result.get_gf(), cur);

    const int64_t token_elements = int64_t(n_embd) * ubatch.n_tokens;
    const int64_t state_elements = int64_t(n_embd) * head_size * n_seqs;
    const int mix_count = version7 && fused ? 6 : 5;
    ggml_tensor * mix_src = nullptr;
    std::set<size_t> mix_offsets;
    bool found_output = false, found_state = false, found_store = false;

    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->op != GGML_OP_VIEW) {
            continue;
        }
        auto * src = t->src[0];
        if (src->ne[0] == n_embd && src->ne[3] == mix_count &&
                t->ne[0] == n_embd && t->ne[1] == ubatch.n_tokens) {
            if (mix_src == nullptr) {
                mix_src = src;
            }
            GGML_ASSERT(src == mix_src);
            GGML_ASSERT(mix_offsets.insert(t->view_offs).second);
        }
        if ((src->op == GGML_OP_RWKV_WKV6 || src->op == GGML_OP_RWKV_WKV7 || src->op == GGML_OP_GATED_LINEAR_ATTN) &&
                t->ne[0] == token_elements && t->view_offs == 0) {
            found_output = true;
        }
        if ((src->op == GGML_OP_RWKV_WKV6 || src->op == GGML_OP_RWKV_WKV7 || src->op == GGML_OP_GATED_LINEAR_ATTN) &&
                t->ne[0] == state_elements && t->view_offs == size_t(token_elements) * sizeof(float)) {
            found_state = true;
        }
        if (src == mctx.get_s_l(0) && t->ne[0] == state_elements &&
                t->view_offs == size_t(cache_head) * size_t(n_embd) * head_size * sizeof(float)) {
            found_store = true;
        }
    }
    GGML_ASSERT(mix_offsets.size() == size_t(mix_count));
    for (int i = 0; i < mix_count; ++i) {
        GGML_ASSERT(mix_offsets.count(size_t(i) * size_t(token_elements) * sizeof(float)) == 1);
    }
    GGML_ASSERT(found_output && found_state && found_store);
    std::printf("RWKV%d%s %s graph: embd=%u, tokens=%u, sequences=%u, head=%u: passed\n",
                version7 ? 7 : 6, qrwkv ? "q" : "", fused ? "fused/gated" : "legacy/ungated", n_embd,
                ubatch.n_tokens, n_seqs, cache_head);

    if (compute) {
        ggml_backend_ptr backend(ggml_backend_cpu_init());
        ggml_backend_cpu_set_n_threads(backend.get(), 1);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend.get()));
        GGML_ASSERT(buffer);
        unsigned leaf = 0;
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_NONE && t->type == GGML_TYPE_F32) {
                std::vector<float> data(ggml_nelements(t));
                ++leaf;
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = 0.02f * (int(i % 13) - 6) + 0.001f * leaf;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            }
        }
        std::vector<int32_t> cells(n_seqs);
        for (uint32_t i = 0; i < n_seqs; ++i) {
            cells[i] = cache_head + i;
        }
        ggml_backend_tensor_set(inp->s_copy, cells.data(), 0, cells.size() * sizeof(int32_t));
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), result.get_gf()) == GGML_STATUS_SUCCESS);
        std::vector<float> values(ggml_nelements(cur));
        ggml_backend_tensor_get(cur, values.data(), 0, ggml_nbytes(cur));
        std::vector<float> states(state_elements);
        ggml_backend_tensor_get(mctx.get_s_l(0), states.data(), cache_head * mctx.get_s_l(0)->nb[1],
                                states.size() * sizeof(float));
        // The preceding cache cell is outside this ubatch and must stay zero.
        std::vector<float> preceding(n_embd * size_t(head_size));
        ggml_backend_tensor_get(mctx.get_s_l(0), preceding.data(), 0, preceding.size() * sizeof(float));
        GGML_ASSERT(std::all_of(preceding.begin(), preceding.end(), [](float x) { return x == 0.0f; }));
        uint64_t checksum = 0;
        for (auto & data : {values, states}) {
            GGML_ASSERT(std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }));
            GGML_ASSERT(std::any_of(data.begin(), data.end(), [](float x) { return x != 0.0f; }));
            for (float value : data) {
                uint32_t bits;
                std::memcpy(&bits, &value, sizeof(bits));
                checksum = checksum * 31 + bits;
            }
        }
        std::printf("CPU output and state checksum: %016" PRIx64 "\n", checksum);
    }
}

int main() {
    llama_backend_init();
    for (bool version7 : {false, true}) {
        for (bool fused : {false, true}) {
            for (bool qrwkv : {false, true}) {
                if (version7 && qrwkv) {
                    continue;
                }
                // Use a 64-element head, as in the existing CPU recurrent kernel tests.
                test_graph(version7, fused, qrwkv, 128, 64, 3, 2, 1, true);
                if (sizeof(size_t) >= 8) {
                    // These are metadata-only graph shapes; no large tensor allocation or inference.
                    test_graph(version7, fused, qrwkv, 65536, 1, 65537, 1, 1);
                    test_graph(version7, fused, qrwkv, 65536, 16384, 1, 5, 5);
                }
            }
        }
    }
    llama_backend_free();
}

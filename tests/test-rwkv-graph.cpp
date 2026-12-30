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

// Construct the actual delta-net store graph. Large cases use metadata only;
// the small case also executes on CPU and checks neighboring cache cells.
static void test_delta_net_store(uint32_t dim, uint32_t heads, uint32_t cache_head, bool compute) {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN35, llama_model_default_params()));
    auto & hp = model->hparams;
    hp = {};
    hp.n_layer_all = 1;
    hp.n_embd = dim;
    hp.ssm_d_state = dim;
    hp.ssm_dt_rank = heads;
    hp.ssm_n_group = heads;
    hp.ssm_d_inner = dim * heads;
    hp.ssm_d_conv = 2;
    hp.is_recr_impl[0] = true;
    model->layers.resize(1);

    constexpr uint32_t n_seqs = 2;
    llama_ubatch ubatch = {};
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs = ubatch.n_seqs_unq = n_seqs;
    ubatch.n_tokens = n_seqs;
    llama_memory_recurrent mem(*model, !compute, GGML_TYPE_F32, GGML_TYPE_F32, false,
                               cache_head + n_seqs + 1, cache_head + n_seqs + 1, 0, false, nullptr);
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

    llm_build_delta_net_base builder(params);
    auto * ctx = result.get_ctx();
    auto * cache = mctx.get_s_l(0);
    auto * inp = builder.build_rs_inp();
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, heads, 1, n_seqs);
    auto * k = ggml_dup_tensor(ctx, q);
    auto * v = ggml_dup_tensor(ctx, q);
    auto * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, heads, 1, n_seqs);
    auto * b = ggml_dup_tensor(ctx, g);
    auto * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, dim, heads, n_seqs);
    auto * out = builder.build_recurrent_attn(inp, cache, q, k, v, g, b, state, 0);
    ggml_build_forward_expand(result.get_gf(), out);

    const size_t expected = size_t(cache_head) * cache->nb[1];
    size_t found = 0;
    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->op == GGML_OP_VIEW && t->src[0] == cache) {
            ++found;
            // This must identify the actual destination, not merely fit in the backing tensor.
            GGML_ASSERT(t->view_offs == expected);
            GGML_ASSERT(t->ne[0] == cache->ne[0] && t->ne[1] == n_seqs);
        }
    }
    GGML_ASSERT(found == 1);
    std::printf("delta-net cache store offset: %zu bytes, passed\n", expected);

    if (compute) {
        ggml_backend_ptr backend(ggml_backend_cpu_init());
        ggml_backend_cpu_set_n_threads(backend.get(), 1);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend.get()));
        GGML_ASSERT(buffer);
        for (auto * t : {q, k, v, g, b, state}) {
            std::vector<float> data(ggml_nelements(t));
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] = t == g ? -0.1f : 0.01f * (int(i % 13) - 6);
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), result.get_gf()) == GGML_STATUS_SUCCESS);
        std::vector<float> values(ggml_nelements(out));
        ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
        std::vector<float> states(size_t(cache->ne[0]) * n_seqs);
        ggml_backend_tensor_get(cache, states.data(), expected, states.size() * sizeof(float));
        std::vector<float> neighbor(cache->ne[0]);
        for (uint32_t cell : {cache_head - 1, cache_head + n_seqs}) {
            ggml_backend_tensor_get(cache, neighbor.data(), size_t(cell)*cache->nb[1], cache->nb[1]);
            GGML_ASSERT(std::all_of(neighbor.begin(), neighbor.end(), [](float x) { return x == 0.0f; }));
        }
        uint64_t checksum = 0;
        for (const auto & data : {values, states}) {
            GGML_ASSERT(std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }));
            GGML_ASSERT(std::any_of(data.begin(), data.end(), [](float x) { return x != 0.0f; }));
            for (float value : data) {
                uint32_t bits;
                std::memcpy(&bits, &value, sizeof(bits));
                checksum = checksum * 31 + bits;
            }
        }
        std::printf("delta-net CPU output and state checksum: %016" PRIx64 "\n", checksum);
    }
}

// These exercise the real cache constructor with no tensor allocation.
// All dimensions are theoretical; valid neighboring cases check the layout.
static void test_recurrent_cache_capacity() {
    struct test_case {
        const char * name;
        uint32_t dim, rank, group, conv, cells, rollback;
        bool replay, valid;
        int64_t r, s, rows;
    };
    const test_case cases[] = {
        {"ordinary-snapshot", 64, 2, 2, 4, 3, 2, false, true, 1152, 8192, 9},
        {"ordinary-replay", 64, 2, 2, 4, 3, 2, true, true, 2304, 8192, 3},
        {"history-signed-boundary", 1, 1, 1, uint32_t(INT32_MAX / 3 + 1), 1, 0, false, true, INT32_MAX / 3 * int64_t(3), 1, 1},
        {"history-signed-overflow", 1, 1, 1, uint32_t(INT32_MAX / 3 + 2), 1, 0, false, false, 0, 0, 0},
        {"state-signed-overflow", 32768, 3, 1, 2, 1, 0, false, false, 0, 0, 0},
        {"snapshot-index-boundary", 1, 1, 1, 2, 2, uint32_t(INT32_MAX / 2), false, true, 3, 1, int64_t(INT32_MAX) + 1},
        {"snapshot-index-overflow", 1, 1, 1, 2, 2, uint32_t(INT32_MAX), false, false, 0, 0, 0},
        {"snapshot-add-overflow", 1, 1, 1, 2, 2, UINT32_MAX, false, false, 0, 0, 0},
        {"replay-history-overflow", 1, 1, 1, uint32_t(INT32_MAX / 3 + 1), 1, 1, true, false, 0, 0, 0},
        {"replay-key-overflow", 64, 1, 1, 1, 1, 33554431u, true, false, 0, 0, 0},
        {"replay-value-overflow", 64, 2, 1, 1, 1, 16777215u, true, false, 0, 0, 0},
        {"replay-gate-overflow", 1, 1, 1, 1, 1, uint32_t(INT32_MAX / 2), true, false, 0, 0, 0},
        {"replay-add-overflow", 1, 1, 1, 2, 1, UINT32_MAX, true, false, 0, 0, 0},
    };
    bool ok = true;
    for (const auto & c : cases) {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN35, llama_model_default_params()));
        auto & hp = model->hparams;
        hp = {};
        hp.n_layer_all = 1;
        hp.n_embd = c.dim;
        hp.ssm_d_state = c.dim;
        hp.ssm_dt_rank = c.rank;
        hp.ssm_n_group = c.group;
        hp.ssm_d_inner = c.dim*c.rank;
        hp.ssm_d_conv = c.conv;
        hp.is_recr_impl[0] = true;
        model->layers.resize(1);
        try {
            llama_memory_recurrent mem(*model, true, GGML_TYPE_F32, GGML_TYPE_F32, false, c.cells, c.cells, c.rollback, c.replay, nullptr);
            llama_memory_recurrent_context mctx(&mem, {});
            if (!c.valid) {
                std::printf("%s: unexpectedly accepted\n", c.name);
                ok = false;
                continue;
            }
            GGML_ASSERT(mctx.get_r_l(0)->ne[0] == c.r && mctx.get_s_l(0)->ne[0] == c.s);
            GGML_ASSERT(mctx.get_r_l(0)->ne[1] == c.rows && mctx.get_s_l(0)->ne[1] == c.rows);
            if (std::strcmp(c.name, "snapshot-index-boundary") == 0) {
                mem.cells[1].src0 = 1;
                mem.cells[1].seq_id.insert(1);
                mem.set_rs_idx(1, c.rollback);
                GGML_ASSERT(mctx.s_copy(1) == INT32_MAX);
            }
            if (c.replay) {
                GGML_ASSERT(mctx.get_spk_l(0)->ne[0] == 384);
                GGML_ASSERT(mctx.get_spv_l(0)->ne[0] == 384);
                GGML_ASSERT(mctx.get_spgb_l(0)->ne[0] == 12);
            }
            std::printf("%s: valid cache dimensions\n", c.name);
        } catch (const std::runtime_error & e) {
            if (c.valid) {
                throw;
            }
            GGML_ASSERT(std::strstr(e.what(), "recurrent cache") != nullptr);
            std::printf("%s: rejected: %s\n", c.name, e.what());
        }
    }
    // PLE owns a separate convolution row. Its expanded replay history
    // can exceed the signed gather width even when the base row fits.
    for (const uint32_t kernel : {3u, 16777216u}) {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
        auto & hp = model->hparams;
        hp = {};
        hp.n_layer_all = 1;
        hp.n_embd = 64;
        hp.ssm_d_state = 64;
        hp.ssm_dt_rank = hp.ssm_n_group = 2;
        hp.ssm_d_inner = 128;
        hp.ssm_d_conv = 4;
        hp.is_recr_impl[0] = hp.is_ple_impl[0] = true;
        hp.dsv4_hc_mult = 1;
        hp.ple_n_heads = 1;
        hp.ple_ngram_size = 2;
        hp.ple_conv_kernel = kernel;
        model->layers.resize(1);
        bool rejected = false;
        try {
            llama_memory_recurrent mem(*model, true, GGML_TYPE_F32, GGML_TYPE_F32, false, 1, 1, 2, true, nullptr);
            llama_memory_recurrent_context mctx(&mem, {});
            if (kernel == 3) {
                GGML_ASSERT(mctx.get_p_l(0)->ne[0] == 448);
            }
        } catch (const std::runtime_error & e) {
            GGML_ASSERT(std::strstr(e.what(), "recurrent cache PLE replay") != nullptr);
            rejected = true;
            std::printf("PLE replay width: %s\n", e.what());
        }
        if (rejected != (kernel != 3)) {
            std::printf("PLE replay width: unexpected acceptance or rejection\n");
            ok = false;
        }
    }
    GGML_ASSERT(ok);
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
    if (sizeof(size_t) >= 8) {
        test_recurrent_cache_capacity();
    }
    test_delta_net_store(64, 2, 2, true);
    if (sizeof(size_t) >= 8) {
        test_delta_net_store(4096, 16, 15, false);
        test_delta_net_store(4096, 16, 16, false);
        test_delta_net_store(4096, 16, 17, false);
    }
    llama_backend_free();
}

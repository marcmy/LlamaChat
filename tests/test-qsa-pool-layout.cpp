#include "models/models.h"
#include "models/kpool-layout.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

struct pool_graph : llama_model_qwen4exp::graph {
    pool_graph(const llm_graph_params & params) : graph(params, no_build{}) {}
    using graph::build_inp_kpool_no_mem;
};

// Directly build the real no-memory input graph on a metadata-only context.
// In the small control, allocate just its four inputs and exercise set_input.
static bool run_qsa(uint32_t ratio, uint32_t budget, uint32_t tokens, bool valid, bool fill) {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
    model->hparams = {};
    model->hparams.n_layer_all = 1;
    model->hparams.indexer_kpool = ratio;
    model->hparams.indexer_top_k = budget;
    model->hparams.indexer_kpool_select_tail = true;
    model->layers.resize(1);
    llama_ubatch ubatch = {};
    ubatch.n_tokens = ubatch.n_seq_tokens = tokens;
    ubatch.n_seqs = ubatch.n_seqs_unq = 1;
    ubatch.n_pos = 4;
    llama_adapter_loras loras;
    llm_graph_result result(128);
    llm_graph_params params = {};
    params.model = model.get();
    params.ubatch = ubatch;
    params.loras = &loras;
    params.res = &result;
    pool_graph builder(params);
    try {
        builder.build_inp_kpool_no_mem();
    } catch (const std::runtime_error & e) {
        std::printf("QSA ratio=%u budget=%u tokens=%u: rejected: %s\n", ratio, budget, tokens, e.what());
        return !valid;
    }
    if (!valid) {
        std::printf("QSA ratio=%u budget=%u tokens=%u: unexpectedly accepted\n", ratio, budget, tokens);
        return false;
    }
    auto * ctx = result.get_ctx();
    auto * pools = ggml_get_first_tensor(ctx);
    auto * mask = ggml_get_next_tensor(ctx, pools);
    auto * tail = ggml_get_next_tensor(ctx, mask);
    auto * pos = ggml_get_next_tensor(ctx, tail);
    GGML_ASSERT(pools->ne[0] == ratio && pools->ne[1] == std::max<uint32_t>(tokens/ratio, 1));
    GGML_ASSERT(tail->ne[0] == ratio - 1 && tail->ne[1] == tokens);
    if (fill) {
        GGML_ASSERT(ratio == 4 && tokens == 7);
        std::vector<llama_seq_id> ids(tokens, 0);
        std::vector<llama_seq_id *> idp(tokens);
        std::vector<llama_pos> positions(4*tokens);
        for (uint32_t i = 0; i < tokens; ++i) {
            idp[i] = &ids[i];
            for (uint32_t p = 0; p < 4; ++p) {
                positions[p*tokens+i] = p*100+i;
            }
        }
        ubatch.seq_id = idp.data();
        ubatch.pos = positions.data();
        ggml_backend_ptr backend(ggml_backend_cpu_init());
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend.get()));
        GGML_ASSERT(buf);
        result.set_inputs(&ubatch);
        std::vector<int32_t> pool_values(4), tail_values(21), pool_pos(4);
        std::vector<ggml_fp16_t> mask_values(7);
        ggml_backend_tensor_get(pools, pool_values.data(), 0, ggml_nbytes(pools));
        ggml_backend_tensor_get(tail, tail_values.data(), 0, ggml_nbytes(tail));
        ggml_backend_tensor_get(pos, pool_pos.data(), 0, ggml_nbytes(pos));
        ggml_backend_tensor_get(mask, mask_values.data(), 0, ggml_nbytes(mask));
        GGML_ASSERT(pool_values == std::vector<int32_t>({0, 1, 2, 3}));
        GGML_ASSERT(tail_values == std::vector<int32_t>({
                    0,256,256, 0,1,256, 0,1,2, 256,256,256, 4,256,256, 4,5,256, 4,5,6}));
        GGML_ASSERT(pool_pos == std::vector<int32_t>({0,100,200,300}));
        for (uint32_t i = 0; i < tokens; ++i) {
            GGML_ASSERT(ggml_fp16_to_fp32(mask_values[i]) == (i < 3 ? -INFINITY : 0.0f));
        }
        std::printf("QSA actual pool, tail, position and mask payloads passed\n");
    }
    return true;
}

static void test_checked_pool_layout() {
    const auto rejects = [](auto fn) {
        bool rejected = false;
        try {
            fn();
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        GGML_ASSERT(rejected);
    };
    GGML_ASSERT(kpool_selection_width(4, UINT32_MAX - 3, 1, true) == 7);
    GGML_ASSERT(kpool_gather_count(2, INT32_MAX/2) == INT32_MAX - 1);
    rejects([] { kpool_gather_count(2, uint32_t(INT32_MAX/2) + 1); });
    rejects([] { kpool_gather_count(65536, 65536); });
    GGML_ASSERT(kpool_group_rows(255, 8) == 2048);
    GGML_ASSERT(kpool_group_rows(INT32_MAX, 1) == uint32_t(INT32_MAX) + 1);
    rejects([] { kpool_group_rows(INT32_MAX, 2); });
    kpool_check_float_dump(256, (1u << 24) - 255, false);
    kpool_check_float_dump(256, (1u << 24) - 256, true);
    rejects([] { kpool_check_float_dump(256, (1u << 24) - 254, false); });
    rejects([] { kpool_check_float_dump(256, (1u << 24) - 255, true); });
    rejects([] { kpool_cell_count(uint64_t(INT32_MAX) + 1); });
    if (sizeof(size_t) >= 8) {
        // The actual row-offset helper must preserve the full offset even
        // when a theoretical host tensor crosses the 32-bit element boundary.
        // No vector of this size is allocated.
        const size_t total = kpool_host_count<int32_t>(65537, 65536);
        GGML_ASSERT(kpool_row_offset(65536, 65536, total) == (uint64_t(1) << 32));
        rejects([&] { kpool_row_offset(65537, 65536, total); });
    }
    std::printf("QSA/GLM selection, gather, grouped rows, exact float and host offset boundaries passed\n");
}

int main() {
    llama_backend_init();
    test_checked_pool_layout();
    bool ok = run_qsa(4, 8, 7, true, true);
    // Large configured budget still selects just the actual small pool.
    ok &= run_qsa(4, UINT32_MAX - 3, 7, true, true);
    if (sizeof(size_t) >= 8) {
        // No actual buffers: two tokens with an impossible selection width.
        ok &= run_qsa(2147483649u, 2147483649u, 2, false, false);
        ok &= run_qsa(1073741825u, 1073741825u, 2, false, false);
        // The fallback's floating dump indices are not exact above 2^24.
        ok &= run_qsa(8388608u, 8388608u, 2, false, false);
    }
    llama_backend_free();
    return ok ? 0 : 1;
}

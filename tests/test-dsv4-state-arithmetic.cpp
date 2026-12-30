#include "llama-kv-cache-dsv4.h"
#include "llama-model.h"
#include "llama-batch.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static std::unique_ptr<llama_model> model_fixture(llm_arch arch) {
    std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
    model->hparams = {};
    model->hparams.n_layer_all = 1;
    model->layers.resize(1);
    return model;
}

static void test_small(llm_arch arch, uint32_t ratio, uint32_t rows, uint32_t rollback) {
    auto model = model_fixture(arch);
    constexpr uint32_t streams = 3, width = 2;
    llama_dsv4_comp_state state(*model, false, false, false, streams, ratio, rows, width, rollback, "test", nullptr);
    ggml_context_ptr ctx(ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    auto * kv = state.get_kv_all(ctx.get(), 0);
    auto * score = state.get_score_all(ctx.get(), 0);
    const int64_t n_rows = int64_t(rows) * streams * (1 + rollback);
    GGML_ASSERT(kv->ne[0] == width && kv->ne[1] == n_rows);
    GGML_ASSERT(score->ne[0] == width && score->ne[1] == n_rows);
    GGML_ASSERT(state.get_kv(ctx.get(), 0)->ne[1] == int64_t(rows) * streams);
    GGML_ASSERT(state.get_score(ctx.get(), 0)->ne[1] == int64_t(rows) * streams);

    std::vector<float> expected(n_rows * width), expected_score(n_rows * width);
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = float(i + 1);
        expected_score[i] = -float(i + 1);
    }
    ggml_backend_tensor_set(kv, expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_tensor_set(score, expected_score.data(), 0, expected_score.size() * sizeof(float));

    // Copy the active stream, while clearing all destination rollback planes.
    state.seq_cp(0, 1);
    state.apply_copies(state.sc_info);
    for (uint32_t d = 0; d <= rollback; ++d) {
        for (uint32_t i = 0; i < rows * width; ++i) {
            const size_t at = (size_t(d) * streams + 1) * rows * width + i;
            expected[at] = d == 0 ? expected[i] : 0.0f;
            expected_score[at] = d == 0 ? expected_score[i] : 0.0f;
        }
    }
    std::vector<float> actual(expected.size()), actual_score(expected.size());
    ggml_backend_tensor_get(kv, actual.data(), 0, actual.size() * sizeof(float));
    ggml_backend_tensor_get(score, actual_score.data(), 0, actual_score.size() * sizeof(float));
    GGML_ASSERT(actual == expected && actual_score == expected_score);

    // Compute real I32-indexed writes to the first and last state rows.
    auto * cur = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 2);
    auto * idxs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    auto * set_kv = state.cpy_kv(ctx.get(), cur, idxs, 0);
    auto * set_score = state.cpy_score(ctx.get(), cur, idxs, 0);
    auto * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, set_kv);
    ggml_build_forward_expand(gf, set_score);
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    ggml_backend_cpu_set_n_threads(backend.get(), 1);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    GGML_ASSERT(buf);
    const float replacement[] = { 13, 17, 19, 23 };
    const int32_t indices[] = { 0, int32_t(n_rows - 1) };
    ggml_backend_tensor_set(cur, replacement, 0, sizeof(replacement));
    ggml_backend_tensor_set(idxs, indices, 0, sizeof(indices));
    GGML_ASSERT(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);
    expected[0] = expected_score[0] = replacement[0];
    expected[1] = expected_score[1] = replacement[1];
    expected[expected.size() - 2] = expected_score[expected.size() - 2] = replacement[2];
    expected[expected.size() - 1] = expected_score[expected.size() - 1] = replacement[3];
    ggml_backend_tensor_get(kv, actual.data(), 0, actual.size() * sizeof(float));
    ggml_backend_tensor_get(score, actual_score.data(), 0, actual_score.size() * sizeof(float));
    GGML_ASSERT(actual == expected && actual_score == expected_score);
}

static void test_plans(llm_arch arch, uint32_t rollback) {
    auto model = model_fixture(arch);
    auto & hp = model->hparams;
    hp.n_layer_all = 2;
    model->layers.resize(2);
    hp.n_embd = 32;
    hp.n_head_arr[0] = hp.n_head_arr[1] = 1;
    hp.n_head_kv_arr[0] = hp.n_head_kv_arr[1] = 1;
    hp.n_embd_head_k_full = hp.n_embd_head_v_full = 128;
    hp.n_embd_head_k_swa = hp.n_embd_head_v_swa = 128;
    hp.n_swa = 16;
    hp.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hp.set_swa_pattern(0);
    hp.indexer_head_size = 64;
    const bool v41 = arch == LLM_ARCH_DEEPSEEK41;
    hp.dsv4_compress_ratios[0] = v41 ? 2 : 4;
    hp.dsv4_compress_ratios[1] = v41 ? 1 : 128;
    hp.dsv41_kv_src[0] = hp.dsv41_topk_src[0] = 0;
    hp.dsv41_kv_src[1] = hp.dsv41_topk_src[1] = 1;
    llama_kv_cache_dsv4 cache(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
            false, false, false, false, 256, 2, 8, rollback, nullptr, nullptr);

    const auto check = [&](const llama_kv_cache_dsv4_context::comp_plan & plan,
            const llama_dsv4_comp_state * state, uint32_t n_tokens, bool reserve) {
        const uint32_t rows = state->get_n_rows();
        const uint32_t total = rows * (1 + rollback);
        GGML_ASSERT(plan.state_restore_src_idxs.size() == (rollback ? rows : 0));
        GGML_ASSERT(plan.state_restore_dst_idxs.size() == (rollback ? rows : 0));
        const uint64_t snapshot_rows = uint64_t(rollback) * rows;
        GGML_ASSERT(plan.state_snapshot_src_idxs.size() == snapshot_rows);
        GGML_ASSERT(plan.state_snapshot_dst_idxs.size() == snapshot_rows);
        GGML_ASSERT(plan.n_visible.size() == n_tokens);
        uint64_t checksum = 0;
        const auto check_idxs = [&](const std::vector<int32_t> & values, uint32_t bound) {
            for (int32_t x : values) {
                GGML_ASSERT(x >= 0 && uint32_t(x) < bound);
                checksum = checksum * 31 + uint32_t(x);
            }
        };
        check_idxs(plan.state_restore_src_idxs, total);
        check_idxs(plan.state_restore_dst_idxs, rows);
        check_idxs(plan.state_snapshot_src_idxs, total + n_tokens);
        check_idxs(plan.state_snapshot_dst_idxs, total);
        check_idxs(plan.state_read_idxs, rows + n_tokens + 1);
        check_idxs(plan.state_persist_src_idxs, n_tokens);
        check_idxs(plan.state_persist_dst_idxs, rows);
        std::printf("%s plan: arch=%d ratio=%u rollback=%u count=%zu checksum=%llu\n",
                reserve ? "reserve" : "active", int(arch), state->get_ratio(), rollback,
                plan.state_snapshot_src_idxs.size(), (unsigned long long) checksum);
    };

    auto reserve = cache.init_full();
    GGML_ASSERT(reserve && reserve->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
    auto * reserve_ctx = static_cast<llama_kv_cache_dsv4_context *>(reserve.get());
    llama_batch_allocr allocator(1);
    auto u = allocator.ubatch_reserve(4, 2);
    check(reserve_ctx->get_csa_plan(u), cache.get_csa_state(), u.n_tokens, true);
    check(reserve_ctx->get_hca_plan(u), cache.get_hca_state(), u.n_tokens, true);
    check(reserve_ctx->get_lid_plan(u), cache.get_lid_state(), u.n_tokens, true);

    llama_batch_ext batch(8, hp.n_embd, hp.n_embd, 2, &cache, 0, 1);
    const std::vector<float> embd(hp.n_embd, 0.25f);
    for (uint32_t seq = 0; seq < 2; ++seq) {
        for (llama_pos pos = 0; pos < 4; ++pos) {
            const int32_t i = batch.add_token(seq);
            GGML_ASSERT(i >= 0);
            GGML_ASSERT(batch.set_token_embd(i, {embd.data(), 1, embd.size()}));
            GGML_ASSERT(batch.set_token_pos(i, &pos));
            GGML_ASSERT(batch.set_output(i, pos == 3));
        }
    }
    GGML_ASSERT(allocator.init(batch, model->vocab, false));
    auto active = cache.init_batch(allocator, 8, false);
    GGML_ASSERT(active && active->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
    auto * active_ctx = static_cast<llama_kv_cache_dsv4_context *>(active.get());
    do {
        const auto & ubatch = active_ctx->get_ubatch();
        check(active_ctx->get_csa_plan(), cache.get_csa_state(), ubatch.n_tokens, false);
        check(active_ctx->get_hca_plan(), cache.get_hca_state(), ubatch.n_tokens, false);
        check(active_ctx->get_lid_plan(), cache.get_lid_state(), ubatch.n_tokens, false);
    } while (active_ctx->next());
}

static void test_invalid_context(llm_arch arch, uint32_t rollback, uint32_t ubatch) {
    auto model = model_fixture(arch);
    bool rejected = false;
    try {
        // Deliberately no model weights/raw cache metadata: layout validation
        // must throw before constructing the raw KV cache or allocating state.
        llama_kv_cache_dsv4 cache(*model, true, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, false, false, 256, 256, ubatch, rollback, nullptr, nullptr);
    } catch (const std::runtime_error & err) {
        rejected = std::strstr(err.what(), "I32 graph index range") != nullptr;
    }
    GGML_ASSERT(rejected);
}

static void test_large(uint32_t rollback, bool should_reject) {
    auto model = model_fixture(LLM_ARCH_DEEPSEEK4);
    bool rejected = false;
    try {
        // A real cache descriptor backed by a zero-byte dummy buffer, not by
        // billions of floats. The constructor allocates only tensor metadata.
        const llama_dsv4_comp_state state(*model, true, false, false, 256, 128, 128, 1, rollback, "metadata", nullptr);
        ggml_context_ptr ctx(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}));
        auto * kv = state.get_kv_all(ctx.get(), 0);
        auto * score = state.get_score_all(ctx.get(), 0);
        const int64_t expected = int64_t(256) * 128 * (int64_t(rollback) + 1);
        std::printf("rollback=%u expected %lld rows, kv=%lld score=%lld\n",
                rollback, (long long) expected, (long long) kv->ne[1], (long long) score->ne[1]);
        std::fflush(stdout);
        GGML_ASSERT(kv->ne[1] == expected && score->ne[1] == expected);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    GGML_ASSERT(rejected == should_reject);
}

int main(int argc, char ** argv) {
    llama_backend_init();
    if (argc == 1 || std::strcmp(argv[1], "controls") == 0) {
        for (uint32_t rollback : {0u, 2u}) {
            test_small(LLM_ARCH_DEEPSEEK4, 4, 8, rollback);
            test_small(LLM_ARCH_DEEPSEEK4, 128, 128, rollback);
            test_small(LLM_ARCH_DEEPSEEK41, 2, 2, rollback);
            test_small(LLM_ARCH_DEEPSEEK41, 1, 1, rollback);
            test_plans(LLM_ARCH_DEEPSEEK4, rollback);
            test_plans(LLM_ARCH_DEEPSEEK41, rollback);
        }
        if (sizeof(size_t) >= 8) {
            test_large(65534, false);
        }
    }
    if (argc == 1 || std::strcmp(argv[1], "overflow") == 0) {
        test_large(131071, true);
    }
    if (argc == 1 || std::strcmp(argv[1], "signed") == 0) {
        test_large(65535, true);
        // Still-representable persistent state, but appended scratch would
        // push the I32 graph indices over the limit after reserve rounds
        // up to complete sequence groups.
        test_invalid_context(LLM_ARCH_DEEPSEEK4, 65534, 32767);
        test_invalid_context(LLM_ARCH_DEEPSEEK41, 1048574, 2047);
        test_large(UINT32_MAX, true);
    }
    llama_backend_free();
}

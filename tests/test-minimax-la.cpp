#include "../src/models/minimax-01-la.h"
#include "../src/llama-vocab.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cstdio>
#include <vector>

static bool check_inputs(bool coupled) {
    constexpr int64_t heads = 2, nt = 3, ns = 2;
    llama_hparams hp = {};
    hp.n_layer_all = 1;
    hp.n_head_arr[0] = heads;
    llm_graph_input_la input(hp);
    ggml_context_ptr ctx(ggml_init({16*ggml_tensor_overhead(), nullptr, true}));
    input.inp_slopes = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, heads);

    // Give each view a sentinel row outside its declared shape. The old
    // unique-sequence index can address that row, but not outside this test's
    // actual allocation. It must never modify the sentinel.
    auto * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, heads, nt, ns + 1);
    auto * k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, heads, nt, ns + 1);
    auto * d = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, nt, nt, heads, ns + 1);
    input.inp_q_decay = ggml_view_4d(ctx.get(), q, 1, heads, nt, ns, q->nb[1], q->nb[2], q->nb[3], 0);
    input.inp_k_decay = ggml_view_4d(ctx.get(), k, 1, heads, nt, ns, k->nb[1], k->nb[2], k->nb[3], 0);
    input.inp_diag_decay = ggml_view_4d(ctx.get(), d, nt, nt, heads, ns, d->nb[1], d->nb[2], d->nb[3], 0);
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr));
    GGML_ASSERT(backend);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    GGML_ASSERT(buf);
    static constexpr float sentinel = 12345.0f;
    for (auto * t : {q, k, d}) {
        std::vector<float> fill(ggml_nelements(t), sentinel);
        ggml_backend_tensor_set(t, fill.data(), 0, ggml_nbytes(t));
    }
    // Use the real batch allocator that hybrid memory uses for a
    // non-sequential equal split. Coupled IDs can share one sequence set.
    llama_batch_ext batch(nt*ns, 2, 2, 4, nullptr, 0, 1);
    const float embedding[] = {0.0f, 0.0f};
    for (llama_seq_id s = 0; s < ns; ++s) {
        for (llama_pos pos = 0; pos < nt; ++pos) {
            const int32_t idx = batch.add_token(coupled && s == 1 ? 2 : s);
            GGML_ASSERT(idx >= 0);
            if (coupled && s == 0) {
                GGML_ASSERT(batch.add_seq(idx, 1));
            }
            GGML_ASSERT(batch.set_token_embd(idx, {embedding, 1, 2}));
            GGML_ASSERT(batch.set_token_pos(idx, &pos));
            GGML_ASSERT(batch.set_output(idx, pos == nt-1));
        }
    }
    llama_vocab vocab;
    llama_batch_allocr balloc(1);
    GGML_ASSERT(balloc.init(batch, vocab, false));
    const auto ub = balloc.split_equal(nt*ns, false, 0);
    GGML_ASSERT(ub.n_seqs == ns && ub.n_seq_tokens == nt && ub.n_seqs_unq == (coupled ? 3u : 2u));
    GGML_ASSERT(!coupled || ub.seq_idx[ub.seq_id[nt][0]] == 2);
    input.set_input(&ub);

    float slopes[heads];
    ggml_backend_tensor_get(input.inp_slopes, slopes, 0, sizeof(slopes));
    bool ok = true;
    for (auto * t : {q, k, d}) {
        std::vector<float> values(ggml_nelements(t));
        ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
        const auto row = t->nb[3]/sizeof(float);
        for (int s = 0; s < ns; ++s) {
            if (t == d) {
                for (int h = 0; h < heads; ++h) {
                    for (int j = 0; j < nt; ++j) {
                        for (int i = 0; i < nt; ++i) {
                            const float expected = j >= i ? -slopes[h]*(j-i) : -INFINITY;
                            ok &= values[s*row + h*nt*nt + j*nt + i] == expected;
                        }
                    }
                }
            } else {
                for (int i = 0; i < nt; ++i) {
                    for (int h = 0; h < heads; ++h) {
                        const float expected = -slopes[h]*(t == q ? i+1 : nt-i-1);
                        ok &= values[s*row + i*heads + h] == expected;
                    }
                }
            }
        }
        ok &= std::all_of(values.begin() + ns*row, values.end(), [](float v) { return v == sentinel; });
    }
    printf("MiniMax decay input (%s): %s\n", coupled ? "coupled sequences" : "independent sequences", ok ? "passed" : "incorrect row or guard modified");
    return ok;
}

static bool check_layout() {
    bool ok = true;
    // At these dimensions both original signed subexpressions overflow.
    // Only allocate tensor metadata, never the large payload.
    if (sizeof(size_t) >= 8) {
        constexpr uint64_t nt = 46342, heads = 2, ns = 2;
        llama_minimax_la_validate_layout(heads, nt, ns, nt*ns);
        ggml_context_ptr ctx(ggml_init({2*ggml_tensor_overhead(), nullptr, true}));
        auto * mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, nt, nt, heads, ns);
        const size_t stride = size_t(nt)*sizeof(float);
        const size_t head = size_t(nt)*stride;
        const size_t seq = heads*head;
        ok &= llama_minimax_la_diag_row_offset(mask, 0, 1, 0) == head;
        ok &= llama_minimax_la_diag_row_offset(mask, 0, 0, nt-1) == (nt-1)*stride;
        ok &= llama_minimax_la_diag_row_offset(mask, 1, 1, nt-1) == 2*seq-stride;
        ok &= ggml_nbytes(mask) == 2*seq && mask->data == nullptr;
    }
    auto rejects = [&](uint64_t heads, uint64_t nt, uint64_t ns, uint64_t tokens) {
        try {
            llama_minimax_la_validate_layout(heads, nt, ns, tokens);
        } catch (const std::runtime_error &) {
            return true;
        }
        return false;
    };
    ok &= rejects(0, 1, 1, 1);
    ok &= rejects(1, 0, 1, 0);
    ok &= rejects(1, 1, 0, 0);
    ok &= rejects(1, 2, 2, 3);
    ok &= rejects(1, INT32_MAX, 2, uint64_t(INT32_MAX)*2);
    ok &= rejects(INT32_MAX, 1, 1, 1);
    ok &= rejects(UINT64_MAX, 2, 2, 4);
    // CPU ggml scale row partitioning and total mask byte size must fit.
    ok &= rejects(1, INT32_MAX, 1, INT32_MAX);
    if (sizeof(size_t) == 4) {
        ok &= rejects(2, 46342, 2, 92684);
    }
    printf("MiniMax decay metadata: %s\n", ok ? "passed" : "incorrect layout");
    return ok;
}

int main() {
    ggml_backend_load_all();
    const bool independent = check_inputs(false);
    const bool coupled = check_inputs(true);
    const bool layout = check_layout();
    return independent && coupled && layout ? 0 : 1;
}

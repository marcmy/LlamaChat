#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-io.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <numeric>
#include <string>
#include <vector>

// Small in-memory state stream, using the same backend tensor transfers as
// production state save/load; no filesystem or model fixtures are needed.
class kv_state_io : public llama_io_write_i, public llama_io_read_i {
public:
    std::vector<uint8_t> bytes;
    size_t cursor = 0;

    void write(const void * src, size_t n) override {
        const size_t off = bytes.size();
        bytes.resize(off + n);
        std::memcpy(bytes.data() + off, src, n);
    }
    void write_tensor(ggml_tensor * tensor, size_t off, size_t n) override {
        const size_t dst = bytes.size();
        bytes.resize(dst + n);
        ggml_backend_tensor_get(tensor, bytes.data() + dst, off, n);
    }
    void read(void * dst, size_t n) override {
        GGML_ASSERT(n <= bytes.size() - cursor);
        std::memcpy(dst, bytes.data() + cursor, n);
        cursor += n;
    }
    void read_tensor(ggml_tensor * tensor, size_t off, size_t n) override {
        GGML_ASSERT(n <= bytes.size() - cursor);
        ggml_backend_tensor_set(tensor, bytes.data() + cursor, off, n);
        cursor += n;
    }
    size_t n_bytes() override { return cursor; }
};

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

static void test_relative_position_buckets() {
    // T5 exact buckets, the logarithmic region, and saturation. Compare with
    // the original formula where its floating-to-integer conversion is defined.
    for (const bool bidirectional : {false, true}) {
        const uint32_t max_count = bidirectional ? 511 : 255;
        for (uint32_t count = 4; count <= max_count; ++count) {
            const int n = bidirectional ? count / 2 : count;
            const int exact = n / 2;
            for (int delta = -512; delta <= 512; ++delta) {
                const int distance = bidirectional ? std::abs(delta) : std::max(-delta, 0);
                const int offset = bidirectional && delta > 0 ? n : 0;
                int want = distance;
                if (distance >= exact) {
                    // Deliberately retain the legacy single-precision product
                    // and final floorf for the independent compatibility oracle.
                    const float legacy_product = logf(1.0 * distance / exact) * (n - exact);
                    want = std::min(n - 1, (int) floorf(exact + legacy_product / log(128.0 / exact)));
                }
                GGML_ASSERT(llama_relative_position_bucket(delta + 512, 512, count, bidirectional) == offset + want);
            }
        }
    }
    const auto lo = std::numeric_limits<llama_pos>::min();
    const auto hi = std::numeric_limits<llama_pos>::max();
    GGML_ASSERT(llama_relative_position_bucket(-1, hi, 32, false) == 31);
    GGML_ASSERT(llama_relative_position_bucket(lo, hi, 32, false) == 31);
    GGML_ASSERT(llama_relative_position_bucket(hi, lo, 32, false) == 0);
    GGML_ASSERT(llama_relative_position_bucket(lo, hi, 32, true) == 15);
    GGML_ASSERT(llama_relative_position_bucket(hi, lo, 32, true) == 31);
    GGML_ASSERT(llama_relative_position_bucket(hi, hi, 32, true) == 0);
}

int main() {
    test_relative_position_buckets();
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM_LOOP, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // No-alloc graph construction can exercise large dimensions without
    // allocating the corresponding (multi-GiB) tensor data.
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        for (bool v_trans : { false, true }) {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    v_trans, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            ggml_context_ptr ctx(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
            llama_ubatch ubatch = {};
            ubatch.n_tokens = 3;
            GGML_ASSERT(kv.build_input_v_idxs(ctx.get(), ubatch)->ne[0] == (v_trans ? 12 : 3));

            // The graph dimension is int64_t, not uint32_t: the narrow
            // multiplication must not wrap before conversion.
            if (sizeof(size_t) >= 8) {
                ubatch.n_tokens = uint32_t{1} << 30;
                const int64_t expected = v_trans ? int64_t{1} << 32 : int64_t{1} << 30;
                GGML_ASSERT(kv.build_input_v_idxs(ctx.get(), ubatch)->ne[0] == expected);
            }
        }
    }

    if (sizeof(size_t) >= 8) {
        // Reject a nonrepresentable index tensor even in a metadata-only
        // graph. The fake model and the cache itself allocate no weights.
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);
        model->hparams.n_embd_head_v_full = uint32_t{1} << 30;
        llama_kv_cache kv(*model, true, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                true, false, true, 1, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
        llama_ubatch ubatch = {};
        ubatch.n_tokens = UINT32_MAX;
        bool rejected = false;
        try {
            kv.build_input_v_idxs(ctx.get(), ubatch);
        } catch (const std::overflow_error &) {
            rejected = true;
        }
        GGML_ASSERT(rejected);
    }

    // The F32 Hadamard generator keeps its ordinary rotation matrix unchanged.
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);
        model->hparams.n_embd_head_k_full = 64;
        model->hparams.n_embd_head_v_full = 64;
        for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_Q8_0, type_v,
                    false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            auto * rot = kv.get_k_rot()[0];
            GGML_ASSERT(rot && rot->ne[0] == 64 && rot->ne[1] == 64 && rot->type == GGML_TYPE_F32);
            GGML_ASSERT((kv.get_v_rot()[0] != nullptr) == (type_v == GGML_TYPE_Q8_0));
            std::vector<float> matrix(64*64);
            ggml_backend_tensor_get(rot, matrix.data(), 0, ggml_nbytes(rot));
            for (int i = 0; i < 64; ++i) {
                GGML_ASSERT(matrix[i] == 0.125f);
                GGML_ASSERT(matrix[64 + i] == (i % 2 == 0 ? 0.125f : -0.125f));
            }
        }

        // The public context API already rejects a block-quantized V cache
        // without Flash Attention. Enforce that layout invariant at the
        // internal cache boundary as well.
        bool rejected = false;
        try {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                    true, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        GGML_ASSERT(rejected);
    }

    // Real host-backed K/V index tensors for two streams, both value layouts.
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        for (bool v_trans : { false, true }) {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    v_trans, false, false, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            ggml_context_ptr ctx(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
            llama_ubatch ubatch = {};
            ubatch.n_tokens = 4;
            auto * k = kv.build_input_k_idxs(ctx.get(), ubatch);
            auto * v = kv.build_input_v_idxs(ctx.get(), ubatch);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
            GGML_ASSERT(buf);
            llama_kv_cache::slot_info slots{};
            slots.strm = { 0, 1 };
            slots.idxs = {{ 2, 5 }, { 3, 7 }};
            kv.set_input_k_idxs(k, &ubatch, slots);
            kv.set_input_v_idxs(v, &ubatch, slots);
            const std::vector<int64_t> ordinary = { 2, 5, 35, 39 };
            const std::vector<int64_t> transposed = { 2, 34, 66, 98, 5, 37, 69, 101,
                                                      131, 163, 195, 227, 135, 167, 199, 231 };
            const auto * kd = static_cast<const int64_t *>(k->data);
            const auto * vd = static_cast<const int64_t *>(v->data);
            GGML_ASSERT(std::vector<int64_t>(kd, kd + k->ne[0]) == ordinary);
            GGML_ASSERT(std::vector<int64_t>(vd, vd + v->ne[0]) == (v_trans ? transposed : ordinary));

            // Reject impossible history length before resizing or reading input.
            std::vector<llama_token> prev;
            ubatch.n_tokens = UINT32_MAX;
            bool rejected = false;
            try {
                kv.get_prev_tokens(ubatch, UINT32_MAX, prev);
            } catch (const std::overflow_error &) {
                rejected = true;
            }
            GGML_ASSERT(rejected && prev.empty());
        }
    }

    // State save, restore and clear use the same transposed value offsets,
    // including scatter ranges. Distinct rows catch wrong-stride writes.
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);
        model->hparams.n_rel_attn_bkts = 32;
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                true, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        llama_token tokens[] = { 10, 11, 12, 13 };
        llama_pos positions[] = { 0, 1, 2, 3 };
        int32_t seq_counts[] = { 1, 1, 1, 1 };
        llama_seq_id seq_id = 0;
        llama_seq_id * seq_ids[] = { &seq_id, &seq_id, &seq_id, &seq_id };
        llama_ubatch ubatch = {};
        ubatch.n_tokens = 4;
        ubatch.n_seq_tokens = 4;
        ubatch.n_seqs = 1;
        ubatch.n_seqs_unq = 1;
        ubatch.n_pos = 1;
        ubatch.token = tokens;
        ubatch.pos = positions;
        ubatch.n_seq_id = seq_counts;
        ubatch.seq_id = seq_ids;
        ubatch.seq_id_unq = &seq_id;
        int32_t seq_idx[LLAMA_MAX_SEQ];
        std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
        seq_idx[0] = 0;
        ubatch.seq_idx = seq_idx;
        const auto slot = kv.find_slot(ubatch, false);
        GGML_ASSERT(!slot.empty());
        kv.apply_ubatch(slot, ubatch);

        std::vector<llama_token> prev;
        kv.get_prev_tokens(ubatch, 2, prev);
        const std::vector<llama_token> expected_prev = {
            LLAMA_TOKEN_NULL, LLAMA_TOKEN_NULL, LLAMA_TOKEN_NULL, 10, 10, 11, 11, 12,
        };
        GGML_ASSERT(prev == expected_prev);

        {
            ggml_context_ptr graph(ggml_init({ 5*ggml_tensor_overhead(), nullptr, true }));
            auto * bucket = ggml_new_tensor_2d(graph.get(), GGML_TYPE_I32, 4, 4);
            auto * pool_idxs = ggml_new_tensor_2d(graph.get(), GGML_TYPE_I32, 2, 2);
            auto * pool_pos  = ggml_new_tensor_1d(graph.get(), GGML_TYPE_I32, 2);
            auto * pool_mask = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F16, 2, 4);
            auto * tail_idxs = ggml_new_tensor_2d(graph.get(), GGML_TYPE_I32, 2, 4);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(graph.get(), ggml_backend_cpu_buffer_type()));
            GGML_ASSERT(buf);
            kv.set_input_pos_bucket(bucket, &ubatch);
            const auto * buckets = static_cast<const int32_t *>(bucket->data);
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    GGML_ASSERT(buckets[i*4 + j] == llama_relative_position_bucket(positions[j], positions[i], 32, false));
                }
            }
            kv.set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, &ubatch, slot, 2, 4);
            const auto * pi = static_cast<const int32_t *>(pool_idxs->data);
            const auto * pp = static_cast<const int32_t *>(pool_pos->data);
            const auto * ti = static_cast<const int32_t *>(tail_idxs->data);
            const auto * pm = static_cast<const ggml_fp16_t *>(pool_mask->data);
            const std::vector<int32_t> expected_pools = { 0, 1, 2, 3 };
            const std::vector<int32_t> expected_pos = { 0, 2 };
            const std::vector<int32_t> expected_tail = { 0, 0, 0, 1, 2, 2, 2, 3 };
            GGML_ASSERT(std::vector<int32_t>(pi, pi + 4) == expected_pools);
            GGML_ASSERT(std::vector<int32_t>(pp, pp + 2) == expected_pos);
            GGML_ASSERT(std::vector<int32_t>(ti, ti + 8) == expected_tail);
            const ggml_fp16_t minus_infinity = ggml_fp32_to_fp16(-INFINITY);
            for (int i = 0; i < 4; ++i) {
                GGML_ASSERT(pm[2*i] == (i < 2 ? minus_infinity : 0));
                GGML_ASSERT(pm[2*i + 1] == minus_infinity);
            }
        }

        ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
        auto * view = kv.get_v(ctx.get(), 0, 32, slot);
        GGML_ASSERT(view->data != nullptr);
        auto * values = static_cast<ggml_fp16_t *>(view->data);
        for (uint32_t row = 0; row < 4; ++row) {
            for (uint32_t cell = 0; cell < 32; ++cell) {
                values[row*32 + cell] = ggml_fp32_to_fp16(float(100*row + cell + 1));
            }
        }

        GGML_ASSERT(kv.seq_rm(0, 1, 2));
        kv_state_io state;
        kv.state_write(state);
        kv.clear(true);
        kv.state_read(state);
        GGML_ASSERT(state.cursor == state.bytes.size());
        kv_state_io copy;
        kv.state_write(copy);
        GGML_ASSERT(copy.bytes == state.bytes);
        kv_state_io sequence_state;
        kv.state_write(sequence_state, 0);
        for (uint32_t row = 0; row < 4; ++row) {
            GGML_ASSERT(values[row*32 + 0] == ggml_fp32_to_fp16(float(100*row + 1)));
            GGML_ASSERT(values[row*32 + 1] == ggml_fp32_to_fp16(float(100*row + 3)));
            GGML_ASSERT(values[row*32 + 2] == ggml_fp32_to_fp16(float(100*row + 4)));
        }
        kv.state_clear(0);
        for (uint32_t row = 0; row < 4; ++row) {
            GGML_ASSERT(values[row*32 + 0] == 0);
            GGML_ASSERT(values[row*32 + 1] == 0);
            GGML_ASSERT(values[row*32 + 2] == 0);
        }

        // A mirrored restore can fail because its layout was generated for a
        // different cache. Invalid indices must never be handed to cleanup.
        seq_id = 1;
        ubatch.n_tokens = ubatch.n_seq_tokens = 1;
        const auto other_slot = kv.find_slot(ubatch, false);
        GGML_ASSERT(!other_slot.empty());
        kv.apply_ubatch(other_slot, ubatch);
        const uint32_t occupied = other_slot.head();
        for (uint32_t row = 0; row < 4; ++row) {
            values[row*32 + occupied] = ggml_fp32_to_fp16(float(200 + row));
        }
        for (uint32_t invalid_cell : { occupied, uint32_t{32} }) {
            llama_kv_cache::slot_info mirror{};
            mirror.strm = { 0 };
            mirror.idxs = {{ invalid_cell, 1, 2 }};
            llama_kv_cache::slot_info_vec_t layouts = {mirror};
            bool rejected = false;
            sequence_state.cursor = 0;
            try {
                kv.state_read_sinfo(sequence_state, 0, 0, nullptr, &layouts);
            } catch (const std::runtime_error &) {
                rejected = true;
            }
            GGML_ASSERT(rejected);
            for (uint32_t row = 0; row < 4; ++row) {
                GGML_ASSERT(values[row*32 + occupied] == ggml_fp32_to_fp16(float(200 + row)));
            }
        }

        // A valid scattered mirror remains supported, and does not overwrite
        // the other sequence. This exercises the same read and clear offsets.
        llama_kv_cache::slot_info mirror{};
        mirror.strm = { 0 };
        mirror.idxs = {{ 1, 3, 5 }};
        GGML_ASSERT(occupied != 1 && occupied != 3 && occupied != 5);
        llama_kv_cache::slot_info_vec_t layouts = {mirror};
        sequence_state.cursor = 0;
        kv.state_read_sinfo(sequence_state, 0, 0, nullptr, &layouts);
        GGML_ASSERT(sequence_state.cursor == sequence_state.bytes.size());
        kv_state_io restored_sequence;
        kv.state_write(restored_sequence, 0);
        GGML_ASSERT(restored_sequence.bytes == sequence_state.bytes);
        for (uint32_t row = 0; row < 4; ++row) {
            GGML_ASSERT(values[row*32 + 1] == ggml_fp32_to_fp16(float(100*row + 1)));
            GGML_ASSERT(values[row*32 + 3] == ggml_fp32_to_fp16(float(100*row + 3)));
            GGML_ASSERT(values[row*32 + 5] == ggml_fp32_to_fp16(float(100*row + 4)));
        }
        kv.state_clear(0);
        for (uint32_t row = 0; row < 4; ++row) {
            GGML_ASSERT(values[row*32 + 1] == 0 && values[row*32 + 3] == 0 && values[row*32 + 5] == 0);
            GGML_ASSERT(values[row*32 + occupied] == ggml_fp32_to_fp16(float(200 + row)));
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    llama_backend_free();
    return 0;
}

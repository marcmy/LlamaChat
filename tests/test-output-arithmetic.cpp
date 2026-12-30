#include "llama-graph.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "llama-output-layout.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <vector>

static void test_pos(uint32_t tokens, bool valid) {
    ggml_tensor position = {};
    position.ne[0] = valid ? int64_t(tokens) * 4 : int64_t(uint64_t(tokens) * 4 % (UINT64_C(1) << 32));
    llm_graph_input_pos input(4);
    input.pos = &position;
    llm_graph_params params = {};
    params.ubatch.n_tokens = tokens;
    GGML_ASSERT(input.can_reuse(params) == valid);
}

static void test_shift(uint32_t width, uint32_t shifts, uint32_t head, uint32_t rows, bool compute) {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_RWKV7, llama_model_default_params()));
    model->hparams = {};
    auto & hp = model->hparams;
    hp.n_layer_all = 1;
    hp.n_embd = width;
    hp.wkv_head_size = 1;
    hp.token_shift_count = shifts;
    hp.n_head_arr[0] = width;
    hp.n_head_kv_arr[0] = width;
    model->layers.resize(1);
    llama_ubatch ubatch = {};
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs = ubatch.n_seqs_unq = rows;
    ubatch.n_tokens = rows;
    llama_memory_recurrent mem(*model, !compute, GGML_TYPE_F32, GGML_TYPE_F32, false,
                               head + rows, head + rows, 0, false, nullptr);
    mem.head = head;
    mem.n = rows;
    llama_memory_recurrent_context mctx(&mem, {ubatch});
    llm_graph_result result(128);
    llm_graph_params params = {};
    params.model = model.get();
    params.ubatch = ubatch;
    params.mctx = &mctx;
    params.res = &result;
    llm_graph_context builder(params);
    auto * ctx = result.get_ctx();
    auto * input = builder.build_rs_inp();
    auto * loaded = builder.build_rwkv_token_shift_load(input, ubatch, 0);
    GGML_ASSERT(loaded->ne[0] == width && loaded->ne[1] == shifts && loaded->ne[2] == rows);
    auto * shift = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, shifts, rows);
    auto * copy = builder.build_rwkv_token_shift_store(shift, ubatch, 0);
    const int64_t row_elements = int64_t(width) * shifts;
    GGML_ASSERT(copy->src[0]->ne[0] == row_elements * rows);
    GGML_ASSERT(copy->src[1]->ne[0] == row_elements * rows);
    GGML_ASSERT(copy->src[1]->view_offs == size_t(row_elements) * head * sizeof(float));
    if (compute) {
        ggml_build_forward_expand(result.get_gf(), copy);
        ggml_backend_ptr backend(ggml_backend_cpu_init());
        ggml_backend_cpu_set_n_threads(backend.get(), 1);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend.get()));
        GGML_ASSERT(buffer);
        std::vector<float> values(row_elements * rows);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = float(i + 1);
        }
        std::vector<int32_t> cells(rows);
        for (uint32_t i = 0; i < rows; ++i) {
            cells[i] = head + i;
        }
        ggml_backend_tensor_set(input->s_copy, cells.data(), 0, cells.size() * sizeof(int32_t));
        ggml_backend_tensor_set(shift, values.data(), 0, values.size() * sizeof(float));
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), result.get_gf()) == GGML_STATUS_SUCCESS);
        std::vector<float> cache(row_elements * (head + rows));
        ggml_backend_tensor_get(mctx.get_r_l(0), cache.data(), 0, cache.size() * sizeof(float));
        for (int64_t i = 0; i < row_elements * head; ++i) {
            GGML_ASSERT(cache[i] == 0.0f);
        }
        GGML_ASSERT(std::memcmp(cache.data() + row_elements * head, values.data(), values.size() * sizeof(float)) == 0);
    }
}

static void test_output_layout() {
    llama_output_layout layout;
    size_t count = 0;
    GGML_ASSERT(layout.add(3, 4, sizeof(float), count) && count == 12);
    GGML_ASSERT(layout.add(2, 8, sizeof(float), count) && count == 16);
    GGML_ASSERT(layout.add(3, 1, sizeof(int32_t), count) && count == 3);
    GGML_ASSERT(layout.bytes == 31 * sizeof(float));
    const size_t original = layout.bytes;
    GGML_ASSERT(!layout.add(UINT64_MAX, 2, sizeof(float), count));
    GGML_ASSERT(!layout.add(SIZE_MAX / sizeof(float) + 1, 1, sizeof(float), count));
    GGML_ASSERT(!layout.add(SIZE_MAX / sizeof(float), 1, sizeof(float), count));
    GGML_ASSERT(layout.bytes == original);
    GGML_ASSERT(layout.add(0, UINT64_MAX, sizeof(float), count) && count == 0 && layout.bytes == original);
    llama_output_copy_range range = {};
    GGML_ASSERT(llama_output_get_copy_range(2, 2, 3, 12, 24, range));
    GGML_ASSERT(range.offset == 6 && range.bytes == 24);
    GGML_ASSERT(!llama_output_get_copy_range(3, 2, 3, 12, 24, range));
    GGML_ASSERT(!llama_output_get_copy_range(2, 2, 3, 12, 20, range));
    GGML_ASSERT(!llama_output_get_copy_range(UINT64_MAX, 2, 3, 12, 24, range));
    GGML_ASSERT(!llama_output_get_copy_range(0, UINT64_MAX, 3, 12, 24, range));
    GGML_ASSERT(!llama_output_get_copy_range(0, 1, 1, SIZE_MAX, 4, range));
    GGML_ASSERT(llama_output_get_copy_range(4, 0, 3, 12, 0, range));
    GGML_ASSERT(range.offset == 12 && range.bytes == 0);
    GGML_ASSERT(!llama_output_get_copy_range(5, 0, 3, 12, 0, range));
    GGML_ASSERT(llama_output_get_pool_range(1, 3, 24, range) && range.offset == 3 && range.bytes == 12);
    GGML_ASSERT(!llama_output_get_pool_range(2, 3, 24, range));
    GGML_ASSERT(!llama_output_get_pool_range(-1, 3, 24, range));
}

static void test_output_copy_cpu() {
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    auto * source = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, 2);
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float destination[12] = {};
    ggml_backend_tensor_set(source, values, 0, sizeof(values));
    llama_output_copy_async(backend.get(), source, destination, 12, 2, 2, 3);
    ggml_backend_synchronize(backend.get());
    for (size_t i = 0; i < 6; ++i) {
        GGML_ASSERT(destination[i] == 0.0f && destination[i + 6] == values[i]);
    }
    std::vector<float> pool;
    llama_output_copy_pool_async(backend.get(), source, pool, 1, 3);
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(pool.size() == 3 && std::memcmp(pool.data(), values + 3, 3 * sizeof(float)) == 0);

    // A zero-output graph may expose an empty tensor with no allocated data.
    // A zero-byte transfer at the end of the destination must be a no-op.
    ggml_tensor empty = {};
    empty.type = GGML_TYPE_F32;
    empty.ne[0] = 3;
    empty.ne[1] = 0;
    empty.ne[2] = empty.ne[3] = 1;
    llama_output_copy_async(backend.get(), &empty, destination, 12, 4, 0, 3);
    for (size_t i = 0; i < 6; ++i) {
        GGML_ASSERT(destination[i] == 0.0f && destination[i + 6] == values[i]);
    }
}

// A backend recorder checks the exact byte count without allocating a giant tensor
// or dereferencing the synthetic metadata's backing pointers.
static void test_output_copy_wide() {
    if (sizeof(size_t) < 8) {
        return;
    }
    constexpr uint32_t rows = 65537, width = 65536;
    const size_t elements = size_t(uint64_t(rows) * width);
    GGML_ASSERT(uint64_t(rows) * width > UINT32_MAX);
    constexpr size_t legacy_elements = 65536; // uint32_t product wrapped at 2^32
    GGML_ASSERT(elements != legacy_elements);
    float dummy = 0;
    size_t observed = 0;
    ggml_backend backend = {};
    backend.context = &observed;
    backend.iface.get_tensor_async = [](ggml_backend_t backend, const ggml_tensor *, void *, size_t off, size_t size) {
        GGML_ASSERT(off == 0);
        *static_cast<size_t *>(backend->context) = size;
    };
    ggml_tensor tensor = {};
    tensor.type = GGML_TYPE_F32;
    tensor.data = &dummy;
    tensor.ne[0] = width;
    tensor.ne[1] = rows;
    tensor.ne[2] = tensor.ne[3] = 1;
    tensor.nb[0] = sizeof(float);
    tensor.nb[1] = size_t(width) * sizeof(float);
    tensor.nb[2] = tensor.nb[3] = elements * sizeof(float);
    llama_output_copy_async(&backend, &tensor, &dummy, elements, 0, rows, width);
    GGML_ASSERT(observed == elements * sizeof(float));
    llama_output_copy_range range = {};
    GGML_ASSERT(!llama_output_get_copy_range(0, rows, width, legacy_elements, observed, range));
    GGML_ASSERT(!llama_output_get_copy_range(0, rows, width, elements, observed - sizeof(float), range));
    GGML_ASSERT(llama_output_get_copy_range(1, 1, width, elements, width * sizeof(float), range));
    GGML_ASSERT(range.offset == width && range.bytes == width * sizeof(float));

    // At most 256 sequences are allowed, but metadata does not cap the output
    // width to UINT32_MAX / 255. A legitimate sequence index can wrap the old
    // source offset without any overflow in the number of sequences.
    constexpr uint32_t pool_width = 1u << 25;
    constexpr int32_t pool_index = 128;
    const size_t pool_bytes = size_t(uint64_t(pool_width) * (pool_index + 1)) * sizeof(float);
    GGML_ASSERT(llama_output_get_pool_range(pool_index, pool_width, pool_bytes, range));
    GGML_ASSERT(range.offset == (UINT64_C(1) << 32) && range.bytes == size_t(pool_width) * sizeof(float));
    GGML_ASSERT(!llama_output_get_pool_range(pool_index, pool_width, pool_bytes - sizeof(float), range));
}

int main(int argc, char ** argv) {
    llama_backend_init();
    if (argc == 1 || std::strcmp(argv[1], "output") == 0) {
        test_output_layout();
        test_output_copy_cpu();
        test_output_copy_wide();
    }
    if (argc == 1 || std::strcmp(argv[1], "controls") == 0) {
        test_pos(7, true);
        test_shift(16, 1, 1, 2, true);
        test_shift(16, 2, 1, 2, true);
    }
    if (argc == 1 || std::strcmp(argv[1], "pos") == 0) {
        test_pos((1u << 30) + 1, true);
        test_pos((1u << 30) + 1, false);
    }
    if (sizeof(size_t) >= 8 && (argc == 1 || std::strcmp(argv[1], "shift") == 0)) {
        test_shift(1u << 30, 1, 4, 1, false);
        test_shift(1u << 29, 2, 4, 1, false);
    }
    llama_backend_free();
}

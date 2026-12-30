#include "../examples/lookahead/lookahead-ngram.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <climits>
#include <limits>
#include <string>

// A tiny real CPU model with fewer tokens than the old 100..114 seeds.
// Generate it only for the hosted end-to-end CLI control.
static void fill_tensor(ggml_tensor * t, void *) {
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    std::vector<float> data(ggml_nelements(t));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = float(int(i % 127) - 63) / 1024.0f;
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static void write_small_model(const char * path) {
    constexpr uint32_t n_vocab = 64;
    ggml_backend_load_all();
    gguf_context_ptr g(gguf_init_empty());
    gguf_set_val_str(g.get(), "general.architecture", "llama");
    gguf_set_val_u32(g.get(), "llama.context_length", 256);
    gguf_set_val_u32(g.get(), "llama.embedding_length", 64);
    gguf_set_val_u32(g.get(), "llama.feed_forward_length", 64);
    gguf_set_val_u32(g.get(), "llama.block_count", 1);
    gguf_set_val_u32(g.get(), "llama.attention.head_count", 2);
    gguf_set_val_f32(g.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "test");

    std::vector<std::string> list(n_vocab);
    std::vector<const char *> ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> types(n_vocab, LLAMA_TOKEN_TYPE_NORMAL);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        list[i] = "tok_" + std::to_string(i);
        if (i == 0) {
            list[i] = "<s>";
        } else if (i == 1) {
            list[i] = "[STREAMING_PAD]";
        }
        if (i < 2) {
            types[i] = LLAMA_TOKEN_TYPE_CONTROL;
        }
        ptrs[i] = list[i].c_str();
    }
    gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(g.get(), "tokenizer.ggml.bos_token_id", 0);

    llama_model_params params = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    params.devices = devices;
    params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_init_from_user(g.get(), fill_tensor, nullptr, params));
    GGML_ASSERT(model);
    llama_model_save_to_file(model.get(), path);
}

int main(int argc, char ** argv) {
    const size_t unlimited = std::numeric_limits<size_t>::max();

    // Check the actual example's fixed N/G geometry at the signed boundary
    // without allocating a vocabulary or ring of that size.
    auto boundary = lookahead_ngram_layout::make(35791394, 5, 15, unlimited, unlimited);
    GGML_ASSERT(boundary && boundary->elements() == 2147483640ULL);
    GGML_ASSERT(boundary->offset(35791393, 14) + 3 == boundary->elements() - 1);
    GGML_ASSERT(!lookahead_ngram_layout::make(35791395, 5, 15, unlimited, unlimited));
    GGML_ASSERT(!lookahead_ngram_layout::make(2, 2, 1073741824, unlimited, unlimited));
    GGML_ASSERT(!lookahead_ngram_layout::make(2, INT_MAX, INT_MAX, unlimited, unlimited));
    GGML_ASSERT(!lookahead_ngram_layout::make(0, 5, 15, unlimited, unlimited));
    GGML_ASSERT(!lookahead_ngram_layout::make(-1, 5, 15, unlimited, unlimited));
    GGML_ASSERT(!lookahead_ngram_layout::make(128, 1, 15, unlimited, unlimited));
    GGML_ASSERT(!lookahead_ngram_layout::make(128, 5, 0, unlimited, unlimited));
    GGML_ASSERT(!lookahead_ngram_layout::make(128, 5, 15, 7679, unlimited));
    GGML_ASSERT(!lookahead_ngram_layout::make(128, 5, 15, 7680, 127));

    auto normal = lookahead_ngram_layout::make(128, 5, 15, 7680, 128);
    GGML_ASSERT(normal);
    ngram_container ring(*normal);
    GGML_ASSERT(ring.cnt.size() == 128 && ring.head.size() == 128 && ring.tokens.size() == 7680);
    for (int id = 0; id < 128; ++id) {
        for (int slot = 0; slot < 15; ++slot) {
            const size_t idx = ring.offset(id, slot);
            GGML_ASSERT(idx == size_t(id * 60 + slot * 4));
            for (int j = 0; j < 4; ++j) {
                GGML_ASSERT(ring.tokens[idx + j] == 0);
                ring.tokens[idx + j] = llama_token(idx + j);
            }
        }
    }
    for (size_t i = 0; i < ring.tokens.size(); ++i) {
        GGML_ASSERT(ring.tokens[i] == llama_token(i));
    }

    // Match every original seed where it was valid; wrap only for smaller
    // vocabularies, including the smallest positive vocabulary.
    for (int vocab : {1, 64, 101, 114, 115, 128}) {
        auto layout = lookahead_ngram_layout::make(vocab, 5, 15, unlimited, unlimited);
        GGML_ASSERT(layout);
        for (size_t i = 0; i < 15; ++i) {
            const int seed = layout->seed_token(i);
            GGML_ASSERT(seed >= 0 && seed < vocab);
            GGML_ASSERT(seed == int((100 + i) % size_t(vocab)));
        }
    }

    if (argc == 2) {
        write_small_model(argv[1]);
    }

    return 0;
}

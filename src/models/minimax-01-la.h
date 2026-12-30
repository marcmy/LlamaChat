#pragma once

#include "llama-graph.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

// The diagonal input is [tokens, tokens, heads, sequence sets]. Its scale
// operation uses signed int row counts and ceiling division on CPU. Check
// products before ggml constructs tensor strides or the host fills the mask.
inline void llama_minimax_la_validate_layout(uint64_t heads, uint64_t nt, uint64_t ns, uint64_t tokens) {
    constexpr uint64_t max_rows = INT32_MAX - GGML_MAX_N_THREADS;
    constexpr uint64_t max_elements = uint64_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(float);
    if (heads == 0 || nt == 0 || ns == 0 || nt > INT32_MAX || ns > INT32_MAX ||
            nt > INT32_MAX/ns || nt*ns != tokens ||
            heads > max_rows/tokens || tokens*heads > max_elements/nt) {
        throw std::runtime_error("MiniMax lightning attention decay layout exceeds supported dimensions");
    }
}

// Call only for the contiguous F32 diagonal tensor of a validated layout.
// Its actual byte strides are already representable; each index is in range.
inline size_t llama_minimax_la_diag_row_offset(const ggml_tensor * mask, size_t s, size_t h, size_t j) {
    return s*mask->nb[3] + h*mask->nb[2] + j*mask->nb[1];
}

class llm_graph_input_la : public llm_graph_input_i {
public:
    llm_graph_input_la(const llama_hparams & hparams) : hparams(hparams) {}

    void set_input(const llama_ubatch * ubatch) override {
        const int64_t n_head = hparams.n_head();
        const int64_t n_seqs = ubatch->n_seqs;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        llama_minimax_la_validate_layout(n_head, n_seq_tokens, n_seqs, ubatch->n_tokens);

        GGML_ASSERT(ubatch->equal_seqs());
        GGML_ASSERT(ubatch->pos);
        GGML_ASSERT(inp_slopes && inp_q_decay && inp_k_decay && inp_diag_decay);
        for (auto * t : {inp_slopes, inp_q_decay, inp_k_decay, inp_diag_decay}) {
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
        }
        GGML_ASSERT(inp_slopes->ne[0] == n_head && ggml_nelements(inp_slopes) == n_head);
        for (auto * t : {inp_q_decay, inp_k_decay}) {
            GGML_ASSERT(t->ne[0] == 1 && t->ne[1] == n_head &&
                        t->ne[2] == n_seq_tokens && t->ne[3] == n_seqs);
        }
        GGML_ASSERT(inp_diag_decay->ne[0] == n_seq_tokens && inp_diag_decay->ne[1] == n_seq_tokens &&
                    inp_diag_decay->ne[2] == n_head && inp_diag_decay->ne[3] == n_seqs);

        float * slopes = (float *)inp_slopes->data;
        const float start = powf(2, -powf(2, -(log2f(n_head) - 3)));
        const float ratio = start;
        for (int64_t h = 0; h < n_head; ++h) {
            slopes[h] = start * powf(ratio, h);
        }

        // The tensor's last dimension is the ubatch's sequence-set order,
        // not its sorted unique sequence-ID table. A coupled set can contain
        // multiple IDs, so seq_idx[first_id] is not a tensor row index.
        for (int64_t s = 0; s < n_seqs; ++s) {
            const llama_pos * pos = ubatch->pos + s*n_seq_tokens;
            const llama_pos p0 = *std::min_element(pos, pos + n_seq_tokens);

            for (int64_t i = 0; i < n_seq_tokens; ++i) {
                const int64_t pos_rel = int64_t(pos[i]) - p0;
                float * q = (float *)((char *)inp_q_decay->data + s*inp_q_decay->nb[3] + i*inp_q_decay->nb[2]);
                float * k = (float *)((char *)inp_k_decay->data + s*inp_k_decay->nb[3] + i*inp_k_decay->nb[2]);
                for (int64_t h = 0; h < n_head; ++h) {
                    q[h] = -slopes[h] * (pos_rel + 1);
                    k[h] = -slopes[h] * (n_seq_tokens - pos_rel - 1);
                }
            }

            for (int64_t h = 0; h < n_head; ++h) {
                for (int64_t j = 0; j < n_seq_tokens; ++j) {
                    float * row = (float *)((char *)inp_diag_decay->data +
                            llama_minimax_la_diag_row_offset(inp_diag_decay, s, h, j));
                    for (int64_t i = 0; i < n_seq_tokens; ++i) {
                        const int64_t index = int64_t(pos[j]) - pos[i];
                        row[i] = index >= 0 ? -slopes[h] * index : -INFINITY;
                    }
                }
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto & ubatch = params.ubatch;
        return inp_q_decay && inp_k_decay && inp_diag_decay &&
               inp_q_decay->ne[2] == ubatch.n_seq_tokens && inp_q_decay->ne[3] == ubatch.n_seqs &&
               inp_k_decay->ne[2] == ubatch.n_seq_tokens && inp_k_decay->ne[3] == ubatch.n_seqs &&
               inp_diag_decay->ne[1] == ubatch.n_seq_tokens && inp_diag_decay->ne[3] == ubatch.n_seqs;
    }

    const llama_hparams hparams;

    ggml_tensor * inp_slopes     = nullptr; // F32 [n_head]
    ggml_tensor * inp_q_decay    = nullptr; // F32 [1, n_head, n_seq_tokens, n_seqs]
    ggml_tensor * inp_k_decay    = nullptr; // F32 [1, n_head, n_seq_tokens, n_seqs]
    ggml_tensor * inp_diag_decay = nullptr; // F32 [n_seq_tokens, n_seq_tokens, n_head, n_seqs]
};

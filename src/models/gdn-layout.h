#pragma once

#include "llama-hparams.h"

#include <cstdint>
#include <stdexcept>
#include <string>

// GDN weights, graph and recurrent rows describe the same dimensions.
// The delta-net op requires S_k == S_v and H_v % H_k == 0.  Validate the
// metadata before creating weight tensors or deriving uint32_t cache widths.
static inline void validate_gdn_layout(const llama_hparams & hp, bool uses_recurrent_cache, bool uses_state_row_width, const char * family) {
    bool has_recurrent = false;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        has_recurrent |= hp.is_recr(il);
    }
    if (!has_recurrent) {
        return;
    }

    if (hp.ssm_d_state == 0 || hp.ssm_dt_rank == 0 || hp.ssm_n_group == 0 || hp.ssm_d_conv == 0 ||
            hp.ssm_dt_rank % hp.ssm_n_group != 0 ||
            uint64_t(hp.ssm_d_state) * hp.ssm_dt_rank != hp.ssm_d_inner) {
        throw std::runtime_error(std::string("invalid ") + family + " gated delta net dimensions");
    }

    // head groups divide the value heads, so key_dim <= inner and the
    // following sum fits uint64_t. The history and recurrent row helpers
    // return uint32_t; multiplication in those helpers must be exact.
    const uint64_t conv_channels = uint64_t(2) * hp.ssm_d_state * hp.ssm_n_group + hp.ssm_d_inner;

    // The CPU SSM-conv kernel converts both channel count and filter width
    // from tensor dimensions to int. A one-tap convolution has no history
    // row, but its projected channel count still reaches that kernel.
    if (conv_channels > INT32_MAX || hp.ssm_d_conv > INT32_MAX) {
        throw std::runtime_error(std::string(family) + " gated delta net convolution dimension exceeds int range");
    }

    // Cached rows also pass through build_rs and CPU gather kernels with int widths.
    const uint32_t history = hp.ssm_d_conv - 1;
    if (uses_recurrent_cache && history != 0 && conv_channels > uint64_t(INT32_MAX) / history) {
        throw std::runtime_error(std::string(family) + " gated delta net convolution cache row width overflow");
    }
    const uint32_t state_limit = uses_recurrent_cache ? uint32_t(INT32_MAX) : UINT32_MAX;
    if (uses_state_row_width && hp.ssm_d_inner > state_limit / hp.ssm_d_state) {
        throw std::runtime_error(std::string(family) + " gated delta net recurrent state row width overflow");
    }
}

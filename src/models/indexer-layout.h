#pragma once

#include "llama-hparams.h"

#include <cstdint>
#include <stdexcept>

// Indexer query projections are flattened before they are split into heads.
// build_lora_mm applies the adapter scale and add to this flat row, and the
// CPU vector scale/add kernels take a signed int element count. Validate the
// exact projection shape before creating tensors, including for virtual models.
static inline int64_t indexer_projection_width(const llama_hparams & hp, uint32_t rotary_width) {
    if (hp.indexer_n_head == 0 || hp.indexer_head_size == 0 || hp.indexer_head_size < rotary_width) {
        throw std::runtime_error("invalid indexer head or rotary dimensions");
    }
    const uint64_t width = uint64_t(hp.indexer_n_head) * hp.indexer_head_size;
    if (width > INT32_MAX) {
        throw std::runtime_error("indexer query projection exceeds signed row width");
    }
    return int64_t(width);
}

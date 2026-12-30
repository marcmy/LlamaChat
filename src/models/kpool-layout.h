#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

// k-pool grouping uses signed llama_pos and cell IDs.
static inline void kpool_validate_metadata(uint32_t kpool, uint32_t budget) {
    if (kpool <= 1 || kpool > INT32_MAX || budget % kpool != 0) {
        throw std::runtime_error("invalid k-pool ratio or selection budget");
    }
}

// The selection width reaches the signed flash-attention n_kv_max parameter;
// the number of pools also reaches ggml_top_k's int argument and I32 indices.
// Use the actual graph's pool count, not the configured maximum budget.
static inline uint32_t kpool_selection_width(uint32_t kpool, uint32_t budget, uint32_t n_pool, bool tail) {
    kpool_validate_metadata(kpool, budget);
    const uint64_t width = uint64_t(kpool)*std::min(n_pool, budget/kpool) + (tail ? kpool - 1 : 0);
    if (n_pool > INT32_MAX || width > INT32_MAX) {
        throw std::runtime_error("k-pool selection exceeds signed graph width");
    }
    return uint32_t(width);
}

static inline uint32_t kpool_cell_count(uint64_t count) {
    // The count itself is the I32 sentinel for an absent cell.
    if (count == 0 || count > INT32_MAX) {
        throw std::runtime_error("k-pool cell count exceeds signed index range");
    }
    return uint32_t(count);
}

static inline uint32_t kpool_group_rows(uint32_t width, uint32_t group) {
    const uint64_t padded = (uint64_t(width) + 255)/256*256;
    const uint64_t rows = uint64_t(group)*padded;
    if (group == 0 || group > 32 || rows > UINT32_MAX) {
        throw std::runtime_error("k-pool grouped selection row count overflow");
    }
    return uint32_t(rows);
}

// The fallback scatter encodes indices as floats. QSA uses cumsum and the
// last dump index; GLM uses arange and also needs its exclusive end exact.
static inline void kpool_check_float_dump(uint32_t cells, uint32_t width, bool arange) {
    constexpr uint64_t exact = uint64_t(1) << 24;
    if (width == 0 || uint64_t(cells) + width - (arange ? 0 : 1) > exact) {
        throw std::runtime_error("k-pool fallback scatter exceeds exact float index range");
    }
}

// Flattened member lists are consumed by CPU get_rows, whose row partition
// uses int counts (including a single-thread run).
static inline int64_t kpool_gather_count(uint32_t kpool, uint32_t pools) {
    const uint64_t count = uint64_t(kpool)*pools;
    if (count > INT32_MAX) {
        throw std::runtime_error("k-pool flattened gather exceeds signed row count");
    }
    return int64_t(count);
}

template<typename T>
static inline size_t kpool_host_count(uint64_t rows, uint64_t stride) {
    const uint64_t limit = std::vector<T>().max_size();
    if (stride != 0 && rows > limit/stride) {
        throw std::runtime_error("k-pool host input exceeds addressable storage");
    }
    return size_t(rows*stride);
}

static inline size_t kpool_row_offset(uint32_t row, size_t stride, size_t total) {
    if (stride == 0 || row >= total/stride) {
        throw std::runtime_error("k-pool host row is outside its input");
    }
    return size_t(row)*stride;
}

#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// Host output storage is partitioned into contiguous typed arrays. Check each
// row product and the aggregate byte size before allocating or forming pointers.
struct llama_output_layout {
    size_t bytes = 0;

    bool add(uint64_t rows, uint64_t width, size_t element_size, size_t & count) {
        if (element_size == 0 || (width != 0 && rows > SIZE_MAX / width)) {
            return false;
        }
        const uint64_t elements = rows * width;
        if (elements > (SIZE_MAX - bytes) / element_size) {
            return false;
        }
        count = size_t(elements);
        bytes += count * element_size;
        return true;
    }
};

struct llama_output_copy_range {
    size_t offset; // destination float offset
    size_t bytes;  // source byte count
};

// Division first keeps both the capacity check and byte count from wrapping.
// The source backend's own bounds check is retained as well.
inline bool llama_output_get_copy_range(uint64_t first, uint64_t rows, uint64_t width,
        size_t capacity, size_t source_bytes, llama_output_copy_range & range) {
    if (capacity > SIZE_MAX / sizeof(float)) {
        return false;
    }
    if (width == 0) {
        range = {0, 0};
        return true;
    }
    const uint64_t capacity_rows = capacity / width;
    if (first > capacity_rows || rows > capacity_rows - first) {
        return false;
    }
    const size_t elements = size_t(rows * width);
    if (elements > source_bytes / sizeof(float)) {
        return false;
    }
    range = {size_t(first * width), elements * sizeof(float)};
    return true;
}

inline void llama_output_copy_async(ggml_backend_t backend, const ggml_tensor * tensor,
        float * destination, size_t capacity, uint64_t first, uint64_t rows, uint64_t width) {
    llama_output_copy_range range;
    GGML_ASSERT(destination != nullptr);
    GGML_ASSERT(llama_output_get_copy_range(first, rows, width, capacity, ggml_nbytes(tensor), range));
    if (range.bytes != 0) {
        ggml_backend_tensor_get_async(backend, tensor, destination + range.offset, 0, range.bytes);
    }
}


// Pooled outputs read one source row by its sequence index. Validate the
// source range before resizing the destination vector, then copy exactly
// the same row as for normal pooling.
inline bool llama_output_get_pool_range(int32_t index, uint32_t width, size_t source_bytes,
        llama_output_copy_range & range) {
    return index >= 0 && llama_output_get_copy_range(index, 1, width,
            source_bytes / sizeof(float), SIZE_MAX, range);
}

inline void llama_output_copy_pool_async(ggml_backend_t backend, const ggml_tensor * tensor,
        std::vector<float> & destination, int32_t index, uint32_t width) {
    llama_output_copy_range range;
    GGML_ASSERT(llama_output_get_pool_range(index, width, ggml_nbytes(tensor), range));
    destination.resize(width);
    ggml_backend_tensor_get_async(backend, tensor, destination.data(), range.offset * sizeof(float), range.bytes);
}

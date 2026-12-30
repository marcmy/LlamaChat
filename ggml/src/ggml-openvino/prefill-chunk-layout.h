#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

// The static backend represents input length, chunk size and chunk index
// as int. Keep that contract while deriving the loop bound without a
// potentially overflowing multiplication on the final condition.
struct ggml_openvino_prefill_chunk_layout {
    static ggml_openvino_prefill_chunk_layout make(int64_t input_len, int64_t chunk_size) {
        constexpr int max = std::numeric_limits<int>::max();
        if (input_len <= 0 || input_len > max || chunk_size <= 0 || chunk_size > max) {
            throw std::invalid_argument("OpenVINO prefill dimensions exceed the supported positive int range");
        }
        const int n = static_cast<int>(input_len);
        const int c = static_cast<int>(chunk_size);
        return ggml_openvino_prefill_chunk_layout(n, c);
    }

    int input_len() const { return n; }
    int chunk_size() const { return c; }
    int chunk_count() const { return 1 + (n - 1) / c; }

    int64_t chunk_start(int idx) const {
        if (idx < 0 || idx >= chunk_count()) {
            throw std::out_of_range("OpenVINO prefill chunk index is out of range");
        }
        return int64_t(idx) * c;
    }

    int64_t chunk_valid_len(int idx) const {
        return std::min<int64_t>(c, n - chunk_start(idx));
    }

private:
    ggml_openvino_prefill_chunk_layout(int n, int c) : n(n), c(c) {}
    int n;
    int c;
};

#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>

// Both example tools use signed int row/count/offset arithmetic when
// producing and printing embeddings (and signed batch/sequence indices).
// Reject layouts outside that existing domain before allocating or decoding.
class example_embedding_output_layout {
public:
    example_embedding_output_layout(int width, std::size_t capacity)
        : width_(width),
          max_rows_(width > 0 ? std::min<std::size_t>(capacity, INT_MAX) / std::size_t(width) : 0) {}

    bool add_rows(std::size_t count) {
        if (width_ <= 0 || count > max_rows_ - rows_) {
            return false;
        }
        rows_ += count;
        return true;
    }

    int row_count() const { return static_cast<int>(rows_); }
    std::size_t elements() const { return rows_ * std::size_t(width_ > 0 ? width_ : 0); }

private:
    int width_;
    std::size_t max_rows_;
    std::size_t rows_ = 0;
};

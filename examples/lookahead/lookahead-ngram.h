#pragma once

#include "llama.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <optional>
#include <vector>

// The original lookahead ring has a signed index/element-count domain.
// Validate both products before constructing any of its backing vectors.
class lookahead_ngram_layout {
public:
    static std::optional<lookahead_ngram_layout> make(int vocab, int N, int G,
            std::size_t token_capacity, std::size_t counter_capacity) {
        if (vocab <= 0 || N <= 1 || G <= 0 || std::size_t(vocab) > counter_capacity) {
            return std::nullopt;
        }

        const std::size_t limit = std::min<std::size_t>(INT_MAX, token_capacity);
        const std::size_t gram = std::size_t(N - 1);
        if (std::size_t(G) > limit / gram) {
            return std::nullopt;
        }
        const std::size_t row = std::size_t(G) * gram;
        if (std::size_t(vocab) > limit / row) {
            return std::nullopt;
        }
        return lookahead_ngram_layout(std::size_t(vocab), gram, row, std::size_t(vocab) * row);
    }

    std::size_t vocab_size() const { return vocab_; }
    std::size_t elements() const { return elements_; }

    // Token IDs come from the vocabulary/sampler, slots from the bounded ring.
    std::size_t offset(std::size_t token, std::size_t slot) const {
        return token * row_ + slot * gram_;
    }

    // Preserve the original increasing seed IDs whenever they are in range.
    int seed_token(std::size_t i) const {
        return static_cast<int>((100 % vocab_ + i % vocab_) % vocab_);
    }

private:
    lookahead_ngram_layout(std::size_t vocab, std::size_t gram, std::size_t row, std::size_t elements)
        : vocab_(vocab), gram_(gram), row_(row), elements_(elements) {}

    std::size_t vocab_;
    std::size_t gram_;
    std::size_t row_;
    std::size_t elements_;
};

// [vocab][G][N - 1]: a ring of G continuation n-grams per starting token.
struct ngram_container {
    explicit ngram_container(const lookahead_ngram_layout & layout)
        : cnt(layout.vocab_size()), head(layout.vocab_size()), tokens(layout.elements()), layout_(layout) {}

    std::size_t offset(std::size_t token, std::size_t slot) const {
        return layout_.offset(token, slot);
    }

    int n_total = 0;
    std::vector<int> cnt;
    std::vector<int> head;
    std::vector<llama_token> tokens;

private:
    lookahead_ngram_layout layout_;
};

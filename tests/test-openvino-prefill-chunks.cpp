#include "../ggml/src/ggml-openvino/prefill-chunk-layout.h"

#include <cstdio>
#include <limits>

static int failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
    using layout = ggml_openvino_prefill_chunk_layout;
    constexpr int max = std::numeric_limits<int>::max();

    // The old loop would overflow its signed terminating condition after
    // these two chunks. Exercise metadata only, never allocate giant tensors.
    auto boundary = layout::make(max, max / 2 + 1);
    check(boundary.chunk_count() == 2, "boundary count");
    check(boundary.chunk_start(0) == 0, "boundary first start");
    check(boundary.chunk_start(1) == int64_t(max) / 2 + 1, "boundary last start");
    check(boundary.chunk_valid_len(1) == max / 2, "boundary partial chunk");

    auto singleton = layout::make(max, 1);
    check(singleton.chunk_count() == max, "maximum count");
    check(singleton.chunk_start(max - 1) == max - 1, "maximum final index");
    check(singleton.chunk_valid_len(max - 1) == 1, "maximum final valid length");

    auto padded = layout::make(1, max);
    check(padded.chunk_count() == 1 && padded.chunk_valid_len(0) == 1, "single padded chunk");

    // Compare against an independent linear walk of the same bounded
    // ordinary inputs rather than duplicating the implementation's product.
    int comparisons = 0;
    for (int n : {1, 2, 15, 16, 17, 255, 256, 257, 511, 512, 513, 4096}) {
        for (int c : {1, 2, 7, 16, 128, 256, 512, 4096}) {
            auto current = layout::make(n, c);
            check(current.input_len() == n && current.chunk_size() == c, "ordinary shape");
            int idx = 0;
            for (int expected_start = 0; expected_start < n; expected_start += c, ++idx) {
                check(current.chunk_start(idx) == expected_start, "ordinary chunk start");
                check(current.chunk_valid_len(idx) == std::min(c, n - expected_start), "ordinary valid length");
                ++comparisons;
            }
            check(current.chunk_count() == idx, "ordinary iteration count");
        }
    }

    const int64_t oversized = int64_t(max) + 1;
    const int64_t invalid[][2] = {{0, 1}, {-1, 1}, {1, 0}, {1, -1},
                                  {oversized, 1}, {1, oversized},
                                  {std::numeric_limits<int64_t>::max(), 1},
                                  {1, std::numeric_limits<int64_t>::max()}};
    for (const auto & shape : invalid) {
        bool rejected = false;
        try {
            layout::make(shape[0], shape[1]);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "unsupported input/chunk dimensions");
    }
    for (int idx : {-1, 2, max}) {
        bool rejected = false;
        try {
            boundary.chunk_start(idx);
        } catch (const std::out_of_range &) {
            rejected = true;
        }
        check(rejected, "invalid chunk index");
    }
    if (failures == 0) {
        std::printf("OpenVINO prefill layout: %d normal chunks matched and signed boundary verified\n", comparisons);
    }
    return failures ? 1 : 0;
}

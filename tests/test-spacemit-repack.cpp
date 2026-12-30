#define GGML_COMMON_DECL_CPP
#include "../ggml/src/ggml-cpu/spacemit/repack.h"
#include "../ggml/src/ggml-cpu/spacemit/ime_kernels.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

// The conversion helpers transform whole contiguous tensors; the destination
// has backend-specific expansion and, for Q6_K/Q8_0, optional row padding.
using ggml::cpu::riscv64_spacemit::repack;

template <typename T> static void fill(std::vector<T> & input) {
    auto * p = reinterpret_cast<uint8_t *>(input.data());
    for (size_t i = 0; i < input.size() * sizeof(T); ++i) p[i] = uint8_t((i * 43 + i / 7 + 13) % 251);
    // Use finite nonzero scales and minima, while retaining varied quants.
    for (auto & b : input) {
        if constexpr (std::is_same_v<T, block_q4_1> || std::is_same_v<T, block_q5_1>) {
            b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d = 0x3800;
            b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.m = 0xbc00;
        } else if constexpr (std::is_same_v<T, block_q2_K> || std::is_same_v<T, block_q4_K> || std::is_same_v<T, block_q5_K>) {
            b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d = 0x3800;
            b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin = 0x3400;
        } else if constexpr (!std::is_same_v<T, block_mxfp4>) {
            b.d = 0x3800;
        }
        if constexpr (std::is_same_v<T, block_q6_K>) {
            std::fill(std::begin(b.scales), std::end(b.scales), 3);
        }
    }
}

template <typename T, int64_t BLOCK, int64_t ROWS, size_t DST_BYTES>
static void check_layout(const char * label, ggml_type type, int64_t blocks_per_row, bool partial,
                         bool boundaries, int (*func)(ggml_tensor *, const void *, size_t), uint64_t expected) {
    const size_t rows = partial ? ROWS + 3 : 4 * ROWS;
    const size_t padded_rows = (rows + ROWS - 1) / ROWS * ROWS;
    std::vector<T> input(rows * blocks_per_row);
    fill(input);
    const size_t input_size = input.size() * sizeof(T);
    const size_t output_size = padded_rows * blocks_per_row * DST_BYTES;
    std::vector<uint64_t> output((output_size + 7) / 8 + 2, UINT64_C(0xa5a5a5a5a5a5a5a5));
    auto * out = reinterpret_cast<uint8_t *>(output.data() + 1);
    ggml_tensor t{};
    t.type = type;
    t.ne[0] = BLOCK * blocks_per_row;
    t.ne[1] = partial ? rows : rows / 2;
    t.ne[2] = partial ? 1 : 2;
    t.ne[3] = 1;
    t.data = out;
    GGML_ASSERT(func(&t, input.data(), input_size) == 0);
    GGML_ASSERT(std::all_of(out - 8, out, [](uint8_t b) { return b == 0xa5; }));
    GGML_ASSERT(std::all_of(out + output_size, reinterpret_cast<uint8_t *>(output.data() + output.size()), [](uint8_t b) { return b == 0xa5; }));
    uint64_t digest = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < output_size; ++i) digest = (digest ^ out[i]) * UINT64_C(1099511628211);
    GGML_ASSERT(digest == expected);
    printf("%s %s %016llx\n", label, partial ? "partial" : "aligned", (unsigned long long) digest);
    // Exactly equivalent packed bytes across the two independently packed planes.
    if (!partial) {
        std::vector<uint64_t> plane(output_size / 16, UINT64_C(0xa5a5a5a5a5a5a5a5));
        ggml_tensor single = t;
        single.ne[2] = 1;
        single.data = plane.data();
        for (size_t p = 0; p < 2; ++p) {
            std::fill(plane.begin(), plane.end(), UINT64_C(0xa5a5a5a5a5a5a5a5));
            GGML_ASSERT(func(&single, input.data() + p * input.size() / 2, input_size / 2) == 0);
            GGML_ASSERT(memcmp(out + p * output_size / 2, plane.data(), output_size / 2) == 0);
        }
    }
    if (!boundaries) return;
    const auto before = output;
    const auto valid = t;
    auto reject = [&](ggml_tensor bad, size_t bytes) {
        GGML_ASSERT(func(&bad, input.data(), bytes) == -1);
        GGML_ASSERT(output == before);
    };
    t = valid; t.ne[1] = int64_t{1} << 32; reject(t, 0);
    t = valid; t.ne[0] = (int64_t{1} << 32) * BLOCK; reject(t, 0);
    t = valid; t.ne[1] = int64_t{1} << 30; reject(t, input_size);
    t = valid; t.ne[2] = INT64_MAX; reject(t, input_size);
    t = valid; t.ne[3] = -1; reject(t, input_size);
    t = valid; t.ne[0] += 1; reject(t, input_size);
    reject(valid, input_size - sizeof(T));
    reject(valid, input_size + sizeof(T));
    reject(valid, SIZE_MAX);
    if (blocks_per_row == 16) {
        t = valid; t.ne[0] = BLOCK * 15;
        reject(t, rows * 15 * sizeof(T)); // invalid 256-value group
    }
    if constexpr (DST_BYTES > sizeof(T)) {
        // Supplied source byte count fits PTRDIFF_MAX, but the expanded packed
        // destination cannot. Only metadata is synthesized; no large allocation.
        t = valid;
        t.ne[0] = BLOCK;
        t.ne[1] = (PTRDIFF_MAX / sizeof(T) / ROWS) * ROWS;
        t.ne[2] = t.ne[3] = 1;
        reject(t, size_t(t.ne[1]) * sizeof(T));
    }
    for (int dim : {0, 2}) {
        t = valid; t.ne[dim] = 0;
        GGML_ASSERT(func(&t, input.data(), 0) == 0);
        GGML_ASSERT(output == before);
    }
}

#define CHECK(T, B, I, R, D, N, TYPE, P, H) check_layout<T, B, R, D>(#T "-" #I "x" #R, TYPE, N, P, boundaries, repack<T, I, R>, UINT64_C(0x##H))
int main(int argc, char ** argv) {
    const bool boundaries = argc < 2 || strcmp(argv[1], "--valid-only") != 0;
    CHECK(block_q4_0, QK4_0, 32, 16, 18, 3, GGML_TYPE_Q4_0, false, 3e7c62e43b126420);
    CHECK(block_q4_1, QK4_1, 32, 16, 19, 3, GGML_TYPE_Q4_1, false, 4de8396e3f12d42e);
    CHECK(block_q4_K, QK_K, 32, 16, 19*8, 3, GGML_TYPE_Q4_K, false, ad85f73226bafa9e);
    CHECK(block_q8_0, QK8_0, 32, 16, 34, 3, GGML_TYPE_Q8_0, false, b177851edae2d896);
    CHECK(block_q2_K, QK_K, 256, 32, sizeof(spacemit_kernels::nrow_block_q2_k<1>), 3, GGML_TYPE_Q2_K, false, 671d2707fa22d5b3);
    CHECK(block_q3_K, QK_K, 256, 32, sizeof(spacemit_kernels::nrow_block_q3_k<1>), 3, GGML_TYPE_Q3_K, false, 02bb5d21fbc934cd);
    CHECK(block_q4_0, QK4_0, 32, 32, 18, 3, GGML_TYPE_Q4_0, false, 76adc021d0200c13);
    CHECK(block_q4_0, QK4_0, 256, 32, 18, 16, GGML_TYPE_Q4_0, false, b314e4628a1ffd34);
    CHECK(block_q4_1, QK4_1, 32, 32, 19, 3, GGML_TYPE_Q4_1, false, f92f9ed180fde880);
    CHECK(block_q4_1, QK4_1, 256, 32, 19, 16, GGML_TYPE_Q4_1, false, 664d060771e48fec);
    CHECK(block_q4_K, QK_K, 32, 32, 19*8, 3, GGML_TYPE_Q4_K, false, de753be736aa393e);
    CHECK(block_q6_K, QK_K, 32, 32, 34*8, 3, GGML_TYPE_Q6_K, false, 9e4eb6e29c089569);
    CHECK(block_q6_K, QK_K, 32, 32, 34*8, 3, GGML_TYPE_Q6_K, true, 646c43e69c908a71);
    CHECK(block_q8_0, QK8_0, 32, 32, 34, 3, GGML_TYPE_Q8_0, false, 2e5ccc609a3ac507);
    CHECK(block_q8_0, QK8_0, 32, 32, 34, 3, GGML_TYPE_Q8_0, true, 9b35f14cf415445a);
    CHECK(block_mxfp4, QK_MXFP4, 32, 32, sizeof(spacemit_kernels::nrow_block_mxfp4<1>), 3, GGML_TYPE_MXFP4, false, 7eca5c77859c588b);
    CHECK(block_q5_0, QK5_0, 32, 32, sizeof(spacemit_kernels::nrow_block_q5_0<1>), 3, GGML_TYPE_Q5_0, false, 7acc6112e1817a21);
    CHECK(block_q5_1, QK5_1, 32, 32, sizeof(spacemit_kernels::nrow_block_q5_1<1>), 3, GGML_TYPE_Q5_1, false, a7be76d9aa1ce27d);
    CHECK(block_q5_K, QK_K, 32, 32, sizeof(spacemit_kernels::nrow_block_q5_1<1>)*8, 3, GGML_TYPE_Q5_K, false, 0b5d2f719f202efb);
}

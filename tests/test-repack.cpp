#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "../ggml/src/ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

// Internal buffer type is available in CPU builds, not loaded backend plugins.
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void);

namespace ggml::cpu::repack {
template <typename T, int64_t INTER, int64_t ROWS>
int repack(ggml_tensor *, const void *, size_t);
}

// Exercise the generic format converters directly, independently of which
// architecture's GEMM kernels are selected on the test host.
template <typename T, int64_t INTER, int64_t ROWS>
static void check_layout(ggml_type type, uint64_t expected_digest, bool boundaries) {
    const int64_t block = ggml_blck_size(type);
    constexpr size_t blocks_per_row = 3;
    constexpr size_t row_count = 4 * ROWS;
    std::vector<T> input(row_count * blocks_per_row);
    std::vector<T> output(input.size() + 2);
    auto * src = reinterpret_cast<uint8_t *>(input.data());
    const size_t size = input.size() * sizeof(T);
    for (size_t i = 0; i < size; ++i) {
        src[i] = uint8_t((i * 43 + i / 7 + 13) % 251);
    }
    std::memset(output.data(), 0xa5, output.size() * sizeof(T));
    ggml_tensor t{};
    t.type = type;
    t.ne[0] = block * blocks_per_row;
    t.ne[1] = ROWS * 2;
    t.ne[2] = 2;
    t.ne[3] = 1;
    t.data = output.data() + 1;
    GGML_ASSERT((ggml::cpu::repack::repack<T, INTER, ROWS>(&t, input.data(), size) == 0));
    const auto * bytes = reinterpret_cast<const uint8_t *>(t.data);
    GGML_ASSERT(std::all_of(bytes - sizeof(T), bytes, [](uint8_t b) { return b == 0xa5; }));
    GGML_ASSERT(std::all_of(bytes + size, bytes + size + sizeof(T), [](uint8_t b) { return b == 0xa5; }));
    uint64_t digest = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < size; ++i) {
        digest = (digest ^ bytes[i]) * UINT64_C(1099511628211);
    }
    // These deterministic little-endian fixture digests were captured from
    // the original format converters. Also compare independent row planes
    // for platforms with a different byte order.
    const uint16_t endian = 1;
    if (*reinterpret_cast<const uint8_t *>(&endian) == 1) GGML_ASSERT(digest == expected_digest);
    printf("%s %lldx%lld %016llx\n", ggml_type_name(type), (long long) ROWS, (long long) INTER, (unsigned long long) digest);
    std::vector<T> plane(input.size() / 2);
    ggml_tensor single = t;
    single.ne[2] = 1;
    single.data = plane.data();
    for (size_t i = 0; i < 2; ++i) {
        GGML_ASSERT((ggml::cpu::repack::repack<T, INTER, ROWS>(&single, input.data() + i * plane.size(), size / 2) == 0));
        GGML_ASSERT(std::memcmp(bytes + i * (size / 2), plane.data(), size / 2) == 0);
    }
    if (!boundaries) return;

    // Metadata-only invalid layouts with a tiny buffer: correct rejection
    // happens before pointer arithmetic or a read/write to the payload.
    const auto before = output;
    const ggml_tensor valid = t;
    auto reject = [&](const ggml_tensor & bad, size_t supplied_size) {
        t = bad;
        GGML_ASSERT((ggml::cpu::repack::repack<T, INTER, ROWS>(&t, input.data(), supplied_size) == -1));
        GGML_ASSERT(std::memcmp(output.data(), before.data(), output.size() * sizeof(T)) == 0);
    };
    ggml_tensor invalid = valid;
    invalid.ne[1] = int64_t{1} << 32; // old int row count wraps to zero
    reject(invalid, 0);
    invalid = valid;
    invalid.ne[0] = (int64_t{1} << 32) * block; // old int block count wraps to zero
    reject(invalid, 0);
    invalid = valid;
    invalid.ne[1] = (int64_t{1} << 30); // row*block product overflows signed int
    reject(invalid, size);
    invalid = valid;
    invalid.ne[2] = INT64_MAX;
    reject(invalid, size);
    invalid = valid;
    invalid.ne[3] = -1;
    reject(invalid, size);
    invalid = valid;
    invalid.ne[0] += 1;
    reject(invalid, size);
    reject(valid, size - sizeof(T));
    invalid = valid;
    invalid.ne[1] += 1;
    reject(invalid, size);
    // Empty whole-tensor transfers are no-ops, including when only the
    // block dimension is zero. Keep the sentinel buffer unchanged.
    for (int dim : {0, 2}) {
        t = valid;
        t.ne[dim] = 0;
        GGML_ASSERT((ggml::cpu::repack::repack<T, INTER, ROWS>(&t, input.data(), 0) == 0));
        GGML_ASSERT(std::memcmp(output.data(), before.data(), output.size() * sizeof(T)) == 0);
    }
}

static void check_backend() {
    ggml_context * ctx = ggml_init({ggml_tensor_overhead(), nullptr, true});
    GGML_ASSERT(ctx != nullptr);
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, QK4_0 * 3, 32, 2);
    const size_t size = ggml_nbytes(t);
    std::vector<block_q4_0> input(size / sizeof(block_q4_0));
    auto * raw = reinterpret_cast<uint8_t *>(input.data());
    for (size_t i = 0; i < size; ++i) raw[i] = uint8_t((i * 43 + i / 7 + 13) % 251);

    auto buft = ggml_backend_cpu_repack_buffer_type();
    auto buf = ggml_backend_buft_alloc_buffer(buft, size);
    GGML_ASSERT(buf != nullptr);
    GGML_ASSERT(ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf)) == GGML_STATUS_SUCCESS);
    if (t->extra != nullptr) {
        ggml_backend_tensor_set(t, input.data(), 0, size);
        ggml_backend_tensor_set(t, nullptr, 0, 0); // public empty transfer must not invoke repack
        std::vector<block_q4_0> expected(input.size());
        ggml_tensor direct = *t;
        direct.data = expected.data();
        bool match = false;
        auto compare = [&] { match |= std::memcmp(t->data, expected.data(), size) == 0; };
        GGML_ASSERT((ggml::cpu::repack::repack<block_q4_0, 4, 4>(&direct, input.data(), size) == 0));
        compare();
        GGML_ASSERT((ggml::cpu::repack::repack<block_q4_0, 8, 4>(&direct, input.data(), size) == 0));
        compare();
        GGML_ASSERT((ggml::cpu::repack::repack<block_q4_0, 8, 8>(&direct, input.data(), size) == 0));
        compare();
        // The RISC-V backend can choose a 16-row packing variant; its
        // architecture-specific selection is not covered by this check.
        if (!ggml_cpu_has_riscv_v()) {
            GGML_ASSERT(match);
            puts("CPU repack buffer upload passed");
        } else {
            puts("CPU repack buffer uploaded; RISC-V selection not compared");
        }
    } else {
        puts("CPU repack buffer upload: no supported layout on this CPU");
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    // --valid-only is for checking ordinary packed bytes against a baseline.
    const bool boundaries = argc == 1 || strcmp(argv[1], "--valid-only") != 0;
    check_layout<block_q1_0, 4, 4>(GGML_TYPE_Q1_0, UINT64_C(0x5636edc825ae62a5), boundaries);
    check_layout<block_q1_0, 8, 4>(GGML_TYPE_Q1_0, UINT64_C(0xb97eb320f30634dd), boundaries);
    check_layout<block_q4_0, 4, 4>(GGML_TYPE_Q4_0, UINT64_C(0x5cdaa01efdf65619), boundaries);
    check_layout<block_q4_0, 8, 4>(GGML_TYPE_Q4_0, UINT64_C(0xd5d9442cc2639a19), boundaries);
    check_layout<block_q4_0, 8, 8>(GGML_TYPE_Q4_0, UINT64_C(0x36d378e4ac2a2f4b), boundaries);
    check_layout<block_q4_K, 4, 8>(GGML_TYPE_Q4_K, UINT64_C(0xfce9249357dc6fa8), boundaries);
    check_layout<block_q4_K, 8, 8>(GGML_TYPE_Q4_K, UINT64_C(0xfc34e26312f59e64), boundaries);
    check_layout<block_q2_K, 8, 8>(GGML_TYPE_Q2_K, UINT64_C(0x8396f66b35a6e3ab), boundaries);
    check_layout<block_q5_K, 4, 8>(GGML_TYPE_Q5_K, UINT64_C(0x764e1497f21fe51a), boundaries);
    check_layout<block_q5_K, 8, 8>(GGML_TYPE_Q5_K, UINT64_C(0x710fd90684be8bfa), boundaries);
    check_layout<block_q6_K, 4, 8>(GGML_TYPE_Q6_K, UINT64_C(0x5c430855d168ae8b), boundaries);
    check_layout<block_q6_K, 8, 8>(GGML_TYPE_Q6_K, UINT64_C(0x1c3bc4947863e45f), boundaries);
    check_layout<block_q8_0, 4, 4>(GGML_TYPE_Q8_0, UINT64_C(0xda719ce2f35c23cf), boundaries);
    check_layout<block_q8_0, 8, 4>(GGML_TYPE_Q8_0, UINT64_C(0xa7f8d33190f7da4b), boundaries);
    check_layout<block_iq4_nl, 4, 4>(GGML_TYPE_IQ4_NL, UINT64_C(0x706f7e5dcc29b609), boundaries);
    check_layout<block_iq4_nl, 8, 8>(GGML_TYPE_IQ4_NL, UINT64_C(0x07a7241e7c37c7db), boundaries);
    check_layout<block_mxfp4, 4, 4>(GGML_TYPE_MXFP4, UINT64_C(0xebbfbe70937b4d4c), boundaries);
    check_layout<block_mxfp4, 8, 8>(GGML_TYPE_MXFP4, UINT64_C(0x224ce85058b4b92f), boundaries);
    check_backend();
}

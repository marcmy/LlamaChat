#include "common.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static bool write_mask_fixture(const std::string & path, const std::array<int64_t, 4> & mask,
                               int kv = 32, int nb = 1) {
    std::ofstream out(path);
    // The graph-test exporter format: op/type/shape, operation parameters,
    // then each source type/shape/strides. One float attention scale (1.0).
    out << GGML_OP_FLASH_ATTN_EXT << ' ' << GGML_TYPE_F32 << " 32 " << nb << " 1 1 1 1065353216 4 ";
    out << GGML_TYPE_F32 << " 32 " << nb << " 1 1 0 0 0 0 ";
    out << GGML_TYPE_F16 << " 32 " << kv << " 1 1 0 0 0 0 ";
    out << GGML_TYPE_F16 << " 32 " << kv << " 1 1 0 0 0 0 ";
    out << GGML_TYPE_F16 << ' ';
    for (int64_t dim : mask) {
        out << dim << ' ';
    }
    out << "0 0 0 0 -\n";
    out.close();
    return !!out;
}

bool check_kq_mask_layouts(const char * fixture_dir) {
    const size_t capacity = std::min(static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                                     std::vector<float>().max_size());
    const std::array<int64_t, 4> boundary{static_cast<int64_t>(capacity), 1, 1, 1};
    if (checked_kq_mask_elements(boundary.data()) != capacity) {
        return false;
    }
    const std::array<std::array<int64_t, 4>, 8> invalid{{
        {65536, 65536, 1, 1},
        {static_cast<int64_t>(capacity) + 1, 1, 1, 1},
        {4294967297LL, 1, 1, 1},
        {32768, 32768, 2, 1},
        {1, 1, 32768, 65536},
        {0, 2, 1, 1},
        {2, -1, 1, 1},
        {std::numeric_limits<int64_t>::max(), 1, 1, 1},
    }};
    const std::string dir = std::string(fixture_dir) + "/";
    for (size_t i = 0; i < invalid.size(); ++i) {
        ggml_tensor tensor{};
        tensor.type = GGML_TYPE_F16;
        std::copy(invalid[i].begin(), invalid[i].end(), tensor.ne);
        bool rejected = false;
        try {
            // No backend buffer is present: this must reject before allocation
            // or tensor access.
            init_tensor_kq_mask(&tensor);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        // The first case has matching Q/K/V dimensions: the old support
        // probe accepted this metadata without allocating its huge mask.
        const int kv = i == 0 ? 65536 : 32;
        const int nb = i == 0 ? 65536 : 1;
        if (!rejected || !write_mask_fixture(dir + "mask-layout-invalid-" + std::to_string(i) + ".txt",
                                             invalid[i], kv, nb)) {
            fprintf(stderr, "KQ mask invalid case %zu was not verified\n", i);
            return false;
        }
    }

    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead()*4, nullptr, true}));
    if (!ctx || !backend) {
        return false;
    }
    ggml_tensor * small = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, 16, 4, 2, 1);
    ggml_tensor * blocks = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, 256, 256, 2, 2);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buf) {
        return false;
    }

    // Constant inputs give an exact comparison regardless of the random seed.
    init_tensor_kq_mask(small, 0.5f, 0.5f);
    std::vector<ggml_fp16_t> data(128);
    ggml_backend_tensor_get(small, data.data(), 0, data.size()*sizeof(data[0]));
    for (auto v : data) {
        if (ggml_fp16_to_fp32(v) != 0.5f) {
            return false;
        }
    }
    init_tensor_kq_mask(blocks, 0.5f, 0.5f);
    data.resize(checked_kq_mask_elements(blocks->ne));
    ggml_backend_tensor_get(blocks, data.data(), 0, data.size()*sizeof(data[0]));
    size_t masked = 0;
    for (auto v : data) {
        const float f = ggml_fp16_to_fp32(v);
        if (f == 0.0f || (std::isinf(f) && f < 0)) {
            ++masked;
        } else if (f != 0.5f) {
            return false;
        }
    }
    if (masked == 0 || !write_mask_fixture(dir + "mask-layout-valid.txt", {32, 1, 1, 1})) {
        return false;
    }
    printf("KQ mask layout: %zu invalid shapes rejected, %zu real CPU values checked\n",
           invalid.size(), data.size() + 128);
    return true;
}

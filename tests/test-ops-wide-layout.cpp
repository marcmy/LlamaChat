#include "ggml.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-cpu/ops.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
#include <sys/wait.h>
#include <unistd.h>
#endif

static void compute(ggml_context * ctx, ggml_tensor * result, int threads) {
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, result);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, threads) == GGML_STATUS_SUCCESS);
}

static void check_window(int width, int height, int channels, int w) {
    ggml_context * ctx = ggml_init({1 << 20, nullptr, false});
    GGML_ASSERT(ctx);
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, width, height);
    auto * src = static_cast<float *>(input->data);
    for (int i = 0; i < width * height * channels; ++i) src[i] = float(i + 1);
    ggml_tensor * part = ggml_win_part(ctx, input, w);
    ggml_tensor * unpart = ggml_win_unpart(ctx, part, width, height, w);
    compute(ctx, unpart, 2);
    const int64_t nx = int64_t(width)/w + (width%w != 0);
    const int64_t ny = int64_t(height)/w + (height%w != 0);
    GGML_ASSERT(part->ne[3] == nx * ny && part->ne[0] == channels && part->ne[1] == w && part->ne[2] == w);
    const auto * packed = static_cast<const float *>(part->data);
    for (int64_t py = 0; py < ny; ++py) for (int64_t px = 0; px < nx; ++px) {
        for (int64_t y = 0; y < w; ++y) for (int64_t x = 0; x < w; ++x) for (int64_t c = 0; c < channels; ++c) {
            const int64_t iy = py*w+y, ix = px*w+x;
            const float expected = iy < height && ix < width ? src[(iy*width+ix)*channels+c] : 0.0f;
            GGML_ASSERT(packed[(((py*nx+px)*w+y)*w+x)*channels+c] == expected);
        }
    }
    GGML_ASSERT(memcmp(unpart->data, input->data, size_t(width)*height*channels*sizeof(float)) == 0);
    ggml_free(ctx);
}

// The public inverse also accepts a single cropped tile whose source only
// contains the coordinates requested (rather than an entire w×w square).
static void check_cropped_tile() {
    ggml_context * ctx = ggml_init({1 << 16, nullptr, false});
    GGML_ASSERT(ctx);
    auto * tile = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 2, 2, 1);
    auto * data = static_cast<float *>(tile->data);
    for (int i = 0; i < 4; ++i) data[i] = float(i+1);
    auto * result = ggml_win_unpart(ctx, tile, 2, 2, 5);
    compute(ctx, result, 1);
    GGML_ASSERT(memcmp(tile->data, result->data, 4*sizeof(float)) == 0);
    ggml_free(ctx);
}

// The dispatcher skips empty destinations before the CPU kernel, including
// an inverse with no source tile data and an empty-channel convolution.
static void check_empty() {
    ggml_context * ctx = ggml_init({1 << 20, nullptr, false});
    GGML_ASSERT(ctx);
    auto run = [&](ggml_tensor * out) {
        GGML_ASSERT(ggml_is_empty(out));
        compute(ctx, out, 2);
    };
    auto * image = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 0, 3);
    auto * part = ggml_win_part(ctx, image, 2);
    run(part);
    run(ggml_win_unpart(ctx, part, 0, 3, 2));
    auto * tile = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 0, 0, 0);
    run(ggml_win_unpart(ctx, tile, 0, 3, 2));
    auto * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 1, 1);
    auto * kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 0, 1);
    run(ggml_conv_transpose_2d_p0(ctx, kernel, input, 1));
    ggml_free(ctx);
}

static void check_conv(ggml_type type, int stride, int threads) {
    constexpr int iw=3, ih=2, cin=3, batch=2, kw=2, kh=3, cout=2;
    ggml_context * ctx = ggml_init({1 << 20, nullptr, false});
    GGML_ASSERT(ctx);
    ggml_tensor * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, iw, ih, cin, batch);
    ggml_tensor * kernel = ggml_new_tensor_4d(ctx, type, kw, kh, cout, cin);
    auto * src = static_cast<float *>(input->data);
    std::vector<float> k(kw*kh*cout*cin);
    for (int i = 0; i < iw*ih*cin*batch; ++i) src[i] = float(i % 7 - 3);
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = float(int(i % 5) - 2);
        if (type == GGML_TYPE_F32) static_cast<float *>(kernel->data)[i] = k[i];
        else static_cast<ggml_fp16_t *>(kernel->data)[i] = ggml_fp32_to_fp16(k[i]);
    }
    ggml_tensor * out = ggml_conv_transpose_2d_p0(ctx, kernel, input, stride);
    const int64_t ow = (iw-1)*int64_t(stride)+kw, oh = (ih-1)*int64_t(stride)+kh;
    GGML_ASSERT(out->ne[0] == ow && out->ne[1] == oh && out->ne[2] == cout && out->ne[3] == batch);
    std::vector<float> expected(size_t(ow)*oh*cout*batch, 0);
    for (int64_t n=0; n<batch; ++n) for (int64_t c=0; c<cin; ++c) for (int64_t y=0; y<ih; ++y) for (int64_t x=0; x<iw; ++x) {
        for (int64_t oc=0; oc<cout; ++oc) for (int64_t ky=0; ky<kh; ++ky) for (int64_t kx=0; kx<kw; ++kx) {
            expected[((n*cout+oc)*oh+y*stride+ky)*ow+x*stride+kx] +=
                src[((n*cin+c)*ih+y)*iw+x] * k[((c*cout+oc)*kh+ky)*kw+kx];
        }
    }
    compute(ctx, out, threads);
    GGML_ASSERT(std::equal(expected.begin(), expected.end(), static_cast<float *>(out->data)));
    ggml_free(ctx);
}

static void check_metadata() {
    if (sizeof(size_t) < 8) return;
    ggml_context * ctx = ggml_init({1 << 16, nullptr, true});
    GGML_ASSERT(ctx);
    // Only tensor descriptors are allocated, not multi-gigabyte data.
    ggml_tensor * image = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 65536, 65536);
    ggml_tensor * part = ggml_win_part(ctx, image, 1);
    GGML_ASSERT(part->ne[3] == (int64_t{1} << 32));
    GGML_ASSERT(part->data == nullptr && image->data == nullptr);
    ggml_tensor * unpack = ggml_win_unpart(ctx, part, 65536, 65536, 1);
    GGML_ASSERT(unpack->ne[1] == image->ne[1] && unpack->ne[2] == image->ne[2] && unpack->data == nullptr);
    auto * wide = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, int64_t{INT32_MAX}+3, 1);
    auto * wide_part = ggml_win_part(ctx, wide, 2);
    GGML_ASSERT(wide_part->ne[3] == (int64_t{INT32_MAX}+3)/2 && wide_part->data == nullptr);
    // Empty partition/unpartition remain valid metadata-only no-op shapes.
    auto * empty = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 0, 3);
    auto * empty_part = ggml_win_part(ctx, empty, 2);
    auto * empty_unpack = ggml_win_unpart(ctx, empty_part, 0, 3, 2);
    GGML_ASSERT(empty_part->ne[3] == 0 && empty_unpack->ne[1] == 0 && empty_unpack->data == nullptr);
    // Convolution dimensions and scratch planning legitimately exceed int32
    // independently of the tiny metadata context.
    auto * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, (int64_t{1} << 31)+1, 1, 1, 1);
    auto * kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 2, 1, 1, 1);
    auto * out = ggml_conv_transpose_2d_p0(ctx, kernel, input, 1);
    GGML_ASSERT(out->ne[0] == (int64_t{1} << 31)+2 && out->data == nullptr);
    auto * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, out);
    const ggml_cplan plan = ggml_graph_plan(graph, 1, nullptr);
    const size_t expected = ggml_nbytes(input) + ggml_nbytes(kernel);
    size_t src_bytes = 0;
    GGML_ASSERT(ggml_conv_transpose_2d_work_size(kernel, input, &src_bytes) == expected);
    GGML_ASSERT(src_bytes == ggml_nbytes(input));
    GGML_ASSERT(plan.work_size == expected + CACHE_LINE_SIZE && plan.work_data == nullptr);
    auto * narrow = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 1, 1, 1);
    auto * huge_stride = ggml_conv_transpose_2d_p0(ctx, kernel, narrow, INT32_MAX);
    GGML_ASSERT(huge_stride->ne[0] == int64_t{INT32_MAX}*2 + 2 && huge_stride->data == nullptr);
    // The production offset helper must retain both a wide window grid index
    // and the exact coordinate of the last input in a wide-stride convolution.
    GGML_ASSERT(ggml_cpu_index_2d(65535,65536,65535) == (int64_t{1} << 32)-1);
    GGML_ASSERT(ggml_cpu_index_2d(2,INT32_MAX,1) == huge_stride->ne[0]-1);
    GGML_ASSERT(ggml_cpu_index_2d(wide_part->ne[3]-1,2,1) == wide->ne[1]-1);
    ggml_free(ctx);
}

#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
static void expect_reject(void (*fn)()) {
    const pid_t child = fork();
    GGML_ASSERT(child >= 0);
    if (child == 0) {
        ggml_set_abort_callback([](const char *) { _exit(42); });
        fn();
        _exit(1);
    }
    int status = 0;
    GGML_ASSERT(waitpid(child, &status, 0) == child);
    GGML_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 42);
}

static void check_invalid_metadata() {
    expect_reject([] {
        auto * ctx = ggml_init({1 << 16, nullptr, true});
        auto * image = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 2, 2);
        ggml_win_part(ctx, image, 0); // no division by zero
    });
    expect_reject([] {
        auto * ctx = ggml_init({1 << 16, nullptr, true});
        auto * part = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 2, 2, 1);
        ggml_win_unpart(ctx, part, 5, 5, 2); // too few windows
    });
    expect_reject([] {
        auto * ctx = ggml_init({1 << 16, nullptr, true});
        auto * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 1, 1, 1);
        auto * kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 1, 1, 1);
        ggml_conv_transpose_2d_p0(ctx, kernel, input, -1); // negative offset
    });
    if (sizeof(size_t) < 8) {
        puts("3 malformed metadata cases rejected");
        return;
    }
    expect_reject([] {
        auto * ctx = ggml_init({1 << 16, nullptr, true});
        auto * image = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, int64_t{INT32_MAX}+1, 1);
        ggml_win_part(ctx, image, 1); // existing int32 parameter cannot represent npx
    });
    expect_reject([] {
        auto * ctx = ggml_init({1 << 16, nullptr, true});
        auto * image = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, INT32_MAX, 1);
        ggml_win_part(ctx, image, INT32_MAX); // padded F32 destination exceeds pointer domain
    });
    expect_reject([] {
        auto * ctx = ggml_init({1 << 16, nullptr, true});
        auto * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, INT64_MAX/8, 1, 1, 1);
        auto * kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 1, 1, 1);
        ggml_conv_transpose_2d_p0(ctx, kernel, input, 16); // coordinate would overflow int64
    });
    expect_reject([] {
        auto * ctx = ggml_init({1 << 16, nullptr, true});
        auto * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 1, 1, 1);
        auto * kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 1, 1, 1);
        // Metadata only: packed input and kernel independently fit, but the
        // combined work buffer cannot be addressed.
        input->ne[0] = PTRDIFF_MAX/sizeof(float);
        kernel->ne[0] = 2;
        size_t src_bytes;
        ggml_conv_transpose_2d_work_size(kernel, input, &src_bytes);
    });
    puts("7 malformed metadata cases rejected");
}
#endif

int main(int argc, char ** argv) {
    const bool boundaries = argc < 2 || strcmp(argv[1], "--valid-only") != 0;
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
    if (boundaries) check_invalid_metadata();
#endif
    check_window(4, 6, 2, 2);
    check_window(5, 3, 3, 2);
    check_window(2, 1, 4, 5);
    check_window(7, 3, 1, 1);
    check_cropped_tile();
    check_empty();
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) for (int stride : {0, 1, 2, 5}) for (int threads : {1, 3}) {
        check_conv(type, stride, threads);
    }
    puts("window partition/unpartition, empty graph, and convolution transpose numeric controls passed");
    if (boundaries) {
        check_metadata();
        puts("operation layout metadata checks passed");
    }
}

// Metadata-only test for the actual Hexagon host backend in GGML_HEXAGON_STUB mode.
// No tensors are allocated, so the large-size boundaries use negligible memory.
// Build the real ggml/ggml-hexagon targets with GGML_HEXAGON=ON,
// GGML_HEXAGON_STUB=ON and shared libraries. Example for the repository build:
/* c++ -std=c++17 -I ggml/include tests/test-hexagon-fa-wire.cpp -L build/bin \
       -lggml-hexagon -lggml -lggml-base -o test-hexagon-fa-wire
   LD_LIBRARY_PATH=build/bin GGML_HEXAGON_ARCH=v81 GGML_HEXAGON_VMEM=8G \
       GGML_HEXAGON_MBUF=8G,8G ./test-hexagon-fa-wire */
// On GCC hosts that lack __fp16, build the stub backend with
// -DCMAKE_CXX_FLAGS=-D__fp16=_Float16 (native 16-bit type).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-hexagon.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check(bool value, const char * what) {
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

struct ggml_tensor * make_attention(struct ggml_context * ctx, int64_t dimension, int64_t sequence,
        int64_t heads, int64_t batch, enum ggml_type kv_type = GGML_TYPE_F16) {
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dimension, 1, heads, batch);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type, dimension, sequence, heads, batch);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_type, dimension, sequence, heads, batch);
    return ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f, 0.0f, 0.0f);
}

// Keep every descriptor field individually representable while changing a
// two-element outer axis to exercise the total strided byte-span boundary.
static void set_wire_span(ggml_tensor * t, int axis, uint64_t span) {
    check(t->ne[axis] == 2 && span >= ggml_nbytes(t), "two-element outer span fixture");
    t->nb[axis] += span - ggml_nbytes(t);
    for (int i = axis + 1; i < GGML_MAX_DIMS; ++i) {
        check(t->ne[i] == 1, "outer singleton span fixture");
        t->nb[i] = UINT32_MAX;
    }
    check(t->nb[axis] <= UINT32_MAX && ggml_nbytes(t) == span, "span fixture matches requested wire size");
}

static void test_other_planners(ggml_context * ctx, ggml_backend_dev_t dev) {
    ggml_tensor * sx = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 5, 32, 2);
    ggml_tensor * sw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, 32);
    ggml_tensor * ssm = ggml_ssm_conv(ctx, sx, sw);

    ggml_tensor * cw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 4, 8);
    ggml_tensor * cx = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 8, 8, 4, 2);
    ggml_tensor * cwin = ggml_conv_2d_direct(ctx, cw, cx, 1, 1, 1, 1, 1, 1);
    ggml_tensor * ctiled = ggml_conv_2d_direct(ctx, cw, cx, 2, 2, 1, 1, 1, 1);

    ggml_tensor * c3w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 3, 4);
    ggml_tensor * c3x = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 8, 8, 8, 2);
    ggml_tensor * c3 = ggml_conv_3d_direct(ctx, c3w, c3x, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 2);

    ggml_tensor * dx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, 2);
    ggml_tensor * dw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    ggml_tensor * pre = ggml_dsv4_hc_pre(ctx, dx, dw);

    ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, 2);
    ggml_tensor * post_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 2);
    ggml_tensor * post_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    ggml_tensor * post = ggml_dsv4_hc_post(ctx, post_x, residual, post_w, nullptr);

    const ggml_tensor * ops[] = { ssm, cwin, ctiled, c3, pre, post };
    const auto check_ops = [&](bool supported, const char * phase) {
        for (const ggml_tensor * op : ops) {
            if (ggml_backend_dev_supports_op(dev, op) != supported) {
                std::fprintf(stderr, "FAIL: %s: %s\n", phase, ggml_op_desc(op));
                std::exit(1);
            }
        }
    };
    check_ops(true, "ordinary metadata accepted");

    // DMA64's extended buffer addressability remains useful for each
    // individually representable tensor, including strided views.
    constexpr uint64_t boundary = UINT64_C(1) << 32;
    set_wire_span(sx, 2, boundary - 128);
    set_wire_span(cx, 3, boundary - 128);
    set_wire_span(c3x, 3, boundary - 128);
    set_wire_span(dx, 2, boundary - 128);
    set_wire_span(residual, 2, boundary - 128);
    check_ops(true, "representable DMA64 near-wire span accepted");

    // The next representable byte span exceeds htp_tensor.size without
    // overflowing a dimension or stride. Reject before planning/serialization.
    set_wire_span(sx, 2, boundary);
    set_wire_span(cx, 3, boundary);
    set_wire_span(c3x, 3, boundary);
    set_wire_span(dx, 2, boundary);
    set_wire_span(residual, 2, boundary);
    check_ops(false, "oversized wire span rejected");
    std::puts("Six additional Hexagon host planner wire-format checks passed.");
}

int main(int argc, char ** argv) {
    ggml_backend_reg_t reg = ggml_backend_hexagon_reg();
    check(ggml_backend_reg_dev_count(reg) > 0, "stub HTP device exists");
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 96, nullptr, true});
    check(ctx != nullptr, "metadata-only GGML context");
    ggml_tensor * ordinary = make_attention(ctx, 128, 1024, 8, 1);
    check(ggml_backend_dev_supports_op(dev, ordinary), "ordinary F16 KV attention supported");
    ggml_tensor * quantized = make_attention(ctx, 128, 1024, 8, 1, GGML_TYPE_Q8_0);
    check(ggml_backend_dev_supports_op(dev, quantized), "ordinary Q8_0 KV attention supported");
    ggml_tensor * quantized_view = make_attention(ctx, 128, 1024, 8, 1, GGML_TYPE_Q8_0);
    ggml_tensor * view_k = quantized_view->src[1];
    view_k->nb[2] += 128;             // valid gap between KV heads
    view_k->nb[3]  = UINT32_MAX;       // singleton axis, stride fits wire but contributes nothing
    const uint64_t expected_view_span =
        (uint64_t) (view_k->ne[0] / ggml_blck_size(view_k->type)) * view_k->nb[0] +
        (uint64_t) (view_k->ne[1] - 1) * view_k->nb[1] +
        (uint64_t) (view_k->ne[2] - 1) * view_k->nb[2];
    check(ggml_nbytes(view_k) == expected_view_span, "quantized non-contiguous span excludes singleton stride");
    check(ggml_backend_dev_supports_op(dev, quantized_view), "representable non-contiguous Q8_0 view with singleton stride supported");
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 8, 8, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 128, 64, 2, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 128, 64, 2, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 8);
    ggml_tensor * biased = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);
    ggml_tensor * table = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 8, 8);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 64, 8);
    ggml_flash_attn_ext_set_bias(biased, table, ids);
    check(ggml_backend_dev_supports_op(dev, biased), "ordinary masked GQA attention with indexed bias supported");
    if (argc == 2 && std::strcmp(argv[1], "--ordinary-only") == 0) {
        ggml_free(ctx);
        std::puts("Ordinary Hexagon FA support checks passed.");
        return 0;
    }

    ggml_tensor * near_boundary = make_attention(ctx, 256, 16383, 256, 2);
    check(ggml_nbytes(near_boundary->src[1]) < UINT32_MAX, "near-boundary KV span representable");
    check(ggml_backend_dev_supports_op(dev, near_boundary), "near-boundary KV attention supported on DMA64");

    ggml_tensor * too_large = make_attention(ctx, 256, 16384, 256, 2);
    check(ggml_nbytes(too_large->src[1]) == (UINT64_C(1) << 32), "oversized KV span exactly 4 GiB");
    check(too_large->src[1]->nb[3] < UINT32_MAX, "per-axis stride still fits wire");
    check(!ggml_backend_dev_supports_op(dev, too_large), "reject oversized KV span before narrowing");
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(cpu && ggml_backend_dev_supports_op(cpu, too_large), "CPU backend remains eligible for the rejected F32-query op");

    ggml_tensor * singleton_stride = make_attention(ctx, 128, 1024, 8, 1);
    singleton_stride->src[1]->nb[3] = UINT64_C(1) << 32;
    check(ggml_nbytes(singleton_stride->src[1]) < UINT32_MAX, "unused singleton stride does not increase span");
    check(!ggml_backend_dev_supports_op(dev, singleton_stride), "reject unrepresentable singleton stride");
    ggml_tensor * strided = make_attention(ctx, 128, 1024, 8, 1);
    strided->src[1]->nb[2] = UINT32_MAX / 7;
    check(ggml_nbytes(strided->src[1]) > UINT32_MAX, "strided KV span exceeds wire size");
    check(strided->src[1]->nb[2] <= UINT32_MAX, "each strided KV axis fits wire");
    check(!ggml_backend_dev_supports_op(dev, strided), "reject unrepresentable strided KV span");

    ggml_tensor * quantized_strided = make_attention(ctx, 128, 1024, 8, 1, GGML_TYPE_Q8_0);
    quantized_strided->src[1]->nb[2] = UINT32_MAX / 7;
    check(ggml_nbytes(quantized_strided->src[1]) > UINT32_MAX, "quantized strided KV span exceeds wire size");
    check(!ggml_backend_dev_supports_op(dev, quantized_strided), "reject unrepresentable quantized strided KV span");
    test_other_planners(ctx, dev);
    ggml_free(ctx);
    std::puts("Hexagon FA wire-format support checks passed.");
    return 0;
}

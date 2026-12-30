#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

static int failures = 0;

static uint32_t float_bits(float value) {
    static_assert(sizeof(float) == sizeof(uint32_t), "the embedding math tests require binary32 floats");
    static_assert(std::numeric_limits<float>::radix == 2 && std::numeric_limits<float>::digits == 24,
                  "the embedding math tests require binary32 floats");
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static bool has_gradual_underflow() {
    // Volatile operands and results force actual runtime scalar operations.
    // Test both a subnormal result and a subnormal input producing a normal
    // result, since platforms or fast FP modes can flush either to zero.
    volatile float normal = std::numeric_limits<float>::min();
    volatile float half = 0.5f;
    volatile float subnormal_output = normal * half;
    volatile float subnormal_input = std::numeric_limits<float>::denorm_min();
    volatile float scale = 0x1p23f;
    volatile float normal_output = subnormal_input * scale;
    const bool output_supported = float_bits(subnormal_output) == 0x00400000u;
    const bool input_supported = float_bits(normal_output) == 0x00800000u;
    if (!input_supported || !output_supported) {
        std::fprintf(stderr, "SKIP true-subnormal embedding cases: runtime FP mode does not preserve subnormal %s%s%s\n",
                     input_supported ? "" : "inputs", !input_supported && !output_supported ? " and " : "",
                     output_supported ? "" : "outputs");
        return false;
    }
    std::puts("Running true-subnormal embedding cases (gradual underflow supported)");
    return true;
}

static void check_near(const char * what, float actual, double expected, double tolerance) {
    if ((float_bits(actual) & 0x7f800000u) == 0x7f800000u || std::abs(double(actual) - expected) > tolerance) {
        std::fprintf(stderr, "%s: got %.9g, expected %.9g (tolerance %.9g)\n", what, double(actual), expected, tolerance);
        ++failures;
    }
}

static void check_normalize(const char * what, const std::vector<float> & input, const std::vector<double> & expected, int mode = 2) {
    std::vector<float> output(input.size(), 123.0f);
    common_embd_normalize(input.data(), output.data(), int(input.size()), mode);
    std::vector<float> in_place = input;
    common_embd_normalize(in_place.data(), in_place.data(), int(in_place.size()), mode);
    for (size_t i = 0; i < output.size(); ++i) {
        // Compare subnormal nonzero results with a subnormal-sized tolerance,
        // rather than allowing a rounded zero to pass an absolute epsilon.
        const double tolerance = expected[i] == 0.0 ? 0.0 :
            std::max(std::abs(expected[i]) * 2e-6, double(std::numeric_limits<float>::denorm_min()) * 2);
        check_near(what, output[i], expected[i], tolerance);
        check_near(what, in_place[i], expected[i], tolerance);
    }
}

static void check_cosine(const char * what, const std::vector<float> & a, const std::vector<float> & b, double expected) {
    check_near(what, common_embd_similarity_cos(a.data(), b.data(), int(a.size())), expected, 2e-6);
    check_near(what, common_embd_similarity_cos(b.data(), a.data(), int(a.size())), expected, 2e-6);
}

int main(int argc, char ** argv) {
    const bool require_gradual_underflow = argc == 2 && std::strcmp(argv[1], "--require-gradual-underflow") == 0;
    if (argc > 1 && !require_gradual_underflow) {
        std::fprintf(stderr, "usage: %s [--require-gradual-underflow]\n", argv[0]);
        return 1;
    }
    const float largest = std::numeric_limits<float>::max();
    const float smallest = std::numeric_limits<float>::denorm_min();
    const double isqrt2 = 1.0 / std::sqrt(2.0);

    check_normalize("ordinary L2", {3, -4, 12}, {3.0 / 13, -4.0 / 13, 12.0 / 13});
    check_normalize("zero L2", {0, -0.0f}, {0, 0});
    check_normalize("large L2", {1e20f, -1e20f}, {isqrt2, -isqrt2});
    check_normalize("largest finite L2", {largest, -largest}, {isqrt2, -isqrt2});
    check_normalize("tiny L2", {1e-30f, -1e-30f}, {isqrt2, -isqrt2});
    check_normalize("mixed normal magnitude L2", {largest, 1e20f, -largest, 0},
                    {isqrt2, isqrt2 * double(1e20f) / largest, -isqrt2, 0});

    check_normalize("passthrough", {-1.25f, 2.5f}, {-1.25, 2.5}, -1);
    check_normalize("max-absolute", {-1.25f, 2.5f}, {-16380, 32760}, 0);
    check_normalize("taxicab", {-1.25f, 2.5f}, {-1.0 / 3, 2.0 / 3}, 1);
    check_normalize("p-norm", {-1.25f, 2.5f}, {-1.0 / std::cbrt(9.0), 2.0 / std::cbrt(9.0)}, 3);

    check_cosine("ordinary cosine", {3, 4}, {4, 3}, 24.0 / 25);
    check_cosine("ordinary orthogonal", {3, 4}, {-4, 3}, 0);
    check_cosine("both zero", {0, 0}, {0, 0}, 1);
    check_cosine("zero and nonzero", {0, 0}, {3, 4}, 0);
    check_cosine("largest identical", {largest, largest}, {largest, largest}, 1);
    check_cosine("largest opposite", {largest, largest}, {-largest, -largest}, -1);
    check_cosine("largest orthogonal", {largest, largest}, {largest, -largest}, 0);
    check_cosine("mixed normal magnitude collinear", {1e-30f, 0}, {largest, 0}, 1);
    check_cosine("mixed normal magnitude orthogonal", {1e-30f, 0}, {0, largest}, 0);

    if (has_gradual_underflow()) {
        check_normalize("subnormal L2", {smallest, -smallest}, {isqrt2, -isqrt2});
        check_normalize("mixed magnitude subnormal output L2", {largest, 1, -largest, 0}, {isqrt2, isqrt2 / largest, -isqrt2, 0});
        check_cosine("subnormal identical", {smallest, smallest}, {smallest, smallest}, 1);
        check_cosine("subnormal opposite", {smallest, smallest}, {-smallest, -smallest}, -1);
        check_cosine("subnormal orthogonal", {smallest, smallest}, {smallest, -smallest}, 0);
        check_cosine("zero and subnormal", {0, 0}, {smallest, 0}, 0);
        check_cosine("mixed subnormal magnitude collinear", {smallest, 0}, {largest, 0}, 1);
        check_cosine("mixed subnormal magnitude orthogonal", {smallest, 0}, {0, largest}, 0);
    } else if (require_gradual_underflow) {
        std::fprintf(stderr, "Gradual underflow is required for this test run\n");
        ++failures;
    }

    return failures == 0 ? 0 : 1;
}

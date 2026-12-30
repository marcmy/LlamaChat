#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

static int failures = 0;

static void check_near(const char * what, float actual, double expected, double tolerance) {
    if (!std::isfinite(actual) || std::abs(double(actual) - expected) > tolerance) {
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

int main() {
    const float largest = std::numeric_limits<float>::max();
    const float smallest = std::numeric_limits<float>::denorm_min();
    const double isqrt2 = 1.0 / std::sqrt(2.0);

    check_normalize("ordinary L2", {3, -4, 12}, {3.0 / 13, -4.0 / 13, 12.0 / 13});
    check_normalize("zero L2", {0, -0.0f}, {0, 0});
    check_normalize("large L2", {1e20f, -1e20f}, {isqrt2, -isqrt2});
    check_normalize("largest finite L2", {largest, -largest}, {isqrt2, -isqrt2});
    check_normalize("tiny L2", {1e-30f, -1e-30f}, {isqrt2, -isqrt2});
    check_normalize("subnormal L2", {smallest, -smallest}, {isqrt2, -isqrt2});
    check_normalize("mixed magnitude L2", {largest, 1, -largest, 0}, {isqrt2, isqrt2 / largest, -isqrt2, 0});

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
    check_cosine("subnormal identical", {smallest, smallest}, {smallest, smallest}, 1);
    check_cosine("subnormal opposite", {smallest, smallest}, {-smallest, -smallest}, -1);
    check_cosine("subnormal orthogonal", {smallest, smallest}, {smallest, -smallest}, 0);
    check_cosine("zero and subnormal", {0, 0}, {smallest, 0}, 0);
    check_cosine("mixed magnitude collinear", {smallest, 0}, {largest, 0}, 1);
    check_cosine("mixed magnitude orthogonal", {smallest, 0}, {0, largest}, 0);

    return failures == 0 ? 0 : 1;
}

// Host regression for the HTP diagnostic formatter. HAP logging is captured in
// memory; no Hexagon SDK or DSP is required.
/* From the repository root:
   cc -std=c11 -fsanitize=address,undefined -fno-sanitize-recover=all \
      -I tests/hexagon-stubs -I ggml/src/ggml-hexagon/htp \
      tests/test-hex-dump.c -o test-hex-dump && ./test-hex-dump
*/

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static char logged[2048];
static unsigned calls;
static unsigned fail_call;

static void capture_log(const char * format, ...) {
    va_list args;
    va_start(args, format);
    const int count = vsnprintf(logged, sizeof(logged), format, args);
    va_end(args);
    assert(count >= 0 && (size_t) count < sizeof(logged));
}

// Simulate the C library's documented negative return on an encoding error.
// All other calls use the real formatter.
static int test_snprintf(char * dest, size_t size, const char * format, ...) {
    assert(size > 0 && size <= 1024);
    ++calls;
    if (calls == fail_call) {
        // A formatter error need not leave the destination string terminated.
        dest[0] = '!';
        return -1;
    }
    va_list args;
    va_start(args, format);
    const int count = vsnprintf(dest, size, format, args);
    va_end(args);
    return count;
}

#define snprintf test_snprintf
// Emulate the Hexagon half-float type with a native half when supported.
// On other hosts, a float stand-in verifies the same diagnostic formatting.
#if defined(__FLT16_MANT_DIG__)
#define __fp16 _Float16
#else
#define __fp16 float
#endif
typedef __fp16 test_fp16_t;
#include "hex-dump.h"
#undef __fp16
#undef snprintf

#define CHECK_LINE(fn, values, expected) do { \
    calls = 0; fail_call = 0; \
    fn("data", values, 2); \
    assert(strcmp(logged, expected) == 0); \
    assert(calls == 3); \
    /* Truncation in the prefix reaches the fixed end without reading values. */ \
    calls = 0; \
    fn(long_prefix, values, 2); \
    assert(calls == 1); \
    assert(strlen(logged) == 1024 && logged[1023] == '\n'); \
    /* Truncation in an item retains the valid text prefix, then stops. */ \
    calls = 0; \
    fn(near_end_prefix, values, 2); \
    assert(calls == 2); \
    assert(strlen(logged) == 1024 && logged[1023] == '\n'); \
    /* Failure on the first append produces an empty, terminated line. */ \
    calls = 0; fail_call = 1; \
    fn("data", values, 2); \
    assert(calls == 1 && strcmp(logged, "\n") == 0); \
    /* Failure after the prefix retains it intact and stops immediately. */ \
    calls = 0; fail_call = 2; \
    fn("data", values, 2); \
    assert(calls == 2 && strcmp(logged, "data: \n") == 0); \
    fail_call = 0; \
} while (0)

int main(void) {
    char long_prefix[2048];
    memset(long_prefix, 'p', sizeof(long_prefix) - 1);
    long_prefix[sizeof(long_prefix) - 1] = '\0';

    char near_end_prefix[1020];
    memset(near_end_prefix, 'p', sizeof(near_end_prefix) - 1);
    near_end_prefix[sizeof(near_end_prefix) - 1] = '\0';

    const int8_t i8[] = {-128, 127};
    const uint8_t u8[] = {255, 0};
    const int32_t i32[] = {INT32_MIN, INT32_MAX};
    const uint32_t u32[] = {UINT32_MAX, 0};
    const float floats[] = {1.25f, -2.5f};
    const test_fp16_t halves[] = {1.25f, -2.5f};

    CHECK_LINE(hex_dump_uint32_line, u32, "data: 4294967295, 0, \n");
    CHECK_LINE(hex_dump_int8_line, i8, "data: -128, 127, \n");
    CHECK_LINE(hex_dump_uint8_line, u8, "data: 255, 0, \n");
    CHECK_LINE(hex_dump_int32_line, i32, "data: -2147483648, 2147483647, \n");
    CHECK_LINE(hex_dump_f16_line, halves, "data: 1.250000, -2.500000, \n");
    CHECK_LINE(hex_dump_f32_line, floats, "data: 1.250000, -2.500000, \n");

    puts("All six HTP diagnostic line formatters passed normal, truncation, and error cases.");
    return 0;
}

#ifndef HEX_DUMP_H
#define HEX_DUMP_H

#include <HAP_farf.h>

#include <stdint.h>
#include <stdio.h>

// snprintf returns the number of characters it would have written, not the
// number actually stored. Never advance past the buffer's one-past-end pointer.
static inline char * hex_dump_advance(char * p, char * p_end, int count) {
    if (count < 0) {
        *p = '\0';
        return p_end;
    }
    if ((size_t) count >= (size_t) (p_end - p)) {
        return p_end;
    }
    return p + count;
}

static inline void hex_dump_int8_line(char * pref, const int8_t * x, int n) {
    char str[1024], *p = str, *p_end = str + sizeof(str);
    p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%s: ", pref));
    for (int i = 0; i < n && p < p_end; i++) {
        p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%d, ", x[i]));
    }
    FARF(HIGH, "%s\n", str);
}

static inline void hex_dump_uint8_line(char * pref, const uint8_t * x, uint32_t n) {
    char str[1024], *p = str, *p_end = str + sizeof(str);
    p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%s: ", pref));
    for (uint32_t i = 0; i < n && p < p_end; i++) {
        p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%d, ", x[i]));
    }
    FARF(HIGH, "%s\n", str);
}

static inline void hex_dump_uint32_line(char * pref, const uint32_t * x, uint32_t n) {
    char str[1024], *p = str, *p_end = str + sizeof(str);
    p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%s: ", pref));
    for (uint32_t i = 0; i < n && p < p_end; i++) {
        p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%u, ", (unsigned int) x[i]));
    }
    FARF(HIGH, "%s\n", str);
}

static inline void hex_dump_int32_line(char * pref, const int32_t * x, uint32_t n) {
    char str[1024], *p = str, *p_end = str + sizeof(str);
    p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%s: ", pref));
    for (uint32_t i = 0; i < n && p < p_end; i++) {
        p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%d, ", (int) x[i]));
    }
    FARF(HIGH, "%s\n", str);
}

static inline void hex_dump_f16_line(char * pref, const __fp16 * x, uint32_t n) {
    char str[1024], *p = str, *p_end = str + sizeof(str);
    p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%s: ", pref));
    for (uint32_t i = 0; i < n && p < p_end; i++) {
        p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%.6f, ", (float) x[i]));
    }
    FARF(HIGH, "%s\n", str);
}

static inline void hex_dump_f32_line(char * pref, const float * x, uint32_t n) {
    char str[1024], *p = str, *p_end = str + sizeof(str);
    p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%s: ", pref));
    for (uint32_t i = 0; i < n && p < p_end; i++) {
        p = hex_dump_advance(p, p_end, snprintf(p, p_end - p, "%.6f, ", x[i]));
    }
    FARF(HIGH, "%s\n", str);
}

static inline void hex_dump_f32(char * pref, const float * x, uint32_t n) {
    uint32_t n0 = n / 16;
    uint32_t n1 = n % 16;

    uint32_t i = 0;
    for (; i < n0; i++) {
        hex_dump_f32_line(pref, x + (16 * i), 16);
    }
    if (n1) {
        hex_dump_f32_line(pref, x + (16 * i), n1);
    }
}

static inline void hex_dump_f16(char * pref, const __fp16 * x, uint32_t n) {
    uint32_t n0 = n / 16;
    uint32_t n1 = n % 16;

    uint32_t i = 0;
    for (; i < n0; i++) {
        hex_dump_f16_line(pref, x + (16 * i), 16);
    }
    if (n1) {
        hex_dump_f16_line(pref, x + (16 * i), n1);
    }
}

#endif /* HEX_DUMP_H */

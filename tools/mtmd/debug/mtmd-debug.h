#pragma once

#include "mtmd.h"

#include <vector>

// INTERNAL HEADER FOR DEBUGGING PURPOSES ONLY
// NOT INTENDED FOR PUBLIC USE
// Do not raise issues related to this debugging API

// Count elements before allocating any debug buffers. This is also usable by
// the synthetic tests with a capacity limit that requires no allocation.
inline bool mtmd_debug_checked_elements(size_t a, size_t b, size_t limit, size_t & count) {
    if (a == 0 || b == 0 || a > limit / b) {
        return false;
    }
    count = a * b;
    return true;
}

// Match the signed image-area contract in mtmd_image_size::area(). The
// caller supplies the tighter RGB element limit for its buffer/consumer.
inline bool mtmd_debug_square_rgb_layout(int side, size_t limit, size_t & row, size_t & count) {
    return side > 0 && side <= 46000 &&
        mtmd_debug_checked_elements(static_cast<size_t>(side), 3, limit, row) &&
        mtmd_debug_checked_elements(static_cast<size_t>(side), row, limit, count);
}

// encode take the pre-processed f32 values, print the intermidiate values via cb_eval callback
MTMD_API void mtmd_debug_encode_image(mtmd_context * ctx, const std::vector<std::vector<float>> & image);
MTMD_API void mtmd_debug_encode_audio(mtmd_context * ctx, const std::vector<float> & input); // will be broadcasted to fit n_mel

// preprocess take the raw input values
MTMD_API void mtmd_debug_preprocess_image(mtmd_context * ctx, const std::vector<uint8_t> & rgb_values, int nx, int ny);
MTMD_API void mtmd_debug_preprocess_audio(mtmd_context * ctx, const std::vector<float> & pcm_samples);

#include "../examples/embedding-output-layout.h"

#include "ggml.h"

#include <cstdint>
#include <limits>

int main() {
    const size_t unlimited = std::numeric_limits<size_t>::max();

    example_embedding_output_layout small(64, unlimited);
    GGML_ASSERT(small.add_rows(2));
    GGML_ASSERT(small.add_rows(3));
    GGML_ASSERT(small.row_count() == 5 && small.elements() == 320);

    // Boundary checks use metadata only, never allocate these buffers.
    example_embedding_output_layout square(46341, unlimited);
    GGML_ASSERT(!square.add_rows(46341));
    GGML_ASSERT(square.row_count() == 0 && square.elements() == 0);
    GGML_ASSERT(square.add_rows(46340));
    GGML_ASSERT(square.elements() == size_t(46340) * 46341);
    GGML_ASSERT(!square.add_rows(1));
    GGML_ASSERT(square.row_count() == 46340);

    example_embedding_output_layout wrap(65536, unlimited);
    GGML_ASSERT(!wrap.add_rows(65536)); // old signed product could wrap to zero
    GGML_ASSERT(!wrap.add_rows(unlimited));
    GGML_ASSERT(wrap.add_rows(32767));
    GGML_ASSERT(wrap.elements() == size_t(32767) * 65536);
    GGML_ASSERT(!wrap.add_rows(1));

    example_embedding_output_layout capacity(64, 191);
    GGML_ASSERT(capacity.add_rows(2));
    GGML_ASSERT(!capacity.add_rows(1));
    GGML_ASSERT(capacity.row_count() == 2 && capacity.elements() == 128);

    example_embedding_output_layout zero(0, unlimited);
    example_embedding_output_layout negative(-1, unlimited);
    GGML_ASSERT(!zero.add_rows(0));
    GGML_ASSERT(!negative.add_rows(1));

    return 0;
}

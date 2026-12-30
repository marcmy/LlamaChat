#!/usr/bin/env bash
# Standalone RVV conversion test: a standard cross compiler cannot compile the
# full SpaceMiT IME backend without vendor instructions, but these conversion
# functions use only the standard RVV ISA. Link the real ggml metadata and
# assertion code rather than substituting stubs or spoofing the architecture.
set -euo pipefail
work=${1:?Usage: bash tests/test-spacemit-repack-emulation.sh BUILD_DIRECTORY}
mkdir -p "$work"
cmake -S . -B "$work/configure" -G Ninja \
    -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=riscv64 \
    -DCMAKE_C_COMPILER=riscv64-linux-gnu-gcc-14 \
    -DCMAKE_CXX_COMPILER=riscv64-linux-gnu-g++-14 \
    -DCMAKE_EXE_LINKER_FLAGS=-static \
    -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
# CMake generates the project's ggml-version.h; the remainder is three small
# translation units linked with dead-section elimination.
flags=(-march=rv64gcv_zfh_zvfh -mabi=lp64d -O1 -g -ffunction-sections -fdata-sections
       -I ggml/include -I ggml/src -I ggml/src/ggml-cpu)
sanitize=(-fsanitize=undefined -fno-sanitize-recover=all)
riscv64-linux-gnu-gcc-14 -std=gnu11 "${flags[@]}" \
    -I "$work/configure/ggml/src" -c ggml/src/ggml.c -o "$work/ggml.o"
riscv64-linux-gnu-g++-14 -std=c++17 "${flags[@]}" "${sanitize[@]}" \
    -c ggml/src/ggml-cpu/spacemit/repack.cpp -o "$work/repack.o"
riscv64-linux-gnu-g++-14 -std=c++17 "${flags[@]}" "${sanitize[@]}" \
    -c tests/test-spacemit-repack.cpp -o "$work/test.o"
riscv64-linux-gnu-g++-14 -static -Wl,--gc-sections "${sanitize[@]}" \
    "$work/test.o" "$work/repack.o" "$work/ggml.o" -o "$work/test-spacemit-repack"
for vlen in 128 256; do
    echo "Testing RV64 / RVV VLEN=$vlen"
    GGML_NO_BACKTRACE=1 qemu-riscv64 -cpu "rv64,v=true,vlen=$vlen,elen=64,zfh=true,zvfh=true" \
        "$work/test-spacemit-repack"
done

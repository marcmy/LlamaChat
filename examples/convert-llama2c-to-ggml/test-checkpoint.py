#!/usr/bin/env python3
"""Exercise the converter's checkpoint validation with tiny synthetic files."""
import pathlib
import struct
import subprocess
import sys
import tempfile


def write_fixture(directory, shared):
    dim, ff, layers, heads, kv_heads, vocab, seq = 4, 6, 2, 2, 1, 4, 2
    header = struct.pack("=7i", dim, ff, layers, heads, kv_heads, vocab if shared else -vocab, seq)
    groups = [vocab * dim, layers * dim, layers * dim * dim,
              layers * dim * (dim * kv_heads // heads), layers * dim * (dim * kv_heads // heads),
              layers * dim * dim, layers * dim, layers * ff * dim, layers * ff * dim,
              layers * ff * dim, dim, seq * (dim // heads)]
    if not shared:
        groups.append(vocab * dim)
    values = list(range(1, sum(groups) + 1))
    checkpoint = directory / "model.bin"
    checkpoint.write_bytes(header + struct.pack(f"={len(values)}f", *values))
    tokenizer = directory / "tokenizer.bin"
    tokenizer.write_bytes(struct.pack("=I", 1) + b"".join(struct.pack("=fI", 0, 1) + bytes([i + 65]) for i in range(vocab)))
    return checkpoint, tokenizer, header, groups, values


def read_tensors(file):
    data = file.read_bytes()
    assert data[:4] == b"GGUF"
    cursor = 4

    def read(fmt):
        nonlocal cursor
        value, = struct.unpack_from("<" + fmt, data, cursor)
        cursor += struct.calcsize("<" + fmt)
        return value

    def string():
        nonlocal cursor
        length = read("Q")
        val = data[cursor:cursor + length].decode("utf-8")
        cursor += length
        return val

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            child = read("I")
            return [value(child) for _ in range(read("Q"))]
        return read({4: "I", 5: "i", 6: "f"}[kind])

    assert read("I") == 3
    tensors, fields = read("Q"), read("Q")
    metadata = {}
    for _ in range(fields):
        key = string()
        metadata[key] = value(read("I"))
    entries = {}
    for _ in range(tensors):
        name = string()
        shape = [read("Q") for _ in range(read("I"))]
        assert read("I") == 0  # GGML_TYPE_F32
        entries[name] = (shape, read("Q"))
    alignment = metadata.get("general.alignment", 32)
    base = (cursor + alignment - 1) // alignment * alignment
    result = {}
    for name, (shape, offset) in entries.items():
        size = 1
        for n in shape:
            size *= n
        result[name] = (shape, list(struct.unpack_from(f"<{size}f", data, base + offset)))
    return result


def run(exe, directory, checkpoint, tokenizer, success):
    output = directory / "model.gguf"
    output.unlink(missing_ok=True)
    proc = subprocess.run([exe, "--llama2c-model", str(checkpoint), "--copy-vocab-from-model", str(tokenizer),
                           "--llama2c-output-model", str(output)], capture_output=True, text=True, timeout=20)
    if success:
        assert proc.returncode == 0, proc.stderr
        assert output.is_file()
    else:
        assert proc.returncode == 1, proc.stderr
        assert "error:" in proc.stderr, proc.stderr
        assert not output.exists()
    return output


def main():
    exe = str(pathlib.Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        directory = pathlib.Path(tmp)
        for shared in (True, False):
            checkpoint, tokenizer, header, groups, values = write_fixture(directory, shared)
            tensors = read_tensors(run(exe, directory, checkpoint, tokenizer, True))
            assert tensors["token_embd.weight"] == ([4, 4, 1, 1], values[:groups[0]])
            assert tensors["output.weight"] == ([4, 4, 1, 1], values[:groups[0]] if shared else values[-groups[-1]:])
            for layer in range(2):
                for name, group, shape in [("attn_norm", 1, [4]), ("attn_q", 2, [4, 4]), ("attn_k", 3, [4, 2]),
                                           ("attn_v", 4, [4, 2]), ("attn_output", 5, [4, 4]), ("ffn_norm", 6, [4]),
                                           ("ffn_gate", 7, [4, 6]), ("ffn_down", 8, [6, 4]), ("ffn_up", 9, [4, 6])]:
                    n = groups[group] // 2
                    start = sum(groups[:group]) + layer * n
                    assert tensors[f"blk.{layer}.{name}.weight"] == (shape + [1] * (4 - len(shape)), values[start:start + n])
            assert tensors["output_norm.weight"] == ([4, 1, 1, 1], values[sum(groups[:10]):sum(groups[:11])])
        valid = checkpoint.read_bytes()
        invalid_headers = [
            (65536, 6, 2, 2, 1, 65536, 2),  # product exceeds signed 32-bit
            (2147483647, 2147483647, 2147483647, 1, 1, 4, 2),  # size_t product exceeds 64-bit
            (4, 6, 2, 0, 1, 4, 2),
            (4, 6, 2, 2, 1, -2147483648, 2),
            (4, 6, 2, 2, 3, 4, 2),
            (5, 6, 2, 2, 1, 4, 2),
            (4, -6, 2, 2, 1, 4, 2),
            (4, 6, 0, 2, 1, 4, 2),
        ]
        malformed = [struct.pack("=7i", *h) for h in invalid_headers] + [valid[:-1], valid + b"x", header[:5]]
        for payload in malformed:
            checkpoint.write_bytes(payload)
            run(exe, directory, checkpoint, tokenizer, False)
        print(f"Passed 2 valid conversions and {len(malformed)} malformed checkpoint cases")


if __name__ == "__main__":
    main()

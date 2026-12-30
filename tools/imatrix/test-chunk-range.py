"""Exercise chunk bounds through the real CLI using a tiny generated CPU model."""
import pathlib
import subprocess
import sys
import tempfile


def run(args):
    return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", timeout=90, check=False)


def main():
    imatrix = str(pathlib.Path(sys.argv[1]).resolve())
    models = str(pathlib.Path(sys.argv[2]).resolve())
    with tempfile.TemporaryDirectory(prefix="imatrix-chunk-range-") as tmp:
        root = pathlib.Path(tmp)
        generated = run([models, "-a", "^llama$", "-s", "1", "-o", tmp])
        assert generated.returncode == 0, generated.stdout
        model = root / "llama-dense.gguf"
        assert model.is_file(), generated.stdout
        corpus = root / "calibration.txt"
        corpus.write_text("hello world " * 200, encoding="utf-8")
        common = [imatrix, "-m", str(model), "-f", str(corpus), "-c", "32",
                  "-b", "32", "-t", "1", "-ngl", "0", "-lv", "5"]

        def check(name, extra, expected, diagnostic):
            output = root / (name + ".gguf")
            result = run(common + extra + ["-o", str(output)])
            assert result.returncode == expected, result.stdout
            assert diagnostic in result.stdout, result.stdout
            assert output.is_file() == (expected == 0), result.stdout
            assert "runtime error:" not in result.stdout, result.stdout
            print(f"{name}: OK")
            return output

        normal = ["--chunks", "1", "--no-ppl"]
        valid = check("skip-one", normal + ["--chunk", "1"], 0, "removing initial 1 chunks")
        zero = check("skip-zero", normal + ["--chunk", "0"], 0, "computing over 1 chunks")
        negative = check("skip-negative", normal + ["--chunk", "-1"], 0, "computing over 1 chunks")
        assert zero.read_bytes() == negative.read_bytes()
        check("oversized-skip", normal + ["--chunk", str(2**31 - 1)], 1,
              "not enough tokens left")
        check("oversized-product", normal + ["--chunk", str(2**27)], 1,
              "not enough tokens left")
        check("ordinary-out-of-range-skip", normal + ["--chunk", "1000"], 1,
              "not enough tokens left")

        probe = ["--in-file", str(valid), "--dkl-probe"]
        check("probe-one", probe + ["--chunk", "1", "--probe-chunks", "1"], 0,
              "base log-probabilities of 1 chunks")
        check("oversized-probe-skip", probe + ["--chunk", str(2**31 - 1),
                                               "--probe-chunks", "1"], 1,
              "no tokens left after removing")
        check("oversized-probe-count", probe + ["--probe-chunks", str(2**31 - 1)], 1,
              "need 68719476704 tokens")


if __name__ == "__main__":
    main()

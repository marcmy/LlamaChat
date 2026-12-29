"""Offline regression checks for the Transformers-based converter API."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from conversion.base import ModelBase, ModelType, get_model_architecture
from gguf import GGUFReader


class TestTransformersCompatibility(unittest.TestCase):
    def test_model_config_uses_transformers_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(json.dumps({
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "vocab_size": 3,
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "intermediate_size": 8,
            }), encoding="utf-8")

            config = ModelBase.load_hparams(model_dir, is_mistral_format=False, guess=False)

            # This is populated by AutoConfig and absent from our minimal JSON,
            # so a silent fallback to the raw configuration would not pass.
            self.assertIn("max_position_embeddings", config)
            self.assertEqual(config["hidden_size"], 4)
            self.assertEqual(get_model_architecture(config, ModelType.TEXT), "LlamaForCausalLM")

    def test_local_tokenizers_backend_exposes_vocab_and_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            vocab = {"[UNK]": 0, "hello": 1, "world": 2}
            backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            backend.save(str(model_dir / "tokenizer.json"))
            (model_dir / "tokenizer_config.json").write_text(json.dumps({
                "tokenizer_class": "TokenizersBackend",
                "unk_token": "[UNK]",
            }), encoding="utf-8")

            tokenizer = AutoTokenizer.from_pretrained(
                model_dir, local_files_only=True, trust_remote_code=False
            )

            # The converter reads these real tokenizer APIs and token IDs.
            self.assertEqual(tokenizer.vocab, vocab)
            self.assertEqual(tokenizer.encode("hello world", add_special_tokens=False), [1, 2])
            self.assertEqual(tokenizer.encode("unknown", add_special_tokens=False), [0])

    def test_tiny_local_llama_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checkpoint = directory / "model"
            checkpoint.mkdir()
            spm.SentencePieceTrainer.train(
                sentence_iterator=iter([
                    "hello world", "tiny local model", "synthetic test data", "hello tiny test"
                ]),
                model_prefix=str(checkpoint / "tokenizer"),
                vocab_size=32,
                hard_vocab_limit=False,
                model_type="unigram",
                unk_id=0, bos_id=1, eos_id=2, pad_id=3,
                num_threads=1,
                shuffle_input_sentence=False,
            )
            tokenizer = spm.SentencePieceProcessor(model_file=str(checkpoint / "tokenizer.model"))
            vocab_size = tokenizer.vocab_size()
            config = LlamaConfig(
                vocab_size=vocab_size,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                max_position_embeddings=32,
                bos_token_id=1, eos_token_id=2, pad_token_id=3,
            )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                model = LlamaForCausalLM(config)
                expected_embeddings = model.model.embed_tokens.weight.detach().to(torch.float16).numpy()
                model.save_pretrained(checkpoint)

            output = directory / "tiny.gguf"
            converter = Path(__file__).resolve().parents[1] / "convert_hf_to_gguf.py"
            process = subprocess.run(
                [sys.executable, str(converter), "--outfile", str(output), "--outtype", "f16", str(checkpoint)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

            reader = GGUFReader(output)
            self.assertEqual(reader.fields["general.architecture"].contents(), "llama")
            self.assertEqual(reader.fields["llama.block_count"].contents(), 1)
            self.assertEqual(reader.fields["llama.embedding_length"].contents(), 8)
            self.assertEqual(len(reader.fields["tokenizer.ggml.tokens"].contents()), vocab_size)
            self.assertEqual(reader.fields["llama.rope.freq_base"].contents(), 10000.0)
            embedding = next(tensor for tensor in reader.tensors if tensor.name == "token_embd.weight")
            np.testing.assert_array_equal(embedding.data, expected_embeddings)
            # Allow the temporary directory to be removed on Windows as well.
            del embedding, reader


if __name__ == "__main__":
    unittest.main()

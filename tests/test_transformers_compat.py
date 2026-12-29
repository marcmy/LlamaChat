"""Offline regression checks for the Transformers-based converter API."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer

from conversion.base import ModelBase, ModelType, get_model_architecture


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


if __name__ == "__main__":
    unittest.main()

"""Tests for MLC chat configuration generator."""

import json
import pytest
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.generator import gen_config, list_conversation_templates


class TestGenConfig:
    """Tests for configuration generation."""

    def _create_mock_model_dir(self, tmp_path: Path) -> Path:
        """Create a mock model directory with config.json and tokenizer files."""
        model_dir = tmp_path / "mock_model"
        model_dir.mkdir()

        config = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vocab_size": 32000,
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "max_position_embeddings": 8192,
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        (model_dir / "tokenizer.json").write_text("{}")
        (model_dir / "tokenizer_config.json").write_text("{}")

        return model_dir

    def test_gen_config_creates_output(self, tmp_path):
        model_dir = self._create_mock_model_dir(tmp_path)
        output_dir = tmp_path / "output"

        result = gen_config(
            config_path=model_dir / "config.json",
            model_type="llama",
            quantization="q4f16_1",
            conv_template="llama-3",
            output=output_dir,
        )

        assert result.is_file()
        assert result.name == "mlc-chat-config.json"

    def test_gen_config_content(self, tmp_path):
        model_dir = self._create_mock_model_dir(tmp_path)
        output_dir = tmp_path / "output"

        result = gen_config(
            config_path=model_dir / "config.json",
            model_type="llama",
            quantization="q4f16_1",
            conv_template="llama-3",
            output=output_dir,
        )

        with open(result) as f:
            config = json.load(f)

        assert config["model_type"] == "llama"
        assert config["quantization"] == "q4f16_1"
        assert config["conv_template"] == "llama-3"
        assert config["vocab_size"] == 32000

    def test_gen_config_copies_tokenizer(self, tmp_path):
        model_dir = self._create_mock_model_dir(tmp_path)
        output_dir = tmp_path / "output"

        gen_config(
            config_path=model_dir / "config.json",
            model_type="llama",
            quantization="q4f16_1",
            conv_template="llama-3",
            output=output_dir,
        )

        assert (output_dir / "tokenizer.json").is_file()

    def test_gen_config_missing_config(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            gen_config(
                config_path=tmp_path / "nonexistent" / "config.json",
                model_type="llama",
                quantization="q4f16_1",
                conv_template="llama-3",
                output=tmp_path / "output",
            )

    def test_context_window_override(self, tmp_path):
        model_dir = self._create_mock_model_dir(tmp_path)
        output_dir = tmp_path / "output"

        result = gen_config(
            config_path=model_dir / "config.json",
            model_type="llama",
            quantization="q4f16_1",
            conv_template="llama-3",
            output=output_dir,
            context_window_size=2048,
        )

        with open(result) as f:
            config = json.load(f)

        assert config["context_window_size"] == 2048

    def test_list_templates(self):
        templates = list_conversation_templates()
        assert isinstance(templates, dict)
        assert "llama-3" in templates
        assert "chatml" in templates


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

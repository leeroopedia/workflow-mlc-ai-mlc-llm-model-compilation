"""Tests for quantization and model registries."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.quantization.registry import (
    QUANTIZATION_REGISTRY,
    get_quantization,
    get_recommended_quantization,
    list_quantization_modes,
)
from src.config.model_registry import (
    MODEL_REGISTRY,
    get_model_info,
    list_supported_models,
)


class TestQuantizationRegistry:
    """Tests for the quantization registry."""

    def test_registry_not_empty(self):
        assert len(QUANTIZATION_REGISTRY) > 0

    def test_common_modes_exist(self):
        common_modes = ["q0f16", "q4f16_1", "q4f32_1", "q3f16_1"]
        for mode in common_modes:
            assert mode in QUANTIZATION_REGISTRY, f"{mode} not in registry"

    def test_get_quantization_valid(self):
        config = get_quantization("q4f16_1")
        assert config.name == "q4f16_1"
        assert config.kind == "group-quant"
        assert config.model_dtype == "float16"

    def test_get_quantization_invalid(self):
        with pytest.raises(ValueError, match="Unknown quantization mode"):
            get_quantization("nonexistent_mode")

    def test_list_modes(self):
        modes = list_quantization_modes()
        assert isinstance(modes, list)
        assert len(modes) > 0
        assert modes == sorted(modes)  # Should be sorted

    def test_recommended_quantization(self):
        assert get_recommended_quantization("cuda") == "q4f16_1"
        assert get_recommended_quantization("webgpu") == "q4f32_1"

    def test_all_configs_have_required_fields(self):
        for name, config in QUANTIZATION_REGISTRY.items():
            assert config.name == name
            assert config.kind in (
                "no-quant", "group-quant", "awq", "ft-quant",
                "per-tensor-quant", "block-scale-quant",
            )
            assert config.model_dtype in ("float16", "bfloat16", "float32")


class TestModelRegistry:
    """Tests for the model registry."""

    def test_registry_not_empty(self):
        assert len(MODEL_REGISTRY) > 0

    def test_common_models_exist(self):
        common_models = ["llama", "mistral", "gemma", "qwen2", "phi3"]
        for model in common_models:
            assert model in MODEL_REGISTRY, f"{model} not in registry"

    def test_get_model_info_valid(self):
        info = get_model_info("llama")
        assert info.name == "llama"
        assert info.architecture_key == "LlamaForCausalLM"
        assert len(info.supported_quantizations) > 0

    def test_get_model_info_invalid(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            get_model_info("nonexistent_model")

    def test_list_supported_models(self):
        models = list_supported_models()
        assert isinstance(models, list)
        assert len(models) > 0
        assert models == sorted(models)

    def test_all_models_have_default_template(self):
        for name, info in MODEL_REGISTRY.items():
            assert info.default_conv_template, f"{name} missing default conv template"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

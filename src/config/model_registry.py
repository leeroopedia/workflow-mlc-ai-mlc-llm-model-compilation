"""Model architecture registry.

Maps model type identifiers to their architecture names and
configuration details. Used during config generation and
compilation to select the correct model implementation.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("mlc_compilation.config.model_registry")


@dataclass
class ModelInfo:
    """Information about a supported model architecture.

    Attributes:
        name: Canonical model type name (e.g., "llama").
        architecture_key: The key in config.json's "architectures" field.
        default_conv_template: Suggested conversation template.
        supported_quantizations: List of supported quantization modes.
    """
    name: str
    architecture_key: str
    default_conv_template: str
    supported_quantizations: List[str]


# Registry of supported model architectures
MODEL_REGISTRY: Dict[str, ModelInfo] = {
    "llama": ModelInfo(
        name="llama",
        architecture_key="LlamaForCausalLM",
        default_conv_template="llama-3",
        supported_quantizations=[
            "q0f16", "q0f32", "q3f16_1", "q4f16_1", "q4f16_2",
            "q4f32_1", "q4f16_ft", "e4m3_e4m3_f16",
        ],
    ),
    "mistral": ModelInfo(
        name="mistral",
        architecture_key="MistralForCausalLM",
        default_conv_template="mistral_default",
        supported_quantizations=[
            "q0f16", "q0f32", "q3f16_1", "q4f16_1", "q4f32_1",
        ],
    ),
    "gemma": ModelInfo(
        name="gemma",
        architecture_key="GemmaForCausalLM",
        default_conv_template="gemma_instruction",
        supported_quantizations=[
            "q0f16", "q0f32", "q4f16_1", "q4f32_1",
        ],
    ),
    "qwen2": ModelInfo(
        name="qwen2",
        architecture_key="Qwen2ForCausalLM",
        default_conv_template="chatml",
        supported_quantizations=[
            "q0f16", "q0bf16", "q0f32", "q4f16_1", "q4f32_1",
        ],
    ),
    "phi3": ModelInfo(
        name="phi3",
        architecture_key="Phi3ForCausalLM",
        default_conv_template="phi-3",
        supported_quantizations=[
            "q0f16", "q0f32", "q4f16_1", "q4f32_1",
        ],
    ),
    "mixtral": ModelInfo(
        name="mixtral",
        architecture_key="MixtralForCausalLM",
        default_conv_template="mistral_default",
        supported_quantizations=[
            "q0f16", "q0f32", "q3f16_1", "q4f16_1", "q4f32_1",
        ],
    ),
    "gpt2": ModelInfo(
        name="gpt2",
        architecture_key="GPT2LMHeadModel",
        default_conv_template="gpt2",
        supported_quantizations=["q0f16", "q0f32", "q4f16_1"],
    ),
    "stablelm": ModelInfo(
        name="stablelm",
        architecture_key="StableLmForCausalLM",
        default_conv_template="stablelm-2",
        supported_quantizations=["q0f16", "q0f32", "q4f16_1"],
    ),
    "deepseek_v2": ModelInfo(
        name="deepseek_v2",
        architecture_key="DeepseekV2ForCausalLM",
        default_conv_template="deepseek",
        supported_quantizations=["q0f16", "q0bf16", "q4f16_1"],
    ),
    "internlm2": ModelInfo(
        name="internlm2",
        architecture_key="InternLM2ForCausalLM",
        default_conv_template="chatml",
        supported_quantizations=["q0f16", "q0f32", "q4f16_1"],
    ),
    "chatglm": ModelInfo(
        name="chatglm",
        architecture_key="ChatGLMModel",
        default_conv_template="glm",
        supported_quantizations=["q0f16", "q0f32", "q4f16_1"],
    ),
    "cohere": ModelInfo(
        name="cohere",
        architecture_key="CohereForCausalLM",
        default_conv_template="chatml",
        supported_quantizations=["q0f16", "q0f32", "q4f16_1"],
    ),
}

# Architecture name -> model type mapping for auto-detection
_ARCHITECTURE_MAP: Dict[str, str] = {
    info.architecture_key: name for name, info in MODEL_REGISTRY.items()
}


def detect_model_type(config_path: Path) -> str:
    """Auto-detect the model type from a config.json file.

    Reads the "architectures" field from the config and maps it to
    a known model type.

    Args:
        config_path: Path to the model's config.json.

    Returns:
        Model type identifier string.

    Raises:
        ValueError: If the architecture is not recognized.
    """
    with open(config_path, "r") as f:
        config = json.load(f)

    architectures = config.get("architectures", [])
    model_type_field = config.get("model_type", "")

    # Try architecture field first
    for arch in architectures:
        if arch in _ARCHITECTURE_MAP:
            detected = _ARCHITECTURE_MAP[arch]
            logger.info("Detected model type '%s' from architecture '%s'", detected, arch)
            return detected

    # Fall back to model_type field
    if model_type_field in MODEL_REGISTRY:
        logger.info("Detected model type '%s' from model_type field", model_type_field)
        return model_type_field

    raise ValueError(
        f"Unrecognized model architecture: {architectures}. "
        f"Supported architectures: {list(_ARCHITECTURE_MAP.keys())}. "
        f"You can specify the model type manually with --model-type."
    )


def get_model_info(model_type: str) -> ModelInfo:
    """Look up model information from the registry.

    Args:
        model_type: Model type identifier.

    Returns:
        ModelInfo for the requested model type.

    Raises:
        ValueError: If the model type is not in the registry.
    """
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported types: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[model_type]


def list_supported_models() -> List[str]:
    """Return a sorted list of supported model type identifiers."""
    return sorted(MODEL_REGISTRY.keys())

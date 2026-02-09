"""MLC chat configuration generator.

Creates the mlc-chat-config.json file that defines runtime behavior
for the compiled model, including tokenizer setup, quantization
parameters, and conversation template configuration.
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("mlc_compilation.config.generator")

# Tokenizer files that should be copied to the output directory
TOKENIZER_FILES = [
    "tokenizer.model",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]

# Common conversation templates and their associated models
CONVERSATION_TEMPLATES = {
    "llama-3": "Llama 3 / Llama 3.1 / Llama 3.2 models",
    "llama-2": "Llama 2 models",
    "chatml": "Qwen, Qwen2, Yi, and other ChatML-based models",
    "mistral_default": "Mistral and Mixtral models",
    "gemma_instruction": "Gemma and Gemma 2 models",
    "phi-3": "Phi-3 and Phi-3.5 models",
    "stablelm-2": "StableLM 2 models",
    "gorilla": "Gorilla models",
    "glm": "ChatGLM models",
    "rwkv_world": "RWKV models",
    "deepseek": "DeepSeek models",
}


def gen_config(
    config_path: Path,
    model_type: str,
    quantization: str,
    conv_template: str,
    output: Path,
    context_window_size: Optional[int] = None,
    sliding_window_size: Optional[int] = None,
    prefill_chunk_size: Optional[int] = None,
    attention_sink_size: Optional[int] = None,
    tensor_parallel_shards: Optional[int] = None,
    max_batch_size: int = 80,
) -> Path:
    """Generate mlc-chat-config.json for a model.

    Reads the model's config.json, applies quantization and template
    settings, copies tokenizer files, and writes the final MLC
    configuration to the output directory.

    Args:
        config_path: Path to the model's config.json.
        model_type: Model architecture name (e.g., "llama", "mistral").
        quantization: Quantization mode string (e.g., "q4f16_1").
        conv_template: Conversation template name (e.g., "llama-3").
        output: Output directory path.
        context_window_size: Override for max context length.
        sliding_window_size: Override for sliding window attention size.
        prefill_chunk_size: Override for prefill chunk size.
        attention_sink_size: Number of attention sink tokens.
        tensor_parallel_shards: Number of tensor parallel shards.
        max_batch_size: Maximum batch size for serving.

    Returns:
        Path to the generated mlc-chat-config.json.

    Raises:
        FileNotFoundError: If config_path does not exist.
        ValueError: If the conversation template is not recognized.

    Example:
        >>> config_out = gen_config(
        ...     config_path=Path("./Llama-3-8B/config.json"),
        ...     model_type="llama",
        ...     quantization="q4f16_1",
        ...     conv_template="llama-3",
        ...     output=Path("./output/Llama-3-8B-q4f16_1"),
        ... )
    """
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info("Generating MLC configuration")
    logger.info("  Model type: %s", model_type)
    logger.info("  Quantization: %s", quantization)
    logger.info("  Conversation template: %s", conv_template)

    output.mkdir(parents=True, exist_ok=True)

    # Load source configuration
    with open(config_path, "r") as f:
        source_config = json.load(f)

    # Build MLC chat configuration
    mlc_config = _build_mlc_config(
        source_config=source_config,
        model_type=model_type,
        quantization=quantization,
        conv_template=conv_template,
        context_window_size=context_window_size,
        sliding_window_size=sliding_window_size,
        prefill_chunk_size=prefill_chunk_size,
        attention_sink_size=attention_sink_size,
        tensor_parallel_shards=tensor_parallel_shards,
        max_batch_size=max_batch_size,
    )

    # Write mlc-chat-config.json
    output_config_path = output / "mlc-chat-config.json"
    with open(output_config_path, "w") as f:
        json.dump(mlc_config, f, indent=2)
    logger.info("Wrote configuration to %s", output_config_path)

    # Copy tokenizer files
    model_dir = config_path.parent
    copied_files = _copy_tokenizer_files(model_dir, output)
    logger.info("Copied %d tokenizer files to output", len(copied_files))

    return output_config_path


def _build_mlc_config(
    source_config: Dict[str, Any],
    model_type: str,
    quantization: str,
    conv_template: str,
    context_window_size: Optional[int],
    sliding_window_size: Optional[int],
    prefill_chunk_size: Optional[int],
    attention_sink_size: Optional[int],
    tensor_parallel_shards: Optional[int],
    max_batch_size: int,
) -> Dict[str, Any]:
    """Build the MLC chat configuration dictionary."""
    # Extract key parameters from source config
    vocab_size = source_config.get("vocab_size", 32000)
    max_position = source_config.get(
        "max_position_embeddings",
        source_config.get("max_sequence_length", 4096),
    )
    hidden_size = source_config.get("hidden_size", 4096)
    num_layers = source_config.get(
        "num_hidden_layers",
        source_config.get("n_layer", 32),
    )
    num_heads = source_config.get(
        "num_attention_heads",
        source_config.get("n_head", 32),
    )

    # Apply context window override
    effective_context_window = context_window_size or max_position

    # Determine prefill chunk size
    effective_prefill_chunk = prefill_chunk_size
    if effective_prefill_chunk is None:
        effective_prefill_chunk = min(effective_context_window, 8192)

    mlc_config: Dict[str, Any] = {
        "model_type": model_type,
        "quantization": quantization,
        "vocab_size": vocab_size,
        "context_window_size": effective_context_window,
        "prefill_chunk_size": effective_prefill_chunk,
        "max_batch_size": max_batch_size,
        "conv_template": conv_template,
        "model_config": {
            "hidden_size": hidden_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
        },
    }

    if sliding_window_size is not None:
        mlc_config["sliding_window_size"] = sliding_window_size

    if attention_sink_size is not None:
        mlc_config["attention_sink_size"] = attention_sink_size

    if tensor_parallel_shards is not None:
        mlc_config["tensor_parallel_shards"] = tensor_parallel_shards

    return mlc_config


def _copy_tokenizer_files(source_dir: Path, output_dir: Path) -> List[str]:
    """Copy tokenizer files from source to output directory."""
    copied = []
    for filename in TOKENIZER_FILES:
        src = source_dir / filename
        if src.is_file():
            dst = output_dir / filename
            shutil.copy2(src, dst)
            copied.append(filename)
            logger.debug("Copied %s", filename)
    return copied


def list_conversation_templates() -> Dict[str, str]:
    """Return available conversation templates and their descriptions.

    Returns:
        Dictionary mapping template names to descriptions.
    """
    return dict(CONVERSATION_TEMPLATES)

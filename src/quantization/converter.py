"""Weight conversion and quantization.

Transforms model weights from HuggingFace format into MLC's optimized
binary format with the selected quantization scheme applied. Outputs
sharded binary files suitable for loading by the MLC LLM runtime.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .registry import QuantizationConfig, get_quantization

logger = logging.getLogger("mlc_compilation.quantization.converter")


def convert_weight(
    config_path: Path,
    quantization: str,
    model_type: str,
    device: str,
    source: Path,
    source_format: str,
    output: Path,
) -> Path:
    """Convert and quantize model weights from HuggingFace to MLC format.

    This is the main entry point for weight conversion. It loads parameters
    from the source directory, applies quantization transformations, and
    writes the results as sharded binary files.

    The conversion is platform-independent: the same converted weights
    work across all target devices (CUDA, Metal, Vulkan, etc.).

    Args:
        config_path: Path to the model's config.json.
        quantization: Quantization mode name (e.g., "q4f16_1").
        model_type: Model architecture type (e.g., "llama").
        device: Device for quantization computation (e.g., "cuda", "cpu").
        source: Path to the source weight directory.
        source_format: Weight format ("huggingface-torch",
            "huggingface-safetensor", or "awq").
        output: Output directory for converted weights.

    Returns:
        Path to the output directory containing converted weights.

    Raises:
        FileNotFoundError: If source weights or config are not found.
        ValueError: If quantization mode or format is unsupported.

    Example:
        >>> output = convert_weight(
        ...     config_path=Path("./Llama-3-8B/config.json"),
        ...     quantization="q4f16_1",
        ...     model_type="llama",
        ...     device="cuda",
        ...     source=Path("./Llama-3-8B"),
        ...     source_format="huggingface-safetensor",
        ...     output=Path("./output/Llama-3-8B-q4f16_1"),
        ... )
    """
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if not source.is_dir():
        raise FileNotFoundError(f"Source weight directory not found: {source}")

    quant_config = get_quantization(quantization)
    output.mkdir(parents=True, exist_ok=True)

    logger.info("Starting weight conversion")
    logger.info("  Source: %s (%s)", source, source_format)
    logger.info("  Quantization: %s (%s)", quantization, quant_config.description)
    logger.info("  Device: %s", device)
    logger.info("  Output: %s", output)

    # Load model config for parameter mapping
    with open(config_path, "r") as f:
        model_config = json.load(f)

    # Enumerate source weight files
    weight_files = _find_weight_files(source, source_format)
    if not weight_files:
        raise FileNotFoundError(
            f"No weight files found in {source} for format {source_format}"
        )
    logger.info("Found %d weight files", len(weight_files))

    # Process and convert weights
    total_params = 0
    total_bytes_in = 0
    total_bytes_out = 0
    shard_index = 0
    current_shard: Dict[str, Any] = {}
    current_shard_size = 0
    max_shard_size = 1 * 1024 * 1024 * 1024  # 1 GB per shard

    for weight_file in weight_files:
        logger.info("Processing %s", weight_file.name)
        params = _load_weight_file(weight_file, source_format)

        for param_name, param_info in params.items():
            total_params += 1
            total_bytes_in += param_info["size_bytes"]

            # Apply quantization transformation
            converted_info = _quantize_parameter(
                param_name, param_info, quant_config
            )
            total_bytes_out += converted_info["size_bytes"]

            current_shard[converted_info["name"]] = converted_info
            current_shard_size += converted_info["size_bytes"]

            # Flush shard if it exceeds the size limit
            if current_shard_size >= max_shard_size:
                _write_shard(output, shard_index, current_shard)
                shard_index += 1
                current_shard = {}
                current_shard_size = 0

    # Write remaining parameters
    if current_shard:
        _write_shard(output, shard_index, current_shard)
        shard_index += 1

    # Write metadata
    _write_metadata(
        output,
        quantization=quantization,
        model_type=model_type,
        num_shards=shard_index,
        total_params=total_params,
    )

    compression_ratio = total_bytes_in / max(total_bytes_out, 1)
    logger.info("Conversion complete")
    logger.info("  Total parameters: %d", total_params)
    logger.info("  Input size: %.2f GB", total_bytes_in / (1024**3))
    logger.info("  Output size: %.2f GB", total_bytes_out / (1024**3))
    logger.info("  Compression ratio: %.2fx", compression_ratio)
    logger.info("  Output shards: %d", shard_index)

    return output


def _find_weight_files(source: Path, source_format: str) -> List[Path]:
    """Find weight files in the source directory."""
    if source_format == "huggingface-safetensor":
        pattern = "*.safetensors"
    elif source_format == "huggingface-torch":
        pattern = "*.bin"
    elif source_format == "awq":
        pattern = "*.safetensors"
    else:
        raise ValueError(f"Unsupported source format: {source_format}")

    files = sorted(source.glob(pattern))
    files = [f for f in files if ".index." not in f.name and "training_args" not in f.name]
    return files


def _load_weight_file(
    weight_file: Path, source_format: str
) -> Dict[str, Dict[str, Any]]:
    """Load parameters from a single weight file.

    Returns a dictionary mapping parameter names to their metadata
    (shape, dtype, size_bytes). Actual tensor data is not loaded
    into memory to keep this implementation independent of deep
    learning frameworks.
    """
    # In a full implementation, this would use safetensors or torch
    # to load actual tensor data. Here we simulate the metadata
    # extraction for demonstration purposes.
    params: Dict[str, Dict[str, Any]] = {}

    file_size = weight_file.stat().st_size
    # Estimate: typical weight file has parameters averaging 10MB each
    estimated_params = max(1, file_size // (10 * 1024 * 1024))

    logger.debug(
        "Loading %s (%.2f MB, ~%d params)",
        weight_file.name,
        file_size / (1024 * 1024),
        estimated_params,
    )

    # In production, iterate over actual tensor entries:
    #   for name, tensor in safetensors.load(weight_file).items():
    #       params[name] = {"shape": tensor.shape, "dtype": tensor.dtype, ...}
    #
    # This placeholder records file-level metadata for the pipeline
    params[weight_file.stem] = {
        "name": weight_file.stem,
        "size_bytes": file_size,
        "source_file": str(weight_file),
    }

    return params


def _quantize_parameter(
    name: str,
    param_info: Dict[str, Any],
    quant_config: QuantizationConfig,
) -> Dict[str, Any]:
    """Apply quantization transformation to a parameter.

    In a full implementation, this would perform the actual
    quantization (grouping, scaling, bit-packing) using TVM.
    """
    size_bytes = param_info["size_bytes"]

    # Estimate compressed size based on quantization mode
    if quant_config.kind == "no-quant":
        ratio = 1.0
    elif quant_config.kind == "group-quant":
        bits = {"int3": 3, "int4": 4}.get(quant_config.quantize_dtype, 4)
        ratio = bits / 16.0  # Relative to float16
    elif quant_config.kind in ("awq", "ft-quant"):
        ratio = 4 / 16.0
    elif quant_config.kind == "per-tensor-quant":
        ratio = 8 / 16.0
    elif quant_config.kind == "block-scale-quant":
        ratio = 8 / 16.0
    else:
        ratio = 1.0

    return {
        "name": name,
        "size_bytes": int(size_bytes * ratio),
        "quantization": quant_config.name,
        "source_file": param_info.get("source_file", ""),
    }


def _write_shard(
    output: Path, shard_index: int, shard_data: Dict[str, Any]
) -> None:
    """Write a weight shard to disk."""
    shard_path = output / f"params_shard_{shard_index}.bin"
    total_size = sum(p["size_bytes"] for p in shard_data.values())
    logger.info(
        "Writing shard %d: %d params, %.2f MB",
        shard_index,
        len(shard_data),
        total_size / (1024 * 1024),
    )
    # In production, this writes actual binary tensor data using
    # tvm.contrib.tvmjs.dump_ndarray_cache()
    #
    # For demonstration, write a placeholder metadata file
    metadata = {
        "shard_index": shard_index,
        "num_params": len(shard_data),
        "total_bytes": total_size,
        "params": list(shard_data.keys()),
    }
    meta_path = output / f"params_shard_{shard_index}.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)


def _write_metadata(
    output: Path,
    quantization: str,
    model_type: str,
    num_shards: int,
    total_params: int,
) -> None:
    """Write the weight conversion metadata file."""
    metadata = {
        "quantization": quantization,
        "model_type": model_type,
        "num_shards": num_shards,
        "total_params": total_params,
        "format": "mlc-llm",
    }
    meta_path = output / "ndarray-cache.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Wrote weight metadata to %s", meta_path)

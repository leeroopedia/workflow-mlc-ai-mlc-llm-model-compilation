"""Auto-detection of model weight format and files.

Inspects a model directory to determine the weight file format
(PyTorch .bin, SafeTensors .safetensors, or AWQ) and returns
the appropriate paths for loading.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger("mlc_compilation.weights.detector")

# Weight format identifiers
FORMAT_HUGGINGFACE_TORCH = "huggingface-torch"
FORMAT_HUGGINGFACE_SAFETENSOR = "huggingface-safetensor"
FORMAT_AWQ = "awq"

SUPPORTED_FORMATS = [
    FORMAT_HUGGINGFACE_SAFETENSOR,
    FORMAT_HUGGINGFACE_TORCH,
    FORMAT_AWQ,
]


def detect_weight_format(
    weight_path: Path,
    config_json_path: Path,
    weight_format: str = "auto",
) -> Tuple[Path, str]:
    """Detect the weight file format in a model directory.

    Examines the model directory to find weight files and determine
    their format. When format is "auto", tries SafeTensors first,
    then PyTorch .bin files, then AWQ.

    Args:
        weight_path: Path to the directory containing weight files.
        config_json_path: Path to the model's config.json file.
        weight_format: Hint for expected format. Use "auto" for
            automatic detection, or one of: "huggingface-torch",
            "huggingface-safetensor", "awq".

    Returns:
        Tuple of (weight_config_path, detected_format) where
        weight_config_path is the path to the weight index file
        or the directory itself.

    Raises:
        ValueError: If no supported weight format is found.

    Example:
        >>> config_path, fmt = detect_weight_format(
        ...     Path("./Llama-3-8B"),
        ...     Path("./Llama-3-8B/config.json"),
        ... )
        >>> print(fmt)
        huggingface-safetensor
    """
    if weight_format != "auto":
        if weight_format not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported weight format: {weight_format}. "
                f"Supported formats: {SUPPORTED_FORMATS}"
            )
        logger.info("Using specified weight format: %s", weight_format)
        return weight_path, weight_format

    logger.info("Auto-detecting weight format in %s", weight_path)

    # Try SafeTensors first (preferred for speed and safety)
    if _check_safetensor(weight_path):
        logger.info("Detected SafeTensors format")
        index_path = weight_path / "model.safetensors.index.json"
        if index_path.is_file():
            return index_path, FORMAT_HUGGINGFACE_SAFETENSOR
        return weight_path, FORMAT_HUGGINGFACE_SAFETENSOR

    # Try PyTorch .bin format
    if _check_pytorch(weight_path):
        logger.info("Detected PyTorch format")
        index_path = weight_path / "pytorch_model.bin.index.json"
        if index_path.is_file():
            return index_path, FORMAT_HUGGINGFACE_TORCH
        return weight_path, FORMAT_HUGGINGFACE_TORCH

    # Try AWQ format
    if _check_awq(weight_path, config_json_path):
        logger.info("Detected AWQ format")
        return weight_path, FORMAT_AWQ

    raise ValueError(
        f"No supported weight format found in {weight_path}. "
        f"Expected .safetensors, .bin (PyTorch), or AWQ-quantized files. "
        f"Ensure the model directory contains weight files."
    )


def list_weight_files(weight_path: Path, weight_format: str) -> List[Path]:
    """List all weight files in a directory for the given format.

    Args:
        weight_path: Path to the weight directory.
        weight_format: One of the supported format identifiers.

    Returns:
        Sorted list of weight file paths.
    """
    if weight_format == FORMAT_HUGGINGFACE_SAFETENSOR:
        pattern = "*.safetensors"
    elif weight_format == FORMAT_HUGGINGFACE_TORCH:
        pattern = "*.bin"
    elif weight_format == FORMAT_AWQ:
        pattern = "*.safetensors"
    else:
        pattern = "*"

    files = sorted(weight_path.glob(pattern))
    # Exclude index files
    files = [f for f in files if ".index." not in f.name]
    return files


def _check_safetensor(weight_path: Path) -> bool:
    """Check if directory contains SafeTensors weight files."""
    safetensor_files = list(weight_path.glob("*.safetensors"))
    return len(safetensor_files) > 0


def _check_pytorch(weight_path: Path) -> bool:
    """Check if directory contains PyTorch .bin weight files."""
    bin_files = list(weight_path.glob("*.bin"))
    # Filter out non-weight .bin files
    bin_files = [f for f in bin_files if "training_args" not in f.name]
    return len(bin_files) > 0


def _check_awq(weight_path: Path, config_json_path: Path) -> bool:
    """Check if the model uses AWQ quantization based on config."""
    try:
        with open(config_json_path, "r") as f:
            config = json.load(f)
        quantization_config = config.get("quantization_config", {})
        return quantization_config.get("quant_method", "").lower() == "awq"
    except (json.JSONDecodeError, IOError):
        return False

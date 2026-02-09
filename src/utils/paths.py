"""Path utilities for model artifacts and cache management."""

import os
from pathlib import Path
from typing import Optional


def get_cache_dir() -> Path:
    """Return the default MLC LLM cache directory.

    Checks MLC_LLM_HOME environment variable first, then falls back
    to ~/.cache/mlc_llm.

    Returns:
        Path to the cache directory.
    """
    env_home = os.environ.get("MLC_LLM_HOME")
    if env_home:
        return Path(env_home)
    return Path.home() / ".cache" / "mlc_llm"


def resolve_model_path(model: str) -> Path:
    """Resolve a model identifier to a local directory path.

    Supports:
    - Local directory paths (returned as-is if they exist)
    - HuggingFace URL prefixes (HF:// or https://huggingface.co/)

    Args:
        model: Model identifier string (local path or HuggingFace URL).

    Returns:
        Path to the local model directory.

    Raises:
        FileNotFoundError: If the path does not exist and is not a
            recognized remote URL format.
    """
    path = Path(model)
    if path.is_dir():
        return path.resolve()

    if model.startswith("HF://") or model.startswith("https://huggingface.co/"):
        cache_dir = get_cache_dir() / "model_weights"
        repo_name = model.split("/")[-1] if "/" in model else model
        cached_path = cache_dir / repo_name
        if cached_path.is_dir():
            return cached_path
        raise FileNotFoundError(
            f"Model not found in cache: {cached_path}. "
            f"Run the download step first or provide a local path."
        )

    raise FileNotFoundError(
        f"Model path does not exist: {model}. "
        f"Provide a valid local directory or HuggingFace URL (HF://...)."
    )


def ensure_output_dir(output: str) -> Path:
    """Create and return the output directory path.

    Args:
        output: Output directory path string.

    Returns:
        Resolved Path to the output directory.
    """
    output_path = Path(output).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def find_config_json(model_dir: Path) -> Path:
    """Locate config.json within a model directory.

    Args:
        model_dir: Path to the model directory.

    Returns:
        Path to the config.json file.

    Raises:
        FileNotFoundError: If config.json is not found.
    """
    config_path = model_dir / "config.json"
    if config_path.is_file():
        return config_path
    raise FileNotFoundError(
        f"config.json not found in {model_dir}. "
        f"Ensure the model directory contains a valid HuggingFace config."
    )


def get_output_library_suffix(target: str) -> str:
    """Return the appropriate library file suffix for the target platform.

    Args:
        target: Target platform string (cuda, metal, vulkan, etc.).

    Returns:
        File suffix string (e.g., '.so', '.dylib', '.tar').
    """
    suffix_map = {
        "cuda": ".so",
        "rocm": ".so",
        "vulkan": ".so",
        "metal": ".dylib",
        "ios": ".tar",
        "android": ".tar",
        "webgpu": ".wasm",
    }
    return suffix_map.get(target.lower(), ".so")

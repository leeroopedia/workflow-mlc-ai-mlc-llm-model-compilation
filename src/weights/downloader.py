"""Model weight downloading from HuggingFace Hub.

Handles cloning HuggingFace repositories with Git LFS and caching
downloaded weights locally for subsequent compilation steps.
"""

import logging
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from ..utils.paths import get_cache_dir

logger = logging.getLogger("mlc_compilation.weights.downloader")


def download_model_weights(
    model_url: str,
    num_processes: int = 4,
    force_redo: bool = False,
    output_dir: Optional[str] = None,
) -> Path:
    """Download model weights from HuggingFace Hub.

    Clones the HuggingFace repository using Git LFS and caches the
    result locally. If weights are already cached and force_redo is
    False, returns the cached path immediately.

    Args:
        model_url: HuggingFace model URL. Supported formats:
            - HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC
            - https://huggingface.co/meta-llama/Llama-3-8B-Instruct
        num_processes: Number of parallel download processes for Git LFS.
        force_redo: If True, re-download even if cache exists.
        output_dir: Optional custom output directory. If not specified,
            uses the default MLC LLM cache directory.

    Returns:
        Path to the directory containing downloaded model files.

    Raises:
        RuntimeError: If the download fails.
        FileNotFoundError: If Git LFS is not installed.

    Example:
        >>> weights_path = download_model_weights(
        ...     "https://huggingface.co/meta-llama/Llama-3-8B-Instruct"
        ... )
        >>> print(weights_path)
        /home/user/.cache/mlc_llm/model_weights/Llama-3-8B-Instruct
    """
    _check_git_lfs()

    repo_name = _extract_repo_name(model_url)
    cache_dir = Path(output_dir) if output_dir else get_cache_dir() / "model_weights"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_dir = cache_dir / repo_name

    if target_dir.is_dir() and not force_redo:
        if _validate_model_dir(target_dir):
            logger.info("Using cached weights at %s", target_dir)
            return target_dir
        logger.warning("Cached directory exists but is incomplete, re-downloading")
        shutil.rmtree(target_dir)

    if target_dir.is_dir() and force_redo:
        logger.info("Force re-download requested, removing cached weights")
        shutil.rmtree(target_dir)

    clone_url = _normalize_url(model_url)
    logger.info("Downloading model from %s", clone_url)
    logger.info("Target directory: %s", target_dir)

    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "0"

    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", clone_url, str(target_dir)],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Failed to clone repository: {e.stderr}\n"
            f"Ensure the model URL is correct and you have access."
        ) from e

    logger.info("Pulling LFS files with %d processes", num_processes)
    try:
        subprocess.run(
            [
                "git", "-C", str(target_dir),
                "lfs", "pull",
                f"--batch-size={num_processes}",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        logger.warning("Git LFS pull with batch flag failed, retrying: %s", e.stderr)
        subprocess.run(
            ["git", "-C", str(target_dir), "lfs", "pull"],
            check=True,
            capture_output=True,
            text=True,
        )

    if not _validate_model_dir(target_dir):
        raise RuntimeError(
            f"Downloaded model at {target_dir} is missing config.json. "
            f"Ensure the repository contains a valid model configuration."
        )

    logger.info("Download complete: %s", target_dir)
    return target_dir


def _check_git_lfs() -> None:
    """Verify that Git LFS is installed."""
    try:
        subprocess.run(
            ["git", "lfs", "version"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise FileNotFoundError(
            "Git LFS is not installed. Install it with:\n"
            "  Ubuntu/Debian: sudo apt install git-lfs && git lfs install\n"
            "  macOS: brew install git-lfs && git lfs install\n"
            "  Windows: Download from https://git-lfs.github.com/"
        ) from e


def _extract_repo_name(model_url: str) -> str:
    """Extract the repository name from a model URL or path."""
    url = model_url.rstrip("/")
    if url.startswith("HF://"):
        url = url[5:]
    parts = url.split("/")
    return parts[-1] if parts else url


def _normalize_url(model_url: str) -> str:
    """Convert a model URL to a Git clone URL."""
    if model_url.startswith("HF://"):
        parts = model_url[5:].split("/")
        if len(parts) >= 2:
            return f"https://huggingface.co/{parts[0]}/{parts[1]}"
        return f"https://huggingface.co/{model_url[5:]}"
    if model_url.startswith("https://huggingface.co/"):
        return model_url
    return model_url


def _validate_model_dir(path: Path) -> bool:
    """Check that a model directory contains the required config.json."""
    return (path / "config.json").is_file()

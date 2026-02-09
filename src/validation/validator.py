"""Compiled artifact validation.

Verifies that all compilation outputs (model library, quantized weights,
and configuration) are correct, consistent, and functional by performing
a series of integrity checks and optionally running a test inference.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("mlc_compilation.validation.validator")


def validate_artifacts(
    model_dir: Path,
    model_lib: Optional[Path] = None,
    run_inference_test: bool = False,
    test_prompt: str = "Hello, how are you?",
    device: str = "auto",
) -> Dict[str, Any]:
    """Validate compiled model artifacts.

    Performs integrity checks on the output of the compilation pipeline:
    1. Verifies mlc-chat-config.json exists and is valid
    2. Checks that weight shard files are present and non-empty
    3. Validates consistency between config and weight metadata
    4. Optionally loads the model and runs a test inference

    Args:
        model_dir: Path to the directory containing compiled artifacts
            (mlc-chat-config.json, weight shards, etc.).
        model_lib: Path to the compiled model library file (.so/.dylib).
            If not specified, auto-detected from the model directory.
        run_inference_test: Whether to load the model and run a test
            inference (requires mlc-llm to be installed).
        test_prompt: Prompt to use for test inference.
        device: Device for inference test ("auto", "cuda", "metal", etc.).

    Returns:
        Dictionary with validation results:
        - "valid": bool - overall pass/fail
        - "checks": list of individual check results
        - "warnings": list of non-fatal warnings
        - "inference_result": optional test generation output

    Raises:
        FileNotFoundError: If model_dir does not exist.

    Example:
        >>> result = validate_artifacts(Path("./output/Llama-3-8B-q4f16_1"))
        >>> print(result["valid"])
        True
    """
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    logger.info("Validating compiled artifacts in %s", model_dir)

    checks: List[Dict[str, Any]] = []
    warnings: List[str] = []

    # Check 1: mlc-chat-config.json
    config_result = _check_config(model_dir)
    checks.append(config_result)
    if not config_result["passed"]:
        logger.error("FAIL: %s", config_result["message"])
    else:
        logger.info("PASS: %s", config_result["message"])

    # Check 2: Weight files
    weight_result = _check_weights(model_dir)
    checks.append(weight_result)
    if not weight_result["passed"]:
        logger.error("FAIL: %s", weight_result["message"])
    else:
        logger.info("PASS: %s", weight_result["message"])

    # Check 3: Tokenizer files
    tokenizer_result = _check_tokenizer(model_dir)
    checks.append(tokenizer_result)
    if not tokenizer_result["passed"]:
        warnings.append(tokenizer_result["message"])
        logger.warning("WARN: %s", tokenizer_result["message"])
    else:
        logger.info("PASS: %s", tokenizer_result["message"])

    # Check 4: Model library
    lib_result = _check_library(model_dir, model_lib)
    checks.append(lib_result)
    if not lib_result["passed"]:
        if model_lib:
            logger.error("FAIL: %s", lib_result["message"])
        else:
            warnings.append(lib_result["message"])
            logger.warning("WARN: %s", lib_result["message"])
    else:
        logger.info("PASS: %s", lib_result["message"])

    # Check 5: Config-weight consistency
    consistency_result = _check_consistency(model_dir)
    checks.append(consistency_result)
    if not consistency_result["passed"]:
        logger.error("FAIL: %s", consistency_result["message"])
    else:
        logger.info("PASS: %s", consistency_result["message"])

    # Optional: test inference
    inference_result = None
    if run_inference_test:
        inference_result = _run_inference_test(
            model_dir, model_lib, test_prompt, device
        )
        checks.append(inference_result)
        if inference_result["passed"]:
            logger.info("PASS: %s", inference_result["message"])
        else:
            logger.error("FAIL: %s", inference_result["message"])

    all_passed = all(c["passed"] for c in checks if c.get("required", True))
    passed_count = sum(1 for c in checks if c["passed"])

    logger.info(
        "Validation %s: %d/%d checks passed",
        "PASSED" if all_passed else "FAILED",
        passed_count,
        len(checks),
    )
    if warnings:
        logger.info("Warnings: %d", len(warnings))

    return {
        "valid": all_passed,
        "checks": checks,
        "warnings": warnings,
        "inference_result": inference_result,
    }


def _check_config(model_dir: Path) -> Dict[str, Any]:
    """Check that mlc-chat-config.json exists and is valid JSON."""
    config_path = model_dir / "mlc-chat-config.json"
    if not config_path.is_file():
        return {
            "name": "mlc-chat-config.json",
            "passed": False,
            "required": True,
            "message": "mlc-chat-config.json not found in model directory",
        }

    try:
        with open(config_path, "r") as f:
            config = json.load(f)
    except json.JSONDecodeError as e:
        return {
            "name": "mlc-chat-config.json",
            "passed": False,
            "required": True,
            "message": f"mlc-chat-config.json is invalid JSON: {e}",
        }

    required_fields = ["model_type", "quantization"]
    missing = [f for f in required_fields if f not in config]
    if missing:
        return {
            "name": "mlc-chat-config.json",
            "passed": False,
            "required": True,
            "message": f"mlc-chat-config.json missing required fields: {missing}",
        }

    return {
        "name": "mlc-chat-config.json",
        "passed": True,
        "required": True,
        "message": (
            f"mlc-chat-config.json valid "
            f"(model_type={config['model_type']}, "
            f"quantization={config['quantization']})"
        ),
    }


def _check_weights(model_dir: Path) -> Dict[str, Any]:
    """Check that weight shard files exist."""
    shard_files = sorted(model_dir.glob("params_shard_*.bin"))
    meta_files = sorted(model_dir.glob("params_shard_*.json"))

    # Also check for ndarray-cache.json
    cache_meta = model_dir / "ndarray-cache.json"

    if not shard_files and not meta_files:
        return {
            "name": "weight_shards",
            "passed": False,
            "required": True,
            "message": "No weight shard files found (params_shard_*.bin)",
        }

    empty_shards = [f for f in shard_files if f.stat().st_size == 0]
    if empty_shards:
        return {
            "name": "weight_shards",
            "passed": False,
            "required": True,
            "message": f"Empty weight shard files: {[f.name for f in empty_shards]}",
        }

    total = len(shard_files) + len(meta_files)
    return {
        "name": "weight_shards",
        "passed": True,
        "required": True,
        "message": f"Found {total} weight shard files",
    }


def _check_tokenizer(model_dir: Path) -> Dict[str, Any]:
    """Check for tokenizer files."""
    tokenizer_files = [
        "tokenizer.model",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    found = [f for f in tokenizer_files if (model_dir / f).is_file()]

    if not found:
        return {
            "name": "tokenizer",
            "passed": False,
            "required": False,
            "message": "No tokenizer files found (expected tokenizer.model or tokenizer.json)",
        }

    return {
        "name": "tokenizer",
        "passed": True,
        "required": False,
        "message": f"Found tokenizer files: {found}",
    }


def _check_library(
    model_dir: Path, model_lib: Optional[Path]
) -> Dict[str, Any]:
    """Check that the compiled model library exists."""
    if model_lib and model_lib.is_file():
        size_mb = model_lib.stat().st_size / (1024 * 1024)
        return {
            "name": "model_library",
            "passed": True,
            "required": True,
            "message": f"Model library found: {model_lib.name} ({size_mb:.1f} MB)",
        }

    # Try to auto-detect library in model directory
    lib_extensions = [".so", ".dylib", ".dll", ".tar", ".wasm"]
    for ext in lib_extensions:
        candidates = list(model_dir.glob(f"*{ext}"))
        if candidates:
            lib = candidates[0]
            size_mb = lib.stat().st_size / (1024 * 1024)
            return {
                "name": "model_library",
                "passed": True,
                "required": False,
                "message": f"Auto-detected library: {lib.name} ({size_mb:.1f} MB)",
            }

    return {
        "name": "model_library",
        "passed": False,
        "required": False,
        "message": "No compiled model library found in model directory",
    }


def _check_consistency(model_dir: Path) -> Dict[str, Any]:
    """Check consistency between config and weight metadata."""
    config_path = model_dir / "mlc-chat-config.json"
    cache_path = model_dir / "ndarray-cache.json"

    if not config_path.is_file():
        return {
            "name": "consistency",
            "passed": False,
            "required": True,
            "message": "Cannot check consistency: mlc-chat-config.json missing",
        }

    if not cache_path.is_file():
        return {
            "name": "consistency",
            "passed": True,
            "required": False,
            "message": "Weight metadata (ndarray-cache.json) not found, skipping consistency check",
        }

    try:
        with open(config_path, "r") as f:
            config = json.load(f)
        with open(cache_path, "r") as f:
            cache_meta = json.load(f)

        config_quant = config.get("quantization", "")
        meta_quant = cache_meta.get("quantization", "")

        if config_quant and meta_quant and config_quant != meta_quant:
            return {
                "name": "consistency",
                "passed": False,
                "required": True,
                "message": (
                    f"Quantization mismatch: config says '{config_quant}', "
                    f"weights say '{meta_quant}'"
                ),
            }
    except (json.JSONDecodeError, KeyError) as e:
        return {
            "name": "consistency",
            "passed": False,
            "required": True,
            "message": f"Error reading metadata: {e}",
        }

    return {
        "name": "consistency",
        "passed": True,
        "required": True,
        "message": "Config and weight metadata are consistent",
    }


def _run_inference_test(
    model_dir: Path,
    model_lib: Optional[Path],
    prompt: str,
    device: str,
) -> Dict[str, Any]:
    """Attempt to load the model and run a test inference.

    Requires mlc-llm to be installed. If not available, returns
    a skipped result.
    """
    try:
        from mlc_llm.serve.engine import MLCEngine  # type: ignore

        engine = MLCEngine(
            model=str(model_dir),
            device=device,
            model_lib=str(model_lib) if model_lib else None,
        )

        response = engine.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=50,
        )

        output_text = response.choices[0].message.content
        engine.terminate()

        return {
            "name": "inference_test",
            "passed": True,
            "required": False,
            "message": f"Inference test passed. Output: {output_text[:100]}...",
            "output": output_text,
        }
    except ImportError:
        return {
            "name": "inference_test",
            "passed": True,
            "required": False,
            "message": "mlc-llm not installed, skipping inference test",
        }
    except Exception as e:
        return {
            "name": "inference_test",
            "passed": False,
            "required": False,
            "message": f"Inference test failed: {e}",
        }

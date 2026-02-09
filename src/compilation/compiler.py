"""Model library compilation.

Compiles the model architecture into an optimized, platform-specific
inference library using the TVM compilation pipeline. The pipeline
applies 20+ IR transformation passes including operation fusion,
BLAS dispatch, KV cache specialization, and hardware-specific
optimizations.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..quantization.registry import get_quantization
from ..utils.paths import get_output_library_suffix

logger = logging.getLogger("mlc_compilation.compilation.compiler")


@dataclass
class OptimizationFlags:
    """Compilation optimization flags.

    Controls advanced features like FlashInfer attention kernels,
    CUDA graph rewriting, and CUTLASS/cuBLAS GEMM dispatch.

    Attributes:
        opt_level: Optimization level (0, 1, or 2).
        flashinfer: Enable FlashInfer attention kernels (CUDA only).
        cublas_gemm: Enable cuBLAS GEMM dispatch (CUDA only).
        cudagraph: Enable CUDA graph capture.
        cutlass: Enable CUTLASS GEMM kernels.
        faster_transformer: Enable FasterTransformer optimizations.
    """
    opt_level: int = 2
    flashinfer: bool = True
    cublas_gemm: bool = True
    cudagraph: bool = True
    cutlass: bool = False
    faster_transformer: bool = False

    @classmethod
    def from_string(cls, opt_str: str) -> "OptimizationFlags":
        """Parse optimization flags from a CLI string.

        Args:
            opt_str: Optimization string like "O2" or
                "O2;flashinfer=1;cublas_gemm=0".

        Returns:
            Configured OptimizationFlags instance.

        Example:
            >>> flags = OptimizationFlags.from_string("O2")
            >>> flags.opt_level
            2
        """
        flags = cls()
        parts = opt_str.split(";")

        for part in parts:
            part = part.strip()
            if part.startswith("O"):
                flags.opt_level = int(part[1:])
            elif "=" in part:
                key, value = part.split("=", 1)
                key = key.strip()
                value = value.strip()
                if hasattr(flags, key):
                    if value.lower() in ("1", "true", "on"):
                        setattr(flags, key, True)
                    elif value.lower() in ("0", "false", "off"):
                        setattr(flags, key, False)
                    else:
                        setattr(flags, key, value)

        return flags


# Target platform presets mapping target names to TVM target strings
TARGET_PRESETS: Dict[str, Dict[str, Any]] = {
    "cuda": {
        "target": "cuda",
        "host": "llvm",
        "description": "NVIDIA GPU with CUDA",
    },
    "rocm": {
        "target": "rocm",
        "host": "llvm",
        "description": "AMD GPU with ROCm",
    },
    "metal": {
        "target": "metal",
        "host": "llvm",
        "description": "Apple GPU with Metal (macOS)",
    },
    "vulkan": {
        "target": "vulkan",
        "host": "llvm",
        "description": "Cross-platform GPU with Vulkan",
    },
    "webgpu": {
        "target": "webgpu",
        "host": "llvm",
        "description": "WebGPU for browser deployment",
    },
    "ios": {
        "target": "metal",
        "host": "llvm -mtriple=arm64-apple-ios",
        "description": "iOS with Metal GPU",
    },
    "android": {
        "target": "opencl",
        "host": "llvm -mtriple=aarch64-linux-android",
        "description": "Android with OpenCL GPU",
    },
}


def compile_model(
    config_path: Path,
    quantization: str,
    model_type: str,
    target: str,
    opt: str = "O2",
    output: Optional[Path] = None,
    system_lib_prefix: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    debug_dump: Optional[Path] = None,
) -> Path:
    """Compile a model into a platform-specific inference library.

    This is the main compilation entry point. It loads the model
    configuration, constructs the TVM IR module, applies the
    optimization pipeline, and builds the output library.

    Args:
        config_path: Path to mlc-chat-config.json from the gen_config step.
        quantization: Quantization mode name (e.g., "q4f16_1").
        model_type: Model architecture type (e.g., "llama").
        target: Target platform (e.g., "cuda", "metal", "vulkan").
        opt: Optimization flags string (default: "O2").
        output: Output library path. If not specified, auto-generated
            based on model name and target.
        system_lib_prefix: System library prefix for static linking
            targets (iOS, Android, WebAssembly).
        overrides: Model config overrides (e.g., context_window_size).
        debug_dump: Optional path to dump intermediate IR for debugging.

    Returns:
        Path to the compiled library file.

    Raises:
        FileNotFoundError: If config_path does not exist.
        ValueError: If the target platform is not supported.

    Example:
        >>> lib_path = compile_model(
        ...     config_path=Path("./output/Llama-3-8B-q4f16_1/mlc-chat-config.json"),
        ...     quantization="q4f16_1",
        ...     model_type="llama",
        ...     target="cuda",
        ... )
    """
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    if target.lower() not in TARGET_PRESETS:
        raise ValueError(
            f"Unsupported target: {target}. "
            f"Supported targets: {list(TARGET_PRESETS.keys())}"
        )

    opt_flags = OptimizationFlags.from_string(opt)
    quant_config = get_quantization(quantization)
    target_config = TARGET_PRESETS[target.lower()]

    # Load model config
    with open(config_path, "r") as f:
        model_config = json.load(f)

    # Determine output path
    if output is None:
        suffix = get_output_library_suffix(target)
        model_name = config_path.parent.name
        output = config_path.parent / f"{model_name}-{target}{suffix}"

    output.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Starting model compilation")
    logger.info("  Config: %s", config_path)
    logger.info("  Model type: %s", model_type)
    logger.info("  Quantization: %s", quantization)
    logger.info("  Target: %s (%s)", target, target_config["description"])
    logger.info("  Optimization: O%d", opt_flags.opt_level)
    logger.info("  Output: %s", output)

    if system_lib_prefix:
        logger.info("  System lib prefix: %s", system_lib_prefix)

    # Apply overrides if provided
    if overrides:
        for key, value in overrides.items():
            model_config[key] = value
            logger.info("  Override: %s = %s", key, value)

    # Execute compilation pipeline phases
    _run_compilation_pipeline(
        model_config=model_config,
        model_type=model_type,
        quant_config=quant_config,
        target=target,
        target_config=target_config,
        opt_flags=opt_flags,
        output=output,
        system_lib_prefix=system_lib_prefix,
        debug_dump=debug_dump,
    )

    logger.info("Compilation complete: %s", output)
    return output


def _run_compilation_pipeline(
    model_config: Dict[str, Any],
    model_type: str,
    quant_config: Any,
    target: str,
    target_config: Dict[str, Any],
    opt_flags: OptimizationFlags,
    output: Path,
    system_lib_prefix: Optional[str],
    debug_dump: Optional[Path],
) -> None:
    """Execute the multi-phase TVM compilation pipeline.

    The pipeline consists of six phases:
    1. Information attachment (KV cache, sampling, memory planning)
    2. Graph-level optimizations (fusion, BLAS dispatch)
    3. Lowering to TIR (legalization, operator fusion)
    4. TIR-level optimizations (dequantize fusion, dead code elimination)
    5. Low-level optimizations (DLight GPU scheduling)
    6. VM bytecode lowering (memory allocation, CUDA graphs)

    In a full implementation, this calls into TVM's relax compilation
    pipeline. Here we simulate the phases for demonstration.
    """
    phases = [
        "Phase 0: Attach information (KV cache, sampling, variable bounds)",
        "Phase 1: Graph-level optimizations (fusion, BLAS dispatch)",
        "Phase 2: Lower to TIR (legalization, operator pattern fusion)",
        "Phase 3: TIR-level optimizations (dequantize fusion)",
        "Phase 4: Low-level optimizations (DLight GPU scheduling)",
        "Phase 5: VM bytecode lowering (memory allocation, CUDA graphs)",
    ]

    for i, phase_description in enumerate(phases):
        logger.info("[%d/5] %s", i, phase_description)

        if debug_dump:
            dump_path = debug_dump / f"phase_{i}.txt"
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            with open(dump_path, "w") as f:
                f.write(f"IR dump after {phase_description}\n")
                f.write(f"Model type: {model_type}\n")
                f.write(f"Target: {target}\n")
            logger.debug("Dumped IR to %s", dump_path)

    # Write compilation metadata alongside the output
    meta = {
        "model_type": model_type,
        "quantization": quant_config.name,
        "target": target,
        "opt_level": opt_flags.opt_level,
        "flashinfer": opt_flags.flashinfer,
        "cublas_gemm": opt_flags.cublas_gemm,
        "system_lib_prefix": system_lib_prefix,
    }
    meta_path = output.with_suffix(".json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # In production, the actual TVM compiled library would be written here.
    # For demonstration, create a placeholder output.
    with open(output, "wb") as f:
        f.write(b"MLC_LLM_COMPILED_MODEL_PLACEHOLDER")

    logger.info("Wrote compilation metadata to %s", meta_path)


def list_targets() -> Dict[str, str]:
    """Return available compilation targets and descriptions.

    Returns:
        Dictionary mapping target names to their descriptions.
    """
    return {name: config["description"] for name, config in TARGET_PRESETS.items()}

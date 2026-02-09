"""Quantization mode registry.

Defines the available quantization modes for MLC LLM model compilation.
Each mode specifies the bit-width, data types, grouping strategy, and
other parameters that control the quality-efficiency trade-off.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger("mlc_compilation.quantization.registry")


@dataclass
class QuantizationConfig:
    """Configuration for a quantization mode.

    Attributes:
        name: Unique quantization mode identifier (e.g., "q4f16_1").
        kind: Quantization algorithm kind.
        quantize_dtype: Data type for quantized weights (e.g., "int4").
        storage_dtype: Storage data type (e.g., "uint32").
        model_dtype: Model computation data type (e.g., "float16").
        group_size: Group size for group quantization (-1 for per-tensor).
        description: Human-readable description of this mode.
        linear_weight_layout: Layout for linear layer weights.
        quantize_embedding: Whether to quantize embedding layers.
        quantize_final_fc: Whether to quantize the final FC layer.
    """
    name: str
    kind: str
    quantize_dtype: str
    storage_dtype: str
    model_dtype: str
    group_size: int = -1
    description: str = ""
    linear_weight_layout: int = 0
    quantize_embedding: bool = True
    quantize_final_fc: bool = True


# The quantization registry maps mode names to their configurations
QUANTIZATION_REGISTRY: Dict[str, QuantizationConfig] = {
    # No quantization modes
    "q0f16": QuantizationConfig(
        name="q0f16",
        kind="no-quant",
        quantize_dtype="no",
        storage_dtype="no",
        model_dtype="float16",
        description="No quantization, float16 precision. Maximum quality, highest memory.",
    ),
    "q0bf16": QuantizationConfig(
        name="q0bf16",
        kind="no-quant",
        quantize_dtype="no",
        storage_dtype="no",
        model_dtype="bfloat16",
        description="No quantization, bfloat16 precision.",
    ),
    "q0f32": QuantizationConfig(
        name="q0f32",
        kind="no-quant",
        quantize_dtype="no",
        storage_dtype="no",
        model_dtype="float32",
        description="No quantization, float32 precision. For debugging or CPU inference.",
    ),

    # Group quantization modes (most commonly used)
    "q3f16_0": QuantizationConfig(
        name="q3f16_0",
        kind="group-quant",
        quantize_dtype="int3",
        storage_dtype="uint32",
        model_dtype="float16",
        group_size=40,
        linear_weight_layout=0,
        description="3-bit group quantization, layout 0. Aggressive compression.",
    ),
    "q3f16_1": QuantizationConfig(
        name="q3f16_1",
        kind="group-quant",
        quantize_dtype="int3",
        storage_dtype="uint32",
        model_dtype="float16",
        group_size=40,
        linear_weight_layout=1,
        description="3-bit group quantization, layout 1. Aggressive compression.",
    ),
    "q4f16_0": QuantizationConfig(
        name="q4f16_0",
        kind="group-quant",
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
        group_size=32,
        linear_weight_layout=0,
        description="4-bit group quantization, layout 0.",
    ),
    "q4f16_1": QuantizationConfig(
        name="q4f16_1",
        kind="group-quant",
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
        group_size=32,
        linear_weight_layout=1,
        description=(
            "4-bit group quantization, layout 1. "
            "Recommended balance of quality and efficiency."
        ),
    ),
    "q4f16_2": QuantizationConfig(
        name="q4f16_2",
        kind="group-quant",
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
        group_size=32,
        linear_weight_layout=2,
        description="4-bit group quantization, layout 2. Alternative memory layout.",
    ),
    "q4bf16_0": QuantizationConfig(
        name="q4bf16_0",
        kind="group-quant",
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="bfloat16",
        group_size=32,
        linear_weight_layout=0,
        description="4-bit group quantization with bfloat16 compute, layout 0.",
    ),
    "q4bf16_1": QuantizationConfig(
        name="q4bf16_1",
        kind="group-quant",
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="bfloat16",
        group_size=32,
        linear_weight_layout=1,
        description="4-bit group quantization with bfloat16 compute, layout 1.",
    ),
    "q4f32_1": QuantizationConfig(
        name="q4f32_1",
        kind="group-quant",
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float32",
        group_size=32,
        linear_weight_layout=1,
        description="4-bit group quantization with float32 compute. For CPU targets.",
    ),

    # AWQ quantization
    "q4f16_autoawq": QuantizationConfig(
        name="q4f16_autoawq",
        kind="awq",
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
        group_size=128,
        description="4-bit AWQ quantization. Requires pre-quantized AWQ weights.",
    ),

    # FasterTransformer quantization
    "q4f16_ft": QuantizationConfig(
        name="q4f16_ft",
        kind="ft-quant",
        quantize_dtype="int4",
        storage_dtype="int8",
        model_dtype="float16",
        group_size=32,
        description="4-bit FasterTransformer quantization. Optimized GEMM kernels.",
    ),

    # Per-tensor FP8 quantization
    "e5m2_e5m2_f16": QuantizationConfig(
        name="e5m2_e5m2_f16",
        kind="per-tensor-quant",
        quantize_dtype="e5m2_float8",
        storage_dtype="e5m2_float8",
        model_dtype="float16",
        description="FP8 E5M2 per-tensor quantization.",
    ),
    "e4m3_e4m3_f16": QuantizationConfig(
        name="e4m3_e4m3_f16",
        kind="per-tensor-quant",
        quantize_dtype="e4m3_float8",
        storage_dtype="e4m3_float8",
        model_dtype="float16",
        description="FP8 E4M3 per-tensor quantization.",
    ),

    # Block-scale FP8 quantization
    "fp8_e4m3fn_bf16_block_scale": QuantizationConfig(
        name="fp8_e4m3fn_bf16_block_scale",
        kind="block-scale-quant",
        quantize_dtype="e4m3_float8",
        storage_dtype="e4m3_float8",
        model_dtype="bfloat16",
        group_size=128,
        description="FP8 E4M3 block-scale quantization with bfloat16 compute.",
    ),
}


def get_quantization(name: str) -> QuantizationConfig:
    """Look up a quantization configuration by name.

    Args:
        name: Quantization mode name (e.g., "q4f16_1").

    Returns:
        QuantizationConfig for the requested mode.

    Raises:
        ValueError: If the quantization mode is not recognized.
    """
    if name not in QUANTIZATION_REGISTRY:
        raise ValueError(
            f"Unknown quantization mode: {name}. "
            f"Available modes: {list(QUANTIZATION_REGISTRY.keys())}"
        )
    return QUANTIZATION_REGISTRY[name]


def list_quantization_modes() -> List[str]:
    """Return a sorted list of available quantization mode names."""
    return sorted(QUANTIZATION_REGISTRY.keys())


def get_recommended_quantization(target: str) -> str:
    """Suggest a default quantization mode for a target platform.

    Args:
        target: Target platform (e.g., "cuda", "metal", "webgpu").

    Returns:
        Recommended quantization mode name.
    """
    recommendations = {
        "cuda": "q4f16_1",
        "rocm": "q4f16_1",
        "metal": "q4f16_1",
        "vulkan": "q4f16_1",
        "webgpu": "q4f32_1",
        "ios": "q4f16_1",
        "android": "q4f16_1",
    }
    return recommendations.get(target.lower(), "q4f16_1")

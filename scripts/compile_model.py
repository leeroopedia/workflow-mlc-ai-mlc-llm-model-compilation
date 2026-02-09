#!/usr/bin/env python3
"""End-to-end MLC LLM model compilation pipeline.

Runs the complete compilation workflow: download weights, generate
configuration, convert/quantize weights, compile model library,
and validate artifacts.

Usage:
    python scripts/compile_model.py --model meta-llama/Llama-3-8B-Instruct \\
        --quantization q4f16_1 --target cuda --output ./dist

    python scripts/compile_model.py --model ./local-model-dir \\
        --quantization q4f16_1 --target metal

    python scripts/compile_model.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.generator import gen_config, list_conversation_templates
from src.config.model_registry import detect_model_type, get_model_info
from src.compilation.compiler import compile_model, list_targets
from src.quantization.converter import convert_weight
from src.quantization.registry import get_quantization, list_quantization_modes
from src.utils.logging import setup_logging
from src.utils.paths import find_config_json, resolve_model_path
from src.validation.validator import validate_artifacts
from src.weights.detector import detect_weight_format
from src.weights.downloader import download_model_weights

logger = logging.getLogger("mlc_compilation")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        help=(
            "Model path or HuggingFace identifier. "
            "Accepts local directory paths or HuggingFace URLs "
            "(e.g., HF://meta-llama/Llama-3-8B-Instruct)."
        ),
    )
    parser.add_argument(
        "--quantization",
        required=True,
        help=(
            f"Quantization mode. Available: {', '.join(list_quantization_modes())}. "
            f"Recommended: q4f16_1 (balanced quality/efficiency)."
        ),
    )
    parser.add_argument(
        "--target",
        required=True,
        help=(
            f"Target platform. Available: {', '.join(list_targets().keys())}."
        ),
    )
    parser.add_argument(
        "--output",
        default="./dist",
        help="Output directory (default: ./dist).",
    )
    parser.add_argument(
        "--model-type",
        default=None,
        help="Model architecture type. Auto-detected if not specified.",
    )
    parser.add_argument(
        "--conv-template",
        default=None,
        help="Conversation template name. Auto-selected if not specified.",
    )
    parser.add_argument(
        "--context-window-size",
        type=int,
        default=None,
        help="Override context window size.",
    )
    parser.add_argument(
        "--tensor-parallel-shards",
        type=int,
        default=None,
        help="Number of tensor parallel shards for multi-GPU.",
    )
    parser.add_argument(
        "--opt",
        default="O2",
        help="Optimization flags (default: O2).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device for weight conversion computation (default: auto).",
    )
    parser.add_argument(
        "--weight-format",
        default="auto",
        choices=["auto", "huggingface-torch", "huggingface-safetensor", "awq"],
        help="Source weight format (default: auto-detect).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip the download step (model must be available locally).",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip the artifact validation step.",
    )
    parser.add_argument(
        "--validate-inference",
        action="store_true",
        help="Run a test inference during validation (requires mlc-llm).",
    )
    parser.add_argument(
        "--debug-dump",
        default=None,
        help="Directory to dump intermediate IR for debugging.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(level=log_level)

    logger.info("=" * 60)
    logger.info("MLC LLM Model Compilation Pipeline")
    logger.info("=" * 60)

    output_base = Path(args.output).resolve()
    output_base.mkdir(parents=True, exist_ok=True)

    # Step 1: Acquire model weights
    logger.info("")
    logger.info("Step 1/5: Acquire model weights")
    logger.info("-" * 40)

    if args.skip_download:
        model_dir = resolve_model_path(args.model)
        logger.info("Using local model directory: %s", model_dir)
    else:
        if Path(args.model).is_dir():
            model_dir = Path(args.model).resolve()
            logger.info("Using local model directory: %s", model_dir)
        else:
            model_dir = download_model_weights(args.model)

    config_json = find_config_json(model_dir)

    # Detect model type
    model_type = args.model_type
    if model_type is None:
        model_type = detect_model_type(config_json)
    logger.info("Model type: %s", model_type)

    # Select conversation template
    conv_template = args.conv_template
    if conv_template is None:
        model_info = get_model_info(model_type)
        conv_template = model_info.default_conv_template
    logger.info("Conversation template: %s", conv_template)

    # Detect weight format
    weight_config_path, weight_format = detect_weight_format(
        model_dir, config_json, args.weight_format
    )
    logger.info("Weight format: %s", weight_format)

    # Determine output subdirectory
    model_name = model_dir.name
    output_dir = output_base / f"{model_name}-{args.quantization}"

    # Step 2: Generate MLC configuration
    logger.info("")
    logger.info("Step 2/5: Generate MLC configuration")
    logger.info("-" * 40)

    mlc_config_path = gen_config(
        config_path=config_json,
        model_type=model_type,
        quantization=args.quantization,
        conv_template=conv_template,
        output=output_dir,
        context_window_size=args.context_window_size,
        tensor_parallel_shards=args.tensor_parallel_shards,
    )

    # Step 3: Convert and quantize weights
    logger.info("")
    logger.info("Step 3/5: Convert and quantize weights")
    logger.info("-" * 40)

    convert_weight(
        config_path=config_json,
        quantization=args.quantization,
        model_type=model_type,
        device=args.device,
        source=model_dir,
        source_format=weight_format,
        output=output_dir,
    )

    # Step 4: Compile model library
    logger.info("")
    logger.info("Step 4/5: Compile model library")
    logger.info("-" * 40)

    debug_dump = Path(args.debug_dump) if args.debug_dump else None

    lib_path = compile_model(
        config_path=mlc_config_path,
        quantization=args.quantization,
        model_type=model_type,
        target=args.target,
        opt=args.opt,
        debug_dump=debug_dump,
    )

    # Step 5: Validate compiled artifacts
    if not args.skip_validation:
        logger.info("")
        logger.info("Step 5/5: Validate compiled artifacts")
        logger.info("-" * 40)

        result = validate_artifacts(
            model_dir=output_dir,
            model_lib=lib_path,
            run_inference_test=args.validate_inference,
        )

        if not result["valid"]:
            logger.error("Validation FAILED. Check the errors above.")
            sys.exit(1)
    else:
        logger.info("")
        logger.info("Step 5/5: Validation skipped")

    logger.info("")
    logger.info("=" * 60)
    logger.info("Compilation complete!")
    logger.info("Output directory: %s", output_dir)
    logger.info("Model library: %s", lib_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

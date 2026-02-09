#!/usr/bin/env python3
"""Convert and quantize model weights to MLC format.

Standalone script for Step 3 of the compilation pipeline. Transforms
HuggingFace weights into MLC's optimized binary format with
quantization applied.

Usage:
    python scripts/convert_weights.py --model ./Llama-3-8B \\
        --quantization q4f16_1 --output ./dist/Llama-3-8B-q4f16_1

    python scripts/convert_weights.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.model_registry import detect_model_type
from src.quantization.converter import convert_weight
from src.quantization.registry import list_quantization_modes
from src.utils.logging import setup_logging
from src.utils.paths import find_config_json
from src.weights.detector import detect_weight_format

logger = logging.getLogger("mlc_compilation")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", required=True, help="Path to model directory."
    )
    parser.add_argument(
        "--quantization", required=True,
        help=f"Quantization mode. Available: {', '.join(list_quantization_modes())}.",
    )
    parser.add_argument(
        "--output", required=True, help="Output directory for converted weights."
    )
    parser.add_argument(
        "--model-type", default=None, help="Model type (auto-detected if omitted)."
    )
    parser.add_argument(
        "--device", default="auto", help="Device for quantization computation."
    )
    parser.add_argument(
        "--source-format", default="auto",
        choices=["auto", "huggingface-torch", "huggingface-safetensor", "awq"],
        help="Source weight format (default: auto-detect).",
    )
    parser.add_argument("--verbose", action="store_true", help="Debug logging.")

    args = parser.parse_args()
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    model_dir = Path(args.model).resolve()
    config_json = find_config_json(model_dir)
    model_type = args.model_type or detect_model_type(config_json)

    _, source_format = detect_weight_format(
        model_dir, config_json, args.source_format
    )

    output = convert_weight(
        config_path=config_json,
        quantization=args.quantization,
        model_type=model_type,
        device=args.device,
        source=model_dir,
        source_format=source_format,
        output=Path(args.output),
    )

    logger.info("Converted weights written to %s", output)


if __name__ == "__main__":
    main()

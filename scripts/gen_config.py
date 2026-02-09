#!/usr/bin/env python3
"""Generate MLC chat configuration for a model.

Standalone script for Step 2 of the compilation pipeline. Creates
mlc-chat-config.json with model metadata, quantization settings,
and tokenizer files.

Usage:
    python scripts/gen_config.py --model ./Llama-3-8B \\
        --quantization q4f16_1 --conv-template llama-3 \\
        --output ./dist/Llama-3-8B-q4f16_1

    python scripts/gen_config.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.generator import gen_config, list_conversation_templates
from src.config.model_registry import detect_model_type, get_model_info
from src.utils.logging import setup_logging
from src.utils.paths import find_config_json

logger = logging.getLogger("mlc_compilation")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", required=True, help="Path to model directory containing config.json."
    )
    parser.add_argument(
        "--quantization", required=True, help="Quantization mode (e.g., q4f16_1)."
    )
    parser.add_argument(
        "--conv-template", default=None, help="Conversation template name."
    )
    parser.add_argument(
        "--output", required=True, help="Output directory for mlc-chat-config.json."
    )
    parser.add_argument(
        "--model-type", default=None, help="Model type (auto-detected if omitted)."
    )
    parser.add_argument(
        "--context-window-size", type=int, default=None, help="Override context window size."
    )
    parser.add_argument(
        "--tensor-parallel-shards", type=int, default=None, help="Tensor parallel shards."
    )
    parser.add_argument(
        "--max-batch-size", type=int, default=80, help="Max batch size (default: 80)."
    )
    parser.add_argument(
        "--list-templates", action="store_true", help="List available conversation templates."
    )
    parser.add_argument("--verbose", action="store_true", help="Debug logging.")

    args = parser.parse_args()
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    if args.list_templates:
        templates = list_conversation_templates()
        print("Available conversation templates:")
        for name, desc in sorted(templates.items()):
            print(f"  {name:25s} {desc}")
        return

    model_dir = Path(args.model).resolve()
    config_json = find_config_json(model_dir)

    model_type = args.model_type or detect_model_type(config_json)
    conv_template = args.conv_template
    if conv_template is None:
        conv_template = get_model_info(model_type).default_conv_template
        logger.info("Auto-selected conversation template: %s", conv_template)

    output_path = gen_config(
        config_path=config_json,
        model_type=model_type,
        quantization=args.quantization,
        conv_template=conv_template,
        output=Path(args.output),
        context_window_size=args.context_window_size,
        tensor_parallel_shards=args.tensor_parallel_shards,
        max_batch_size=args.max_batch_size,
    )

    logger.info("Configuration written to %s", output_path)


if __name__ == "__main__":
    main()

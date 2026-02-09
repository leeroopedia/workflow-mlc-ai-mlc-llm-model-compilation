#!/usr/bin/env python3
"""Validate compiled model artifacts.

Standalone script for Step 5 of the compilation pipeline. Verifies
that the compilation outputs are correct and optionally runs a
test inference.

Usage:
    python scripts/validate.py --model-dir ./dist/Llama-3-8B-q4f16_1

    python scripts/validate.py --model-dir ./dist/Llama-3-8B-q4f16_1 \\
        --model-lib ./dist/Llama-3-8B-q4f16_1/model-cuda.so \\
        --run-inference --device cuda

    python scripts/validate.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logging import setup_logging
from src.validation.validator import validate_artifacts

logger = logging.getLogger("mlc_compilation")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-dir", required=True,
        help="Path to directory containing compiled artifacts.",
    )
    parser.add_argument(
        "--model-lib", default=None,
        help="Path to compiled model library (.so/.dylib).",
    )
    parser.add_argument(
        "--run-inference", action="store_true",
        help="Run a test inference (requires mlc-llm).",
    )
    parser.add_argument(
        "--test-prompt", default="Hello, how are you?",
        help="Prompt for test inference.",
    )
    parser.add_argument(
        "--device", default="auto", help="Device for inference test.",
    )
    parser.add_argument(
        "--json-output", default=None,
        help="Write validation results as JSON to this path.",
    )
    parser.add_argument("--verbose", action="store_true", help="Debug logging.")

    args = parser.parse_args()
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    model_lib = Path(args.model_lib) if args.model_lib else None

    result = validate_artifacts(
        model_dir=Path(args.model_dir),
        model_lib=model_lib,
        run_inference_test=args.run_inference,
        test_prompt=args.test_prompt,
        device=args.device,
    )

    if args.json_output:
        with open(args.json_output, "w") as f:
            json.dump(result, f, indent=2, default=str)
        logger.info("Results written to %s", args.json_output)

    sys.exit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()

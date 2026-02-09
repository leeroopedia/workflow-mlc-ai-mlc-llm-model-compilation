# MLC LLM Model Compilation

> End-to-end pipeline for compiling HuggingFace large language models into optimized, platform-specific inference libraries using MLC-LLM's TVM-based compilation with quantization.

## Overview

### What is this?

This workflow takes a standard HuggingFace language model and transforms it into a compact, highly optimized inference library for a specific hardware platform. The process includes downloading model weights, generating runtime configuration, applying weight quantization to reduce memory usage, and compiling the model architecture through a multi-phase TVM optimization pipeline.

### Why use this?

Running large language models directly from HuggingFace weights is slow and memory-intensive. This compilation pipeline:

- **Reduces memory** by 2-4x through quantization (e.g., 4-bit weights instead of 16-bit)
- **Optimizes compute** with hardware-specific kernel fusion, BLAS dispatch, and attention optimizations
- **Enables deployment** on diverse platforms (NVIDIA GPU, Apple Metal, Vulkan, WebGPU, iOS, Android) from a single source model
- **Produces self-contained artifacts** that can be deployed without the original model framework

### When to use this?

Use this workflow when you need to:

- Prepare a HuggingFace model for production inference on specific hardware
- Reduce model memory footprint through quantization for deployment on constrained devices
- Target a new hardware backend (CUDA, Metal, Vulkan, ROCm, WebGPU)
- Trade off model quality vs. efficiency by changing quantization settings

**Example use cases:**
- Compiling Llama 3 8B with 4-bit quantization for a CUDA server
- Preparing Gemma 2B for on-device inference on iOS via Metal
- Building a quantized Mistral model for WebGPU browser deployment
- Creating tensor-parallel sharded weights for multi-GPU serving

---

## Quick Start

### Prerequisites

- Python 3.10+
- Git LFS (for downloading models from HuggingFace)
- For full compilation: [MLC-LLM](https://llm.mlc.ai/docs/install/mlc_llm.html) with TVM

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mlc-ai-mlc-llm-model-compilation.git
cd workflow-mlc-ai-mlc-llm-model-compilation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Full pipeline: download, configure, quantize, compile, validate
python scripts/compile_model.py \
    --model meta-llama/Llama-3-8B-Instruct \
    --quantization q4f16_1 \
    --target cuda \
    --output ./dist

# From a local model directory
python scripts/compile_model.py \
    --model ./models/Llama-3-8B-Instruct \
    --quantization q4f16_1 \
    --target metal
```

---

## Project Structure

```
workflow-mlc-ai-mlc-llm-model-compilation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default pipeline configuration
├── src/
│   ├── config/
│   │   ├── generator.py          # Step 2: MLC config generation
│   │   └── model_registry.py     # Model architecture registry
│   ├── weights/
│   │   ├── downloader.py         # Step 1: HuggingFace weight download
│   │   └── detector.py           # Weight format auto-detection
│   ├── quantization/
│   │   ├── registry.py           # Quantization mode definitions
│   │   └── converter.py          # Step 3: Weight conversion/quantization
│   ├── compilation/
│   │   └── compiler.py           # Step 4: TVM compilation pipeline
│   ├── validation/
│   │   └── validator.py          # Step 5: Artifact validation
│   └── utils/
│       ├── logging.py            # Logging configuration
│       └── paths.py              # Path resolution utilities
├── scripts/
│   ├── compile_model.py          # Full pipeline entry point
│   ├── gen_config.py             # Standalone config generation
│   ├── convert_weights.py        # Standalone weight conversion
│   └── validate.py               # Standalone artifact validation
└── tests/
    ├── test_registry.py          # Registry unit tests
    └── test_config_generator.py  # Config generation tests
```

**Why this structure?** The workflow is a linear 5-step pipeline, so the source code is organized by pipeline stage (`weights/` -> `config/` -> `quantization/` -> `compilation/` -> `validation/`). Each stage is independently usable via standalone scripts in `scripts/`, while the full pipeline is orchestrated by `compile_model.py`. Shared utilities (logging, path resolution) live in `utils/`.

---

## Configuration

### Configuration File

The `config/default.yaml` file documents all available options with defaults. CLI flags override configuration file values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | HuggingFace model path or URL | (required) |
| `--quantization` | Quantization mode | (required) |
| `--target` | Compilation target platform | (required) |
| `--output` | Output directory | `./dist` |
| `--model-type` | Model architecture | auto-detected |
| `--conv-template` | Conversation template | auto-selected |
| `--context-window-size` | Context window override | model default |
| `--tensor-parallel-shards` | Multi-GPU sharding | 1 (single GPU) |
| `--opt` | Optimization flags | `O2` |

### Supported Quantization Modes

| Mode | Bits | Type | Description |
|------|------|------|-------------|
| `q0f16` | 16 | None | No quantization, float16. Maximum quality. |
| `q0f32` | 32 | None | No quantization, float32. For debugging. |
| `q3f16_1` | 3 | Group | Aggressive compression. Smallest size. |
| `q4f16_1` | 4 | Group | **Recommended.** Good quality/efficiency balance. |
| `q4f32_1` | 4 | Group | 4-bit with float32 compute. For CPU targets. |
| `q4f16_autoawq` | 4 | AWQ | Requires pre-quantized AWQ weights. |
| `q4f16_ft` | 4 | FT | FasterTransformer kernel optimizations. |
| `e4m3_e4m3_f16` | 8 | FP8 | Per-tensor FP8 quantization. |

### Supported Targets

| Target | Platform | Output |
|--------|----------|--------|
| `cuda` | NVIDIA GPU | `.so` |
| `rocm` | AMD GPU | `.so` |
| `metal` | Apple GPU (macOS) | `.dylib` |
| `vulkan` | Cross-platform GPU | `.so` |
| `webgpu` | Browser | `.wasm` |
| `ios` | iOS device | `.tar` |
| `android` | Android device | `.tar` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline consists of five sequential steps. You can run them all at once with `compile_model.py`, or execute each step individually.

#### Step 1: Acquire Model Weights

Download from HuggingFace (happens automatically in the full pipeline):

```bash
# The full pipeline handles this automatically
python scripts/compile_model.py --model meta-llama/Llama-3-8B-Instruct ...

# Or skip download if you have local weights
python scripts/compile_model.py --model ./local-model-dir --skip-download ...
```

#### Step 2: Generate MLC Configuration

```bash
python scripts/gen_config.py \
    --model ./Llama-3-8B-Instruct \
    --quantization q4f16_1 \
    --conv-template llama-3 \
    --output ./dist/Llama-3-8B-q4f16_1

# List available conversation templates
python scripts/gen_config.py --list-templates
```

#### Step 3: Convert and Quantize Weights

```bash
python scripts/convert_weights.py \
    --model ./Llama-3-8B-Instruct \
    --quantization q4f16_1 \
    --output ./dist/Llama-3-8B-q4f16_1
```

#### Step 4: Compile Model Library

This step is handled within the full pipeline (`compile_model.py`), which calls the TVM compilation pipeline internally.

#### Step 5: Validate Artifacts

```bash
python scripts/validate.py \
    --model-dir ./dist/Llama-3-8B-q4f16_1

# With inference test (requires mlc-llm installed)
python scripts/validate.py \
    --model-dir ./dist/Llama-3-8B-q4f16_1 \
    --run-inference --device cuda
```

### Advanced Options

```bash
# Multi-GPU tensor parallel compilation
python scripts/compile_model.py \
    --model ./Llama-3-70B \
    --quantization q4f16_1 \
    --target cuda \
    --tensor-parallel-shards 4

# Custom optimization flags
python scripts/compile_model.py \
    --model ./model \
    --quantization q4f16_1 \
    --target cuda \
    --opt "O2;flashinfer=1;cublas_gemm=1"

# Reduced context window for memory-constrained devices
python scripts/compile_model.py \
    --model ./model \
    --quantization q4f16_1 \
    --target ios \
    --context-window-size 2048

# Debug IR dump
python scripts/compile_model.py \
    --model ./model \
    --quantization q4f16_1 \
    --target cuda \
    --debug-dump ./debug_output \
    --verbose
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all function signatures and docstrings in Google style.

---

## References

- [MLC-LLM Repository](https://github.com/mlc-ai/mlc-llm)
- [MLC-LLM Documentation](https://llm.mlc.ai/docs)
- [Compile Models Guide](https://llm.mlc.ai/docs/compilation/compile_models.html)
- [Convert Weights Guide](https://llm.mlc.ai/docs/compilation/convert_weights.html)
- [Apache TVM](https://tvm.apache.org/)

---

## License

This project is provided for educational and reference purposes. The original MLC-LLM project is licensed under the [Apache License 2.0](https://github.com/mlc-ai/mlc-llm/blob/main/LICENSE).

# RF-DETR-install

Training setup for RF-DETR on chicken detection dataset using COCO format annotations.

## Overview

This repository provides a streamlined setup for training RF-DETR models on a custom chicken detection dataset. The dataset contains 2 classes: `chicken` and `not-chicken`, formatted in COCO annotation format. RF-DETR is a real-time transformer architecture for object detection developed by Roboflow, built on a DINOv2 vision transformer backbone.

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU(s)
- Git submodules initialized

### Setup

1. **Initialize git submodules:**
   ```bash
   git submodule update --init --recursive
   ```

2. **Create virtual environment and install dependencies:**
   ```bash
   uv venv
   uv sync
   ```

3. **Activate virtual environment (optional):**
   ```bash
   source .venv/bin/activate
   ```

### Dataset Structure

The dataset is located in `chicken-detection-labelme-format/coco-format/`:

```
coco-format/
├── train/
│   ├── _annotations.coco.json
│   └── [training images]
├── valid/
│   ├── _annotations.coco.json
│   └── [validation images]
└── test/
    ├── _annotations.coco.json
    └── [test images]
```

**Dataset Configuration:**
- **Training annotations:** `chicken-detection-labelme-format/coco-format/train/_annotations.coco.json`
- **Validation annotations:** `chicken-detection-labelme-format/coco-format/valid/_annotations.coco.json`
- **Number of classes:** 2 (chicken, not-chicken)

## Training

### Train All Variants (Recommended)

Train all four model variants (nano, small, medium, large) sequentially:

```bash
# Using the shell script
./train-rf-detr-all-variants.sh

# Or directly with uv
uv run train-rf-detr-all-variants.py
```

Options:
- `--variants nano small medium large` — Train specific variants only (default: all)
- `--epochs N` — Number of training epochs (default: 100)
- `--batch-size N` — Batch size (default: 4)

### Single Variant Training

Train any of the four model variants:

```bash
# Nano variant
uv run train-rf-detr-nano.py

# Small variant
uv run train-rf-detr-small.py

# Medium variant
uv run train-rf-detr-medium.py

# Large variant
uv run train-rf-detr-large.py
```

### Command-Line Options (single-variant scripts)

| Option | Description | Default |
|--------|-------------|---------|
| `--epochs N` | Number of training epochs | 100 |
| `--batch-size N` | Batch size per GPU | 4 |
| `--grad-accum-steps N` | Gradient accumulation steps | 4 |
| `--lr` | Learning rate | 1e-4 |
| `--resume PATH` | Resume training from checkpoint | None |
| `--output-dir DIR` | Output directory for checkpoints | From configs.py |

### Multi-GPU Training

For multi-GPU training, use `torchrun`:

```bash
# Example: Train Small variant on 4 GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run torchrun \
    --nproc_per_node=4 \
    --master_port=7777 \
    train-rf-detr-small.py \
    --epochs 100
```

### Examples

#### Train All Variants
```bash
./train-rf-detr-all-variants.sh
```

#### Train Specific Variants Only
```bash
uv run train-rf-detr-all-variants.py --variants nano small
```

#### Resume Training
```bash
uv run train-rf-detr-medium.py --resume chicken-detection-models/rf-detr-medium/checkpoint.pth
```

## Inference / Test Detection

Run detection on test images using a trained model:

```bash
# Default: use RF-DETR Small, latest checkpoint
uv run run_test_detection.py

# Specify variant and checkpoint
uv run run_test_detection.py --variant medium --checkpoint chicken-detection-models/rf-detr-medium/checkpoint_best_total.pth

# Adjust confidence threshold
uv run run_test_detection.py --variant small --conf 0.3
```

Results are saved to `chicken-detection-labelme-format/coco-format/test-result/`.

## Configuration

### Global Configuration (`configs.py`)

The `configs.py` file contains global settings used by all training scripts:

- **Dataset paths:** Dataset directory and annotation files
- **Number of classes:** 2 (chicken, not-chicken)
- **RF-DETR variants:** nano, small, medium, large
- **Output directories:** Where checkpoints and logs are saved
- **Default training settings:** epochs, batch_size, grad_accum_steps, lr

### Output Directories

Trained models, logs, and checkpoints are saved to:
- **Nano:** `chicken-detection-models/rf-detr-nano/`
- **Small:** `chicken-detection-models/rf-detr-small/`
- **Medium:** `chicken-detection-models/rf-detr-medium/`
- **Large:** `chicken-detection-models/rf-detr-large/`

Checkpoint files:
- `checkpoint.pth` — Most recent (for resuming)
- `checkpoint_best_total.pth` — Best model for inference
- `checkpoint_best_ema.pth` — Best EMA weights

## Project Structure

```
rf-detr-install/
├── configs.py                    # Global configuration
├── train-rf-detr-all-variants.py # Train all variants
├── train-rf-detr-all-variants.sh # Shell wrapper
├── train-rf-detr-nano.py         # Nano variant
├── train-rf-detr-small.py        # Small variant
├── train-rf-detr-medium.py       # Medium variant
├── train-rf-detr-large.py        # Large variant
├── run_test_detection.py         # Inference on test images
├── rf-detr/                      # RF-DETR submodule (optional reference)
├── chicken-detection-labelme-format/  # Dataset submodule
│   └── coco-format/              # COCO format dataset
│       ├── train/
│       ├── valid/
│       └── test/
└── pyproject.toml                # Python dependencies
```

## Dependencies

Dependencies are managed via `uv` and `pyproject.toml`. Install with:

```bash
uv sync
```

Key dependencies: `rfdetr`, `rfdetr[metrics]` (TensorBoard, W&B, etc.), `supervision`.

## Contributing

This repository uses git submodules. When updating submodules:

```bash
git submodule update --remote
```

**Important:** Do not modify files within submodule directories directly. See `AGENTS.md` for more information.

## References

- [RF-DETR GitHub](https://github.com/roboflow/rf-detr)
- [RF-DETR Documentation](https://rfdetr.roboflow.com)
- [RF-DETR Paper (arXiv)](https://arxiv.org/abs/2511.09554)

## License

RF-DETR is licensed under Apache 2.0. See the [RF-DETR repository](https://github.com/roboflow/rf-detr) for details.

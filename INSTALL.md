# Installation Guide

Complete step-by-step installation guide for RF-DETR training setup on chicken detection dataset.

## Prerequisites

Before starting, ensure you have:

- **Python 3.10+** installed
- **CUDA-capable GPU(s)** with NVIDIA drivers installed
- **Git** installed
- **`uv`** package manager installed ([Installation guide](https://github.com/astral-sh/uv))
- **nvidia-smi** available (for GPU monitoring)

### Verify Prerequisites

```bash
# Check Python version
python3 --version  # Should be 3.10 or higher

# Check CUDA availability
nvidia-smi  # Should show GPU information

# Check uv installation
uv --version
```

## Installation Steps

### Step 1: Clone Repository and Initialize Submodules

```bash
# If cloning the repository for the first time
git clone <repository-url>
cd rf-detr-install

# Initialize git submodules (rf-detr and dataset)
git submodule update --init --recursive
```

**Important:** The repository uses git submodules for:
- `rf-detr/` - RF-DETR reference (optional; training uses the pip package)
- `chicken-detection-labelme-format/` - The dataset

### Step 2: Set Up Python Virtual Environment

```bash
# Create virtual environment using uv
uv venv

# Sync dependencies from pyproject.toml
uv sync
```

This will:
- Create a virtual environment in `.venv/`
- Install `rfdetr`, `rfdetr[metrics]`, `supervision`, and all transitive dependencies (PyTorch, etc.)

### Step 3: Activate Virtual Environment (Optional)

While `uv run` can execute commands directly, you can also activate the environment:

```bash
source .venv/bin/activate
# On Windows: .venv\Scripts\activate
```

### Step 4: Verify Configuration

Verify that all configuration and data files are in place:

```bash
# Check dataset files exist
ls chicken-detection-labelme-format/coco-format/train/_annotations.coco.json
ls chicken-detection-labelme-format/coco-format/valid/_annotations.coco.json

# Check training scripts exist
ls train-rf-detr-*.py
```

### Step 5: Verify Dataset Structure

Ensure your dataset follows this structure:

```
chicken-detection-labelme-format/
└── coco-format/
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

## Testing Installation

### Quick Test

Run a quick test to verify everything is set up correctly:

```bash
# Test import of key modules
uv run python -c "
import torch
import rfdetr
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('rfdetr OK')
"
```

### Test Training Script

Verify the training script can load:

```bash
# This should print configuration (will fail at dataset load if dataset missing)
uv run python train-rf-detr-small.py --epochs 1 2>&1 | head -30
```

## First Training Run

### Free GPU Memory (Optional)

Before training, you may want to free GPU memory:

```bash
# If free_gpu.py exists
uv run python free_gpu.py --kill
```

### Start Training

```bash
# Train Small variant (100 epochs by default)
uv run train-rf-detr-small.py

# Or with custom epochs
uv run train-rf-detr-small.py --epochs 50 --batch-size 8

# Train all variants sequentially
./train-rf-detr-all-variants.sh
```

## Troubleshooting

### Common Issues

#### 1. Git Submodules Not Initialized

**Error:** Dataset or rf-detr directory not found

**Solution:**
```bash
git submodule update --init --recursive
```

#### 2. CUDA Out of Memory (OOM)

**Error:** `torch.OutOfMemoryError: CUDA out of memory`

**Solutions:**
1. Reduce `--batch-size` (e.g., 2 or 1)
2. Increase `--grad-accum-steps` to maintain effective batch size
3. Use a smaller model variant (nano or small)

#### 3. Missing Python Dependencies

**Error:** `ModuleNotFoundError: No module named 'rfdetr'`

**Solution:**
```bash
uv sync
```

#### 4. Dataset Format Error

**Error:** `Could not detect dataset format`

**Solution:** Ensure `train/_annotations.coco.json` exists in the dataset directory. RF-DETR auto-detects COCO format from this structure.

### Getting Help

If you encounter issues not covered here:

1. Check the error message carefully
2. Verify all prerequisites are met
3. Ensure submodules and dependencies are installed
4. Check GPU memory with `nvidia-smi`
5. Review [RF-DETR documentation](https://rfdetr.roboflow.com)

## Dependency Management

### Adding Dependencies

```bash
uv add <package-name>
```

### Updating Dependencies

```bash
uv sync
```

## Installation Checklist

- [ ] Python 3.10+ installed
- [ ] CUDA and GPU drivers installed (`nvidia-smi` works)
- [ ] `uv` package manager installed
- [ ] Repository cloned
- [ ] Git submodules initialized (`chicken-detection-labelme-format/`)
- [ ] Python virtual environment created (`uv venv`)
- [ ] Dependencies installed (`uv sync`)
- [ ] Dataset files present (train/valid annotations)
- [ ] Training scripts present (`train-rf-detr-*.py`)

## Next Steps

1. **Start training:** `uv run train-rf-detr-small.py`
2. **Monitor training:** TensorBoard logs are saved in the output directory
3. **Run inference:** `uv run run_test_detection.py --variant small`

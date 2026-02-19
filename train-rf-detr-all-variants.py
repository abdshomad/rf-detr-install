#!/usr/bin/env python3
"""
Train all RF-DETR variants (nano, small, medium, large) on chicken detection dataset.

Runs training sequentially for each variant.

Usage:
    uv run train-rf-detr-all-variants.py [--variants nano small medium large] [--epochs N]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import torch

import configs

VARIANTS = ["nano", "small", "medium", "large"]
VARIANT_SCRIPTS = {
    "nano": "train-rf-detr-nano.py",
    "small": "train-rf-detr-small.py",
    "medium": "train-rf-detr-medium.py",
    "large": "train-rf-detr-large.py",
}


def main():
    parser = argparse.ArgumentParser(
        description="Train all RF-DETR variants (nano, small, medium, large) on chicken detection dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--epochs", type=int, default=configs.DEFAULT_TRAINING_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=configs.DEFAULT_TRAINING_CONFIG["batch_size"])
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    project_root = configs.PROJECT_ROOT
    num_gpus = torch.cuda.device_count()

    print("\n" + "=" * 60)
    print("RF-DETR All Variants Training")
    print("=" * 60)
    print(f"Variants: {args.variants}")
    print(f"GPUs: {num_gpus} available")
    print(f"Epochs: {args.epochs}, batch_size: {args.batch_size}")
    print("=" * 60 + "\n")

    results = []
    for variant in args.variants:
        script = VARIANT_SCRIPTS[variant]
        script_path = project_root / script
        if not script_path.exists():
            print(f"Error: Script not found: {script_path}")
            results.append((variant, 1))
            continue

        cmd = [sys.executable, str(script_path), "--epochs", str(args.epochs), "--batch-size", str(args.batch_size)]
        if args.resume:
            cmd.extend(["--resume", args.resume])

        print("\n" + "-" * 60)
        print(f"Training RF-DETR {variant.capitalize()}")
        print("-" * 60)
        print(f"Running: {' '.join(cmd)}\n")

        result = subprocess.run(cmd, cwd=str(project_root))
        results.append((variant, result.returncode))

        if result.returncode != 0:
            print(f"\nWarning: RF-DETR {variant.capitalize()} exited with code {result.returncode}")

    print("\n" + "=" * 60)
    print("Training Summary")
    print("=" * 60)
    for variant, code in results:
        status = "OK" if code == 0 else f"FAILED ({code})"
        print(f"  RF-DETR {variant.capitalize()}: {status}")
    print("=" * 60 + "\n")

    exit_code = next((c for _, c in results if c != 0), 0)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

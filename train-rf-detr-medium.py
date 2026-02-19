#!/usr/bin/env python3
"""
Train RF-DETR Medium model on chicken detection dataset.

Usage:
    uv run train-rf-detr-medium.py [--epochs N] [--batch-size N] [--resume PATH] [--output-dir DIR]
"""

import argparse
from pathlib import Path

import configs
from rfdetr import RFDETRMedium


def main():
    parser = argparse.ArgumentParser(
        description="Train RF-DETR Medium on chicken detection dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=configs.DEFAULT_TRAINING_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=configs.DEFAULT_TRAINING_CONFIG["batch_size"])
    parser.add_argument("--grad-accum-steps", type=int, default=configs.DEFAULT_TRAINING_CONFIG["grad_accum_steps"])
    parser.add_argument("--lr", type=float, default=configs.DEFAULT_TRAINING_CONFIG["lr"])
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=configs.DEFAULT_TRAINING_CONFIG["seed"])
    args = parser.parse_args()

    dataset_dir = str(configs.PROJECT_ROOT / configs.DATASET_CONFIG["dataset_dir"])
    output_dir = args.output_dir or str(configs.PROJECT_ROOT / configs.OUTPUT_DIRS["medium"])

    print("\n" + "=" * 60)
    print("RF-DETR Medium Training")
    print("=" * 60)
    print(f"Dataset: {dataset_dir}")
    print(f"Output: {output_dir}")
    print(f"Epochs: {args.epochs}, batch_size: {args.batch_size}, grad_accum: {args.grad_accum_steps}")
    print("=" * 60 + "\n")

    model = RFDETRMedium()
    model.train(
        dataset_dir=dataset_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        output_dir=output_dir,
        device="cuda",
        tensorboard=True,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

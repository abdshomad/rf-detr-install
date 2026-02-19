#!/usr/bin/env python3
"""
Run RF-DETR detection on chicken-detection-labelme-format/coco-format/test images
using a fine-tuned checkpoint and draw results with supervision. Saves to test-result.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import supervision as sv

import configs

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
TEST_IMAGE_DIR = PROJECT_ROOT / "chicken-detection-labelme-format/coco-format/test"
OUTPUT_DIR = PROJECT_ROOT / "chicken-detection-labelme-format/coco-format/test-result"

CLASS_NAMES = configs.DATASET_CONFIG["class_names"]  # ["chicken", "not-chicken"]
CONFIDENCE_THRESHOLD = 0.25
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Variant to RF-DETR class mapping
VARIANT_CLASSES = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}


def get_model_class(variant: str):
    """Import and return the model class for the given variant."""
    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge

    classes = {"nano": RFDETRNano, "small": RFDETRSmall, "medium": RFDETRMedium, "large": RFDETRLarge}
    return classes[variant]


def get_latest_checkpoint(checkpoint_dir: Path) -> Path:
    """Prefer checkpoint_best_total.pth, else checkpoint_best_ema.pth, else newest .pth."""
    for name in ["checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint.pth"]:
        p = checkpoint_dir / name
        if p.exists():
            return p
    pths = list(checkpoint_dir.glob("*.pth"))
    if not pths:
        raise FileNotFoundError(f"No .pth checkpoint found in {checkpoint_dir}")
    return max(pths, key=lambda p: p.stat().st_mtime)


def main():
    parser = argparse.ArgumentParser(
        description="Run RF-DETR on test images, draw with supervision"
    )
    parser.add_argument(
        "--variant",
        type=str,
        choices=list(VARIANT_CLASSES),
        default="small",
        help="Model variant (nano, small, medium, large)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path (default: latest in model output dir)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help="Confidence threshold",
    )
    args = parser.parse_args()

    output_dir = configs.OUTPUT_DIRS[args.variant]
    checkpoint_dir = PROJECT_ROOT / output_dir
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint).resolve()
    else:
        if not checkpoint_dir.exists():
            print(f"Checkpoint dir not found: {checkpoint_dir}")
            print("Train a model first with: uv run train-rf-detr-small.py")
            sys.exit(1)
        checkpoint_path = get_latest_checkpoint(checkpoint_dir)

    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    print(f"Using checkpoint: {checkpoint_path}")

    if not TEST_IMAGE_DIR.exists():
        print(f"Test image dir not found: {TEST_IMAGE_DIR}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_class = get_model_class(args.variant)
    model = model_class(pretrain_weights=str(checkpoint_path))
    print(f"Loaded RF-DETR {args.variant.capitalize()}")

    image_paths = [
        p for p in TEST_IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    image_paths.sort()
    print(f"Found {len(image_paths)} images in {TEST_IMAGE_DIR}")

    color_palette = sv.ColorPalette([
        sv.Color.from_hex("#00FF00"),  # chicken
        sv.Color.from_hex("#0000FF"),  # not-chicken
    ])
    box_annotator = sv.BoxAnnotator(thickness=2, color=color_palette)

    for i, image_path in enumerate(image_paths):
        im_pil = Image.open(image_path).convert("RGB")
        frame = np.array(im_pil)

        detections = model.predict(im_pil, threshold=args.conf)

        if detections.xyxy is not None and len(detections.xyxy) > 0:
            frame = box_annotator.annotate(scene=frame, detections=detections)

        out_path = OUTPUT_DIR / image_path.name
        Image.fromarray(frame).save(out_path)
        if (i + 1) % 50 == 0 or (i + 1) == len(image_paths):
            print(f"  Saved {i + 1}/{len(image_paths)} -> {out_path.name}")

    print(f"Done. Results saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

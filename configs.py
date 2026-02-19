"""
Global configuration settings for RF-DETR training on chicken detection dataset.
"""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.resolve()

# Dataset configuration
DATASET_CONFIG = {
    # Dataset directory (COCO format with train/_annotations.coco.json, valid/, test/)
    "dataset_dir": "chicken-detection-labelme-format/coco-format",
    # Paths (relative to project root)
    "train_ann_file": "chicken-detection-labelme-format/coco-format/train/_annotations.coco.json",
    "val_ann_file": "chicken-detection-labelme-format/coco-format/valid/_annotations.coco.json",
    "train_img_folder": "chicken-detection-labelme-format/coco-format/train",
    "val_img_folder": "chicken-detection-labelme-format/coco-format/valid",
    # Dataset settings
    "num_classes": 2,  # chicken, not-chicken
    "class_names": ["chicken", "not-chicken"],
}

# RF-DETR variant to class name mapping
RFDETR_VARIANTS = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}

# Default training settings
DEFAULT_TRAINING_CONFIG = {
    "epochs": 100,
    "batch_size": 4,
    "grad_accum_steps": 4,
    "lr": 1e-4,
    "seed": 0,
}

# Output directories (relative to project root)
OUTPUT_DIRS = {
    "nano": "chicken-detection-models/rf-detr-nano",
    "small": "chicken-detection-models/rf-detr-small",
    "medium": "chicken-detection-models/rf-detr-medium",
    "large": "chicken-detection-models/rf-detr-large",
}

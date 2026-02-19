#!/bin/bash
nohup uv run train-rf-detr-all-variants.py "$@" > "train-rf-detr-all-variants-$(date +%Y-%m-%d-%H%M%S).log" 2>&1

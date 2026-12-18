#!/usr/bin/env bash

export GSAM=/workspace/Grounded-SAM-2
export RL=/workspace/3D-RL

export FRAMES_ROOT=$RL/data/frames2d
export DATA_ROOT=/workspace/datasets/GFS_PCS/ScanNet200/val

export GSAM_CHECKPOINTS=$GSAM/checkpoints
export GSAM_OUTPUT=$RL/masks_gdino_sam2
export GSAM_LOGS=$RL/logs/grounded_sam2
export PYTHONPATH="$GSAM:${PYTHONPATH:-}"

git config --global --add safe.directory "$GSAM" 2>/dev/null || true

cd "$GSAM"

echo "[grounded-sam2-env] GSAM=$GSAM"
echo "[grounded-sam2-env] FRAMES_ROOT=$FRAMES_ROOT"
echo "[grounded-sam2-env] DATA_ROOT=$DATA_ROOT"
echo "[grounded-sam2-env] CHECKPOINTS=$GSAM_CHECKPOINTS"
echo "[grounded-sam2-env] OUTPUT=$GSAM_OUTPUT"

# Grounded-SAM-2 PyTorch shared libraries
export TORCH_LIB=/opt/conda/lib/python3.10/site-packages/torch/lib
export LD_LIBRARY_PATH="$TORCH_LIB:/usr/local/cuda-12.1/lib64:${LD_LIBRARY_PATH:-}"

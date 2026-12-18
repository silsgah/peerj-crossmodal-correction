#!/usr/bin/env bash

export GFSVL=/workspace/VisualPromptGFSS/GFS-VL
export PLA=$GFSVL/pointcept/models/PLA
export SOFTGROUP=$PLA/pcseg/external_libs/softgroup_ops

_SOFTGROUP_SO=$(find "$SOFTGROUP" \
  -type f \
  -name 'softgroup_ops*.so' \
  -print -quit 2>/dev/null)

if [ -z "$_SOFTGROUP_SO" ]; then
    echo "[gfsvl_env] ERROR: softgroup_ops extension not found"
    return 1 2>/dev/null || exit 1
fi

export SOFTGROUP_LIB=$(dirname "$_SOFTGROUP_SO")

export TORCH_LIB=$(python3.10 - <<'PY'
import torch
from pathlib import Path
print(Path(torch.__file__).resolve().parent / "lib")
PY
)

export LD_LIBRARY_PATH="$TORCH_LIB:${LD_LIBRARY_PATH:-}"

export PYTHONPATH="$GFSVL:$PLA:$SOFTGROUP:$SOFTGROUP_LIB:/workspace/VisualPromptGFSS/rcasa:${PYTHONPATH:-}"

echo "[gfsvl_env] ready"
echo "[gfsvl_env] torch libs     : $TORCH_LIB"
echo "[gfsvl_env] softgroup libs : $SOFTGROUP_LIB"

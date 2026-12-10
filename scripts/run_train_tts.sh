#!/usr/bin/env bash
# Train the DiT flow-matching TTS model (checkpoints every 1000 steps).
set -e
export OMP_NUM_THREADS=8
source /venv/main/bin/activate
cd /workspace/neo-tts

OUT=${OUT:-/workspace/neo-tts/runs/base}
EXTRA=${EXTRA:-}

python scripts/train_tts.py \
  --config configs/jsut.yaml \
  --data data \
  --out "${OUT}" \
  --num_workers 12 \
  --val_every 1000 \
  --save_every 1000 \
  ${EXTRA}

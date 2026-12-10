#!/usr/bin/env bash
# Pre-process JSUT -> phonemes + DAC latents (latents live in /dev/shm, a RAM disk)
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
source /venv/main/bin/activate
cd /workspace/neo-tts

JSUT_ROOT=${JSUT_ROOT:-/workspace/.hf_home/hub/datasets--sin2piusc--jsut_ver1.1/snapshots/5ad298f80dcdea84a39cc157a7053f55920b8df7}
WORKERS=${WORKERS:-64}
AUG_PROB=${AUG_PROB:-0.5}

python -m neotts.data.preprocess \
  --jsut "${JSUT_ROOT}" \
  --out /workspace/neo-tts/data \
  --latents /dev/shm/neotts/latents \
  --workers "${WORKERS}" \
  --aug-prob "${AUG_PROB}"

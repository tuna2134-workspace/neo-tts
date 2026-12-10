#!/usr/bin/env bash
# Launch the Gradio demo on 127.0.0.1:8080 (reachable through
#   ssh -p 36127 root@ssh6.vast.ai -L 8080:localhost:8080 )
set -e
cd "$(dirname "$0")/.."
source /venv/main/bin/activate
exec python app.py --ckpt "${CKPT:-runs/base/final.pt}" --port "${PORT:-8080}" --host 127.0.0.1

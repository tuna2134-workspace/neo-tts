#!/usr/bin/env bash
# Produce all deliverables: metrics, emotion eval, plots, and demo audio.
set -e
source /venv/main/bin/activate
cd /workspace/neo-tts

CKPT=${CKPT:-runs/base/final.pt}
N=${N:-40}

mkdir -p outputs/eval outputs/samples

echo "== objective evaluation (MCD-ish / F0 / duration / CER) =="
python scripts/evaluate.py --ckpt "${CKPT}" --n "${N}" --steps 16 --out outputs/eval

echo "== emotion estimator (hand-written test set + JSUT false positives) =="
python scripts/eval_emotion.py

echo "== training curves =="
python scripts/plot_results.py --log runs/base/train.jsonl --out outputs/eval/training_curves.png

echo "== demo samples =="
python scripts/infer.py --ckpt "${CKPT}" --text "こんにちは、今日はとても良い天気ですね。" \
  --emotion auto --steps 16 --seed 0 --out outputs/samples/demo_greeting.wav
python scripts/infer.py --ckpt "${CKPT}" --text "水をマレーシアから買わなくてはならないのです。" \
  --emotion neutral --steps 16 --seed 0 --out outputs/samples/demo_news.wav
python scripts/infer.py --ckpt "${CKPT}" --text "明日の会議は九時から始まります。" \
  --emotion auto --all_emotions --steps 16 --seed 0 --out outputs/samples/emotion.wav
python scripts/infer.py --ckpt "${CKPT}" --text "えっ、本当にそうなんですか？" \
  --emotion auto --steps 16 --seed 0 --out outputs/samples/demo_question.wav

echo "done: outputs/"

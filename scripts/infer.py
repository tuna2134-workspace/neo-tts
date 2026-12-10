"""Synthesize speech from text with a trained checkpoint.

    python scripts/infer.py --ckpt runs/base/final.pt \
        --text "こんにちは、今日はいい天気ですね。" --emotion auto --out out.wav
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neotts.audio import save_wav  # noqa: E402
from neotts.data.prosody import EMOTIONS  # noqa: E402
from neotts.infer import TTSInference  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/base/final.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--emotion_ckpt", default="runs/emotion/emotion_head.pt")
    ap.add_argument("--text", default="こんにちは、今日はとても良い天気ですね。")
    ap.add_argument("--emotion", default="auto", choices=["auto"] + EMOTIONS)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--dur_scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cfg_scale", type=float, default=1.0)
    ap.add_argument("--out", default="outputs/sample.wav")
    ap.add_argument("--all_emotions", action="store_true", help="render every emotion")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    engine = TTSInference(args.ckpt, data_dir=args.data, emotion_ckpt=args.emotion_ckpt)

    emotions = EMOTIONS if args.all_emotions else [args.emotion]
    for emo in emotions:
        res = engine.synthesize(args.text, emotion=emo, n_steps=args.steps,
                                dur_scale=args.dur_scale, seed=args.seed,
                                cfg_scale=args.cfg_scale)
        suffix = "" if len(emotions) == 1 else f"_{emo}"
        path = os.path.splitext(args.out)[0] + suffix + ".wav"
        save_wav(path, res["wav"], res["sr"])
        print(json.dumps({
            "out": path,
            "text": args.text,
            "emotion": res["emotion"]["label"],
            "probs": {k: round(v, 3) for k, v in res["emotion"]["probs"].items()},
            "duration_sec": round(len(res["wav"]) / res["sr"], 3),
            "phonemes": " ".join(res["phonemes"]),
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()

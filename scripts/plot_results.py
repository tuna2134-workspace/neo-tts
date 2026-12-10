"""Plot training curves and a GT-vs-generated spectrogram comparison."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_log(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    train = [r for r in rows if "cfm" in r]
    val = [r for r in rows if "val_cfm" in r]
    return train, val


def plot_curves(log_path: str, out_png: str) -> None:
    train, val = load_log(log_path)
    steps = [r["step"] for r in train]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    ax = axes[0]
    ax.plot(steps, [r["cfm"] for r in train], label="train CFM", lw=1)
    if val:
        ax.plot([r["step"] for r in val], [r["val_cfm"] for r in val],
                label="val CFM", lw=1.5, color="C1")
    ax.set_xlabel("step"); ax.set_ylabel("flow-matching MSE"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("flow matching loss")

    ax = axes[1]
    ax.plot(steps, [r["dur"] for r in train], label="duration loss", lw=1)
    ax.plot(steps, [r["proj"] for r in train], label="align-proj loss", lw=1)
    ax.set_yscale("log"); ax.set_xlabel("step"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("auxiliary losses")

    ax = axes[2]
    ax.plot(steps, [r["dmax"] for r in train], label="max frames / phoneme", lw=1)
    ax.plot(steps, [r["dsmall"] * 100 for r in train], label="% phonemes <= 1 frame", lw=1)
    ax.set_xlabel("step"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("alignment health")
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    print("saved", out_png)


def plot_comparison(pairs, out_png: str) -> None:
    import librosa
    import soundfile as sf

    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(10, 2.2 * n), squeeze=False)
    for i, (gt_path, gen_path) in enumerate(pairs):
        for j, (path, name) in enumerate([(gt_path, "GT"), (gen_path, "generated")]):
            w, sr = sf.read(path)
            m = librosa.power_to_db(
                librosa.feature.melspectrogram(y=w.astype(np.float32), sr=sr, n_fft=2048,
                                               hop_length=512, n_mels=80, fmin=40, fmax=16000),
                ref=np.max)
            axes[i, j].imshow(m, origin="lower", aspect="auto", vmin=-70, vmax=0)
            axes[i, j].set_title(f"{os.path.basename(path)} [{name}]", fontsize=8)
            axes[i, j].set_ylabel("mel")
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    print("saved", out_png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/workspace/neo-tts/runs/base/train.jsonl")
    ap.add_argument("--out", default="/workspace/neo-tts/outputs/eval/training_curves.png")
    ap.add_argument("--compare", default="", help="comma separated gt:gen pairs")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plot_curves(args.log, args.out)
    if args.compare:
        pairs = [tuple(p.split(":")) for p in args.compare.split(",")]
        plot_comparison(pairs, args.out.replace("training_curves", "mel_compare"))

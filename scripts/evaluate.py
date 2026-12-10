"""Objective evaluation on the held-out JSUT split.

Metrics
-------
* LogMel-L1   : L1 distance between log-mel spectrograms after DTW alignment
                (lower is better) - a proxy for spectral fidelity.
* F0 RMSE     : root mean squared F0 error on the DTW-aligned voiced frames.
* F0 corr     : Pearson correlation of the (time-normalised) F0 contours.
* Dur MAE     : |predicted duration - ground-truth duration| in seconds.
* CER         : character error rate of a pretrained Japanese ASR (Whisper)
                on the generated audio vs. the JSUT transcript (intelligibility).
* codec-oracle: same metrics for GT audio encoded/decoded through DAC
                (upper bound imposed by the codec).
"""
from __future__ import annotations

import argparse
import json
import re
import os
import sys
from typing import Dict, List

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neotts.audio import SAMPLE_RATE, load_wav, save_wav  # noqa: E402
from neotts.data.prosody import EMOTIONS  # noqa: E402
from neotts.infer import TTSInference  # noqa: E402


def extract_f0(wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    import pyworld as pw
    f0, _, _ = pw.wav2world(wav.astype(np.float64), sr, fft_size=2048, frame_period=5.0)
    f0 = f0.copy()
    f0[f0 < 60] = 0.0
    return f0


def logmel(wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    m = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=2048, hop_length=512,
                                       n_mels=80, fmin=40, fmax=16000)
    return librosa.power_to_db(m, ref=np.max)


def spectral_metrics(ref: np.ndarray, hyp: np.ndarray) -> Dict[str, float]:
    n = min(len(ref), len(hyp))
    if n < 2048:
        return {"logmel_l1": float("nan")}
    mr, mh = logmel(ref[:n]), logmel(hyp[:n])
    # DTW on a coarse mel representation
    D, wp = librosa.sequence.dtw(X=mr[:, ::4], Y=mh[:, ::4], subseq=False)
    path = wp[::-1]
    r_idx = np.clip(path[:, 0] * 4, 0, mr.shape[1] - 1)
    h_idx = np.clip(path[:, 1] * 4, 0, mh.shape[1] - 1)
    l1 = float(np.abs(mr[:, r_idx] - mh[:, h_idx]).mean())

    fr, fh = extract_f0(ref[:n]), extract_f0(hyp[:n])
    L = min(len(fr), len(fh))
    fr, fh = fr[:L], fh[:L]
    vr = fr > 0
    vh = fh > 0
    # compare on time-normalised contours (100 anchor points)
    def interp(f, valid):
        idx = np.where(valid)[0]
        if len(idx) < 5:
            return None
        return np.interp(np.linspace(0, 1, 100), idx / max(1, len(f) - 1), f[idx])

    cr, ch = interp(fr, vr), interp(fh, vh)
    if cr is not None and ch is not None:
        err = ch - cr
        f0_rmse = float(np.sqrt(np.mean(err ** 2)))
        f0_corr = float(np.corrcoef(cr, ch)[0, 1]) if np.std(ch) > 1e-6 else float("nan")
    else:
        f0_rmse, f0_corr = float("nan"), float("nan")
    return {"logmel_l1": l1, "f0_rmse": f0_rmse, "f0_corr": f0_corr}


def normalize_ja(text: str) -> str:
    import unicodedata
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"[\s、。！？!?.,・「」『』（）()\[\]…ー〜~\-]", "", t)
    return t


def cer(ref: str, hyp: str) -> float:
    r, h = normalize_ja(ref), normalize_ja(hyp)
    if not r:
        return float("nan")
    n, m = len(r), len(h)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = cur
    return prev[m] / n


def build_asr(model_name: str, device: str):
    from transformers import pipeline
    return pipeline("automatic-speech-recognition", model=model_name, device=0 if device == "cuda" else -1,
                    generate_kwargs={"language": "ja", "task": "transcribe"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/base/final.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--emotion_ckpt", default="runs/emotion/emotion_head.pt")
    ap.add_argument("--asr_model", default="openai/whisper-small")
    ap.add_argument("--no_asr", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    engine = TTSInference(args.ckpt, data_dir=args.data, emotion_ckpt=args.emotion_ckpt)

    items = []
    with open(os.path.join(args.data, "manifest.jsonl"), encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            if it["split"] == "val" and "__" not in it["id"]:
                items.append(it)
    items = items[: args.n]
    print(f"evaluating on {len(items)} utterances", flush=True)

    asr = None if args.no_asr else build_asr(args.asr_model, "cuda")
    print("ASR ready" if asr is not None else "ASR disabled", flush=True)

    rows: List[Dict] = []
    for k, it in enumerate(items):
        text = it["text"]
        out = engine.synthesize(text, emotion="neutral", n_steps=args.steps, seed=0)
        wav = out["wav"]
        save_wav(os.path.join(args.out, f"{it['id']}_gen.wav"), wav)
        # reference audio (raw, silence trimmed) for comparison
        ref = load_wav(os.path.join(args.data, "ref", it["id"] + ".wav")) \
            if os.path.exists(os.path.join(args.data, "ref", it["id"] + ".wav")) else None
        if ref is None:
            continue
        sub = min(len(ref), len(wav))
        met = spectral_metrics(ref, wav)
        gt_dur = len(ref) / SAMPLE_RATE
        met.update(id=it["id"], gt_dur=gt_dur, pred_dur=len(wav) / SAMPLE_RATE,
                   dur_mae=abs(gt_dur - len(wav) / SAMPLE_RATE))
        if asr is not None:
            try:
                hyp = asr({"raw": wav.astype(np.float32), "sampling_rate": SAMPLE_RATE},
                          generate_kwargs={"language": "ja", "task": "transcribe"})["text"]
                met["hyp"] = hyp
                met["cer"] = cer(text, hyp)
            except Exception as e:  # pragma: no cover
                met["cer"] = float("nan")
                print("ASR failed:", e)
        # codec oracle
        z = engine.codec.encode([ref])[0]
        rec = engine.codec.decode([z])[0]
        orc = spectral_metrics(ref, rec)
        met.update(codec_logmel_l1=orc["logmel_l1"], codec_f0_rmse=orc["f0_rmse"])
        # ceiling imposed by the emotion-augmentation channel (WORLD)
        from neotts.data.prosody import modify_prosody
        ref_world = modify_prosody(ref, SAMPLE_RATE, "neutral", np.random.default_rng(0))
        zw = engine.codec.encode([ref_world])[0]
        recw = engine.codec.decode([zw])[0]
        wm = spectral_metrics(ref, recw)
        met.update(world_logmel_l1=wm["logmel_l1"], world_f0_rmse=wm["f0_rmse"])
        rows.append(met)
        if k % 5 == 0:
            print(f"{k}: {met}", flush=True)

    if not rows:
        print("no reference audio found; copy val wavs into data/ref first")
        return

    agg = {}
    for key in ["logmel_l1", "f0_rmse", "f0_corr", "dur_mae", "codec_logmel_l1",
                "codec_f0_rmse", "world_logmel_l1", "world_f0_rmse", "cer"]:
        vals = [r[key] for r in rows if not np.isnan(r[key])]
        agg[key] = float(np.mean(vals)) if vals else float("nan")
    print("SUMMARY", json.dumps(agg, indent=2), flush=True)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"summary": agg, "per_utterance": rows}, f, indent=2, ensure_ascii=False)

    # ---- emotion controllability ------------------------------------- #
    probe = "明日の会議は九時から始まります。"
    emo_rows = {}
    for emo in EMOTIONS:
        out = engine.synthesize(probe, emotion=emo, n_steps=args.steps, seed=0)
        wav = out["wav"]
        f0 = extract_f0(wav)
        v = f0[f0 > 0]
        emo_rows[emo] = {
            "f0_mean": float(v.mean()) if v.size else float("nan"),
            "f0_std": float(v.std()) if v.size else float("nan"),
            "rms": float(np.sqrt(np.mean(wav ** 2))),
            "dur": len(wav) / SAMPLE_RATE,
        }
        save_wav(os.path.join(args.out, f"emotion_{emo}.wav"), wav)
    print("EMOTION", json.dumps(emo_rows, indent=2, ensure_ascii=False))
    with open(os.path.join(args.out, "emotion_control.json"), "w") as f:
        json.dump(emo_rows, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

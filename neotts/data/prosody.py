"""Prosody-based emotion augmentation.

JSUT is a single-speaker *read* corpus without emotion labels, so emotional
prosody is created by controlled signal manipulation (WORLD vocoder):

    f0 shift  *  f0 range scaling  *  energy gain  *  speaking-rate change

Each training utterance is duplicated with probability ``aug_prob`` using a
random non-neutral style.  The resulting pairs teach the flow decoder to map
the emotion embedding onto real acoustic variation instead of relying on text
semantics only.
"""
from __future__ import annotations

from typing import Dict

import librosa
import numpy as np

try:
    import pyworld as pw
except Exception:  # pragma: no cover
    pw = None

EMOTIONS = ["neutral", "happy", "sad", "angry", "surprised"]
EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}

# f0_mean_scale, f0_range_scale, gain, time_rate
STYLES: Dict[str, Dict[str, float]] = {
    "neutral":   dict(f0=1.00, rng=1.00, gain=1.00, rate=1.00),
    "happy":     dict(f0=1.10, rng=1.25, gain=1.10, rate=1.05),
    "sad":       dict(f0=0.92, rng=0.70, gain=0.88, rate=0.95),
    "angry":     dict(f0=1.05, rng=1.35, gain=1.32, rate=1.03),
    "surprised": dict(f0=1.18, rng=1.35, gain=1.12, rate=1.08),
}


def modify_prosody(wav: np.ndarray, sr: int, emotion: str, rng: np.random.Generator) -> np.ndarray:
    if pw is None:
        return wav
    # NOTE: the neutral style also goes through the WORLD round-trip so that
    # "vocoder artefacts" cannot become a cue for the emotion label.
    st = STYLES[emotion]
    f0_k = st["f0"] * float(rng.normal(1.0, 0.015))
    rng_k = st["rng"] * float(rng.normal(1.0, 0.04))
    gain = st["gain"] * float(rng.normal(1.0, 0.03))
    rate = st["rate"] * float(rng.normal(1.0, 0.015))

    y = wav.astype(np.float64)
    if abs(rate - 1.0) > 0.005:
        y = librosa.effects.time_stretch(y.astype(np.float32), rate=rate).astype(np.float64)

    f0, sp, ap = pw.wav2world(y, sr, fft_size=2048, frame_period=5.0)
    voiced = f0 > 0
    if emotion != "neutral" and voiced.any():
        mu = float(np.mean(f0[voiced]))
        f0[voiced] = np.clip(mu * f0_k + (f0[voiced] - mu) * rng_k, 50.0, 700.0)
    out = pw.synthesize(f0, sp, ap, sr, frame_period=5.0)
    out = out[: len(y)] if len(out) >= len(y) else np.pad(out, (0, len(y) - len(out)))
    out = out * gain
    # only attenuate: re-normalising to a fixed peak would cancel the gain
    # difference that carries the emotion cue
    peak = float(np.abs(out).max())
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32)

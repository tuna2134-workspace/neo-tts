"""Japanese phoneme front-end (pyopenjtalk).

The front-end converts raw Japanese text into a phoneme sequence.  The phoneme
inventory is derived from the training corpus and frozen into ``vocab.json``.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Iterable, List

import pyopenjtalk

PAUSE = "pau"
SPECIAL_TOKENS = ["_pad", "_bos", "_eos", "_unk"]

# characters that carry no phonetic information
_STRIP = re.compile(r"[♬♪♫\u200b\u200c\u200d\ufeff]")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _STRIP.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class JapanesePhonemizer:
    """text -> list[str] of pyopenjtalk phonemes (silences are ``pau``)."""

    def __init__(self) -> None:
        # warm up so the first call does not race in workers
        self.phonemes("こんにちは")

    def phonemes(self, text: str) -> List[str]:
        text = normalize_text(text)
        if not text:
            return ["a"]
        try:
            raw = pyopenjtalk.g2p(text, kana=False)
        except Exception:
            return ["a"]
        toks = [t for t in raw.split() if t]
        # drop utterance edges: the audio has been silence-trimmed
        while toks and toks[0] == PAUSE:
            toks.pop(0)
        while toks and toks[-1] == PAUSE:
            toks.pop()
        stripped = re.sub(r"[」』）)\]】》〉”\"']+$", "", text.rstrip())
        if stripped.endswith(("?", "？")):
            toks.append("_q")
        elif stripped.endswith(("!", "！")):
            toks.append("_ex")
        out: List[str] = []
        for t in toks:
            if t == PAUSE and out and out[-1] == PAUSE:
                continue
            out.append(t)
        if not out:
            out = ["a"]
        return out


def build_vocab(sequences: Iterable[Iterable[str]]) -> dict:
    symbols = set()
    for seq in sequences:
        symbols.update(seq)
    symbols.update([PAUSE, "a"])
    ordered = SPECIAL_TOKENS + sorted(symbols)
    return {s: i for i, s in enumerate(ordered)}


def save_vocab(vocab: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_vocab(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def encode_phonemes(tokens: List[str], vocab: dict) -> List[int]:
    unk = vocab["_unk"]
    return [vocab.get(t, unk) for t in tokens]


# --------------------------------------------------------------------------- #
# rule-based duration prior (mora timing) - used to bootstrap the alignment
# --------------------------------------------------------------------------- #
PHONEME_WEIGHT = {
    # vowels (open, long)
    "a": 1.0, "i": 1.0, "u": 1.0, "e": 1.0, "o": 1.0,
    # devoiced vowels
    "A": 0.8, "I": 0.8, "U": 0.8, "E": 0.8, "O": 0.8,
    # moraic nasal / geminate
    "N": 0.9, "cl": 0.9,
    # pauses / punctuation cues
    PAUSE: 2.5,
    "_q": 0.35, "_ex": 0.35,
    # semivowels
    "y": 0.35, "w": 0.45,
    # single consonants
    "k": 0.55, "s": 0.6, "t": 0.55, "n": 0.5, "h": 0.45, "m": 0.5,
    "r": 0.4, "g": 0.55, "z": 0.6, "d": 0.55, "b": 0.55, "p": 0.55,
    "f": 0.55, "v": 0.55,
    # affricates / palatalised
    "ch": 0.7, "sh": 0.7, "ts": 0.7, "j": 0.7,
    "ky": 0.55, "gy": 0.55, "ny": 0.5, "hy": 0.45, "by": 0.55, "py": 0.55,
    "my": 0.5, "ry": 0.45,
}


def phoneme_weights(tokens: List[str]) -> "np.ndarray":
    import numpy as np

    w = np.array([PHONEME_WEIGHT.get(t, 0.6) for t in tokens], dtype=np.float32)
    w = np.maximum(w, 1e-3)
    return w / w.sum()

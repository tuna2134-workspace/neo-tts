"""Emotion lexicon and weak labelling rules (Japanese).

The TTS corpus (JSUT) is not annotated with emotions, so the ModernBERT
emotion estimator is trained with weak supervision:

* a curated cue lexicon (positive / sad / angry / surprise expressions),
* punctuation intensity (``!``, ``?``, ``!?``),
* template-generated balanced sentences (see ``synth.py``).

This is intentionally a *text-side* estimator: it predicts how the sentence
*reads*, and the TTS model uses that distribution (or a user override) to pick
the prosody embedding.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, Tuple

EMOTIONS = ["neutral", "happy", "sad", "angry", "surprised"]
EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}

LEXICON: Dict[str, Tuple[str, ...]] = {
    "happy": (
        "嬉しい", "うれしい", "楽しい", "たのしい", "幸せ", "しあわせ", "最高", "素敵", "好き",
        "大好き", "わくわく", "ワクワク", "やった", "よかった", "良かった", "ありがとう", "感謝",
        "楽しみ", "面白い", "おもしろい", "笑", "ハッピー", "笑顔", "喜び", "満足", "うれし",
        "最高だ", "いえーい", "ヤッター", "成功", "おめでとう",
    ),
    "sad": (
        "悲しい", "かなしい", "寂しい", "さびしい", "つらい", "辛い", "残念", "ざんねん", "泣",
        "涙", "切ない", "せつない", "苦しい", "落ち込", "がっかり", "悲しみ", "失恋", "別れ",
        "亡くな", "いなくな", "さよなら", "寂しさ", "虚しい", "むなしい", "失望",
    ),
    "angry": (
        "怒", "腹立", "はらだた", "ムカ", "むか", "許せない", "ふざけ", "最悪", "ばか", "バカ",
        "うるさい", "うざい", "イライラ", "いらいら", "文句", "抗議", "許すまじ", "けしからん",
        "怒り", "激怒", "不快", "侮辱", "裏切", "責任", "謝れ", "ふんざい",
    ),
    "surprised": (
        "びっくり", "ビックリ", "驚", "おどろ", "まさか", "信じられない", "信じられ", "えっ",
        "ええっ", "うそ", "ウソ", "本当に", "ほんとに", "なんと", "なんてこった", "突然",
        "急に", "想像以上", "予想外", "意外", "衝撃", "唖然", "呆然", "あっと", "わっ",
    ),
}

_SAD_RE = re.compile("|".join(LEXICON["sad"]))
_ANGRY_RE = re.compile("|".join(LEXICON["angry"]))
_HAPPY_RE = re.compile("|".join(LEXICON["happy"]))
_SURP_RE = re.compile("|".join(LEXICON["surprised"]))


def weak_label(text: str) -> Tuple[str, float]:
    """Return (emotion, confidence) from surface cues.  Defaults to neutral."""
    t = unicodedata.normalize("NFKC", text).strip()
    if not t:
        return "neutral", 0.5
    scores = {
        "happy": len(_HAPPY_RE.findall(t)),
        "sad": len(_SAD_RE.findall(t)),
        "angry": len(_ANGRY_RE.findall(t)),
        "surprised": len(_SURP_RE.findall(t)),
    }
    # punctuation intensity
    scores["surprised"] += 1.5 * t.count("!?") + 0.5 * t.count("?")
    scores["happy"] += 0.5 * t.count("!")
    scores["angry"] += 0.8 * t.count("!")
    best = max(scores, key=scores.get)
    if scores[best] <= 0:
        return "neutral", 1.0
    return best, min(1.0, 0.5 + 0.15 * scores[best])

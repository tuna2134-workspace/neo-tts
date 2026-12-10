"""Template-generated, class-balanced Japanese sentences for the emotion head.

JSUT transcripts are nearly all neutral, so a classifier trained on them alone
collapses to ``neutral``.  We therefore synthesise balanced sentences by
combining cue words with a variety of syntactic frames (statement, question,
exclamation, quotative, ...).  This is weak supervision, but it keeps the
estimator responsive to lexical/punctuation cues while the JSUT transcripts
anchor the neutral class in the real domain.
"""
from __future__ import annotations

import random
from typing import Dict, List

CUES: Dict[str, List[str]] = {
    "happy": ["嬉しい", "楽しい", "最高", "幸せ", "好き", "大好き", "わくわくする",
              "やった", "よかった", "ありがとう", "楽しみ", "おもしろい", "素敵",
              "うれしい", "満足している", "笑顔になった"],
    "sad": ["悲しい", "寂しい", "つらい", "残念", "泣きたい", "切ない", "苦しい",
            "がっかりした", "落ち込んでいる", "悲しみ", "虚しい", "別れが悲しい"],
    "angry": ["腹が立つ", "ムカつく", "許せない", "ふざけるな", "最悪", "ばかばかしい",
              "うるさい", "イライラする", "文句を言いたい", "怒っている", "けしからん",
              "裏切られた"],
    "surprised": ["びっくりした", "驚いた", "まさか", "信じられない", "えっ", "うそ",
                  "本当に", "なんと", "突然の知らせ", "予想外", "衝撃的", "唖然とした"],
}

FRAMES: List[str] = [
    "{c}。",
    "{c}！",
    "{c}。本当にそう思う。",
    "今日は{c}。",
    "そんなこと、{c}。",
    "私は{c}。",
    "「{c}」と彼は言った。",
    "えっ、{c}？",
    "{c}なんて、考えられない。",
    "何度も{c}。",
    "{c}と感じている。",
    "本当に{c}ね。",
]

NEUTRAL_TEMPLATES: List[str] = [
    "明日の会議は九時から始まります。",
    "この資料を確認してください。",
    "駅まで歩いて十分ほどかかります。",
    "結果は来週発表される予定です。",
    "彼は東京に住んでいます。",
    "窓を閉めてもらえますか。",
    "会議室は三階にあります。",
    "この商品は千円です。",
]


def build_dataset(per_class: int = 2500, seed: int = 0) -> List[Dict]:
    rng = random.Random(seed)
    out: List[Dict] = []
    for emo, cues in CUES.items():
        seen = set()
        tries = 0
        while len(seen) < per_class and tries < per_class * 40:
            tries += 1
            cue = rng.choice(cues)
            frame = rng.choice(FRAMES)
            s = frame.format(c=cue)
            if s in seen:
                continue
            seen.add(s)
            out.append({"text": s, "emotion": emo})
    # neutral anchors: real JSUT-style declaratives
    for i in range(per_class):
        base = NEUTRAL_TEMPLATES[i % len(NEUTRAL_TEMPLATES)]
        out.append({"text": base, "emotion": "neutral"})
    rng.shuffle(out)
    return out

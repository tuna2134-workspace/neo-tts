"""Honest evaluation of the ModernBERT emotion estimator.

The training labels are weak (cue words + templates), so accuracy on the
synthetic split says little.  Here we use:

1. a small **hand-written** test set (6 sentences per class, different wording
   from the templates) - a sanity check, not a benchmark;
2. **false-positive rate**: 100 real JSUT news-style transcripts, which should
   be overwhelmingly ``neutral``.

Only ~30 hand-written sentences are used, so treat the numbers as indicative.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neotts.emotion.classifier import EmotionTagger  # noqa: E402

HANDHELD = {
    "neutral": [
        "会議は午後三時に開始されます。",
        "この電車は東京駅に停車します。",
        "資料は明日までに提出してください。",
        "彼の部屋は二階の奥にあります。",
        "来週の予定を確認しておきます。",
        "天気予報によると雨が降るそうです。",
    ],
    "happy": [
        "念願の大学に合格できて、本当に嬉しい！",
        "こんなに素敵なプレゼントをもらえて感激です。",
        "みんなで笑い合えて、最高の一日だった。",
        "やった、ついに完成したぞ！",
        "君に会えて本当によかった。",
        "楽しくて時間があっという間に過ぎた。",
    ],
    "sad": [
        "大切な友達が遠くへ引っ越してしまった。",
        "努力したのに結果が出なくて泣きたい。",
        "昨日の失敗を思い出すと胸が痛い。",
        "もう会えないと思うと寂しくてたまらない。",
        "期待していただけに、とても残念だ。",
        "彼の言葉が悲しくて忘れられない。",
    ],
    "angry": [
        "何度言っても直さないなんて許せない。",
        "あの態度は本当に腹が立つ。",
        "裏切られたなんて信じたくない、ふざけるな。",
        "こんなに待たせるなんて非常識だ。",
        "責任から逃げるのはやめてほしい。",
        "イライラして集中できない。",
    ],
    "surprised": [
        "えっ、彼が会社を辞めるの？",
        "まさかこんなところで再会するとは思わなかった。",
        "信じられない、一晩で雪がこんなに積もった。",
        "突然の知らせに言葉を失った。",
        "そんなはずない、もう一度確認してくれ。",
        "予想をはるかに超える結果に驚いた。",
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/emotion/emotion_head.pt")
    ap.add_argument("--manifest", default="data/manifest.jsonl")
    ap.add_argument("--out", default="outputs/eval/emotion_eval.json")
    args = ap.parse_args()

    tagger = EmotionTagger(args.ckpt)

    texts, labels = [], []
    for emo, rows in HANDHELD.items():
        texts += rows
        labels += [emo] * len(rows)
    probs = tagger.predict(texts)
    preds = [tagger.classes[i] for i in probs.argmax(-1).tolist()]

    per_class = {}
    for emo in HANDHELD:
        idx = [i for i, l in enumerate(labels) if l == emo]
        per_class[emo] = round(sum(preds[i] == emo for i in idx) / len(idx), 3)
    acc = round(sum(p == l for p, l in zip(preds, labels)) / len(labels), 3)
    print(f"hand-written accuracy {acc}  per-class {per_class}", flush=True)
    for t, l, p, pr in zip(texts, labels, preds, probs):
        if p != l:
            print(f"  miss: [{l}->{p}] {t}", flush=True)

    # false positives on real neutral transcripts
    jsut = []
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            if it["split"] == "val" and "__" not in it["id"]:
                jsut.append(it["text"])
    jsut = jsut[:100]
    jp = tagger.predict(jsut)
    non_neutral = (jp.argmax(-1) != tagger.classes.index("neutral")).float().mean().item()
    print(f"JSUT neutral transcripts: {len(jsut)}, flagged non-neutral "
          f"{non_neutral * 100:.1f}%", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"handwritten_acc": acc, "per_class": per_class,
                   "jsut_non_neutral_rate": round(non_neutral, 3),
                   "predictions": [{"text": t, "gold": l, "pred": p,
                                    "probs": {c: round(float(x), 3) for c, x in zip(tagger.classes, pr)}}
                                   for t, l, p, pr in zip(texts, labels, preds, probs)]},
                  f, ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()

"""Train the emotion head on top of a *frozen* pretrained ModernBERT.

Pipeline
--------
1. Weak labels: template-generated balanced sentences (lexicon cues) + the real
   JSUT transcripts (mostly neutral, plus lexicon-cued ones).
2. The pretrained encoder is frozen; pooled ``[CLS]``/mean features are
   pre-computed once (fast, 310M encoder stays exactly as released).
3. A small head is trained on the cached features and validated on a held-out
   subset.

Only the head (~200k parameters) is stored, so the checkpoint is a few hundred
kilobytes; the encoder is re-loaded from the Hub at inference time.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neotts.emotion.classifier import DEFAULT_MODEL, EmotionClassifier  # noqa: E402
from neotts.emotion.lexicon import EMOTIONS, EMOTION_TO_ID, weak_label  # noqa: E402
from neotts.emotion.synth import build_dataset  # noqa: E402


@torch.no_grad()
def extract_features(model: EmotionClassifier, tok, texts, device, bs: int = 128,
                     max_length: int = 128) -> torch.Tensor:
    feats = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_length,
                  return_tensors="pt").to(device)
        feats.append(model.encode(enc["input_ids"], enc["attention_mask"]).cpu())
    return torch.cat(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="JSUT manifest.jsonl (real-domain anchors)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max_per_class", type=int, default=2500)
    ap.add_argument("--max_jsut", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = build_dataset(per_class=args.max_per_class, seed=args.seed)
    jsut_rows = []
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            if it["split"] != "train" or "__" in it["id"]:
                continue
            label, _ = weak_label(it["text"])
            jsut_rows.append({"text": it["text"], "emotion": label})
    random.shuffle(jsut_rows)
    rows += jsut_rows[: args.max_jsut]
    print(f"emotion rows: {len(rows)} (jsut {min(len(jsut_rows), args.max_jsut)}/{len(jsut_rows)})",
          flush=True)

    random.shuffle(rows)
    n_val = max(400, len(rows) // 20)
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = EmotionClassifier(args.model).to(device).eval()
    for p in model.encoder.parameters():
        p.requires_grad_(False)

    t0 = time.time()
    x_train = extract_features(model, tok, [r["text"] for r in train_rows], device)
    x_val = extract_features(model, tok, [r["text"] for r in val_rows], device)
    y_train = torch.tensor([EMOTION_TO_ID[r["emotion"]] for r in train_rows])
    y_val = torch.tensor([EMOTION_TO_ID[r["emotion"]] for r in val_rows])
    print(f"features {tuple(x_train.shape)} in {time.time() - t0:.0f}s", flush=True)

    head = model.head
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    n = len(x_train)
    for ep in range(args.epochs):
        head.train()
        perm = torch.randperm(n)
        tot = correct = 0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            logits = head(x_train[idx].to(device))
            loss = F.cross_entropy(logits, y_train[idx].to(device), label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += len(idx)
            correct += int((logits.argmax(-1).cpu() == y_train[idx]).sum())
        sched.step()
        if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            head.eval()
            with torch.no_grad():
                pv = head(x_val.to(device)).argmax(-1).cpu()
            acc = float((pv == y_val).float().mean())
            per_class = {
                c: float((pv[y_val == i] == i).float().mean())
                for i, c in enumerate(EMOTIONS) if (y_val == i).any()
            }
            print(f"epoch {ep + 1:3d} train_acc {correct / tot:.3f} val_acc {acc:.3f} "
                  + " ".join(f"{k}={v:.2f}" for k, v in per_class.items()), flush=True)

    # final validation + confusion
    head.eval()
    with torch.no_grad():
        pv = head(x_val.to(device)).argmax(-1).cpu()
    conf = torch.zeros(len(EMOTIONS), len(EMOTIONS))
    for t, p in zip(y_val.tolist(), pv.tolist()):
        conf[t, p] += 1
    acc = float((pv == y_val).float().mean())
    print("confusion (rows=truth, cols=pred)\n", conf.int().tolist(), flush=True)

    torch.save({"head": head.state_dict(), "model_name": args.model,
                "classes": EMOTIONS, "frozen_encoder": True, "val_acc": acc},
               os.path.join(args.out, "emotion_head.pt"))
    with open(os.path.join(args.out, "emotion_eval.json"), "w") as f:
        json.dump({"val_acc": acc, "confusion": conf.int().tolist(), "classes": EMOTIONS,
                   "n_train": len(train_rows), "n_val": len(val_rows)}, f, indent=2)
    print("saved", os.path.join(args.out, "emotion_head.pt"), flush=True)


if __name__ == "__main__":
    main()

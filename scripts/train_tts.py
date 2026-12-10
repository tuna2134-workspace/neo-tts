"""Train the DiT flow-matching TTS model on JSUT.

Example
-------
python scripts/train_tts.py --config configs/jsut.yaml \
    --data data --out runs/base
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Dict

import torch
import yaml
from torch.utils.data import DataLoader
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # tensorboard is optional
    class SummaryWriter:  # type: ignore
        def __init__(self, *a, **k): pass
        def add_scalar(self, *a, **k): pass
        def flush(self): pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neotts.audio import DACCodec, LatentPCA, SAMPLE_RATE, save_wav  # noqa: E402
from neotts.data.dataset import LatentTTSDataset, collate  # noqa: E402
from neotts.data.prosody import EMOTIONS  # noqa: E402
from neotts.models.tts import NeoTTS  # noqa: E402
from neotts.text import JapanesePhonemizer, encode_phonemes, load_vocab  # noqa: E402
from neotts.utils import EMA, count_parameters, rotate_checkpoints, set_seed, warmup_cosine  # noqa: E402

VAL_TEXTS = [
    "こんにちは、今日はとても良い天気ですね。",
    "東京は日本の首都であり、世界中から多くの観光客が訪れます。",
    "えっ、本当にそうなんですか？",
]


def load_config(path: str) -> Dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def batch_to_device(batch: Dict, device) -> Dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def validate(model: NeoTTS, loader, device, step: int = 10 ** 9) -> float:
    model.eval()
    total, n = 0.0, 0
    for i, batch in enumerate(loader):
        batch = batch_to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.compute_loss(batch, step=step)
        total += float(out["cfm"])
        n += 1
        if i >= 30:
            break
    model.train()
    return total / max(n, 1)


def make_prompt(text: str, vocab: Dict[str, int], phonemizer: JapanesePhonemizer, device):
    toks = phonemizer.phonemes(text)
    ids = encode_phonemes(toks, vocab)
    ph = torch.tensor([ids], dtype=torch.long, device=device)
    return ph, torch.ones_like(ph, dtype=torch.bool), toks


@torch.no_grad()
def save_samples(model: NeoTTS, codec, pca, vocab, phonemizer, device, out_dir: str, step: int,
                 n_steps: int = 10) -> None:
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    for i, text in enumerate(VAL_TEXTS):
        ph, mask, toks = make_prompt(text, vocab, phonemizer, device)
        for emo in ["neutral", "happy", "surprised"]:
            eid = torch.tensor([EMOTIONS.index(emo)], device=device)
            res = model.infer(ph, mask, torch.zeros_like(ph[:, :1]), eid, n_steps=n_steps)
            z = pca.unproject(res["latents"].float())
            wav = codec.decode(z)[0]
            save_wav(os.path.join(out_dir, f"step{step:06d}_t{i}_{emo}.wav"), wav, SAMPLE_RATE)
    model.train()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/jsut.yaml")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/base")
    ap.add_argument("--resume", default="")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--sample_every", type=int, default=2000)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--save_every", type=int, default=1000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_steps:
        cfg["max_steps"] = args.max_steps
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    os.makedirs(args.out, exist_ok=True)
    set_seed(cfg["seed"])
    device = torch.device("cuda")

    vocab = load_vocab(os.path.join(args.data, "vocab.json"))
    cfg["vocab_size"] = len(vocab)
    stats = torch.load(os.path.join(args.data, "latent_stats.pt"), map_location="cpu")

    train_ds = LatentTTSDataset(os.path.join(args.data, "manifest.jsonl"), vocab, "train")
    val_ds = LatentTTSDataset(os.path.join(args.data, "manifest.jsonl"), vocab, "val")
    print(f"train {len(train_ds)} / val {len(val_ds)} samples", flush=True)

    train_dl = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=args.num_workers,
        collate_fn=collate, drop_last=True, pin_memory=True, persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_dl = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=2, collate_fn=collate)

    model = NeoTTS(cfg).to(device)
    model.set_latent_stats(stats["mean"], stats["std"])
    model.train()
    print(f"model params: {count_parameters(model) / 1e6:.1f}M", flush=True)

    ema = EMA(model, decay=cfg.get("ema_decay", 0.9999))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98),
                            weight_decay=cfg.get("weight_decay", 0.01), eps=1e-8)

    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        ema.load_state_dict(ck["ema"])
        start_step = ck["step"] + 1
        print(f"resumed from {args.resume} @ {start_step}", flush=True)

    writer = SummaryWriter(os.path.join(args.out, "tb"))
    codec = DACCodec(device=device)
    pca = LatentPCA(args.data, device=device)
    phonemizer = JapanesePhonemizer()

    # wandb-free training log
    log_path = os.path.join(args.out, "train.jsonl")
    t0 = time.time()
    step = start_step
    running = {"loss": 0.0, "cfm": 0.0, "dur": 0.0, "ctc": 0.0, "dmax": 0.0, "dsmall": 0.0, "ctc_fail": 0.0}
    acc_n = 0
    model.train()
    while step < cfg["max_steps"]:
        for batch in train_dl:
            if step >= cfg["max_steps"]:
                break
            batch = batch_to_device(batch, device)
            lr = warmup_cosine(step, cfg["warmup_steps"], cfg["max_steps"], cfg["lr"])
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.compute_loss(batch, step=step, warmup_steps=cfg["warmup_steps"])
                loss = out["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            opt.step()
            ema.update(model)

            for k in running:
                running[k] += float(out[k])
            acc_n += 1
            step += 1

            if step % 20 == 0:
                msg = {k: v / acc_n for k, v in running.items()}
                msg.update(step=step, lr=lr, grad=float(grad_norm),
                           s_per_step=(time.time() - t0) / max(1, step - start_step))
                print(json.dumps({k: round(v, 5) if isinstance(v, float) else v
                                  for k, v in msg.items()}), flush=True)
                for k, v in msg.items():
                    if isinstance(v, float):
                        writer.add_scalar(f"train/{k}", v, step)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(msg) + "\n")
                running = {k: 0.0 for k in running}
                acc_n = 0

            if step % args.val_every == 0:
                v = validate(model, val_dl, device, step=step)
                writer.add_scalar("val/cfm", v, step)
                print(f"[val] step {step} cfm {v:.5f}", flush=True)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "val_cfm": v}) + "\n")

            if step % args.sample_every == 0:
                eval_model = copy.deepcopy(model)
                ema.copy_to(eval_model)
                save_samples(eval_model, codec, pca, vocab, phonemizer, device,
                             os.path.join(args.out, "samples"), step)
                del eval_model

            if step % args.save_every == 0:
                state = model.state_dict()
                # periodic checkpoint stores the EMA weights (what we listen to)
                ema_state = {k: v.detach().clone() for k, v in state.items()}
                ema.apply_to_state(ema_state)
                torch.save({"model": ema_state, "ema": True, "config": cfg, "step": step,
                            "vocab_size": len(vocab)},
                           os.path.join(args.out, f"step_{step:06d}.pt"))
                # full checkpoint for resuming
                torch.save({"model": state, "optimizer": opt.state_dict(),
                            "ema": ema.state_dict(), "config": cfg, "step": step,
                            "vocab_size": len(vocab)},
                           os.path.join(args.out, "last.pt"))
                rotate_checkpoints(args.out, keep=2)
                print(f"saved checkpoint {step}", flush=True)

    # final EMA weights
    final = copy.deepcopy(model)
    ema.copy_to(final)
    torch.save({"model": final.state_dict(), "config": cfg, "step": step,
                "vocab_size": len(vocab), "ema": True}, os.path.join(args.out, "final.pt"))
    print("training done", flush=True)


if __name__ == "__main__":
    main()

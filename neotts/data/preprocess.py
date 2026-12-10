"""Pre-process JSUT into (phonemes, DAC latent) training pairs.

    wav (48 kHz) -> resample 44.1 kHz -> silence trim -> [emotion prosody aug]
        -> pyopenjtalk phonemes            (one per utterance)
        -> DAC encoder -> quantized continuous latent (T, 1024) fp16

Outputs
-------
``<out>/manifest.jsonl``    one json object per training sample
``<out>/vocab.json``        phoneme inventory
``<out>/latent_stats.pt``   per-dimension mean / std of the latents
``<latents>/<id>.npy``      float16 latents (kept in RAM-disk /dev/shm)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from neotts.audio import DACCodec, SAMPLE_RATE, load_wav  # noqa: E402
from neotts.data.prosody import EMOTIONS, EMOTION_TO_ID, modify_prosody  # noqa: E402
from neotts.text import JapanesePhonemizer, build_vocab, save_vocab  # noqa: E402

_PHONEMIZER = None


def _get_phonemizer() -> JapanesePhonemizer:
    global _PHONEMIZER
    if _PHONEMIZER is None:
        _PHONEMIZER = JapanesePhonemizer()
    return _PHONEMIZER


def _init_worker() -> None:
    """Keep worker thread counts low: 64 processes x 192 OMP threads would
    exceed the container's PID/thread limit."""
    torch.set_num_threads(1)


def worker(task: Dict) -> Dict:
    """Runs in a subprocess: audio loading + augmentation + phonemisation."""
    rng = np.random.default_rng(task["seed"])
    wav = load_wav(task["wav"], sr=SAMPLE_RATE, trim=True, top_db=40.0)
    if len(wav) < int(0.25 * SAMPLE_RATE):
        return {**task, "skip": True}
    if task.get("world", False) or task["emotion"] != "neutral":
        # raw neutral audio is kept untouched (quality), the "twin" neutral and
        # the emotional variants go through the same WORLD channel so that the
        # vocoder cannot act as an emotion cue
        wav = modify_prosody(wav, SAMPLE_RATE, task["emotion"], rng)
    toks = _get_phonemizer().phonemes(task["text"])
    return {
        "id": task["id"],
        "split": task["split"],
        "emotion": task["emotion"],
        "phonemes": toks,
        "text": task["text"],
        "wav": task["wav"],
        "audio": wav,
        "skip": False,
    }


def is_val(item_id: str, val_mod: int = 97) -> bool:
    h = int(hashlib.md5(item_id.encode()).hexdigest(), 16)
    return h % val_mod == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsut", required=True, help="JSUT snapshot root (contains data/metadata.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--latents", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--aug-prob", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.latents, exist_ok=True)
    os.makedirs(os.path.join(args.out, "ref"), exist_ok=True)

    meta_path = os.path.join(args.jsut, "data", "metadata.csv")
    texts: Dict[str, str] = {}
    with open(meta_path, encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) >= 2:
                texts[os.path.basename(parts[0])] = ",".join(parts[1:])

    wavs: List[str] = []
    for root, _, files in os.walk(os.path.join(args.jsut, "data")):
        for fn in files:
            if fn.endswith(".wav"):
                wavs.append(os.path.join(root, fn))
    wavs.sort()
    if args.limit:
        wavs = wavs[: args.limit]
    print(f"found {len(wavs)} wavs, {len(texts)} transcripts", flush=True)

    tasks: List[Dict] = []
    rng = random.Random(args.seed)
    for p in wavs:
        name = os.path.basename(p)
        text = texts.get(name)
        if not text:
            continue
        item_id = os.path.splitext(name)[0]
        split = "val" if is_val(item_id) else "train"
        seed = rng.randrange(2 ** 31)
        tasks.append(dict(id=item_id, wav=p, text=text, split=split,
                          emotion="neutral", seed=seed))
        if split == "train" and rng.random() < args.aug_prob:
            # twin: the same rendition through the WORLD channel, once neutral
            # and once with the emotion prosody.  The vocoder channel therefore
            # appears in *both* classes and cannot become a label cue.
            tasks.append(dict(id=f"{item_id}__wn", wav=p, text=text, split="train",
                              emotion="neutral", world=True, seed=seed + 7))
            for k, emo in enumerate(rng.sample([e for e in EMOTIONS if e != "neutral"], 2)):
                tasks.append(dict(id=f"{item_id}__{emo}", wav=p, text=text, split="train",
                                  emotion=emo, world=True, seed=seed + 1 + k))

    # encode similar lengths together to limit padding
    sizes = {t["id"]: os.path.getsize(t["wav"]) for t in tasks}
    tasks.sort(key=lambda t: sizes[t["id"]])

    codec = DACCodec(device="cuda")
    print("DAC loaded", flush=True)

    n = 0
    t0 = time.time()
    n_frames = 0
    acc_sum = torch.zeros(codec.latent_dim, dtype=torch.float64)
    acc_sq = torch.zeros(codec.latent_dim, dtype=torch.float64)
    manifest_path = os.path.join(args.out, "manifest.jsonl")
    fout = open(manifest_path, "w", encoding="utf-8")

    _get_phonemizer()  # warm the dictionary before forking
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        buf = []
        for res in ex.map(worker, tasks, chunksize=4):
            if res.get("skip"):
                continue
            buf.append(res)
            if len(buf) >= args.batch:
                k, fr = flush(buf, codec, args, fout, acc_sum, acc_sq)
                n += k
                n_frames += fr
                buf = []
                if n % 400 == 0:
                    el = time.time() - t0
                    print(f"{n} samples | {el:.0f}s | {n / max(el, 1e-6):.1f}/s", flush=True)
        if buf:
            k, fr = flush(buf, codec, args, fout, acc_sum, acc_sq)
            n += k
            n_frames += fr
    fout.close()

    # build vocabulary from the manifest (single pass, deterministic)
    seqs = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            seqs.append(json.loads(line)["phonemes"].split())
    vocab = build_vocab(seqs)
    save_vocab(vocab, os.path.join(args.out, "vocab.json"))

    mean = (acc_sum / max(1, n_frames)).float()
    var = (acc_sq / max(1, n_frames)).float() - mean ** 2
    std = var.clamp(min=1e-6).sqrt()
    torch.save({"mean": mean, "std": std, "n_frames": n_frames},
               os.path.join(args.out, "latent_stats.pt"))
    print(f"done: {n} samples, {n_frames} frames, vocab={len(vocab)}, "
          f"{time.time() - t0:.0f}s", flush=True)


def flush(buf, codec, args, fout, acc_sum, acc_sq) -> int:
    wavs = [r["audio"] for r in buf]
    latents = codec.encode(wavs)
    for r, z in zip(buf, latents):
        arr = z.numpy().astype(np.float16)
        path = os.path.join(args.latents, r["id"] + ".npy")
        np.save(path, arr)
        zf = z.double()
        acc_sum += zf.sum(0)
        acc_sq += (zf ** 2).sum(0)
        if r["split"] == "val":
            shutil.copy2(r["wav"], os.path.join(args.out, "ref", r["id"] + ".wav"))
        fout.write(json.dumps({
            "id": r["id"],
            "split": r["split"],
            "emotion": r["emotion"],
            "phonemes": " ".join(r["phonemes"]),
            "text": r["text"],
            "frames": int(z.shape[0]),
            "latent": path,
        }, ensure_ascii=False) + "\n")
    fout.flush()
    return len(buf), int(sum(z.shape[0] for z in latents))


if __name__ == "__main__":
    main()

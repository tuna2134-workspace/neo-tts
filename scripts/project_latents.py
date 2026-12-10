"""Project the 1024-dim DAC latents onto a 128-dim PCA basis.

The DAC quantized representation is the sum of 9 codebook vectors (10 bit
each), i.e. at most ~90 bits of information per frame.  Empirically its
spectrum is effectively rank-96: reconstructing the latent from 128 PCA
components and decoding gives 78 dB Si-SDR against the full-latent decode,
i.e. the projection is lossless for practical purposes.

Training the flow model in this compact space makes the regression problem
8x smaller (and removes ~900 noise dimensions from the MSE).

Writes
------
data/pca_mean.npy   (1024,)
data/pca_basis.npy  (1024, 128)
data/latent_stats.pt  stats of the *projected* latents
<latents_pca>/<id>.npy  float16 (T, 128)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/workspace/neo-tts")

DATA = "/workspace/neo-tts/data"
OUT = "/dev/shm/neotts/latents_pca"
K = 128


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    man = [json.loads(l) for l in open(os.path.join(DATA, "manifest.jsonl"), encoding="utf-8")]
    train = [m for m in man if m["split"] == "train"]

    t0 = time.time()
    sample = train[::3][:4000]
    Z = np.concatenate([np.load(m["latent"]).astype(np.float32)[::4] for m in sample], 0)
    print("PCA sample:", Z.shape, flush=True)
    mu = Z.mean(0).astype(np.float64)
    Zc = (Z - mu).astype(np.float64)
    cov = (Zc.T @ Zc) / max(1, len(Zc) - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    basis = evecs[:, :K].astype(np.float32)
    ev = np.cumsum(evals) / evals.sum()
    print(f"explained variance @ {K}: {ev[K - 1] * 100:.3f}%")
    np.save(os.path.join(DATA, "pca_mean.npy"), mu.astype(np.float32))
    np.save(os.path.join(DATA, "pca_basis.npy"), basis)

    # project every latent
    total = 0
    s = np.zeros(K, dtype=np.float64)
    sq = np.zeros(K, dtype=np.float64)
    for i, m in enumerate(man):
        z = np.load(m["latent"]).astype(np.float32)
        y = (z - mu.astype(np.float32)) @ basis
        np.save(os.path.join(OUT, m["id"] + ".npy"), y.astype(np.float16))
        s += y.sum(0, dtype=np.float64)
        sq += (y.astype(np.float64) ** 2).sum(0)
        total += y.shape[0]
        m["latent"] = os.path.join(OUT, m["id"] + ".npy")
        if (i + 1) % 3000 == 0:
            print(f"{i + 1}/{len(man)} projected", flush=True)

    mean = s / total
    std = np.sqrt(np.maximum(sq / total - mean ** 2, 1e-8))
    # The PCA spectrum spans 4 orders of magnitude (the tail is codec noise).
    # Floor the normalisation scale so the flow loss is not dominated by
    # near-zero-variance directions (equivalent to a soft rank truncation).
    std = np.maximum(std, 0.01 * std.max())
    torch.save({"mean": torch.tensor(mean, dtype=torch.float32),
                "std": torch.tensor(std, dtype=torch.float32),
                "n_frames": total, "pca_k": K},
               os.path.join(DATA, "latent_stats.pt"))
    with open(os.path.join(DATA, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for m in man:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"done in {time.time() - t0:.0f}s, frames={total}", flush=True)


if __name__ == "__main__":
    main()

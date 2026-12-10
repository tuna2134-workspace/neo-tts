"""How many PCA dimensions does the DAC latent really need?

If a k-dim PCA bottleneck keeps the decoded audio close to the full-latent
decode, the flow model can operate in a much smaller space (easier to learn at
this data scale).
"""
import glob
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/workspace/neo-tts")
from neotts.audio import DACCodec, SAMPLE_RATE, load_wav  # noqa: E402

torch.manual_seed(0)
codec = DACCodec(device="cuda")

man = [json.loads(l) for l in open("/workspace/neo-tts/data/manifest.jsonl", encoding="utf-8")]
train = [m for m in man if m["split"] == "train"][:1500]
val = [m for m in man if m["split"] == "val"][:6]

Z = []
for m in train:
    z = np.load(m["latent"]).astype(np.float32)
    Z.append(z[::3])          # subsample frames
Z = np.concatenate(Z, 0)[:40000]
print("frames for PCA:", Z.shape)

mu = Z.mean(0, keepdims=True)
Zc = Z - mu
# economy SVD via covariance
cov = (Zc.T @ Zc) / max(1, len(Zc) - 1)
evals, evecs = np.linalg.eigh(cov.astype(np.float64))
order = np.argsort(evals)[::-1]
evals, evecs = evals[order], evecs[:, order]
explained = np.cumsum(evals) / evals.sum()
for k in [32, 64, 96, 128, 192, 256, 384, 512]:
    print(f"k={k:4d}  explained_var={explained[k - 1] * 100:.2f}%")

# reconstruction quality through the frozen decoder
wavs = [load_wav("/workspace/neo-tts/data/ref/" + m["id"] + ".wav") for m in val]
zs = codec.encode(wavs)
ref = codec.decode(zs)
for k in [64, 128, 192, 256, 384]:
    P = evecs[:, :k]
    rec_lat = []
    for z in zs:
        zn = (z.numpy() - mu[0]) @ P          # (T,k)
        rec = zn @ P.T + mu[0]
        rec_lat.append(torch.from_numpy(rec.astype(np.float32)))
    out = codec.decode(rec_lat)
    sisdr = []
    for a, b in zip(ref, out):
        n = min(len(a), len(b))
        sisdr.append(10 * np.log10((np.sum(a[:n] ** 2) + 1e-9) / (np.sum((a[:n] - b[:n]) ** 2) + 1e-9)))
    print(f"k={k:4d}  decode Si-SDR vs full latent: {np.mean(sisdr):.2f} dB  (per utt {np.round(sisdr,1)})")

np.save("/workspace/neo-tts/data/pca_mean.npy", mu[0])
np.save("/workspace/neo-tts/data/pca_basis.npy", evecs[:, :512].astype(np.float32))

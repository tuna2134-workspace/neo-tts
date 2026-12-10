"""Quick sanity checks for the codec + model plumbing (run on the GPU box)."""
import glob
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/workspace/neo-tts")

from neotts.audio import DACCodec, HOP_LENGTH, LatentPCA, SAMPLE_RATE, load_wav  # noqa: E402
from neotts.mas import mas_durations  # noqa: E402
from neotts.models.tts import NeoTTS  # noqa: E402

wavs = sorted(glob.glob("/workspace/.hf_home/hub/datasets--sin2piusc--jsut_ver1.1/snapshots/*/data/*/*.wav"))
print("n wavs downloaded:", len(wavs))

codec = DACCodec(device="cuda")
print("dac loaded; latent_dim", codec.latent_dim, "hop", codec.hop_length, "params",
      sum(p.numel() for p in codec.model.parameters()) / 1e6, "M")

w = load_wav(wavs[0])
print("wav", w.shape, w.dtype, round(len(w) / SAMPLE_RATE, 2), "s -> expected frames", len(w) / HOP_LENGTH)
t = time.time()
z = codec.encode([w])[0]
print("encode", tuple(z.shape), f"{time.time() - t:.2f}s")
rec = codec.decode([z])[0]
print("decoded", rec.shape, round(len(rec) / SAMPLE_RATE, 2), "s")
n = min(len(w), len(rec))
sisdr = float(10 * np.log10((np.sum(w[:n] ** 2) + 1e-9) / (np.sum((w[:n] - rec[:n]) ** 2) + 1e-9)))
print("Si-SDR (codec round-trip)", round(sisdr, 2), "dB")
pca = LatentPCA("/workspace/neo-tts/data")
z = pca.project(z)
print("pca latent", tuple(z.shape))
print("latent stats", round(float(z.mean()), 3), round(float(z.std()), 3),
      round(float(z.min()), 2), round(float(z.max()), 2))

cfg = dict(vocab_size=60, text_dim=64, text_layers=2, text_heads=4, text_ff=128,
           dit_dim=64, dit_layers=2, dit_heads=4, dit_ff=128, latent_dim=128,
           patch_size=2, dropout=0.0, n_emotions=5, n_speakers=1,
           emotion_dropout=0.0, dur_weight=0.1, proj_weight=0.2)
m = NeoTTS(cfg).cuda()
m.set_latent_stats(torch.zeros(128), torch.ones(128))
B, Tt, Tf = 2, 12, 40
batch = dict(phonemes=torch.randint(1, 50, (B, Tt)).cuda(),
             phoneme_mask=torch.ones(B, Tt, dtype=torch.bool).cuda(),
             latents=z.unsqueeze(0).repeat(B, 1, 1)[:, :Tf].cuda(),
             latent_mask=torch.ones(B, Tf, dtype=torch.bool).cuda(),
             emotion=torch.tensor([0, 3]).cuda(),
             speaker=torch.zeros(B, dtype=torch.long).cuda())
out = m.compute_loss(batch, step=10 ** 9)
print("loss", {k: round(float(v), 4) for k, v in out.items() if v.numel() == 1})
out["loss"].backward()
print("grad ok", float(m.dit.in_proj.weight.grad.abs().sum()) > 0)

d = mas_durations(torch.randn(B, Tt, 64).cuda(), torch.randn(B, Tf, 64).cuda(),
                  batch["phoneme_mask"], batch["latent_mask"])
print("mas durations sum", d.sum(1).tolist(), "first tokens", d[:, :8].tolist())

m.eval()
res = m.infer(batch["phonemes"], batch["phoneme_mask"], torch.zeros(B, dtype=torch.long).cuda(),
              torch.tensor([[1., 0, 0, 0, 0], [0, 0, 1., 0, 0]]).cuda(), n_steps=4)
print("infer", tuple(res["latents"].shape), res["durations"].sum(1).tolist())
print("SMOKE OK")

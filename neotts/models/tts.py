"""Neo-TTS: Matcha-style text encoder + DiT conditional flow matching + DAC latent.

Pipeline
--------
    text --pyopenjtalk--> phonemes --TextEncoder--> h (Tt, 256)
                                   |--> duration head --> durations (frames)
    h --(length regulator)--> h_exp (Tf, 256)          [frame aligned]
    noise (Tf, 1024) --DiT(flow matching | t, style, h_exp)--> z (Tf, 1024)
    z --DAC decoder (frozen)--> 44.1 kHz waveform

Style conditioning is (speaker, emotion).  The emotion embedding is looked up
from a small table; the *predicted* emotion distribution of the ModernBERT
emotion classifier (or an explicit user choice) selects the table entry.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..mas import mas_durations
from .dit import DiT


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #
class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 256, layers: int = 6,
                 heads: int = 4, ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=0.02)
        with torch.no_grad():
            self.emb.weight[0].zero_()
        self.pos = nn.Embedding(4096, dim)
        nn.init.normal_(self.pos.weight, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=ff, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        h = self.emb(x) + self.pos.weight[:T][None, :, :]
        h = self.encoder(h, src_key_padding_mask=~mask)
        return self.norm(h)


class DurationPredictor(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1), nn.SiLU(),
            nn.GroupNorm(8, dim),
            nn.Conv1d(dim, dim, 3, padding=1), nn.SiLU(),
            nn.Conv1d(dim, 1, 1),
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # h (B,T,D) -> log durations (B,T)
        log_d = self.net(h.transpose(1, 2)).squeeze(1)
        return log_d.masked_fill(~mask, 0.0)


def distribute_durations_np(dur, total: int, valid_len: int):
    """Round float durations (frames) to integers that sum exactly to ``total``."""
    import numpy as np

    d = np.maximum(np.floor(dur[:valid_len]).astype(np.int64), 0)
    if total >= valid_len:
        d = np.maximum(d, 1)          # never let a phoneme vanish
        if d.sum() > total:
            d = np.maximum(np.floor(dur[:valid_len]).astype(np.int64), 0)
    diff = int(total) - int(d.sum())
    if diff > 0:
        frac = dur[:valid_len] - np.floor(dur[:valid_len])
        order = np.argsort(-frac)
        k = 0
        while diff > 0:
            j = int(order[k % len(order)])
            d[j] += 1
            diff -= 1
            k += 1
    elif diff < 0:
        while diff < 0 and d.sum() > 0:
            j = int(np.argmax(d))
            d[j] -= 1
            diff += 1
    return d


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class NeoTTS(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        self.cfg = dict(cfg)
        vocab_size = cfg["vocab_size"]
        td = cfg["text_dim"]
        dd = cfg["dit_dim"]
        self.latent_dim = cfg["latent_dim"]
        self.n_emotions = cfg["n_emotions"]
        self.n_speakers = cfg.get("n_speakers", 1)
        self.patch_size = cfg.get("patch_size", 2)

        self.text_encoder = TextEncoder(
            vocab_size, dim=td, layers=cfg["text_layers"], heads=cfg["text_heads"],
            ff=cfg["text_ff"], dropout=cfg["dropout"],
        )
        self.duration_predictor = DurationPredictor(td)
        # projection latent -> text-feature space, used for MAS + bootstrap loss
        self.frame_proj = nn.Sequential(
            nn.LayerNorm(self.latent_dim), nn.Linear(self.latent_dim, td)
        )
        self.spk_emb = nn.Embedding(self.n_speakers, dd)
        self.emo_emb = nn.Embedding(self.n_emotions, dd)
        nn.init.normal_(self.spk_emb.weight, std=0.02)
        nn.init.normal_(self.emo_emb.weight, std=0.02)
        self.style_mlp = nn.Sequential(
            nn.Linear(2 * dd, dd), nn.SiLU(), nn.Linear(dd, dd)
        )
        # emotion/speaker also modulate speaking rate
        self.style_to_text = nn.Linear(dd, td, bias=False)
        nn.init.normal_(self.style_to_text.weight, std=0.01)
        self.dit = DiT(
            latent_dim=self.latent_dim, patch_size=self.patch_size, dim=dd,
            depth=cfg["dit_layers"], heads=cfg["dit_heads"], ff=cfg["dit_ff"],
            ctx_dim=td, cond_dim=dd, dropout=cfg["dropout"],
        )
        self.register_buffer("latent_mean", torch.zeros(self.latent_dim))
        self.register_buffer("latent_std", torch.ones(self.latent_dim))

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def set_latent_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.latent_mean.copy_(mean)
        self.latent_std.copy_(std.clamp(min=1e-4))

    def normalize_latent(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.latent_mean) / self.latent_std

    def denormalize_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.latent_std + self.latent_mean

    def style_vector(self, spk_ids: torch.Tensor, emo_ids: torch.Tensor | torch.Tensor) -> torch.Tensor:
        if emo_ids.dim() == 2:          # soft mixture over emotions
            e = emo_ids @ self.emo_emb.weight
        else:
            e = self.emo_emb(emo_ids)
        s = self.spk_emb(spk_ids)
        return self.style_mlp(torch.cat([s, e], dim=-1))

    def expand_text(self, h: torch.Tensor, durs_int: torch.Tensor) -> torch.Tensor:
        """(B,Tt,D) + (B,Tt) int durations -> (B,Tf,D) padded frame features."""
        B, Tt, D = h.shape
        total = durs_int.sum(1)
        Tf = int(total.max().clamp(min=1))
        end = torch.cumsum(durs_int, dim=1)
        frames = torch.arange(Tf, device=h.device)[None, :].expand(B, -1)
        tok = torch.searchsorted(end, frames, right=True).clamp(max=Tt - 1)
        exp = torch.gather(h, 1, tok[..., None].expand(-1, -1, D))
        mask = frames < total[:, None]
        return exp, mask

    # ------------------------------------------------------------------ #
    # training
    # ------------------------------------------------------------------ #
    def compute_loss(self, batch: Dict, step: int, warmup_steps: int = 2000) -> Dict[str, torch.Tensor]:
        ph = batch["phonemes"]                 # (B,Tt) long
        ph_mask = batch["phoneme_mask"]        # (B,Tt) bool
        lat = batch["latents"]                 # (B,Tf,1024) float32 raw
        lat_mask = batch["latent_mask"]        # (B,Tf) bool
        emo = batch["emotion"]                 # (B,) long
        spk = batch["speaker"]                 # (B,) long

        dur_prior = batch.get("dur_prior")
        if dur_prior is None:      # e.g. ad-hoc batches / smoke tests
            dur_prior = ph_mask.float() / ph_mask.sum(1, keepdim=True).clamp(min=1)

        z0 = self.normalize_latent(lat)
        h = self.text_encoder(ph, ph_mask)
        style = self.style_vector(spk, emo)
        h_dur = h + self.style_to_text(style)[:, None, :]
        log_d = self.duration_predictor(h_dur, ph_mask)

        with torch.no_grad():
            frame_feats = self.frame_proj(lat.detach())
            if step < warmup_steps:
                # mora-timing prior during warm-up (better than uniform)
                flen = lat_mask.sum(1).float()
                d_f = dur_prior * flen[:, None]
                d_f = d_f * ph_mask
            else:
                pw = self.cfg.get("mas_prior_weight", 3.0)
                if step > 0.5 * self.cfg.get("max_steps", 60000):
                    pw *= 0.5
                d_mas = mas_durations(h.detach(), frame_feats, ph_mask, lat_mask,
                                      prior_weight=pw)
                # blend in gradually instead of switching abruptly at warm-up
                alpha = min(1.0, (step - warmup_steps) / 2000.0)
                d_mas = (1 - alpha) * dur_prior * lat_mask.sum(1, keepdim=True).float() + alpha * d_mas
                # degeneracy guard: if MAS puts (almost) every phoneme on one
                # frame the alignment has collapsed -> fall back to the
                # mora-timing prior for this batch
                flen = lat_mask.sum(1).float()
                frac_small = ((d_mas <= 1).float() * ph_mask).sum(1) / ph_mask.sum(1).clamp(min=1)
                dmax = d_mas.max(1).values
                ok = (frac_small < 0.5) & (dmax < 0.25 * flen) & (dmax < 0.5 * flen.max())
                prior = dur_prior * flen[:, None] * ph_mask
                d_f = torch.where(ok[:, None], d_mas, prior)
                d_f = d_f * ph_mask
                d_f = d_f * (flen[:, None] / d_f.sum(1, keepdim=True).clamp(min=1e-6))

        # integer durations that sum exactly to the number of valid frames
        durs_int = torch.zeros_like(ph)
        totals = lat_mask.sum(1).tolist()
        d_np = d_f.float().cpu().numpy()
        for b in range(ph.shape[0]):
            n = int(ph_mask[b].sum())
            durs_int[b, :n] = torch.from_numpy(
                distribute_durations_np(d_np[b], int(totals[b]), n)
            ).to(ph.device)
        durs_int = durs_int * ph_mask

        h_exp, exp_mask = self.expand_text(h, durs_int)

        # ---- duration loss (MAS pseudo labels) -------------------------- #
        tgt = torch.log(durs_int.float().clamp(min=0.5))
        dur_loss = F.mse_loss(log_d[ph_mask], tgt[ph_mask])

        # ---- alignment-projection bootstrap loss ------------------------ #
        # teach frame_proj to map latent frames into the text-feature space
        with torch.no_grad():
            proj_tgt = h_exp.detach()
        proj_pred = self.frame_proj(lat)
        proj_loss = F.mse_loss(proj_pred[lat_mask], proj_tgt[exp_mask])

        # ---- conditional flow matching ---------------------------------- #
        B = z0.shape[0]
        t = torch.rand(B, device=z0.device)
        eps = torch.randn_like(z0)
        x_t = (1 - t[:, None, None]) * z0 + t[:, None, None] * eps
        v_tgt = eps - z0

        if self.training and self.cfg.get("emotion_dropout", 0.1) > 0:
            drop = torch.rand(B, device=z0.device) < self.cfg["emotion_dropout"]
            if drop.any():
                style = torch.where(drop[:, None], torch.zeros_like(style), style)

        v_pred = self.dit(x_t, t, style, h_exp, exp_mask, lat_mask)
        m = lat_mask[..., None]
        cfm_loss = ((v_pred - v_tgt) ** 2 * m).sum() / m.sum().clamp(min=1) / self.latent_dim

        with torch.no_grad():
            dmax = durs_int.float().masked_fill(~ph_mask, 0).max(dim=1).values.mean()
            dzero = (durs_int <= 1).float()[ph_mask].mean()
            bad = 0.0 if step < warmup_steps else float((~ok).float().mean())

        return {
            "loss": cfm_loss + self.cfg["dur_weight"] * dur_loss + self.cfg["proj_weight"] * proj_loss,
            "dmax": dmax.detach(),
            "dsmall": dzero.detach(),
            "mas_bad": torch.tensor(bad, device=lat.device),
            "cfm": cfm_loss.detach(),
            "dur": dur_loss.detach(),
            "proj": proj_loss.detach(),
            "t": t.detach(),
        }

    # ------------------------------------------------------------------ #
    # inference
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def infer(self, phonemes: torch.Tensor, phoneme_mask: torch.Tensor,
              spk_ids: torch.Tensor, emo_cond: torch.Tensor,
              n_steps: int = 16, dur_scale: float = 1.0,
              generator: Optional[torch.Generator] = None,
              cfg_scale: float = 1.0) -> Dict[str, torch.Tensor]:
        """phonemes (B,Tt) ids, emo_cond (B,) ids or (B,E) soft distribution."""
        B = phonemes.shape[0]
        spk_ids = spk_ids.reshape(-1)
        h = self.text_encoder(phonemes, phoneme_mask)
        style = self.style_vector(spk_ids, emo_cond)
        log_d = self.duration_predictor(h + self.style_to_text(style)[:, None, :], phoneme_mask)
        dur = torch.exp(log_d.clamp(-3.0, 5.0)) * phoneme_mask * dur_scale

        durs_int = torch.zeros_like(phonemes)
        d_np = dur.cpu().numpy()
        for b in range(B):
            n = int(phoneme_mask[b].sum())
            total = max(1, int(round(float(d_np[b, :n].sum()))))
            durs_int[b, :n] = torch.from_numpy(
                distribute_durations_np(d_np[b], total, n)
            ).to(phonemes.device)
        durs_int = durs_int * phoneme_mask
        total_frames = durs_int.sum(1)
        Tf = int(total_frames.max().clamp(min=1))

        h_exp, exp_mask = self.expand_text(h, durs_int)
        frame_mask = torch.arange(Tf, device=h.device)[None, :] < total_frames[:, None]

        style_null = torch.zeros_like(style)
        z = torch.randn(B, Tf, self.latent_dim, device=h.device, generator=generator)
        ts = torch.linspace(1.0, 0.0, n_steps + 1, device=h.device)
        for i in range(n_steps):
            t = ts[i].expand(B)
            v = self.dit(z, t, style, h_exp, frame_mask, frame_mask)
            if cfg_scale != 1.0:
                v_u = self.dit(z, t, style_null, h_exp, frame_mask, frame_mask)
                v = v_u + cfg_scale * (v - v_u)
            z = z + (ts[i + 1] - ts[i]) * v
        z = self.denormalize_latent(z) * frame_mask[..., None].float()
        return {"latents": z, "durations": durs_int, "frame_mask": frame_mask}

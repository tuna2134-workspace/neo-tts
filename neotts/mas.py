"""Monotonic Alignment Search (Glow-TTS / Matcha-TTS style).

Given text-encoder features ``h`` (B, Tt, D) and a frame-level representation
of the target (B, Tf, D), we search the monotonic many-to-one path that
maximises the sum of dot-product scores.  The resulting per-token frame counts
are the *pseudo ground-truth durations* used to train the duration predictor,
exactly like Matcha-TTS / Glow-TTS.

Implementation notes
--------------------
* The DP is vectorised: the max over the previous token's end position is a
  sliding-window maximum, computed with ``F.max_pool1d`` (with indices for the
  back-tracking path).
* A weak diagonal prior (Gaussian on the relative position) keeps the search
  stable during the first training steps, when the features are still random.
* No gradient flows through the arg-max path; callers detach their inputs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def mas_durations(
    text_feats: torch.Tensor,
    frame_feats: torch.Tensor,
    text_mask: torch.Tensor,
    frame_mask: torch.Tensor,
    max_dur: int = 48,
    prior_sigma: float = 0.12,
    prior_weight: float = 3.0,
    temperature: float = 0.15,
) -> torch.Tensor:
    """Returns per-token durations in frames, shape (B, Tt), summing to Tf_b.

    text_feats:  (B, Tt, D)
    frame_feats: (B, Tf, D)
    text_mask:   (B, Tt) bool
    frame_mask:  (B, Tf) bool
    """
    B, Tt, D = text_feats.shape
    Tf = frame_feats.shape[1]
    device = text_feats.device
    NEG = -1e4

    # Remove the utterance-global component before the cosine similarity:
    # otherwise a single token whose feature happens to align with the mean
    # frame can absorb every frame (the degenerate "1 frame everywhere else"
    # solution).  After centering only the *variation* across frames matters.
    fm = frame_mask.unsqueeze(-1).float()
    tm = text_mask.unsqueeze(-1).float()
    zm = (frame_feats.float() * fm).sum(1, keepdim=True) / fm.sum(1, keepdim=True).clamp(min=1)
    hm = (text_feats.float() * tm).sum(1, keepdim=True) / tm.sum(1, keepdim=True).clamp(min=1)
    hf = torch.nn.functional.normalize(text_feats.float() - hm, dim=-1)
    zf = torch.nn.functional.normalize(frame_feats.float() - zm, dim=-1)
    score = torch.bmm(hf, zf.transpose(1, 2)) / temperature

    tlen = text_mask.sum(1).clamp(min=1).float()          # (B,)
    flen = frame_mask.sum(1).clamp(min=1).float()         # (B,)
    rel_i = (torch.arange(Tt, device=device).float()[None, :] + 0.5) / tlen[:, None]
    rel_j = (torch.arange(Tf, device=device).float()[None, :] + 0.5) / flen[:, None]
    prior = -((rel_i[:, :, None] - rel_j[:, None, :]) ** 2) / (2 * prior_sigma ** 2)
    score = score + prior_weight * prior

    # invalid frames / padded text rows
    score = score.masked_fill(~frame_mask[:, None, :], NEG)
    score = score.masked_fill(~text_mask[:, :, None], 0.0)

    cum = torch.cumsum(score, dim=2)                      # (B,Tt,Tf)
    cum_pad = torch.cat([torch.zeros(B, Tt, 1, device=device), cum], dim=2)  # (B,Tt,Tf+1)

    # cap per-token duration: no token may take more than ~4x the average
    avg = int(torch.ceil(flen.max()).item()) // max(1, Tt) + 1
    K = int(min(max(max_dur, 4 * avg), max(8, int(flen.max().item()))))
    dp = torch.full((B, Tf + 1), NEG, device=device)
    dp[:, 0] = 0.0
    paths = torch.zeros(B, Tt, Tf + 1, dtype=torch.long, device=device)

    zero_col = torch.zeros(B, 1, device=device)
    rows = torch.arange(Tt, device=device)[None, :]
    for i in range(Tt):
        cum_i = cum_pad[:, i, :]                          # (B,Tf+1)
        rc = dp - torch.cat([zero_col, cum_i[:, 1:]], dim=1)
        rcp = F.pad(rc.unsqueeze(1), (K, 0), value=NEG)
        # every *real* phoneme must last at least one frame: window [j-K, j-1]
        pooled1, idx1 = F.max_pool1d(rcp, K, stride=1, return_indices=True)
        # padded text rows may consume zero frames: window [j-K, j]
        pooled0, idx0 = F.max_pool1d(rcp, K + 1, stride=1, return_indices=True)
        real = (i < tlen.long())                        # (B,)
        pooled = torch.where(real[:, None, None], pooled1[:, :, : Tf + 1], pooled0)
        idx = torch.where(real[:, None, None], idx1[:, :, : Tf + 1], idx0)
        dp = cum_i + pooled.squeeze(1)
        paths[:, i, :] = idx.squeeze(1) - K

    # -- backtrack ---------------------------------------------------------- #
    j = torch.round(flen).long().clamp(max=Tf)
    durs = torch.zeros(B, Tt, device=device)
    idxs = torch.arange(Tt, device=device)[None, :]
    for i in range(Tt - 1, -1, -1):
        k = paths[:, i, :].gather(1, j[:, None]).squeeze(1)
        d = (j - k).float().clamp(min=0.0)
        valid = (idxs[:, i] < tlen.long()) & (j > 0)
        k = torch.where(valid, k, j)
        d = torch.where(valid, d, torch.zeros_like(d))
        durs[:, i] = d
        j = k
    return durs

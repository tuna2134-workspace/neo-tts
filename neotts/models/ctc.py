"""CTC-based phoneme aligner.

MAS with a *learned* latent→text projection is self-referential: the projection
is trained on the durations that MAS produced from that very projection, so a
slightly wrong alignment can feed back and collapse ("one phoneme absorbs all
frames").  Here the alignment comes from an independent supervised signal
instead:

    latent frames (86 Hz) --Conv1d stack--> phoneme logits --CTC--> alignment

The CTC Viterbi path gives per-phoneme frame counts that are (a) monotonic,
(b) anchored by the transcript only, and (c) improve monotonically with the
auxiliary CTC loss.  No feedback loop, no warm-up heuristics.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CTCAligner(nn.Module):
    def __init__(self, in_dim: int = 128, dim: int = 256, layers: int = 3,
                 vocab: int = 46, dropout: float = 0.1):
        super().__init__()
        convs = []
        for i in range(layers):
            convs += [
                nn.Conv1d(in_dim if i == 0 else dim, dim, 5, padding=2),
                nn.GroupNorm(8, dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
        self.conv = nn.Sequential(*convs)
        self.out = nn.Linear(dim, vocab)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """latents (B,T,128) -> logits (B,T,vocab)"""
        h = self.conv(latents.transpose(1, 2)).transpose(1, 2)
        return self.out(h)


@torch.no_grad()
def ctc_viterbi_durations(log_probs: torch.Tensor, targets: torch.Tensor,
                          target_lens: torch.Tensor, frame_lens: torch.Tensor,
                          blank: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Best CTC path -> per-phoneme frame counts (summing to frame_lens).

    log_probs: (B,T,C) log-softmax.  targets: (B,L) ids (padding ignored).
    Returns (durations (B,L) float, ok (B,) bool).
    """
    B, T, _ = log_probs.shape
    Lmax = targets.shape[1]
    S = 2 * Lmax + 1
    device = log_probs.device
    NEG = -1e9

    s_idx = torch.arange(S, device=device)
    is_blank = (s_idx % 2 == 0)
    tgt_idx = ((s_idx - 1) // 2).clamp(min=0)
    sym = torch.where(is_blank[None, :],
                      torch.zeros(B, S, dtype=torch.long, device=device),
                      targets[:, tgt_idx])                       # (B,S)
    valid_state = torch.zeros(B, S, dtype=torch.bool, device=device)
    max_state = 2 * target_lens
    valid_state = s_idx[None, :] <= max_state[:, None]
    # transitions to the same symbol require a blank in between
    same = torch.zeros(B, S, dtype=torch.bool, device=device)
    same[:, 2:] = sym[:, 2:] == sym[:, :-2]

    alpha = torch.full((B, S), NEG, device=device)
    alpha[:, 0] = log_probs[:, 0, blank]
    has_first = target_lens >= 1
    alpha[has_first, 1] = log_probs[has_first, 0, :].gather(
        1, targets[has_first, 0][:, None]).squeeze(1)
    alpha = alpha.masked_fill(~valid_state, NEG)

    bp = torch.zeros(B, S, T, dtype=torch.uint8, device=device)
    pad1 = torch.full((B, 1), NEG, device=device)
    pad2 = torch.full((B, 2), NEG, device=device)
    for t in range(1, T):
        keep = alpha
        step = torch.cat([pad1, alpha[:, :-1]], dim=1)
        jump = torch.cat([pad2, alpha[:, :-2]], dim=1).masked_fill(same, NEG)
        cand = torch.stack([keep, step, jump], dim=0)             # (3,B,S)
        best, which = cand.max(dim=0)
        emit = log_probs[:, t, :].gather(1, sym)
        alpha = (best + emit).masked_fill(~valid_state, NEG)
        bp[:, :, t] = which.to(torch.uint8)

    # final state: last blank (S-1) or last phoneme (S-2)
    last_ph = 2 * target_lens - 1
    fin_blank = alpha.gather(1, (2 * target_lens)[:, None]).squeeze(1)
    fin_ph = alpha.gather(1, last_ph.clamp(min=0)[:, None]).squeeze(1)
    use_ph = fin_ph > fin_blank
    score = torch.where(use_ph, fin_ph, fin_blank)
    ok = torch.isfinite(score) & (score > NEG / 2)
    state = torch.where(use_ph, last_ph, 2 * target_lens).clamp(min=0)

    path = torch.zeros(B, T, dtype=torch.long, device=device)
    for t in range(T - 1, -1, -1):
        path[:, t] = state
        if t == 0:
            break
        which = bp[:, :, t].long().gather(1, state[:, None]).squeeze(1)
        state = (state - which).clamp(min=0)

    # frame -> phoneme id (odd states only)
    t_ar = torch.arange(T, device=device)[None, :]
    frame_valid = t_ar < frame_lens[:, None]
    phon = (path - 1) // 2
    is_ph = (path % 2 == 1) & frame_valid & (phon < target_lens[:, None])
    phon = phon.clamp(0, max(1, Lmax - 1))

    durs = torch.zeros(B, Lmax, device=device)
    for b in range(B):
        sel = is_ph[b]
        if sel.any():
            durs[b].scatter_add_(0, phon[b][sel], torch.ones(int(sel.sum()), device=device))
    ok = ok & (durs.sum(1) > 0)
    return durs, ok

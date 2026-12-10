"""Diffusion Transformer (DiT) backbone for conditional flow matching.

Design
------
* The latent sequence (DAC continuous representation, 1024 dim @ ~86 Hz) is
  patchified with a 1-D patch of ``patch_size`` frames, projected to ``dim``.
* Every block is adaLN-Zero conditioned on (timestep + global style vector)
  and attends to the *frame-aligned* text representation through
  cross-attention.
* Rotary positional embeddings (1-D) are applied in self-attention.
* The output head predicts the flow-matching velocity in latent space.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def sinusoidal_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def sinusoidal_1d(T: int, dim: int, device, base: float = 10000.0) -> torch.Tensor:
    """Fixed absolute position embedding (T, dim)."""
    half = dim // 2
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    freqs = torch.exp(-math.log(base) * torch.arange(half, device=device, dtype=torch.float32) / half)
    ang = pos * freqs[None, :]
    emb = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class RoPE1D(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, Dh)
        B, H, T, Dh = x.shape
        half = Dh // 2
        freqs = torch.exp(
            -math.log(self.base)
            * torch.arange(half, device=x.device, dtype=torch.float32)
            / half
        )
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        ang = torch.outer(pos, freqs)                       # (T, half)
        cos = ang.cos()[None, None, :, :]
        sin = ang.sin()[None, None, :, :]
        x1, x2 = x[..., : 2 * half : 2], x[..., 1 : 2 * half : 2]
        out = torch.empty_like(x)
        out[..., : 2 * half : 2] = x1 * cos - x2 * sin
        out[..., 1 : 2 * half : 2] = x1 * sin + x2 * cos
        if Dh % 2:
            out[..., -1] = x[..., -1]
        return out


def _sdpa(q, k, v, mask):
    # mask: bool, True == keep, broadcastable to (B, H, Tq, Tk)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.dh = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rope = RoPE1D(self.dh)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in (q, k, v))
        q, k = self.rope(q), self.rope(k)
        out = _sdpa(q, k, v, mask)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.proj(out)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int, ctx_dim: int):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.dh = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(ctx_dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor,
                ctx_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        Tk = ctx.shape[1]
        q = rearrange(self.q(x), "b t (h d) -> b h t d", h=self.heads)
        k, v = self.kv(ctx).chunk(2, dim=-1)
        k = rearrange(k, "b t (h d) -> b h t d", h=self.heads)
        v = rearrange(v, "b t (h d) -> b h t d", h=self.heads)
        mask = None
        if ctx_mask is not None:
            mask = ctx_mask[:, None, None, :].bool()               # (B,1,1,Tk)
        out = _sdpa(q, k, v, mask)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.proj(out)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff: int, ctx_dim: int,
                 cond_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = SelfAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.cross = CrossAttention(dim, heads, ctx_dim)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, ff), nn.GELU(approximate="tanh"), nn.Dropout(dropout), nn.Linear(ff, dim)
        )
        self.ada = nn.Linear(cond_dim, 9 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, cond, ctx, ctx_mask, x_mask):
        s1, c1, g1, s2, c2, g2, s3, c3, g3 = self.ada(cond)[:, None, :].chunk(9, dim=-1)
        h = self.norm1(x) * (1 + c1) + s1
        x = x + g1 * self.attn(h, x_mask)
        h = self.norm2(x) * (1 + c2) + s2
        x = x + g2 * self.cross(h, ctx, ctx_mask)
        h = self.norm3(x) * (1 + c3) + s3
        x = x + g3 * self.mlp(h)
        return x


class DiT(nn.Module):
    def __init__(
        self,
        latent_dim: int = 1024,
        patch_size: int = 2,
        dim: int = 512,
        depth: int = 12,
        heads: int = 8,
        ff: int = 2048,
        ctx_dim: int = 256,
        cond_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.patch_size = patch_size
        self.dim = dim
        self.in_proj = nn.Linear(latent_dim * patch_size, dim)
        self.ctx_proj = nn.Linear(ctx_dim, dim) if ctx_dim != dim else nn.Identity()
        # absolute frame-position information (cross-attention has no RoPE):
        #   * the query patch knows *where* it is in the utterance,
        #   * every text key knows which frame it came from,
        #   * the frame-aligned text is also added directly to the stream
        #     (F5-TTS style), which makes the latent<->frame correspondence
        #     explicit instead of relying on content matching alone.
        self.x_pos_scale = nn.Parameter(torch.tensor(0.1))
        self.ctx_pos_scale = nn.Parameter(torch.tensor(0.1))
        self.ctx_add = nn.Linear(ctx_dim * patch_size, dim)
        nn.init.normal_(self.ctx_add.weight, std=0.02)
        nn.init.zeros_(self.ctx_add.bias)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.cond_mlp = nn.Sequential(
            nn.Linear(2 * dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )
        self.blocks = nn.ModuleList(
            DiTBlock(dim, heads, ff, dim, cond_dim, dropout) for _ in range(depth)
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada_out = nn.Linear(cond_dim, 2 * dim)
        nn.init.zeros_(self.ada_out.weight)
        nn.init.zeros_(self.ada_out.bias)
        self.out = nn.Linear(dim, latent_dim * patch_size)

    def forward(self, x: torch.Tensor, t: torch.Tensor, global_cond: torch.Tensor,
                ctx: torch.Tensor, ctx_mask: torch.Tensor,
                x_mask: torch.Tensor) -> torch.Tensor:
        """x: (B,T,latent).  t: (B,) in [0,1].  global_cond: (B,dim).
        ctx: frame-aligned text (B,T,ctx_dim)."""
        B, T, _ = x.shape
        p = self.patch_size
        if T % p:
            pad = p - T % p
            x = F.pad(x, (0, 0, 0, pad))
            x_mask = F.pad(x_mask, (0, pad), value=False)
        xp = rearrange(x, "b (t p) d -> b t (p d)", p=p)
        h = self.in_proj(xp)

        # ---- conditioning vector: timestep + global style --------------------
        temb = self.t_mlp(sinusoidal_embedding(t, self.dim))
        cond = self.cond_mlp(torch.cat([temb, global_cond], dim=-1))

        # ---- frame-aligned text at the same (patch) rate as the queries ------
        Tk = ctx.shape[1]
        if Tk % p:
            ctx = F.pad(ctx, (0, 0, 0, p - Tk % p))
            ctx_mask = F.pad(ctx_mask, (0, p - Tk % p), value=False)
        ctxp = rearrange(ctx, "b (t p) d -> b t (p d)", p=p)      # (B, Tp, p*d)
        h = h + self.ctx_add(ctxp)                                 # F5-TTS style

        ctx_kv = rearrange(ctx, "b (t p) d -> b t d p", p=p).mean(-1)   # (B, Tp, d)
        ctx_kv = ctx_kv + self.ctx_pos_scale * sinusoidal_1d(
            ctx_kv.shape[1], ctx_kv.shape[-1], x.device)[None]
        ctx_kv = self.ctx_proj(ctx_kv)
        ctx_kv_mask = ctx_mask[:, ::p]

        h = h + self.x_pos_scale * sinusoidal_1d(h.shape[1], self.dim, x.device)[None]

        if x_mask is not None:
            pmask = x_mask[:, ::p]
            pmask = pmask[:, : h.shape[1]]
            attn_mask = pmask[:, None, None, :]
        else:
            attn_mask = None

        for blk in self.blocks:
            h = blk(h, cond, ctx_kv, ctx_kv_mask, attn_mask)

        s, c = self.ada_out(cond)[:, None, :].chunk(2, dim=-1)
        h = self.norm_out(h) * (1 + c) + s
        out = self.out(h)
        out = rearrange(out, "b t (p d) -> b (t p) d", p=p)
        return out[:, :T]

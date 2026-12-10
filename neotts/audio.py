"""Audio utilities and the DAC (44.1 kHz / 8 kbps) neural codec wrapper.

The codec is the frozen Descript-Audio-Codec checkpoint released by Parler-TTS
(``parler-tts/dac_44khZ_8kbps``), loaded through ``transformers``:

    wav -> encoder -> VQ (9 codebooks) -> quantized_representation (1024, T)
    quantized_representation -> decoder -> wav @ 44.1 kHz

The whole TTS model is trained on the *continuous quantized representation*
(frame rate ~86.13 Hz, i.e. hop 512 samples).  At inference the predicted
latent is fed straight into the frozen DAC decoder.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import os

import librosa
import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from .codec.dac import DAC

SAMPLE_RATE = 44100
HOP_LENGTH = 512                      # 44100 / 512 = 86.13 frames per second
FRAME_RATE = SAMPLE_RATE / HOP_LENGTH
LATENT_DIM = 1024


# --------------------------------------------------------------------------- #
# wav io
# --------------------------------------------------------------------------- #
def load_wav(path: str, sr: int = SAMPLE_RATE, trim: bool = True,
             top_db: float = 40.0, pad_ms: float = 30.0) -> np.ndarray:
    wav, sr0 = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr0 != sr:
        wav = librosa.resample(wav, orig_sr=sr0, target_sr=sr)
    if trim and len(wav) > sr // 10:
        wav, _ = librosa.effects.trim(wav, top_db=top_db)
        pad = int(sr * pad_ms / 1000)
        wav = np.concatenate([np.zeros(pad, np.float32), wav, np.zeros(pad, np.float32)])
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak > 1e-6:
        # keep 4 dB of head-room so that the emotion gain below is not
        # cancelled by a second peak normalisation
        wav = wav / peak * 0.6
    return wav.astype(np.float32)


def save_wav(path: str, wav: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    wav = np.asarray(wav, dtype=np.float32)
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak > 0.99:
        wav = wav / peak * 0.99
    sf.write(path, wav, sr)


def pad_to_multiple(wav: np.ndarray, mult: int = HOP_LENGTH) -> np.ndarray:
    n = len(wav)
    target = int(np.ceil(n / mult) * mult)
    if target == n:
        return wav
    return np.pad(wav, (0, target - n))


def latent_frames(n_samples: int) -> int:
    return int(np.ceil(n_samples / HOP_LENGTH))


# --------------------------------------------------------------------------- #
# codec
# --------------------------------------------------------------------------- #
class LatentPCA:
    """Linear map between DAC latents (1024-d) and the compact PCA space."""

    def __init__(self, data_dir: str, device: str | torch.device = "cpu"):
        self.mean = np.load(os.path.join(data_dir, "pca_mean.npy")).astype(np.float32)
        self.basis = np.load(os.path.join(data_dir, "pca_basis.npy")).astype(np.float32)
        self.k = self.basis.shape[1]
        self.mean_t = torch.from_numpy(self.mean).to(device)
        self.basis_t = torch.from_numpy(self.basis).to(device)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        """(..., 1024) -> (..., k)"""
        return (z - self.mean_t) @ self.basis_t

    def unproject(self, y: torch.Tensor) -> torch.Tensor:
        """(..., k) -> (..., 1024)"""
        return y @ self.basis_t.T + self.mean_t


class DACCodec:
    """Frozen DAC 44.1 kHz / 8 kbps codec (9 codebooks, 1024-dim latents)."""

    def __init__(self, model_id: str = "parler-tts/dac_44khZ_8kbps",
                 device: str | torch.device = "cuda", dtype=torch.float32):
        self.device = torch.device(device)
        self.dtype = dtype
        self.sr = SAMPLE_RATE
        path = snapshot_download(model_id, allow_patterns=["model.safetensors"])
        state = load_file(os.path.join(path, "model.safetensors"))
        # the HF repo stores the codec under a ``model.`` wrapper
        state = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in state.items()}
        self.model = DAC(
            encoder_dim=64, encoder_rates=[2, 4, 8, 8], latent_dim=LATENT_DIM,
            decoder_dim=1536, decoder_rates=[8, 8, 4, 2], n_codebooks=9,
            codebook_size=1024, codebook_dim=8, sample_rate=SAMPLE_RATE,
        )
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"[DAC] load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")
            print("  missing:", missing[:5])
            print("  unexpected:", unexpected[:5])
        self.model.to(self.device, dtype=dtype).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.latent_dim = LATENT_DIM
        self.hop_length = int(self.model.hop_length)

    # -- encoding ----------------------------------------------------------- #
    @torch.no_grad()
    def encode(self, wavs: Sequence[np.ndarray]) -> List[torch.Tensor]:
        """list of 1-D float wavs -> list of (T, 1024) float32 latents."""
        lengths = [len(w) for w in wavs]
        max_len = int(np.ceil(max(lengths) / self.hop_length) * self.hop_length)
        batch = np.zeros((len(wavs), max_len), dtype=np.float32)
        for i, w in enumerate(wavs):
            batch[i, : len(w)] = w
        x = torch.from_numpy(batch).unsqueeze(1).to(self.device, self.dtype)
        z, codes, _, _, _ = self.model.encode(x)
        z = z.transpose(1, 2).float().cpu()        # (B, T, 1024)
        return [z[i, : latent_frames(lengths[i])].contiguous() for i in range(len(wavs))]

    @torch.no_grad()
    def encode_single(self, wav: np.ndarray) -> torch.Tensor:
        return self.encode([wav])[0]

    # -- decoding ----------------------------------------------------------- #
    @torch.no_grad()
    def decode(self, latents: torch.Tensor | Sequence[torch.Tensor]) -> List[np.ndarray]:
        """(B, T, 1024) or list of (T,1024) -> list of 1-D numpy wavs."""
        if isinstance(latents, (list, tuple)):
            lengths = [z.shape[0] for z in latents]
            m = max(lengths)
            padded = torch.zeros(len(latents), m, LATENT_DIM)
            for i, z in enumerate(latents):
                padded[i, : z.shape[0]] = z.float().cpu()
            latents = padded
        else:
            lengths = [latents.shape[1]] * latents.shape[0]
            latents = latents.float().cpu()
        x = latents.to(self.device, self.dtype).transpose(1, 2)   # (B,1024,T)
        audio = self.model.decode(x)                                # (B,1,T*hop)
        audio = audio.squeeze(1).float().cpu().numpy()
        out = []
        for i in range(audio.shape[0]):
            n = int(lengths[i] * self.hop_length)
            out.append(audio[i, :n].astype(np.float32))
        return out

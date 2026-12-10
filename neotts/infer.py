"""Inference wrapper: text -> 44.1 kHz wav."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import torch

from .audio import DACCodec, LatentPCA, SAMPLE_RATE
from .data.prosody import EMOTIONS, EMOTION_TO_ID
from .models.tts import NeoTTS
from .text import JapanesePhonemizer, encode_phonemes, load_vocab


class TTSInference:
    def __init__(self, checkpoint: str, data_dir: str = "data", device: str = "cuda",
                 emotion_ckpt: Optional[str] = None, use_ema: bool = True):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        self.vocab = load_vocab(os.path.join(data_dir, "vocab.json"))
        cfg["vocab_size"] = len(self.vocab)
        self.model = NeoTTS(cfg)
        missing, unexpected = self.model.load_state_dict(ck["model"], strict=False)
        if missing:
            raise RuntimeError(
                f"checkpoint {checkpoint} is missing {len(missing)} parameters "
                f"(e.g. {missing[:3]}); it was trained with a different architecture. "
                "Retrain or use a matching checkpoint.")
        self.model.to(self.device).eval()
        self.cfg = cfg

        self.phonemizer = JapanesePhonemizer()
        self.codec = DACCodec(device=self.device)
        self.pca = LatentPCA(data_dir, device=self.device)
        self.tagger = None
        if emotion_ckpt and os.path.exists(emotion_ckpt):
            from .emotion.classifier import EmotionTagger
            self.tagger = EmotionTagger(emotion_ckpt, device=str(self.device))

    # ------------------------------------------------------------------ #
    def _emo_cond(self, text: str, emotion: str) -> (torch.Tensor, Dict):
        info = {}
        if emotion == "auto":
            if self.tagger is not None:
                res = self.tagger.predict_label(text)
                info = res
                probs = torch.tensor([[res["probs"][e] for e in EMOTIONS]], dtype=torch.float32)
                return probs.to(self.device), info
            emotion = "neutral"
        idx = EMOTION_TO_ID[emotion]
        onehot = torch.zeros(1, len(EMOTIONS))
        onehot[0, idx] = 1.0
        info = {"label": emotion, "probs": {e: float(e == emotion) for e in EMOTIONS}}
        return onehot.to(self.device), info

    @torch.inference_mode()
    def synthesize(self, text: str, emotion: str = "auto", n_steps: int = 16,
                   dur_scale: float = 1.0, seed: Optional[int] = None,
                   cfg_scale: float = 1.0) -> Dict:
        toks = self.phonemizer.phonemes(text)
        ids = encode_phonemes(toks, self.vocab)
        ph = torch.tensor([ids], dtype=torch.long, device=self.device)
        mask = torch.ones_like(ph, dtype=torch.bool)
        emo, info = self._emo_cond(text, emotion)
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
        out = self.model.infer(ph, mask, torch.zeros(1, dtype=torch.long, device=self.device),
                              emo, n_steps=n_steps, dur_scale=dur_scale, generator=gen,
                              cfg_scale=cfg_scale)
        z = self.pca.unproject(out["latents"].float())
        wav = self.codec.decode(z)[0]
        dur = out["durations"][0].cpu().tolist()
        return {
            "wav": wav,
            "sr": SAMPLE_RATE,
            "phonemes": toks,
            "durations": dur,
            "emotion": info,
            "n_frames": int(out["frame_mask"][0].sum()),
            "duration_sec": float(out["frame_mask"][0].sum()) / (SAMPLE_RATE / 512),
        }

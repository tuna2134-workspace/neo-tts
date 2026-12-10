"""ModernBERT-based emotion estimator.

The encoder is the *pretrained* Japanese ModernBERT
(``sbintuitions/modernbert-ja-310m``) and is kept **frozen**: only a small
classification head is trained (on top of the pooled encoder features) with
weak supervision (see ``lexicon.py`` / ``synth.py``).

It predicts a 5-way distribution over

    neutral / happy / sad / angry / surprised

The TTS model consumes either the arg-max class (one-hot embedding) or the
full distribution (soft mixture of emotion embeddings), so the estimator is the
bridge between raw text and prosody control.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .lexicon import EMOTIONS

DEFAULT_MODEL = "sbintuitions/modernbert-ja-310m"


class EmotionHead(nn.Module):
    def __init__(self, hidden: int, n_classes: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.net(pooled)


class EmotionClassifier(nn.Module):
    def __init__(self, model_name: str = DEFAULT_MODEL, n_classes: int = len(EMOTIONS),
                 dropout: float = 0.1):
        super().__init__()
        self.model_name = model_name
        self.encoder = AutoModel.from_pretrained(model_name)
        self.head = EmotionHead(self.encoder.config.hidden_size, n_classes, dropout)
        self.n_classes = n_classes

    @torch.no_grad()
    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state.float()
        m = attention_mask.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp(min=1.0)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(input_ids, attention_mask))


class EmotionTagger:
    """Inference helper: text -> probability distribution over emotions."""

    def __init__(self, checkpoint: str, device: str = "cuda", max_length: int = 128):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model_name = ckpt.get("model_name", DEFAULT_MODEL)
        self.classes: List[str] = ckpt.get("classes", EMOTIONS)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = EmotionClassifier(self.model_name, n_classes=len(self.classes))
        if "head" in ckpt:
            self.model.head.load_state_dict(ckpt["head"])
        elif "state_dict" in ckpt:
            self.model.load_state_dict(ckpt["state_dict"], strict=False)
        self.model.to(device).eval()
        for p in self.model.encoder.parameters():
            p.requires_grad_(False)
        self.device = device
        self.max_length = max_length

    @torch.no_grad()
    def predict(self, texts: Sequence[str]) -> torch.Tensor:
        enc = self.tokenizer(
            list(texts), padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(enc["input_ids"], enc["attention_mask"])
        return F.softmax(logits.float(), dim=-1).cpu()

    @torch.no_grad()
    def predict_label(self, text: str) -> Dict:
        probs = self.predict([text])[0]
        idx = int(probs.argmax())
        return {
            "label": self.classes[idx],
            "probs": {c: float(p) for c, p in zip(self.classes, probs)},
        }

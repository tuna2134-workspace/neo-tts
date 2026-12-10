"""Dataset / collate for the latent-TTS training."""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data.prosody import EMOTION_TO_ID
from ..text import phoneme_weights


class LatentTTSDataset(Dataset):
    def __init__(self, manifest: str, vocab: Dict[str, int], split: str = "train",
                 max_frames: int = 1400, min_frames: int = 8):
        self.vocab = vocab
        self.items: List[Dict] = []
        with open(manifest, encoding="utf-8") as f:
            for line in f:
                it = json.loads(line)
                if it["split"] != split:
                    continue
                if not (min_frames <= it["frames"] <= max_frames):
                    continue
                self.items.append(it)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict:
        it = self.items[idx]
        z = np.load(it["latent"]).astype(np.float32)
        toks = it["phonemes"].split()
        ids = [self.vocab.get(t, self.vocab["_unk"]) for t in toks]
        dur_prior = phoneme_weights(toks)
        return {
            "phonemes": torch.tensor(ids, dtype=torch.long),
            "dur_prior": torch.from_numpy(dur_prior),
            "latents": torch.from_numpy(z),
            "emotion": EMOTION_TO_ID[it["emotion"]],
            "speaker": 0,
            "id": it["id"],
        }


def collate(batch: List[Dict]) -> Dict:
    B = len(batch)
    Tt = max(len(x["phonemes"]) for x in batch)
    Tf = max(x["latents"].shape[0] for x in batch)
    ph = torch.zeros(B, Tt, dtype=torch.long)
    ph_mask = torch.zeros(B, Tt, dtype=torch.bool)
    lat = torch.zeros(B, Tf, batch[0]["latents"].shape[1])
    dur_prior = torch.zeros(B, Tt)
    lat_mask = torch.zeros(B, Tf, dtype=torch.bool)
    for i, x in enumerate(batch):
        n = len(x["phonemes"])
        ph[i, :n] = x["phonemes"]
        dur_prior[i, :n] = x["dur_prior"]
        ph_mask[i, :n] = True
        m = x["latents"].shape[0]
        lat[i, :m] = x["latents"]
        lat_mask[i, :m] = True
    return {
        "phonemes": ph,
        "phoneme_mask": ph_mask,
        "latents": lat,
        "latent_mask": lat_mask,
        "dur_prior": dur_prior,
        "emotion": torch.tensor([x["emotion"] for x in batch], dtype=torch.long),
        "speaker": torch.tensor([x["speaker"] for x in batch], dtype=torch.long),
        "ids": [x["id"] for x in batch],
    }

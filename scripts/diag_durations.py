"""Diagnostics: predicted vs MAS durations, alignment sanity."""
import json
import sys

import torch

sys.path.insert(0, "/workspace/neo-tts")
from neotts.audio import DACCodec  # noqa: E402
from neotts.data.dataset import collate  # noqa: E402
from neotts.mas import mas_durations  # noqa: E402
from neotts.models.tts import NeoTTS  # noqa: E402
from neotts.text import load_vocab  # noqa: E402

ckpt = sys.argv[1] if len(sys.argv) > 1 else "/workspace/neo-tts/runs/base/last.pt"
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
cfg = ck["config"]
vocab = load_vocab("/workspace/neo-tts/data/vocab.json")
cfg["vocab_size"] = len(vocab)
model = NeoTTS(cfg).cuda()
model.load_state_dict(ck["model"], strict=False)
model.eval()
print("step", ck["step"])

items = []
with open("/workspace/neo-tts/data/manifest.jsonl", encoding="utf-8") as f:
    for line in f:
        it = json.loads(line)
        if it["split"] == "val" and "__" not in it["id"]:
            items.append(it)
        if len(items) >= 4:
            break

batch = []
for it in items:
    import numpy as np
    z = torch.from_numpy(np.load(it["latent"]).astype("float32"))
    ids = [vocab.get(t, vocab["_unk"]) for t in it["phonemes"].split()]
    batch.append({"phonemes": torch.tensor(ids), "latents": z, "emotion": 0, "speaker": 0, "id": it["id"]})
b = collate(batch)
b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()}

with torch.no_grad():
    h = model.text_encoder(b["phonemes"], b["phoneme_mask"])
    log_d = model.duration_predictor(h, b["phoneme_mask"])
    pred = torch.exp(log_d.clamp(-3, 5))
    frame_feats = model.frame_proj(b["latents"])
    mas = mas_durations(h, frame_feats, b["phoneme_mask"], b["latent_mask"])

for i in range(len(batch)):
    n = int(b["phoneme_mask"][i].sum())
    print(batch[i]["id"], "Tf", int(b["latent_mask"][i].sum()), "n_ph", n,
          "pred_sum", round(float(pred[i, :n].sum()), 1),
          "mas_sum", round(float(mas[i, :n].sum()), 1),
          "mas_min/max", round(float(mas[i, :n].min()), 1), round(float(mas[i, :n].max()), 1),
          "pred mean", round(float(pred[i, :n].mean()), 2))
    print("   mas:", [int(x) for x in mas[i, :n].tolist()][:25])
    print("   pred:", [round(float(x), 1) for x in pred[i, :n].tolist()][:25])

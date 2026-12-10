"""Gradio demo for Neo-TTS-JA (DiT flow-matching + DAC 44 kHz + ModernBERT emotion).

Run:
    python app.py --ckpt runs/base/final.pt --port 8080
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from typing import Dict

import gradio as gr
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neotts.infer import TTSInference  # noqa: E402

PRESETS = [
    "こんにちは、今日はとても良い天気ですね。",
    "水をマレーシアから買わなくてはならないのです。",
    "東京は日本の首都であり、世界中から多くの観光客が訪れます。",
    "えっ、本当にそうなんですか？",
    "昨日は本当に悲しい出来事がありました。",
    "もう、いい加減にしてよ！",
    "やった、念願の合格だ！",
    "明日の会議は九時から始まります。",
]

ENGINE: TTSInference | None = None


def build_engine(args) -> TTSInference:
    return TTSInference(args.ckpt, data_dir=args.data, device=args.device,
                        emotion_ckpt=args.emotion_ckpt)


def synth(text: str, emotion: str, steps: int, speed: float, seed: int, cfg_scale: float = 1.0):
    if not text.strip():
        return None, {}, "", ""
    out = ENGINE.synthesize(text, emotion=emotion, n_steps=int(steps),
                            dur_scale=float(speed), seed=int(seed) if seed >= 0 else None,
                            cfg_scale=float(cfg_scale))
    wav = out["wav"]
    sr = out["sr"]
    info = out["emotion"]
    probs = info.get("probs", {})
    detail = (
        f"- 推定/選択感情: **{info.get('label')}**\n"
        f"- 音素列 ({len(out['phonemes'])}): `{' '.join(out['phonemes'])}`\n"
        f"- フレーム数: {out['n_frames']}  ({out['duration_sec']:.2f} s @ 86.13 Hz)\n"
        f"- 生成音声長: {len(wav) / sr:.2f} s / 44.1 kHz\n"
        f"- 感情確率: " + ", ".join(f"{k}={v:.2f}" for k, v in probs.items())
    )
    return (sr, wav), probs, " ".join(out["phonemes"]), detail


def main():
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/base/final.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--emotion_ckpt", default="runs/emotion/emotion_head.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    ENGINE = build_engine(args)
    print("engine ready", flush=True)

    with gr.Blocks(title="Neo-TTS-JA") as demo:
        gr.Markdown(
            "# Neo-TTS-JA\n"
            "**DiT (flow matching) + Matcha-style duration/alignment + DAC 44.1 kHz / 8 kbps "
            "codec + ModernBERT emotion** — trained on JSUT (single Japanese female speaker)."
        )
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label="テキスト", value=PRESETS[0], lines=3)
                with gr.Row():
                    emotion = gr.Dropdown(
                        ["auto", "neutral", "happy", "sad", "angry", "surprised"],
                        value="auto", label="感情 (auto: ModernBERT が推定)",
                    )
                    steps = gr.Slider(4, 32, value=16, step=2, label="flow steps")
                with gr.Row():
                    speed = gr.Slider(0.8, 1.2, value=1.0, step=0.02, label="話速")
                    seed = gr.Number(value=-1, label="seed (-1: random)", precision=0)
                cfg = gr.Slider(1.0, 2.0, value=1.0, step=0.05, label="CFG (感情強調)")
                btn = gr.Button("合成", variant="primary")
                presets = gr.Dropdown(PRESETS, label="例文", value=None)
            with gr.Column(scale=2):
                audio = gr.Audio(label="生成音声", type="numpy")
                emotion_bar = gr.Label(label="感情推定", num_top_classes=5)
                phonemes = gr.Textbox(label="音素列", lines=2)
                detail = gr.Markdown()
        presets.change(lambda t: t, inputs=presets, outputs=text)
        btn.click(synth, inputs=[text, emotion, steps, speed, seed, cfg],
                  outputs=[audio, emotion_bar, phonemes, detail])
        text.submit(synth, inputs=[text, emotion, steps, speed, seed, cfg],
                    outputs=[audio, emotion_bar, phonemes, detail])

    demo.launch(server_name=args.host, server_port=args.port, share=False,
                show_error=True, quiet=False)


if __name__ == "__main__":
    main()

# Neo-TTS-JA — DiT + Matcha Flow-Matching + DAC + ModernBERT による日本語TTS

JSUT（日本語単一話者・約10時間）で学習した日本語音声合成モデルです。
**Matcha-TTS 系の非自己回帰アーキテクチャ**（テキストエンコーダ + MAS による音素長予測 + 条件付きフローマッチング）を、
**DiT（Diffusion Transformer）** バックボーンと **DAC 44.1kHz / 8kbps ニューラルコーデック**の潜在空間で実装し、
**ModernBERT** による感情推定で韻律を制御できる構成にしています。

```
                      ┌──────────────── 感情制御 ────────────────┐
 テキスト ──► pyopenjtalk ──► 音素列 ──► TextEncoder(6層) ──► h (256d)
                                   │            │
                                   │            ├──► DurationPredictor ──► 音素長（MAS で学習）
                                   │            │                              │
                                   │            └──► Length Regulator ──────► h_exp (フレーム同期)
 テキスト ──► ModernBERT(凍結) ──► 感情分類ヘッド ──► 感情埋め込み ──┐
                                                                      ▼
  ノイズ z_T (T×128) ──► DiT (12層, adaLN-Zero, cross-attn) ──► v(z_t,t) ──► Euler 積分 ──► z_0
                                                                      │
                              DAC 44.1kHz/8kbps デコーダ（凍結, 76.7M）◄┘
                                                                      │
                                                                 44.1 kHz 波形
```

## 1. 構成要素

| モジュール | 実装 | パラメータ | 学習 |
|---|---|---|---|
| テキスト前処理 | pyopenjtalk（`g2p`、44 音素 + 特殊記号） | — | — |
| テキストエンコーダ | Transformer 6層 / 256d / 4head | 4.9M | 学習 |
| 音素長予測 | 1D-Conv + GroupNorm、MAS（Monotonic Alignment Search）の擬似正解で学習 | 0.4M | 学習 |
| DiT | 12層 / 512d / 8head、adaLN-Zero、1D-RoPE、テキスト cross-attention | 82.3M | 学習 |
| 音響コーデック | **DAC 44.1kHz 8kbps**（`parler-tts/dac_44khZ_8kbps`、9 codebook、潜在 1024d ≒ 86.13 fps） | 76.7M | **凍結** |
| 感情推定 | **ModernBERT-ja-310m（凍結）** + 線形ヘッド（5クラス） | 310M + 0.2M | ヘッドのみ |

合計（TTS 本体）: **88.0M パラメータ**（DAC / ModernBERT を除く）。

### 1.1 なぜ潜在を 128 次元に落とすのか

DAC の量子化潜在（1024d）は 9 codebook × 10bit ＝ 約 90bit/フレームの情報しか持たず、実際に
スペクトルは実質ランク 96 でした（128 次元 PCA → 逆投影 → DAC デコードで **Si-SDR 77.9 dB**、
1024d そのままのデコードと聴感上区別不能）。そこで flow matching は 128 次元 PCA 空間で行い、
推論時に 1024 次元へ逆投影してから DAC デコーダへ渡しています。

* 学習対象が 1/8 になり収束が速い
* 潜在キャッシュが 1/8（9.2GB → 1.2GB）
* 分散が 4 桁にわたるため正規化スケールに下限（最大分散の 1%）を設け、
  実質「ランク打ち切り」として働かせている

### 1.2 アライメント（音素長）

音素長の正解は無いため、Matcha-TTS と同様に **MAS** で擬似正解を作ります。
素性の悪い初期状態で MAS が縮退しないよう、次の工夫を入れています。

* **ウォームアップ（4,000 step）**: 日本語のモーラタイミングに基づくルールベースの長さ
  （母音 1.0 / 子音 0.5 / 撥音 0.9 / 促音 0.9 / ポーズ 2.5 の重みを総フレーム数に配分）
* **スコアを cosine 類似度**にし、温度 0.15 でスケール（射影が未学習でも事前分布が効く）
* **対角バンド事前分布**（σ=0.12, 重み 3）
* **1 音素 = 最低 1 フレーム**の制約、かつ 1 音素の最大長を平均の 4 倍に制限
* 射影 `frame_proj` は「フレーム特徴 → テキスト特徴」の回帰で同時に学習（ブートストラップ）

## 2. データセット: JSUT

* コーパス: [JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut)（CC-BY-ND 4.0、
  単一女性話者、basic5000 ほか計 7,696 発話 / 約 10 時間）
* ミラー: `sin2piusc/jsut_ver1.1`（Hugging Face Datasets）
* 前処理: 48 kHz → 44.1 kHz、無音トリム、ピーク正規化 → pyopenjtalk 音素化 → DAC エンコード

### 2.1 感情データの拡張（弱教師あり）

JSUT は朗読音声で感情ラベルがありません。そこで **WORLD ボコーダによる韻律変換**で
感情スタイルを合成し、感情埋め込みの条件付けを実データ上で学習させています（学習データの 50% に適用）。

| 感情 | F0 平均 | F0 レンジ | エネルギー | 話速 |
|---|---|---|---|---|
| neutral | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| happy | ×1.10 | ×1.25 | ×1.10 | ×1.05 |
| sad | ×0.92 | ×0.70 | ×0.88 | ×0.95 |
| angry | ×1.05 | ×1.35 | ×1.32 | ×1.03 |
| surprised | ×1.18 | ×1.35 | ×1.12 | ×1.08 |

### 2.2 ModernBERT 感情推定

* エンコーダは `sbintuitions/modernbert-ja-310m` を**凍結**して使用（プーリング特徴のみ利用）
* ヘッド（LayerNorm → 256d → 5 クラス、約 20 万パラメータ）だけを学習
* 学習データ: 語彙手がかり（感情語・感嘆符・疑問符）に基づくテンプレート文 12,500 文 +
  JSUT 実ドメイン文 4,000 文（大半は neutral）
* 検証精度 **97.3%**（弱ラベルに対する精度）

推論時は「auto」でテキストから感情確率を推定し、その分布で感情埋め込みを混合（soft mixture）、
明示指定時は one-hot で選択します。

## 3. 学習

* 目的関数: 条件付きフローマッチング損失 + 0.1 × 音素長損失 + 0.2 × アライメント射影損失
* 最適化: AdamW (lr 1e-4, β=(0.9, 0.98), wd 0.01)、warmup 4,000 + cosine、grad clip 1.0
* bf16 autocast、EMA (0.9999)、batch 16、**60,000 step**（約 79 epoch）
* GPU: RTX 5090 (32GB)、約 0.088 s/step（1.5 時間）
* チェックポイント: 1,000 step ごと（`runs/base/step_XXXXXX.pt`、直近 2 個 + `last.pt`）

## 4. 使い方

```bash
# 0) 環境（このリポジトリは vast.ai の RTX 5090 インスタンス上で構築）
source /venv/main/bin/activate
uv pip install -r requirements.txt
uv pip install --no-deps descript-audio-codec   # architecture only (vendored)

# 1) JSUT 取得（HF ミラー）
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("sin2piusc/jsut_ver1.1", repo_type="dataset",
                  allow_patterns=["data/metadata.csv", "data/*/*.wav"])
PY

# 2) 前処理: 音素化 + DAC 潜在（/dev/shm にキャッシュ）
bash scripts/run_preprocess.sh

# 3) 潜在の PCA 圧縮（1024 → 128 次元）
python scripts/project_latents.py

# 4) 感情推定ヘッドの学習（ModernBERT は凍結）
python scripts/train_emotion.py --manifest data/manifest.jsonl --out runs/emotion

# 5) TTS 学習（1,000 step ごとにチェックポイント）
bash scripts/run_train_tts.sh          # => runs/base/

# 6) 推論（CLI）
python scripts/infer.py --ckpt runs/base/final.pt --text "こんにちは、今日はいい天気ですね。" \
                        --emotion auto --out out.wav

# 7) デモ（Gradio, 127.0.0.1:8080）
ssh -p 36127 root@ssh6.vast.ai -L 8080:localhost:8080   # ローカルから
bash scripts/serve.sh

# 8) 評価（MCD 相当・F0・感情制御性）
python scripts/evaluate.py --ckpt runs/base/final.pt --n 40
```

## 5. 結果

（学習完了後に追記）

## 6. 制限事項

* 単一話者（JSUT の女性話者）のみ。話者埋め込みは 1 エントリのダミー。
* 感情は「韻律変換による増強」で学習しているため、ニュアンスは F0・エネルギー・話速の
  変動に限られる（実際の感情音声のような声色の変化は苦手）。
* ModernBERT による感情推定は**テキスト表面の手がかり**に基づく弱教師ありモデル。
  皮肉・文脈依存の感情は苦手。
* 音素長は MAS の擬似正解で学習しているため、未知語・記号の多い文では長さが不安定になる。
* 44.1kHz DAC を使用しているが、学習データは 48kHz 音源をリサンプルしたもの。

## 7. リポジトリ構成

```
configs/jsut.yaml              学習設定
neotts/
  text.py                      pyopenjtalk 音素化・語彙・モーラ重み
  audio.py                     WAV I/O・DAC コーデック・潜在 PCA
  codec/                       DAC 参照実装（descript-audio-codec, MIT, vendored）
  mas.py                       Monotonic Alignment Search
  models/dit.py                DiT ブロック（adaLN-Zero, RoPE, cross-attn）
  models/tts.py                テキストエンコーダ・音素長・フローマッチング
  data/preprocess.py           JSUT → 音素 + 潜在
  data/prosody.py              WORLD による感情韻律拡張
  data/dataset.py              データセット / collate
  emotion/                     ModernBERT 感情推定（lexicon, synth, classifier）
  infer.py                     推論ラッパ
  utils.py                     EMA・スケジューラ
scripts/                       train / evaluate / preprocess / demo 用
app.py                         Gradio デモ
```

## 8. ライセンス・謝辞

* JSUT: CC-BY-ND 4.0（静岡大学 滝口・高道研究室）
* DAC: MIT（Descript Audio Codec）／重み `parler-tts/dac_44khZ_8kbps`
* ModernBERT-ja: `sbintuitions/modernbert-ja-310m`
* Matcha-TTS（フローマッチング + MAS の設計）、Glow-TTS（MAS）に着想を得ています。

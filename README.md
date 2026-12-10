# Neo-TTS-JA — DiT + Matcha Flow-Matching + DAC + ModernBERT による日本語TTS

JSUT（日本語単一話者・約10時間）で学習した日本語音声合成モデルです。
**Matcha-TTS 系の非自己回帰構成**（テキストエンコーダ + 音素長予測 + 条件付きフローマッチング）を、
**DiT（Diffusion Transformer）** バックボーンと **DAC 44.1 kHz / 8 kbps コーデック**の潜在空間で実装し、
**ModernBERT** による感情推定で韻律を制御します。

```
 テキスト ─► pyopenjtalk 音素化 ─► TextEncoder(6層, 256d) ─► h
                                        │                   │
                                        │                   ├─► DurationPredictor(+style) ─► 音素長
                                        │                   │        （MAS の擬似正解で学習）
                                        │                   └─► Length Regulator ─► h_exp（フレーム同期, 256d）
 テキスト ─► ModernBERT(凍結) ─► 感情ヘッド ─► 感情埋め込み ─┐
                                                            ▼
 ノイズ z_T (T×128) ─► DiT 12層 (adaLN-Zero, RoPE, 位置付き cross-attn) ─► v ─► Euler 16 step ─► z_0 (T×128)
                                                                                  │
                                        DAC 44.1kHz/8kbps デコーダ（凍結 76.7M）◄─┘ PCA 逆投影 (128→1024)
                                                                                  │
                                                                             44.1 kHz 波形
```

## 1. 構成

| モジュール | 実装 | パラメータ | 学習 |
|---|---|---|---|
| テキスト前処理 | pyopenjtalk `g2p`（46 記号: 音素 + `pau` + `_q`/`_ex` 句読点記号） | — | — |
| テキストエンコーダ | Transformer 6層 / 256d / 4head | 4.9M | 学習 |
| 音素長予測 | Conv1d + GroupNorm、感情スタイルを加算（話速が感情で変わる） | 0.4M | 学習 |
| DiT | 12層 / 512d / 8head、adaLN-Zero、1D-RoPE、フレーム位置付き cross-attention | 83M | 学習 |
| 音響コーデック | **DAC 44.1kHz 8kbps**（`parler-tts/dac_44khZ_8kbps`、9 codebook、1024d、86.13 fps） | 76.7M | **凍結** |
| 感情推定 | **ModernBERT-ja-310m（凍結）** + 線形ヘッド | 310M + 0.2M | ヘッドのみ |

TTS 本体: **88.4M パラメータ**。

### 1.1 DAC 潜在の 128 次元 PCA 圧縮

DAC の量子化潜在（1024d）は 9 codebook × 10 bit ＝ 約 90 bit/フレームの情報しか持たず、
スペクトルは実質ランク 96 でした（128 次元 PCA → 逆投影 → DAC デコードで **Si-SDR 77.9 dB**、
1024d そのままのデコードと区別不能）。そこでフローマッチングは 128 次元 PCA 空間で行い、
推論時に 1024 次元へ戻してから DAC へ渡します。

* 回帰対象が 1/8、収束が速く、分散 0 のノイズ次元が損失に混ざらない
* 分散が 4 桁にわたるため正規化スケールに下限（最大分散の 1%）を設け、実質的なランク打ち切りとして働かせる
* 潜在キャッシュも 1/8

### 1.2 DiT の「フレーム位置」の扱い

潜在系列と、長さ調整でフレーム展開したテキスト特徴は**同じフレーム軸**を持ちます。
当初は cross-attention のみで対応を取っていましたが、クエリ（潜在）にもキー（テキスト）にも
絶対位置が無く、対応付けを内容類似だけに頼る状態でした。現在は

1. **潜在パッチに絶対位置（正弦波）を加算**
2. **フレーム展開テキストを patch 解像度に pool して絶対位置を加算**し、そのまま cross-attention の
   キー/バリューにする（クエリと同じ解像度・同じ位置格子）
3. **F5-TTS と同様に、フレーム展開テキストをパッチ解像度で入力へ加算**（主経路。cross-attention は補助）

としています。

### 1.3 音素長（アライメント）

音素長の正解が無いため、Matcha-TTS と同様に **MAS（Monotonic Alignment Search）** で擬似正解を作ります。
縮退（1 音素に全フレームが集中する解）を避けるため、

* **ウォームアップ 4,000 step**: モーラタイミングに基づくルールベース長（母音 1.0 / 子音 0.5 / 撥音 0.9 /
  促音 0.9 / ポーズ 2.5 の重みを総フレーム数へ配分）
* **MAS のスコアを「発話内平均を引いた cosine 類似度」**にする（グローバル成分を除去。これが無いと
  1 音素が全フレームを吸い込む解に落ちる）
* 対角バンド事前分布（σ=0.12, 重み 3.0、後半は 1.5 に半減）
* 1 音素 = 最低 1 フレーム、最大長は平均の 4 倍に制限
* **突然の切り替えを避ける**: warm-up 後 2,000 step かけて prior から MAS へ線形にブレンド
* **縮退ガード**: 1 フレーム以下の音素が 50% を超えたら、そのバッチはルールベース長にフォールバック
* 射影 `frame_proj`（潜在→テキスト特徴）を回帰で同時学習（ブートストラップ）

推論時は 0 フレームの音素が出ないよう最低 1 フレームを保証します。

### 1.4 Classifier-Free Guidance

学習時に 10% の確率でスタイル条件をゼロに落としているので、推論で CFG が使えます。
`cfg_scale > 1` で感情の強調が可能（CLI `--cfg_scale`、デモのスライダー）。

## 2. データ

* コーパス: JSUT（単一女性話者、7,696 発話、約 10 時間、48 kHz）
* ミラー: `sin2piusc/jsut_ver1.1`
* 前処理: 48 kHz → 44.1 kHz、無音トリム、ピーク -4.4 dBFS（感情ゲイン用のヘッドルーム）→ 音素化 → DAC エンコード

### 2.1 感情スタイル（弱教師あり・韻律変換）

朗読コーパスに感情ラベルは無いため、**WORLD ボコーダ**で韻律を変換して感情スタイルを作ります。

| 感情 | F0 平均 | F0 レンジ | エネルギー | 話速 |
|---|---|---|---|---|
| neutral | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| happy | ×1.10 | ×1.25 | ×1.10 | ×1.05 |
| sad | ×0.92 | ×0.70 | ×0.88 | ×0.95 |
| angry | ×1.05 | ×1.35 | ×1.32 | ×1.03 |
| surprised | ×1.18 | ×1.35 | ×1.12 | ×1.08 |

**交絡の除去**: 変換は WORLD 再合成を通るため、そのままでは「ボコーダの質感」が感情の手がかりに
なり得ます。そこで各発話について

* 原音の中立サンプル（変換なし・音質の基準）
* WORLD を通しただけの中立サンプル（`__wn`）
* WORLD + 感情変換サンプル（2 感情ぶん）

を作り、WORLD 経由の音声が中立クラスにも存在するようにしています
（感情 4 種 × 約 2,000 件、中立 約 12,200 件、計 20,343 サンプル）。
ゲインはピーク正規化で打ち消されないよう、入力側にヘッドルームを確保し、出力は減衰のみ行います。

### 2.2 ModernBERT 感情推定

* `sbintuitions/modernbert-ja-310m` を**凍結**（プーリング特徴のみ）
* ヘッド（LayerNorm → 256d → 5 クラス、約 20 万パラメータ）だけを学習
* 学習: 語彙手がかりベースのテンプレート文 12,500 + JSUT 実ドメイン文 4,000（NFKC 正規化済み）
* **注意**: この精度は弱ラベルに対するもので、意味的な感情理解ではありません。
  手書きの別表現テスト（30 文）と、JSUT 中立文での誤検出率を `scripts/eval_emotion.py` で別途評価します。

## 3. 学習

* 損失: 条件付きフローマッチング + 0.1 × 音素長 + 0.2 × アライメント射影
* AdamW (lr 1e-4, β=(0.9,0.98), wd 0.01)、warmup 4,000 + cosine、grad clip 1.0、bf16
* batch 16、60,000 step、EMA 0.9999、RTX 5090 で約 0.09 s/step（約 1.5 時間）
* チェックポイント: 1,000 step ごと。`step_*.pt` は **EMA 重み**（そのまま推論・試聴できる）、
  `last.pt` は再開用（model + optimizer + EMA）、`final.pt` は最終 EMA。

## 4. 使い方

```bash
source /venv/main/bin/activate
uv pip install -r requirements.txt

# 1) JSUT 取得（HF ミラー）
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("sin2piusc/jsut_ver1.1", repo_type="dataset",
                  allow_patterns=["data/metadata.csv", "data/*/*.wav"])
PY

# 2) 前処理（音素化 + DAC 潜在 → /dev/shm）
bash scripts/run_preprocess.sh

# 3) 潜在の PCA 圧縮（1024 → 128）
python scripts/project_latents.py

# 4) 感情ヘッド（ModernBERT は凍結）
python scripts/train_emotion.py --manifest data/manifest.jsonl --out runs/emotion

# 5) TTS 学習
bash scripts/run_train_tts.sh          # => runs/base/

# 6) 推論
python scripts/infer.py --ckpt runs/base/final.pt \
    --text "こんにちは、今日はいい天気ですね。" --emotion auto --cfg_scale 1.2 --out out.wav

# 7) デモ（Gradio, 127.0.0.1:8080）
ssh -p 36127 root@ssh6.vast.ai -L 8080:localhost:8080    # ローカル側
bash scripts/serve.sh

# 8) 評価（スペクトル・F0・長さ・ASR CER）
python scripts/evaluate.py --ckpt runs/base/final.pt --n 40
python scripts/eval_emotion.py
```

## 5. 結果

（学習完了後に追記）

## 6. 制限事項

* **単一話者**（JSUT の女性話者）。話者埋め込みは 1 エントリのダミー。
* 感情は**韻律変換による合成**であり、声色そのものの変化ではない。F0・エネルギー・話速の
  変動として現れる。実際の感情音声で学習したわけではないので、演技的な自然さは限定的。
* ModernBERT 感情推定は**テキスト表面の手がかり**（感情語・句読点）に依存する弱教師ありモデル。
  皮肉・文脈依存の感情は苦手。
* ピッチアクセント情報は使っていない（`pyopenjtalk.g2p` の音素のみ）。疑問文の上昇は
  `_q` 記号と感情推定に依存する。
* 音素長は MAS の擬似正解で学習しているため、未知語や記号の多い文では不安定になりうる。
* 絶対位置は正弦波なので、学習時の最大長（1,400 フレーム ≒ 16 秒）を大きく超える入力は未学習領域。
* 44.1 kHz で学習しているが、原音は 48 kHz をリサンプルしたもの。
* 学習データの一部が WORLD 再合成を通っているため、音質の上限は WORLD の品質に引っ張られる
  （評価で `world_*` 行として数値化）。

## 7. 構成

```
configs/jsut.yaml              学習設定
neotts/
  text.py                      音素化・語彙・モーラ重み・句読点記号
  audio.py                     WAV I/O・DAC コーデック・潜在 PCA
  codec/                       DAC 参照実装（descript-audio-codec, MIT, vendored）
  mas.py                       Monotonic Alignment Search
  models/dit.py                DiT（adaLN-Zero, RoPE, 位置付き cross-attn）
  models/tts.py                テキストエンコーダ・音素長・フローマッチング・CFG
  data/preprocess.py           JSUT → 音素 + 潜在（感情ツイン生成）
  data/prosody.py              WORLD による感情韻律変換
  data/dataset.py              データセット / collate
  emotion/                     ModernBERT 感情推定（lexicon, synth, classifier）
  infer.py                     推論ラッパ
scripts/                       train / evaluate / preprocess / demo
app.py                         Gradio デモ
```

## 8. ライセンス

* コード: MIT（`LICENSE`）
* **JSUT**: テキストは CC-BY-SA 4.0。**音声は CC ライセンスではなく**、学術研究・非商用研究・
  個人利用に限られ、再配布は不可（詳細は `NOTICE.md`）。本リポジトリに JSUT 音声は含めていません。
  学習済み重みも同様の制約を引き継ぐものとして扱ってください。
* DAC: MIT（Descript Audio Codec, `parler-tts/dac_44khZ_8kbps`）
* ModernBERT-ja: `sbintuitions/modernbert-ja-310m`（モデルカード参照）
* Matcha-TTS / Glow-TTS の設計（CFM + MAS）に着想を得ています。

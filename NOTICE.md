# Third-party components and data

## JSUT corpus (training data) — IMPORTANT

Source: JSUT (Japanese speech corpus of Saruwatari Lab, University of Tokyo),
Shinnosuke Takamichi et al.  Downloaded via the Hugging Face mirror
`sin2piusc/jsut_ver1.1`.

Licence of the **text** data (per the `LICENCE.txt` shipped with the corpus):
CC-BY-SA 4.0 (some subsets CC-BY-SA 3.0 / CC-BY 2.0).

Licence of the **audio** data (per `README_ja.txt` shipped with the corpus) is
**not** a Creative Commons licence.  The audio may be used only for

* academic research,
* non-commercial research (including research at for-profit organisations),
* personal use.

Redistribution of the audio is **not** permitted (publishing ~100 sample
sentences is tolerated).  Commercial use requires contacting the authors.
The Hugging Face mirror labels the dataset "cc-by-nd-4.0"; that label does not
reflect the corpus' own terms — the terms above take precedence.

Consequences for this repository:

* **No JSUT audio is redistributed here.**  `outputs/samples/*.wav` are
  *synthesised* audio, not corpus audio.
* The trained model weights were fitted on JSUT audio: treat them as
  research / non-commercial artefacts, and do not redistribute them as part of
  a commercial product without clearing the corpus licence with the JSUT
  authors.

## DAC — Descript Audio Codec

`neotts/codec/` contains the model definition of
https://github.com/descriptinc/descript-audio-codec (MIT licence), vendored and
trimmed of the file-I/O / `audiotools` helpers so that the released weights
(`parler-tts/dac_44khZ_8kbps`) can be loaded without `torchaudio`.
The codec weights are frozen and MIT licensed.

## ModernBERT-ja

`sbintuitions/modernbert-ja-310m` (see its model card for licence).  The
encoder is frozen; only a small classification head is trained here.

## Matcha-TTS / Glow-TTS

The design (conditional flow matching + monotonic alignment search) follows
Matcha-TTS (MIT) and Glow-TTS (MIT).  No code was copied from those projects;
the implementations in `neotts/mas.py`, `neotts/models/dit.py` and
`neotts/models/tts.py` were written for this repository.

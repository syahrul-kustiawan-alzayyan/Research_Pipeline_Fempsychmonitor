# 02 — Feature Extraction

Ekstraksi fitur untuk dua track: legacy MFCC-ZCR dan SSL embedding.

## File

| File | Fungsi |
|---|---|
| `extract_ssl.py` | Ekstrak embedding WavLM-base-plus (frozen); output per-layer mean+std → 1536 dim |
| `extract_hubert.py` | Ekstrak embedding HuBERT-base (encoder alternatif, resep identik) |
| `extract_mfcc_zcr.py` | Ekstrak 40 MFCC + delta + ZCR; input (128×121) untuk legacy CNN-BiLSTM |
| `mfcc_functionals.py` | Ekstrak MFCC functionals (mean/std/min/max) untuk baseline Logistic Regression |

## Track

### Legacy track
Input: raw audio → `extract_mfcc_zcr.py` → tensor (128×121) → training CNN-BiLSTM

### SSL track (utama)
Input: raw audio 16 kHz → `extract_ssl.py` / `extract_hubert.py` → embedding 1536 dim
(per-layer mean+std dari 12 layer Transformer WavLM, disimpan ke `.npz`)

## Output
Fitur tersimpan di `../../extracted_features/female/`

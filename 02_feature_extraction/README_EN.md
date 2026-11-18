# 02 — Feature Extraction

Feature extraction for two tracks: legacy MFCC-ZCR and SSL embeddings.

## Files

| File | Purpose |
|---|---|
| `extract_ssl.py` | Extract frozen WavLM-base-plus embeddings; per-layer mean+std output → 1536 dim |
| `extract_hubert.py` | Extract HuBERT-base embeddings (alternative encoder, identical recipe) |
| `extract_mfcc_zcr.py` | Extract 40 MFCCs + deltas + ZCR; (128×121) input tensor for legacy CNN-BiLSTM |
| `mfcc_functionals.py` | Extract MFCC functionals (mean/std/min/max) for Logistic Regression baseline |

## Tracks

### Legacy track
Input: raw audio → `extract_mfcc_zcr.py` → tensor (128×121) → CNN-BiLSTM training

### SSL track (primary)
Input: raw 16 kHz audio → `extract_ssl.py` / `extract_hubert.py` → 1536-dim embedding
(per-layer mean+std across 12 WavLM Transformer layers, saved as `.npz`)

## Output
Features stored in `../../extracted_features/female/`

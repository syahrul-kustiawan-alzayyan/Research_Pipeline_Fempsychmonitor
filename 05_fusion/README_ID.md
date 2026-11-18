# 05 — Fusion

Ablasi fusion audio-teks dan kalibrasi confident-switch yang di-deploy.

## File

| File | Fungsi |
|---|---|
| `fuse_ssl.py` | Eksperimen fusion berbagai konfigurasi (50:50, 60:40, 70:30, learned weights) |
| `fuse_textmodel.py` | Fusion dengan neural text model (DistilRoBERTa; English-only) |
| `run_fusion.py` | Runner: menjalankan semua varian fusion secara berurutan |
| `calibrate_fuse.py` | Kalibrasi temperature scaling untuk soft gate (T=5.0 di jurnal) |
| `calibrate_tau.py` | Kalibrasi threshold τ untuk gate decision |
| `calibrate_keyword.py` | Kalibrasi threshold keyword (hits ≥ 1 ditolak; hits ≥ 2 diterima) |
| `score_textemo.py` | Scoring text emotion channel (lexicon + neural) |
| `save_confrule.py` | Menyimpan confident-switch rule final yang di-deploy |

## Konfigurasi yang Diuji

| Konfigurasi | TESS | Keterangan |
|---|---|---|
| Audio-only (baseline) | 94.0% | Terbaik di acted speech |
| Text-only (lexicon) | — | Jauh di bawah audio |
| 50:50 fixed | 43.9% | Collapse karena neural text miscalibrated |
| 60:40 lexicon | 91.2% | Stabil |
| Learned weights | 88.8% | Tidak stabil (0.05–0.85) |
| Calibrated soft gate (T=5.0) | 93.9% | Aman tapi tidak unggul |
| **Confident-switch (deployed)** | **94.0%** | Tidak ada harm pada acted speech |

## Confident-Switch Rule (yang di-deploy)
```
if text_top_prob >= 0.8 AND keyword_hits >= 2:
    final = text_scores
else:
    final = audio_scores
```

## Output
Hasil tersimpan di `../../outputs/eval_ssl_fusion/`, `../../outputs/eval_ssl_fusion_tm/`

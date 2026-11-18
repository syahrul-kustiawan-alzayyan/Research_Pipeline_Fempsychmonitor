# 05 — Fusion

Audio-text fusion ablation and calibration of the deployed confident-switch.

## Files

| File | Purpose |
|---|---|
| `fuse_ssl.py` | Fusion experiments across configurations (50:50, 60:40, 70:30, learned weights) |
| `fuse_textmodel.py` | Fusion with neural text model (DistilRoBERTa; English-only) |
| `run_fusion.py` | Runner: executes all fusion variants in sequence |
| `calibrate_fuse.py` | Temperature scaling calibration for soft gate (T=5.0 in paper) |
| `calibrate_tau.py` | Threshold τ calibration for gate decisions |
| `calibrate_keyword.py` | Keyword threshold calibration (hits ≥ 1 rejected; hits ≥ 2 accepted) |
| `score_textemo.py` | Text emotion channel scoring (lexicon + neural) |
| `save_confrule.py` | Save the final deployed confident-switch rule |

## Configurations Tested

| Configuration | TESS | Notes |
|---|---|---|
| Audio-only (baseline) | 94.0% | Best on acted speech |
| Text-only (lexicon) | — | Well below audio |
| 50:50 fixed | 43.9% | Collapses due to neural text miscalibration |
| 60:40 lexicon | 91.2% | Stable |
| Learned weights | 88.8% | Unstable (0.05–0.85) |
| Calibrated soft gate (T=5.0) | 93.9% | Safe but no improvement |
| **Confident-switch (deployed)** | **94.0%** | No harm on acted speech |

## Deployed Confident-Switch Rule
```
if text_top_prob >= 0.8 AND keyword_hits >= 2:
    final = text_scores
else:
    final = audio_scores
```

## Output
Results stored in `../../outputs/eval_ssl_fusion/`, `../../outputs/eval_ssl_fusion_tm/`

# 03 — Training

Training all models reported in the paper.

## Files

| File | Purpose |
|---|---|
| `train_ssl.py` | **Primary.** Trains SSLHead (Linear 1536→256→ReLU→Dropout 0.4→6), 395K params, 3 seeds (7/42/123), 100 epochs. Also contains the legacy CNN-BiLSTM architecture. |
| `train_hubert.py` | Training with HuBERT-base encoder; identical recipe and partitions as WavLM |
| `gendermix_train.py` | Ablation adding male speakers to training data (gender ablation, Section 5) |
| `distill.py` | Knowledge distillation from SSL ensemble to MFCC student (negative result: 67.25% vs 69.67%) |
| `lr_baseline.py` | Logistic Regression baseline on MFCC functionals |
| `lr_func_eval.py` | LR baseline evaluation (0.547/0.484/0.375 on TESS/CREMA-D/RAVDESS) |

## Batch Scripts (in root)
- `run_pooled_full.bat` — pooled training across all datasets
- `run_seeds_both.bat` — training seeds 7/42/123 for both schemes
- `run_legacy_full.bat`, `run_legacy_full_seeds.bat` — legacy CNN-BiLSTM training
- `run_cremad.bat` — CREMA-D-only training

## Architecture Notes

**SSLHead (locked to checkpoint):**
```
Linear(1536 → 256) → ReLU → Dropout(0.4) → Linear(256 → 6)
Trainable params: 395,027
Encoder: WavLM-base-plus frozen (~95M params, never updated)
```

**Legacy CNN-BiLSTM:**
```
Conv1D(121→64, k=3) → BN → MaxPool
Conv1D(64→64, k=3) → BN
BiLSTM(64 units/direction)
Linear(128→64) → Dropout → Linear(64→6)
Params: 111,110 (without attention) / 177,414 (with attention)
```

## Output
Checkpoints stored in `../../outputs/ssl/` and `../../outputs/models_best/`

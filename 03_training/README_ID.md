# 03 — Training

Training semua model yang dilaporkan di jurnal.

## File

| File | Fungsi |
|---|---|
| `train_ssl.py` | **Utama.** Training SSLHead (Linear 1536→256→ReLU→Dropout 0.4→6), 395K param, 3 seed (7/42/123), 100 epoch. Juga berisi arsitektur CNN-BiLSTM legacy. |
| `train_hubert.py` | Training dengan encoder HuBERT-base; resep dan partisi identik dengan WavLM |
| `gendermix_train.py` | Ablasi penambahan speaker pria ke training (gender ablation, Section 5 jurnal) |
| `distill.py` | Knowledge distillation SSL ensemble → MFCC student (hasil negatif: 67.25% vs 69.67%) |
| `lr_baseline.py` | Logistic Regression baseline pada MFCC functionals |
| `lr_func_eval.py` | Evaluasi LR baseline (0.547/0.484/0.375 pada TESS/CREMA-D/RAVDESS) |

## Batch Script (di root)
- `run_pooled_full.bat` — training pooled semua dataset
- `run_seeds_both.bat` — training seeds 7/42/123 kedua skema
- `run_legacy_full.bat`, `run_legacy_full_seeds.bat` — training legacy CNN-BiLSTM
- `run_cremad.bat` — training khusus CREMA-D

## Catatan Arsitektur

**SSLHead (terkunci ke checkpoint):**
```
Linear(1536 → 256) → ReLU → Dropout(0.4) → Linear(256 → 6)
Trainable params: 395,027
Encoder: WavLM-base-plus frozen (~95M param, tidak diupdate)
```

**CNN-BiLSTM legacy:**
```
Conv1D(121→64, k=3) → BN → MaxPool
Conv1D(64→64, k=3) → BN
BiLSTM(64 unit/arah)
Linear(128→64) → Dropout → Linear(64→6)
Params: 111,110 (tanpa attention) / 177,414 (dengan attention)
```

## Output
Checkpoint tersimpan di `../../outputs/ssl/` dan `../../outputs/models_best/`

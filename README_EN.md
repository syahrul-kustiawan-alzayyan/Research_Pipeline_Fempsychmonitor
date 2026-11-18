# Research Pipeline — Fem-PsychMonitor SER

Research code for the paper:
**"Fem-PsychMonitor: An Android mHealth Application for Female-Focused Emotional Wellness Monitoring Using Hybrid Speech-Text Deep Learning"**

This folder contains all scripts used in the research, organised in pipeline order.
Scripts for building or revising the journal document are **not** included here.

---

## Structure

```
research_pipeline/
├── 01_preprocessing/       Dataset filtering, speaker-disjoint splits, leakage audit
├── 02_feature_extraction/  MFCC-ZCR feature extraction (legacy) and SSL embeddings
├── 03_training/            Training all models (SSL, HuBERT, CNN-BiLSTM, LR, distillation)
├── 04_evaluation/          Per-dataset, pooled, cross-gender, text, and noise evaluation
├── 05_fusion/              Audio-text fusion ablation, calibration, confident-switch
├── 06_cascade_gate/        Cascade and gating evaluation
└── 07_benchmark/           Latency benchmarks and server load testing
```

---

## Pipeline Flow

```
Datasets (CREMA-D, RAVDESS, TESS, E-SERAVD, IndoWaveSentiment)
        │
        ▼
01_preprocessing        ← female-only filter, speaker-disjoint split, leakage audit
        │
        ▼
02_feature_extraction   ← MFCC+ZCR (legacy) or WavLM/HuBERT embeddings (SSL)
        │
        ▼
03_training             ← CNN-BiLSTM (legacy), SSLHead 3-seed, HuBERT, gender ablation
        │
        ▼
04_evaluation           ← per dataset, pooled (n=2231), bootstrap CI, cross-gender
        │
        ▼
05_fusion               ← audio-text ablation, calibration, confident-switch rule
        │
        ▼
06_cascade_gate         ← on-device→server cascade, margin routing vs random
        │
        ▼
07_benchmark            ← component latency, WavLM load test, end-to-end
```

---

## Main Results (from paper)

| Model | Dataset | Accuracy |
|---|---|---|
| CNN-BiLSTM (random split) | TESS | 88.52% |
| CNN-BiLSTM (speaker-disjoint) | TESS | 28–70% |
| Frozen WavLM-base-plus + SSLHead | TESS (YAF held-out) | 94.0% |
| Frozen WavLM-base-plus + SSLHead | CREMA-D | 81.7% (95% CI 0.770–0.866) |
| Frozen WavLM-base-plus + SSLHead | Pooled (n=2231) | 75.17% |
| HuBERT-base + SSLHead | CREMA-D | 77.8% |
| LR baseline (MFCC functionals) | TESS/CREMA-D/RAVDESS | 54.7/48.4/37.5% |

---

## Notes

- Deployment model (FastAPI server) is in `../model_deploy/`
- Exploration notebooks are in `../notebooks/pipeline/`
- Training batch scripts are in root: `run_pooled_full.bat`, `run_seeds_both.bat`, etc.
- Extracted features are in `../extracted_features/female/`
- Evaluation outputs are in `../outputs/`

# Research Pipeline — Fem-PsychMonitor SER

Research code for the paper:
**"Fem-PsychMonitor: An Android mHealth System for Female Emotional Wellness Monitoring via Speaker-Disjoint Frozen SSL and Multimodal Fusion"**

This folder contains all scripts used in the research, organised in pipeline order.
Scripts for building or revising the journal document are **not** included here.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24332471.svg)](https://doi.org/10.5281/zenodo.24332471)

Released as version **v1.0.0** — Zenodo DOI [10.5281/zenodo.24332471](https://doi.org/10.5281/zenodo.24332471), concept DOI [10.5281/zenodo.24332470](https://doi.org/10.5281/zenodo.24332470).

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

## Data and Code Availability

The research code and the reproducibility artifacts for this study are released as version 1.0.0 on Zenodo ([10.5281/zenodo.24332471](https://doi.org/10.5281/zenodo.24332471); concept DOI 10.5281/zenodo.24332470), archived from the GitHub repository [syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor](https://github.com/syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor) at tag `v1.0.0`. The archive ships the split manifests and leakage-audit report, the affective lexicon with its provenance and validation results, the fusion calibration and threshold-selection records, and the per-utterance held-out predictions. It contains no audio recordings and no participant-identifiable material; the source datasets remain with their original owners and require separate access. The code is distributed under the MIT licence, except for the affective lexicon, which derives from the National Research Council Canada (NRC) Emotion and Sentiment lexicons and carries their own terms (see `LICENSE` and `05_fusion/lexicon/LEXICON_README.md`).

---

## Notes

- Deployment model (FastAPI server) is in `../model_deploy/`
- Exploration notebooks are in `../notebooks/pipeline/`
- Training batch scripts are in root: `run_pooled_full.bat`, `run_seeds_both.bat`, etc.
- Extracted features are in `../extracted_features/female/`
- Evaluation outputs are in `../outputs/`

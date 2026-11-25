# Research Pipeline - Fem-PsychMonitor SER

Research code for the paper:

**"Fem-PsychMonitor: An Android mHealth System for Female Emotional Wellness Monitoring via Speaker-Disjoint Frozen SSL and Multimodal Fusion"**

This folder contains all scripts used in the research, organised in pipeline order.
Scripts for building or revising the journal document are **not** included here.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24332471.svg)](https://doi.org/10.5281/zenodo.24332471)

Released as version **v1.1.0** - Zenodo DOI [10.5281/zenodo.24332471](https://doi.org/10.5281/zenodo.24332471), concept DOI [10.5281/zenodo.24332470](https://doi.org/10.5281/zenodo.24332470).

---

## Structure

```
research_pipeline/
├── 01_preprocessing/       Dataset filtering, speaker-disjoint split, leakage audit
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
        |
        v
01_preprocessing        female-only filter, speaker-disjoint split, leakage audit
        |
        v
02_feature_extraction   MFCC+ZCR (legacy) or WavLM/HuBERT embeddings (SSL)
        |
        v
03_training             CNN-BiLSTM (legacy), SSLHead 3-seed, HuBERT, gender ablation
        |
        v
04_evaluation           per dataset, pooled (n=2231), bootstrap CI, cross-gender
        |
        v
05_fusion               audio-text ablation, calibration, confident-switch rule
        |
        v
06_cascade_gate         cascade on-device-to-server, margin routing vs random
        |
        v
07_benchmark            latency components, WavLM load test, end-to-end
```

---

## Key Results (from the journal paper)

| Model | Dataset | Accuracy |
|-------|---------|----------|
| CNN-BiLSTM (random split) | TESS | 88.52% |
| CNN-BiLSTM (speaker-disjoint) | TESS | 28-70% |
| Frozen WavLM-base-plus + SSL head | TESS (YAF held-out) | 94.0% |
| Frozen WavLM-base-plus + SSL head | CREMA-D | 81.7% (95% CI 0.770-0.866) |
| Frozen WavLM-base-plus + SSL head | Pooled (n=2231) | 75.17% |
| HuBERT-base + SSL head | CREMA-D | 77.8% |
| LR baseline (MFCC functionals) | TESS/CREMA-D/RAVDESS | 54.7/48.4/37.5% |

---

## Data and Code Availability

Research code and reproducibility artifacts for this study are released as version 1.1.0 on Zenodo ([10.5281/zenodo.24332471](https://doi.org/10.5281/zenodo.24332471); concept DOI 10.5281/zenodo.24332470), archived from the GitHub repository [syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor](https://github.com/syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor) at tag `v1.1.0`.

The archive includes split manifests with leakage audit report, affective lexicon with provenance and validation, fusion calibration and threshold selection records, and per-utterance held-out predictions. The archive does not include audio recordings or any material that could identify participants; source datasets remain owned by their respective creators and must be accessed separately. Code is distributed under the MIT License, except the affective lexicon which originates from the NRC Emotion and Sentiment Lexicon and carries its own licence terms (see `LICENSE` and `05_fusion/lexicon/LEXICON_README.md`).

---

## Notes

- Server inference (REST API) is in `../model_deploy/`
- Exploration notebooks are in `../notebooks/pipeline/`
- Batch training scripts are at root: `run_pooled_full.bat`, `run_seeds_both.bat`, etc.
- Extracted features are in `../extracted_features/female/`
- Evaluation outputs are in `../outputs/`

---

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.
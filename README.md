# Research Pipeline - Fem-PsychMonitor SER

Research code for the paper:

**"Fem-PsychMonitor: An Android mHealth System for Female Emotional Wellness Monitoring via Speaker-Disjoint Frozen SSL and Multimodal Fusion"**

This folder contains all scripts used in the research, organised in pipeline order.
Scripts for building or revising the journal document are **not** included here.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24332470.svg)](https://doi.org/10.5281/zenodo.24332470)

Released as version **v1.2.0** - concept DOI [10.5281/zenodo.24332470](https://doi.org/10.5281/zenodo.24332470).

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
├── 07_benchmark/           Latency benchmarks and server load testing
└── 08_release/             Reproducibility artifacts cited by the manuscript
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
        |
        v
08_release              manifest, leakage audit, predictions, thresholds, bootstrap
```

---

## Key Results (from the journal paper)

| Model | Dataset | Accuracy |
|-------|---------|----------|
| CNN-BiLSTM (random split) | TESS | 88.52% |
| CNN-BiLSTM (speaker-disjoint) | TESS | 28-70% |
| Frozen WavLM-base-plus + SSL head | TESS (YAF held-out) | 94.0% |
| Frozen WavLM-base-plus + SSL head | CREMA-D | 81.7% (95% CI 0.770-0.866) |
| Frozen WavLM-base-plus + SSL head | E-SERAVD (held-out film HA3, earlier partition, n=206) | 51.5% (3-seed 50.5-52.9%) |
| Deployed pooled 6-class ensemble | E-SERAVD (held-out film TAOL, seed-7 partition, n=181) | 59.1% |
| Deployed pooled 6-class ensemble | Pooled (n=2231) | 75.17% |
| HuBERT-base + SSL head | CREMA-D | 77.8% |
| LR baseline (MFCC functionals) | TESS/CREMA-D/RAVDESS | 54.7/48.4/37.5% |

---

## Data and Code Availability

Research code and reproducibility artifacts for this study are released as version 1.2.0 on Zenodo. The
**concept DOI 10.5281/zenodo.24332470** always resolves to the latest version of the record; the version DOI of the
release that matches the manuscript is given in the Data and Code Availability section of the paper. The
archive is taken from the GitHub repository
[syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor](https://github.com/syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor) at tag `v1.2.0`.

The archive includes the canonical split manifest with a recomputed leakage audit, the per-utterance
predictions of the deployed pooled ensemble, the single-dataset E-SERAVD head predictions over three
seeds, the threshold-selection record for the confident-switch rule, the speaker-grouped bootstrap
comparisons, the affective lexicon with provenance and validation, and the fusion calibration records.

The archive does **not** include the Android application, the PHP/MySQL backend or the server inference
code, which are not part of this research-code release. It includes no audio recordings, no model
weights and no material that could identify participants; the field-study artifacts stay under access
control. Source datasets remain owned by their respective creators and must be accessed separately.
Code is distributed under the MIT License, except the affective lexicon which originates from the NRC
Emotion and Sentiment Lexicon and carries its own licence terms (see `LICENSE` and
`05_fusion/lexicon/LEXICON_README.md`).

---

## Notes

- The reproducibility artifacts cited by the manuscript are collected in `08_release/`, each with a
  short verification snippet in `08_release/README.md`.
- Two E-SERAVD partitions are in use and are distinguished by the `film_key` column of the shipped
  prediction files: the canonical seed-7 partition (held-out film `TAOL`, 181 utterances) and
  the earlier film partition (held-out film `HA3`, 206 utterances). See `08_release/README.md`.
- Exploratory notebooks, batch training drivers and the evaluation outputs live in the authors'
  working tree and are not part of this archive.

---

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.

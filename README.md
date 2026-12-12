# Research Pipeline - Fem-PsychMonitor SER

Research code for the paper:

**"Fem-PsychMonitor: An Android mHealth System for Female Emotional Wellness Monitoring via Speaker-Disjoint Frozen SSL and Multimodal Fusion"**

This folder contains all scripts used in the research, organised in pipeline order.
Scripts for building or revising the journal document are **not** included here.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24332470.svg)](https://doi.org/10.5281/zenodo.24332470)

Released as version **v1.3.0** - concept DOI [10.5281/zenodo.24332470](https://doi.org/10.5281/zenodo.24332470). Tag **v1.4.0** is a companion deposit that adds the twelve legacy MFCC retrains behind the previously empty cells of Table 6 (`07_benchmark/legacy_training_v1.4.0/`, indexed by `08_release/run_to_artifact_map_v1.4.0.csv`); no v1.3.0 number changes.

---

## Structure

```
research_pipeline/
├── 01_preprocessing/       Dataset filtering, speaker-disjoint splits, leakage audit
├── 02_feature_extraction/  MFCC-ZCR feature extraction (legacy) and SSL embeddings
├── 03_training/            Training all models (SSL, HuBERT, CNN-BiLSTM, LR, distillation)
├── 04_evaluation/          Per-dataset, pooled, cross-gender, text, and noise evaluation
├── 05_fusion/              Audio-text fusion ablation, calibration, confident-switch
├── 06_cascade_gate/        Cascade and gating evaluation, voice-activity gate
├── 07_benchmark/           Latency benchmarks and server load testing
├── 08_release/             Reproducibility artifacts cited by the manuscript
└── 09_app_server/          Deployed inference server: voice-activity gate and its tests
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
04_evaluation           per dataset, pooled, bootstrap CI, cross-gender
        |
        v
05_fusion               audio-text ablation, calibration, confident-switch rule
        |
        v
06_cascade_gate         cascade on-device-to-server, margin routing vs random, VAD gate
        |
        v
07_benchmark            latency components, WavLM load test, end-to-end
        |
        v
08_release              manifest, leakage audit, predictions, weights, thresholds, bootstrap
        |
        v
09_app_server           deployed server code: voice-activity gate, HTTP 422 behaviour
```

---

## Key Results (from the journal paper)

Canonical partition (v1.3.0). The legacy archive partition (v1.2.0) figures are
kept separately and labelled as such in `08_release/README.md`.

| Model | Dataset | Accuracy |
|-------|---------|----------|
| CNN-BiLSTM (random split) | TESS | 88.52% |
| CNN-BiLSTM (speaker-disjoint) | TESS | 28-70% |
| Frozen WavLM-base-plus + SSL head | TESS (YAF held-out) | 94.0% |
| Frozen WavLM-base-plus + SSL head | CREMA-D | 81.7% (95% CI 0.770-0.866) |
| Frozen WavLM-base-plus + SSL head | E-SERAVD (held-out film HA3, n=206) | 51.5% (3-seed 50.5-52.9%) |
| Deployed pooled 6-class ensemble | Pooled, canonical partition (n=2256) | **84.71%** |
| Deployed pooled 6-class ensemble | E-SERAVD (held-out film HA3, canonical, n=206) | 52.91% |
| Deployed pooled 4-emotion ensemble | Pooled, no E-SERAVD (n=1366) | **94.88%** |
| Deployed pooled 6-class ensemble | Pooled, legacy archive partition (n=2231) | 75.17% |
| HuBERT-base + SSL head | CREMA-D | 77.8% |
| LR baseline (MFCC functionals) | TESS/CREMA-D/RAVDESS | 54.7/48.4/37.5% |

The canonical and legacy pooled figures are **not** comparable: the two
partitions hold out different speaker and film keys.
`08_release/partition_cross_contamination_demo_v1.3.0.json` shows what happens
when they are mixed, and is kept as a warning rather than a result.

---

## Data and Code Availability

Research code and reproducibility artifacts for this study are released as version 1.3.0 on Zenodo. The
**concept DOI 10.5281/zenodo.24332470** always resolves to the latest version of the record; the version DOI of the
release that matches the manuscript is given in the Data and Code Availability section of the paper. The
archive is taken from the GitHub repository
[syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor](https://github.com/syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor) at tag `v1.3.0`.

The archive includes the canonical split manifest and a second TESS direction, a recomputed leakage audit for
both, the per-utterance predictions of the deployed pooled ensembles, the single-dataset head predictions for
every corpus over three seeds, the deployed model weights, the threshold-selection record for the confident-switch
rule, the speaker-grouped bootstrap comparisons, the affective lexicon with provenance and validation, the fusion
calibration records, and the deployed server inference path with its voice-activity gate and the tests that
verify the HTTP 422 rejection behaviour.

The archive does **not** include the Android client or the PHP/MySQL backend. It includes no audio recordings, no
participant-identifiable material, and no extracted feature archives; the field-study artifacts stay under access
control. Source datasets remain owned by their respective creators and must be accessed separately.
Code is distributed under the MIT License, except the affective lexicon which originates from the NRC
Emotion and Sentiment Lexicon and carries its own licence terms (see `LICENSE` and
`05_fusion/lexicon/LEXICON_README.md`).

---

## Notes

- The reproducibility artifacts cited by the manuscript are collected in `08_release/`, each with a
  short verification snippet in `08_release/README.md`. `08_release/run_to_artifact_map_v1.3.0.csv`
  maps every reported number to its backing file and to the command that recomputes it.
- **v1.3.0 uses the canonical partition.** The v1.2.0 files are the legacy archive partition and are
  kept, clearly labelled, so the legacy figures remain auditable.
- Two E-SERAVD held-out films appear across the releases: `HA3` (206 utterances, canonical partition) and
  `TAOL` (181 utterances, legacy archive partition). The `film_key` column of the shipped prediction files
  names the held-out film so the two can never be confused.
- Exploratory notebooks, batch training drivers and the evaluation outputs live in the authors'
  working tree and are not part of this archive.

---

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.

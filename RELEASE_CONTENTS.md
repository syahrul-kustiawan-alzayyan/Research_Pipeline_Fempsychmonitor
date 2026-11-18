# Release contents — v1.0.0

This file lists exactly what is included in the versioned release, so a
reviewer can locate each artifact referenced in the manuscript without
guessing a path.

## Pipeline

| Path | Stage |
|---|---|
| `01_preprocessing/` | dataset filtering, seed-7 speaker- and film-disjoint split, split verification |
| `02_feature_extraction/` | MFCC-ZCR legacy features, WavLM / HuBERT embeddings |
| `03_training/` | legacy CNN-BiLSTM, frozen WavLM-base-plus and HuBERT encoders, three-seed ensemble, gender ablation |
| `04_evaluation/` | per-dataset and pooled evaluation, bootstrap confidence intervals, cross-gender and text-channel evaluation |
| `05_fusion/` | audio-text fusion ablation, calibration, confident-switch rule |
| `06_cascade_gate/` | on-device to server cascade, margin routing versus random routing |
| `07_benchmark/` | component latency, WavLM load test, end-to-end timing |

## Reproducibility artifacts

| Path | Artifact | Rows / size |
|---|---|---|
| `01_preprocessing/splits/train.csv` | training manifest, one row per utterance | 4,680 |
| `01_preprocessing/splits/val.csv` | validation manifest | 849 |
| `01_preprocessing/splits/test.csv` | held-out test manifest | 2,231 |
| `01_preprocessing/splits/split_indices.json` | per-corpus speaker / film keys per split, seed, fractions, recorded limitations | — |
| `01_preprocessing/splits/split_report.json` | leakage audit: key overlap per partition pair, class and corpus distribution | — |
| `01_preprocessing/splits/README.md` | how the split is built, key-level partition table, TESS note | — |
| `01_preprocessing/check_split.py` | split verification script | — |
| `04_evaluation/heldout_predictions/per_sample_predictions_pooled.csv` | per-utterance held-out predictions and confidences, pooled test set | 2,231 |
| `04_evaluation/heldout_predictions/per_sample_predictions_TESS.csv` | per-utterance held-out predictions and confidences, TESS | 1,200 |
| `04_evaluation/speaker_grouped_bootstrap.json` | speaker-grouped bootstrap results | — |
| `04_evaluation/speaker_bootstrap.json` | speaker bootstrap results | — |
| `04_evaluation/ssl_fusion_speaker_bootstrap.json` | speaker bootstrap for the SSL plus lexicon fusion | — |
| `05_fusion/lexicon/lexicon_meta.json` | lexicon v1 term counts per class, selection rule, matching rule | — |
| `05_fusion/lexicon/en.json` | English single-emotion terms, 1,907 entries | — |
| `05_fusion/lexicon/id.json` | Indonesian single-emotion terms, 1,802 entries | — |
| `05_fusion/lexicon/LEXICON_README.md` | provenance, validation results, licensing notes | — |
| `05_fusion/fusion_records/confrule_keyword.json` | confident-switch rule record: threshold, fired counts, precision | — |
| `05_fusion/fusion_records/calibrated_keyword.json` | keyword-channel temperature and fusion calibration per corpus | — |
| `05_fusion/fusion_records/calibrated.json` | text-channel temperature and fusion calibration per corpus | — |

## Metadata

| Path | Purpose |
|---|---|
| `.zenodo.json` | Zenodo deposit metadata for this release |
| `CITATION.cff` | citation metadata for GitHub's Cite feature |
| `LICENSE` | MIT for the source code, plus the third-party data notice for the lexicon files |

## What is not distributed

- No audio recordings from any corpus.
- No participant-identifiable material. The field study artifacts stay under
  access control.
- No model weights and no extracted feature archives.

## Verification

`01_preprocessing/splits/split_report.json` records zero key overlap for the
train-validation, train-test and validation-test pairs, and the key-level
partition is:

| Corpus | train | val | test |
|---|---|---|---|
| CREMA-D | 28 speakers | 6 | 9 |
| RAVDESS | 8 actors | 2 | 2 |
| E-SERAVD | 4 films | 1 | 1 |
| IndoWaveSentiment | 3 actors | 1 | 1 |
| TESS | 1 speaker | 0 | 1 |

TESS contributes only two speakers, so one speaker can be held out and the
held-out set is a single speaker. Speaker-level confidence intervals on TESS
are therefore not significant; the manuscript records this as a limitation.
`01_preprocessing/splits/README.md` states which direction produced a given
TESS number.

# Release contents - v1.2.0

This file lists exactly what is included in the versioned release, so a reviewer can locate
each artifact referenced in the manuscript without guessing a path.

## Pipeline stages

| Path | Stage |
|---|---|
| `01_preprocessing/` | dataset filtering, seed-7 speaker- and film-disjoint split, split verification |
| `02_feature_extraction/` | MFCC-ZCR legacy features, WavLM / HuBERT embeddings |
| `03_training/` | legacy CNN-BiLSTM, frozen WavLM-base-plus and HuBERT encoders, three-seed ensemble, gender ablation |
| `04_evaluation/` | per-dataset and pooled evaluation, bootstrap confidence intervals, cross-gender and text-channel evaluation |
| `05_fusion/` | audio-text fusion ablation, calibration, confident-switch rule |
| `06_cascade_gate/` | on-device to server cascade, margin routing versus random routing, voice-activity-gate non-speech test |
| `07_benchmark/` | component latency, WavLM load test, end-to-end timing |
| `08_release/` | reproducibility artifacts cited by the manuscript |

## Reproducibility artifacts (`08_release/`)

| File | Bytes | Purpose |
|---|---|---|
| `08_release/README.md` | 4,010 | artifact guide, partition note and verification snippets |
| `08_release/deployed_pooled_ensemble_test_predictions.csv` | 407,975 | deployed pooled 6-class ensemble predictions (2,231 rows, accuracy 0.7517) |
| `08_release/leakage_audit_v1.2.0.json` | 4,710 | recomputed key-overlap audit and per-corpus key inventory |
| `08_release/single_head_E-SERAVD_heldout_predictions_seed123.csv` | 28,038 | single-dataset E-SERAVD head, seed 123 (206 rows, 0.5291) |
| `08_release/single_head_E-SERAVD_heldout_predictions_seed42.csv` | 28,034 | single-dataset E-SERAVD head, seed 42 (206 rows, 0.5049) |
| `08_release/single_head_E-SERAVD_heldout_predictions_seed7.csv` | 28,026 | single-dataset E-SERAVD head, seed 7 (206 rows, 0.5097) |
| `08_release/speaker_bootstrap_v1.0.csv` | 1,565 | speaker-grouped bootstrap comparisons with 95% intervals |
| `08_release/split_manifest_v1.2.0.csv` | 696,824 | canonical seed-7 partition, one row per utterance (7,760 rows) |
| `08_release/threshold_selection_v1.0.csv` | 1,392 | deployed thresholds with the data each was selected on |

## Full file inventory

| Path | Bytes |
|---|---|
| `.zenodo.json` | 4,796 |
| `01_preprocessing/README.md` | 1,303 |
| `01_preprocessing/README_EN.md` | 1,318 |
| `01_preprocessing/README_ID.md` | 1,303 |
| `01_preprocessing/check_split.py` | 525 |
| `01_preprocessing/cross_gender_multisplit.py` | 7,606 |
| `01_preprocessing/decide_normalisation.py` | 5,060 |
| `01_preprocessing/extract_male.py` | 2,262 |
| `01_preprocessing/frozen_val_test.py` | 4,560 |
| `01_preprocessing/inventory_crossgender.py` | 2,163 |
| `01_preprocessing/recompute_test_features.py` | 5,815 |
| `01_preprocessing/split_indices.json` | 2,958 |
| `01_preprocessing/split_report.json` | 1,039 |
| `01_preprocessing/splits/README.md` | 2,417 |
| `01_preprocessing/splits/split_indices.json` | 2,958 |
| `01_preprocessing/splits/split_report.json` | 1,039 |
| `01_preprocessing/splits/test.csv` | 374,609 |
| `01_preprocessing/splits/train.csv` | 812,644 |
| `01_preprocessing/splits/val.csv` | 151,487 |
| `01_preprocessing/tess_reverse.py` | 1,273 |
| `02_feature_extraction/README.md` | 908 |
| `02_feature_extraction/README_EN.md` | 925 |
| `02_feature_extraction/README_ID.md` | 908 |
| `02_feature_extraction/extract_hubert.py` | 4,960 |
| `02_feature_extraction/extract_mfcc_zcr.py` | 11,659 |
| `02_feature_extraction/extract_ssl.py` | 4,825 |
| `02_feature_extraction/mfcc_functionals.py` | 3,350 |
| `03_training/README.md` | 1,588 |
| `03_training/README_EN.md` | 1,609 |
| `03_training/README_ID.md` | 1,588 |
| `03_training/cremad_warmstart_ft (2).json` | 3,475 |
| `03_training/distill.py` | 7,537 |
| `03_training/gendermix_train.py` | 1,592 |
| `03_training/lr_baseline.py` | 1,612 |
| `03_training/lr_func_eval.py` | 1,924 |
| `03_training/train_contemporary_baseline.py` | 8,516 |
| `03_training/train_hubert.py` | 16,188 |
| `03_training/train_legacy_compare.py` | 10,518 |
| `03_training/train_ssl.py` | 15,841 |
| `03_training/train_ssl_aux_compare.py` | 10,051 |
| `03_training/train_ssl_compare.py` | 8,067 |
| `04_evaluation/README.md` | 1,644 |
| `04_evaluation/README_EN.md` | 1,657 |
| `04_evaluation/README_ID.md` | 1,644 |
| `04_evaluation/bootstrap_attention_compare.py` | 3,723 |
| `04_evaluation/bootstrap_baseline_vs_wavlm.py` | 3,090 |
| `04_evaluation/bootstrap_cremad.py` | 1,987 |
| `04_evaluation/bootstrap_speaker_grouped.py` | 2,028 |
| `04_evaluation/bootstrap_wavlm_hubert.py` | 3,063 |
| `04_evaluation/check_seed_acc.py` | 321 |
| `04_evaluation/check_wh_comparison.py` | 759 |
| `04_evaluation/cross_gender_test.py` | 10,480 |
| `04_evaluation/eval_pooled_full.py` | 3,635 |
| `04_evaluation/explicit_text_eval.py` | 4,640 |
| `04_evaluation/heldout_predictions/README.md` | 2,680 |
| `04_evaluation/heldout_predictions/per_sample_predictions_TESS.csv` | 242,908 |
| `04_evaluation/heldout_predictions/per_sample_predictions_pooled.csv` | 455,604 |
| `04_evaluation/id_text_eval.py` | 3,526 |
| `04_evaluation/meld_text_eval.py` | 2,561 |
| `04_evaluation/noise_robust.py` | 4,057 |
| `04_evaluation/run_single_dataset.py` | 12,157 |
| `04_evaluation/speaker_bootstrap.json` | 1,322 |
| `04_evaluation/speaker_bootstrap.py` | 2,211 |
| `04_evaluation/speaker_grouped_bootstrap.json` | 7,062 |
| `04_evaluation/ssl_fusion_speaker_bootstrap.json` | 2,513 |
| `04_evaluation/stats_tests.py` | 4,220 |
| `04_evaluation/summarize_pooled.py` | 1,499 |
| `04_evaluation/summarize_seeds.py` | 2,484 |
| `05_fusion/README.md` | 1,552 |
| `05_fusion/README_EN.md` | 1,518 |
| `05_fusion/README_ID.md` | 1,552 |
| `05_fusion/calibrate_fuse.py` | 2,912 |
| `05_fusion/calibrate_keyword.py` | 2,420 |
| `05_fusion/calibrate_tau.py` | 1,866 |
| `05_fusion/fuse_ssl.py` | 5,565 |
| `05_fusion/fuse_textmodel.py` | 3,530 |
| `05_fusion/fusion_records/calibrated.json` | 470 |
| `05_fusion/fusion_records/calibrated_keyword.json` | 499 |
| `05_fusion/fusion_records/confrule_keyword.json` | 471 |
| `05_fusion/lexicon/LEXICON_README.md` | 3,353 |
| `05_fusion/lexicon/en.json` | 27,510 |
| `05_fusion/lexicon/id.json` | 28,371 |
| `05_fusion/lexicon/lexicon_meta.json` | 1,966 |
| `05_fusion/run_fusion.py` | 12,181 |
| `05_fusion/save_confrule.py` | 643 |
| `05_fusion/score_textemo.py` | 2,681 |
| `06_cascade_gate/README.md` | 1,015 |
| `06_cascade_gate/README_EN.md` | 1,028 |
| `06_cascade_gate/README_ID.md` | 1,015 |
| `06_cascade_gate/cascade_eval.py` | 4,346 |
| `06_cascade_gate/cascade_vs_random.py` | 1,893 |
| `06_cascade_gate/gate_cov.py` | 1,604 |
| `06_cascade_gate/gated_eval.py` | 2,408 |
| `06_cascade_gate/vad_nonspeech_test.py` | 6,838 |
| `06_cascade_gate/vad_results.json` | 34,914 |
| `07_benchmark/README.md` | 1,094 |
| `07_benchmark/README_EN.md` | 1,064 |
| `07_benchmark/README_ID.md` | 1,094 |
| `07_benchmark/bench_e2e.py` | 4,039 |
| `07_benchmark/bench_latency.py` | 5,308 |
| `07_benchmark/bootstrap_results/attn_vs_noattn_bootstrap.json` | 136 |
| `07_benchmark/bootstrap_results/logreg_vs_wavlm_bootstrap.json` | 135 |
| `07_benchmark/bootstrap_results/pooled_bootstrap.json` | 1,158 |
| `07_benchmark/bootstrap_results/rf_vs_wavlm_bootstrap.json` | 135 |
| `07_benchmark/bootstrap_results/wavlm_vs_hubert_bootstrap.json` | 138 |
| `07_benchmark/contemporary_baseline/baseline_summary.json` | 7,779 |
| `07_benchmark/contemporary_baseline/logreg_test_preds_seed123.csv` | 48,005 |
| `07_benchmark/contemporary_baseline/logreg_test_preds_seed42.csv` | 48,005 |
| `07_benchmark/contemporary_baseline/logreg_test_preds_seed7.csv` | 48,005 |
| `07_benchmark/contemporary_baseline/rf_test_preds_seed123.csv` | 48,005 |
| `07_benchmark/contemporary_baseline/rf_test_preds_seed42.csv` | 48,005 |
| `07_benchmark/contemporary_baseline/rf_test_preds_seed7.csv` | 48,005 |
| `07_benchmark/latency.json` | 399 |
| `07_benchmark/legacy_training/attn_metrics_seed123.json` | 877 |
| `07_benchmark/legacy_training/attn_metrics_seed42.json` | 878 |
| `07_benchmark/legacy_training/attn_metrics_seed7.json` | 867 |
| `07_benchmark/legacy_training/no_attn_metrics_seed123.json` | 878 |
| `07_benchmark/legacy_training/no_attn_metrics_seed42.json` | 877 |
| `07_benchmark/legacy_training/no_attn_metrics_seed7.json` | 843 |
| `07_benchmark/loadtest_wavlm.py` | 3,390 |
| `07_benchmark/merge_loadtest.py` | 1,359 |
| `07_benchmark/ssl_training/hubert_cremad_summary.json` | 566 |
| `07_benchmark/ssl_training/hubert_test_preds_seed123.csv` | 100,254 |
| `07_benchmark/ssl_training/hubert_test_preds_seed42.csv` | 101,010 |
| `07_benchmark/ssl_training/hubert_test_preds_seed7.csv` | 101,038 |
| `07_benchmark/ssl_training/wavlm_cremad_summary.json` | 566 |
| `07_benchmark/ssl_training/wavlm_test_preds_seed123.csv` | 101,176 |
| `07_benchmark/ssl_training/wavlm_test_preds_seed42.csv` | 101,383 |
| `07_benchmark/ssl_training/wavlm_test_preds_seed7.csv` | 101,066 |
| `07_benchmark/vad_test/vad_results.json` | 34,914 |
| `08_release/README.md` | 4,010 |
| `08_release/deployed_pooled_ensemble_test_predictions.csv` | 407,975 |
| `08_release/leakage_audit_v1.2.0.json` | 4,710 |
| `08_release/single_head_E-SERAVD_heldout_predictions_seed123.csv` | 28,038 |
| `08_release/single_head_E-SERAVD_heldout_predictions_seed42.csv` | 28,034 |
| `08_release/single_head_E-SERAVD_heldout_predictions_seed7.csv` | 28,026 |
| `08_release/speaker_bootstrap_v1.0.csv` | 1,565 |
| `08_release/split_manifest_v1.2.0.csv` | 696,824 |
| `08_release/threshold_selection_v1.0.csv` | 1,392 |
| `CITATION.cff` | 1,697 |
| `LICENSE` | 1,939 |
| `README.md` | 5,428 |
| `README_EN.md` | 5,428 |
| `README_ID.md` | 5,325 |
| `RELEASE_CONTENTS.md` | 4,202 |

## Not included

- No audio recordings from any corpus.
- No participant-identifiable material. The field study artifacts stay under access control.
- No model weights and no extracted feature archives.
- **No application source.** The Android client, the PHP/MySQL backend and the server
  inference code are not part of this research-code release.

## Verification

`08_release/leakage_audit_v1.2.0.json` records zero key overlap for the train-validation,
train-test and validation-test pairs, and the key-level partition is:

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
TESS number, and `08_release/README.md` states which partition produced each
E-SERAVD cross-film number.

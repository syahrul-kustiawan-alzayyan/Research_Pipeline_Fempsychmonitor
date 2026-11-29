# Release contents - v1.3.0

This file lists exactly what is included in the versioned release, so a reviewer can locate
each artifact referenced in the manuscript without guessing a path.

Generated 2026-11-29 from the working tree.

## Pipeline stages

| Path | Stage |
|---|---|
| `01_preprocessing/` | dataset filtering, seed-7 speaker- and film-disjoint split, split verification |
| `02_feature_extraction/` | MFCC-ZCR legacy features, WavLM / HuBERT embeddings |
| `03_training/` | legacy CNN-BiLSTM, frozen WavLM-base-plus and HuBERT encoders, three-seed ensemble, gender ablation, canonical-partition training script, checkpoint evaluation script |
| `04_evaluation/` | per-dataset and pooled evaluation, bootstrap confidence intervals, cross-gender and text-channel evaluation |
| `05_fusion/` | audio-text fusion ablation, calibration, confident-switch rule |
| `06_cascade_gate/` | on-device to server cascade, margin routing versus random routing, voice-activity-gate non-speech test and its re-validation with the deployed gate module |
| `07_benchmark/` | component latency, WavLM load test, end-to-end timing |
| `08_release/` | reproducibility artifacts cited by the manuscript |
| `09_app_server/` | deployed FastAPI inference server: voice-activity gate, HTTP 422 behaviour and its tests |

## Reproducibility artifacts

| File | Purpose |
|---|---|
| `08_release/README.md` | artifact guide, partition note and verification snippets |
| `08_release/run_to_artifact_map_v1.3.0.csv` | every reported number mapped to its backing file and recompute command |
| `08_release/split_manifest_v1.3.0.csv` | canonical partition, one row per utterance (7,760 rows) with partition_id and film_key |
| `08_release/split_manifest_v1.3.0_tess_flip.csv` | second TESS direction: OAF speaker held out instead of YAF |
| `08_release/leakage_audit_v1.3.0.json` | recomputed key-overlap audit for both partitions |
| `08_release/deployed_pooled_ensemble_test_predictions_v1.3.0.csv` | deployed pooled 6-class ensemble on the canonical partition (2,256 rows, accuracy 0.8471) |
| `08_release/deployed_pooled_emo4_ensemble_test_predictions_v1.3.0.csv` | deployed pooled 4-emotion ensemble (1,366 rows, accuracy 0.9488) |
| `08_release/canonical_ensemble_summary_v1.3.0.json` | per-seed accuracy, 3-seed mean and standard deviation, per-corpus accuracy |
| `08_release/single_head_TESS_heldout_YAF_predictions_seed{7,42,123}.csv` | TESS cross-speaker, YAF speaker held out (1,200 rows) |
| `08_release/single_head_TESS_heldout_OAF_predictions_seed{7,42,123}.csv` | TESS cross-speaker, OAF speaker held out (1,200 rows) |
| `08_release/single_head_CREMA-D_heldout_predictions_seed{7,42,123}.csv` | CREMA-D speaker-disjoint holdout (738 rows) |
| `08_release/single_head_RAVDESS_heldout_predictions_seed{7,42,123}.csv` | RAVDESS speaker-disjoint holdout (88 rows) |
| `08_release/single_head_E-SERAVD_heldout_predictions_seed{7,42,123}.csv` | E-SERAVD cross-film holdout, film HA3 (206 rows) |
| `08_release/single_head_IndoWaveSentiment_heldout_predictions_seed{7,42,123}.csv` | IndoWaveSentiment actor-disjoint holdout (24 rows) |
| `08_release/single_head_predictions_index_v1.3.0.json` | schema and per-run index of the shipped prediction files |
| `08_release/model_weights_canonical_v1.3.0/` | deployed head weights: three checkpoints plus the feature scaler |
| `08_release/partition_cross_contamination_demo_v1.3.0.json` | cross-partition contamination demonstration (warning, not a performance figure) |
| `08_release/speaker_bootstrap_v1.0.csv` | speaker-grouped bootstrap comparisons with 95% intervals |
| `08_release/threshold_selection_v1.0.csv` | deployed thresholds with the data each was selected on |
| `08_release/split_manifest_v1.2.0.csv` | LEGACY archive partition (different keys), kept for audit only |
| `08_release/leakage_audit_v1.2.0.json` | LEGACY archive partition audit, kept for audit only |
| `08_release/deployed_pooled_ensemble_test_predictions.csv` | LEGACY archive partition ensemble (2,231 rows, 0.7517), kept for audit only |
| `09_app_server/vad_gate.py` | the voice-activity gate rule and thresholds |
| `09_app_server/server_ssl.py` | deployed inference server applying the gate before inference and transcription |
| `09_app_server/test_server_gate_http.py` | HTTP-level test of the 422 rejection behaviour |
| `09_app_server/server_gate_http_test.json` | result of that test (8 cases, 0 failures) |
| `09_app_server/vad_gate_server_validation.json` | 75-signal battery re-run with the deployed gate module (0 decision differences) |

## Full file inventory

| Path | Bytes |
|---|---|
| `.gitignore` | 331 |
| `.zenodo.json` | 6,013 |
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
| `03_training/eval_checkpoints_on_split.py` | 4,068 |
| `03_training/gendermix_train.py` | 1,592 |
| `03_training/lr_baseline.py` | 1,612 |
| `03_training/lr_func_eval.py` | 1,924 |
| `03_training/train_contemporary_baseline.py` | 8,516 |
| `03_training/train_hubert.py` | 16,188 |
| `03_training/train_legacy_compare.py` | 10,518 |
| `03_training/train_ssl.py` | 15,841 |
| `03_training/train_ssl_aux_compare.py` | 10,051 |
| `03_training/train_ssl_canonical.py` | 18,648 |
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
| `06_cascade_gate/test_vad_gate_server.py` | 6,224 |
| `06_cascade_gate/vad_gate.py` | 3,509 |
| `06_cascade_gate/vad_gate_server_validation.json` | 40,350 |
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
| `08_release/README.md` | 7,436 |
| `08_release/build_canonical_ensembles.py` | 5,639 |
| `08_release/build_partition_contamination_demo.py` | 3,376 |
| `08_release/build_release_v130.py` | 7,763 |
| `08_release/build_run_to_artifact_map.py` | 8,286 |
| `08_release/build_single_head_predictions.py` | 4,603 |
| `08_release/build_tess_flip_ensemble.py` | 3,381 |
| `08_release/build_tess_flip_splits.py` | 1,049 |
| `08_release/canonical_ensemble_summary_tess_flip_v1.3.0.json` | 606 |
| `08_release/canonical_ensemble_summary_v1.3.0.json` | 3,279 |
| `08_release/deployed_pooled_emo4_ensemble_test_predictions_v1.3.0.csv` | 183,093 |
| `08_release/deployed_pooled_ensemble_test_predictions.csv` | 407,975 |
| `08_release/deployed_pooled_ensemble_test_predictions_tess_flip_v1.3.0.csv` | 329,076 |
| `08_release/deployed_pooled_ensemble_test_predictions_v1.3.0.csv` | 348,968 |
| `08_release/leakage_audit_v1.2.0.json` | 4,710 |
| `08_release/leakage_audit_v1.3.0.json` | 10,422 |
| `08_release/model_weights_canonical_v1.3.0/best_seed123.pt` | 1,582,800 |
| `08_release/model_weights_canonical_v1.3.0/best_seed42.pt` | 1,582,789 |
| `08_release/model_weights_canonical_v1.3.0/best_seed7.pt` | 1,582,778 |
| `08_release/model_weights_canonical_v1.3.0/scaler.npz` | 144,453 |
| `08_release/partition_cross_contamination_demo_v1.3.0.json` | 2,671 |
| `08_release/run_to_artifact_map_v1.3.0.csv` | 13,637 |
| `08_release/single_head_CREMA-D_heldout_predictions_seed123.csv` | 103,151 |
| `08_release/single_head_CREMA-D_heldout_predictions_seed42.csv` | 103,229 |
| `08_release/single_head_CREMA-D_heldout_predictions_seed7.csv` | 103,231 |
| `08_release/single_head_E-SERAVD_heldout_predictions_seed123.csv` | 33,361 |
| `08_release/single_head_E-SERAVD_heldout_predictions_seed42.csv` | 33,372 |
| `08_release/single_head_E-SERAVD_heldout_predictions_seed7.csv` | 33,375 |
| `08_release/single_head_IndoWaveSentiment_heldout_predictions_seed123.csv` | 4,140 |
| `08_release/single_head_IndoWaveSentiment_heldout_predictions_seed42.csv` | 4,140 |
| `08_release/single_head_IndoWaveSentiment_heldout_predictions_seed7.csv` | 4,149 |
| `08_release/single_head_RAVDESS_heldout_predictions_seed123.csv` | 16,614 |
| `08_release/single_head_RAVDESS_heldout_predictions_seed42.csv` | 16,630 |
| `08_release/single_head_RAVDESS_heldout_predictions_seed7.csv` | 16,624 |
| `08_release/single_head_TESS_heldout_OAF_predictions_seed123.csv` | 172,524 |
| `08_release/single_head_TESS_heldout_OAF_predictions_seed42.csv` | 172,442 |
| `08_release/single_head_TESS_heldout_OAF_predictions_seed7.csv` | 172,583 |
| `08_release/single_head_TESS_heldout_YAF_predictions_seed123.csv` | 172,047 |
| `08_release/single_head_TESS_heldout_YAF_predictions_seed42.csv` | 171,944 |
| `08_release/single_head_TESS_heldout_YAF_predictions_seed7.csv` | 171,990 |
| `08_release/single_head_predictions_index_v1.3.0.json` | 3,618 |
| `08_release/speaker_bootstrap_v1.0.csv` | 1,565 |
| `08_release/split_manifest_v1.2.0.csv` | 696,824 |
| `08_release/split_manifest_v1.3.0.csv` | 836,242 |
| `08_release/split_manifest_v1.3.0_tess_flip.csv` | 913,842 |
| `08_release/threshold_selection_v1.0.csv` | 1,392 |
| `09_app_server/README.md` | 2,661 |
| `09_app_server/server_gate_http_test.json` | 5,512 |
| `09_app_server/server_ssl.py` | 7,524 |
| `09_app_server/test_server_gate_http.py` | 6,667 |
| `09_app_server/vad_gate.py` | 3,509 |
| `09_app_server/vad_gate_server_validation.json` | 40,350 |
| `CITATION.cff` | 1,697 |
| `Jurnal_FemPsychMonitor_EN_15_clean_rev19.docx` | 1,048,850 |
| `LICENSE` | 1,939 |
| `README.md` | 6,534 |
| `README_EN.md` | 6,534 |
| `README_ID.md` | 6,361 |
| `TESTING_SUMMARY.md` | 4,977 |
| `build_release_contents.py` | 6,383 |
| `response_letter.md` | 22,273 |

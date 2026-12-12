# Release artifacts (v1.3.0)

Reproducibility artifacts referenced by the manuscript, collected in one folder so a
reviewer can locate each reported number without guessing a path.

`run_to_artifact_map_v1.3.0.csv` is the index: it lists every reported number, the
file that backs it, and the exact command that recomputes it.

## v1.4.0 companion deposit: the twelve legacy retrains

Tag **v1.4.0** is a companion deposit to v1.3.0, not a new partition. It holds the
legacy MFCC retrains that fill the cells of Table 6 which carried no
partition-matched value in the v1.3.0 release. Each run uses the recipe of the
original legacy track (`07_benchmark/legacy_training_v1.4.0/README.md`: SERNet,
50 epochs, Adam 3e-4, weight decay 2e-4, label smoothing 0.1, batch 256,
class-balanced oversampling, per-batch SNR 12-20 dB noise, SpecAugment, early
stopping on the validation partition), seeds 7/42/123, and one GPU generation
(NVIDIA Tesla T4, `device=cuda`).

Pools are trained per partition generation and must not be mixed: `*_archive`
runs use the v1.2.0 key assignment, `*_canon` runs the v1.3.0 canonical
assignment. `run_to_artifact_map_v1.4.0.csv` lists the manuscript location, the
reported value, the folder and a recomputation command for each of the twelve
runs; every listed number can be recomputed from the deposited per-utterance
predictions without retraining.

| Table 6 row | Column | Reported (acc / macro-F1) | Folder |
|---|---|---|---|
| TESS OAF held out | legacy + attn | 0.6258 / 0.5711 (n=1200) | `fill_tess_oaf_no_transformer` |
| TESS OAF held out | legacy + attn | 0.6142 / 0.5382 (n=1200) | `fill_tess_oaf_full` |
| CREMA-D 6 emotions | legacy + attn | 0.5650 / 0.5624 (n=738) | `fill_cremad_legacy_no_transformer` |
| CREMA-D 6 emotions | legacy + attn | 0.5655 / 0.5597 (n=738) | `fill_cremad_legacy_full` |
| E-SERAVD cross-film TAOL | legacy + attn | 0.3831 / 0.2153 (n=181) | `fill_eseravd_taol_no_transformer` |
| E-SERAVD cross-film TAOL | legacy + attn | 0.3849 / 0.2182 (n=181) | `fill_eseravd_taol_full` |
| Pooled acted 4-emo | legacy + attn | 0.7016 / 0.6967 (n=1366) | `fill_pool4_legacy_no_transformer` |
| Pooled acted 4-emo | legacy + attn | 0.6401 / 0.6307 (n=1366) | `fill_pool4_legacy_full` |
| Pooled acted 4-emo | legacy + attn | 0.6986 / 0.6810 (n=1366) | `fill_pool4_canon_no_transformer` |
| Pooled acted 4-emo | legacy + attn | 0.6791 / 0.6580 (n=1366) | `fill_pool4_canon_full` |
| Pooled joint 6-class | legacy + attn | 0.5275 / 0.5183 (n=2256) | `fill_pool6_canon_no_transformer` |
| Pooled joint 6-class | legacy + attn | 0.5795 / 0.5713 (n=2256) | `fill_pool6_canon_full` |

The pooled six-class canonical run was executed twice, on two independent GPU
sessions with the same seeds, and the two runs agree to every reported digit
(accuracy and macro-F1 for all six seed/architecture combinations, including
the same epoch counts), so the deposited files reproduce bit-for-bit.

## The partition, and why there are two of them

**v1.3.0 is the canonical-partition release.** It reports the numbers produced on
the canonical seed-7 speaker- and film-disjoint partition (7,760 utterances;
4,540 / 964 / 2,256), which is the same key assignment as `release_v1.0`.

**v1.2.0 was a different partition.** It assigned different speaker and film keys
(TESS held out the OAF speaker, E-SERAVD held out the film TAOL). Its files are
kept here, clearly labelled, so the legacy figures in the manuscript remain
auditable.

The two partitions must never be mixed. Evaluating weights trained on one against
the test set of the other inflates accuracy to near-ceiling because the held-out
keys of one partition sit in the training set of the other.
`partition_cross_contamination_demo_v1.3.0.json` records exactly that effect and
is kept as a warning, **not** as a performance figure.

| File | Rows | What it backs |
|---|---|---|
| `split_manifest_v1.3.0.csv` | 7,760 | The canonical partition (4,540 / 964 / 2,256) with `partition_id`, `film_key`, `gender` and `duration_sec`. The partition behind every v1.3.0 number. |
| `split_manifest_v1.3.0_tess_flip.csv` | 7,760 | The **second TESS direction**: the OAF speaker is held out as test, YAF is split 1,020 / 180 into train / val. Every other corpus keeps its canonical keys. |
| `leakage_audit_v1.3.0.json` | - | Recomputed key-overlap audit for **both** partitions, per-corpus key inventory, and the partition protocol. Zero test-key leakage in both. |
| `deployed_pooled_ensemble_test_predictions_v1.3.0.csv` | 2,256 | The deployed pooled 6-class ensemble (seeds 7/42/123, softmax probability averaging) on the canonical partition. Overall accuracy **0.8471**. |
| `deployed_pooled_emo4_ensemble_test_predictions_v1.3.0.csv` | 1,366 | The 4-emotion pooled ensemble (happy/sad/angry/neutral, E-SERAVD excluded) on the canonical partition. Overall accuracy **0.9488**. |
| `deployed_pooled_ensemble_test_predictions_tess_flip_v1.3.0.csv` | 2,256 | The same pooled recipe trained with the **TESS direction reversed** (OAF speaker held out). Overall accuracy **0.7398**; TESS in that direction **0.7300**, against 0.9367 with YAF held out. |
| `canonical_ensemble_summary_v1.3.0.json` | - | Per-seed accuracy, 3-seed mean and standard deviation, and per-corpus accuracy for both ensembles. |
| `single_head_TESS_heldout_YAF_predictions_seed{7,42,123}.csv` | 1,200 | TESS cross-speaker, YAF speaker held out: 0.9275 / 0.9258 / 0.9408. |
| `single_head_TESS_heldout_OAF_predictions_seed{7,42,123}.csv` | 1,200 | TESS cross-speaker, OAF speaker held out (reverse direction): 0.7633 / 0.7742 / 0.7533, 3-seed probability ensemble **0.7642** (macro-F1 0.7064). Same estimator as the YAF row, so the direction gap is 0.9400 − 0.7642 = 0.1758. |
| `single_head_CREMA-D_heldout_predictions_seed{7,42,123}.csv` | 738 | CREMA-D speaker-disjoint holdout: 0.8076 / 0.8144 / 0.8198. |
| `single_head_RAVDESS_heldout_predictions_seed{7,42,123}.csv` | 88 | RAVDESS speaker-disjoint holdout: 0.8523 / 0.8636 / 0.8295. |
| `single_head_E-SERAVD_heldout_predictions_seed{7,42,123}.csv` | 206 | E-SERAVD cross-film holdout, film **HA3**: 0.5097 / 0.5049 / 0.5291 (3-seed mean 0.5146). |
| `single_head_IndoWaveSentiment_heldout_predictions_seed{7,42,123}.csv` | 24 | IndoWaveSentiment actor-disjoint holdout: 0.7500 on all three seeds. |
| `single_head_predictions_index_v1.3.0.json` | - | Schema, classes, ground-truth source, and per-run/per-seed index of the files above. |
| `model_weights_canonical_v1.3.0/` | 4 files | The deployed head: `best_seed7.pt`, `best_seed42.pt`, `best_seed123.pt` and `scaler.npz` (hidden size 256, layer initialisation `mid`). These are the files the server loads from `ser_server/models/ssl/`. |
| `run_to_artifact_map_v1.3.0.csv` | 38 rows | Every reported number, its backing file, and the command that recomputes it. |
| `partition_cross_contamination_demo_v1.3.0.json` | - | The cross-partition contamination demonstration. Not a performance figure. |
| `threshold_selection_v1.0.csv` | 10 | Every deployed decision threshold: confident-switch rule (text top 0.8, at least 2 keyword hits), the keyword and neural text-channel temperatures, and the data each threshold was selected on, with the flag `selected_before_final_testing`. |
| `speaker_bootstrap_v1.0.csv` | 14 | Speaker-grouped bootstrap comparisons with 95% intervals and the resampling unit. |
| `split_manifest_v1.2.0.csv`, `leakage_audit_v1.2.0.json`, `deployed_pooled_ensemble_test_predictions.csv` | - | The **legacy archive partition**, kept for audit only. The 0.7517 figure quoted as "legacy archive partition" in the manuscript comes from these files. |

## The server-side voice-activity gate

The manuscript states that a clip without speech is rejected on the server with
HTTP 422 before inference and before transcription. That behaviour is now
reproducible from this archive:

- `../09_app_server/vad_gate.py` - the gate rule and thresholds, single source of truth.
- `../09_app_server/server_ssl.py` - the deployed FastAPI server that applies it.
- `../09_app_server/test_server_gate_http.py` - HTTP-level test (8 cases, all passing).
- `../09_app_server/server_gate_http_test.json` - the result of that test.
- `../09_app_server/vad_gate_server_validation.json` - re-run of the 75-signal battery using the exact module the server imports: 0 of 15 non-speech signals accepted, 46 of 60 real utterances accepted, **0 decision differences** against `../06_cascade_gate/vad_results.json`.

## Verify the headline numbers in a few seconds

```bash
# canonical deployed ensemble (6 classes)
python -c "import csv;r=list(csv.DictReader(open('08_release/deployed_pooled_ensemble_test_predictions_v1.3.0.csv')));print(sum(int(x['correct']) for x in r)/len(r))"

# canonical 4-emotion ensemble
python -c "import csv;r=list(csv.DictReader(open('08_release/deployed_pooled_emo4_ensemble_test_predictions_v1.3.0.csv')));print(sum(int(x['correct']) for x in r)/len(r))"

# split sizes of both partitions
python -c "import csv,collections;[print(f,collections.Counter(x['split'] for x in csv.DictReader(open('08_release/'+f)))) for f in ('split_manifest_v1.3.0.csv','split_manifest_v1.3.0_tess_flip.csv'))]"

# leakage audit for both partitions
python -c "import json;a=json.load(open('08_release/leakage_audit_v1.3.0.json'));print(a['canonical_partition']['test_key_leakage'],a['canonical_partition_tess_flip']['test_key_leakage'])"

# the server gate still rejects non-speech with 422
python 09_app_server/test_server_gate_http.py
python 06_cascade_gate/test_vad_gate_server.py
```

## What is deliberately not here

- No audio recordings from any corpus.
- No participant-identifiable material; the field-study responses stay under access control.
- No extracted feature archives (the cached WavLM statistics are regenerated by
  `02_feature_extraction/`).
- The full Android client and the PHP/MySQL backend are not part of this release;
  the server-side inference path that the manuscript makes a concrete claim
  about **is** included, in `09_app_server/`.

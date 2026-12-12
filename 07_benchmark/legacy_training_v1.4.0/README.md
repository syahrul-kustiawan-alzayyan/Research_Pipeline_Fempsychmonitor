# Legacy MFCC retrains for revision v1.4.0

This folder holds the ten legacy MFCC runs that fill the previously empty cells of
Table 6, plus the two runs added in the same round for the pooled six-class row, so
that every legacy cell in Table 6 is a partition-matched estimate. Each run folder
contains the per-seed metrics (`metrics_seed{7,42,123}.json`), per-utterance test
predictions (`test_preds_seed*.csv`), class probabilities (`probs_seed*.npz`),
training histories, the feature scaler and the three checkpoints.

## Recipe

The architecture, hyper-parameters, class-balanced oversampling, per-batch SNR
noise and SpecAugment, ReduceLROnPlateau schedule and early stopping on the
validation partition are those of `run_retrain_torch.py` (SERNet, 50 epochs,
Adam 3e-4, weight decay 2e-4, label smoothing 0.1, batch 256). Runs were executed
on one GPU generation (NVIDIA Tesla T4, `device=cuda`), with seeds 7, 42 and 123.
`no_transformer` is the legacy CNN-BiLSTM head; `full` adds the multi-head
attention block.

## Partitions

| Config | Partition | Test n | Test keys |
|---|---|---|---|
| `fill_tess_oaf_*` | canonical, reverse TESS direction | 1,200 | TESS_OAF |
| `fill_cremad_legacy_*` | legacy archive | 738 | 9 archive speakers |
| `fill_eseravd_taol_*` | legacy archive | 181 | film TAOL |
| `fill_pool4_legacy_*` | legacy archive, four emotions | 1,366 | union of four archive test sets |
| `fill_pool4_canon_*` | canonical v1.3.0, four emotions | 1,366 | union of four canonical test sets |
| `fill_pool6_canon_*` | canonical v1.3.0, six classes | 2,256 | union of the five canonical test sets |

Test keys are speaker- or film-disjoint from training in every config. The only
non-zero key overlap is the documented TESS train-validation same-speaker pair of
the canonical protocol, which never involves a test key.

`08_release/run_to_artifact_map_v1.4.0.csv` lists the reported value, the backing
folder and a recomputation command for each of the twelve runs.

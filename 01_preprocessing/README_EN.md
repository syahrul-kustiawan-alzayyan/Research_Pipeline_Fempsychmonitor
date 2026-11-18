# 01 — Preprocessing

Female-only dataset filtering, speaker-disjoint split creation, and leakage audit.

## Files

| File | Purpose |
|---|---|
| `check_split.py` | Verify no speaker overlap between train/val/test sets (leakage audit) |
| `frozen_val_test.py` | Freeze val/test splits for reproducibility across runs |
| `cross_gender_multisplit.py` | Create 5 speaker-disjoint partitions for cross-gender experiments (CREMA-D) |
| `tess_reverse.py` | Fix TESS labels; exclude 400 pleasant-surprise utterances |
| `extract_male.py` | Identify and exclude male speakers per corpus |
| `recompute_test_features.py` | Re-extract test set features after splits are frozen |
| `decide_normalisation.py` | Determine feature normalisation strategy (per-column standardization) |
| `inventory_crossgender.py` | Inventory cross-gender experiment results across partitions |

## Execution Order

1. `extract_male.py` — identify male speakers
2. `tess_reverse.py` — fix TESS labels
3. `frozen_val_test.py` — freeze splits
4. `check_split.py` — audit for leakage
5. `cross_gender_multisplit.py` — create cross-gender partitions
6. `decide_normalisation.py` — decide normalisation strategy
7. `recompute_test_features.py` — re-extract test features
8. `inventory_crossgender.py` — summarise cross-gender results

# Release artifacts (v1.2.0)

Reproducibility artifacts referenced by the manuscript, collected in one folder so a
reviewer can locate each reported number without guessing a path.

| File | Rows | What it backs |
|---|---|---|
| `split_manifest_v1.2.0.csv` | 7,760 | The seed-7 speaker- and film-disjoint partition (4,680 / 849 / 2,231). This is the partition behind Table 1 of the manuscript and behind every pooled number. |
| `leakage_audit_v1.2.0.json` | - | Recomputed key-overlap audit for all three partition pairs, per-corpus key inventory, and the partition protocol. |
| `deployed_pooled_ensemble_test_predictions.csv` | 2,231 | The deployed pooled 6-class ensemble (seeds 7/42/123, softmax probability averaging). Recomputing `correct` gives overall accuracy **0.7517**, the manuscript value 0.7517, and the per-class table (Table 16) and confusion matrix (Fig. 4). |
| `single_head_E-SERAVD_heldout_predictions_seed7.csv` | 206 | Single-dataset E-SERAVD head, seed 7, accuracy **0.5097**. |
| `single_head_E-SERAVD_heldout_predictions_seed42.csv` | 206 | Single-dataset E-SERAVD head, seed 42, accuracy **0.5049**. |
| `single_head_E-SERAVD_heldout_predictions_seed123.csv` | 206 | Single-dataset E-SERAVD head, seed 123, accuracy **0.5291**. |
| `threshold_selection_v1.0.csv` | 10 | Every deployed decision threshold: confident-switch rule (text top 0.8, at least 2 keyword hits), the keyword and neural text-channel temperatures, and the data each threshold was selected on, with the flag `selected_before_final_testing`. |
| `speaker_bootstrap_v1.0.csv` | 14 | Speaker-grouped bootstrap comparisons with 95% intervals and the resampling unit. |

## Two E-SERAVD partitions exist, and they are different

This matters when checking the cross-film numbers, so it is stated explicitly.

- **Canonical seed-7 partition** (`split_manifest_v1.2.0.csv`): E-SERAVD test film `TAOL`,
  **181 utterances**, 6 emotion classes. The deployed pooled ensemble scores
  **0.5912** on it.
- **Earlier film partition** (the `single_head_E-SERAVD_*` files): E-SERAVD held-out film `HA3`,
  **206 utterances**, 4 emotion classes (angry, happy, neutral, sad). The single-dataset
  head scores 0.5097 / 0.5049 / 0.5291 over seeds 7 / 42 / 123,
  3-seed mean **0.5146**.

The `film_key` column in the single-head files names the held-out film (`HA3`) so the two
partitions can never be confused again. The manuscript labels the films F01-F06; under the
canonical partition F06 is `TAOL`, and under the earlier partition F06 was `HA3`.

## Verify the headline numbers in a few seconds

```bash
# pooled deployed ensemble: overall accuracy and per-corpus accuracy
python - <<'PY'
import csv, collections
rows = list(csv.DictReader(open('08_release/deployed_pooled_ensemble_test_predictions.csv')))
per = collections.defaultdict(lambda: [0, 0])
for r in rows:
    per[r['dataset']][1] += 1
    per[r['dataset']][0] += int(r['correct'])
print('overall', sum(int(r['correct']) for r in rows) / len(rows))
for d, (c, n) in sorted(per.items()):
    print(d, n, round(c / n, 4))
PY

# key overlap across all three partition pairs
python -c "import json;a=json.load(open('08_release/leakage_audit_v1.2.0.json'));print(a['key_overlap_all_pairs'],a['all_pairs_zero_overlap'])"

# single-dataset E-SERAVD head, 3-seed mean
python - <<'PY'
import csv
accs = []
for s in (7, 42, 123):
    rows = list(csv.DictReader(open('08_release/single_head_E-SERAVD_heldout_predictions_seed%d.csv' % s)))
    accs.append(sum(int(r['correct']) for r in rows) / len(rows))
print(accs, sum(accs) / 3)
PY
```

## What is deliberately not here

- No audio recordings from any corpus.
- No participant-identifiable material; the field-study responses stay under access control.
- No model weights and no extracted feature archives.
- **No application source.** The Android client, the PHP/MySQL backend and the server inference
  code are not part of this research-code release.

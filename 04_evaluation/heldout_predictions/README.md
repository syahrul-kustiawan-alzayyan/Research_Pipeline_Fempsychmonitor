# Held-out predictions (v1.0.0)

Per-utterance predictions with confidence scores for the held-out test
utterances. One row per utterance, no audio and no speaker column.

| File | Rows | Direction |
|---|---|---|
| `per_sample_predictions_pooled.csv` | 2,231 | pooled held-out test set of the manifests in `01_preprocessing/splits/` |
| `per_sample_predictions_TESS.csv` | 1,200 | TESS only, reverse direction (train OAF, test YAF) |

## Columns

`filepath` (relative to the corpus root), `dataset`, `emotion`, `transcript`,
then the predicted label and the confidence score of each evaluated arm:

`pred_audio-only` / `conf_audio-only`, `pred_text-only` / `conf_text-only`,
`pred_fuse-50:50` / `conf_fuse-50:50`, `pred_fuse-60:40` / `conf_fuse-60:40`,
`pred_fuse-70:30` / `conf_fuse-70:30`, `pred_learned-w=1.00` /
`conf_learned-w=1.00`.

## Which reported number comes from which file

The manuscript reports both TESS directions, 94.0% for TESS YAF held-out and
76.0% for TESS OAF held-out (see `../README.md`).

- `per_sample_predictions_TESS.csv` holds the YAF-held-out predictions behind
  the 94.0% figure. It was produced by `01_preprocessing/tess_reverse.py`,
  which trains on OAF and tests on YAF under an otherwise identical protocol.
- `per_sample_predictions_pooled.csv` follows the manifests shipped in
  `01_preprocessing/splits/`, which place TESS_YAF in train and TESS_OAF in
  test. It therefore holds the TESS OAF held-out predictions behind the 76.0%
  figure, and its 2,231 rows match `splits/test.csv` row for row.

Check the direction before comparing any reported accuracy with these files.

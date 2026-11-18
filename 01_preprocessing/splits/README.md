# Split manifests (v1.0.0)

`splits/` holds the seed-7 speaker- and film-disjoint partition of the five
corpora used for the reported results.

| File | Rows | Contents |
|---|---|---|
| `train.csv` | 4,680 | one row per training utterance |
| `val.csv` | 849 | one row per validation utterance |
| `test.csv` | 2,231 | one row per held-out test utterance |
| `split_indices.json` | — | per-corpus speaker / film keys per split, seed, fractions, recorded limitations |
| `split_report.json` | — | leakage audit output: key overlap per partition pair, class distribution, corpus distribution |

Columns: `dataset`, `speaker_id`, `gender`, `emotion`, `emotion_raw`,
`language_corpus`, `actor_raw`, `filepath` (relative to the corpus root),
`transcript`, and the Whisper transcription metadata.

## Key-level partition

| Corpus | train | val | test |
|---|---|---|---|
| CREMA-D | 28 speakers | 6 | 9 |
| RAVDESS | 8 actors | 2 | 2 |
| E-SERAVD | 4 films | 1 | 1 |
| IndoWaveSentiment | 3 actors | 1 | 1 |
| TESS | 1 speaker | 0 | 1 |

Keys are read from the filename (CREMA-D speaker number, RAVDESS actor
number, TESS speaker code, E-SERAVD film identifier, IndoWave actor number),
shuffled under a seed-7 permutation, and assigned at key level, so every
recording of one speaker or film stays in a single partition.

`split_report.json` records zero key overlap for train-validation,
train-test and validation-test.

## E-SERAVD groups are films, not speakers

The E-SERAVD clips come from films rather than individual speakers, so the
partition key is the film source (6 groups), not a speaker ID. This is
recorded in the `limitations` field of `split_indices.json`.

## TESS: two speakers only

TESS contributes two speakers, so exactly one speaker can be held out and
the held-out set is a single speaker. Speaker-level confidence intervals on
TESS are therefore not significant, and the manuscript records this as a
limitation.

The manifests in this folder place `TESS_YAF` in train and `TESS_OAF` in
test. `01_preprocessing/tess_reverse.py` implements the opposite direction
(train OAF, test YAF) under an otherwise identical protocol (mid layer,
hidden size 256, 100 fixed epochs, seeds 7, 42, 123).

`04_evaluation/heldout_predictions/per_sample_predictions_TESS.csv` was
produced on the YAF recordings. Check which direction produced a given
reported number before comparing it against these manifests.

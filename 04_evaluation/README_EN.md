# 04 — Evaluation

Speaker-disjoint evaluation for all models and conditions reported in the paper.

## Files

| File | Purpose |
|---|---|
| `eval_pooled_full.py` | Pooled evaluation across all datasets (n=2231); main result 74.8% / 75.17% deployed |
| `run_single_dataset.py` | Per-dataset speaker-disjoint evaluation (TESS, CREMA-D, RAVDESS, E-SERAVD, IndoWave) |
| `summarize_pooled.py` | Aggregate and summarise pooled results across seeds |
| `summarize_seeds.py` | Summarise variance across seeds (7/42/123) |
| `stats_tests.py` | Statistical tests: between-model differences, significance |
| `speaker_bootstrap.py` | Per-speaker bootstrap 95% CI (CREMA-D CI: 0.770–0.866) |
| `cross_gender_test.py` | Cross-gender test on CREMA-D (female-trained → male: −9.9 points) |
| `noise_robust.py` | Noise robustness test across SNR levels |
| `explicit_text_eval.py` | Text channel evaluation on 48 explicit English statements |
| `id_text_eval.py` | Indonesian text channel evaluation (650 social-media texts → 70.6%) |
| `meld_text_eval.py` | Text channel evaluation on MELD dialogues (n=2,329) |

## Main Results (paper)

| Condition | Result |
|---|---|
| WavLM pooled (n=2231) | 75.17% (macro-F1 0.7401) |
| WavLM TESS YAF held-out | 94.0% |
| WavLM TESS OAF held-out | 76.0% |
| WavLM CREMA-D | 81.7% (95% CI 0.770–0.866) |
| WavLM E-SERAVD (cross-film) | 51.8% |
| HuBERT CREMA-D | 77.8% |
| CNN-BiLSTM speaker-disjoint | 28–70% |
| CNN-BiLSTM random split (TESS) | 100% (leakage illusion) |

## Output
Results stored in `../../outputs/eval/`, `../../outputs/eval_pooled/`,
`../../outputs/eval_single_*/`, `../../outputs/crossgender/`

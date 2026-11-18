# 04 — Evaluation

Evaluasi speaker-disjoint untuk semua model dan kondisi yang dilaporkan di jurnal.

## File

| File | Fungsi |
|---|---|
| `eval_pooled_full.py` | Evaluasi pooled semua dataset (n=2231); hasil utama 74.8% / 75.17% deployed |
| `run_single_dataset.py` | Evaluasi per dataset speaker-disjoint (TESS, CREMA-D, RAVDESS, E-SERAVD, IndoWave) |
| `summarize_pooled.py` | Agregasi dan rangkuman hasil pooled lintas seed |
| `summarize_seeds.py` | Rangkuman variance antar seed (7/42/123) |
| `stats_tests.py` | Uji statistik: perbedaan antar model, signifikansi |
| `speaker_bootstrap.py` | Bootstrap 95% CI per speaker (CREMA-D CI: 0.770–0.866) |
| `cross_gender_test.py` | Uji cross-gender pada CREMA-D (female-trained → male: −9.9 poin) |
| `noise_robust.py` | Uji ketahanan terhadap noise (SNR berbagai level) |
| `explicit_text_eval.py` | Evaluasi text channel pada 48 explicit English statements |
| `id_text_eval.py` | Evaluasi text channel bahasa Indonesia (650 social-media texts → 70.6%) |
| `meld_text_eval.py` | Evaluasi text channel pada MELD dialogues (n=2,329) |

## Hasil Utama (jurnal)

| Kondisi | Hasil |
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
Hasil tersimpan di `../../outputs/eval/`, `../../outputs/eval_pooled/`,
`../../outputs/eval_single_*/`, `../../outputs/crossgender/`

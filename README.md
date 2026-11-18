# Research Pipeline — Fem-PsychMonitor SER

Kode penelitian untuk paper:
**"Fem-PsychMonitor: An Android mHealth System for Female Emotional Wellness Monitoring via Speaker-Disjoint Frozen SSL and Multimodal Fusion"**

Folder ini berisi semua skrip yang digunakan dalam penelitian, diorganisasi sesuai urutan pipeline.
Kode untuk membangun/merevisi dokumen jurnal **tidak** disertakan di sini.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24332471.svg)](https://doi.org/10.5281/zenodo.24332471)

Dirilis sebagai versi **v1.0.0** — Zenodo DOI [10.5281/zenodo.24332471](https://doi.org/10.5281/zenodo.24332471), concept DOI [10.5281/zenodo.24332470](https://doi.org/10.5281/zenodo.24332470).

---

## Struktur

```
research_pipeline/
├── 01_preprocessing/       Filtering dataset, split speaker-disjoint, leakage audit
├── 02_feature_extraction/  Ekstraksi fitur MFCC-ZCR (legacy) dan embedding SSL
├── 03_training/            Training semua model (SSL, HuBERT, CNN-BiLSTM, LR, distilasi)
├── 04_evaluation/          Evaluasi per dataset, pooled, cross-gender, teks, noise
├── 05_fusion/              Ablasi fusion audio-teks, kalibrasi, confident-switch
├── 06_cascade_gate/        Evaluasi cascade dan gating
└── 07_benchmark/           Benchmark latensi dan load test server
```

---

## Alur Pipeline

```
Dataset (CREMA-D, RAVDESS, TESS, E-SERAVD, IndoWaveSentiment)
        │
        ▼
01_preprocessing        ← filter female-only, split speaker-disjoint, leakage audit
        │
        ▼
02_feature_extraction   ← MFCC+ZCR (legacy) atau WavLM/HuBERT embeddings (SSL)
        │
        ▼
03_training             ← CNN-BiLSTM (legacy), SSLHead 3-seed, HuBERT, gender ablation
        │
        ▼
04_evaluation           ← per dataset, pooled (n=2231), bootstrap CI, cross-gender
        │
        ▼
05_fusion               ← ablasi audio-teks, kalibrasi, confident-switch rule
        │
        ▼
06_cascade_gate         ← cascade on-device→server, margin routing vs random
        │
        ▼
07_benchmark            ← latensi komponen, load test WavLM, end-to-end
```

---

## Hasil Utama (dari jurnal)

| Model | Dataset | Akurasi |
|---|---|---|
| CNN-BiLSTM (random split) | TESS | 88.52% |
| CNN-BiLSTM (speaker-disjoint) | TESS | 28–70% |
| Frozen WavLM-base-plus + SSLHead | TESS (YAF held-out) | 94.0% |
| Frozen WavLM-base-plus + SSLHead | CREMA-D | 81.7% (95% CI 0.770–0.866) |
| Frozen WavLM-base-plus + SSLHead | Pooled (n=2231) | 75.17% |
| HuBERT-base + SSLHead | CREMA-D | 77.8% |
| LR baseline (MFCC functionals) | TESS/CREMA-D/RAVDESS | 54.7/48.4/37.5% |

---

## Ketersediaan Data dan Kode

Kode penelitian dan artefak reproduktibilitas studi ini dirilis sebagai versi 1.0.0 di Zenodo ([10.5281/zenodo.24332471](https://doi.org/10.5281/zenodo.24332471); concept DOI 10.5281/zenodo.24332470), diarsipkan dari repository GitHub [syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor](https://github.com/syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor) pada tag `v1.0.0`. Arsip memuat manifest split beserta laporan leakage audit, lexicon afektif beserta provenance dan validasinya, record kalibrasi fusion dan pemilihan threshold, serta prediksi held-out per utterance. Arsip tidak memuat rekaman audio maupun material yang dapat mengidentifikasi peserta; dataset sumber tetap dimiliki pemiliknya dan perlu diakses terpisah. Kode dibagikan di bawah lisensi MIT, kecuali lexicon afektif yang berasal dari lexicon Emotion dan Sentiment National Research Council Canada (NRC) dan memiliki ketentuan lisensi tersendiri (lihat `LICENSE` dan `05_fusion/lexicon/LEXICON_README.md`).

---

## Catatan

- Model deployment (server FastAPI) ada di `../model_deploy/`
- Notebook eksplorasi ada di `../notebooks/pipeline/`
- Batch script training ada di root: `run_pooled_full.bat`, `run_seeds_both.bat`, dll.
- Fitur hasil ekstraksi ada di `../extracted_features/female/`
- Output evaluasi ada di `../outputs/`

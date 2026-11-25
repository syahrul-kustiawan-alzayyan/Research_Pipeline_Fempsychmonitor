# Pippen Penelitian - Fem-PsychMonitor SER

Kode penelitian untuk makalah:

**"Fem-PsychMonitor: Sebuah Sistem Android mHealth untuk Pemantauan Kesehatan Emosional Wanita via Speaker-Disjoint Frozen SSL dan Multimodal Fusion"**

Folder ini berisi semua skrip yang digunakan dalam penelitian, diorganisasi sesuai urutan pipeline.
Kode untuk membangun atau merevisi dokumen jurnal **tidak** disertakan di sini.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24332471.svg)](https://doi.org/10.5281/zenodo.24332471)

Dirilis sebagai versi **v1.1.0** - DOI Zenodo [10.5281/zenodo.24332471](https://doi.org/10.5281/zenodo.24332471), konsep DOI [10.5281/zenodo.24332470](https://doi.org/10.5281/zenodo.24332470).

---

## Struktur

```
research_pipeline/
├── 01_preprocessing/       Filtering dataset, split speaker-disjoint, leakage audit
├── 02_feature_extraction/  Ekstraksi fitur MFCC-ZCR (legacy) dan embedding SSL
├── 03_training/            Training semua model (SSL, HuBERT, CNN-BiLSTM, LR, distilasi)
├── 04_evaluation/          Evaluasi per dataset, pooled, cross-gender, teks, dan noise
├── 05_fusion/              Ablasi fusion audio-teks, kalibrasi, confident-switch
├── 06_cascade_gate/        Evaluasi cascade dan gating
└── 07_benchmark/           Benchmark latensi dan load test server
```

---

## Alur Pipeline

```
Dataset (CREMA-D, RAVDESS, TESS, E-SERAVD, IndoWaveSentiment)
        |
        v
01_preprocessing        Filtering female-only, split speaker-disjoint, leakage audit
        |
        v
02_feature_extraction   Ekstraksi fitur MFCC+ZCR (legacy) atau WavLM/HuBERT embeddings (SSL)
        |
        v
03_training             CNN-BiLSTM (legacy), SSLHead 3-seed, HuBERT, gender ablation
        |
        v
04_evaluation           Evaluasi per dataset, pooled (n=2231), bootstrap CI, cross-gender
        |
        v
05_fusion               Ablasi audio-teks, kalibrasi, confident-switch rule
        |
        v
06_cascade_gate         Cascade on-device-to-server, margin routing vs random
        |
        v
07_benchmark            Benchmark latensi dan load test server
```

---

## Hasil Utama (dari jurnal)

| Model | Dataset | Akurasi |
|-------|---------|---------|
| CNN-BiLSTM (random split) | TESS | 88.52% |
| CNN-BiLSTM (speaker-disjoint) | TESS | 28-70% |
| Frozen WavLM-base-plus + SSL head | TESS (YAF held-out) | 94.0% |
| Frozen WavLM-base-plus + SSL head | CREMA-D | 81.7% (95% CI 0.770-0.866) |
| Frozen WavLM-base-plus + SSL head | Pooled (n=2231) | 75.17% |
| HuBERT-base + SSL head | CREMA-D | 77.8% |
| LR baseline (MFCC functionals) | TESS/CREMA-D/RAVDESS | 54.7/48.4/37.5% |

---

## Ketersediaan Data dan Kode

Kode penelitian dan artefak reproduktibilitas studi ini dirilis sebagai versi 1.1.0 di Zenodo ([10.5281/zenodo.24332471](https://doi.org/10.5281/zenodo.24332471); konsep DOI 10.5281/zenodo.24332470), diarsipkan dari repositori GitHub [syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor](https://github.com/syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor) pada tag `v1.1.0`.

Arsip memuat manifest split beserta laporan audit kebocoran (leakage audit), leksikon afektif beserta provenance dan validasinya, rekaman kalibrasi fusion dan pemilihan threshold, serta prediksi held-out per ucapan. Arsip tidak memuat rekaman audio maupun materi yang dapat mengidentifikasi peserta; dataset sumber tetap dimiliki pemiliknya dan perlu diakses terpisah. Kode dibagikan di bawah lisensi MIT, kecuali leksikon afektif yang berasal dari leksikon Emotion dan Sentiment NRC dan memiliki ketentuan lisensi tersendiri (lihat `LICENSE` dan `05_fusion/lexicon/LEXICON_README.md`).

---

## Catatan

- Model deployment (server REST API) ada di `../model_deploy/`
- Notebook eksplorasi ada di `../notebooks/pipeline/`
- Skrip batch pelatihan ada di root: `run_pooled_full.bat`, `run_seeds_both.bat`, dll.
- Fitur hasil ekstraksi ada di `../extracted_features/female/`
- Output evaluasi ada di `../outputs/`

---

## Lisensi

Proyek ini dilisensikan di bawah Lisensi MIT - lihat berkas `LICENSE` untuk detailnya.
# Pippen Penelitian - Fem-PsychMonitor SER

Kode penelitian untuk makalah:

**"Fem-PsychMonitor: Sebuah Sistem Android mHealth untuk Pemantauan Kesehatan Emosional Wanita via Speaker-Disjoint Frozen SSL dan Multimodal Fusion"**

Folder ini berisi semua skrip yang digunakan dalam penelitian, diorganisasi sesuai urutan pipeline.
Kode untuk membangun atau merevisi dokumen jurnal **tidak** disertakan di sini.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24332470.svg)](https://doi.org/10.5281/zenodo.24332470)

Dirilis sebagai versi **v1.2.0** - konsep DOI [10.5281/zenodo.24332470](https://doi.org/10.5281/zenodo.24332470).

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
├── 07_benchmark/           Benchmark latensi dan load test server
└── 08_release/             Artefak reproduktibilitas yang dikutip di makalah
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
07_benchmark            Benchmark latensi, load test WavLM, end-to-end
        |
        v
08_release              Manifest, audit kebocoran, prediksi, threshold, bootstrap
```

---

## Hasil Utama (dari jurnal)

| Model | Dataset | Accuracy |
|-------|---------|----------|
| CNN-BiLSTM (random split) | TESS | 88.52% |
| CNN-BiLSTM (speaker-disjoint) | TESS | 28-70% |
| Frozen WavLM-base-plus + SSL head | TESS (YAF held-out) | 94.0% |
| Frozen WavLM-base-plus + SSL head | CREMA-D | 81.7% (95% CI 0.770-0.866) |
| Frozen WavLM-base-plus + SSL head | E-SERAVD (held-out film HA3, earlier partition, n=206) | 51.5% (3-seed 50.5-52.9%) |
| Deployed pooled 6-class ensemble | E-SERAVD (held-out film TAOL, seed-7 partition, n=181) | 59.1% |
| Deployed pooled 6-class ensemble | Pooled (n=2231) | 75.17% |
| HuBERT-base + SSL head | CREMA-D | 77.8% |
| LR baseline (MFCC functionals) | TESS/CREMA-D/RAVDESS | 54.7/48.4/37.5% |

---

## Ketersediaan Data dan Kode

Kode penelitian dan artefak reproduktibilitas studi ini dirilis as version 1.2.0 on Zenodo. The
**concept DOI 10.5281/zenodo.24332470** always resolves to the latest version of the record; the version DOI of the
release that matches the manuscript is given in the Data and Code Availability section of the paper. The
archive is taken from the GitHub repository
[syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor](https://github.com/syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor) at tag `v1.2.0`.

Arsip memuat the canonical split manifest with a recomputed leakage audit, the per-utterance
predictions of the deployed pooled ensemble, the single-dataset E-SERAVD head predictions over three
seeds, the threshold-selection record for the confident-switch rule, the speaker-grouped bootstrap
comparisons, the affective lexicon with provenance and validation, and the fusion calibration records.

Arsip **tidak** memuat the Android application, the PHP/MySQL backend or the server inference
code, yang bukan bagian dari arsip kode riset ini. Arsip tidak memuat rekaman audio, bobot model
maupun materi yang dapat mengidentifikasi peserta; artefak uji lapangan tetap
dalam akses terkendali. Dataset sumber tetap dimiliki pemiliknya dan perlu diakses terpisah.
Code is distributed under the MIT License, except the affective lexicon which originates from the NRC
Emotion and Sentiment Lexicon and carries its own licence terms (see `LICENSE` and
`05_fusion/lexicon/LEXICON_README.md`).

---

## Catatan

- Artefak reproduktibilitas yang dikutip makalah dikumpulkan di `08_release/`, masing-masing dengan
  cuplikan verifikasi singkat di `08_release/README.md`.
- Dua partisi film E-SERAVD dipakai dan dibedakan lewat kolom `film_key` pada berkas prediksi:
  partisi seed-7 kanonik (film uji `TAOL`, 181 utas) dan partisi film lebih awal
  (film uji `HA3`, 206 utas). Lihat `08_release/README.md`.
- Notebook eksplorasi, skrip batch pelatihan, dan output evaluasi berada di working tree penulis dan
  bukan bagian dari arsip ini.

---

## Lisensi

Proyek ini dilisensikan di bawah Lisensi MIT - lihat berkas `LICENSE` untuk detailnya.

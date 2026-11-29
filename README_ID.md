# Pippen Penelitian - Fem-PsychMonitor SER

Kode penelitian untuk makalah:

**"Fem-PsychMonitor: Sebuah Sistem Android mHealth untuk Pemantauan Kesehatan Emosional Wanita via Speaker-Disjoint Frozen SSL dan Multimodal Fusion"**

Folder ini berisi semua skrip yang digunakan dalam penelitian, diorganisasi sesuai urutan pipeline.
Kode untuk membangun atau merevisi dokumen jurnal **tidak** disertakan di sini.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24332470.svg)](https://doi.org/10.5281/zenodo.24332470)

Dirilis sebagai versi **v1.3.0** - konsep DOI [10.5281/zenodo.24332470](https://doi.org/10.5281/zenodo.24332470).

---

## Struktur

```
research_pipeline/
├── 01_preprocessing/       Filtering dataset, split speaker-disjoint, leakage audit
├── 02_feature_extraction/  Ekstraksi fitur MFCC-ZCR (legacy) dan embedding SSL
├── 03_training/            Training semua model (SSL, HuBERT, CNN-BiLSTM, LR, distilasi)
├── 04_evaluation/          Evaluasi per dataset, pooled, cross-gender, teks, dan noise
├── 05_fusion/              Ablasi fusion audio-teks, kalibrasi, confident-switch
├── 06_cascade_gate/        Evaluasi cascade dan gating, gerbang voice-activity
├── 07_benchmark/           Benchmark latensi dan load test server
├── 08_release/             Artefak reproduktibilitas yang dikutip di makalah
└── 09_app_server/          Kode server inferensi terpasang: gerbang VAD dan pengujinya
```

---

## Alur pipeline

```
Dataset (CREMA-D, RAVDESS, TESS, E-SERAVD, IndoWaveSentiment)
        |
        v
01_preprocessing        filter perempuan, split speaker-disjoint, audit kebocoran
        |
        v
02_feature_extraction   MFCC+ZCR (legacy) atau embedding WavLM/HuBERT (SSL)
        |
        v
03_training             CNN-BiLSTM (legacy), SSLHead 3-seed, HuBERT, ablasi gender
        |
        v
04_evaluation           per dataset, pooled, bootstrap CI, cross-gender
        |
        v
05_fusion               ablasi audio-teks, kalibrasi, aturan confident-switch
        |
        v
06_cascade_gate         cascade on-device-ke-server, margin routing vs random, gerbang VAD
        |
        v
07_benchmark            komponen latensi, uji beban WavLM, end-to-end
        |
        v
08_release              manifest, audit kebocoran, prediksi, bobot, ambang, bootstrap
        |
        v
09_app_server           kode server terpasang: gerbang voice-activity, perilaku HTTP 422
```

---

## Hasil utama (dari makalah jurnal)

Partisi kanonik (v1.3.0). Angka partisi arsip lama (v1.2.0) disimpan terpisah dan diberi
label jelas di `08_release/README.md`.

| Model | Dataset | Akurasi |
|-------|---------|---------|
| CNN-BiLSTM (split acak) | TESS | 88,52% |
| CNN-BiLSTM (speaker-disjoint) | TESS | 28-70% |
| Frozen WavLM-base-plus + SSL head | TESS (YAF ditahan) | 94,0% |
| Frozen WavLM-base-plus + SSL head | CREMA-D | 81,7% (95% CI 0,770-0,866) |
| Frozen WavLM-base-plus + SSL head | E-SERAVD (film HA3 ditahan, n=206) | 51,5% (3-seed 50,5-52,9%) |
| Ensemble pooled 6-kelas terpasang | Pooled, partisi kanonik (n=2256) | **84,71%** |
| Ensemble pooled 6-kelas terpasang | E-SERAVD (film HA3, kanonik, n=206) | 52,91% |
| Ensemble pooled 4-emosi terpasang | Pooled tanpa E-SERAVD (n=1366) | **94,88%** |
| Ensemble pooled 6-kelas terpasang | Pooled, partisi arsip lama (n=2231) | 75,17% |
| HuBERT-base + SSL head | CREMA-D | 77,8% |
| Baseline LR (MFCC functional) | TESS/CREMA-D/RAVDESS | 54,7/48,4/37,5% |

Angka pooled kanonik dan yang lama **tidak boleh dibandingkan langsung**: kedua partisi
menahan kunci speaker dan film yang berbeda.
`08_release/partition_cross_contamination_demo_v1.3.0.json` menunjukkan apa yang terjadi
keduanya tercampur, dan disimpan sebagai peringatan, bukan sebagai hasil.

---

## Ketersediaan data dan kode

Kode penelitian dan artefak reproduktibilitas dipublikasikan sebagai versi 1.3.0 di Zenodo.
**Konsep DOI 10.5281/zenodo.24332470** selalu mengarah ke versi terbaru; DOI versi yang
sesuai dengan makalah diberikan pada bagian Data and Code Availability artikel. Arsip diambil
dari repositori GitHub
[syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor](https://github.com/syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor) pada tag `v1.3.0`.

Arsip memuat manifest partisi kanonik dan arah TESS kedua, audit kebocoran yang dihitung ulang
untuk keduanya, prediksi per-utterance dari ensemble pooled yang dideploy, prediksi head
tunggal untuk setiap korpus pada tiga seed, bobot model yang dideploy, catatan pemilihan
ambang confident-switch, perbandingan bootstrap per pembicara, leksikon afektif beserta
provenance dan validasinya, rekaman kalibrasi fusi, serta jalur inferensi server terpasang
lengkap dengan gerbang voice-activity dan uji yang memverifikasi perilaku penolakan HTTP 422.

Arsip **tidak** memuat klien Android maupun backend PHP/MySQL. Arsip tidak memuat rekaman
audio, tidak memuat material yang dapat mengidentifikasi peserta, dan tidak memuat arsip
fitur hasil ekstraksi; artefak uji lapangan tetap berada di bawah kendali akses. Dataset
asli tetap dimiliki penciptanya masing-masing dan harus diakses terpisah.
Kode didistribusikan di bawah Lisensi MIT, kecuali leksikon afektif yang berasal dari
NRC Emotion and Sentiment Lexicon dan memiliki ketentuan lisensi tersendiri (lihat `LICENSE` dan
`05_fusion/lexicon/LEXICON_README.md`).

---

## Catatan

- Artefak reproduktibilitas yang dikutip makalah dikumpulkan di `08_release/`, masing-masing dengan
  potongan verifikasi singkat di `08_release/README.md`. `08_release/run_to_artifact_map_v1.3.0.csv`
  memetakan setiap angka yang dilaporkan ke berkas pendukungnya dan ke perintah penghitungan ulang.
- **v1.3.0 memakai partisi kanonik.** Berkas v1.2.0 adalah partisi arsip lama dan disimpan
  dengan label jelas agar angka lamanya tetap dapat diaudit.
- Dua film E-SERAVD yang ditahan muncul lintas rilis: `HA3` (206 utterance, partisi kanonik) dan
  `TAOL` (181 utterance, partisi arsip lama). Kolom `film_key` pada berkas prediksi menandai film
  yang ditahan sehingga keduanya tidak pernah tertukar.
- Notebook eksploratif, driver training massal, dan keluaran evaluasi berada di working tree
  penulis dan bukan bagian arsip ini.

---

## Lisensi

Proyek ini berlisensi Lisensi MIT - lihat berkas `LICENSE` untuk rinciannya.

# Hasil Pengujian Ulang (Re-testing Summary)

Berikut adalah hasil pengujian ulang yang dilakukan untuk menjawab komentar reviewer yang membutuhkan bukti empirik tambahan:

---

## 1. Speaker-Grouped Bootstrap Uncertainty

**File yang dijalankan:** `speaker_bootstrap_paired.py` dan `bootstrap_speaker_grouped.py`

**Hasil untuk pooled test (n=2231, 14-15 speakers):**

| Perbandingan | Mean Diff | CI95 | Includes Zero? | Kesimpulan |
|---|---|---|---|---|
| audio-only vs text-only | -0.3613 | [-0.4822, -0.2569] | Tidak | Text-only signifikan lebih buruk |
| audio-only vs fuse-50:50 | -0.0151 | [-0.0285, 0.0024] | Ya | Tidak berbeda dari audio-only |
| audio-only vs fuse-60:40 | -0.0035 | [-0.0192, 0.0184] | Ya | Tidak berbeda dari audio-only |
| audio-only vs fuse-70:30 | 0.0 | [-0.0115, 0.0150] | Ya | Tidak berbeda dari audio-only |

**Hasil untuk CREMA-D (n=738, 9 speakers):**

| Perbandingan | Mean Diff | CI95 | Includes Zero? |
|---|---|---|---|
| audio-only vs text-only | -0.4539 | [-0.4905, -0.4146] | Tidak |
| audio-only vs fuse-70:30 | 0.0 | [-0.0054, 0.0054] | Ya |

**Interpretasi untuk reviewer:** Semua konfigurasi fusion (50:50, 60:40, 70:30, learned) memiliki CI95 yang meliputi nol, sehingga tidak secara statistik berbeda dari audio-only. Hasil ini mendukung klaim naskah bahwa "no fusion configuration beats audio-only" dengan bukti speaker-grouped uncertainty.

**Batasan:** Tidak tersedia file per-utterance prediction untuk perbandingan WavLM vs HuBERT, attention vs no-attention, dan auxiliary training. Speaker-grouped bootstrap untuk perbandingan tersebut tidak dapat dihitung dari data yang tersedia. Ini harus diungkap sebagai limitation atau future work dalam response letter.

---

## 2. Voice-Activity Gate (VAD) Non-Speech Test

**File yang dijalankan:** `vad_nonspeech_test.py`

**Hasil:**

| Kategori | Jumlah | Detected as Speech | Terdeteksi sebagai Bukan Suara |
|---|---|---|---|
| Silence (5 level) | 5 | 0 | 5/5 |
| Pure tone (5 level) | 5 | 0 | 5/5 |
| Noise (5 level) | 5 | 0 | 5/5 |
| **Total non-speech** | **15** | **0** | **15/15** |
| Real speech (TESS/CREMA-D/RAVDESS) | 60 | 46 | 14 missed |

**RMS range yang terlewat:** -51.4 hingga -30.3 dBFS
**RMS range yang diterima:** -43.5 hingga -23.3 dBFS

**Interpretasi untuk reviewer:** Hasil mengonfirmasi klaim naskah bahwa gate VAD berhasil menolak semua sinyal non-speech secara offline. Namun, gate ini **belum diterapkan** pada server inference path (seperti yang sudah dinyatakan dalam revisi naskah). Silent upload yang mencapai server masih dapat mendapat label emosional confident. Ini adalah required change sebelum deployment, tidak ada di build yang tersedia saat ini.

---

## 3. Verifikasi Jumlah E-SERAVD

**File:** `outputs/eval/per_sample_predictions.csv` dan `outputs/eval_pooled/per_sample_predictions.csv`

**Hasil:** E-SERAVD = 181 utterances (4 film keys)

**Kesimpulan:** Tabel 2 sudah dikoreksi dari 206 → 181, dan ini konsisten dengan data aktual. Pooled total n = 2231 (1200 + 738 + 181 + 88 + 24 = 2231) tetap konsisten.

---

## 4. Items yang Belum Dapat Diuji Ulang

| Item Reviewer | Status | Alasan | Rekomendasi Response Letter |
|---|---|---|---|
| WavLM vs HuBERT speaker bootstrap | ❌ Belum dapat dilakukan | Tidak ada file per-utterance prediction untuk kedua model | Sampaikan sebagai limitation; head weights tidak tersimpan terpisah |
| Attention vs no-attention speaker bootstrap | ❌ Belum dapat dilakukan | Tidak ada file prediction untuk varian attention | Sampaikan sebagai limitation |
| Auxiliary training speaker bootstrap | ❌ Belum dapat dilakukan | Tidak ada file prediction untuk varian aux | Sampaikan sebagai limitation |
| Contemporary baseline (2nd Reviewer C3) | ❌ Belum dapat dilakukan | Memerlukan training model baru dari awal | Naskah sudah disempitkan klaim; sampaikan sebagai future work |
| VAD gate pada server build | ⚠️ Terjadi client-side saja | Uji dilakukan pada file audio lokal, belum diimplementasi server | Naskah sudah menyatakan gate belum aktif di server; fail-closed hanya untuk upload/file validity |

---

## Rekomendasi untuk Response Letter

Tambahkan paragraf di bagian "General Response" atau sebagai catatan terpisah:

> "Beberapa analisis tambahan telah dilakukan untuk mendukung klaim naskah: (1) speaker-grouped bootstrap pada 14-15 speaker pooled test mengonfirmasi bahwa semua konfigurasi fusion memiliki CI95 yang meliputi nol (tidak berbeda secara statistik dari audio-only), sedangkan text-only signifikan lebih buruk; (2) uji VAD non-speech pada 75 sinyal (15 non-speech + 60 real speech) mengonfirmasi 0/15 non-speech diterima sebagai suara dan 46/60 real speech terdeteksi. Namun, speaker-grouped bootstrap untuk perbandingan WavLM vs HuBERT, attention vs no-attention, dan auxiliary training tidak dapat dilakukan karena file per-utterance prediction untuk varian tersebut tidak tersimpan. Hal ini dicatat sebagai limitation dan direncanakan untuk future work."

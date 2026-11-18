# LEKSIKON AFECTIF BILINGUAL Fem-PsychMonitor — README

Versi: v1 | File: en.json (1.907 kata), id.json (1.802 kata), lexicon_meta.json

## 1. Sumber (bukan karangan)
- EN: NRC Emotion Lexicon v0.92 (Mohammad & Turney 2013), anotasi crowdsourcing biner,
  gratis untuk riset dengan sitasi wajib. Pemetaan: joy->happy, sadness->sad, anger->angry,
  fear->fearful, disgust->disgust.
- ID: (a) nrc_id.json = terjemahan Indonesia EmoLex (EmoTweetID 2025; catatan: hasil Google
  Translate — limitasi terdokumentasi); (b) daftar kata kunci peer-review Ricco48 et al. 2022
  (Data in Brief) per emosi; love->happy; (c) slang percakapan terkutip satu-per-satu.
- Netral: daftar fungsional kecil (EN: okay/fine/normal/...; ID: biasa/normal/santai/... dari
  Ricco48); netral terutama via fallback tanpa-hit (bukan klaim leksikal).
- Acuan struktur kategori ID: Shaver et al. 2001 (cinta/senang/marah/takut/sedih).

## 2. Aturan seleksi (deterministik, terdokumentasi di lexicon_meta.json)
- Satu kata dipakai HANYA bila tepat SATU dari 5 emosi target (multi-target dibuang ambigu).
- Prioritas tabrakan ID: NRC > kata kunci peer-review > slang.
- Morfologi Indonesia TIDAK digelembungkan di kamus; ditangani saat matching via stemming
  ringan (strip prefiks di-/me-/men-/meny-/meng-/mem-/ter-/ber-/ke-/se-/pe- + substitusi
  meny->s, men->t + strip sufiks -nya/-ku/-mu/-lah/-kah/-pun/-an/-i/-kan). EN mengandalkan
  bentuk infleksi yang sudah ada di NRC.

## 3. Validasi jujur (transcripts_female.csv)
- Stemming: 9/9 kata uji (menangis->tangis, dimarahi->marah, ...).
- Coverage: IndoWave 97.3% (efek kata ulasan produk "bagus" — false positive known),
  E-SERAVD 22.8%, TESS 10.7%, CREMA-D 7.6%, RAVDESS 0.2% (kalimat acted netral).
- Keterbatasan tercatat: tanpa konteks/negasi; kata konten positif belum tentu emosi bahagia.
  Mitigasi desain: bobot audio 60% + tune di val.

## 4. Uji lanjutan berbasis frekuensi train (negatif, didokumentasikan)
- 37 kandidat diskriminatif-train DITOLAK: pola menunjukkan artefak topik/film
  ("nyokap"/"beli"/"see" 60-100% satu emosi karena adegan, bukan emosi).
- Varian tersaring-presisi (>=3 hit, presisi >=50% di train): EN lolos NOL kata,
  ID lolos 3 kata (baik/sayang/suka); text-only test 0.1721 vs 0.1699 penuh: tak ada gain.
- Mekanisme teridentifikasi: kata target TESS ("alarm", "love", ...) diucapkan di SEMUA
  emosi (presisi ~0.17 = chance); ujaran acted netral; ASR film ber-noise.
- Keputusan: leksikon v1 dipertahankan; fusi keyword dilaporkan negatif di korpus acted.

## 5. Kejujuran angka
- 37 kandidat diskriminatif-train DITOLAK: pola menunjukkan artefak topik/film
  ("nyokap"/"beli"/"see" 60-100% satu emosi karena adegan, bukan emosi).
- Varian tersaring-presisi (>=3 hit, presisi >=50% di train): EN lolos NOL kata,
  ID lolos 3 kata (baik/sayang/suka); text-only test 0.1721 vs 0.1699 penuh: tak ada gain.
- Mekanisme teridentifikasi: kata target TESS ("alarm", "love", ...) diucapkan di SEMUA
  emosi (presisi ~0.17 = chance); ujaran acted netral; ASR film ber-noise.
- Keputusan: leksikon v1 dipertahankan; fusi keyword dilaporkan negatif di korpus acted.
- Jumlah (1907/1802) BERBEDA dari draft (381/424): ini hasil metode, bukan tuning mencocokkan.
  Naskah wajib direvisi angkanya + sitasi NRC ditambahkan.
- Lisensi: NRC gratis untuk riset; aplikasi komersial butuh lisensi NRC.

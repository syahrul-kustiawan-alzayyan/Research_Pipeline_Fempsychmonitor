# 01 — Preprocessing

Filter dataset female-only, pembuatan split speaker-disjoint, dan leakage audit.

## File

| File | Fungsi |
|---|---|
| `check_split.py` | Verifikasi tidak ada speaker overlap antara train/val/test (leakage audit) |
| `frozen_val_test.py` | Membekukan split val/test agar reproducible lintas run |
| `cross_gender_multisplit.py` | Membuat 5 partisi speaker-disjoint untuk eksperimen cross-gender (CREMA-D) |
| `tess_reverse.py` | Koreksi label TESS; eksklusi 400 utterance pleasant-surprise |
| `extract_male.py` | Identifikasi dan ekslusi speaker pria per corpus |
| `recompute_test_features.py` | Ekstrak ulang fitur set test setelah split dibekukan |
| `decide_normalisation.py` | Menentukan strategi normalisasi fitur (per-column standardization) |
| `inventory_crossgender.py` | Inventarisasi hasil eksperimen cross-gender antar partisi |

## Urutan Eksekusi

1. `extract_male.py` — identifikasi speaker pria
2. `tess_reverse.py` — koreksi label TESS
3. `frozen_val_test.py` — bekukan split
4. `check_split.py` — audit leakage
5. `cross_gender_multisplit.py` — buat partisi cross-gender
6. `decide_normalisation.py` — tentukan normalisasi
7. `recompute_test_features.py` — ekstrak ulang fitur test
8. `inventory_crossgender.py` — rangkum hasil cross-gender

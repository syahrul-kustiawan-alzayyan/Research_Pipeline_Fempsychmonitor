# 07 — Benchmark

Pengukuran latensi komponen, load test server WavLM, dan benchmark end-to-end.

## File

| File | Fungsi |
|---|---|
| `bench_latency.py` | Benchmark latensi per komponen: MFCC head, WavLM encoder+head, text model, Whisper (Table 6 jurnal) |
| `bench_e2e.py` | Benchmark end-to-end: load → transkripsi → SSL inference → text scoring → fusion (rata-rata 1.6 s/utterance) |
| `loadtest_wavlm.py` | Load test WavLM encoder: saturasi pada 2.71 inf/s (3-s audio, 12-core CPU) (Table 10 jurnal) |
| `merge_loadtest.py` | Agregasi dan rangkuman hasil load test dari multiple run |

## Hasil (jurnal)

**Latensi komponen (20 utterances, 10 threads):** lihat Table 6

**Field latency (phone → Cloudflare tunnel → laptop CPU):**

| Audio | p50 | p95 |
|---|---|---|
| 2 detik | 1.23 s | 1.64 s |
| 5 detik | 2.05 s | 5.16 s |
| 10 detik | 3.68 s | 3.89 s |

**Server capacity (WavLM resident, 12-core, 8 GB):**

| Audio | Throughput |
|---|---|
| 3 detik | 2.71 inf/s |
| 10 detik | 0.74 inf/s |

Transcription (faster-whisper) mendominasi field latency (69% dari total).

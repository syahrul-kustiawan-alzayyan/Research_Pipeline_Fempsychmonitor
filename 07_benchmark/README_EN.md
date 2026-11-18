# 07 — Benchmark

Component latency measurements, WavLM server load testing, and end-to-end benchmarks.

## Files

| File | Purpose |
|---|---|
| `bench_latency.py` | Per-component latency benchmark: MFCC head, WavLM encoder+head, text model, Whisper (Table 6) |
| `bench_e2e.py` | End-to-end benchmark: load → transcribe → SSL inference → text scoring → fusion (avg 1.6 s/utterance) |
| `loadtest_wavlm.py` | WavLM encoder load test: saturates at 2.71 inf/s (3-s audio, 12-core CPU) (Table 10) |
| `merge_loadtest.py` | Aggregate and summarise load test results across multiple runs |

## Results (paper)

**Component latency (20 utterances, 10 threads):** see Table 6

**Field latency (phone → Cloudflare tunnel → laptop CPU):**

| Audio | p50 | p95 |
|---|---|---|
| 2 s | 1.23 s | 1.64 s |
| 5 s | 2.05 s | 5.16 s |
| 10 s | 3.68 s | 3.89 s |

**Server capacity (WavLM resident, 12-core, 8 GB):**

| Audio | Throughput |
|---|---|
| 3 s | 2.71 inf/s |
| 10 s | 0.74 inf/s |

Transcription (faster-whisper) dominates field latency (69% of total).

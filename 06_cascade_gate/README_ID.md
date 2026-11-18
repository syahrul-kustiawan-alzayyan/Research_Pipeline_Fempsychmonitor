# 06 — Cascade & Gate

Evaluasi sistem cascade (on-device → server) dan coverage gate.

## File

| File | Fungsi |
|---|---|
| `cascade_eval.py` | Evaluasi cascade: MFCC on-device mengeskalaikan utterance low-margin ke server SSL |
| `cascade_vs_random.py` | Perbandingan margin routing vs random routing pada matched escalation rate |
| `gated_eval.py` | Evaluasi dengan gating logic (voice activity + confident-switch) |
| `gate_cov.py` | Coverage gate: t=0 tanpa keyword hits (baseline gate) |

## Hasil (jurnal, TESS n=1200)

| Kondisi | Akurasi |
|---|---|
| On-device MFCC only | 69.7% |
| Always escalate (SSL) | 94.0% |
| Cascade 20% escalation | 76.9% |
| Cascade 50% escalation | 82.1% |
| Random routing 20% | 74.5% |
| Random routing 50% | 81.8% |
| Margin gain vs random | +2.0 / +0.3 poin |
| Oracle ceiling | 98.7% |

## Kesimpulan
Margin ranking hanya memberi +2 poin di atas random routing — cascade adalah
**cost knob** (trade-off latensi vs akurasi), bukan mekanisme seleksi yang superior.

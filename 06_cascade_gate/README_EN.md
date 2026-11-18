# 06 — Cascade & Gate

Evaluation of the cascade system (on-device → server) and coverage gate.

## Files

| File | Purpose |
|---|---|
| `cascade_eval.py` | Cascade evaluation: on-device MFCC escalates low-margin utterances to server SSL |
| `cascade_vs_random.py` | Margin routing vs random routing comparison at matched escalation rates |
| `gated_eval.py` | Evaluation with gating logic (voice activity + confident-switch) |
| `gate_cov.py` | Coverage gate: t=0 without keyword hits (baseline gate) |

## Results (paper, TESS n=1200)

| Condition | Accuracy |
|---|---|
| On-device MFCC only | 69.7% |
| Always escalate (SSL) | 94.0% |
| Cascade 20% escalation | 76.9% |
| Cascade 50% escalation | 82.1% |
| Random routing 20% | 74.5% |
| Random routing 50% | 81.8% |
| Margin gain over random | +2.0 / +0.3 points |
| Oracle ceiling | 98.7% |

## Conclusion
Margin ranking yields only +2 points over random routing — the cascade is a
**cost knob** (latency vs accuracy trade-off), not a superior selection mechanism.

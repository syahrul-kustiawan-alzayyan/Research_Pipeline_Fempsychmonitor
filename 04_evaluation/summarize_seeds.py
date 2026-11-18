# -*- coding: utf-8 -*-
"""Ringkasan 3-seed Opsi B: full-attention vs no_transformer per korpus."""
import json
import os
import statistics as st

BASE = "outputs/retrain_torch"
SEEDS = [7, 42, 123]
ORDER = ["TESS", "CREMA-D", "RAVDESS", "E-SERAVD", "IndoWaveSentiment"]


def arm(ds, full):
    tag = "single_%s_full" % ds if full else "single_%s" % ds
    d = os.path.join(BASE, tag)
    out = {}
    if not os.path.isdir(d):
        return out
    for sd in SEEDS:
        f = os.path.join(d, "metrics_seed%d.json" % sd)
        if os.path.exists(f):
            out[sd] = json.load(open(f))
    return out


def fmt(d, sd):
    return "%.4f" % d[sd]["accuracy"] if sd in d else "  --  "


sys_rows = []
hdr = ("%-18s %5s | %-8s %-8s %-8s | %-8s %-8s %-8s | %-7s %-7s"
       % ("corpus", "n", "no-7", "no-42", "no-123",
          "fu-7", "fu-42", "fu-123", "no_mean", "fu_mean"))
print(hdr)
print("-" * len(hdr))
for ds in ORDER:
    a, b = arm(ds, False), arm(ds, True)
    if not a and not b:
        continue
    n = (list(b.values()) or list(a.values()))[0]["n_test"]
    av = [a[s]["accuracy"] for s in SEEDS if s in a]
    bv = [b[s]["accuracy"] for s in SEEDS if s in b]
    am = st.mean(av) if len(av) == 3 else None
    bm = st.mean(bv) if len(bv) == 3 else None
    print("%-18s %5d | %-8s %-8s %-8s | %-8s %-8s %-8s | %-7s %-7s"
          % (ds, n, fmt(a, 7), fmt(a, 42), fmt(a, 123),
             fmt(b, 7), fmt(b, 42), fmt(b, 123),
             ("%.4f" % am) if am else "  n/a ",
             ("%.4f" % bm) if bm else "  n/a "))
    if am and bm:
        sys_rows.append((ds, n, am, bm, bv[0] - bv[2], bv[1] - bv[0],
                         bv[2] - bv[1]))

print()
print("Efek arsitektur (full - no), korpus dengan n cukup:")
print("%-18s %5s %9s %9s %8s %10s %10s"
      % ("corpus", "n", "no_mean", "fu_mean", "delta", "fu_spread", "s.d.(fu)"))
for ds, n, am, bm, s1, s2, s3 in sys_rows:
    sp = max(s1, s2, s3) - min(s1, s2, s3)
    sd = st.stdev([s1, s2, s3])
    print("%-18s %5d %9.4f %9.4f %+7.1fpt %10.4f %10.4f"
          % (ds, n, am, bm, (bm - am) * 100, sp, sd))

usable = [r for r in sys_rows if r[1] >= 88]
print()
print("Rata-rata delta untuk n>=88: %+.2f poin"
      % (st.mean([r[3] - r[2] for r in usable]) * 100))
print("Rentang no_transformer (n>=88): %.4f - %.4f"
      % (min(r[2] for r in usable), max(r[2] for r in usable)))
print("Rentang full-attention (n>=88): %.4f - %.4f"
      % (min(r[3] for r in usable), max(r[3] for r in usable)))
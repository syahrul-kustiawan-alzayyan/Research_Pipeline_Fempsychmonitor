# -*- coding: utf-8 -*-
"""Ringkasan final baris pooled Tabel 2 (3 seed, dua arm)."""
import json
import os
import statistics as st
import sys

BASE = "outputs/retrain_torch"
SEEDS = [7, 42, 123]


def out(s):
    sys.stdout.write((s + "\n").encode("ascii", "replace").decode("ascii"))


def read(arm):
    d = {}
    for sd in SEEDS:
        f = os.path.join(BASE, arm, "metrics_seed%d.json" % sd)
        if os.path.exists(f):
            m = json.load(open(f))
            d[sd] = (m["accuracy"], m["macro_f1"], m["n_test"])
    return d


no = read("pooled_no_transformer")
at = read("pooled_full")

out("pooled joint 6-class, n_test=%d" % (list(no.values())[0][2]))
out("%-6s %10s %10s %10s %10s" % ("seed", "no-attn", "no-attn F1", "+attn", "+attn F1"))
for sd in SEEDS:
    a = no.get(sd)
    b = at.get(sd)
    out("%-6s %10s %10s %10s %10s" % (
        sd,
        "%.4f" % a[0] if a else "--", "%.4f" % a[1] if a else "--",
        "%.4f" % b[0] if b else "--", "%.4f" % b[1] if b else "--"))

for name, dd in (("no-attn", no), ("+attn", at)):
    acc = [dd[s][0] for s in SEEDS if s in dd]
    f1 = [dd[s][1] for s in SEEDS if s in dd]
    out("  %-8s n=%d  mean acc=%.4f  mean F1=%.4f  rentang %.4f-%.4f"
        % (name, len(acc), st.mean(acc), st.mean(f1), min(acc), max(acc)))

if len(no) == 3 and len(at) == 3:
    da = st.mean([no[s][0] for s in SEEDS])
    db = st.mean([at[s][0] for s in SEEDS])
    out("  DELTA (+attn - no-attn) = %+.4f (%+.2f pt)" % (db - da, (db - da) * 100))
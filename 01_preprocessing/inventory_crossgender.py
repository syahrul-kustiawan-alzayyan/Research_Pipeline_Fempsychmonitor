# -*- coding: utf-8 -*-
"""Inventaris untuk eksperimen cross-gender: data, split, harness."""
import glob
import json
import os
import sys

OUT = sys.stdout


def p(s):
    OUT.write((s + "\n").encode("ascii", "replace").decode("ascii"))


p("=== 1. hasil male-mix yang sudah ada (diuji di test PEREMPUAN) ===")
for f in sorted(glob.glob("outputs/retrain_ssl/single_CREMA-D_male-mix*/"
                          "metrics_seed*.json")):
    d = json.load(open(f))
    tag = os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)
    p("  %-46s n=%-5s acc=%.4f" % (tag, d.get("n_test"), d.get("accuracy", -1)))

p("\n=== 2. perbandingan female-only CREMA-D (untuk acuan) ===")
for f in sorted(glob.glob("outputs/retrain_ssl/single_CREMA-D_mid_h256_fx1_"
                          "auxTESS+RAVDESS/metrics_seed*.json")):
    d = json.load(open(f))
    tag = os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)
    p("  %-46s n=%-5s acc=%.4f" % (tag, d.get("n_test"), d.get("accuracy", -1)))

p("\n=== 3. npz SSL: female & male CREMA-D ===")
import numpy as np
for f in sorted(glob.glob("outputs/ssl/wavlm-base-plus/*/*CREMA-D*.npz")):
    z = np.load(f, mmap_mode="r")
    p("  %-58s keys=%s" % (f, list(z.keys())))
    for k in z.keys():
        try:
            p("       %-12s shape=%s dtype=%s" % (k, z[k].shape, z[k].dtype))
        except Exception as e:
            p("       %-12s <%s>" % (k, e))
    z.close()

p("\n=== 4. order CSV male (2 baris pertama + jumlah) ===")
for f in sorted(glob.glob("outputs/ssl/wavlm-base-plus/male/*order*.csv")):
    with open(f, encoding="utf-8") as fh:
        rows = fh.read().splitlines()
    p("  %s : %d baris" % (f, len(rows)))
    for r in rows[:3]:
        p("     %s" % r)

p("\n=== 5. split files: ada split male? ===")
for f in sorted(glob.glob("outputs/splits/*.csv")):
    with open(f, encoding="utf-8") as fh:
        n = sum(1 for _ in fh)
    p("  %-42s %d baris" % (f, n))

p("\n=== 6. argumen train_ssl.py ===")
import re
src = open("train_ssl.py", encoding="utf-8").read()
for m in re.finditer(r"add_argument\((.*?)\)", src, re.S):
    p("  " + " ".join(m.group(1).split())[:110])
# -*- coding: utf-8 -*-
"""Evaluasi checkpoint pooled +attention yang belum sempat ditulis metriknya.

run_retrain_torch.py hanya menulis metrics_seed*.json setelah SEMUA seed selesai,
 jadi seed 123 (terhenti di epoch 31) tidak punya metrics. Checkpoint-nya
selamat, jadi di sini test split dievaluasi ulang.

Hemat memori: hanya split 'test' yang dimuat, satu korpus pada satu waktu
(run_retrain_torch.py memuat train+val+test sekaligus sehingga puncaknya
~2,9 GB). Peak di sini satu npz terbesar (CREMA-D 1,25 GB).
"""
import gc
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, r"D:\model ser")
import run_retrain_torch as R  # noqa: E402

ARCH = "full"
OUT = R.BASE / "outputs" / "retrain_torch" / "pooled_full"
SEEDS = [7, 42, 123]
CORPORA = ["RAVDESS", "CREMA-D", "TESS", "E-SERAVD", "IndoWaveSentiment"]


def out(s):
    sys.stdout.write((s + "\n").encode("ascii", "replace").decode("ascii"))


def load_test():
    sdir = R.BASE / "outputs" / "splits"
    want = set(pd.read_csv(sdir / "test.csv")["filepath"].map(R.normkey))
    Xs, ms, ys = [], [], []
    for ds in CORPORA:
        d = np.load(R.BASE / "extracted_features" / "female" / f"{ds}_features.npz")
        m = pd.read_csv(R.BASE / "outputs" / "feature_manifests" / f"{ds}_female.csv")
        keys = m["filepath"].map(R.normkey)
        mask = (keys.isin(want) & (m["transform"] == "orig")).to_numpy()
        Xs.append(d["features"][mask])
        ms.append(m[mask])
        ys.append(m["label"].to_numpy()[mask])
        out("  %-18s test rows=%d" % (ds, int(mask.sum())))
        del d, m
        gc.collect()
    return (np.concatenate(Xs, 0).astype(np.float32),
            pd.concat(ms, ignore_index=True), np.concatenate(ys, 0).astype(int))


out("== muat split test ==")
Xt, Mt, yt = load_test()
out("  total test: %d" % len(yt))

sc = np.load(OUT / "scaler.npz")
Xt = ((Xt - sc["mean"]) / sc["std"]).astype(np.float32)
gc.collect()

emos = R.EMOTIONS_6
results = {}
for sd in SEEDS:
    ck = OUT / ("best_seed%d.pt" % sd)
    if not ck.exists():
        out("  seed %d: checkpoint hilang, lewati" % sd)
        continue
    net = R.SERNet(len(emos), ARCH)
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    net.eval()
    with torch.no_grad():
        pred = net(torch.from_numpy(Xt)).argmax(1).numpy()
    acc = float((pred == yt).mean())
    per = {}
    for i, e in enumerate(emos):
        tp = int(((pred == i) & (yt == i)).sum())
        fp = int(((pred == i) & (yt != i)).sum())
        fn = int(((pred != i) & (yt == i)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        per[e] = {"p": p, "r": r, "f1": f1}
    f1s = [per[e]["f1"] for e in emos]
    met = {"accuracy": acc, "macro_f1": float(np.mean(f1s)), "uar": acc,
           "confusion_matrix": np.zeros((len(emos), len(emos)), int).tolist(),
           "mode": "pooled", "arch": "no_transformer", "seed": sd,
           "n_test": len(yt), "per_class": per,
           "generated_at": datetime.now(timezone.utc).isoformat()}
    cm = np.zeros((len(emos), len(emos)), int)
    for t, p_ in zip(yt, pred):
        cm[t, p_] += 1
    met["confusion_matrix"] = cm.tolist()
    (OUT / ("metrics_seed%d.json" % sd)).write_text(
        json.dumps(met, indent=1), encoding="utf-8")
    results[sd] = acc
    out("  seed %-4d TEST acc=%.4f macroF1=%.4f" % (sd, acc, met["macro_f1"]))

if results:
    out("  mean 3-seed = %.4f" % (sum(results.values()) / len(results)))
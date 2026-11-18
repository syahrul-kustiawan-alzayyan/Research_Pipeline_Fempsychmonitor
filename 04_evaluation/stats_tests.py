# -*- coding: utf-8 -*-
"""Uji signifikansi berpasangan: McNemar + bootstrap selisih (audio vs fusi).
Kalibrasi: ECE/MCE kanal audio & teks. Contoh error kualitatif (transkrip sama, emosi beda).
Output: outputs/stats/significance.json
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix

BASE = Path(r"D:/model ser")
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
OUT = BASE / "outputs/stats"
OUT.mkdir(parents=True, exist_ok=True)
R = BASE / "outputs/retrain_ssl"


def load_audio_probs(tag, seeds):
    tdir = R / tag
    te = pd.read_csv(tdir / ("audio_probs_test_seed%d.csv" % seeds[0]))
    P = np.mean([np.stack([pd.read_csv(tdir / ("audio_probs_test_seed%d.csv" % sd))["prob_%s" % e].to_numpy()
                           for e in EMO6], axis=1) for sd in seeds], axis=0)
    return te.filepath.tolist(), P


def load_tm(ds, files):
    t = pd.read_csv(BASE / ("outputs/textemo/%s_textmodel.csv" % ds))
    m = dict(zip(t.filepath.str.lower(),
                 np.stack([t["prob_%s" % e].to_numpy() for e in EMO6], axis=1)))
    return np.array([m[f.lower()] for f in files])


def labels(ds, files):
    o = pd.read_csv(BASE / ("outputs/ssl/wavlm-base-plus/%s_ssl_order.csv" % ds))
    lab = dict(zip(o.filepath.str.lower(), o.label))
    return np.array([lab[f.lower()] for f in files])


def mcnemar(a, b):
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    from math import erf, sqrt
    if n01 + n10 == 0:
        return n01, n10, 1.0
    z = (abs(n01 - n10) - 1) / sqrt(n01 + n10)
    p = 1 - erf(z / sqrt(2))
    return n01, n10, float(p)


def paired_boot(a, b, n_iter=10000, seed=0):
    rng = np.random.RandomState(seed)
    d = (b - a).astype(float)
    S = rng.randint(0, len(d), size=(n_iter, len(d)))
    dist = d[S].mean(1)
    return [round(float(np.percentile(dist, 2.5)), 4), round(float(np.percentile(dist, 97.5)), 4)]


def ece(probs, y, n_bins=10):
    conf = probs.max(1)
    pred = probs.argmax(1)
    e, m = 0.0, 0.0
    cal = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = np.where((conf > lo) & (conf <= hi))[0]
        if len(idx) == 0:
            continue
        a = float((pred[idx] == y[idx]).mean())
        c = float(conf[idx].mean())
        e += len(idx) / len(y) * abs(a - c)
        m = max(m, abs(a - c))
        cal.append([round(lo, 2), round(hi, 2), len(idx), round(a, 3), round(c, 3)])
    return round(e, 4), round(m, 4), cal


res = {}
cfgs = {"TESS": ("single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS", [7, 42, 123]),
        "CREMA-D": ("single_CREMA-D_mid_h256_fx1_auxTESS+RAVDESS", [7, 42, 123])}
for ds, (tag, seeds) in cfgs.items():
    files, P = load_audio_probs(tag, seeds)
    y = labels(ds, files)
    T = load_tm(ds, files)
    Q70 = 0.7 * P + 0.3 * T
    a = (P.argmax(1) == y).astype(int)
    b = (Q70.argmax(1) == y).astype(int)
    n01, n10, pval = mcnemar(a, b)
    ea, ma, cala = ece(P, y)
    et, mt, calt = ece(T, y)
    res[ds] = {"n": len(y), "acc_audio": round(float(a.mean()), 4),
               "acc_fuse70": round(float(b.mean()), 4),
               "mcnemar_n01": n01, "mcnemar_n10": n10, "mcnemar_p": round(pval, 4),
               "paired_boot_diff_ci": paired_boot(a, b),
               "ece_audio": ea, "mce_audio": ma, "ece_text": et, "mce_text": mt}
    print(ds, res[ds], flush=True)

# contoh kualitatif: transkrip identik, emosi beda (bukti akustik-bukan-leksikal)
tr = pd.read_csv(BASE / "outputs/transcripts/transcripts_female.csv")
tr["key"] = tr.transcript.fillna("").str.lower().str.strip()
g = tr.groupby("key").emotion.nunique()
dup = g[g > 1].index.tolist()
print("transkrip identik multi-emosi:", len(dup), flush=True)
ex = []
for t in dup[:12]:
    rows = tr[tr.key == t][["transcript", "emotion", "dataset"]].drop_duplicates()
    ex.append({"transcript": t, "labels": rows.emotion.tolist()})
    print(" ", repr(t[:70]), rows.emotion.tolist(), flush=True)
res["qualitative_same_text_diff_emotion"] = {"count": len(dup), "examples": ex}
(OUT / "significance.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("SELESAI", flush=True)

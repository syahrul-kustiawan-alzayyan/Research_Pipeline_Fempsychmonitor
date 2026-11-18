# -*- coding: utf-8 -*-
"""P1: cascade adaptif — model kecil on-device (MFCC) + eskalasi ke SSL (VPS).
Kalibrasi suhu tiap kanal di val; ukur akurasi vs fraksi eskalasi di test YAF (n=1200, pasangan per-file).
Output: outputs/cascade/metrics.json + curve.png
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(r"D:/model ser")
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
MFCC = BASE / "outputs/retrain_torch/single_TESS_auxCREMA-D+RAVDESS"
SSLD = BASE / "outputs/retrain_ssl/single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS"
OUT = BASE / "outputs/cascade"
OUT.mkdir(parents=True, exist_ok=True)


def load_probs(path):
    p = pd.read_csv(path)
    return p, np.stack([p["prob_%s" % e].to_numpy() for e in EMO6], axis=1)


def apply_T(P, T):
    L = np.log(np.clip(P, 1e-9, 1.0)) / T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def fit_T(Pv, yv):
    best_T, best_n = 1.0, 1e18
    for T in np.arange(0.2, 5.01, 0.1):
        v = float(-np.log(np.clip(apply_T(Pv, T)[np.arange(len(yv)), yv], 1e-9, 1.0)).mean())
        if v < best_n:
            best_n, best_T = v, float(T)
    return best_T, best_n


# --- MFCC val/test (single seed 7) ---
mfiles = sorted(MFCC.glob("audio_probs_*single7.csv"))
print("mfcc:", [f.name for f in mfiles])
Pv_m, yv_m, Pt_m, yt_m, files = None, None, None, None, None
# peta label dari ssl order (pemetaan label konsisten)
o = pd.read_csv(BASE / "outputs/ssl/wavlm-base-plus/TESS_ssl_order.csv")
lab = dict(zip(o.filepath.str.lower(), o.label))
for f in mfiles:
    p, P = load_probs(f)
    y = np.array([lab[x.lower()] for x in p.filepath])
    if "val" in f.name:
        Pv_m, yv_m = P, y
    else:
        Pt_m, yt_m, files = P, y, p.filepath.tolist()

# --- SSL val/test: forward checkpoint seed7 di val; test = ensemble tersedia? pakai seed7+42+123 ---
import sys
sys.path.insert(0, str(BASE))
from fuse_ssl import val_probs
Pv_s, Mv = val_probs("TESS", SSLD.name, [7, 42, 123])
yv_s = Mv["label"].to_numpy(int)
Pts = []
for sd in [7, 42, 123]:
    p, P = load_probs(SSLD / ("audio_probs_test_seed%d.csv" % sd))
    Pts.append(P)
Pt_s = np.mean(Pts, axis=0)
te0 = pd.read_csv(SSLD / "audio_probs_test_seed7.csv")
yt_s = np.array([lab[x.lower()] for x in te0.filepath])
assert (yt_m == yt_s).all(), "test tidak sejajar!"
files_s = te0.filepath.tolist()

Tm, nm = fit_T(Pv_m, yv_m)
Ts, ns = fit_T(Pv_s, yv_s)
print("T_mfcc=%.1f NLL=%.3f | T_ssl=%.1f NLL=%.3f" % (Tm, nm, Ts, ns))
Cm = Pt_m  # proposisi mentah; temperatur monoton tak mengubah ranking -> tau menyerapnya
Cs = Pt_s
srt = np.sort(Cm, axis=1)
margin = srt[:, -1] - srt[:, -2]  # kecil = ragu -> eskalasi
conf_m = Cm.max(1)
acc_m = float((Cm.argmax(1) == yt_m).mean())
acc_s = float((Cs.argmax(1) == yt_m).mean())
print("audio-kecil=%.4f ssl=%.4f" % (acc_m, acc_s))
print("CATATAN: T val jenuh (NLL~0) -> kalibrasi degenerat; cascade memakai ranking margin.")

curve = []
order = np.argsort(margin, kind="stable")
for frac in np.arange(0.0, 1.001, 0.02):
    k = int(len(yt_m) * frac)
    esc = np.zeros(len(yt_m), bool)
    esc[order[:k]] = True
    pred = np.array([Cs[i].argmax() if esc[i] else Cm[i].argmax() for i in range(len(yt_m))])
    curve.append({"tau": None, "esc": round(float(esc.mean()), 4),
                  "acc": round(float((pred == yt_m).mean()), 4)})
curve = pd.DataFrame(curve)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(curve.esc, curve.acc, marker="o", ms=3)
ax.axhline(acc_m, ls="--", label="on-device saja (%.3f)" % acc_m)
ax.axhline(acc_s, ls="--", label="selalu eskalasi (%.3f)" % acc_s)
ax.set_xlabel("Fraksi eskalasi ke VPS")
ax.set_ylabel("Akurasi test (n=1200)")
ax.set_title("Cascade adaptif: akurasi vs biaya eskalasi (TESS lintas-speaker)")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "curve.png", dpi=150)
res = {"T_mfcc": Tm, "T_ssl": Ts, "acc_small": acc_m, "acc_ssl": acc_s,
       "curve": curve.to_dict("records")}
(OUT / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
# titik operasi: eskalasi ~20% dan ~50%
for e in [0.2, 0.5]:
    r = curve.iloc[(curve.esc - e).abs().argsort()[:1]].iloc[0]
    print("target esc~%.1f -> esc=%s acc=%s" % (e, r.esc, r.acc))
print("SELESAI")

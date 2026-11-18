"""Kalibrasi suhu kanal teks (fit T di val, NLL) + fusi terbobot-confidence di test.
t = massa non-neutral terkalibrasi; final = (1-t)*audio + t*teks.
Jalankan dari D:\\model ser: python calibrate_fuse.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")
sys.path.insert(0, str(BASE))
from fuse_ssl import val_probs, TAG  # noqa

EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
R = BASE / "outputs" / "retrain_ssl"


def load_tm(ds, files):
    t = pd.read_csv(BASE / "outputs" / "textemo" / f"{ds}_textmodel.csv")
    m = dict(zip(t.filepath.str.lower(),
                 np.stack([t[f"prob_{e}"].to_numpy() for e in EMO6], axis=1)))
    return np.array([m.get(f.lower(), np.full(6, 1 / 6)) for f in files])


def apply_T(P, T):
    L = np.log(np.clip(P, 1e-9, 1.0)) / T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def nll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1.0)).mean())


def main():
    res = {}
    for ds, tag in TAG.items():
        tdir = R / tag
        seeds = [int(f.stem.split("seed")[1]) for f in sorted(tdir.glob("metrics_seed*.json"))]
        te = pd.read_csv(tdir / f"audio_probs_test_seed{seeds[0]}.csv")
        P = np.mean([np.stack([pd.read_csv(tdir / f"audio_probs_test_seed{sd}.csv")[f"prob_{e}"].to_numpy()
                               for e in EMO6], axis=1) for sd in seeds], axis=0)
        Pv, Mv = val_probs(ds, tag, seeds)
        yv = Mv["label"].to_numpy(int)
        o = pd.read_csv(BASE / "outputs" / "ssl" / "wavlm-base-plus" / f"{ds}_ssl_order.csv")
        lab = dict(zip(o.filepath.str.lower(), o.label))
        files = te.filepath.tolist()
        y = np.array([lab[f.lower()] for f in files])
        Tv = load_tm(ds, Mv.filepath.tolist())
        Tt = load_tm(ds, files)
        best_T, best_n = 1.0, 1e18
        for T in np.arange(0.2, 5.01, 0.1):
            v = nll(apply_T(Tv, T), yv)
            if v < best_n:
                best_n, best_T = v, float(T)
        print(f"{ds}: T_teks={best_T:.1f} NLL_val {nll(Tv, yv):.3f}->{best_n:.3f}", flush=True)
        Tc = apply_T(Tt, best_T)
        t = Tc.copy(); t[:, 5] = 0
        tmass = t.max(1)
        Q = (1 - tmass)[:, None] * P + tmass[:, None] * Tc
        acc = float((Q.argmax(1) == y).mean())
        a0 = float((P.argmax(1) == y).mean())
        print(f"  audio={a0:.4f} fusi-t-mass={acc:.4f} (t_rata2={tmass.mean():.3f})", flush=True)
        res[ds] = {"T_text": best_T, "audio": round(a0, 4),
                   "fused_tmass": round(acc, 4), "mean_t": round(float(tmass.mean()), 4)}
    (BASE / "outputs" / "eval_ssl_fusion_tm" / "calibrated.json").write_text(
        json.dumps(res, indent=1), encoding="utf-8")
    print("SELESAI", flush=True)


if __name__ == "__main__":
    sys.exit(main())

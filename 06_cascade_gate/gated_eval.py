"""Fusi ber-gerbang di korpus acted (data real): w_teks = f(1 - p_neutral).
Bukti keamanan: gerbang tertutup -> hasil = audio-only (tak merusak).
Output: outputs/eval_ssl_fusion_tm/gated_acted.json
Jalankan dari D:\\model ser: python gated_eval.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
R = BASE / "outputs" / "retrain_ssl"
TAG = {
    "TESS": "single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS",
    "CREMA-D": "single_CREMA-D_mid_h256_fx1_auxTESS+RAVDESS",
    "RAVDESS": "single_RAVDESS_mid_h256_fx1_auxTESS+CREMA-D",
    "E-SERAVD": "single_E-SERAVD_mid_h256_fx1_auxTESS+CREMA-D+RAVDESS",
}


def acc_of(Q, y):
    return float((Q.argmax(1) == y).mean())


def main():
    res = {}
    for ds, tag in TAG.items():
        tdir = R / tag
        seeds = [int(f.stem.split("seed")[1]) for f in sorted(tdir.glob("metrics_seed*.json"))]
        te = pd.read_csv(tdir / f"audio_probs_test_seed{seeds[0]}.csv")
        P = np.mean([np.stack([pd.read_csv(tdir / f"audio_probs_test_seed{sd}.csv")[f"prob_{e}"].to_numpy()
                               for e in EMO6], axis=1) for sd in seeds], axis=0)
        t = pd.read_csv(BASE / "outputs" / "textemo" / f"{ds}_textmodel.csv")
        m = dict(zip(t.filepath.str.lower(),
                     np.stack([t[f"prob_{e}"].to_numpy() for e in EMO6], axis=1)))
        files = te.filepath.tolist()
        T = np.array([m[f.lower()] for f in files])
        o = pd.read_csv(BASE / "outputs" / "ssl" / "wavlm-base-plus" / f"{ds}_ssl_order.csv")
        lab = dict(zip(o.filepath.str.lower(), o.label))
        y = np.array([lab[f.lower()] for f in files])
        gate = 1.0 - T[:, 5]
        variants = {"audio-only": P,
                    "gated w=gate": (1 - gate)[:, None] * P + gate[:, None] * T,
                    "gated w=gate^2": (1 - gate ** 2)[:, None] * P + (gate ** 2)[:, None] * T}
        r = {k: round(acc_of(Q, y), 4) for k, Q in variants.items()}
        r["mean_gate"] = round(float(gate.mean()), 4)
        res[ds] = r
        print(ds, r, flush=True)
    out = BASE / "outputs" / "eval_ssl_fusion_tm"
    (out / "gated_acted.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("SELESAI", flush=True)


if __name__ == "__main__":
    sys.exit(main())

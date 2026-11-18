"""Fusi SSL-audio + model emosi teks (DistilRoBERTa). Sama seperti fuse_ssl.py,
sumber teks = outputs/textemo/{ds}_textmodel.csv. Output: outputs/eval_ssl_fusion_tm/{ds}/metrics.json
Jalankan dari D:\\model ser: python fuse_textmodel.py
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


def main():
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
        Pt = load_tm(ds, files)
        Pv_t = load_tm(ds, Mv.filepath.tolist())
        best_w, best_a = 1.0, -1.0
        for w in np.arange(0, 1.001, 0.05):
            a_ = float((((w * Pv + (1 - w) * Pv_t).argmax(1)) == yv).mean())
            if a_ > best_a:
                best_a, best_w = a_, float(w)
        cfgs = {"audio-only": P, "text-only": Pt,
                "fuse-50:50": 0.5 * P + 0.5 * Pt, "fuse-60:40": 0.6 * P + 0.4 * Pt,
                "fuse-70:30": 0.7 * P + 0.3 * Pt,
                f"learned-w={best_w:.2f}": best_w * P + (1 - best_w) * Pt}
        res = {"dataset": ds, "n_test": len(y), "best_w_val": best_w, "configs": {}}
        for name, Q in cfgs.items():
            pred = Q.argmax(1)
            acc = float((pred == y).mean())
            rs = np.random.RandomState(7)
            S = rs.randint(0, len(y), size=(1000, len(y)))
            b = ((pred == y).astype(float))[S].mean(1)
            f1s = []
            for c in range(6):
                tp = int(((pred == c) & (y == c)).sum())
                fp = int(((pred == c) & (y != c)).sum())
                fn = int(((pred != c) & (y == c)).sum())
                pr = tp / (tp + fp) if tp + fp else 0.0
                rc = tp / (tp + fn) if tp + fn else 0.0
                f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
            res["configs"][name] = {"accuracy": acc,
                                    "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                                    "macroF1": float(np.mean(f1s))}
            print(f"{ds} {name}: acc={acc:.4f} macroF1={np.mean(f1s):.4f}", flush=True)
        out = BASE / "outputs" / "eval_ssl_fusion_tm" / ds
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("SELESAI", flush=True)


if __name__ == "__main__":
    sys.exit(main())

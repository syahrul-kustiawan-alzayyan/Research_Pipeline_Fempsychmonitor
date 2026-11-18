"""Fusi SSL-audio + lexicon-teks (skor kata, tune-di-val, eval-di-test + bootstrap).
Mirip run_fusion.py tapi sumber audio = probabilitas head SSL (frozen WavLM-base-plus).
Probabilitas val direkonstruksi dgn forward checkpoint terbaik (tanpa latih ulang).
Jalankan dari D:\\model ser: python fuse_ssl.py [--only TESS]
Output: outputs/eval_ssl_fusion/{ds}/metrics.json
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE = Path(r"D:/model ser")
sys.path.insert(0, str(BASE))
from train_ssl import SSLHead, single_parts, normkey  # noqa

EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
SSL = BASE / "outputs" / "ssl" / "wavlm-base-plus"
R = BASE / "outputs" / "retrain_ssl"
TAG = {
    "TESS": "single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS",
    "CREMA-D": "single_CREMA-D_mid_h256_fx1_auxTESS+RAVDESS",
    "RAVDESS": "single_RAVDESS_mid_h256_fx1_auxTESS+CREMA-D",
    "E-SERAVD": "single_E-SERAVD_mid_h256_fx1_auxTESS+CREMA-D+RAVDESS",
}
LANG = {"TESS": "en", "CREMA-D": "en", "RAVDESS": "en", "E-SERAVD": "en",
        "IndoWaveSentiment": "id"}
LEX = {l: {e: set(w) for e, w in
            json.loads((BASE / "outputs" / "lexicon" / f"{l}.json").read_text(encoding="utf-8")).items()}
       for l in ["en", "id"]}


def text_probs(files, lang):
    lex = LEX[lang]
    tr = pd.read_csv(BASE / "outputs/transcripts/transcripts_female.csv")
    tmap = dict(zip(tr.filepath.str.lower(), tr.transcript.fillna("").str.lower()))
    P = np.zeros((len(files), 6))
    cov = 0
    for i, f in enumerate(files):
        toks = re.findall(r"[a-z']+", tmap.get(str(f).lower(), ""))
        hits = np.array([sum(t in lex[e] for t in toks) for e in EMO6], float)
        if hits.sum() > 0:
            P[i] = hits / hits.sum()
            cov += 1
        else:
            P[i] = 1.0 / 6
    return P, cov / max(len(files), 1)


def val_probs(ds, tag, seeds):
    d = np.load(SSL / f"{ds}_ssl.npz")["stats"].astype(np.float32)
    m = pd.read_csv(SSL / f"{ds}_ssl_order.csv")
    sub = single_parts(m, ds)
    sc = np.load(R / tag / "scaler.npz")
    Xv = ((d[sub["val"]] - sc["mean"]) / sc["std"]).astype(np.float32)
    out = []
    for sd in seeds:
        net = SSLHead(6, hid=256, layer_init="mid")
        net.load_state_dict(torch.load(R / tag / f"best_seed{sd}.pt", map_location="cpu",
                                       weights_only=True))
        net.eval()
        with torch.no_grad():
            out.append(torch.softmax(net(torch.from_numpy(Xv)), dim=1).numpy())
    return np.mean(out, axis=0), m.iloc[sub["val"]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    dss = [a.only] if a.only else list(TAG)
    for ds in dss:
        tag = TAG[ds]
        tdir = R / tag
        seeds = [int(f.stem.split("seed")[1]) for f in sorted(tdir.glob("metrics_seed*.json"))]
        te = pd.read_csv(tdir / f"audio_probs_test_seed{seeds[0]}.csv")
        P = np.mean([np.stack([pd.read_csv(tdir / f"audio_probs_test_seed{sd}.csv")[f"prob_{e}"].to_numpy()
                               for e in EMO6], axis=1) for sd in seeds], axis=0)
        Pv, Mv = val_probs(ds, tag, seeds)
        yv = Mv["label"].to_numpy(int)
        # label test dari cache order
        o = pd.read_csv(SSL / f"{ds}_ssl_order.csv")
        lab = dict(zip(o.filepath.str.lower(), o.label))
        files = te.filepath.tolist()
        y = np.array([lab[f.lower()] for f in files])
        Pt, covt = text_probs(files, LANG[ds])
        Pv_t, _ = text_probs(Mv.filepath.tolist(), LANG[ds])
        best_w, best_a = 1.0, -1.0
        for w in np.arange(0, 1.001, 0.05):
            acc = (w * Pv + (1 - w) * Pv_t).argmax(1)
            a_ = float((acc == yv).mean())
            if a_ > best_a:
                best_a, best_w = a_, float(w)
        cfgs = {"audio-only": P, "text-only": Pt,
                "fuse-50:50": 0.5 * P + 0.5 * Pt, "fuse-60:40": 0.6 * P + 0.4 * Pt,
                "fuse-70:30": 0.7 * P + 0.3 * Pt,
                f"learned-w={best_w:.2f}": best_w * P + (1 - best_w) * Pt}
        res = {"dataset": ds, "n_test": len(y), "coverage": covt, "best_w_val": best_w,
               "configs": {}}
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
        out = BASE / "outputs" / "eval_ssl_fusion" / ds
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("SELESAI", flush=True)


if __name__ == "__main__":
    sys.exit(main())

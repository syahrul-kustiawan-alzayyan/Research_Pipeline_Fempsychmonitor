"""Bangun prediksi ensemble untuk partisi arah TESS kedua (OAF ditahan).

Menjadi pasangan baru `08_release/deployed_pooled_ensemble_test_predictions_tess_flip_v1.3.0.csv`
dengan skema yang sama seperti ensemble kanonik.

Jalankan dari D:\\model ser: python build_tess_flip_ensemble.py
"""
from __future__ import annotations
import csv, json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")
REL = BASE / "research_pipeline" / "08_release"
RET = BASE / "outputs" / "retrain_ssl" / "canonical_tessflip_pooled"
MAN = BASE / "outputs" / "splits_canonical" / "canonical_manifest_labeled.csv"
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
SEEDS = [7, 42, 123]


def normkey(p):
    return str(p).lower().replace("\\", "/")


def main():
    man = pd.read_csv(MAN)
    man["k"] = man["filepath"].map(normkey)
    lab = dict(zip(man["k"], man["label"].astype(int)))
    ds_of = dict(zip(man["k"], man["dataset"]))
    key_of = dict(zip(man["k"], man["key_id"].astype(str)))
    film_of = {k: (key_of[k].replace("ESERAVD_", "") if ds_of[k] == "E-SERAVD" else "")
               for k in key_of}

    probs, files = [], []
    for sd in SEEDS:
        f = RET / f"audio_probs_test_seed{sd}.csv"
        if not f.exists():
            print("  ! lewatkan seed", sd)
            continue
        d = pd.read_csv(f)
        d["k"] = d["filepath"].map(normkey)
        files.append(d)
        probs.append(d[[f"prob_{e}" for e in EMO6]].to_numpy(dtype=float))
    if not probs:
        raise SystemExit("tidak ada seed yang selesai")
    for d in files[1:]:
        assert d["k"].tolist() == files[0]["k"].tolist()

    P = np.mean(probs, axis=0)
    pred = P.argmax(1)
    keys = files[0]["k"].tolist()
    y = np.array([lab[k] for k in keys])
    correct = (pred == y)

    rows = []
    for i, k in enumerate(keys):
        r = {"filepath": files[0]["filepath"].iloc[i], "dataset": ds_of[k],
             "key_id": key_of[k], "film_key": film_of.get(k, ""),
             "emotion": EMO6[int(y[i])], "pred": EMO6[int(pred[i])],
             "correct": bool(correct[i])}
        for j, e in enumerate(EMO6):
            r[f"prob_{e}"] = round(float(P[i, j]), 6)
        rows.append(r)
    out = pd.DataFrame(rows)
    name = "deployed_pooled_ensemble_test_predictions_tess_flip_v1.3.0.csv"
    out.to_csv(REL / name, index=False, encoding="utf-8")

    per = {}
    for d, sub in out.groupby("dataset"):
        per[d] = {"n": int(len(sub)), "accuracy": round(float(sub["correct"].mean()), 4)}
    summary = {
        "partition": "canonical_v1.3.0_tess_flip (TESS OAF speaker held out)",
        "seeds": [sd for sd in SEEDS if (RET / f"audio_probs_test_seed{sd}.csv").exists()],
        "n_test": int(len(out)),
        "accuracy": round(float(out["correct"].mean()), 4),
        "per_corpus": per,
        "file": name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    print(f"ensemble arah TESS kedua: acc={summary['accuracy']:.4f} (n={summary['n_test']})")
    for d, v in per.items():
        print(f"   {d:<22} n={v['n']:>5}  acc={v['accuracy']:.4f}")
    (REL / "canonical_ensemble_summary_tess_flip_v1.3.0.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print("tulis:", REL / name)


if __name__ == "__main__":
    main()

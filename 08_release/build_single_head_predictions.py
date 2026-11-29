"""Ekspor prediksi head-tunggal per berkas untuk deposit rilis v1.3.0.

Untuk tiap run head-tunggal (arsip) dan tiap seed, tulis CSV dengan skema yang
sama seperti `single_head_E-SERAVD_heldout_predictions_seed*.csv` versi lama:
filepath, dataset, key_id, film_key, emotion, pred, correct, prob_*.

Skema ini membuat angka Tabel 5 dan Tabel 9 dapat dihitung ulang langsung dari
berkas deposit, tanpa perlu menjalankan model.

Jalankan dari D:\\model ser: python build_single_head_predictions.py
"""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")
REL = BASE / "research_pipeline" / "08_release"
RET = BASE / "outputs" / "retrain_ssl"
MAN = BASE / "outputs" / "splits_canonical" / "canonical_manifest_labeled.csv"

EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
SEEDS = [7, 42, 123]

# run -> (nama berkas deposit, keterangan arah TESS)
RUNS = [
    ("single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS", "single_head_TESS_heldout_YAF_predictions_seed{}.csv",
     "TESS cross-speaker, YAF speaker held out (canonical v1.0 partition)"),
    ("single_TESS_rev_mid_h256_fx1_auxCREMA-D+RAVDESS", "single_head_TESS_heldout_OAF_predictions_seed{}.csv",
     "TESS cross-speaker, OAF speaker held out (reverse direction)"),
    ("single_CREMA-D_mid_h256_fx1_auxTESS+RAVDESS", "single_head_CREMA-D_heldout_predictions_seed{}.csv",
     "CREMA-D speaker-disjoint holdout"),
    ("single_RAVDESS_mid_h256_fx1_auxTESS+CREMA-D", "single_head_RAVDESS_heldout_predictions_seed{}.csv",
     "RAVDESS speaker-disjoint holdout"),
    ("single_E-SERAVD_mid_h256_fx1_auxTESS+CREMA-D+RAVDESS", "single_head_E-SERAVD_heldout_predictions_seed{}.csv",
     "E-SERAVD cross-film holdout, film HA3 (canonical v1.0 partition)"),
    ("single_IndoWaveSentiment_mid_h256_fx1_auxE-SERAVD", "single_head_IndoWaveSentiment_heldout_predictions_seed{}.csv",
     "IndoWaveSentiment actor-disjoint holdout (n=24)"),
]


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

    index = {}
    for run, tmpl, desc in RUNS:
        run_dir = RET / run
        if not run_dir.exists():
            print(f"  ! lewatkan {run} (tidak ada folder)")
            continue
        for sd in SEEDS:
            f = run_dir / f"audio_probs_test_seed{sd}.csv"
            if not f.exists():
                print(f"  ! lewatkan {run} seed {sd}")
                continue
            d = pd.read_csv(f)
            d["k"] = d["filepath"].map(normkey)
            P = d[[f"prob_{e}" for e in EMO6]].to_numpy(dtype=float)
            pred = P.argmax(1)
            y = np.array([lab[k] for k in d["k"]])
            rows = []
            for i, k in enumerate(d["k"]):
                r = {"filepath": d["filepath"].iloc[i], "dataset": ds_of[k],
                     "key_id": key_of[k], "film_key": film_of.get(k, ""),
                     "emotion": EMO6[int(y[i])], "pred": EMO6[int(pred[i])],
                     "correct": bool(int(pred[i]) == int(y[i]))}
                for j, e in enumerate(EMO6):
                    r[f"prob_{e}"] = round(float(P[i, j]), 6)
                rows.append(r)
            out = pd.DataFrame(rows)
            name = tmpl.format(sd)
            out.to_csv(REL / name, index=False, encoding="utf-8")
            acc = float(out["correct"].mean())
            index.setdefault(run, {"description": desc, "n_test": int(len(out)), "seeds": {}})
            index[run]["seeds"][str(sd)] = {"file": name, "accuracy": round(acc, 4)}
            print(f"  {name:<58} n={len(out):>5} acc={acc:.4f}")

    payload = {
        "schema": ["filepath", "dataset", "key_id", "film_key", "emotion", "pred", "correct"] + [f"prob_{e}" for e in EMO6],
        "classes": EMO6,
        "ground_truth": "outputs/splits_canonical/canonical_manifest_labeled.csv (partition canonical v1.0)",
        "runs": index,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (REL / "single_head_predictions_index_v1.3.0.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print("\ntulis:", REL / "single_head_predictions_index_v1.3.0.json")


if __name__ == "__main__":
    main()

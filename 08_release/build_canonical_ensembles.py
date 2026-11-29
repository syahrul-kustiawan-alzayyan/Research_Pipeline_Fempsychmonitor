"""Hitung prediksi ensemble 3-seed pada partisi kanonik (release v1.3.0).

Untuk setiap konfigurasi head yang dilatih di partisi kanonik:
  * baca probabilitas tiap seed (`audio_probs_test_seed*.csv`)
  * rata-ratakan softmax (ensemble yang dideploy server)
  * tulis prediksi per berkas + akurasi keseluruhan + per-korpus

Keluaran (08_release/):
  deployed_pooled_ensemble_test_predictions_v1.3.0.csv      (6 kelas, n=2256)
  deployed_pooled_emo4_ensemble_test_predictions_v1.3.0.csv (4 kelas, n=1366)
  canonical_ensemble_summary_v1.3.0.json

Jalankan dari D:\\model ser: python build_canonical_ensembles.py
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
EMO4 = ["happy", "sad", "angry", "neutral"]
SEEDS = [7, 42, 123]


def normkey(p):
    return str(p).lower().replace("\\", "/")


def build(run_dir: Path, classes, out_csv: str, tag: str, label_map=None):
    man = pd.read_csv(MAN)
    man["k"] = man["filepath"].map(normkey)
    lab = dict(zip(man["k"], man["label"].astype(int)))
    ds_of = dict(zip(man["k"], man["dataset"]))
    key_of = dict(zip(man["k"], man["key_id"].astype(str)))
    film_of = dict(zip(man["k"], man["film_key"] if "film_key" in man.columns else man["key_id"]))

    probs = []
    files = []
    for s in SEEDS:
        f = run_dir / f"audio_probs_test_seed{s}.csv"
        if not f.exists():
            print(f"  ! lewatkan seed {s} (tidak ada {f.name})")
            continue
        d = pd.read_csv(f)
        d["k"] = d["filepath"].map(normkey)
        files.append(d)
        probs.append(d[[f"prob_{e}" for e in classes]].to_numpy(dtype=float))
    if not probs:
        return None

    keys = files[0]["k"].tolist()
    for d in files[1:]:
        assert d["k"].tolist() == keys, "urutan berkas berbeda antar seed"
    P = np.mean(probs, axis=0)
    pred = P.argmax(1)
    # label_map: remap label taksonomi penuh (0-5) ke label head (mis. 4-emosi)
    if label_map is not None:
        lab = {k: label_map[v] for k, v in lab.items() if v in label_map}
    y = np.array([lab[k] for k in keys])
    correct = (pred == y)

    rows = []
    for i, k in enumerate(keys):
        r = {"filepath": files[0]["filepath"].iloc[i], "dataset": ds_of[k],
             "key_id": key_of[k], "film_key": film_of.get(k, ""),
             "emotion": classes[y[i]], "pred": classes[pred[i]], "correct": bool(correct[i])}
        for j, e in enumerate(classes):
            r[f"prob_{e}"] = round(float(P[i, j]), 6)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(REL / out_csv, index=False, encoding="utf-8")

    per = {}
    for d, sub in out.groupby("dataset"):
        per[d] = {"n": int(len(sub)), "accuracy": round(float(sub["correct"].mean()), 4)}
    summary = {
        "tag": tag, "run_dir": str(run_dir), "classes": list(classes),
        "seeds": [s for s in SEEDS if (run_dir / f"audio_probs_test_seed{s}.csv").exists()],
        "n_test": int(len(out)), "accuracy": round(float(out["correct"].mean()), 4),
        "per_corpus": per,
        "file": out_csv,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    print(f"  {tag}: akurasi ensemble = {summary['accuracy']:.4f} (n={summary['n_test']})")
    for d, v in per.items():
        print(f"     {d:<22} n={v['n']:>5}  acc={v['accuracy']:.4f}")
    return summary


def main():
    print("=== Ensemble 3-seed pada partisi kanonik ===")
    res = {}
    s = build(RET / "canonical_pooled", EMO6,
              "deployed_pooled_ensemble_test_predictions_v1.3.0.csv", "canonical_pooled")
    if s:
        res["canonical_pooled_6class"] = s
    s = build(RET / "canonical_pooled_emo4_noE-SERAVD", EMO4,
              "deployed_pooled_emo4_ensemble_test_predictions_v1.3.0.csv",
              "canonical_pooled_emo4_noE-SERAVD", label_map={0: 0, 1: 1, 2: 2, 5: 3})
    if s:
        res["canonical_pooled_emo4_noE-SERAVD"] = s

    # ringkasan per seed (untuk laporan)
    per_seed = {}
    for run, classes in [("canonical_pooled", EMO6), ("canonical_pooled_emo4_noE-SERAVD", EMO4)]:
        accs = []
        for sd in SEEDS:
            f = RET / run / f"metrics_seed{sd}.json"
            if f.exists():
                j = json.loads(f.read_text(encoding="utf-8"))
                accs.append({"seed": sd, "accuracy": j["accuracy"], "macro_f1": j["macro_f1"],
                             "acc_95ci": j["acc_95ci"], "n_test": j["n_test"]})
        if accs:
            per_seed[run] = {
                "per_seed": accs,
                "mean_accuracy": round(float(np.mean([a["accuracy"] for a in accs])), 4),
                "sd_accuracy": round(float(np.std([a["accuracy"] for a in accs], ddof=1)), 4) if len(accs) > 1 else 0.0,
            }
            print(f"  {run}: mean {per_seed[run]['mean_accuracy']:.4f} "
                  f"(sd {per_seed[run]['sd_accuracy']:.4f}) dari {len(accs)} seed")

    payload = {"partition": "canonical_v1.3.0 (release_v1.0 key assignment)",
               "ensembles": res, "per_seed": per_seed,
               "generated_at": datetime.now(timezone.utc).isoformat()}
    (REL / "canonical_ensemble_summary_v1.3.0.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print("\ntulis:", REL / "canonical_ensemble_summary_v1.3.0.json")


if __name__ == "__main__":
    main()

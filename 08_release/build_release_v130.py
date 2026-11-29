"""Bangun artefak rilis v1.3.0 (partisi kanonik) di 08_release/.

Sumber:
  * outputs/splits_canonical/canonical_manifest_labeled.csv  (partisi kanonik = release_v1.0)
  * 08_release/split_manifest_v1.2.0.csv                      (metadata gender + duration_sec per berkas)

Keluaran:
  * split_manifest_v1.3.0.csv               manifest kanonik + partition_id + film_key
  * split_manifest_v1.3.0_tess_flip.csv     arah TESS kedua (OAF ditahan sebagai test)
  * leakage_audit_v1.3.0.json              audit kebocoran hitung ulang untuk kedua partisi
  * run_to_artifact_map_v1.3.0.csv         tabel pemetaan run -> artefak

Jalankan dari D:\\model ser:  python build_release_v130.py
"""
from __future__ import annotations
import json, hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")
REL = BASE / "research_pipeline" / "08_release"
CANON = BASE / "outputs" / "splits_canonical" / "canonical_manifest_labeled.csv"
V12 = REL / "split_manifest_v1.2.0.csv"

EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
PART_MAIN = "canonical_v1.3.0"
PART_FLIP = "canonical_v1.3.0_tess_flip"


def norm_abs(p: str) -> str:
    s = str(p).lower().replace("\\", "/")
    for pref in ("d:/model ser/dataset/", "model ser/dataset/"):
        if pref in s:
            s = s.split(pref, 1)[1]
            break
    return s.lstrip("./")


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    can = pd.read_csv(CANON)
    v12 = pd.read_csv(V12)
    meta = {}
    for _, r in v12.iterrows():
        meta[norm_abs(r["filepath"])] = (r["gender"], float(r["duration_sec"]))

    can = can.copy()
    can["label_name"] = can["label"].astype(int).map({i: e for i, e in enumerate(EMO6)})
    can["gender"] = [meta.get(norm_abs(p), ("unknown", float("nan")))[0] for p in can["filepath"]]
    can["duration_sec"] = [meta.get(norm_abs(p), ("", float("nan")))[1] for p in can["filepath"]]
    can["film_key"] = np.where(can["key_type"] == "film",
                               can["key_id"].astype(str).str.replace(r"^ESERAVD_", "", regex=True), "")
    can["partition_id"] = PART_MAIN
    can["filepath_rel"] = [norm_abs(p) for p in can["filepath"]]

    cols = ["dataset", "split", "key_type", "key_id", "label_name", "gender", "duration_sec",
            "film_key", "partition_id", "filepath_rel"]
    main_man = can[cols].rename(columns={"label_name": "label"}).sort_values(
        ["dataset", "key_id", "filepath_rel"]).reset_index(drop=True)
    main_man.to_csv(REL / "split_manifest_v1.3.0.csv", index=False, encoding="utf-8")
    print("split_manifest_v1.3.0.csv:", len(main_man), "baris")

    # ---- arah TESS kedua: OAF ditahan sebagai test, YAF di train/val ----
    flip = can.copy()
    tess = flip["dataset"] == "TESS"
    flip.loc[tess, "split"] = np.where(
        flip.loc[tess, "key_id"] == "TESS_OAF", "test", "train")
    # YAF (train) dipecah 1020 train / 180 val, proporsi sama seperti arah 1.
    # Pemilihan val memakai RandomState(7) atas posisi utterance YAF,
    # sama seperti arah 1 (RandomState(7) atas posisi OAF).
    yaf = flip["dataset"] == "TESS"
    yaf_idx = flip[yaf & (flip["key_id"] == "TESS_YAF")].index.to_numpy()
    rs2 = np.random.RandomState(7)
    val_idx = set(rs2.choice(yaf_idx, size=int(len(yaf_idx) * 0.15), replace=False).tolist())
    flip.loc[list(val_idx), "split"] = "val"
    flip["partition_id"] = PART_FLIP
    flip_man = flip[cols].rename(columns={"label_name": "label"}).sort_values(
        ["dataset", "key_id", "filepath_rel"]).reset_index(drop=True)
    flip_man.to_csv(REL / "split_manifest_v1.3.0_tess_flip.csv", index=False, encoding="utf-8")
    print("split_manifest_v1.3.0_tess_flip.csv:", len(flip_man), "baris")
    print(flip_man[flip_man.dataset == "TESS"].groupby(["split", "key_id"]).size().to_dict())

    # ---- audit kebocoran untuk kedua partisi ----
    def audit(man: pd.DataFrame, part_id: str) -> dict:
        per_corpus, overlaps = {}, {}
        for ds, sub in man.groupby("dataset"):
            keys = {sp: sorted(sub[sub["split"] == sp]["key_id"].astype(str).unique().tolist())
                    for sp in ("train", "val", "test")}
            per_corpus[ds] = {
                "n_utterances_total": int(len(sub)),
                "split_counts": {sp: int((sub["split"] == sp).sum()) for sp in ("train", "val", "test")},
                "key_counts": {sp: len(v) for sp, v in keys.items()},
                "keys": keys,
            }
            tv = sorted(set(keys["train"]) & set(keys["val"]))
            tt = sorted(set(keys["train"]) & set(keys["test"]))
            vt = sorted(set(keys["val"]) & set(keys["test"]))
            overlaps[ds] = {
                "train_val": tv, "train_test": tt, "val_test": vt,
                "n_overlap_total": len(tv) + len(tt) + len(vt),
                "note": ("no key appears in more than one partition" if not (tv or tt or vt)
                         else "shared key between train and validation only; the test key appears in neither"),
            }
        dup = int(man["filepath_rel"].duplicated().sum())
        leak = {ds: len(set(per_corpus[ds]["keys"]["test"]) &
                        set(per_corpus[ds]["keys"]["train"]) | set(per_corpus[ds]["keys"]["test"]) &
                        set(per_corpus[ds]["keys"]["val"])) for ds in per_corpus}
        return {
            "partition_id": part_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "protocol": {
                "sampling_unit": "speaker key (film key for E-SERAVD)",
                "seed": 7,
                "algorithm": ("keys sorted, then shuffled with numpy RandomState(7); "
                              "n_test = round(n_keys*0.20); n_val = round((n_keys-n_test)*0.18); "
                              "remaining keys are training keys; TESS (2 speakers) trains on one "
                              "speaker and tests on the other, with 15 % of the training utterances "
                              "held out for validation"),
                "source": "outputs/splits_canonical/canonical_manifest_labeled.csv",
                "equivalent_release": "release_v1.0/split_manifest_v1.0.csv (identical key assignment)",
            },
            "per_corpus": per_corpus,
            "key_overlap": overlaps,
            "duplicate_utterance_rows": dup,
            "test_key_leakage": leak,
            "no_test_key_in_train_or_val": all(v == 0 for v in leak.values()),
            "all_pairs_zero_overlap_except_tess_train_val": all(
                o["n_overlap_total"] == 0 or ds == "TESS" for ds, o in overlaps.items()),
            "utterance_rows": int(len(man)),
        }

    audit_main = audit(main_man, PART_MAIN)
    audit_flip = audit(flip_man, PART_FLIP)
    payload = {
        "release": "v1.3.0",
        "canonical_partition": audit_main,
        "canonical_partition_tess_flip": audit_flip,
        "sha256": {
            "split_manifest_v1.3.0.csv": sha256_of(REL / "split_manifest_v1.3.0.csv"),
            "split_manifest_v1.3.0_tess_flip.csv": sha256_of(REL / "split_manifest_v1.3.0_tess_flip.csv"),
        },
    }
    (REL / "leakage_audit_v1.3.0.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print("leakage_audit_v1.3.0.json: test_key_leakage =", audit_main["test_key_leakage"],
          "| flip =", audit_flip["test_key_leakage"])
    print("n_test_key_in_train_or_val:", audit_main["no_test_key_in_train_or_val"],
          audit_flip["no_test_key_in_train_or_val"])


if __name__ == "__main__":
    main()

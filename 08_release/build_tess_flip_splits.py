"""Bangun direktori split untuk arah TESS kedua (OAF ditahan sebagai test).

Sumber: 08_release/split_manifest_v1.3.0_tess_flip.csv
Keluar: outputs/splits_canonical_tess_flip/{train,val,test}.csv

Jalankan: python build_tess_flip_splits.py
"""
from pathlib import Path

import pandas as pd

BASE = Path(r"D:/model ser")
SRC = BASE / "research_pipeline" / "08_release" / "split_manifest_v1.3.0_tess_flip.csv"
OUT = BASE / "outputs" / "splits_canonical_tess_flip"
OUT.mkdir(parents=True, exist_ok=True)

man = pd.read_csv(SRC)
print("partisi_id:", man["partition_id"].unique().tolist())
for sp in ("train", "val", "test"):
    sub = man[man["split"] == sp]
    # filepath absolut, seperti split kanonik
    abs_paths = []
    for rel in sub["filepath_rel"]:
        abs_paths.append(str(BASE / "Dataset" / rel))
    pd.DataFrame({"filepath": abs_paths}).to_csv(OUT / f"{sp}.csv", index=False, encoding="utf-8")
    print(f"  {sp}: {len(sub)} baris")
    print(pd.crosstab(sub["dataset"], sub["key_id"].astype(str)).to_string())
print("tulis ->", OUT)

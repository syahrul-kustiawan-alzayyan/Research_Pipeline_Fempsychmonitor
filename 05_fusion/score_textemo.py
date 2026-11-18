"""Skor emosi teks (j-hartmann DistilRoBERTa) untuk transkrip val+test 4 korpus EN.
Map: joy->happy, sadness->sad, anger->angry, fear->fearful, disgust->disgust,
neutral->neutral, surprise dibuang + renormalisasi. Output: outputs/textemo/{ds}_textmodel.csv
Jalankan dari D:\\model ser: python score_textemo.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")
sys.path.insert(0, str(BASE))
from train_ssl import single_parts  # noqa

DSS = ["TESS", "CREMA-D", "RAVDESS", "E-SERAVD"]
MAP = {"joy": 0, "sadness": 1, "anger": 2, "fear": 3, "disgust": 4, "neutral": 5}
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]


def main():
    from transformers import pipeline
    clf = pipeline("text-classification",
                   model="j-hartmann/emotion-english-distilroberta-base",
                   top_k=None, device=-1)
    tr = pd.read_csv(BASE / "outputs/transcripts/transcripts_female.csv")
    tmap = dict(zip(tr.filepath.str.lower(), tr.transcript.fillna("").str.lower()))
    outdir = BASE / "outputs" / "textemo"
    outdir.mkdir(parents=True, exist_ok=True)
    for ds in DSS:
        m = pd.read_csv(BASE / "outputs" / "ssl" / "wavlm-base-plus" / f"{ds}_ssl_order.csv")
        sub = single_parts(m, ds)
        idx = list(sub["val"]) + list(sub["test"])
        files = m.iloc[idx].filepath.tolist()
        texts = [tmap.get(f.lower(), "") for f in files]
        uniq, inv = np.unique(np.array(texts), return_inverse=True)
        print(f"{ds}: {len(files)} baris, {len(uniq)} teks unik", flush=True)
        P = np.zeros((len(files), 6))
        BS = 32
        U = np.zeros((len(uniq), 6))
        for s in range(0, len(uniq), BS):
            batch = uniq[s:s + BS].tolist()
            rs = clf(batch, truncation=True)
            for b, r in enumerate(rs):
                v = np.zeros(6)
                for d in r:  # urutan label beda per sampel: petakan per-nama
                    if d["label"] in MAP:
                        v[MAP[d["label"]]] = d["score"]
                v /= v.sum()
                U[s + b] = v
            if (s // BS + 1) % 10 == 0:
                print(f"  {s + len(batch)}/{len(uniq)}", flush=True)
        P = U[inv]
        pd.DataFrame({"filepath": files, **{f"prob_{e}": P[:, i] for i, e in enumerate(EMO6)}}).to_csv(
            outdir / f"{ds}_textmodel.csv", index=False)
        # coverage: fraksi non-neutral dominan
        dom = P.argmax(1)
        print(f"  dominan neutral: {(dom == 5).mean() * 100:.1f}%", flush=True)
    print("SELESAI", flush=True)


if __name__ == "__main__":
    sys.exit(main())

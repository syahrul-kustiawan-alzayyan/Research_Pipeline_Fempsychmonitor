"""Validasi kanal teks pada data independen: MELD test (dialog naturalistik Friends,
label 7 emosi independen, bukan buatan peneliti). Model: j-hartmann DistilRoBERTa.
Map: anger->angry, disgust, sadness->sad, joy->happy, neutral, fear->fearful; surprise diexclude.
Jalankan dari D:\\model ser: python meld_text_eval.py
"""
from __future__ import annotations
import json, sys, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")
URL = "https://github.com/declare-lab/MELD/raw/master/data/MELD/test_sent_emo.csv"
MAP = {"joy": 0, "sadness": 1, "anger": 2, "fear": 3, "disgust": 4, "neutral": 5}
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
JMAP = {"joy": 0, "sadness": 1, "anger": 2, "fear": 3, "disgust": 4, "neutral": 5}


def main():
    out = BASE / "outputs" / "textemo" / "meld_test.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        print("unduh MELD test ...", flush=True)
        urllib.request.urlretrieve(URL, out)
    m = pd.read_csv(out)
    print(m.shape, m.columns.tolist(), flush=True)
    print(m.Emotion.value_counts().to_dict(), flush=True)
    m = m[m.Emotion != "surprise"].reset_index(drop=True)
    y = m.Emotion.map(MAP).to_numpy(int)
    texts = m.Utterance.fillna("").tolist()
    print(f"n (tanpa surprise) = {len(m)}", flush=True)
    from transformers import pipeline
    clf = pipeline("text-classification",
                   model="j-hartmann/emotion-english-distilroberta-base",
                   top_k=None, device=-1)
    P = np.zeros((len(texts), 6))
    for s in range(0, len(texts), 32):
        for b, r in enumerate(clf(texts[s:s + 32], truncation=True)):
            v = np.zeros(6)
            for d in r:
                if d["label"] in JMAP:
                    v[JMAP[d["label"]]] = d["score"]
            P[s + b] = v / v.sum()
        if (s // 32 + 1) % 20 == 0:
            print(f"  {s + 32}/{len(texts)}", flush=True)
    pred = P.argmax(1)
    acc = float((pred == y).mean())
    print(f"MELD-test akurasi teks: {acc:.4f}", flush=True)
    for e, i in MAP.items():
        yy = y == i
        print(f"  {e}: n={yy.sum()} acc={((pred == y)[yy]).mean():.4f}", flush=True)
    (BASE / "outputs" / "textemo" / "meld_eval.json").write_text(json.dumps({
        "n": len(m), "accuracy": acc,
        "per_class": {e: float(((pred == y)[y == i]).mean()) for e, i in MAP.items()},
    }, indent=1), encoding="utf-8")
    print("SELESAI", flush=True)


if __name__ == "__main__":
    sys.exit(main())

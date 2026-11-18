"""Validasi kanal teks Indonesia (data independen): model EmoSense-ID (Plutchik-8)
pada LorthGyu/indonesian-emotion (267 teks, 7 emosi: senang/sedih/marah/takut/jijik/terkejut/netral)
+ SEACrowd/emot test (442 tweet). Aturan neutral: maxprob < 0.5 -> netral.
Map: Joy->senang, Sadness->sedih, Anger->marah, Fear->takut, Disgust->jijik, Surprise->terkejut.
Jalankan dari D:\\model ser: python id_text_eval.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np

BASE = Path(r"D:/model ser")
MODEL = "Aardiiiiy/EmoSense-ID-Indonesian-Emotion-Classifier"
MAP = {"Joy": "senang", "Sadness": "sedih", "Anger": "marah", "Fear": "takut",
       "Disgust": "jijik", "Surprise": "terkejut"}


def score_texts(clf, texts):
    P, order = [], None
    for s in range(0, len(texts), 16):
        for r in clf(texts[s:s + 16], truncation=True):
            if order is None:
                order = sorted({d["label"] for d in r})
            m = {d["label"]: d["score"] for d in r}  # urutan beda per sampel: petakan per-nama
            P.append([m.get(l, 0.0) for l in order])
    return np.array(P), order


def main():
    from transformers import pipeline
    from datasets import load_dataset
    clf = pipeline("text-classification", model=MODEL, top_k=None, device=-1)
    out = {}
    # 1) LorthGyu
    ds = load_dataset("LorthGyu/indonesian-emotion")
    split = "train" if "train" not in ds else list(ds.keys())[0]
    d = ds[split]
    texts = list(d["text"])
    y = list(d["emotion"])
    P, order = score_texts(clf, texts)
    keep = [MAP[l] for l in order if l in MAP]
    Pi = P[:, [order.index(l) for l in order if l in MAP]]
    pred = np.array([keep[i] if P[r].max() >= 0.5 else "netral"
                     for r, i in enumerate(Pi.argmax(1))])
    y = np.array(y)
    acc = float((pred == y).mean())
    print(f"LorthGyu: n={len(y)} acc={acc:.4f}", flush=True)
    for e in sorted(set(y)):
        m = y == e
        print(f"  {e}: n={m.sum()} acc={((pred == y)[m]).mean():.4f}", flush=True)
    out["lorthgyu"] = {"n": len(y), "accuracy": acc}
    # 2) EmoT test
    try:
        emo = load_dataset("SEACrowd/emot", trust_remote_code=True)
        ts = emo["test"] if "test" in emo else emo[list(emo.keys())[0]]
        cols = {c.lower(): c for c in ts.column_names}
        tcol = cols.get("text", list(ts.column_names)[0])
        lcol = cols.get("label", cols.get("emotion", list(ts.column_names)[1]))
        t2, y2raw = list(ts[tcol]), list(ts[lcol])
        amap = {"happiness": "senang", "sadness": "sedih", "anger": "marah",
                "fear": "takut", "love": None}
        keep2 = [(t, amap[str(l).lower()]) for t, l in zip(t2, y2raw) if str(l).lower() in amap
                 and amap[str(l).lower()]]
        t2f = [t for t, _ in keep2]
        y2 = np.array([l for _, l in keep2])
        P2, order2 = score_texts(clf, t2f)
        k2 = [MAP[l] for l in order2 if l in MAP]
        P2i = P2[:, [order2.index(l) for l in order2 if l in MAP]]
        pred2 = np.array([k2[i] for i in P2i.argmax(1)])
        acc2 = float((pred2 == y2).mean())
        print(f"EmoT-test: n={len(y2)} acc={acc2:.4f}", flush=True)
        out["emot"] = {"n": len(y2), "accuracy": acc2}
    except Exception as e:
        print("EmoT gagal:", str(e)[:200], flush=True)
    (BASE / "outputs" / "textemo" / "id_eval.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("SELESAI", flush=True)


if __name__ == "__main__":
    sys.exit(main())

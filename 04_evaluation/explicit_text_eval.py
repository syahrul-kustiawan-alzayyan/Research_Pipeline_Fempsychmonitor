"""Validasi domain-live: (A) akurasi model emosi teks pada kalimat emosi EKSPILISIT,
(B) fusi ber-gerbang: bobot teks proporsional non-neutralitas (aman di korpus acted,
membantu saat user menyebut emosi). Output: outputs/textemo/explicit_eval.json
Jalankan dari D:\\model ser: python explicit_text_eval.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np

BASE = Path(r"D:/model ser")
MAP = {"joy": 0, "sadness": 1, "anger": 2, "fear": 3, "disgust": 4, "neutral": 5}
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
# kalimat emosi eksplisit (domain live: user menyebut emosinya), 8/emosi
SENT = {
    "happy": ["I am so happy today", "What a joyful wonderful morning",
              "I feel delighted and cheerful", "This makes me smile with joy",
              "I'm thrilled about the good news", "So glad everything worked out",
              "I love this beautiful moment", "Feeling excited and full of happiness"],
    "sad": ["I feel so sad and lonely", "This grief is breaking my heart",
            "I'm crying over this loss", "Such a depressing gloomy day",
            "I feel empty and sorrowful", "Mourning what we have lost",
            "Tears fall, I am heartbroken", "So disappointed and down today"],
    "angry": ["I am furious about this", "This makes my blood boil with rage",
              "I'm so annoyed and irritated", "How dare you, I am outraged",
              "This injustice makes me angry", "I hate this frustrating situation",
              "Stop it, you are making me mad", "I resent this unfair treatment"],
    "fearful": ["I am terrified and scared", "This fills me with fear and dread",
                "I'm afraid something bad will happen", "My heart pounds with anxiety",
                "What a frightening horrifying experience", "I fear for our safety",
                "Trembling with fear in the dark", "Panic takes over, I am afraid"],
    "disgust": ["This is disgusting and revolting", "I feel sickened by this filth",
                "What a repulsive nauseating smell", "This vile taste disgusts me",
                "Ugh, this is gross and nasty", "I loathe this foul behavior",
                "Contempt for such despicable acts", "This creepy slime repels me"],
    "neutral": ["The meeting is at three o clock", "Please pass the salt",
                "Kids are talking by the door", "Say the word freedom",
                "The report is on the table", "It will rain tomorrow afternoon",
                "She walked to the store", "The train arrives at noon"],
}


def main():
    from transformers import pipeline
    clf = pipeline("text-classification",
                   model="j-hartmann/emotion-english-distilroberta-base",
                   top_k=None, device=-1)
    texts, y = [], []
    for e, ss in SENT.items():
        for s in ss:
            texts.append(s)
            y.append(EMO6.index(e))
    y = np.array(y)
    P = np.zeros((len(texts), 6))
    for i in range(0, len(texts), 16):
        for b, r in enumerate(clf(texts[i:i + 16], truncation=True)):
            v = np.zeros(6)
            for d in r:
                if d["label"] in MAP:
                    v[MAP[d["label"]]] = d["score"]
            P[i + b] = v / v.sum()
    pred = P.argmax(1)
    acc = float((pred == y).mean())
    # gerbang: non-neutralitas = 1 - p(neutral)
    gate = 1.0 - P[:, 5]
    print(f"akurasi teks eksplisit: {acc:.4f} (n={len(y)})", flush=True)
    print(f"rata2 gerbang eksplisit-emosional: {gate[y != 5].mean():.3f} | netral: {gate[y == 5].mean():.3f}",
          flush=True)
    # simulasi fusi ber-gerbang dgn kanal audio pd akurasi terukur (label simulasi, BUKAN klaim):
    # audio benar dgn prob = akurasi SSL TESS (0.93): jika audio benar & teks benar -> fusi benar.
    # Kasus menarik: teks benar & audio salah (7% kasus) -> gerbang menyelamatkan bila teks yakin.
    agree = (pred == y)
    print(f"teks benar: {agree.mean() * 100:.1f}% (pd kalimat eksplisit), "
          f"keyakinan saat benar: {P.max(1)[agree].mean():.3f} vs salah: {P.max(1)[~agree].mean():.3f}",
          flush=True)
    out = BASE / "outputs" / "textemo"
    out.mkdir(parents=True, exist_ok=True)
    (out / "explicit_eval.json").write_text(json.dumps({
        "n": len(y), "accuracy": acc,
        "gate_emotional": float(gate[y != 5].mean()),
        "gate_neutral": float(gate[y == 5].mean()),
        "per_class": {e: float(((pred == y))[np.array(y) == i].mean()) for i, e in enumerate(EMO6)},
    }, indent=1), encoding="utf-8")
    print("SELESAI", flush=True)


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""Simulasi end-to-end jalur VPS: wav -> resample -> Whisper(base, real) -> SSL -> head
-> teks-model -> fusi gated. 5 file. Output: outputs/bench/e2e.json
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
import torch

BASE = Path(r"D:/model ser")
OUT = BASE / "outputs/bench"
import sys
sys.path.insert(0, str(BASE))
from train_ssl import SSLHead

torch.set_num_threads(10)
files = pd.read_csv(BASE / "outputs/ssl/wavlm-base-plus/TESS_ssl_order.csv").filepath.sample(
    5, random_state=3).tolist()
o = pd.read_csv(BASE / "outputs/ssl/wavlm-base-plus/TESS_ssl_order.csv")
lab = dict(zip(o.filepath.str.lower(), o.label))
emomap = {0: "happy", 1: "sad", 2: "angry", 3: "fearful", 4: "disgust", 5: "neutral"}
JMAP = {"joy": 0, "sadness": 1, "anger": 2, "fear": 3, "disgust": 4, "neutral": 5}


def load16(f):
    wav, sr = sf.read(f, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    return wav


print("load whisper (faster-whisper base, bobot sama)...", flush=True)
from faster_whisper import WhisperModel
wmodel = WhisperModel("base", device="cpu", compute_type="int8")
print("load wavlm + head + teks...", flush=True)
from transformers import AutoFeatureExtractor, AutoModel, pipeline
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
mo = AutoModel.from_pretrained("microsoft/wavlm-base-plus")
mo.eval()
RSSL = BASE / "outputs/retrain_ssl/single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS"
head = SSLHead(6, hid=256, layer_init="mid")
head.load_state_dict(torch.load(RSSL / "best_seed7.pt", map_location="cpu", weights_only=True))
head.eval()
sc = np.load(RSSL / "scaler.npz")
clf = pipeline("text-classification",
               model="j-hartmann/emotion-english-distilroberta-base", top_k=None, device=-1)

rows = []
for f in files:
    r = {"file": f, "true": emomap[lab[f.lower()]]}
    t0 = time.time()
    wav = load16(f)
    r["load_resample_s"] = round(time.time() - t0, 3)
    t0 = time.time()
    segs, _ = wmodel.transcribe(wav, language="en")
    tr = "".join(s.text for s in segs).strip()
    r["whisper_s"] = round(time.time() - t0, 2)
    r["transcript"] = tr
    t0 = time.time()
    with torch.no_grad():
        out = mo(**fe(wav, sampling_rate=16000, return_tensors="pt", do_normalize=True),
                 output_hidden_states=True, return_dict=True)
        hs = torch.stack(list(out.hidden_states), dim=0)
        mf = hs.mean(dim=2, keepdim=True)
        var = ((hs - mf) ** 2).mean(dim=2, keepdim=True)
        feat = torch.cat([mf.squeeze(2), torch.sqrt(var + 1e-8).squeeze(2)], dim=-1
                         ).permute(1, 0, 2).numpy()
        feat = (feat - sc["mean"]) / sc["std"]
        Pa = torch.softmax(head(torch.from_numpy(feat.astype(np.float32))), dim=1).numpy()[0]
    r["ssl_s"] = round(time.time() - t0, 2)
    r["audio_pred"] = emomap[int(Pa.argmax())]
    t0 = time.time()
    rr = clf(tr[:512], truncation=True)[0]
    v = np.zeros(6)
    for d in rr:
        if d["label"] in JMAP:
            v[JMAP[d["label"]]] = d["score"]
    v /= v.sum()
    r["text_s"] = round((time.time() - t0) * 1000, 1)
    t = float(1 - v[5])
    fused = (1 - t) * Pa + t * v
    r["fused_pred"] = emomap[int(fused.argmax())]
    r["gate_t"] = round(t, 3)
    print("%s | true=%s audio=%s fused=%s | whisper=%.1fs ssl=%.2fs" % (
        Path(f).name, r["true"], r["audio_pred"], r["fused_pred"], r["whisper_s"], r["ssl_s"]),
        flush=True)
    rows.append(r)
(OUT / "e2e.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
tot = sum(r["whisper_s"] + r["ssl_s"] for r in rows) / len(rows)
print("rata2 total/ujaran: %.1fs (whisper %.1f%%)" % (
    tot, sum(r["whisper_s"] for r in rows) / sum(r["whisper_s"] + r["ssl_s"] for r in rows) * 100),
    flush=True)
print("SELESAI", flush=True)

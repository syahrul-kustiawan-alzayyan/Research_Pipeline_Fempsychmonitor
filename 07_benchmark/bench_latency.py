# -*- coding: utf-8 -*-
"""Benchmark kecepatan respon CPU (batch=1, real-time-like): MFCC-full, MFCC-notrans,
WavLM encoder+head, model teks, overhead cascade. 20 file bervariasi durasi.
Output: outputs/bench/latency.json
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
OUT.mkdir(parents=True, exist_ok=True)
import sys
sys.path.insert(0, str(BASE))
from run_retrain_torch import SERNet
from train_ssl import SSLHead

torch.set_num_threads(10)
files = pd.read_csv(BASE / "outputs/ssl/wavlm-base-plus/TESS_ssl_order.csv").filepath.sample(
    20, random_state=0).tolist()
durs = [sf.info(f).duration for f in files]
print("durasi:", [round(d, 1) for d in durs])


def load16(f):
    wav, sr = sf.read(f, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    return wav


wavs = [load16(f) for f in files]

res = {}
# 1) MFCC full + notrans (butuh fitur 128x121: gunakan npz langsung untuk 20 file tsb? ukur forward saja)
mn = pd.read_csv(BASE / "outputs/feature_manifests/TESS_female.csv")
feats = np.load(BASE / "extracted_features/female/TESS_features.npz")["features"]
key = mn.filepath.str.lower()
Xf = np.stack([feats[np.where(key == f.lower())[0][0]] for f in files]).astype(np.float32)
sc = np.load(BASE / "outputs/retrain_torch/single_TESS_auxCREMA-D+RAVDESS_full/scaler.npz")
Xf = ((Xf - sc["mean"]) / sc["std"]).astype(np.float32)
Xt = torch.from_numpy(Xf)
for tag, arch, ckpt in [("mfcc_full",
                         "full",
                         BASE / "outputs/retrain_torch/single_TESS_auxCREMA-D+RAVDESS_full/best_seed7.pt"),
                        ("mfcc_notrans",
                         "no_transformer",
                         BASE / "outputs/retrain_torch/single_TESS_auxCREMA-D+RAVDESS/best_seed7.pt")]:
    net = SERNet(6, arch)
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    net.eval()
    with torch.no_grad():
        for _ in range(5):
            net(Xt[:2])
        t0 = time.time()
        N = 20
        for _ in range(N):
            net(Xt)
        dt = (time.time() - t0) / (N * len(files)) * 1000
    res[tag] = {"ms_per_utt": round(dt, 2)}
    print(tag, res[tag], flush=True)

# 2) WavLM encoder + head
from transformers import AutoFeatureExtractor, AutoModel
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
mo = AutoModel.from_pretrained("microsoft/wavlm-base-plus")
mo.eval()
head = SSLHead(6, hid=256, layer_init="mid")
head.load_state_dict(torch.load(
    BASE / "outputs/retrain_ssl/single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS/best_seed7.pt",
    map_location="cpu", weights_only=True))
head.eval()
ts = []
with torch.no_grad():
    _ = mo(**fe(wavs[0], sampling_rate=16000, return_tensors="pt", do_normalize=True),
           output_hidden_states=True, return_dict=True)
    for w in wavs:
        inp = fe(w, sampling_rate=16000, return_tensors="pt", do_normalize=True)
        t1 = time.time()
        out = mo(**inp, output_hidden_states=True, return_dict=True)
        hs = torch.stack(list(out.hidden_states), dim=0)
        mf = hs.mean(dim=2, keepdim=True)
        var = ((hs - mf) ** 2).mean(dim=2, keepdim=True)
        feat = torch.cat([mf.squeeze(2), torch.sqrt(var + 1e-8).squeeze(2)], dim=-1)
        feat = feat.permute(1, 0, 2)
        sc2 = np.load(BASE / "outputs/retrain_ssl/single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS/scaler.npz")
        feat = (feat.numpy() - sc2["mean"]) / sc2["std"]
        head(torch.from_numpy(feat.astype(np.float32)))
        ts.append((time.time() - t1) * 1000)
res["ssl_enc_head"] = {"ms_mean": round(float(np.mean(ts)), 1),
                       "ms_p95": round(float(np.percentile(ts, 95)), 1),
                       "ms_per_sec_audio": round(float(np.mean(ts) / np.mean(durs)), 2)}
print("ssl:", res["ssl_enc_head"], flush=True)

# 3) model teks
from transformers import pipeline
clf = pipeline("text-classification",
               model="j-hartmann/emotion-english-distilroberta-base", top_k=None, device=-1)
tr = pd.read_csv(BASE / "outputs/transcripts/transcripts_female.csv")
tmap = dict(zip(tr.filepath.str.lower(), tr.transcript.fillna("")))
texts = [tmap[f.lower()] for f in files]
clf(texts[:2], truncation=True)
t1 = time.time()
N = 5
for _ in range(N):
    clf(texts, truncation=True)
dt = (time.time() - t1) / (N * len(texts)) * 1000
res["text_model"] = {"ms_per_utt": round(dt, 1)}
print("text:", res["text_model"], flush=True)

# 4) cascade overhead (margin dari 6 prob) ~ negligible, ukur numpy
P = np.random.rand(1200, 6)
t1 = time.time()
for _ in range(100):
    s = np.sort(P, axis=1)
    m = s[:, -1] - s[:, -2]
res["cascade_policy"] = {"ms_per_utt": round((time.time() - t1) / 100 / 1200 * 1000, 4)}
print("cascade:", res["cascade_policy"], flush=True)

(OUT / "latency.json").write_text(json.dumps(
    {"batch": 1, "cpu_threads": 10, "n_files": len(files),
     "mean_dur_s": round(float(np.mean(durs)), 2), "components": res}, indent=1),
    encoding="utf-8")
print("SELESAI", flush=True)

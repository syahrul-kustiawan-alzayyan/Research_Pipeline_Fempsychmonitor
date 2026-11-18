# -*- coding: utf-8 -*-
"""Uji ketahanan noise: TESS test (YAF, n=1200) + Gaussian noise SNR 20/10/0 dB,
forward WavLM + head ensemble (3 seed). Ukur akurasi per SNR.
Output: outputs/bench/noise.json
"""
import json
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from pathlib import Path
import torch

BASE = Path(r"D:/model ser")
import sys
sys.path.insert(0, str(BASE))
from train_ssl import SSLHead, single_parts

torch.set_num_threads(10)
DS, TAG = "TESS", "single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS"
R = BASE / "outputs/retrain_ssl" / TAG
SSL = BASE / "outputs/ssl/wavlm-base-plus"


def load16(f):
    wav, sr = sf.read(f, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    return wav


m = pd.read_csv(SSL / (DS + "_ssl_order.csv"))
sub = single_parts(m, DS)
files = m.iloc[sub["test"]].filepath.tolist()
y = m.iloc[sub["test"]].label.to_numpy(int)
print("test files:", len(files), flush=True)

from transformers import AutoFeatureExtractor, AutoModel
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
mo = AutoModel.from_pretrained("microsoft/wavlm-base-plus")
mo.eval()
nets = []
for sd in [7, 42, 123]:
    net = SSLHead(6, hid=256, layer_init="mid")
    net.load_state_dict(torch.load(R / ("best_seed%d.pt" % sd), map_location="cpu", weights_only=True))
    net.eval()
    nets.append(net)
sc = np.load(R / "scaler.npz")

rng = np.random.RandomState(0)
wavs = [load16(f) for f in files]
ord_len = np.argsort([len(w) for w in wavs])  # bucket panjang -> padding minimal
wavs = [wavs[i] for i in ord_len]
y = y[ord_len]
print("wavs loaded + length-sorted", flush=True)

SNRS = [None, 20, 10, 0]
res = {}
with torch.no_grad():
    for snr in SNRS:
        Ps = []
        for s in range(0, len(wavs), 8):
            bw = []
            for w in wavs[s:s + 8]:
                if snr is None:
                    bw.append(w)
                else:
                    sig = w.std() + 1e-9
                    bw.append((w + rng.normal(0, sig / (10.0 ** (snr / 20.0)), w.shape).astype(
                        np.float32)))
            inp = fe(bw, sampling_rate=16000, return_tensors="pt", padding=True, do_normalize=True)
            mask = inp["attention_mask"].to(torch.bool)
            out = mo(**inp, output_hidden_states=True, return_dict=True)
            hs = torch.stack(list(out.hidden_states), dim=0)  # (13,B,T,H)
            T = hs.shape[2]
            mframes = torch.zeros((len(bw), T), dtype=torch.bool)
            for b in range(len(bw)):
                ns = int(mask[b].sum())
                nf = max(1, (ns - 400) // 320 + 1) if ns > 400 else 1
                mframes[b, :min(nf, T)] = True
            mf = mframes.to(hs.dtype).unsqueeze(0).unsqueeze(-1)
            cnt = mf.sum(dim=2, keepdim=True).clamp_min(1)
            mean = (hs * mf).sum(dim=2, keepdim=True) / cnt
            var = (((hs - mean) ** 2) * mf).sum(dim=2, keepdim=True) / cnt
            feat = torch.cat([mean.squeeze(2), torch.sqrt(var + 1e-8).squeeze(2)], dim=-1
                             ).permute(1, 0, 2).numpy()
            feat = (feat - sc["mean"]) / sc["std"]
            ens = np.mean([torch.softmax(n(torch.from_numpy(feat.astype(np.float32))), dim=1
                                         ).numpy() for n in nets], axis=0)
            Ps.append(ens)
            if (len(Ps) * 8) % 400 == 0:
                print("  snr=%s %d/%d" % (snr, min((len(Ps)) * 8, len(wavs)), len(wavs)), flush=True)
        P = np.concatenate(Ps, axis=0)[:len(wavs)]
        acc = float((P.argmax(1) == y).mean())
        res[str(snr)] = round(acc, 4)
        print("SNR %s: acc=%.4f" % (snr, acc), flush=True)
(BASE / "outputs/bench/noise.json").write_text(json.dumps(
    {"dataset": DS, "n": len(files), "ensemble": [7, 42, 123], "acc_by_snr": res}, indent=1),
    encoding="utf-8")
print("SELESAI", flush=True)

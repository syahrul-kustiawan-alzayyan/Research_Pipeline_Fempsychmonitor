"""Ekstraksi frozen WavLM-base-plus: per-layer mean+std -> cache per dataset.
Menangani: sample-rate campuran (resample_poly), durasi variabel (masked stats),
batching bucketed, resume per dataset. Output: outputs/ssl/wavlm-base-plus/{ds}_ssl.npz
+ {ds}_ssl_order.csv
Jalankan dari D:\\model ser: python extract_ssl.py [--only TESS]
"""
from __future__ import annotations
import argparse, gc, sys, time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

BASE = Path(r"D:/model ser")
OUT = BASE / "outputs" / "ssl" / "hubert-base"
CKPT = "facebook/hubert-base-ls960"
DSS = ["TESS", "CREMA-D", "RAVDESS", "E-SERAVD", "IndoWaveSentiment"]
N_LAYER = 13
HID = 768


def load16(f):
    wav, sr = sf.read(f, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    return wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, ( __import__("os").cpu_count() or 4)))
    from transformers import AutoFeatureExtractor, AutoModel
    fe = AutoFeatureExtractor.from_pretrained(CKPT)
    mo = AutoModel.from_pretrained(CKPT)
    mo.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    dss = [a.only] if a.only else DSS
    for ds in dss:
        man = pd.read_csv(BASE / "outputs" / "feature_manifests" / f"{ds}_female.csv")
        man = man[man["transform"] == "orig"].reset_index(drop=True)
        out_npz, out_csv = OUT / f"{ds}_ssl.npz", OUT / f"{ds}_ssl_order.csv"
        if out_npz.exists() and out_csv.exists():
            print(f"{ds}: cache ada, skip", flush=True)
            continue
        files = man["filepath"].tolist()
        print(f"{ds}: {len(files)} file", flush=True)
        wavs = []
        t0 = time.time()
        for i, f in enumerate(files):
            try:
                wavs.append(load16(f))
            except Exception as e:
                print(f"  GAGAL {f}: {e}", flush=True)
                wavs.append(np.zeros(16000, dtype=np.float32))
            if (i + 1) % 500 == 0:
                print(f"  load {i + 1}/{len(files)}", flush=True)
        order = np.argsort([len(w) for w in wavs])
        stats = np.zeros((len(files), N_LAYER, 2 * HID), dtype=np.float32)
        nframes = np.zeros(len(files), dtype=np.int32)
        done = 0
        with torch.no_grad():
            for s in range(0, len(order), a.batch):
                idx = order[s:s + a.batch]
                bw = [wavs[i] for i in idx]
                inp = fe(bw, sampling_rate=16000, return_tensors="pt",
                         padding=True, do_normalize=True, return_attention_mask=True)
                mask = inp["attention_mask"].to(torch.bool)  # (B, samples)
                out = mo(**{k: (v if k != "attention_mask" else v) for k, v in inp.items()},
                         output_hidden_states=True, return_dict=True)
                hs = torch.stack(list(out.hidden_states), dim=0)  # (13,B,T,H)
                # frame valid: downsample mask ke T (stride 320)
                T = hs.shape[2]
                mframes = torch.zeros((len(bw), T), dtype=torch.bool)
                for b in range(len(bw)):
                    ns = int(mask[b].sum())
                    nf = max(1, (ns - 400) // 320 + 1) if ns > 400 else 1
                    mframes[b, :min(nf, T)] = True
                mf = mframes.to(hs.dtype).unsqueeze(0).unsqueeze(-1)  # (1,B,T,1)
                cnt = mf.sum(dim=2, keepdim=True).clamp_min(1)  # (1,B,1,1)
                mean = (hs * mf).sum(dim=2, keepdim=True) / cnt  # (13,B,1,H)
                var = (((hs - mean) ** 2) * mf).sum(dim=2, keepdim=True) / cnt
                std = torch.sqrt(var + 1e-8)
                feat = torch.cat([mean.squeeze(2), std.squeeze(2)], dim=-1)  # (13,B,1536)
                feat = feat.permute(1, 0, 2).cpu().numpy()
                for b, gi in enumerate(idx):
                    stats[gi] = feat[b]
                    nframes[gi] = int(mframes[b].sum())
                done += len(idx)
                if done % 200 < a.batch:
                    el = time.time() - t0
                    print(f"  {done}/{len(files)} ({el / max(done,1):.2f}s/file, el {el/60:.1f}m)", flush=True)
        np.savez_compressed(out_npz, stats=stats, nframes=nframes)
        man[["filepath", "emotion", "label", "dataset"]].to_csv(out_csv, index=False)
        print(f"{ds}: tersimpan {out_npz} size={out_npz.stat().st_size/1e6:.1f}MB", flush=True)
        del stats, wavs
        gc.collect()
    print("SELESAI", flush=True)


if __name__ == "__main__":
    sys.exit(main())

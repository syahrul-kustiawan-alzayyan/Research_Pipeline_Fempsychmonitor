# -*- coding: utf-8 -*-
"""Ekstraksi MFCC+ZCR female 5 dataset + varian waveform — port mandiri 1:1 dari
notebooks/pipeline/reextract_female_v2.ipynb (sel notebook 1,3,5,6,7).

Fitur per baris: 40 MFCC + delta + delta2 + ZCR -> (128, 121), n_fft=2048, hop=512,
truncate/pad 48000 sampel @16kHz, peak-normalize, standardisasi per-kolom.
Varian: orig, noise18, speed09, speed11, pitch_m1, pitch_p1 (seeded per file).

Jalankan dari D:\\model ser:
  python extract_mfcc_zcr.py [--datasets TESS,CREMA-D] [--variants orig] [--force]
  python extract_mfcc_zcr.py --verify   (bandingkan ekstraksi baru vs npz tersimpan)
Output: extracted_features/female/{ds}_features.npz + outputs/feature_manifests/{ds}_female.csv
"""
from __future__ import annotations
import argparse
import csv
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")  # llvmlite diblokir policy: librosa tanpa JIT

import random
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import librosa

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = Path(r"D:/model ser")
DATASET_ROOT = BASE_DIR / "Dataset"
OUTPUT_DIR = BASE_DIR / "extracted_features"
SHARD_DIR = BASE_DIR / "outputs" / "extract_shards"
MANIFEST_DIR = BASE_DIR / "outputs" / "feature_manifests"

SR, DURATION, N_MFCC, MAX_PAD_LEN = 16000, 3.0, 40, 128
N_FFT, HOP = 2048, 512
TARGET_LEN = int(DURATION * SR)
ALL_VARIANTS = ["orig", "noise18", "speed09", "speed11", "pitch_m1", "pitch_p1"]
ALL_DS = ["TESS", "CREMA-D", "RAVDESS", "E-SERAVD", "IndoWaveSentiment"]

emotion_map = {"happy": 0, "sad": 1, "angry": 2, "fearful": 3, "disgust": 4, "neutral": 5}
RAVDESS_EMO = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry",
               "06": "fearful", "07": "disgust"}
CREMA_EMO = {"NEU": "neutral", "HAP": "happy", "SAD": "sad", "ANG": "angry",
             "FEA": "fearful", "DIS": "disgust"}
ESERAVD_FOLDER_EMOTION = {"01_Angry": "angry", "02_Sad": "sad",
                          "03_Neutral": "neutral", "04_Happy": "happy"}
ESERAVD_EMO_CODE = {"01": "angry", "02": "sad", "03": "neutral", "04": "happy"}
INDOWAVE_EMOTION_MAP = {"01": "neutral", "02": None, "03": "happy", "04": "sad", "05": "angry"}


def _norm(e):
    e = (e or "").lower()
    return {"happy": "happy", "sad": "sad", "angry": "angry", "anger": "angry",
            "fear": "fearful", "fearful": "fearful", "disgust": "disgust",
            "neutral": "neutral"}.get(e)


def file_rng(filepath: str) -> np.random.RandomState:
    h = zlib.crc32(filepath.encode("utf-8")) & 0xFFFFFFFF
    return np.random.RandomState((SEED + h) % 100000)


def safe_resample(y, orig_sr, target_sr):
    for rt in ("soxr_hq", "fft"):
        try:
            return librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr, res_type=rt)
        except Exception:
            continue
    raise RuntimeError("resample gagal")


def apply_variant(y_16k: np.ndarray, variant: str, rng: np.random.RandomState):
    if variant == "orig":
        return y_16k
    if variant == "noise18":
        rms = float(np.sqrt(np.mean(y_16k ** 2))) + 1e-9
        return y_16k + rng.normal(0, rms / (10 ** (18 / 20)), y_16k.shape)
    if variant in ("speed09", "speed11"):
        return librosa.effects.time_stretch(y_16k, rate=0.9 if variant == "speed09" else 1.1)
    if variant in ("pitch_m1", "pitch_p1"):
        ns = -1 if variant == "pitch_m1" else 1
        for rt in ("soxr_hq", "fft"):
            try:
                return librosa.effects.pitch_shift(y_16k, sr=SR, n_steps=ns, res_type=rt)
            except Exception:
                continue
        raise RuntimeError("pitch_shift gagal")
    raise ValueError(variant)


def _zcr_numpy(y_1d, frame_length=2048, hop_length=512):
    # Pengganti librosa zero_crossing_rate (gufunc numba diblokir policy).
    # Setara: center=True (pad konstanta), zero_pos=True (0 dihitung positif).
    yp = np.pad(y_1d, frame_length // 2, mode="constant")
    fr = librosa.util.frame(yp, frame_length=frame_length, hop_length=hop_length)
    sg = np.sign(fr)
    sg[sg == 0] = 1
    return (np.abs(np.diff(sg, axis=0)).sum(axis=0) / 2 / (frame_length - 1)).reshape(1, -1)


def extract_mfcc_zcr(audio_16k: np.ndarray):
    y = audio_16k[:TARGET_LEN] if len(audio_16k) > TARGET_LEN else \
        np.pad(audio_16k, (0, TARGET_LEN - len(audio_16k)), mode="constant")
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT,
                                hop_length=HOP, fmax=SR / 2)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    zcr = _zcr_numpy(y, frame_length=N_FFT, hop_length=HOP)
    F = np.concatenate([mfcc.T, d1.T, d2.T, zcr.T], axis=1)
    F = F[:MAX_PAD_LEN, :] if F.shape[0] > MAX_PAD_LEN else \
        np.pad(F, ((0, MAX_PAD_LEN - F.shape[0]), (0, 0)), mode="constant")
    for i in range(F.shape[1]):
        s = np.std(F[:, i])
        if s > 0:
            F[:, i] = (F[:, i] - np.mean(F[:, i])) / s
    return F.astype(np.float32)


def collect_jobs():
    crema_demo = {}
    with open(DATASET_ROOT / "VideoDemographics.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            crema_demo[str(int(r["ActorID"]))] = r["Sex"].strip().lower()
    jobs = []
    for actor_d in sorted((DATASET_ROOT / "Ravdess" / "audio_speech_actors_01-24").glob("Actor_*")):
        if int(actor_d.name.split("_")[1]) % 2 == 1:
            continue
        for fp in sorted(actor_d.glob("*.wav")):
            emo = _norm(RAVDESS_EMO.get(fp.stem.split("-")[2], ""))
            if emo:
                jobs.append(("RAVDESS", str(fp), emo))
    for fp in sorted((DATASET_ROOT / "Crema").glob("*.wav")):
        p = fp.stem.split("_")
        if crema_demo.get(p[0]) == "female":
            emo = _norm(CREMA_EMO.get(p[2].upper(), ""))
            if emo:
                jobs.append(("CREMA-D", str(fp), emo))
    for fol in sorted((DATASET_ROOT / "Tess").glob("OAF_*")) + sorted((DATASET_ROOT / "Tess").glob("YAF_*")):
        emo = _norm(fol.name.split("_", 1)[1])
        if not emo:
            continue
        for fp in sorted(fol.glob("*.wav")):
            jobs.append(("TESS", str(fp), emo))
    for ef, emo in sorted(ESERAVD_FOLDER_EMOTION.items()):
        for srcf in sorted((DATASET_ROOT / "E-SERAVD" / ef).iterdir()):
            if not srcf.is_dir():
                continue
            for fp in sorted(srcf.glob("*.wav")):
                p = fp.stem.split("-")
                assert p[0] == "02", fp.stem
                assert ESERAVD_EMO_CODE[p[1]] == emo, fp.stem
                jobs.append(("E-SERAVD", str(fp), emo))
    for actor_d in sorted((DATASET_ROOT / "IndoWaveSentiment").glob("Actor_*")):
        if int(actor_d.name.split("_")[1]) % 2 == 1:
            continue
        for fp in sorted(actor_d.glob("*.wav")):
            emo = INDOWAVE_EMOTION_MAP.get(fp.stem.split("-")[1])
            if emo:
                jobs.append(("IndoWaveSentiment", str(fp), emo))
    return jobs


def _one(job, variants):
    ds, fp, emo = job
    y0, sr0 = librosa.load(fp, sr=None)
    y16 = safe_resample(y0, sr0, SR) if sr0 != SR else y0
    rng = file_rng(fp)
    return [(ds, fp, emo, v, extract_mfcc_zcr(apply_variant(y16, v, rng))) for v in variants]


def run(datasets, variants, force):
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "female").mkdir(parents=True, exist_ok=True)
    jobs = [j for j in collect_jobs() if j[0] in datasets]
    cdf = pd.DataFrame(jobs, columns=["dataset", "filepath", "emotion"])
    print(f"total file female: {len(cdf)} -> {len(cdf) * len(variants)} baris", flush=True)
    n_cores = __import__("os").cpu_count() or 4
    workers = max(1, n_cores - 1) if n_cores > 2 else n_cores
    _w = _one(jobs[0], variants)
    print("warm-up OK:", _w[0][4].shape, flush=True)
    del _w
    t0 = time.time()
    done = 0
    for ds, g in cdf.groupby("dataset", sort=True):
        shard = SHARD_DIR / f"{ds}_female_v2.npz"
        if shard.exists() and not force:
            print(f"skip {ds} (shard ada; pakai --force untuk ulang)", flush=True)
            continue
        rows = list(g.itertuples(index=False, name=None))
        out = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_one, j, variants): j for j in rows}
            for fu in as_completed(futs):
                out.extend(fu.result())
                done += 1
                if done % 200 == 0:
                    el = time.time() - t0
                    print(f"  ...{done} file, {el:.0f}s, {done / el:.1f} file/s", flush=True)
        out.sort(key=lambda r: (r[1], r[3]))
        np.savez_compressed(shard,
                            features=np.stack([r[4] for r in out]),
                            dataset=np.array([r[0] for r in out]),
                            filepath=np.array([r[1] for r in out]),
                            emotion=np.array([r[2] for r in out]),
                            transform=np.array([r[3] for r in out]))
        print(f"{ds}: {len(rows)} file -> {len(out)} baris -> {shard.name}", flush=True)
    for ds in sorted(cdf["dataset"].unique()):
        sh = np.load(SHARD_DIR / f"{ds}_female_v2.npz")
        X, fp, emo, tr = sh["features"], sh["filepath"].astype(str), sh["emotion"].astype(str), \
            sh["transform"].astype(str)
        y = np.array([emotion_map[e] for e in emo])
        np.savez_compressed(OUTPUT_DIR / "female" / f"{ds}_features.npz", features=X, labels=y)
        pd.DataFrame({"filepath": fp, "dataset": ds, "emotion": emo, "label": y,
                      "transform": tr, "seed": SEED}).to_csv(MANIFEST_DIR / f"{ds}_female.csv", index=False)
        assert X.shape[1:] == (128, 121)
        print(f"OK {ds}: {X.shape}", flush=True)
    print("SELESAI", flush=True)


def verify(n_per_ds=3):
    import numpy as _np

    rng = _np.random.RandomState(0)
    ok_all = True
    for ds in ALL_DS:
        ref = _np.load(OUTPUT_DIR / "female" / f"{ds}_features.npz")["features"]
        man = pd.read_csv(MANIFEST_DIR / f"{ds}_female.csv")
        idx = rng.choice(len(man), size=min(n_per_ds, len(man)), replace=False)
        for i in idx:
            row = man.iloc[i]
            y0, sr0 = librosa.load(row.filepath, sr=None)
            y16 = safe_resample(y0, sr0, SR) if sr0 != SR else y0
            new = extract_mfcc_zcr(apply_variant(y16, row["transform"], file_rng(row["filepath"])))
            diff = float(_np.abs(new - ref[i]).max())
            ok = diff < 5e-4
            ok_all &= ok
            print(f"{ds} row{i} {row['transform']}: maxdiff={diff:.2e} {'OK' if ok else 'BEDA'}",
                  flush=True)
    print("VERIFIKASI:", "SEMUA COCOK" if ok_all else "ADA PERBEDAAN", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(ALL_DS))
    ap.add_argument("--variants", default=",".join(ALL_VARIANTS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        return verify()
    dss = [s for s in a.datasets.split(",") if s]
    vss = [s for s in a.variants.split(",") if s]
    assert set(dss) <= set(ALL_DS) and set(vss) <= set(ALL_VARIANTS)
    run(dss, vss, a.force)


if __name__ == "__main__":
    sys.exit(main())

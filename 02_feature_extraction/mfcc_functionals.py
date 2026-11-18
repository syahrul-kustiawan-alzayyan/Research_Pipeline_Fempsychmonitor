"""Fungsional MFCC TANPA normalisasi per-klip (baseline dangkal jujur) +
ablasi gender: train female-only vs +male, test female tetap.
Cache inkremental -> outputs/stats/mfcc_func_cache.npz
"""
import csv, sys, time
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd

sys.path.insert(0, '.')
from train_ssl import single_parts, EMO6
from extract_mfcc_zcr import CREMA_EMO, _norm, _zcr_numpy

SR = 16000
CACHE = 'outputs/stats/mfcc_func_cache.npz'
EI = {e: i for i, e in enumerate(EMO6)}


def load16(f):
    w, sr = sf.read(f, dtype='float32', always_2d=True)
    w = w.mean(axis=1)
    if sr != SR:
        g = gcd(int(sr), SR)
        w = resample_poly(w, SR // g, int(sr) // g).astype(np.float32)
    return w


def functionals(y):
    import librosa
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40, n_fft=2048, hop_length=512)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    z = _zcr_numpy(y, frame_length=2048, hop_length=512)
    fr = librosa.util.frame(np.pad(y, 1024, mode='constant'), frame_length=2048, hop_length=512)
    e = np.sqrt((fr ** 2).mean(axis=0, keepdims=True))
    F = np.concatenate([mfcc, d1, d2, z, e], axis=0)  # (122, T)
    stats = [F.mean(axis=1), F.std(axis=1), F.min(axis=1), F.max(axis=1)]
    return np.concatenate(stats + [np.array([len(y) / SR])])


def collect():
    tr = pd.read_csv('outputs/transcripts/transcripts_female.csv')
    jobs = []  # (filepath, emotion, gender, dataset)
    for _, r in tr[tr.dataset.isin(['TESS', 'CREMA-D', 'RAVDESS'])].iterrows():
        jobs.append((r.filepath, r.emotion, 'female', r.dataset))
    demo = {}
    with open('Dataset/VideoDemographics.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            demo[str(int(r['ActorID']))] = r['Sex'].strip().lower()
    import os
    for fp in sorted(os.listdir('Dataset/Crema')):
        if not fp.endswith('.wav'):
            continue
        p = fp.split('_')
        if demo.get(p[0]) == 'female':
            continue
        emo = _norm(CREMA_EMO.get(p[2].upper(), ''))
        if emo:
            jobs.append(('Dataset/Crema/' + fp, emo, 'male', 'CREMA-D'))
    return jobs


def main():
    jobs = collect()
    print('jobs:', len(jobs), flush=True)
    try:
        c = np.load(CACHE, allow_pickle=True)
        done = {f: v for f, v in zip(c['fps'], c['X'])}
        print('cache lanjut:', len(done), flush=True)
    except Exception:
        done = {}
    FPS, XS = list(done.keys()), [done[k] for k in done]
    META = {j[0]: j[1:] for j in jobs}
    t0 = time.time()
    for i, (fp, emo, gdr, ds) in enumerate(jobs):
        if fp in done:
            continue
        try:
            XS.append(functionals(load16(fp)))
            FPS.append(fp)
        except Exception as e:
            print('GAGAL', fp, e, flush=True)
            continue
        if len(XS) % 500 == 0:
            np.savez_compressed(CACHE, X=np.array(XS), fps=np.array(FPS))
            print('%d/%d %.1fm' % (len(XS), len(jobs), (time.time() - t0) / 60), flush=True)
    X = np.array(XS)
    FPS = np.array(FPS)
    np.savez_compressed(CACHE, X=X, fps=FPS)
    print('fitur:', X.shape, flush=True)


if __name__ == '__main__':
    main()

"""Decide empirically what extract_ssl.py actually fed the encoder.

The Kaggle probe showed that passing do_normalize=True as a call argument is
ignored by the transformers version on Kaggle. The baseline ran locally with
microsoft/wavlm-base-plus, whose preprocessor_config has do_normalize=true, so
the baseline input WAS normalised -- but which normalisation (per-utterance,
before batching, vs on the padded batch) is not recorded anywhere.

This resolves it: the baseline's cached features are on disk
(outputs/ssl/wavlm-base-plus/CREMA-D_ssl.npz). Recompute features for a few
cached utterances under each candidate and see which reproduces the cache.
CPU only. No training, no GPU.
"""
import pathlib

import numpy as np
import soundfile as sf
import torch

CACHE = pathlib.Path('outputs', 'ssl', 'wavlm-base-plus')
STATS = CACHE / 'CREMA-D_ssl.npz'
ORDER = CACHE / 'CREMA-D_ssl_order.csv'
CKPT = 'microsoft/wavlm-base-plus'
LOCAL_WAV = pathlib.Path('Dataset', 'Crema')
SR = 16000
N_PROBE = 6

TEST_SPK = {1003, 1018, 1024, 1028, 1030, 1037, 1046, 1047, 1075}


def load16(path):
    wav, sr = sf.read(str(path), dtype='float32', always_2d=True)
    wav = wav.mean(axis=1)
    return wav


def zero_mean_unit_var(wav):
    wav = wav - wav.mean()
    return wav / np.sqrt(wav.var() + 1e-7)


def features(model, wavs):
    """Exactly extract_ssl.py lines 70-93, on pre-batched waveforms."""
    padded = np.zeros((len(wavs), max(w.shape[0] for w in wavs)),
                      dtype=np.float32)
    mask = np.zeros((len(wavs), padded.shape[1]), dtype=np.int64)
    for i, w in enumerate(wavs):
        padded[i, :w.shape[0]] = w
        mask[i, :w.shape[0]] = 1

    m = torch.from_numpy(mask).to(torch.bool)
    values = torch.from_numpy(padded)
    with torch.no_grad():
        out = model(input_values=values, attention_mask=m,
                    output_hidden_states=True, return_dict=True)
    hs = torch.stack(list(out.hidden_states), 0)
    T = hs.shape[2]
    mf = torch.zeros((len(wavs), T), dtype=torch.bool)
    for b in range(len(wavs)):
        ns = int(m[b].sum())
        nf = max(1, (ns - 400) // 320 + 1) if ns > 400 else 1
        mf[b, :min(nf, T)] = True
    mfd = mf.to(hs.dtype).unsqueeze(0).unsqueeze(-1)
    cnt = mfd.sum(dim=2, keepdim=True).clamp_min(1)
    mean = (hs * mfd).sum(dim=2, keepdim=True) / cnt
    var = (((hs - mean) ** 2) * mfd).sum(dim=2, keepdim=True) / cnt
    std = torch.sqrt(var + 1e-8)
    feat = torch.cat([mean.squeeze(2), std.squeeze(2)], dim=-1)
    return feat.permute(1, 0, 2).numpy(), mf.sum(dim=1).numpy()


print('=' * 70)
print('1. cache baseline')
import csv
with open(ORDER, newline='', encoding='utf-8') as fh:
    rows = list(csv.DictReader(fh))
print('  order rows:', len(rows), '| cols:', list(rows[0].keys()))
npz = np.load(STATS)
stats, nframes = npz['stats'], npz['nframes']
print('  stats', stats.shape, '| nframes', nframes.shape)

# index of the cached utterances that are local test-speaker files
picks = []
for i, r in enumerate(rows):
    p = pathlib.Path(r['filepath'])
    if not p.is_file():
        p = LOCAL_WAV / p.name
    if not p.is_file():
        continue
    try:
        spk = int(p.name.split('_')[0])
    except ValueError:
        continue
    if spk in TEST_SPK:
        picks.append((i, p))
    if len(picks) >= N_PROBE:
        break
assert picks, 'tidak ada berkas test lokal yang cocok dengan cache'
print('  utteran test yang dipakai: %d' % len(picks))
for i, p in picks:
    print('    idx %5d  nframes cache %3d  %s' % (i, nframes[i], p.name))

print('=' * 70)
print('2. muat encoder lokal')
from transformers import AutoFeatureExtractor, AutoModel
fe = AutoFeatureExtractor.from_pretrained(CKPT)
model = AutoModel.from_pretrained(CKPT)
model.eval()
print('  config do_normalize =', getattr(fe, 'do_normalize', None))
print('  transformers', __import__('transformers').__version__)

print('=' * 70)
print('3. coba tiap kandidat normalisasi, bandingkan ke cache')
raw = [load16(p) for _, p in picks]
ref = np.stack([stats[i] for i, _ in picks]).astype(np.float64)

candidates = {}
candidates['A. tanpa normalisasi (input mentah)'] = raw
candidates['B. zero-mean unit-var per utterance'] = [zero_mean_unit_var(w) for w in raw]
# C: normalisasi Applied on the PADDED batch (what some transformers versions do)
padded = np.zeros((len(raw), max(w.shape[0] for w in raw)), dtype=np.float32)
for i, w in enumerate(raw):
    padded[i, :w.shape[0]] = w
candidates['C. zero-mean unit-var pada batch bertpadding'] = [padded]

for label, wavs in candidates.items():
    got, nf = features(model, [w.copy() for w in wavs])
    got = got.astype(np.float64)
    diff = np.abs(got - ref)
    denom = np.abs(ref).mean() + 1e-12
    print('  %s' % label)
    print('     max abs diff %.6f | mean abs diff %.6f | relatif %.4f'
          % (diff.max(), diff.mean(), diff.mean() / denom))
    print('     nframes hit: %s' % (list(nf) == list(nframes[[i for i, _ in picks]])))

print('=' * 70)
print('KESIMPULAN: kandidat dengan diff terkecil itulah yang dipakai baseline.')
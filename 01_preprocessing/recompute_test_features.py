"""Does recomputing the features explain 0.8117 instead of 0.8076?

The local chain reproduction used the baseline's CACHED features and hit
0.807588 exactly. Kaggle recomputes features, so it lands slightly elsewhere.
If recomputing all 738 test clips locally reproduces 0.8117, the pipeline is
confirmed end to end and the residual is pure fp32 batching/padding noise,
which is what a correct pipeline should show.

Slower than the rest: encoder forward on CPU for every test utterance.
"""
import csv
import pathlib
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

CACHE = pathlib.Path('outputs', 'ssl', 'wavlm-base-plus')
RUN = pathlib.Path('outputs', 'retrain_ssl',
                   'single_CREMA-D_mid_h256_fx1_auxTESS+RAVDESS')
WAVDIR = pathlib.Path('Dataset', 'Crema')
SR = 16000
LAYER_INIT_MID = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
EMO = {'ANG': 2, 'DIS': 4, 'FEA': 3, 'HAP': 0, 'NEU': 5, 'SAD': 1}
TE = {1003, 1018, 1024, 1028, 1030, 1037, 1046, 1047, 1075}
LIMIT = int(__import__('os').environ.get('LIMIT', '0')) or 10 ** 9


class SSLHead(nn.Module):
    def __init__(self, n_classes=6, hid=256, drop=0.4, layer_init='mid'):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(LAYER_INIT_MID))
        self.fc1 = nn.Linear(1536, hid)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hid, n_classes)

    def forward(self, x):
        a = torch.softmax(self.w, dim=0).view(1, -1, 1)
        return self.fc2(self.drop(torch.relu(self.fc1((x * a).sum(dim=1)))))


def macro_f1(pred, truth):
    out = []
    for c in range(6):
        tp = int(((pred == c) & (truth == c)).sum())
        fp = int(((pred == c) & (truth != c)).sum())
        fn = int(((pred != c) & (truth == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(out))


pos = {}
with open(CACHE / 'CREMA-D_ssl_order.csv', newline='', encoding='utf-8') as fh:
    for i, r in enumerate(csv.DictReader(fh)):
        pos[pathlib.Path(r['filepath']).name] = i

files = sorted((p for p in WAVDIR.glob('*.wav')
                if int(p.name.split('_')[0]) in TE), key=lambda p: p.name)
files = files[:LIMIT]
print('file test:', len(files))

sc = np.load(RUN / 'scaler.npz')
mean = np.asarray(sc['mean'], dtype=np.float32)
std = np.asarray(sc['std'], dtype=np.float32)
head = SSLHead()
head.load_state_dict(torch.load(RUN / 'best_seed7.pt', map_location='cpu',
                                weights_only=False), strict=True)
head.eval()
truth = np.array([EMO[p.name.split('_')[2]] for p in files])

from transformers import AutoModel
model = AutoModel.from_pretrained('microsoft/wavlm-base-plus')
model.eval()
print('encoder siap; menghitung fitur...', flush=True)

wavs = []
for p in files:
    w, sr = sf.read(str(p), dtype='float32', always_2d=True)
    w = w.mean(axis=1)
    assert sr == SR, 'sample rate bukan 16 kHz: %s' % p
    wavs.append(np.ascontiguousarray(w, dtype=np.float32))

order = np.argsort([len(w) for w in wavs])   # sama seperti extract_ssl.py
feats = np.zeros((len(wavs), 13, 1536), dtype=np.float32)
t0 = time.time()
B = 16
done = 0
with torch.no_grad():
    for s in range(0, len(order), B):
        idx = order[s:s + B]
        bw = [wavs[i] for i in idx]
        padded = np.zeros((len(bw), max(w.shape[0] for w in bw)),
                          dtype=np.float32)
        mask = np.zeros((len(bw), padded.shape[1]), dtype=np.int64)
        for i, w in enumerate(bw):
            padded[i, :w.shape[0]] = w
            mask[i, :w.shape[0]] = 1
        m = torch.from_numpy(mask).to(torch.bool)
        out = model(input_values=torch.from_numpy(padded), attention_mask=m,
                    output_hidden_states=True, return_dict=True)
        hs = torch.stack(list(out.hidden_states), 0)
        assert hs.shape[0] == 13, 'hidden_states = %d' % hs.shape[0]
        T = hs.shape[2]
        mf = torch.zeros((len(bw), T), dtype=torch.bool)
        for b in range(len(bw)):
            ns = int(m[b].sum())
            nf = max(1, (ns - 400) // 320 + 1) if ns > 400 else 1
            mf[b, :min(nf, T)] = True
        mfd = mf.to(hs.dtype).unsqueeze(0).unsqueeze(-1)
        cnt = mfd.sum(dim=2, keepdim=True).clamp_min(1)
        mu = (hs * mfd).sum(dim=2, keepdim=True) / cnt
        var = (((hs - mu) ** 2) * mfd).sum(dim=2, keepdim=True) / cnt
        sd = torch.sqrt(var + 1e-8)
        feat = torch.cat([mu.squeeze(2), sd.squeeze(2)], dim=-1)
        feat = feat.permute(1, 0, 2).numpy()
        for b, gi in enumerate(idx):
            feats[gi] = feat[b]
        done += len(bw)
        if done % 128 < B:
            print('  %d/%d (%.1f dtk)' % (done, len(wavs),
                                          time.time() - t0), flush=True)

print('  fitur selesai dalam %.1f dtk' % (time.time() - t0))
cache = np.load(CACHE / 'CREMA-D_ssl.npz')['stats'][[pos[p.name] for p in files]]
print('  selisih fitur thd cache: rerata %.3e, maks %.3e'
      % (np.abs(feats - cache).mean(), np.abs(feats - cache).max()))

Z = (feats - mean) / std
with torch.no_grad():
    pred = head(torch.from_numpy(Z)).argmax(1).numpy()
acc = float((pred == truth).mean())
print('=' * 66)
print('  akurasi dari FITUR HITUNG ULANG : %.4f  macroF1 %.4f'
      % (acc, macro_f1(pred, truth)))
zc = (cache - mean) / std
with torch.no_grad():
    predc = head(torch.from_numpy(zc)).argmax(1).numpy()
print('  akurasi dari CACHE baseline    : %.4f  macroF1 %.4f'
      % (float((predc == truth).mean()), macro_f1(predc, truth)))
print('  argmax sama: %d/%d' % (int((pred == predc).sum()), len(pred)))
print('=' * 66)
print('Kaggle melaporkan 0.8117. Bandingkan dengan angka hitung-ulang di atas.')
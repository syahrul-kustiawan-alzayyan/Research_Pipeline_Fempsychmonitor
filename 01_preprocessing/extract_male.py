"""Ekstraksi WavLM untuk CREMA-D MALE (ablasi gender level-SSL)."""
import csv
import numpy as np
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, AutoModel
from extract_ssl import load16, OUT, CKPT

demo = {}
with open('Dataset/VideoDemographics.csv', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        demo[str(int(r['ActorID']))] = r['Sex'].strip().lower()
from extract_mfcc_zcr import CREMA_EMO, _norm
EI = {'happy': 0, 'sad': 1, 'angry': 2, 'fearful': 3, 'disgust': 4, 'neutral': 5}
import os
files, emos = [], []
for fp in sorted(os.listdir('Dataset/Crema')):
    if not fp.endswith('.wav'):
        continue
    p = fp.split('_')
    if demo.get(p[0]) == 'female':
        continue
    emo = _norm(CREMA_EMO.get(p[2].upper(), ''))
    if emo:
        files.append('Dataset/Crema/' + fp)
        emos.append(emo)
print('male clips:', len(files))
fe = AutoFeatureExtractor.from_pretrained(CKPT)
mo = AutoModel.from_pretrained(CKPT)
mo.eval()
OUTM = OUT / 'male'
OUTM.mkdir(parents=True, exist_ok=True)
wavs = [load16(f) for f in files]
order = np.argsort([len(w) for w in wavs])
stats = np.zeros((len(files), 13, 1536), dtype=np.float32)
done = 0
with torch.no_grad():
    for s in range(0, len(order), 8):
        idx = order[s:s + 8]
        bw = [wavs[i] for i in idx]
        inp = fe(bw, sampling_rate=16000, return_tensors='pt', padding=True, do_normalize=True)
        out = mo(**dict(inp), output_hidden_states=True, return_dict=True)
        hs = torch.stack(list(out.hidden_states), dim=0)
        mf = hs.mean(dim=2, keepdim=True)
        var = ((hs - mf) ** 2).mean(dim=2, keepdim=True)
        feat = torch.cat([mf.squeeze(2), torch.sqrt(var + 1e-8).squeeze(2)], dim=-1
                         ).permute(1, 0, 2).numpy()
        for b, gi in enumerate(idx):
            stats[gi] = feat[b]
        done += len(idx)
        if done % 400 < 8:
            print('%d/%d' % (done, len(files)), flush=True)
np.savez_compressed(OUTM / 'CREMA-D-male_ssl.npz', stats=stats)
pd.DataFrame({'filepath': files, 'emotion': emos,
               'label': [EI[e] for e in emos],
               'dataset': 'CREMA-D-male'}).to_csv(OUTM / 'CREMA-D-male_ssl_order.csv', index=False)
print('SELESAI male:', stats.shape)

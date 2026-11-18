import json
import re
import numpy as np
import pandas as pd

EMO6 = ['happy', 'sad', 'angry', 'fearful', 'disgust', 'neutral']
LEX = {'en': {e: set(w) for e, w in
              json.loads(open('outputs/lexicon/en.json', encoding='utf-8').read()).items()}}
tr = pd.read_csv('outputs/transcripts/transcripts_female.csv')
tmap = dict(zip(tr.filepath.str.lower(), tr.transcript.fillna('').str.lower()))
o = pd.read_csv('outputs/ssl/wavlm-base-plus/TESS_ssl_order.csv')
lab = dict(zip(o.filepath.str.lower(), o.label))
TAG = 'single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS'
te = pd.read_csv('outputs/retrain_ssl/%s/audio_probs_test_seed7.csv' % TAG)
A = np.mean([pd.read_csv('outputs/retrain_ssl/%s/audio_probs_test_seed%d.csv' % (TAG, s)
                         ).filter(like='prob_').to_numpy() for s in (7, 42, 123)], axis=0)
P = np.zeros((len(te), 6))
hits = np.zeros(len(te))
tokpat = re.compile(r"[a-z']+")
for i, f in enumerate(te.filepath):
    toks = tokpat.findall(tmap.get(str(f).lower(), ''))
    h = np.array([sum(t in LEX['en'][e] for t in toks) for e in EMO6], float)
    hits[i] = h.sum()
    P[i] = h / h.sum() if h.sum() > 0 else np.full(6, 1 / 6)
y = np.array([lab[x.lower()] for x in te.filepath])
print('coverage:', round(float((hits > 0).mean()), 4))
for T in [1.0, 2.0, 5.0]:
    L = np.log(np.clip(P, 1e-9, 1)) / T
    E = np.exp(L - L.max(1, keepdims=True))
    S = E / E.sum(1, keepdims=True)
    t = (1 - S[:, 5]) * (hits > 0).astype(float)
    F = (1 - t)[:, None] * A + t[:, None] * S
    print('T=%.1f cov-gated fused=%.4f mean_t=%.4f' % (T, (F.argmax(1) == y).mean(), t.mean()))

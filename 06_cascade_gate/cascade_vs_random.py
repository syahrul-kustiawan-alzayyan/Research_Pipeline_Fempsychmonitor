"""Cascade vs acak vs oracle (TESS YAF): margin-routing vs baseline acak."""
import json
import numpy as np
import pandas as pd

EMO6 = ['happy', 'sad', 'angry', 'fearful', 'disgust', 'neutral']
MFCC = 'outputs/retrain_torch/single_TESS_auxCREMA-D+RAVDESS'
SSLD = 'outputs/retrain_ssl/single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS'


def load_probs(path):
    p = pd.read_csv(path)
    return p, np.stack([p['prob_%s' % e].to_numpy() for e in EMO6], axis=1)


o = pd.read_csv('outputs/ssl/wavlm-base-plus/TESS_ssl_order.csv')
lab = dict(zip(o.filepath.str.lower(), o.label))
import glob
mf = [f for f in glob.glob(MFCC + '/audio_probs_*single7.csv') if 'val' not in f][0]
p, Pm = load_probs(mf)
yt = np.array([lab[x.lower()] for x in p.filepath])
Pts = [load_probs(SSLD + '/audio_probs_test_seed%d.csv' % sd)[1] for sd in (7, 42, 123)]
Ps = np.mean(Pts, axis=0)
te0 = pd.read_csv(SSLD + '/audio_probs_test_seed7.csv')
assert (yt == np.array([lab[x.lower()] for x in te0.filepath])).all()
m_ok = (Pm.argmax(1) == yt).astype(float)
s_ok = (Ps.argmax(1) == yt).astype(float)
acc_m, acc_s = m_ok.mean(), s_ok.mean()
oracle = np.maximum(m_ok, s_ok).mean()
# margin routing: urutkan confidence MFCC menaik, eskalasi q terbawah
conf = Pm.max(1)
order = np.argsort(conf)
res = {}
for q in [0.2, 0.5]:
    k = int(len(yt) * q)
    esc = np.zeros(len(yt), bool)
    esc[order[:k]] = True
    acc_margin = np.where(esc, s_ok, m_ok).mean()
    acc_rand = (1 - q) * acc_m + q * acc_s
    res[str(q)] = {'margin': round(float(acc_margin), 4), 'random': round(float(acc_rand), 4),
                   'gain_over_random': round(float(acc_margin - acc_rand), 4)}
res['acc_mfcc'] = round(float(acc_m), 4)
res['acc_ssl'] = round(float(acc_s), 4)
res['oracle'] = round(float(oracle), 4)
res['n'] = len(yt)
print(json.dumps(res, indent=1))
json.dump(res, open('outputs/cascade/vs_random_oracle.json', 'w'), indent=1)

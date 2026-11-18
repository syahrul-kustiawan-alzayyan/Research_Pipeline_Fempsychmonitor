"""Baseline dangkal: LogisticRegression di atas statistik utterance
(mean+std 121-dim MFCC+Δ+Δ²+ZCR -> 242-dim), partisi IDENTIK single_parts
train_ssl (split seed sama) per dataset. Tanpa aux.
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from train_ssl import single_parts, EMO6

EI = {e: i for i, e in enumerate(EMO6)}
res = {}
for ds, fn in [('TESS', 'TESS_female_v2.npz'), ('CREMA-D', 'CREMA-D_female_v2.npz'),
               ('RAVDESS', 'RAVDESS_female_v2.npz')]:
    d = np.load('outputs/extract_shards/' + fn)
    m = (d['transform'] == 'orig')
    F, FP, EM = d['features'][m], d['filepath'][m], d['emotion'][m]
    X = np.concatenate([F.mean(axis=1), F.std(axis=1)], axis=1).astype(np.float64)
    y = np.array([EI[e] for e in EM])
    Md = pd.DataFrame({'filepath': FP, 'dataset': ds})
    parts = single_parts(Md, ds)
    sc = StandardScaler().fit(X[parts['train']])
    Xt = sc.transform(X[parts['train']])
    Xe = sc.transform(X[parts['test']])
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced')
    clf.fit(Xt, y[parts['train']])
    pr = clf.predict(Xe)
    acc = accuracy_score(y[parts['test']], pr)
    f1 = f1_score(y[parts['test']], pr, average='macro')
    res[ds] = {'acc': round(float(acc), 4), 'macroF1': round(float(f1), 4),
               'n_test': int(len(parts['test']))}
    print(ds, res[ds], flush=True)
json.dump(res, open('outputs/stats/lr_baseline.json', 'w'), indent=1)
print('saved')

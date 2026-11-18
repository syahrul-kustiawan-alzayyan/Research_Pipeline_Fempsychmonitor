"""LR baseline (fungsional MFCC tanpa norm per-klip) + ablasi gender."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from train_ssl import single_parts, EMO6
from mfcc_functionals import collect

EI = {e: i for i, e in enumerate(EMO6)}
jobs = collect()
meta = {j[0]: j[1:] for j in jobs}
c = np.load('outputs/stats/mfcc_func_cache.npz', allow_pickle=True)
FPS, X = [str(f) for f in c['fps']], c['X'].astype(np.float64)
emos = np.array([meta[f][0] for f in FPS])
gdr = np.array([meta[f][1] for f in FPS])
dss = np.array([meta[f][2] for f in FPS])
y = np.array([EI[e] for e in emos])

out = {}
for ds in ['TESS', 'CREMA-D', 'RAVDESS']:
    fem_idx = np.where((dss == ds) & (gdr == 'female'))[0]
    Md = pd.DataFrame({'filepath': [FPS[i] for i in fem_idx], 'dataset': ds})
    parts = single_parts(Md, ds)
    tr_f = fem_idx[parts['train']]
    te = fem_idx[parts['test']]
    sc = StandardScaler().fit(X[tr_f])
    acc_f, f1_f = None, None
    for tag in ['female-only'] + (['+male'] if ds == 'CREMA-D' else []):
        tr = tr_f
        if tag == '+male':
            male_idx = np.where((dss == 'CREMA-D') & (gdr == 'male'))[0]
            tr = np.concatenate([tr_f, male_idx])
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced')
        clf.fit(sc.transform(X[tr]), y[tr])
        pr = clf.predict(sc.transform(X[te]))
        a = round(float(accuracy_score(y[te], pr)), 4)
        f1 = round(float(f1_score(y[te], pr, average='macro')), 4)
        out.setdefault(ds, {})[tag] = {'acc': a, 'macroF1': f1,
                                       'n_train': int(len(tr)), 'n_test': int(len(te))}
        print(ds, tag, out[ds][tag], flush=True)
json.dump(out, open('outputs/stats/lr_func_baseline.json', 'w'), indent=1)
print('saved')

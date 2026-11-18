"""Kalibrasi gate untuk channel KEYWORD (lexicon): fit T di val, eval di test.
Cermin calibrate_fuse.py tetapi sumber teks = keyword fuse_ssl.text_probs."""
import json
import numpy as np
import pandas as pd
from fuse_ssl import text_probs, val_probs, TAG

EMO6 = ['happy', 'sad', 'angry', 'fearful', 'disgust', 'neutral']
LANG = {'TESS': 'en', 'CREMA-D': 'en', 'RAVDESS': 'en', 'E-SERAVD': 'en'}


def apply_T(P, T):
    L = np.log(np.clip(P, 1e-9, 1.0)) / T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


res = {}
for ds in ['TESS', 'CREMA-D', 'RAVDESS', 'E-SERAVD']:
    tag = TAG[ds]
    Pv_a, Mv = val_probs(ds, tag, [7, 42, 123])
    yv = Mv['label'].to_numpy(int)
    Pv_t, _ = text_probs(Mv['filepath'].tolist(), LANG[ds])
    best_T, best_n = 1.0, 1e18
    for T in np.arange(0.2, 10.01, 0.1):
        v = float(-np.log(np.clip(apply_T(Pv_t, T)[np.arange(len(yv)), yv], 1e-9, 1.0)).mean())
        if v < best_n:
            best_n, best_T = v, float(T)
    te = pd.read_csv('outputs/retrain_ssl/%s/audio_probs_test_seed7.csv' % tag)
    Pt_a = np.mean([pd.read_csv('outputs/retrain_ssl/%s/audio_probs_test_seed%d.csv' % (tag, s)
                                ).filter(like='prob_').to_numpy() for s in (7, 42, 123)], axis=0)
    Pt_t, _ = text_probs(te.filepath.tolist(), LANG[ds])
    o = pd.read_csv('outputs/ssl/wavlm-base-plus/%s_ssl_order.csv'
                    % ('TESS' if ds == 'TESS' else 'CREMA-D' if ds == 'CREMA-D' else 'RAVDESS' if ds == 'RAVDESS' else 'TESS'))
    lab = dict(zip(o.filepath.str.lower(), o.label)) if ds in ('TESS', 'CREMA-D', 'RAVDESS') else None
    if ds == 'E-SERAVD':
        import re
        TR = pd.read_csv('outputs/transcripts/transcripts_female.csv')
        lab = dict(zip(TR.filepath.str.lower(),
                       TR.emotion.map({e: i for i, e in enumerate(EMO6)})))
    yt = np.array([lab[x.lower()] for x in te.filepath])
    S = apply_T(Pt_t, best_T)
    t = 1 - S[:, 5]
    F = (1 - t)[:, None] * Pt_a + t[:, None] * S
    acc_a = float((Pt_a.argmax(1) == yt).mean())
    acc_f = float((F.argmax(1) == yt).mean())
    res[ds] = {'T_keyword': best_T, 'audio': round(acc_a, 4), 'fused': round(acc_f, 4),
               'mean_t': round(float(t.mean()), 4), 'n': len(yt)}
    print(ds, res[ds], flush=True)
json.dump(res, open('outputs/eval_ssl_fusion_tm/calibrated_keyword.json', 'w'), indent=1)
print('saved')

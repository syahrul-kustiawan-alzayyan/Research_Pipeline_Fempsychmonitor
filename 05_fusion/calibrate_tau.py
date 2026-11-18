"""Kalibrasi ambang cascade dari VALIDASI (bukan test): tau untuk tiap target eskalasi.
Verifikasi: terapkan tau di test, ukur rate aktual + akurasi."""
import json
import numpy as np
import pandas as pd

EMO6 = ['happy', 'sad', 'angry', 'fearful', 'disgust', 'neutral']
MFCC = 'outputs/retrain_torch/single_TESS_auxCREMA-D+RAVDESS'
SSLD = 'outputs/retrain_ssl/single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS'
o = pd.read_csv('outputs/ssl/wavlm-base-plus/TESS_ssl_order.csv')
lab = dict(zip(o.filepath.str.lower(), o.label))


def probs(f):
    p = pd.read_csv(f)
    return p, np.stack([p['prob_%s' % e].to_numpy() for e in EMO6], axis=1)


pv, Pv = probs(MFCC + '/audio_probs_val_single7.csv')
yv = np.array([lab[x.lower()] for x in pv.filepath])
mv = np.sort(Pv, axis=1)[:, -1] - np.sort(Pv, axis=1)[:, -2]  # margin validasi

pt, Pt = probs(MFCC + '/audio_probs_test_single7.csv')
yt = np.array([lab[x.lower()] for x in pt.filepath])
Pts = [probs(SSLD + '/audio_probs_test_seed%d.csv' % s)[1] for s in (7, 42, 123)]
Ps = np.mean(Pts, axis=0)
m_ok = (Pt.argmax(1) == yt).astype(float)
s_ok = (Ps.argmax(1) == yt).astype(float)
mt = np.sort(Pt, axis=1)[:, -1] - np.sort(Pt, axis=1)[:, -2]

out = {}
for q in [0.1, 0.2, 0.3, 0.5]:
    tau = float(np.quantile(mv, q))
    esc = mt < tau
    rate = float(esc.mean())
    acc = float(np.where(esc, s_ok, m_ok).mean())
    out[str(q)] = {'tau': round(tau, 4), 'rate_test': round(rate, 4),
                   'acc_test': round(acc, 4)}
    print('target %.1f -> tau=%.4f rate=%.4f acc=%.4f' % (q, tau, rate, acc))
json.dump(out, open('outputs/cascade/taus_val.json', 'w'), indent=1)

# verifikasi gate terkalibrasi (cermin logika Dart): T=5.0 teks, t=massa non-netral
cal = json.load(open('outputs/eval_ssl_fusion_tm/calibrated.json'))
print('T_text tersimpan:', cal['TESS']['T_text'], 'fused:', cal['TESS']['fused_tmass'])

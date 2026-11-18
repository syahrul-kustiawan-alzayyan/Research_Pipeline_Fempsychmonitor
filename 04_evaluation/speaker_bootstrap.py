import pandas as pd, numpy as np, json

rng = np.random.default_rng(0)
TR = pd.read_csv('outputs/transcripts/transcripts_female.csv')
key = TR.set_index('filepath')[['speaker_id', 'emotion']].to_dict('index')
EMO = ['happy', 'sad', 'angry', 'fearful', 'disgust', 'neutral']
out = {}
runs = [('TESS', 'single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS'),
        ('CREMA-D', 'single_CREMA-D_mid_h256_fx1_auxTESS+RAVDESS'),
        ('RAVDESS', 'single_RAVDESS_mid_h256_fx1_auxTESS+CREMA-D')]
for d, ddir in runs:
    ens = None
    fps = None
    for sd in [7, 42, 123]:
        p = pd.read_csv('outputs/retrain_ssl/%s/audio_probs_test_seed%d.csv' % (ddir, sd))
        v = p.filter(like='prob_').to_numpy()
        ens = v if ens is None else ens + v
        fps = p.filepath
    ens /= 3.0
    pred = np.array(EMO)[ens.argmax(1)]
    rows = [(f, key[f]['speaker_id'], key[f]['emotion'], pr) for f, pr in zip(fps, pred) if f in key]
    m = pd.DataFrame(rows, columns=['filepath', 'speaker_id', 'emotion', 'pred'])
    m['ok'] = (m.pred == m.emotion).astype(int)
    spk = m.groupby('speaker_id')['ok'].mean()
    acc = m.ok.mean()
    r = {'acc': round(float(acc), 4), 'n_test': len(m), 'n_spk': len(spk),
         'test_speakers': sorted(spk.index.tolist()),
         'per_speaker': {k: round(float(v), 4) for k, v in spk.items()},
         'spk_min': round(float(spk.min()), 4), 'spk_max': round(float(spk.max()), 4),
         'spk_sd': round(float(spk.std()), 4) if len(spk) > 1 else 0.0}
    if len(spk) >= 5:
        idx = spk.index.to_numpy()
        okv = m.set_index('speaker_id')['ok']
        boots = []
        for _ in range(5000):
            sel = rng.choice(idx, len(idx), replace=True)
            vals = np.concatenate([okv.loc[[s]].to_numpy() for s in sel])
            boots.append(vals.mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        r['ci95_speaker_bootstrap'] = [round(float(lo), 4), round(float(hi), 4)]
    else:
        r['note'] = 'fewer than 5 test speakers; report per-speaker values, LOSO pending'
    out[d] = r
    print(d, json.dumps(r))
json.dump(out, open('outputs/stats/speaker_bootstrap.json', 'w'), indent=1)
print('saved outputs/stats/speaker_bootstrap.json')

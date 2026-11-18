import pandas as pd

p = pd.read_csv('outputs/retrain_ssl/single_CREMA-D_mid_h256_fx1_auxTESS+RAVDESS/audio_probs_test_seed7.csv')
print('probs test speakers:', sorted(set(x.split('\\')[-1].split('_')[0] for x in p.filepath)))
t = pd.read_csv('outputs/splits/train.csv')
tc = t[t.dataset == 'CREMA-D']
print('train n:', len(tc), 'speakers:', sorted(tc.speaker_id.unique()))
te = pd.read_csv('outputs/splits/test.csv')
tec = te[te.dataset == 'CREMA-D']
print('test n:', len(tec), 'speakers:', sorted(tec.speaker_id.unique()))

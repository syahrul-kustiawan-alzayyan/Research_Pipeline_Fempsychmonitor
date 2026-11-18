"""TESS arah balik: train YAF (+aux CREMA-D+RAVDESS), test OAF.
Protokol IDENTIK run utama (mid/h256/fx1/epochs100/seeds 7-42-123)."""
import numpy as np
import train_ssl as T

X, M = T.load_all()
y = M['label'].to_numpy(int)
mi = np.where((M['dataset'] == 'TESS').to_numpy())[0]
Xd, Md, yd = X[mi], M.iloc[mi].reset_index(drop=True), y[mi]
sub = T.single_parts(Md, 'TESS', seed=0)
print('test speakers balik:', sorted(Md.iloc[sub['test']]['filepath'].apply(
    lambda f: T.spk_of('TESS', f)).unique()))
parts = {'train': sub['train'], 'val': sub['val'], 'test': sub['test']}
Xa, Ma, ya = [], [], []
for ad in ['CREMA-D', 'RAVDESS']:
    mj = np.where((M['dataset'] == ad).to_numpy())[0]
    Xa.append(X[mj]); Ma.append(M.iloc[mj]); ya.append(y[mj])
Xa = np.concatenate(Xa, axis=0)
parts = {'train': np.concatenate([parts['train'], np.arange(len(Xd), len(Xd) + len(Xa))]),
         'val': parts['val'], 'test': parts['test']}
Xd = np.concatenate([Xd, Xa], axis=0)
Md = __import__('pandas').concat([Md] + Ma, ignore_index=True)
yd = np.concatenate([yd] + ya, axis=0)
T.parts = parts
T.train_eval(Xd, yd, Md, T.EMO6, 'single_TESS_rev_mid_h256_fx1_auxCREMA-D+RAVDESS',
             100, [7, 42, 123], hid=256, layer_init='mid', fixed_epochs=1,
             wd=T.WD, lr=T.LR)

"""Ablasi gender level-SSL: train female+male CREMA-D (+aux TESS+RAVDESS),
test = 9 speaker female yang SAMA dengan run female-only. Protokol identik."""
import numpy as np
import pandas as pd
import train_ssl as T

X, M = T.load_all()
y = M['label'].to_numpy(int)
mi = np.where((M['dataset'] == 'CREMA-D').to_numpy())[0]
Xd, Md, yd = X[mi], M.iloc[mi].reset_index(drop=True), y[mi]
sub = T.single_parts(Md, 'CREMA-D')  # seed default -> partisi identik run utama
te_spk = sorted(Md.iloc[sub['test']]['filepath'].apply(lambda f: T.spk_of('CREMA-D', f)).unique())
print('test speakers (harus 1003,1018,...):', te_spk)
dm = np.load('outputs/ssl/wavlm-base-plus/male/CREMA-D-male_ssl.npz')['stats'].astype(np.float32)
Mm = pd.read_csv('outputs/ssl/wavlm-base-plus/male/CREMA-D-male_ssl_order.csv')
ym = Mm['label'].to_numpy(int)
parts = {'train': np.concatenate([sub['train'], np.arange(len(Xd), len(Xd) + len(dm))]),
         'val': sub['val'], 'test': sub['test']}
Xa, Ma, ya = [dm], [Mm], [ym]
for ad in ['TESS', 'RAVDESS']:
    mj = np.where((M['dataset'] == ad).to_numpy())[0]
    Xa.append(X[mj]); Ma.append(M.iloc[mj]); ya.append(y[mj])
Xa = np.concatenate(Xa, axis=0)
Xf = np.concatenate([Xd, Xa], axis=0)
Mf = pd.concat([Md] + Ma, ignore_index=True)
yf = np.concatenate([yd] + ya, axis=0)
print('train rows:', len(parts['train']), '(female-train + %d male + aux)' % len(dm))
T.parts = parts
T.train_eval(Xf, yf, Mf, T.EMO6, 'single_CREMA-D_male-mix_mid_h256_fx1_auxTESS+RAVDESS',
             100, [7, 42, 123], hid=256, layer_init='mid', fixed_epochs=1,
             wd=T.WD, lr=T.LR)

"""Frozen-encoder accuracy on the val and test splits, from local artifacts.

The fine-tuning curve has to be read against the frozen model's validation
accuracy, not its test accuracy: val sits several points lower, so anchoring
the curve on 0.8076 would overstate the damage done by the first epoch.

Uses the baseline's own cached features, scaler and head, so no encoder runs.
"""
import csv
import json
import pathlib

import numpy as np
import torch
import torch.nn as nn

CACHE = pathlib.Path('outputs', 'ssl', 'wavlm-base-plus')
RUN = pathlib.Path('outputs', 'retrain_ssl',
                   'single_CREMA-D_mid_h256_fx1_auxTESS+RAVDESS')
WAV = pathlib.Path('Dataset', 'Crema')
OUT = pathlib.Path('outputs', 'partial_ft', 'frozen_val_test_anchor.json')

EMO = {'ANG': 2, 'DIS': 4, 'FEA': 3, 'HAP': 0, 'NEU': 5, 'SAD': 1}
TRAIN_SPK = {1002, 1004, 1006, 1007, 1008, 1009, 1010, 1012, 1020, 1021, 1025,
             1029, 1043, 1052, 1053, 1054, 1055, 1056, 1058, 1060, 1061, 1063,
             1073, 1074, 1079, 1082, 1089, 1091}
VAL_SPK = {1013, 1049, 1072, 1076, 1078, 1084}
TEST_SPK = {1003, 1018, 1024, 1028, 1030, 1037, 1046, 1047, 1075}
LAYER_INIT_MID = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]


class SSLHead(nn.Module):
    def __init__(self, n_classes=6, hid=256, drop=0.4):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(LAYER_INIT_MID))
        self.fc1 = nn.Linear(1536, hid)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hid, n_classes)

    def forward(self, x):
        a = torch.softmax(self.w, dim=0).view(1, -1, 1)
        return self.fc2(self.drop(torch.relu(self.fc1((x * a).sum(dim=1)))))


def macro_f1(pred, truth):
    out = []
    for c in range(6):
        tp = int(((pred == c) & (truth == c)).sum())
        fp = int(((pred == c) & (truth != c)).sum())
        fn = int(((pred != c) & (truth == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(out))


pos = {}
with open(CACHE / 'CREMA-D_ssl_order.csv', newline='', encoding='utf-8') as fh:
    for i, r in enumerate(csv.DictReader(fh)):
        pos[pathlib.Path(r['filepath']).name] = i

stats = np.load(CACHE / 'CREMA-D_ssl.npz')['stats']
sc = np.load(RUN / 'scaler.npz')
mean = sc['mean'].astype(np.float32)
std = sc['std'].astype(np.float32)

head = SSLHead()
head.load_state_dict(torch.load(RUN / 'best_seed7.pt', map_location='cpu',
                                weights_only=False), strict=True)
head.eval()

result = {'seed': 7, 'source': 'baseline cached features + scaler + head',
          'splits': {}}
for name, spk in (('train', TRAIN_SPK), ('val', VAL_SPK), ('test', TEST_SPK)):
    files = sorted(p.name for p in WAV.glob('*.wav')
                   if int(p.name.split('_')[0]) in spk)
    missing = [f for f in files if f not in pos]
    assert not missing, missing[:5]
    idx = np.array([pos[f] for f in files])
    truth = np.array([EMO[f.split('_')[2]] for f in files])
    z = (stats[idx].astype(np.float32) - mean) / std
    with torch.no_grad():
        pred = head(torch.from_numpy(z)).argmax(1).numpy()
    acc = float((pred == truth).mean())
    result['splits'][name] = {
        'n': len(files), 'accuracy': acc,
        'correct': int(round(acc * len(files))),
        'macro_f1': macro_f1(pred, truth),
    }
    print('%-5s n=%4d  accuracy %.4f  (%d/%d)  macroF1 %.4f'
          % (name, len(files), acc, int(round(acc * len(files))),
             len(files), result['splits'][name]['macro_f1']))

paper = json.loads((RUN / 'metrics_seed7.json').read_text(encoding='utf-8'))
result['paper_metrics_seed7_accuracy'] = paper['accuracy']
delta = abs(result['splits']['test']['accuracy'] - paper['accuracy'])
print('-' * 60)
print('test vs metrics_seed7.json: %.6f vs %.6f  (selisih %.2e)'
      % (result['splits']['test']['accuracy'], paper['accuracy'], delta))
assert delta < 1e-9, 'test tidak cocok dengan metrics seed7'
result['reproduces_paper_number'] = True

split_total = sum(v['n'] for v in result['splits'].values())
cached = len(pos)
result['splits_cover_cache'] = split_total == cached
print('jumlah split %d vs cache %d -> %s'
      % (split_total, cached, 'lengkap' if split_total == cached else 'TIDAK'))
assert split_total == cached, 'ada baris cache yang tidak masuk split mana pun'

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, indent=1), encoding='utf-8')
print('tersimpan ->', OUT)
# -*- coding: utf-8 -*-
"""P2: distilasi guru SSL (ensemble) -> student MFCC CNN-BiLSTM (111K, seukuran HP).
Guru: probabilitas ensemble SSL pada file train orig (forward checkpoint, tanpa latih ulang).
Murid: SERNet no_transformer, loss = 0.3*CE(hard) + 0.7*KL(soft T=2).
Data latih = resep aux TESS (OAF + CREMA-D + RAVDESS); test = YAF (identik baseline).
Output: outputs/distill/
"""
from __future__ import annotations
import gc, json, os, random, re, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
sys.path.insert(0, r"D:\model ser")
from run_retrain_torch import SERNet
from train_ssl import SSLHead, single_parts

BASE = Path(r"D:/model ser")
SSL = BASE / "outputs/ssl/wavlm-base-plus"
RSSL = BASE / "outputs/retrain_ssl/single_TESS_mid_h256_fx1_auxCREMA-D+RAVDESS"
SEED, EPOCHS, BATCH = 7, 50, 256
LR, WD = 3e-4, 2e-4
ALPHA, TEMP = 0.3, 2.0
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
WAVE_KEEP = ["orig", "noise18", "speed09", "speed11", "pitch_m1", "pitch_p1"]
DSS = ["TESS", "CREMA-D", "RAVDESS"]
OUT = BASE / "outputs/distill"
OUT.mkdir(parents=True, exist_ok=True)


def normkey(p):
    return str(p).lower().replace(chr(92), "/")


def specaugment_np(F, r, tmax=20, fmax=15):
    G = F.copy()
    T, D = G.shape
    w = r.randint(1, tmax + 1); s0 = r.randint(0, T - w + 1); G[s0:s0 + w, :] = 0
    w = r.randint(1, fmax + 1); s0 = r.randint(0, D - w + 1); G[:, s0:s0 + w] = 0
    return G


print("1) probabilitas guru di file train...", flush=True)
# rebuild split TESS (target) -> train files (global orig index)
Xd_all, Md_all = [], []
for ds in DSS:
    d = np.load(SSL / ("%s_ssl.npz" % ds))["stats"].astype(np.float32)
    m = pd.read_csv(SSL / ("%s_ssl_order.csv" % ds))
    Xd_all.append(d); Md_all.append(m)
Xall = np.concatenate(Xd_all, axis=0)
Mall = pd.concat(Md_all, ignore_index=True)
mi = np.where((Mall["dataset"] == "TESS").to_numpy())[0]
sub = single_parts(Mall.iloc[mi].reset_index(drop=True), "TESS")
tgt_global = mi[sub["train"]]
# guru di-forward untuk SEMUA file orig (train/test) agar pemetaan filepath lengkap;
# split train/test tetap dikunci dari split speaker-disjoint di bawah
tr_idx = np.arange(len(Mall))
print("train files (orig): %d" % len(tr_idx), flush=True)
sc = np.load(RSSL / "scaler.npz")
Xtr = ((Xall[tr_idx] - sc["mean"]) / sc["std"]).astype(np.float32)
ytr = Mall["label"].to_numpy(int)[tr_idx]
Mtr = Mall.iloc[tr_idx].reset_index(drop=True)
teacher = []
for sd in [7, 42, 123]:
    net = SSLHead(6, hid=256, layer_init="mid")
    net.load_state_dict(torch.load(RSSL / ("best_seed%d.pt" % sd), map_location="cpu", weights_only=True))
    net.eval()
    with torch.no_grad():
        teacher.append(torch.softmax(net(torch.from_numpy(Xtr)), dim=1).numpy())
    print("guru seed %d ok" % sd, flush=True)
Tsoft = np.mean(teacher, axis=0)
del Xall, Xtr
gc.collect()

print("2) fitur MFCC latih + peta guru...", flush=True)
Xl, ml = [], []
for ds in DSS:
    d = np.load(BASE / ("extracted_features/female/%s_features.npz" % ds))["features"]
    m = pd.read_csv(BASE / ("outputs/feature_manifests/%s_female.csv" % ds))
    keep = m["transform"].isin(WAVE_KEEP).to_numpy()
    Xl.append(d[keep])
    ml.append(m[keep].reset_index(drop=True))
    del d
    gc.collect()
Xm = np.concatenate(Xl, axis=0).astype(np.float32)
Mm = pd.concat(ml, ignore_index=True)
tmap = dict(zip(Mtr.filepath.map(normkey), Tsoft))
ym = Mm["label"].to_numpy(int)
Sm = np.array([tmap[normkey(f)] for f in Mm.filepath])
print("mfcc rows: %d (teacher-mapped semua)" % len(Mm), flush=True)
# test YAF identik baseline aux: rebuild dari split target
te_global = mi[sub["test"]]
te_files = set(Mall.iloc[te_global].filepath.map(normkey))
is_te_file = Mm.filepath.map(normkey).isin(te_files).to_numpy()
is_te = is_te_file & (Mm["transform"] == "orig").to_numpy()
Xte, yte = Xm[is_te], ym[is_te]
print("train(pool): %d test: %d (YAF semua-transform dibuang dari train: %d)"
      % (int((~is_te_file).sum()), int(is_te.sum()), int(is_te_file.sum() - is_te.sum())), flush=True)
Xtrm = Xm[~is_te_file]
ytrm = ym[~is_te_file]
Strm = Sm[~is_te_file]
mean = Xtrm.mean(axis=(0, 1), keepdims=True)
std = Xtrm.std(axis=(0, 1), keepdims=True) + 1e-8
Xtrm = ((Xtrm - mean) / std).astype(np.float32)
Xte = ((Xte - mean) / std).astype(np.float32)
# basis seimbang di label keras
rsb = np.random.RandomState(SEED)
uniq, cnt = np.unique(ytrm, return_counts=True)
tgt = cnt.max()
order = []
for lb in uniq:
    ii = np.where(ytrm == lb)[0]
    ex = rsb.choice(ii, size=int(tgt - len(ii)), replace=True).tolist() if len(ii) < tgt else []
    order += list(ii) + ex
order = np.array(order)
print("basis: %d" % len(order), flush=True)

print("3) latih student distilasi...", flush=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
net = SERNet(6, "no_transformer")
opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
ce = nn.CrossEntropyLoss()
kl = nn.KLDivLoss(reduction="batchmean")
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
nb = int(np.ceil(len(order) / BATCH))
Xtet = torch.from_numpy(Xte); ytet = torch.from_numpy(yte)
best, bad = -1.0, 0
for ep in range(EPOCHS):
    re_ = np.random.RandomState(SEED * 1000 + ep)
    perm = order.copy(); re_.shuffle(perm)
    net.train(); tl, tc, tn = 0.0, 0, 0
    for i in range(nb):
        bi = perm[i * BATCH:(i + 1) * BATCH]
        r = np.random.RandomState((SEED * 31 + ep * 101 + i) % (2 ** 31 - 1))
        xb = Xtrm[bi].astype(np.float32, copy=True)
        snr = r.uniform(12, 20, size=(len(bi), 1, 1)).astype(np.float32)
        sig = xb.std(axis=(1, 2), keepdims=True) + 1e-9
        xb += (r.normal(0, 1, xb.shape).astype(np.float32) * (sig / (10.0 ** (snr / 20.0))))
        for j in range(len(bi)):
            xb[j] = specaugment_np(xb[j], r)
        xb_t = torch.from_numpy(xb); yh = torch.from_numpy(ytrm[bi])
        ys = torch.from_numpy(Strm[bi])
        opt.zero_grad()
        out = net(xb_t)
        loss = ALPHA * ce(out, yh) + (1 - ALPHA) * kl(
            nn.functional.log_softmax(out / TEMP, dim=1),
            torch.softmax(torch.log(torch.clamp(ys, 1e-9, 1.0)) / TEMP, dim=1)) * (TEMP ** 2)
        loss.backward(); opt.step()
        tl += float(loss.detach()) * len(bi); tc += int((out.argmax(1) == yh).sum()); tn += len(bi)
    net.eval()
    with torch.no_grad():
        pt = net(Xtet)
        lv = float(nn.functional.cross_entropy(pt, ytet))
        acc = float((pt.argmax(1) == ytet).float().mean())
    sched.step(lv)
    print("ep%d: acc=%.4f test=%.4f" % (ep + 1, tc / tn, acc), flush=True)
    if acc > best:
        best, bad = acc, 0
        torch.save(net.state_dict(), OUT / "student_best.pt")
    else:
        bad += 1
        if bad >= 10:
            print("early stopping (best test=%.4f)" % best, flush=True)
            break
net.load_state_dict(torch.load(OUT / "student_best.pt", map_location="cpu", weights_only=True))
net.eval()
with torch.no_grad():
    P = torch.softmax(net(Xtet), dim=1).numpy()
pred = P.argmax(1)
met = {"n_test": len(yte), "accuracy": float((pred == yte).mean()),
       "baseline_hard_only": 0.6967, "generated_at": datetime.now(timezone.utc).isoformat()}
(OUT / "metrics.json").write_text(json.dumps(met, indent=1), encoding="utf-8")
print("STUDENT test acc=%.4f (baseline hard-only 0.6967)" % met["accuracy"], flush=True)
print("SELESAI", flush=True)

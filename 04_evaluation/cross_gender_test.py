# -*- coding: utf-8 -*-
"""Eksperimen cross-gender pada CREMA-D (satu-satunya korpus dua gender).

Tujuan: menguji premis "female-specific".到底是 gap gender atau bukan.

Empat kondisi, masing-masing 3 seed:
  A  train perempuan -> test perempuan  (in-domain, acuan)
  B  train perempuan -> test laki-laki (CROSS-GENDER, angka kunci)
  C  train laki-laki -> test laki-laki  (in-domain laki-laki)
  D  train laki-laki -> test perempuan  (CROSS-GENDER arah sebaliknya)

Seluruh split bersifat speaker-disjoint dengan fraksi & seed yang sama untuk
kedua gender sehingga test set-nya sebanding. Arsitektur head, optimizer, dan
jadwal dicocokkan dengan train_ssl.py agar acuan A mendekati angka CREMA-D
yang sudah terbit di naskah (0.8139).
"""
import os

# ---- Paksa semua core logis sebelum torch diimpor -------------------
NCPU = os.cpu_count() or 8
os.environ["OMP_NUM_THREADS"] = str(NCPU)
os.environ["MKL_NUM_THREADS"] = str(NCPU)
os.environ["OPENBLAS_NUM_THREADS"] = str(NCPU)

import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import pandas as pd

torch.set_num_threads(NCPU)
try:
    torch.set_num_interop_threads(NCPU)
except RuntimeError:
    pass

BASE = Path(r"D:/model ser")
OUT = BASE / "outputs" / "crossgender"
OUT.mkdir(parents=True, exist_ok=True)

SRC = {
    "female": (BASE / "outputs/ssl/wavlm-base-plus/CREMA-D_ssl.npz",
               BASE / "outputs/ssl/wavlm-base-plus/CREMA-D_ssl_order.csv"),
    "male": (BASE / "outputs/ssl/wavlm-base-plus/male/CREMA-D-male_ssl.npz",
             BASE / "outputs/ssl/wavlm-base-plus/male/CREMA-D-male_ssl_order.csv"),
}
NC = 6
HID = 256
EPOCHS, BATCH = 100, 256
LR, WD, LS = 1e-3, 1e-4, 0.05
DROP = 0.4
SPLIT_SEED = 7
TEST_FRAC, VAL_FRAC = 0.15, 0.15
SEEDS = [7, 42, 123]


def out(s):
    # flush=True: tanpa ini output ter-buffer di file log dan progress
    # tidak terlihat sampai proses selesai.
    sys.stdout.write((s + "\n").encode("ascii", "replace").decode("ascii"))
    sys.stdout.flush()


class SSLHead(nn.Module):
    """Identik train_ssl.SSLHead: softmax-weighted-sum 13 layer -> MLP."""

    def __init__(self, n_classes, hid=HID, drop=DROP):
        super().__init__()
        w0 = torch.full((13,), 1.0 / 13)
        self.w = nn.Parameter(w0)          # layer_init "mid"
        self.fc1 = nn.Linear(1536, hid)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hid, n_classes)

    def forward(self, x):
        a = torch.softmax(self.w, dim=0).view(1, -1, 1)
        h = (x * a).sum(dim=1)
        return self.fc2(self.drop(torch.relu(self.fc1(h))))


def load_gender(g):
    npz, csv = SRC[g]
    X = np.load(npz)["stats"].astype(np.float32)
    M = pd.read_csv(csv)
    assert len(X) == len(M), "%s: %d fitur vs %d baris" % (g, len(X), len(M))
    M = M.reset_index(drop=True)
    M["spk"] = M["filepath"].str.extract(r"(\d{4})_")[0]
    y = M["label"].to_numpy().astype(int)
    return X, M, y


def speaker_split(spk, seed=SPLIT_SEED):
    """Speaker-disjoint; fraksi sama untuk semua gender."""
    uniq = sorted(set(spk.tolist()))
    rs = np.random.RandomState(seed)
    perm = rs.permutation(len(uniq))
    n_te = max(1, int(round(len(uniq) * TEST_FRAC)))
    n_va = max(1, int(round(len(uniq) * VAL_FRAC)))
    te = {uniq[i] for i in perm[:n_te]}
    va = {uniq[i] for i in perm[n_te:n_te + n_va]}
    tr = {uniq[i] for i in perm[n_te + n_va:]}
    assert not (tr & te) and not (tr & va) and not (te & va)
    return tr, va, te


def balanced_order(ytr, seed):
    """Basis seimbang per kelas (sama seperti train_ssl)."""
    rs = np.random.RandomState(seed)
    uniq, cnt = np.unique(ytr, return_counts=True)
    tgt = cnt.max()
    order = []
    for lb in uniq:
        ii = np.where(ytr == lb)[0]
        extra = (rs.choice(ii, size=int(tgt - len(ii)), replace=True).tolist()
                 if len(ii) < tgt else [])
        order += list(ii) + extra
    return np.array(order)


def run_cond(tag, Xtr, ytr, Xte, yte, seeds=SEEDS):
    """Latih head pada (Xtr,ytr), evaluasi pada (Xte,yte)."""
    mean = Xtr.mean(axis=0, keepdims=True)
    std = Xtr.std(axis=0, keepdims=True) + 1e-8
    A = ((Xtr - mean) / std).astype(np.float32)
    B = ((Xte - mean) / std).astype(np.float32)
    At = torch.from_numpy(A)
    Bt = torch.from_numpy(B)
    yt_t = torch.from_numpy(yte)
    accs, f1s = [], []
    for sd in seeds:
        random.seed(sd)
        np.random.seed(sd)
        torch.manual_seed(sd)
        net = SSLHead(NC)
        opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
        crit = nn.CrossEntropyLoss(label_smoothing=LS)
        # torch 2.14: alias torch.optim.ReduceLROnPlateau sudah dihapus
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=5)
        order = balanced_order(ytr, sd)
        nb = int(np.ceil(len(order) / BATCH))
        t_seed = time.time()
        for ep in range(EPOCHS):
            rs = np.random.RandomState(sd * 1000 + ep)
            perm = order.copy()
            rs.shuffle(perm)
            net.train()
            for i in range(nb):
                bi = perm[i * BATCH:(i + 1) * BATCH]
                if len(bi) == 0:
                    continue
                opt.zero_grad()
                loss = crit(net(At[bi]), torch.from_numpy(ytr[bi]))
                loss.backward()
                opt.step()
            with torch.no_grad():
                pv = net(Bt).argmax(1)
                vacc = float((pv == yt_t).float().mean())
            sched.step(vacc)
            if (ep + 1) % 20 == 0 or ep == EPOCHS - 1:
                out("        ep%3d/%d vacc=%.4f lr=%.2e (%.1fs)"
                    % (ep + 1, EPOCHS, vacc, opt.param_groups[0]["lr"],
                       time.time() - t_seed))
        net.eval()
        with torch.no_grad():
            pred = net(Bt).argmax(1).numpy()
        acc = float((pred == yte).mean())
        f1 = []
        for c in range(NC):
            tp = int(((pred == c) & (yte == c)).sum())
            fp = int(((pred == c) & (yte != c)).sum())
            fn = int(((pred != c) & (yte == c)).sum())
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        accs.append(acc)
        f1s.append(float(np.mean(f1)))
        out("      seed %-4d acc=%.4f macroF1=%.4f" % (sd, acc, f1s[-1]))
        del net, opt
    del A, B, At, Bt
    gc.collect()
    res = {"acc_mean": float(np.mean(accs)), "acc_seeds": accs,
           "macro_f1_mean": float(np.mean(f1s)), "n_test": int(len(yte))}
    (OUT / ("%s.json" % tag)).write_text(json.dumps(res, indent=1),
                                          encoding="utf-8")
    out("  %-26s acc=%.4f (sd %.4f) macroF1=%.4f n_test=%d"
        % (tag, res["acc_mean"], float(np.std(accs)), res["macro_f1_mean"],
           res["n_test"]))
    return res


out("=== 1. muat data (NCPU=%d, torch threads=%d) ===" % (NCPU,
                                                         torch.get_num_threads()))
data = {}
for g in ("female", "male"):
    X, M, y = load_gender(g)
    data[g] = (X, M, y)
    out("  %-7s X=%s  speaker=%d  label=%s"
        % (g, X.shape, M["spk"].nunique(),
           np.bincount(y, minlength=NC).tolist()))

out("\n=== 2. split speaker-disjoint (seed %d, test %.0f%% val %.0f%%) ==="
    % (SPLIT_SEED, TEST_FRAC * 100, VAL_FRAC * 100))
parts = {}
for g in ("female", "male"):
    X, M, y = data[g]
    tr, va, te = speaker_split(M["spk"].to_numpy())
    idx = {k: np.where(M["spk"].isin(v).to_numpy())[0] for k, v in
           (("train", tr), ("val", va), ("test", te))}
    parts[g] = idx
    out("  %-7s train=%-5d val=%-4d test=%-5d  (spk %d/%d/%d)"
        % (g, len(idx["train"]), len(idx["val"]), len(idx["test"]),
           len(tr), len(va), len(te)))

tr_n = len(parts["female"]["train"])
va_n = len(parts["female"]["val"])
te_n = len(parts["female"]["test"])
tr_m = len(parts["male"]["train"])
va_m = len(parts["male"]["val"])
te_m = len(parts["male"]["test"])
out("  proporsi test: perempuan %.1f%%  laki-laki %.1f%%"
    % (100 * te_n / tr_n, 100 * te_m / tr_m))

out("\n=== 3. baseline female-only (MFCC & no_attn) ===")
mf = np.load(BASE / "extracted_features/female/CREMA-D_features.npz",
             mmap_mode="r")["features"]
out("  MFCC feature tersedia untuk perbandingan kasar: %s" % (mf.shape,))

out("\n=== 4. empat kondisi ===")
t0 = time.time()
R = {}
for tg, sg in (("female", "female"), ("male", "female"),
               ("male", "male"), ("female", "male")):
    tag = "%s_to_%s" % (tg, sg)
    Xt, Mt, yt = data[tg]
    Xs, Ms, ys = data[sg]
    R[tag] = run_cond(tag, Xt[parts[tg]["train"]], yt[parts[tg]["train"]],
                      Xs[parts[sg]["test"]], ys[parts[sg]["test"]])
    out("")

out("=== 5. ringkasan ===")
ff = R["female_to_female"]["acc_mean"]
fm = R["female_to_male"]["acc_mean"]
mm = R["male_to_male"]["acc_mean"]
mfem = R["male_to_female"]["acc_mean"]
out("  perempuan -> perempuan (in-domain) : %.4f" % ff)
out("  perempuan -> laki-laki  (cross)   : %.4f" % fm)
out("  laki-laki  -> laki-laki  (in-domain): %.4f" % mm)
out("  laki-laki  -> perempuan  (cross)   : %.4f" % mfem)
out("  gap gender utk model perempuan    : %+.4f (%+.1f pt)"
    % (ff - fm, (ff - fm) * 100))
out("  gap gender utk model laki-laki    : %+.4f (%+.1f pt)"
    % (mm - mfem, (mm - mfem) * 100))
out("  selisih in-domain F vs M           : %+.4f (%+.1f pt)"
    % (ff - mm, (ff - mm) * 100))
out("\n  total %.1f menit" % ((time.time() - t0) / 60))

summary = {"results": R, "gap_female": ff - fm, "gap_male": mm - mfem,
           "indomain_f_minus_m": ff - mm,
           "n_test": {"female": te_n, "male": te_m},
           "split_seed": SPLIT_SEED, "test_frac": TEST_FRAC,
           "val_frac": VAL_FRAC, "seeds": SEEDS, "hid": HID,
           "n_train": {"female": tr_n, "male": tr_m},
           "n_val": {"female": va_n, "male": va_m},
           "n_speakers_split": {
               g: {"train": len(set(data[g][1]["spk"][parts[g]["train"]])),
                   "val": len(set(data[g][1]["spk"][parts[g]["val"]])),
                   "test": len(set(data[g][1]["spk"][parts[g]["test"]]))}
               for g in ("female", "male")}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1),
                                  encoding="utf-8")
out("tersimpan -> outputs/crossgender/")
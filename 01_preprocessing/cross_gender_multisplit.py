# -*- coding: utf-8 -*-
"""Versi robust: ulangi seluruh eksperimen cross-gender pada beberapa
partisi speaker.

Satu partisi tidak cukup: hanya 6-7 speaker di test set, sehingga-elected
speaker bisa menentukan arah gap. Di sini 5 partisi (split seed 7/17/23/31/47).
"""
import os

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
import pandas as pd
import torch
import torch.nn as nn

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
NC, HID, EPOCHS, BATCH = 6, 256, 100, 256
LR, WD, LS, DROP = 1e-3, 1e-4, 0.05, 0.4
TEST_FRAC, VAL_FRAC = 0.15, 0.15
SPLIT_SEEDS = [7, 17, 23, 31, 47]
TRAIN_SEEDS = [7, 42, 123]


def out(s):
    sys.stdout.write((s + "\n").encode("ascii", "replace").decode("ascii"))
    sys.stdout.flush()


class SSLHead(nn.Module):
    def __init__(self, n_classes, hid=HID, drop=DROP):
        super().__init__()
        self.w = nn.Parameter(torch.full((13,), 1.0 / 13))
        self.fc1 = nn.Linear(1536, hid)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hid, n_classes)

    def forward(self, x):
        a = torch.softmax(self.w, dim=0).view(1, -1, 1)
        return self.fc2(self.drop(torch.relu(self.fc1((x * a).sum(dim=1)))))


def load_gender(g):
    npz, csv = SRC[g]
    X = np.load(npz)["stats"].astype(np.float32)
    M = pd.read_csv(csv).reset_index(drop=True)
    assert len(X) == len(M), g
    M["spk"] = M["filepath"].str.extract(r"(\d{4})_")[0]
    return X, M, M["label"].to_numpy().astype(int)


def speaker_split(spk, seed):
    uniq = sorted(set(spk.tolist()))
    perm = np.random.RandomState(seed).permutation(len(uniq))
    n_te = max(1, int(round(len(uniq) * TEST_FRAC)))
    n_va = max(1, int(round(len(uniq) * VAL_FRAC)))
    te = {uniq[i] for i in perm[:n_te]}
    va = {uniq[i] for i in perm[n_te:n_te + n_va]}
    tr = {uniq[i] for i in perm[n_te + n_va:]}
    return tr, va, te


def balanced_order(ytr, seed):
    rs = np.random.RandomState(seed)
    uniq, cnt = np.unique(ytr, return_counts=True)
    tgt = cnt.max()
    order = []
    for lb in uniq:
        ii = np.where(ytr == lb)[0]
        order += list(ii) + (rs.choice(ii, size=int(tgt - len(ii)),
                                       replace=True).tolist()
                             if len(ii) < tgt else [])
    return np.array(order)


def run(Xtr, ytr, Xte, yte, seeds=TRAIN_SEEDS):
    mean = Xtr.mean(axis=0, keepdims=True)
    std = Xtr.std(axis=0, keepdims=True) + 1e-8
    At = torch.from_numpy(((Xtr - mean) / std).astype(np.float32))
    Bt = torch.from_numpy(((Xte - mean) / std).astype(np.float32))
    yt_t = torch.from_numpy(yte)
    accs = []
    for sd in seeds:
        random.seed(sd)
        np.random.seed(sd)
        torch.manual_seed(sd)
        net = SSLHead(NC)
        opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
        crit = nn.CrossEntropyLoss(label_smoothing=LS)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5,
                                                           patience=5)
        order = balanced_order(ytr, sd)
        nb = int(np.ceil(len(order) / BATCH))
        for ep in range(EPOCHS):
            # Seed per-epoch harus deterministik: pakai sd dan ep, bukan
            # np.random.randint, yang membuat run tidak reproducible.
            rs = np.random.RandomState(sd * 1000 + ep)
            perm = order.copy()
            rs.shuffle(perm)
            net.train()
            for i in range(nb):
                bi = perm[i * BATCH:(i + 1) * BATCH]
                if len(bi) == 0:
                    continue
                opt.zero_grad()
                crit(net(At[bi]), torch.from_numpy(ytr[bi])).backward()
                opt.step()
            with torch.no_grad():
                sched.step(float((net(Bt).argmax(1) == yt_t).float().mean()))
        net.eval()
        with torch.no_grad():
            accs.append(float((net(Bt).argmax(1).numpy() == yte).mean()))
        del net, opt
    del At, Bt
    gc.collect()
    return accs


out("NCPU=%d  torch threads=%d  split seeds=%s  train seeds=%s"
    % (NCPU, torch.get_num_threads(), SPLIT_SEEDS, TRAIN_SEEDS))
data = {g: load_gender(g) for g in ("female", "male")}
for g in ("female", "male"):
    X, M, y = data[g]
    out("  %-7s X=%s speaker=%d" % (g, X.shape, M["spk"].nunique()))

all_res = []
t0 = time.time()
for sseed in SPLIT_SEEDS:
    out("\n=== split seed %d ===" % sseed)
    parts = {}
    for g in ("female", "male"):
        X, M, y = data[g]
        tr, va, te = speaker_split(M["spk"].to_numpy(), sseed)
        parts[g] = {k: np.where(M["spk"].isin(v).to_numpy())[0]
                    for k, v in (("train", tr), ("val", va), ("test", te))}
        out("  %-7s train=%-5d test=%-5d (spk %d/%d/%d)"
            % (g, len(parts[g]["train"]), len(parts[g]["test"]),
               len(tr), len(va), len(te)))
    row = {"split_seed": sseed}
    for tg, sg in (("female", "female"), ("male", "female"),
                   ("male", "male"), ("female", "male")):
        Xt, Mt, yt = data[tg]
        Xs, Ms, ys = data[sg]
        accs = run(Xt[parts[tg]["train"]], yt[parts[tg]["train"]],
                   Xs[parts[sg]["test"]], ys[parts[sg]["test"]])
        row["%s_to_%s" % (tg, sg)] = accs
        out("  %-6s -> %-6s acc=%s  mean=%.4f"
            % (tg, sg, ["%.4f" % a for a in accs], float(np.mean(accs))))
    row["gap_female"] = (np.mean(row["female_to_female"])
                         - np.mean(row["female_to_male"]))
    row["gap_male"] = (np.mean(row["male_to_male"])
                       - np.mean(row["male_to_female"]))
    row["indomain_f_minus_m"] = (np.mean(row["female_to_female"])
                                 - np.mean(row["male_to_male"]))
    out("  >> gap FEM %+.1f pt | gap MALE %+.1f pt | in-domain F-M %+.1f pt"
        % (row["gap_female"] * 100, row["gap_male"] * 100,
           row["indomain_f_minus_m"] * 100))
    all_res.append(row)
    (OUT / "multisplit_partial.json").write_text(
        json.dumps(all_res, indent=1), encoding="utf-8")

out("\n=== RINGKASAN 5 SPLIT (mean acc per kondisi) ===")
out("%-26s %8s %8s" % ("kondisi", "mean", "sd"))
for key in ("female_to_female", "male_to_female", "male_to_male",
            "female_to_male"):
    v = [float(np.mean(r[key])) for r in all_res]
    out("%-26s %8.4f %8.4f" % (key, float(np.mean(v)), float(np.std(v))))
for key, lbl in (("gap_female", "gap gender model perempuan"),
                 ("gap_male", "gap gender model laki-laki"),
                 ("indomain_f_minus_m", "in-domain F - M")):
    v = [r[key] for r in all_res]
    out("%-26s %+.4f  (sd %.4f, rentang %+.4f..%+.4f)"
        % (lbl, float(np.mean(v)), float(np.std(v)), min(v), max(v)))
out("\ntotal %.1f menit" % ((time.time() - t0) / 60))
(OUT / "multisplit.json").write_text(json.dumps(all_res, indent=1),
                                     encoding="utf-8")
out("tersimpan -> outputs/crossgender/multisplit.json")
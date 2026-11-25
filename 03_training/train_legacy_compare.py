"""Train legacy MFCC models with and without attention for speaker-bootstrap comparison."""
from __future__ import annotations
import argparse, json, re, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE = Path(r"D:/model ser")
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
SEED, EPOCHS, BATCH = 7, 50, 256
LR, WD, LABEL_SMOOTH = 3e-4, 2e-4, 0.1
DROP_BILSTM, DROP_DENSE, EARLY_PATIENCE = 0.5, 0.65, 10


class LegacyMFCC(nn.Module):
    def __init__(self, n_classes, n_feats=121):
        super().__init__()
        self.conv1 = nn.Conv1d(n_feats, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.bilstm = nn.LSTM(64, 64, bidirectional=True, batch_first=True)
        self.fc1 = nn.Linear(128, 64)
        self.drop = nn.Dropout(DROP_DENSE)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = torch.relu(self.bn2(self.conv2(x)))
        x = x.transpose(1, 2)
        out, _ = self.bilstm(x)
        x = out.mean(dim=1)
        x = torch.relu(self.fc1(x))
        x = self.drop(x)
        return self.fc2(x)


class LegacyMFCCAttn(nn.Module):
    def __init__(self, n_classes, n_feats=121, n_heads=4):
        super().__init__()
        self.conv1 = nn.Conv1d(n_feats, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.bilstm = nn.LSTM(64, 64, bidirectional=True, batch_first=True)
        self.attn = nn.MultiheadAttention(128, n_heads, batch_first=True)
        self.fc1 = nn.Linear(128, 64)
        self.drop = nn.Dropout(DROP_DENSE)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = torch.relu(self.bn2(self.conv2(x)))
        x = x.transpose(1, 2)
        out, _ = self.bilstm(x)
        attn_out, _ = self.attn(out, out, out)
        x = attn_out.mean(dim=1)
        x = torch.relu(self.fc1(x))
        x = self.drop(x)
        return self.fc2(x)


def spk_of(ds, fp):
    name = str(fp).split("\\")[-1].split("/")[-1]
    if ds == "CREMA-D":
        return "CREMA_" + name.split("_")[0]
    if ds == "TESS":
        m = re.search(r"(OAF|YAF)", name)
        return "TESS_" + (m.group(1) if m else "UNK")
    if ds == "RAVDESS":
        m = re.search(r"Actor_(\d+)", name)
        return "RAVDESS_" + (m.group(1) if m else "UNK")
    if ds == "E-SERAVD":
        return "ESERAVD_" + name.split("-")[2]
    if ds == "IndoWaveSentiment":
        m = re.search(r"Actor_(\d+)", name)
        return "IW_" + (m.group(1) if m else "UNK")
    return str(name)


def speaker_disjoint_split(md, ds, seed=7):
    """Canonical partition (canonical_split.single_parts, seed 7) on the target
    corpus only; indices refer to rows of md_tgt (the target block)."""
    from canonical_split import single_parts, spk_of as _spk
    md = md.copy()
    md["spk"] = [_spk(r["dataset"], r["filepath"]) for _, r in md.iterrows()]
    md_tgt = md[md["dataset"] == ds].reset_index(drop=True)
    parts = single_parts(md_tgt, ds, seed)
    return parts, md_tgt


def load_features(ds, aux_list=[]):
    Xs, ms = [], []
    for _ds in [ds] + aux_list:
        d = np.load(BASE / "extracted_features" / "female" / f"{_ds}_features.npz")
        m = pd.read_csv(BASE / "outputs" / "feature_manifests" / f"{_ds}_female.csv")
        WAVE_KEEP = ["orig", "noise18", "speed09", "speed11", "pitch_m1", "pitch_p1"]
        keep = m["transform"].isin(WAVE_KEEP).to_numpy().copy()
        Xs.append(d["features"][keep])
        _m = m[keep].reset_index(drop=True)
        if "dataset" not in _m.columns:
            _m["dataset"] = _ds
        ms.append(_m)
    Xd = np.concatenate(Xs, axis=0)
    md = pd.concat(ms, ignore_index=True)
    return Xd, md


def train_model(model_cls, X_train, y_train, X_test, y_test, seed, epochs=50, device="cpu",
                X_val=None, y_val=None, select="val"):
    """Model selection protocol.

    select="val"  : checkpoint = highest VALIDATION accuracy, early stopping on validation.
    select="last" : fixed-epoch schedule, checkpoint = final epoch.
    The TEST split is never used to pick a checkpoint or to stop training.
    """
    import random
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    nc = len(EMO6)
    net = model_cls(nc).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)

    Xtr_t = torch.from_numpy(X_train).float().to(device)
    ytr_t = torch.from_numpy(y_train).long().to(device)
    Xte_t = torch.from_numpy(X_test).float().to(device)
    yte_t = torch.from_numpy(y_test).long().to(device)
    use_val = select == "val" and X_val is not None and len(X_val) > 0
    if use_val:
        Xva_t = torch.from_numpy(X_val).float().to(device)
        yva_t = torch.from_numpy(y_val).long().to(device)

    nb = int(np.ceil(len(X_train) / BATCH))
    best, bad = -1.0, 0
    best_state = None

    for ep in range(epochs):
        rsb = np.random.RandomState(seed * 1000 + ep)
        order = np.arange(len(X_train))
        rsb.shuffle(order)
        net.train()
        tl, tc, tn = 0.0, 0, 0
        for i in range(nb):
            bi = order[i * BATCH:(i + 1) * BATCH]
            xb = Xtr_t[bi]
            yb = ytr_t[bi]
            opt.zero_grad()
            out = net(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            tl += float(loss.detach()) * len(bi)
            tc += int((out.argmax(1) == yb).sum())
            tn += len(bi)
        net.eval()
        if use_val:
            with torch.no_grad():
                pv = net(Xva_t)
                vacc = float((pv.argmax(1) == yva_t).float().mean())
            if vacc > best:
                best, bad = vacc, 0
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= EARLY_PATIENCE:
                    break

    if use_val:
        net.load_state_dict(best_state)
        sel = "val_best"
    else:
        best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        sel = "last_epoch"
    net.eval()
    with torch.no_grad():
        Pt = torch.softmax(net(Xte_t), dim=1).cpu().numpy()
    pred = Pt.argmax(1)
    yt = y_test
    return pred, yt, Pt, float((pred == yt).mean()), sel, (round(best, 4) if use_val else None), ep + 1


def run_compare(ds, arch, seeds, aux_list=[], outdir=None, select="val"):
    if outdir is None:
        outdir = BASE / "outputs" / "retrain_torch" / f"compare_{arch}_{ds}"
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    X, md = load_features(ds, aux_list)
    parts, M = speaker_disjoint_split(md, ds, seed=7)
    print(f"Split {ds}: train={len(parts['train'])} val={len(parts['val'])} test={len(parts['test'])}")
    print(f"Test speakers: {sorted(M.iloc[parts['test']]['spk'].unique())}")

    X_train = X[parts["train"]]
    y_train = M.iloc[parts["train"]]["label"].to_numpy(int)
    # Evaluation uses the clean ('orig') utterances of the held-out speakers only.
    # Augmented waveform copies inherit the key of their source recording and
    # therefore stay in the same partition, but they are not scored.
    te_pos = parts["test"]
    if "transform" in M.columns:
        keep = M.iloc[te_pos]["transform"].to_numpy() == "orig"
        te_pos = te_pos[keep]
    va_pos = parts["val"]
    if len(va_pos) and "transform" in M.columns:
        keep = M.iloc[va_pos]["transform"].to_numpy() == "orig"
        va_pos = va_pos[keep]
    X_test = X[te_pos]
    y_test = M.iloc[te_pos]["label"].to_numpy(int)
    X_val = X[va_pos] if len(va_pos) else None
    y_val = M.iloc[va_pos]["label"].to_numpy(int) if len(va_pos) else None
    test_filepath = M.iloc[te_pos]["filepath"].to_numpy()
    test_spk = M.iloc[te_pos]["spk"].to_numpy()

    model_cls = LegacyMFCC if arch == "no_attn" else LegacyMFCCAttn

    all_results = []
    for sd in seeds:
        pred, yt, Pt, acc, sel, vacc, nep = train_model(
            model_cls, X_train, y_train, X_test, y_test, sd, epochs=EPOCHS,
            X_val=X_val, y_val=y_val, select=select)
        ap_df = pd.DataFrame({
            "filepath": test_filepath,
            "emotion": yt,
            "spk": test_spk,
            "pred": pred,
            "correct": (pred == yt).astype(int),
        })
        for i, e in enumerate(EMO6):
            ap_df[f"prob_{e}"] = Pt[:, i]
        ap_df.to_csv(outdir / f"test_preds_seed{sd}_{arch}.csv", index=False)
        all_results.append({"seed": sd, "arch": arch, "n_test": len(yt),
                           "accuracy": acc, "correct": int((pred == yt).sum()),
                           "selection": sel, "val_accuracy": vacc, "epochs_run": nep})
        print(f"TEST {ds} {arch} s{sd}: n={len(yt)} acc={acc:.4f} correct={int((pred == yt).sum())} sel={sel} val={vacc}")

    (outdir / "summary.json").write_text(json.dumps(all_results, indent=1), encoding="utf-8")
    print("SELESAI:", outdir)
    return all_results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CREMA-D")
    ap.add_argument("--arch", required=True, choices=["no_attn", "attn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    ap.add_argument("--aux", default="")
    ap.add_argument("--select", choices=["val", "last"], default="val",
                    help="checkpoint selection: 'val' (validation accuracy) or 'last' (final epoch).")
    a = ap.parse_args()
    aux = [s for s in a.aux.split(",") if s]
    run_compare(a.dataset, a.arch, a.seeds, aux_list=aux, select=a.select)

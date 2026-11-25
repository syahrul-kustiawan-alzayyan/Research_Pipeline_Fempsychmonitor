"""Train SSL head on speaker-disjoint CREMA-D for WavLM vs HuBERT comparison.
Saves per-utterance test predictions for speaker-bootstrap.
Usage: python train_ssl_compare.py --ssl wavlm|hubert --dataset CREMA-D --seeds 7 42 123
"""
from __future__ import annotations
import argparse, json, re, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE = Path(r"D:/model ser")
SEED, EPOCHS, BATCH = 7, 100, 256
LR, WD, LABEL_SMOOTH = 1e-3, 1e-4, 0.05
DROP, EARLY_PATIENCE = 0.4, 15
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]

class SSLHead(nn.Module):
    def __init__(self, n_classes, hid=256, drop=DROP, layer_init="uniform"):
        super().__init__()
        if layer_init == "mid":
            w0 = torch.tensor([0.,0.,0.,0.,1.,1.,1.,1.,1.,1.,1.,0.,0.])
        else:
            w0 = torch.zeros(13)
        self.w = nn.Parameter(w0)
        self.fc1 = nn.Linear(1536, hid)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hid, n_classes)
    def forward(self, x):
        a = torch.softmax(self.w, dim=0).view(1,-1,1)
        h = (x * a).sum(dim=1)
        return self.fc2(self.drop(torch.relu(self.fc1(h))))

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
    """Canonical partition (canonical_split.single_parts, seed 7).

    Identical to the partition used for the reported CREMA-D results, so the
    encoder-comparison and contemporary-baseline runs stay directly comparable
    with the main table and with the released split manifest.
    """
    from canonical_split import speaker_disjoint_split as _split
    return _split(md, ds, seed)

def train_eval(X, y, M, emos, tag, ssl_type, epochs, seeds, outdir, select="val"):
    """Model selection protocol.

    select="val"  : checkpoint chosen by highest VALIDATION accuracy, early stop on val.
    select="last" : fixed-epoch schedule, checkpoint = final epoch (no selection path).
    The TEST split is never used to pick a checkpoint or to stop training.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    nc = len(emos)
    Xs = {k: X[v] for k, v in parts.items()}
    ys = {k: y[v] for k, v in parts.items()}
    Ms = {k: M.iloc[v].reset_index(drop=True) for k, v in parts.items()}
    # scaler from train only
    mean = Xs["train"].mean(axis=0, keepdims=True)
    std = Xs["train"].std(axis=0, keepdims=True) + 1e-8
    np.savez_compressed(outdir / "scaler.npz", mean=mean, std=std)
    for k in Xs:
        Xs[k] = ((Xs[k] - mean) / std).astype(np.float32)

    all_results = []
    use_val = select == "val" and len(Xs["val"]) > 0
    for sd in seeds:
        import random
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        net = SSLHead(nc, hid=256)
        opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
        crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
        Xtt = torch.from_numpy(Xs["test"]); ytt = torch.from_numpy(ys["test"])
        Xva = torch.from_numpy(Xs["val"]) if use_val else None
        yva = torch.from_numpy(ys["val"]) if use_val else None
        nb = int(np.ceil(len(Xs["train"]) / BATCH))
        best, bad = -1.0, 0
        for ep in range(epochs):
            rsb = np.random.RandomState(sd * 1000 + ep)
            order = np.arange(len(Xs["train"])); rsb.shuffle(order)
            net.train(); tl, tc, tn = 0.0, 0, 0
            for i in range(nb):
                bi = order[i*BATCH:(i+1)*BATCH]
                r = np.random.RandomState((sd*31 + ep*101 + i) % (2**31-1))
                xb = Xs["train"][bi].copy()
                xb += r.normal(0, 0.02, xb.shape).astype(np.float32)
                mk = r.random(xb.shape) < 0.05
                xb[mk] = 0.0
                xb_t = torch.from_numpy(xb); yb_t = torch.from_numpy(ys["train"][bi])
                opt.zero_grad()
                out = net(xb_t); loss = crit(out, yb_t)
                loss.backward(); opt.step()
                tl += float(loss.detach()) * len(bi); tc += int((out.argmax(1)==yb_t).sum()); tn += len(bi)
            net.eval()
            if use_val:
                with torch.no_grad():
                    pv = net(Xva)
                    vacc = float((pv.argmax(1) == yva).float().mean())
                if vacc > best:
                    best, bad = vacc, 0
                    torch.save(net.state_dict(), outdir / f"best_seed{sd}.pt")
                else:
                    bad += 1
                    if bad >= EARLY_PATIENCE:
                        break
        if use_val:
            sel = "val_best"
        else:
            # fixed-epoch schedule: keep the final epoch (no test-based selection)
            torch.save(net.state_dict(), outdir / f"best_seed{sd}.pt")
            sel = "last_epoch"
        net.load_state_dict(torch.load(outdir / f"best_seed{sd}.pt", map_location="cpu", weights_only=True))
        net.eval()
        with torch.no_grad():
            Pt = torch.softmax(net(Xtt), dim=1).numpy()
        pred = Pt.argmax(1); yt = ys["test"]
        acc = float((pred == yt).mean())
        ap_df = pd.DataFrame({
            "filepath": Ms["test"]["filepath"].to_numpy(),
            "emotion": yt,
            "spk": Ms["test"]["spk"].to_numpy(),
            "pred": pred,
            "correct": (pred == yt).astype(int),
        })
        for i, e in enumerate(emos):
            ap_df[f"prob_{e}"] = Pt[:, i]
        ap_df.to_csv(outdir / f"test_preds_seed{sd}.csv", index=False)
        all_results.append({"seed": sd, "n_test": len(yt), "accuracy": acc,
                           "correct": int((pred==yt).sum()),
                           "selection": sel, "val_accuracy": (round(best, 4) if use_val else None),
                           "epochs_run": ep + 1, "n_val": int(len(Xs["val"]))})
        print(f"TEST {tag} {ssl_type} s{sd}: n={len(yt)} acc={acc:.4f} correct={int((pred==yt).sum())} sel={sel} val={best if use_val else 'NA'}")
    (outdir / "summary.json").write_text(json.dumps(all_results, indent=1), encoding="utf-8")
    print("SELESAI:", outdir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssl", required=True, choices=["wavlm", "hubert"])
    ap.add_argument("--dataset", default="CREMA-D")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    ap.add_argument("--select", choices=["val", "last"], default="val",
                    help="checkpoint selection: 'val' (validation accuracy) or 'last' (final epoch). "
                         "The test split is never used for selection.")
    a = ap.parse_args()

    ssl_name = {"wavlm": "wavlm-base-plus", "hubert": "hubert-base"}[a.ssl]
    ssl_path = BASE / "outputs" / "ssl" / ssl_name
    npz = np.load(ssl_path / f"{a.dataset}_ssl.npz")
    order = pd.read_csv(ssl_path / f"{a.dataset}_ssl_order.csv")
    X = npz["stats"].astype(np.float32)
    y = order["label"].to_numpy(int)
    global parts
    parts, M = speaker_disjoint_split(order, a.dataset, seed=7)
    print(f"Split: train={len(parts['train'])} val={len(parts['val'])} test={len(parts['test'])}")
    print(f"Test speakers: {sorted(M.iloc[parts['test']]['spk'].unique())}")
    tag = f"comp_{a.ssl}_{a.dataset}"
    outdir = BASE / "outputs" / "retrain_ssl" / tag
    train_eval(X, y, M, EMO6, tag, a.ssl, a.epochs, a.seeds, outdir, select=a.select)

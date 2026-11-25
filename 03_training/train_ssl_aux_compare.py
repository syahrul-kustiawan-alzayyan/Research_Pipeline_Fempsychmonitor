"""Train SSL head with and without auxiliary data for speaker-bootstrap comparison.
Usage: python train_ssl_aux_compare.py --ssl wavlm --dataset TESS --seeds 7 42 123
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
    """Canonical partition in a single GLOBAL index space.

    The target corpus is partitioned with canonical_split.single_parts (seed 7,
    identical to the partition used for the reported results); auxiliary corpus
    rows are always training data.
    """
    from canonical_split import single_parts, spk_of as _spk
    md = md.copy()
    md["spk"] = [_spk(r["dataset"], r["filepath"]) for _, r in md.iterrows()]
    tgt = (md["dataset"] == ds).to_numpy()
    tgt_pos = np.where(tgt)[0]
    sub = single_parts(md.iloc[tgt_pos].reset_index(drop=True), ds, seed)
    parts = {k: tgt_pos[v] for k, v in sub.items()}
    parts["aux"] = np.where(~tgt)[0]
    return parts, md

def load_ssl(ssl_type, datasets):
    """Load SSL features for given datasets."""
    ssl_name = {"wavlm": "wavlm-base-plus", "hubert": "hubert-base"}[ssl_type]
    ssl_path = BASE / "outputs" / "ssl" / ssl_name
    Xs, ms = [], []
    for ds in datasets:
        npz = np.load(ssl_path / f"{ds}_ssl.npz")
        order = pd.read_csv(ssl_path / f"{ds}_ssl_order.csv")
        Xs.append(npz["stats"].astype(np.float32))
        ms.append(order)
    X = np.concatenate(Xs, axis=0)
    M = pd.concat(ms, ignore_index=True)
    return X, M

def train_eval(X_train, y_train, X_test, y_test, test_filepath, test_spk, seed, epochs=100, outdir=None,
               X_val=None, y_val=None, select="val"):
    """Model selection protocol: 'val' = highest validation accuracy (early stop on
    validation); 'last' = fixed-epoch schedule using the final epoch.
    The TEST split is never used to pick a checkpoint or to stop training.
    """
    import random
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    nc = len(EMO6)
    net = SSLHead(nc).to("cpu")
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)

    Xtr_t = torch.from_numpy(np.ascontiguousarray(X_train)).float()
    ytr_t = torch.from_numpy(y_train).long()
    Xte_t = torch.from_numpy(np.ascontiguousarray(X_test)).float()
    yte_t = torch.from_numpy(y_test).long()
    use_val = select == "val" and X_val is not None and len(X_val) > 0
    if use_val:
        Xva_t = torch.from_numpy(np.ascontiguousarray(X_val)).float()
        yva_t = torch.from_numpy(y_val).long()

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
            xb = Xtr_t[bi].detach().clone().numpy()
            yb = ytr_t[bi]
            r = np.random.RandomState((seed * 31 + ep * 101 + i) % (2**31 - 1))
            xb += r.normal(0, 0.02, xb.shape).astype(np.float32)
            mk = r.random(xb.shape) < 0.05
            xb[mk] = 0.0
            xb_t = torch.from_numpy(xb)
            opt.zero_grad()
            out = net(xb_t)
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
        Pt = torch.softmax(net(Xte_t), dim=1).numpy()
    pred = Pt.argmax(1)
    yt = y_test
    acc = float((pred == yt).mean())

    ap_df = pd.DataFrame({
        "filepath": test_filepath,
        "emotion": yt,
        "spk": test_spk,
        "pred": pred,
        "correct": (pred == yt).astype(int),
    })
    for i, e in enumerate(EMO6):
        ap_df[f"prob_{e}"] = Pt[:, i]
    if outdir:
        ap_df.to_csv(outdir / f"test_preds_seed{seed}.csv", index=False)

    return pred, yt, Pt, acc, ap_df


def run_compare(ssl_type, ds, aux_list, seeds, outdir=None, select="val"):
    if outdir is None:
        aux_str = "_aux" + "+".join(aux_list) if aux_list == [] else "_noaux"
        outdir = BASE / "outputs" / "retrain_ssl" / f"compare_aux_{ssl_type}_{ds}{aux_str}"
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load all datasets. The TARGET dataset must come first so that the global
    # index space matches the concatenation order.
    all_datasets = [ds] + [d for d in aux_list if d != ds]
    X, M = load_ssl(ssl_type, all_datasets)
    y = M["label"].to_numpy(int)

    # Split target dataset speakers (global indices)
    parts, M_all = speaker_disjoint_split(M, ds, seed=7)
    print(f"Split {ds}: train={len(parts['train'])} val={len(parts['val'])} test={len(parts['test'])} aux={len(parts['aux'])}")
    print(f"Test speakers: {sorted(M_all.iloc[parts['test']]['spk'].unique())}")

    tgt_train_idx = parts["train"]
    val_idx = parts["val"]
    test_idx = parts["test"]
    all_train_idx = np.concatenate([parts["train"], parts["aux"]])  # target train + auxiliary data

    X_test = X[test_idx]
    y_test = y[test_idx]
    test_filepath = M.iloc[test_idx]["filepath"].to_numpy()
    test_spk = M_all.iloc[test_idx]["spk"].to_numpy()
    X_val = X[val_idx] if len(val_idx) else None
    y_val = y[val_idx] if len(val_idx) else None

    all_results = []
    for sd in seeds:
        # Train without aux (target only)
        X_train_noaux = X[tgt_train_idx]
        y_train_noaux = y[tgt_train_idx]
        pred_noaux, yt, Pt_noaux, acc_noaux, df_noaux = train_eval(
            X_train_noaux, y_train_noaux, X_test, y_test, test_filepath, test_spk, sd, epochs=EPOCHS,
            outdir=outdir, X_val=X_val, y_val=y_val, select=select)

        # Train with aux (target + auxiliary datasets)
        X_train_aux = X[all_train_idx]
        y_train_aux = y[all_train_idx]
        pred_aux, yt2, Pt_aux, acc_aux, df_aux = train_eval(
            X_train_aux, y_train_aux, X_test, y_test, test_filepath, test_spk, sd, epochs=EPOCHS,
            X_val=X_val, y_val=y_val, select=select)

        all_results.append({
            "seed": sd,
            "n_test": len(yt),
            "acc_noaux": acc_noaux,
            "acc_aux": acc_aux,
            "delta": acc_aux - acc_noaux,
            "correct_noaux": int((pred_noaux == yt).sum()),
            "correct_aux": int((pred_aux == yt2).sum()),
            "selection": select,
            "n_train_noaux": int(len(tgt_train_idx)),
            "n_train_aux": int(len(all_train_idx)),
        })
        print(f"TEST {ssl_type} {ds} s{sd}: noaux={acc_noaux:.4f} aux={acc_aux:.4f} delta={acc_aux-acc_noaux:+.4f}")

    (outdir / "summary.json").write_text(json.dumps(all_results, indent=1), encoding="utf-8")
    print("SELESAI:", outdir)
    return all_results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssl", required=True, choices=["wavlm", "hubert"])
    ap.add_argument("--dataset", default="TESS")
    ap.add_argument("--aux", default="CREMA-D,RAVDESS")
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    ap.add_argument("--select", choices=["val", "last"], default="val",
                    help="checkpoint selection: 'val' (validation accuracy) or 'last' (final epoch).")
    a = ap.parse_args()
    aux = [s for s in a.aux.split(",") if s]
    run_compare(a.ssl, a.dataset, aux, a.seeds, select=a.select)

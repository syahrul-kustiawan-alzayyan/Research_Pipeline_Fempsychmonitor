"""Trial latih 1 dataset saja (default TESS female-only) — speaker-disjoint internal.
Model/hyperparam/augmentasi IDENTIK run gabungan (apel-ke-apel).
Jalankan: python run_single_dataset.py [--dataset TESS] [--epochs 50] [--seeds 7]
Output: outputs/retrain_torch/single_{ds}/
"""
from __future__ import annotations
import argparse, gc, json, os, random, re, sys, time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm.auto import tqdm

sys.path.insert(0, r"D:\model ser")
from run_retrain_torch import SERNet

BASE = Path(r"D:/model ser")
SEED, EPOCHS, BATCH = 7, 50, 256
LR, WD, LABEL_SMOOTH = 3e-4, 2e-4, 0.1
DROP_BILSTM, DROP_DENSE, EARLY_PATIENCE = 0.5, 0.65, 10
ARCH = "no_transformer"
EMO = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
WAVE_KEEP = ["orig", "noise18", "speed09", "speed11", "pitch_m1", "pitch_p1"]


def specaugment_np(F, r, tmax=20, fmax=15):
    G = F.copy()
    T, D = G.shape
    w = r.randint(1, tmax + 1); s0 = r.randint(0, T - w + 1); G[s0:s0 + w, :] = 0
    w = r.randint(1, fmax + 1); s0 = r.randint(0, D - w + 1); G[:, s0:s0 + w] = 0
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="TESS")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    ap.add_argument("--aux", default="", help="dataset tambahan untuk train multi-speaker, koma-pisah")
    ap.add_argument("--arch", default=ARCH, choices=["no_transformer", "full"])
    a = ap.parse_args()
    ds, aux = a.dataset, [s for s in a.aux.split(",") if s]
    tag = f"single_{a.dataset}" + ("_aux" + "+".join(aux) if aux else "") + ("" if a.arch == "no_transformer" else "_full")
    outdir = BASE / "outputs" / "retrain_torch" / tag
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"dataset={ds} aux={aux} out={outdir}", flush=True)

    Xl, ml = [], []
    for _ds in [ds] + aux:
        d = np.load(BASE / "extracted_features" / "female" / f"{_ds}_features.npz")
        m = pd.read_csv(BASE / "outputs" / "feature_manifests" / f"{_ds}_female.csv")
        assert len(d["features"]) == len(m), _ds
        keep = m["transform"].isin(WAVE_KEEP).to_numpy().copy()
        Xl.append(d["features"][keep])
        _m = m[keep].reset_index(drop=True)
        if "dataset" not in _m.columns:
            _m["dataset"] = _ds
        ml.append(_m)
        del d
        gc.collect()
    Xd = np.concatenate(Xl, axis=0)
    md = pd.concat(ml, ignore_index=True)
    del Xl, ml
    gc.collect()
    def _spk(row):
        fp, dd = str(row["filepath"]), str(row["dataset"])
        if dd == "TESS":
            m = re.search(r"(OAF|YAF)[^/\\\\]*", fp)
            return "TESS_" + (m.group(1) if m else "UNK")
        if dd == "CREMA-D":
            return "CREMA_" + fp.split("\\")[-1].split("_")[0]
        if dd == "RAVDESS":
            m = re.search(r"Actor_\d+", fp)
            return "RAVDESS_" + (m.group(0) if m else "UNK")
        if dd == "E-SERAVD":
            return "ESERAVD_" + fp.split("\\")[-1].split("-")[2]  # basename dulu: Gender-Emo-SOURCE-T-seq (path mengandung '-')
        if dd == "IndoWaveSentiment":
            m = re.search(r"Actor_\d+", fp)
            return "IW_" + (m.group(0) if m else "UNK")
        return fp
    md["spk"] = [_spk(r) for _, r in md.iterrows()]
    is_tgt = (md["dataset"] == ds).to_numpy()
    md_tgt = md[is_tgt].reset_index(drop=True)
    speakers = sorted(md_tgt["spk"].unique().tolist())
    print(f"speakers ({len(speakers)}): {speakers[:10]}", flush=True)
    rs = np.random.RandomState(SEED)
    sp = speakers.copy()
    rs.shuffle(sp)
    is_orig = (md_tgt["transform"] == "orig").to_numpy()
    pos = np.arange(len(md_tgt))
    if len(sp) == 2:
        # 1 speaker latih (85% file train + 15% val orig), 1 speaker test orig
        tr_pos = pos[md_tgt["spk"].to_numpy() == sp[0]]
        te_pos = pos[(md_tgt["spk"].to_numpy() == sp[1]) & is_orig]
        rs2 = np.random.RandomState(SEED)
        va_pos = rs2.choice(tr_pos, size=max(1, int(len(tr_pos) * 0.15)), replace=False)
        va_pos = va_pos[np.array([md_tgt["transform"].iloc[i] == "orig" for i in va_pos])]
        tr_pos = np.array([i for i in tr_pos if i not in set(va_pos.tolist())])
        sub = {"train": tr_pos, "val": va_pos, "test": te_pos}
    else:
        n_te = max(1, int(round(len(sp) * 0.2)))
        n_va = max(1, int(round((len(sp) - n_te) * 0.18)))
        te_s, va_s, tr_s = sp[:n_te], sp[n_te:n_te + n_va], sp[n_te + n_va:] or sp[n_te + n_va - 1:]
        if not tr_s:
            tr_s, va_s = va_s, []
        spk = md_tgt["spk"].to_numpy()
        sub = {"train": pos[np.isin(spk, tr_s)],
               "val": pos[np.isin(spk, va_s) & is_orig] if va_s else np.zeros(0, int),
               "test": pos[np.isin(spk, te_s) & is_orig]}
    tgt_global = np.where(is_tgt)[0]
    parts = {k: tgt_global[v] for k, v in sub.items()}
    if aux:
        aux_pos = np.where(~is_tgt)[0]
        parts["train"] = np.concatenate([parts["train"], aux_pos])
        print(f"AUX train += {len(aux_pos)} baris dari {aux}", flush=True)
    for k, v in parts.items():
        print(f"{k}: {len(v)} baris", flush=True)
    assert all(len(v) > 0 for v in parts.values()), "split kosong!"
    _ytest_probe = md["label"].to_numpy(int)[parts["test"]]
    _yval_probe = md["label"].to_numpy(int)[parts["val"]]
    assert len(np.unique(_ytest_probe)) > 1, f"test 1-kelas ({np.unique(_ytest_probe)}): split bocor, perbaiki speaker!"
    assert len(np.unique(_yval_probe)) > 1, f"val 1-kelas ({np.unique(_yval_probe)}): split bocor, perbaiki speaker!"
    X = {k: Xd[v].astype(np.float32) for k, v in parts.items()}
    y = {k: md["label"].to_numpy(int)[v] for k, v in parts.items()}
    M = {k: md.iloc[v].reset_index(drop=True) for k, v in parts.items()}
    del Xd, md
    gc.collect()
    mean = X["train"].mean(axis=(0, 1), keepdims=True)
    std = X["train"].std(axis=(0, 1), keepdims=True) + 1e-8
    np.savez_compressed(outdir / "scaler.npz", mean=mean, std=std)
    for k in X:
        X[k] = ((X[k] - mean) / std).astype(np.float32)
    # basis seimbang
    rsb = np.random.RandomState(SEED)
    Xtr, ytr = X["train"], y["train"]
    uniq, cnt = np.unique(ytr, return_counts=True)
    tgt = cnt.max()
    order = []
    for lb in uniq:
        ii = np.where(ytr == lb)[0]
        ex = rsb.choice(ii, size=int(tgt - len(ii)), replace=True).tolist() if len(ii) < tgt else []
        order += list(ii) + ex
    order = np.array(order)
    print(f"basis: {len(order)} (target/kelas {tgt})", flush=True)
    Xv, yv, Xt, yt = X["val"], y["val"], X["test"], y["test"]
    del X
    gc.collect()
    for sd in a.seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        net = SERNet(len(EMO), a.arch)
        opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
        crit = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
        Xvt = torch.from_numpy(Xv); yvt = torch.from_numpy(yv)
        nb = int(np.ceil(len(order) / BATCH))
        best, bad, hist = -1.0, 0, {"acc": [], "val_accuracy": []}
        for ep in tqdm(range(a.epochs), desc=f"{ds}/s{sd}"):
            re_ = np.random.RandomState(sd * 1000 + ep)
            perm = order.copy(); re_.shuffle(perm)
            net.train()
            tl, tc, tn = 0.0, 0, 0
            for i in range(nb):
                bi = perm[i * BATCH:(i + 1) * BATCH]
                r = np.random.RandomState((sd * 31 + ep * 101 + i) % (2 ** 31 - 1))
                xb = Xtr[bi].astype(np.float32, copy=True)
                snr = r.uniform(12, 20, size=(len(bi), 1, 1)).astype(np.float32)
                sig = xb.std(axis=(1, 2), keepdims=True) + 1e-9
                xb += (r.normal(0, 1, xb.shape).astype(np.float32) * (sig / (10.0 ** (snr / 20.0))))
                for j in range(len(bi)):
                    xb[j] = specaugment_np(xb[j], r)
                xb_t = torch.from_numpy(xb); yb_t = torch.from_numpy(ytr[bi])
                opt.zero_grad()
                out = net(xb_t)
                loss = crit(out, yb_t)
                loss.backward()
                opt.step()
                tl += float(loss.detach()) * len(bi); tc += int((out.argmax(1) == yb_t).sum()); tn += len(bi)
            net.eval()
            with torch.no_grad():
                pv = net(Xvt)
                lv = float(torch.nn.functional.cross_entropy(pv, yvt))
                acc = float((pv.argmax(1) == yvt).float().mean())
            sched.step(lv)
            hist["acc"].append(tc / tn); hist["val_accuracy"].append(acc)
            print(f"ep{ep + 1}: acc={tc / tn:.4f} val={acc:.4f}", flush=True)
            if acc > best:
                best, bad = acc, 0
                torch.save(net.state_dict(), outdir / f"best_seed{sd}.pt")
            else:
                bad += 1
                if bad >= EARLY_PATIENCE:
                    print(f"early stopping (best={best:.4f})", flush=True)
                    break
        (outdir / f"history_seed{sd}.json").write_text(json.dumps(hist), encoding="utf-8")
        net.load_state_dict(torch.load(outdir / f"best_seed{sd}.pt", map_location="cpu", weights_only=True))
        net.eval()
        with torch.no_grad():
            Pv = torch.softmax(net(torch.from_numpy(Xv)), dim=1).numpy()
            Pt = torch.softmax(net(torch.from_numpy(Xt)), dim=1).numpy()
        for _tag, _P, _M in [("val", Pv, M["val"]), ("test", Pt, M["test"])]:
            _ap = pd.DataFrame({"filepath": _M["filepath"].to_numpy()})
            for _i, _e in enumerate(EMO):
                _ap[f"prob_{_e}"] = _P[:, _i]
            _ap.to_csv(outdir / f"audio_probs_{_tag}_single{sd}.csv", index=False)
        pred = Pt.argmax(1)
        nc = len(EMO)
        cm = np.zeros((nc, nc), dtype=int)
        for t, p in zip(yt, pred):
            cm[int(t), int(p)] += 1
        tp = np.diag(cm).astype(float); fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
        prec = np.divide(tp, tp + fp, out=np.zeros(nc), where=(tp + fp) > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros(nc), where=(tp + fn) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(nc), where=(prec + rec) > 0)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(nc), EMO); ax.set_yticks(range(nc), EMO)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"Confusion {ds} test (acc={(pred == yt).mean():.3f})")
        for i in range(nc):
            for j in range(nc):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax); fig.tight_layout()
        fig.savefig(outdir / "confusion_matrix.png", dpi=150)
        plt.close(fig)
        met = {"dataset": ds, "seed": sd, "n_test": len(yt),
               "accuracy": float((pred == yt).mean()), "macro_f1": float(f1.mean()), "uar": float(rec.mean()),
               "per_class": {e: {"p": float(prec[i]), "r": float(rec[i]), "f1": float(f1[i])} for i, e in enumerate(EMO)},
               "generated_at": datetime.now(timezone.utc).isoformat()}
        (outdir / f"metrics_seed{sd}.json").write_text(json.dumps(met, indent=1), encoding="utf-8")
        if sd == a.seeds[0]:
            for _tag in ["val", "test"]:
                M[_tag][["filepath", "emotion", "dataset"]].to_csv(outdir / f"{_tag}_meta.csv", index=False)
        print(f"TEST {ds} s{sd}: acc={met['accuracy']:.4f} macroF1={met['macro_f1']:.4f}", flush=True)
    print("SELESAI:", outdir, flush=True)


if __name__ == "__main__":
    sys.exit(main())

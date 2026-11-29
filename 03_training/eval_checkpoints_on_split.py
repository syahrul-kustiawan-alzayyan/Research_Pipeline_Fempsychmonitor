"""Evaluasi Ensemble checkpoint pada test set yang DITETAPKAN (bukan partisi latihnya).

Dipakai untuk membandingkan bobot "partisi arsip" (outputs/retrain_ssl/pooled,
dilatih pada outputs/splits/) dengan bobot "partisi kanonik"
(outputs/retrain_ssl/canonical_pooled, dilatih pada outputs/splits_canonical)
pada test set yang sama, sehingga selisihnya tidak tercemar perbedaan partisi uji.

Jalankan dari D:\\model ser:
    python eval_checkpoints_on_split.py --run pooled --split-dir outputs/splits_canonical
"""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE = Path(r"D:/model ser")
SSL = BASE / "outputs" / "ssl" / "wavlm-base-plus"
RET = BASE / "outputs" / "retrain_ssl"
DSS = ["TESS", "CREMA-D", "RAVDESS", "E-SERAVD", "IndoWaveSentiment"]
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]


def normkey(p):
    return str(p).lower().replace("\\", "/")


def load_all():
    Xs, Ms = [], []
    for ds in DSS:
        d = np.load(SSL / f"{ds}_ssl.npz")
        m = pd.read_csv(SSL / f"{ds}_ssl_order.csv")
        Xs.append(d["stats"])
        Ms.append(m)
    return np.concatenate(Xs, axis=0).astype(np.float32), pd.concat(Ms, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder di outputs/retrain_ssl")
    ap.add_argument("--split-dir", default="outputs/splits_canonical")
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--layer-init", default="mid")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    sys.path.insert(0, str(BASE / "research_pipeline" / "03_training"))
    from train_ssl import SSLHead  # noqa

    X, M = load_all()
    y = M["label"].to_numpy(int)
    sdir = Path(a.split_dir)
    if not sdir.is_absolute():
        sdir = BASE / sdir
    splits = {}
    for n in ("train", "val", "test"):
        splits[n] = set(pd.read_csv(sdir / f"{n}.csv")["filepath"].map(normkey))
    keys = M["filepath"].map(normkey).to_numpy()
    idx = {n: np.where(np.array([k in splits[n] for k in keys]))[0] for n in splits}
    print(f"partisi uji: {a.split_dir} -> {len(idx['test'])} baris")

    run_dir = RET / a.run
    sc = np.load(run_dir / "scaler.npz")
    Xt = ((X[idx["test"]] - sc["mean"]) / sc["std"]).astype(np.float32)
    yt = y[idx["test"]]
    Mt = M.iloc[idx["test"]].reset_index(drop=True)

    nets = []
    for sd in a.seeds:
        ck = run_dir / f"best_seed{sd}.pt"
        if not ck.exists():
            print(f"  ! lewatkan seed {sd}")
            continue
        net = SSLHead(6, hid=a.hid, layer_init=a.layer_init)
        net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        net.eval()
        nets.append(net)
    if not nets:
        raise SystemExit("tidak ada checkpoint")

    Ps = []
    for net in nets:
        with torch.no_grad():
            Ps.append(torch.softmax(net(torch.from_numpy(Xt)), dim=1).numpy())
    P = np.mean(Ps, axis=0)
    pred = P.argmax(1)
    correct = (pred == yt)

    per = {}
    ds_arr = Mt["dataset"].to_numpy()
    for d in sorted(set(ds_arr)):
        m = ds_arr == d
        per[d] = {"n": int(m.sum()), "accuracy": round(float(correct[m].mean()), 4)}

    res = {
        "run": a.run, "split_dir": a.split_dir, "seeds_used": a.seeds,
        "n_test": int(len(yt)), "accuracy": round(float(correct.mean()), 4),
        "per_corpus": per,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    print(f"ENSEMBLE {a.run} pada {a.split_dir}: acc={res['accuracy']:.4f} (n={res['n_test']})")
    for d, v in per.items():
        print(f"   {d:<22} n={v['n']:>5}  acc={v['accuracy']:.4f}")

    out = Path(a.out) if a.out else (run_dir / f"eval_on_{sdir.name}.json")
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("tulis:", out)


if __name__ == "__main__":
    main()

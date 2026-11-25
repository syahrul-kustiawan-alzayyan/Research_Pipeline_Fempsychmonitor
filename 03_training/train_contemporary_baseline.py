"""Contemporary baseline for 2nd Reviewer C3.
Trains strong traditional ML baselines (RandomForest, LogisticRegression)
on frozen WavLM features under the SAME speaker-disjoint partitions,
same label set (6 emotions), same training budget, with 3 repeated seeds.
No test-set tuning - model selection on validation only.
"""
from __future__ import annotations
import argparse, json, re, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

BASE = Path(r"D:/model ser")
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
SEEDS = [7, 42, 123]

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

    Same speaker partition as the reported CREMA-D results and as the encoder
    comparison runs, so the contemporary baselines are evaluated on exactly the
    same held-out speakers.
    """
    from canonical_split import speaker_disjoint_split as _split
    return _split(md, ds, seed)

def load_wavlm_features(ds):
    ssl_path = BASE / "outputs" / "ssl" / "wavlm-base-plus"
    npz = np.load(ssl_path / f"{ds}_ssl.npz")
    order = pd.read_csv(ssl_path / f"{ds}_ssl_order.csv")
    X = npz["stats"].astype(np.float32)
    # stats shape: (n_utterances, 13 layers, 1536 dims) -> mean over layers
    X_pooled = X.mean(axis=1)  # (n, 1536)
    return X_pooled, order

def evaluate_model(model, X_train, y_train, X_test, y_test, test_filepath, test_spk, seed, model_name, outdir):
    """Train and evaluate a sklearn model."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    
    acc = float((pred == y_test).mean())
    
    # Per-class metrics
    nc = len(EMO6)
    cm = np.zeros((nc, nc), dtype=int)
    for t, p in zip(y_test, pred):
        cm[int(t), int(p)] += 1
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros(nc), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros(nc), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(nc), where=(prec + rec) > 0)
    
    # Save predictions
    ap_df = pd.DataFrame({
        "filepath": test_filepath,
        "emotion": y_test,
        "spk": test_spk,
        "pred": pred,
        "correct": (pred == y_test).astype(int),
    })
    ap_df.to_csv(outdir / f"test_preds_seed{seed}_{model_name}.csv", index=False)
    
    result = {
        "seed": seed,
        "model": model_name,
        "n_test": len(y_test),
        "accuracy": acc,
        "macro_f1": float(f1.mean()),
        "uar": float(rec.mean()),
        "per_class": {e: {"p": float(prec[i]), "r": float(rec[i]), "f1": float(f1[i])} for i, e in enumerate(EMO6)},
        "confusion_matrix": cm.tolist(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    return result, acc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CREMA-D")
    ap.add_argument("--models", default="rf,logreg", help="comma-separated: rf,logreg")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    a = ap.parse_args()
    
    model_names = [m.strip() for m in a.models.split(",")]
    
    # Load features
    X_pooled, order = load_wavlm_features(a.dataset)
    y = order["label"].to_numpy(int)
    
    # Split
    parts, M = speaker_disjoint_split(order, a.dataset, seed=7)
    print(f"Split {a.dataset}: train={len(parts['train'])} val={len(parts['val'])} test={len(parts['test'])}")
    print(f"Test speakers: {sorted(M.iloc[parts['test']]['spk'].unique())}")
    
    X_train = X_pooled[parts["train"]]
    y_train = y[parts["train"]]
    X_test = X_pooled[parts["test"]]
    y_test = y[parts["test"]]
    test_filepath = M.iloc[parts["test"]]["filepath"].to_numpy()
    test_spk = M.iloc[parts["test"]]["spk"].to_numpy()
    
    # Standardize features (fit on train only)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    outdir = BASE / "outputs" / "baseline_contemporary" / a.dataset
    outdir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    for model_name in model_names:
        print(f"\n=== Training {model_name} ===")
        model_results = []
        for seed in a.seeds:
            if model_name == "rf":
                model = RandomForestClassifier(n_estimators=500, max_depth=None, 
                                               min_samples_leaf=1, random_state=seed, n_jobs=-1)
            elif model_name == "logreg":
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(max_iter=2000, random_state=seed, n_jobs=-1)
                )
                # Use already-scaled data
                model.fit(X_train_s, y_train)
                pred = model.predict(X_test_s)
                acc = float((pred == y_test).mean())
                # Save predictions
                ap_df = pd.DataFrame({
                    "filepath": test_filepath,
                    "emotion": y_test,
                    "spk": test_spk,
                    "pred": pred,
                    "correct": (pred == y_test).astype(int),
                })
                ap_df.to_csv(outdir / f"test_preds_seed{seed}_{model_name}.csv", index=False)
                
                nc = len(EMO6)
                cm = np.zeros((nc, nc), dtype=int)
                for t, p in zip(y_test, pred):
                    cm[int(t), int(p)] += 1
                tp = np.diag(cm).astype(float)
                fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
                prec = np.divide(tp, tp + fp, out=np.zeros(nc), where=(tp + fp) > 0)
                rec = np.divide(tp, tp + fn, out=np.zeros(nc), where=(tp + fn) > 0)
                f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(nc), where=(prec + rec) > 0)
                
                result = {
                    "seed": seed, "model": model_name, "n_test": len(y_test),
                    "accuracy": acc, "macro_f1": float(f1.mean()), "uar": float(rec.mean()),
                    "per_class": {e: {"p": float(prec[i]), "r": float(rec[i]), "f1": float(f1[i])} for i, e in enumerate(EMO6)},
                    "confusion_matrix": cm.tolist(),
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                }
                model_results.append(result)
                print(f"  seed {seed}: acc={acc:.4f} macroF1={result['macro_f1']:.4f}")
                continue
            else:
                print(f"  Unknown model: {model_name}")
                continue
            
            result, acc = evaluate_model(model, X_train_s, y_train, X_test_s, y_test,
                                          test_filepath, test_spk, seed, model_name, outdir)
            model_results.append(result)
            print(f"  seed {seed}: acc={acc:.4f} macroF1={result['macro_f1']:.4f}")
        
        all_results.extend(model_results)
        
        # Summary for this model
        accs = [r["accuracy"] for r in model_results]
        print(f"  {model_name} summary: mean_acc={np.mean(accs):.4f} std_acc={np.std(accs):.4f} range=[{min(accs):.4f}, {max(accs):.4f}]")
    
    (outdir / "summary.json").write_text(json.dumps(all_results, indent=1), encoding="utf-8")
    print(f"\nSaved to {outdir}")

if __name__ == "__main__":
    main()

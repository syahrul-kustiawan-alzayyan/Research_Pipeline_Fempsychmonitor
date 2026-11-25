"""Speaker-grouped bootstrap comparing legacy no_attn vs attn models on CREMA-D."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")
EMO6 = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]

def spk_of(ds, fp):
    name = str(fp).split("\\")[-1].split("/")[-1]
    if ds == "CREMA-D":
        return "CREMA_" + name.split("_")[0]
    return str(name)

def paired_speaker_boot(df, pred_col_a, pred_col_b, emotion_col, n_iter=10000, seed=7):
    d = (df[pred_col_b].to_numpy() == df[emotion_col].to_numpy()).astype(float) - \
        (df[pred_col_a].to_numpy() == df[emotion_col].to_numpy()).astype(float)
    tmp = pd.DataFrame({"spk": df["spk"], "d": d})
    per = tmp.groupby("spk")["d"].mean().to_numpy()
    n = len(per)
    rng = np.random.RandomState(seed)
    S = rng.randint(0, n, size=(n_iter, n))
    dist = per[S].mean(1)
    ci_lo = float(np.percentile(dist, 2.5))
    ci_hi = float(np.percentile(dist, 97.5))
    return {
        "n_utterances": int(len(df)),
        "n_speakers": int(n),
        "mean_diff": round(float(per.mean()), 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "ci_includes_zero": bool(ci_lo <= 0 <= ci_hi),
    }

# Load no_attn predictions (single_CREMA-D)
no_attn_dir = BASE / "outputs" / "retrain_torch" / "single_CREMA-D"
attn_dir = BASE / "outputs" / "retrain_torch" / "single_CREMA-D_full"

all_preds = []
for sd in [7, 42, 123]:
    f1 = no_attn_dir / f"audio_probs_test_single{sd}.csv"
    f2 = attn_dir / f"audio_probs_test_single{sd}.csv"
    meta1 = no_attn_dir / "test_meta.csv"
    meta2 = attn_dir / "test_meta.csv"
    if not f1.exists() or not f2.exists():
        print(f"Missing seed {sd}: no_attn={f1.exists()}, attn={f2.exists()}")
        continue
    d1 = pd.read_csv(f1)
    d2 = pd.read_csv(f2)
    meta = pd.read_csv(meta1)
    # Get predictions (argmax of probs)
    prob_cols = [c for c in d1.columns if c.startswith("prob_")]
    d1["pred_noattn"] = d1[prob_cols].values.argmax(1)
    d2["pred_attn"] = d2[prob_cols].values.argmax(1)
    d1 = d1.merge(meta[["filepath", "emotion"]], on="filepath")
    d1["spk"] = d1["filepath"].apply(lambda x: spk_of("CREMA-D", x))
    d1["emotion_idx"] = d1["emotion"].map({e: i for i, e in enumerate(EMO6)})
    d1["seed"] = sd
    merged = d1[["filepath", "emotion", "emotion_idx", "spk", "pred_noattn", "seed"]].merge(
        d2[["filepath", "pred_attn"]], on="filepath")
    all_preds.append(merged)

if all_preds:
    df = pd.concat(all_preds, ignore_index=True)
    print(f"Combined no_attn vs attn: {len(df)} rows, {df['spk'].nunique()} speakers")
    
    result = paired_speaker_boot(df, "pred_noattn", "pred_attn", "emotion_idx")
    print(f"\nno_attn vs attn (speaker-bootstrap, attn - noattn):")
    print(f"  Mean diff: {result['mean_diff']}")
    print(f"  CI95: {result['ci95']}")
    print(f"  Includes zero: {result['ci_includes_zero']}")
    
    # Per seed
    for sd in [7, 42, 123]:
        df_sd = df[df["seed"] == sd]
        if len(df_sd) > 0:
            r = paired_speaker_boot(df_sd, "pred_noattn", "pred_attn", "emotion_idx")
            print(f"  Seed {sd}: mean_diff={r['mean_diff']}, CI95={r['ci95']}, zero={r['ci_includes_zero']}")
    
    # Overall accuracy per model
    noattn_acc = (df["pred_noattn"] == df["emotion_idx"]).mean()
    attn_acc = (df["pred_attn"] == df["emotion_idx"]).mean()
    print(f"\nOverall accuracy: no_attn={noattn_acc:.4f}, attn={attn_acc:.4f}")
    
    OUT = BASE / "outputs" / "stats" / "bootstrap_noattn_vs_attn_CREMA-D.json"
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nSaved to {OUT}")
else:
    print("No prediction files found!")

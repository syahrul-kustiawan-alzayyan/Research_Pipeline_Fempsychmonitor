"""Speaker-grouped bootstrap comparing WavLM vs HuBERT on CREMA-D."""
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

def paired_speaker_boot(df, col_a, col_b, n_iter=10000, seed=7):
    d = (df[col_b].to_numpy() == df["emotion"].to_numpy()).astype(float) - \
        (df[col_a].to_numpy() == df["emotion"].to_numpy()).astype(float)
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

# Load WavLM predictions
wavlm_dir = BASE / "outputs" / "retrain_ssl" / "comp_wavlm_CREMA-D"
hubert_dir = BASE / "outputs" / "retrain_ssl" / "comp_hubert_CREMA-D"

all_preds = []
for sd in [7, 42, 123]:
    f1 = wavlm_dir / f"test_preds_seed{sd}.csv"
    f2 = hubert_dir / f"test_preds_seed{sd}.csv"
    if not f1.exists() or not f2.exists():
        print(f"Missing seed {sd}: wavlm={f1.exists()}, hubert={f2.exists()}")
        continue
    d1 = pd.read_csv(f1)[["filepath", "emotion", "pred"]].rename(columns={"pred": "pred_wavlm"})
    d2 = pd.read_csv(f2)[["filepath", "pred"]].rename(columns={"pred": "pred_hubert"})
    # Need speaker info - add it
    d1["spk"] = d1["filepath"].apply(lambda x: spk_of("CREMA-D", x))
    d1["emotion"] = pd.read_csv(f1)["emotion"]
    d2["seed"] = sd
    merged = d1.merge(d2[["filepath", "pred_hubert"]], on="filepath")
    merged["seed"] = sd
    all_preds.append(merged)

if all_preds:
    df = pd.concat(all_preds, ignore_index=True)
    print(f"Combined WavLM vs HuBERT: {len(df)} rows, {df['spk'].nunique()} speakers")
    
    result = paired_speaker_boot(df, "pred_wavlm", "pred_hubert")
    print(f"\nWavLM vs HuBERT (speaker-bootstrap):")
    print(f"  Mean diff (HuBERT - WavLM): {result['mean_diff']}")
    print(f"  CI95: {result['ci95']}")
    print(f"  Includes zero: {result['ci_includes_zero']}")
    
    # Per seed
    for sd in [7, 42, 123]:
        df_sd = df[df["seed"] == sd]
        if len(df_sd) > 0:
            r = paired_speaker_boot(df_sd, "pred_wavlm", "pred_hubert")
            print(f"  Seed {sd}: mean_diff={r['mean_diff']}, CI95={r['ci95']}, zero={r['ci_includes_zero']}")
    
    OUT = BASE / "outputs" / "stats" / "bootstrap_wavlm_vs_hubert_CREMA-D.json"
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nSaved to {OUT}")
else:
    print("No prediction files found!")

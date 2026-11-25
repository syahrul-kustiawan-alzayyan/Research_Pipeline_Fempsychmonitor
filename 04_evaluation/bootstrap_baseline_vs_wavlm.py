"""Speaker-bootstrap comparing contemporary baselines vs WavLM frozen head on CREMA-D.
Uses seed=7 predictions (same test partition across all seeds)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")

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

# Load WavLM seed=7 predictions
wavlm_f = BASE / "outputs" / "retrain_ssl" / "comp_wavlm_CREMA-D" / "test_preds_seed7.csv"
wavlm_df = pd.read_csv(wavlm_f)
wavlm_df["spk"] = wavlm_df["filepath"].apply(lambda x: "CREMA_" + str(x).split("\\")[-1].split("_")[0])
print(f"WavLM seed7: {len(wavlm_df)} rows, {wavlm_df['spk'].nunique()} speakers")
print(f"WavLM acc: {(wavlm_df['pred'] == wavlm_df['emotion']).mean():.4f}")

for model_name in ["rf", "logreg"]:
    base_f = BASE / "outputs" / "baseline_contemporary" / "CREMA-D" / f"test_preds_seed7_{model_name}.csv"
    if not base_f.exists():
        print(f"\n{model_name}: no file {base_f}")
        continue
    base_df = pd.read_csv(base_f)
    base_df["spk"] = base_df["filepath"].apply(lambda x: "CREMA_" + str(x).split("\\")[-1].split("_")[0])
    print(f"\n{model_name} seed7: {len(base_df)} rows, {base_df['spk'].nunique()} speakers")
    print(f"{model_name} acc: {(base_df['pred'] == base_df['emotion']).mean():.4f}")
    
    # Merge on filepath
    merged = wavlm_df[["filepath", "pred", "emotion", "spk"]].rename(columns={"pred": "pred_wavlm"})
    base_sub = base_df[["filepath", "pred"]].rename(columns={"pred": f"pred_{model_name}"})
    merged = merged.merge(base_sub, on="filepath")
    
    result = paired_speaker_boot(merged, f"pred_{model_name}", "pred_wavlm", "emotion")
    print(f"\n{model_name} vs WavLM (speaker-bootstrap, WavLM - {model_name}):")
    print(f"  Mean diff: {result['mean_diff']}")
    print(f"  CI95: {result['ci95']}")
    print(f"  Includes zero: {result['ci_includes_zero']}")
    
    wavlm_acc = (merged["pred_wavlm"] == merged["emotion"]).mean()
    base_acc = (merged[f"pred_{model_name}"] == merged["emotion"]).mean()
    print(f"  Accuracy: WavLM={wavlm_acc:.4f}, {model_name}={base_acc:.4f}, diff={wavlm_acc-base_acc:+.4f}")
    
    OUT = BASE / "outputs" / "stats" / f"bootstrap_{model_name}_vs_wavlm_CREMA-D.json"
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"  Saved to {OUT}")

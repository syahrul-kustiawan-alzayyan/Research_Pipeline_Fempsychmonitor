"""Speaker-grouped bootstrap using eval/per_sample_predictions.csv which has speaker_id column."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")
p = BASE / "outputs" / "eval" / "per_sample_predictions.csv"
df = pd.read_csv(p)
print("Columns:", list(df.columns))
print("Shape:", df.shape)
print("Datasets:", df['dataset'].value_counts().to_dict())
print("Speaker IDs sample:", df['speaker_id'].head(10).tolist())
print("Unique speakers:", df['speaker_id'].nunique())

# Pooled speaker bootstrap: audio-only vs each comparison
def paired_speaker_boot(df, col_a, col_b, n_iter=10000, seed=7):
    d = (df[col_b].to_numpy() == df["emotion"].to_numpy()).astype(float) - \
        (df[col_a].to_numpy() == df["emotion"].to_numpy()).astype(float)
    tmp = pd.DataFrame({"spk": df["speaker_id"], "d": d})
    per = tmp.groupby("spk")["d"].mean().to_numpy()
    n = len(per)
    rng = np.random.RandomState(seed)
    S = rng.randint(0, n, size=(n_iter, n))
    dist = per[S].mean(1)
    return {
        "n_utterances": int(len(df)),
        "n_speakers": int(n),
        "mean_diff": round(float(per.mean()), 4),
        "ci95": [round(float(np.percentile(dist, 2.5)), 4),
                 round(float(np.percentile(dist, 97.5)), 4)],
        "ci_includes_zero": bool(np.percentile(dist, 2.5) <= 0 <= np.percentile(dist, 97.5)),
        "per_speaker_min": round(float(per.min()), 4),
        "per_speaker_max": round(float(per.max()), 4),
    }

results = {}
cols = [c for c in df.columns if c.startswith("pred_")]
for c in cols:
    if c == "pred_audio-only":
        continue
    key = f"audio-only vs {c}"
    results[key] = paired_speaker_boot(df, "pred_audio-only", c)
    print(f"{key}: mean_diff={results[key]['mean_diff']}, CI95={results[key]['ci95']}, includes_zero={results[key]['ci_includes_zero']}")

OUT = BASE / "outputs" / "stats" / "speaker_grouped_bootstrap_v2.json"
OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
print(f"\nSaved to {OUT}")

"""Speaker-grouped bootstrap for CREMA-D using speaker_id from filenames."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"D:/model ser")
p = BASE / "outputs" / "eval_single_CREMA-D" / "per_sample_predictions.csv"
df = pd.read_csv(p)
print("Shape:", df.shape)
print("Filepaths sample:", df['filepath'].head(5).tolist())

# Extract speaker ID from CREMA-D filename: 1001_DFA_ANG_XX.wav -> speaker 1001
def spk_cremad(fp):
    name = Path(fp).name
    return "CREMA_" + name.split("_")[0]

df["spk"] = [spk_cremad(f) for f in df["filepath"]]
print("Unique speakers:", df["spk"].nunique())
print("Speakers:", sorted(df["spk"].unique()))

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

results = {}
for c in ["pred_text-only", "pred_fuse-50:50", "pred_fuse-60:40", "pred_fuse-70:30", "pred_learned-w=0.75"]:
    results[f"audio-only vs {c}"] = paired_speaker_boot(df, "pred_audio-only", c)
    r = results[f"audio-only vs {c}"]
    print(f"audio-only vs {c}: mean_diff={r['mean_diff']}, CI95={r['ci95']}, includes_zero={r['ci_includes_zero']}")

OUT = BASE / "outputs" / "stats" / "speaker_grouped_bootstrap_cremad.json"
OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
print(f"\nSaved to {OUT}")

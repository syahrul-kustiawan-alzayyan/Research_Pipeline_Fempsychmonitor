"""Regenerasi RELEASE_CONTENTS.md untuk rilis saat ini.

Jalankan dari D:\\model ser: python build_release_contents.py
"""
from __future__ import annotations
from datetime import date
from pathlib import Path

BASE = Path(r"D:/model ser")
REL = BASE / "research_pipeline"
VERSION = "1.3.0"

STAGES = [
    ("01_preprocessing/", "dataset filtering, seed-7 speaker- and film-disjoint split, split verification"),
    ("02_feature_extraction/", "MFCC-ZCR legacy features, WavLM / HuBERT embeddings"),
    ("03_training/", "legacy CNN-BiLSTM, frozen WavLM-base-plus and HuBERT encoders, three-seed ensemble, gender ablation, canonical-partition training script, checkpoint evaluation script"),
    ("04_evaluation/", "per-dataset and pooled evaluation, bootstrap confidence intervals, cross-gender and text-channel evaluation"),
    ("05_fusion/", "audio-text fusion ablation, calibration, confident-switch rule"),
    ("06_cascade_gate/", "on-device to server cascade, margin routing versus random routing, voice-activity-gate non-speech test and its re-validation with the deployed gate module"),
    ("07_benchmark/", "component latency, WavLM load test, end-to-end timing"),
    ("08_release/", "reproducibility artifacts cited by the manuscript"),
    ("09_app_server/", "deployed FastAPI inference server: voice-activity gate, HTTP 422 behaviour and its tests"),
]

ARTIFACTS = [
    ("08_release/README.md", "artifact guide, partition note and verification snippets"),
    ("08_release/run_to_artifact_map_v1.3.0.csv", "every reported number mapped to its backing file and recompute command"),
    ("08_release/split_manifest_v1.3.0.csv", "canonical partition, one row per utterance (7,760 rows) with partition_id and film_key"),
    ("08_release/split_manifest_v1.3.0_tess_flip.csv", "second TESS direction: OAF speaker held out instead of YAF"),
    ("08_release/leakage_audit_v1.3.0.json", "recomputed key-overlap audit for both partitions"),
    ("08_release/deployed_pooled_ensemble_test_predictions_v1.3.0.csv", "deployed pooled 6-class ensemble on the canonical partition (2,256 rows, accuracy 0.8471)"),
    ("08_release/deployed_pooled_emo4_ensemble_test_predictions_v1.3.0.csv", "deployed pooled 4-emotion ensemble (1,366 rows, accuracy 0.9488)"),
    ("08_release/canonical_ensemble_summary_v1.3.0.json", "per-seed accuracy, 3-seed mean and standard deviation, per-corpus accuracy"),
    ("08_release/single_head_TESS_heldout_YAF_predictions_seed{7,42,123}.csv", "TESS cross-speaker, YAF speaker held out (1,200 rows)"),
    ("08_release/single_head_TESS_heldout_OAF_predictions_seed{7,42,123}.csv", "TESS cross-speaker, OAF speaker held out (1,200 rows)"),
    ("08_release/single_head_CREMA-D_heldout_predictions_seed{7,42,123}.csv", "CREMA-D speaker-disjoint holdout (738 rows)"),
    ("08_release/single_head_RAVDESS_heldout_predictions_seed{7,42,123}.csv", "RAVDESS speaker-disjoint holdout (88 rows)"),
    ("08_release/single_head_E-SERAVD_heldout_predictions_seed{7,42,123}.csv", "E-SERAVD cross-film holdout, film HA3 (206 rows)"),
    ("08_release/single_head_IndoWaveSentiment_heldout_predictions_seed{7,42,123}.csv", "IndoWaveSentiment actor-disjoint holdout (24 rows)"),
    ("08_release/single_head_predictions_index_v1.3.0.json", "schema and per-run index of the shipped prediction files"),
    ("08_release/model_weights_canonical_v1.3.0/", "deployed head weights: three checkpoints plus the feature scaler"),
    ("08_release/partition_cross_contamination_demo_v1.3.0.json", "cross-partition contamination demonstration (warning, not a performance figure)"),
    ("08_release/speaker_bootstrap_v1.0.csv", "speaker-grouped bootstrap comparisons with 95% intervals"),
    ("08_release/threshold_selection_v1.0.csv", "deployed thresholds with the data each was selected on"),
    ("08_release/split_manifest_v1.2.0.csv", "LEGACY archive partition (different keys), kept for audit only"),
    ("08_release/leakage_audit_v1.2.0.json", "LEGACY archive partition audit, kept for audit only"),
    ("08_release/deployed_pooled_ensemble_test_predictions.csv", "LEGACY archive partition ensemble (2,231 rows, 0.7517), kept for audit only"),
    ("09_app_server/vad_gate.py", "the voice-activity gate rule and thresholds"),
    ("09_app_server/server_ssl.py", "deployed inference server applying the gate before inference and transcription"),
    ("09_app_server/test_server_gate_http.py", "HTTP-level test of the 422 rejection behaviour"),
    ("09_app_server/server_gate_http_test.json", "result of that test (8 cases, 0 failures)"),
    ("09_app_server/vad_gate_server_validation.json", "75-signal battery re-run with the deployed gate module (0 decision differences)"),
]

SKIP_DIRS = {".git", "__pycache__"}
SKIP_FILES = {"RELEASE_CONTENTS.md"}


def size_of(p: Path):
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return p.stat().st_size


def main():
    out = []
    out.append(f"# Release contents - v{VERSION}\n")
    out.append("This file lists exactly what is included in the versioned release, so a reviewer can locate\n"
               "each artifact referenced in the manuscript without guessing a path.\n")
    out.append(f"Generated {date.today().isoformat()} from the working tree.\n")
    out.append("## Pipeline stages\n")
    out.append("| Path | Stage |")
    out.append("|---|---|")
    for p, s in STAGES:
        out.append(f"| `{p}` | {s} |")
    out.append("")
    out.append("## Reproducibility artifacts\n")
    out.append("| File | Purpose |")
    out.append("|---|---|")
    for f, s in ARTIFACTS:
        out.append(f"| `{f}` | {s} |")
    out.append("")
    out.append("## Full file inventory\n")
    out.append("| Path | Bytes |")
    out.append("|---|---|")
    files = []
    for p in sorted(REL.rglob("*")):
        rel = p.relative_to(REL)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.is_dir():
            continue
        if rel.as_posix() in SKIP_FILES:
            continue
        files.append(rel.as_posix())
    for f in sorted(files):
        out.append(f"| `{f}` | {size_of(REL / f):,} |")
    out.append("")
    dest = REL / "RELEASE_CONTENTS.md"
    dest.write_text("\n".join(out), encoding="utf-8")
    print("tulis:", dest, dest.stat().st_size, "bytes;", len(files), "file")


if __name__ == "__main__":
    main()

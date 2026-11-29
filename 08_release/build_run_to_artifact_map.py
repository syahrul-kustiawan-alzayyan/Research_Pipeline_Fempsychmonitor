"""Bangun tabel pemetaan angka naskah -> artefak deposit (run -> artifact map).

Membaca artefak yang sudah dibangun lalu menulis `run_to_artifact_map_v1.3.0.csv`
supaya setiap angka yang dilaporkan dalam naskah dapat dilacak ke berkas deposit
dan ke perintah hitung ulang yang deterministik.

Jalankan dari D:\\model ser: python build_run_to_artifact_map.py
"""
from __future__ import annotations
import csv, json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(r"D:/model ser")
REL = BASE / "research_pipeline" / "08_release"
PY = "python 08_release/"

rows = []


def add(loc, value, artifact, cmd, note):
    rows.append({"manuscript_location": loc, "reported_value": value,
                 "artifact": artifact, "recompute_command": cmd, "note": note})


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---- ensemble kanonik ----
ens = jload(REL / "canonical_ensemble_summary_v1.3.0.json")
e = ens["ensembles"].get("canonical_pooled_6class")
if e:
    add("Abstrak; Tabel 5 (baris pooled 6-kelas, partisi kanonik)",
        f"{e['accuracy']:.4f} (n={e['n_test']})",
        "08_release/deployed_pooled_ensemble_test_predictions_v1.3.0.csv",
        PY + "python -c \"import csv;r=list(csv.DictReader(open('08_release/deployed_pooled_ensemble_test_predictions_v1.3.0.csv')));print(sum(int(x['correct']) for x in r)/len(r))\"",
        "Ensemble 3-seed (7/42/123) rata-rata softmax pada partisi kanonik v1.3.0")
    for ds, v in e["per_corpus"].items():
        add(f"Tabel 5 (per-korpus, {ds})", f"{v['accuracy']:.4f} (n={v['n']})",
            "08_release/deployed_pooled_ensemble_test_predictions_v1.3.0.csv",
            PY + "python -c \"import csv,collections;r=list(csv.DictReader(open('08_release/deployed_pooled_ensemble_test_predictions_v1.3.0.csv')));print(collections.Counter(x['dataset'] for x in r))\"",
            "Akurasi per korpus dari ensemble kanonik")
e4 = ens["ensembles"].get("canonical_pooled_emo4_noE-SERAVD")
if e4:
    add("Tabel 5 (baris pooled 4-emosi tanpa E-SERAVD, partisi kanonik)",
        f"{e4['accuracy']:.4f} (n={e4['n_test']})",
        "08_release/deployed_pooled_emo4_ensemble_test_predictions_v1.3.0.csv",
        PY + "python -c \"import csv;r=list(csv.DictReader(open('08_release/deployed_pooled_emo4_ensemble_test_predictions_v1.3.0.csv')));print(sum(int(x['correct']) for x in r)/len(r))\"",
        "Ensemble 3-seed, 4 kelas (happy/sad/angry/neutral), tanpa E-SERAVD")
for run, blk in ens["per_seed"].items():
    add(f"Tabel 5 (3-seed mean, {run})",
        f"{blk['mean_accuracy']:.4f} (sd {blk['sd_accuracy']:.4f})",
        "08_release/canonical_ensemble_summary_v1.3.0.json",
        "cat 08_release/canonical_ensemble_summary_v1.3.0.json",
        "Rata-rata dan sd dari metrics_seed{7,42,123}.json")

# ---- head tunggal ----
idx = jload(REL / "single_head_predictions_index_v1.3.0.json")
for run, blk in idx["runs"].items():
    for sd, s in blk["seeds"].items():
        add(f"{blk['description']} (seed {sd})", f"{s['accuracy']:.4f} (n={blk['n_test']})",
            "08_release/" + s["file"],
            PY + f"python -c \"import csv;r=list(csv.DictReader(open('08_release/{s['file']}')));print(sum(int(x['correct']) for x in r)/len(r))\"",
            run)

# ---- partisi & kebocoran ----
aud = jload(REL / "leakage_audit_v1.3.0.json")
cp = aud["canonical_partition"]
add("Tabel 1 / Tabel 5 (partisi kanonik)", "7.760 utterance (4.540 / 964 / 2.256)",
    "08_release/split_manifest_v1.3.0.csv",
    PY + "python -c \"import csv,collections;r=list(csv.DictReader(open('08_release/split_manifest_v1.3.0.csv')));print(collections.Counter(x['split'] for x in r))\"",
    "Partisi kanonik v1.3.0 (identik dengan release_v1.0)")
add("Audit kebocoran", "0 kunci uji pada train/val",
    "08_release/leakage_audit_v1.3.0.json",
    PY + "python -c \"import json;a=json.load(open('08_release/leakage_audit_v1.3.0.json'));print(a['canonical_partition']['test_key_leakage'])\"",
    "Audit ulang untuk kedua partisi (kanonik dan arah TESS kedua)")
add("Arah TESS kedua (OAF ditahan)", "1.200 test / 1.020 train / 180 val",
    "08_release/split_manifest_v1.3.0_tess_flip.csv",
    PY + "python -c \"import csv,collections;r=list(csv.DictReader(open('08_release/split_manifest_v1.3.0_tess_flip.csv')));print(collections.Counter((x['dataset'],x['split']) for x in r if x['dataset']=='TESS'))\"",
    "Partisi kedua; kunci korpus lain tidak berubah")

# ---- gate VAD ----
vad = jload(REL.parent / "06_cascade_gate" / "vad_gate_server_validation.json")
s = vad["summary"]
add("Bagian 3.6 (battery gerbang VAD)",
    f"{s['non_speech_detected_as_speech']}/{s['n_non_speech']} non-suara diterima; "
    f"{s['real_speech_detected_as_speech']}/{s['n_real_speech']} nyata diterima",
    "06_cascade_gate/vad_results.json dan 09_app_server/vad_gate_server_validation.json",
    "python 06_cascade_gate/test_vad_gate_server.py",
    "Modul gate yang sama dengan yang diimpor server; selisih keputusan terhadap battery lama = 0")
http = jload(REL.parent / "09_app_server" / "server_gate_http_test.json")
add("Bagian 3.6 / Fig. 3 (HTTP 422 di server)",
    f"{http['summary']['n_cases']} kasus, {http['summary']['n_failed']} gagal",
    "09_app_server/server_gate_http_test.json",
    "python 09_app_server/test_server_gate_http.py",
    "Kode galat machine-readable: no_speech_detected")

# ---- arah TESS kedua ---------------------------------------------------
flip_sum = REL / "canonical_ensemble_summary_tess_flip_v1.3.0.json"
if flip_sum.exists():
    fs = jload(flip_sum)
    add("Tabel 5 (arah TESS kedua, resep pooled, OAF ditahan)",
        f"{fs['accuracy']:.4f} (n={fs['n_test']}); TESS {fs['per_corpus']['TESS']['accuracy']:.4f}",
        "08_release/" + fs['file'],
        PY + "python -c \"import csv;r=list(csv.DictReader(open('08_release/" + fs['file'] + "')));print(sum(int(x['correct']) for x in r)/len(r))\"",
        "Pooled 6-kelas yang dilatih pada partisi dengan arah TESS dibalik")
    add("Tabel 5 (arah TESS, head dataset-tunggal)",
        "0,9400 (YAF ditahan) vs 0,7642 (OAF ditahan); selisih arah 0,1758",
        "08_release/single_head_TESS_heldout_YAF_predictions_seed*.csv dan "
        "08_release/single_head_TESS_heldout_OAF_predictions_seed*.csv",
        PY + "python -c \"import csv;r=list(csv.DictReader(open('08_release/single_head_TESS_heldout_OAF_predictions_seed7.csv')));print(sum(int(x['correct']) for x in r)/len(r))\"",
        "Estimator sama untuk kedua arah: ensemble 3-seed head TESS, LOSO penuh")

# ---- bobot model ----
wdir = REL / "model_weights_canonical_v1.3.0"
if wdir.exists():
    add("Bobot model yang dideploy", "3 checkpoint + scaler (hid 256, layer-init mid)",
        "08_release/model_weights_canonical_v1.3.0/",
        "python 03_training/train_ssl_canonical.py --pooled --hid 256 --layer-init mid --seeds 7 42 123",
        "Bobot yang dipakai server (ser_server/models/ssl/) dan di Arsip v1.3.0")

# ---- ambang & bootstrap ----
for f, loc, note in [
    ("threshold_selection_v1.0.csv", "Ambang confident-switch & suhu kanal teks",
     "Setiap ambang dideploy beserta data pemilihan dan penanda selected_before_final_testing"),
    ("speaker_bootstrap_v1.0.csv", "Perbandingan bootstrap per pembicara",
     "95% interval dan unit resampling"),
    ("deployed_pooled_ensemble_test_predictions.csv", "Partisi arsip (angka 'legacy')",
     "Partisi v1.2.0 yang dipakai angka legacy 0.7517; dipertahankan untuk jejak audit"),
    ("split_manifest_v1.2.0.csv", "Partisi arsip (angka 'legacy')",
     "Partisi berbeda dari kanonik; dipakai hanya untuk perbandingan legacy"),
    ("leakage_audit_v1.2.0.json", "Audit kebocoran partisi arsip",
     "Audit versi v1.2.0, dipertahankan untuk jejak audit"),
]:
    if (REL / f).exists():
        add(loc, "-", "08_release/" + f, f"cat 08_release/{f}", note)

out = REL / "run_to_artifact_map_v1.3.0.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["manuscript_location", "reported_value", "artifact",
                                       "recompute_command", "note"])
    w.writeheader()
    w.writerows(rows)
print("baris peta:", len(rows), "->", out)
print("dibuat:", datetime.now(timezone.utc).isoformat())

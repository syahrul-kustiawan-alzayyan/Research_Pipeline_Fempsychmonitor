# -*- coding: utf-8 -*-
"""Validasi ulang gerbang VAD sisi server memakai modul yang benar-benar
dipakai `ser_server/server_ssl.py` (modul `vad_gate.py`).

Tujuan: memastikan aturan yang ditegakkan di server adalah aturan yang sama
dengan battery 75 sinyal (`vad_results.json`), sehingga klaim "klip tanpa suara
ditolak dengan HTTP 422" dapat direproduksi dari deposit.

Jalankan dari D:\\model ser:
    python test_vad_gate_server.py

Keluar: 06_cascade_gate/vad_gate_server_validation.json
"""
from __future__ import annotations
import json, math, sys, wave
from pathlib import Path

import numpy as np

BASE = Path(r"D:/model ser")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vad_gate import VAD_PARAMS, evaluate_gate  # noqa: E402

SR = 16000
DURATION_S = 3.0
N_SAMPLES = int(SR * DURATION_S)

DATASET_ROOTS = {
    "TESS": BASE / "Dataset" / "Tess",
    "CREMA-D": BASE / "Dataset" / "Crema",
    "RAVDESS": BASE / "Dataset" / "Ravdess",
}


# ---------- sinyal sintetis (identik dengan vad_nonspeech_test.py) ----------
def make_silence(n=N_SAMPLES):
    return np.zeros(n, dtype=np.float32)


def make_tone(freq=440.0, n=N_SAMPLES):
    t = np.arange(n) / SR
    return np.sin(2 * math.pi * freq * t).astype(np.float32)


def make_noise(n=N_SAMPLES, seed=0):
    rng = np.random.RandomState(seed)
    return rng.normal(0, 0.5, n).astype(np.float32)


def scale_signal(x, rms_db):
    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    target = 10 ** (rms_db / 20)
    return (x * (target / rms)).astype(np.float32)


def load_wav(path):
    with wave.open(str(path), "rb") as w:
        n_ch, sw, sr = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        data = np.frombuffer(raw, dtype=np.float32)
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    if sr != SR:
        ratio = sr / SR
        idx = np.arange(0, len(data), ratio)
        idx = idx[idx < len(data)]
        data = np.interp(idx, np.arange(len(data)), data).astype(np.float32)
    return data


def window3s(x):
    """Potong/padding ke jendela 3.0 s (protokol battery)."""
    if len(x) >= N_SAMPLES:
        return x[:N_SAMPLES]
    return np.pad(x, (0, N_SAMPLES - len(x)))


def rms_db(x):
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12))


def main():
    ref_path = HERE / "vad_results.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_decision = {t["name"]: bool(t.get("vad", {}).get("is_speech", False)) for t in ref["tests"]}

    tests = []

    def add(name, category, x, source=None, padded=True):
        xx = window3s(x) if padded else x
        det = evaluate_gate(xx)
        tests.append({
            "name": name, "category": category, "source_file": source,
            "file_valid": bool(len(xx) > 0 and np.isfinite(xx).all()),
            "vad": det,
            "rms_db": rms_db(xx),
            "reference_is_speech": ref_decision.get(name),
            "decision_matches_reference": (det["is_speech"] == ref_decision[name]) if name in ref_decision else None,
        })

    for db in [-60, -50, -40, -30, -20]:
        add(f"silence_{db}dBFS", "silence", make_silence())
        add(f"tone_440Hz_{db}dBFS", "tone", scale_signal(make_tone(440.0), db))
        add(f"noise_{db}dBFS", "noise", scale_signal(make_noise(), db))

    for ds, root in DATASET_ROOTS.items():
        files = sorted(root.rglob("*.wav"))[:20]
        for f in files:
            try:
                x = load_wav(f)
            except Exception as e:
                tests.append({"name": f"{ds}_load_error_{Path(f).name}", "category": "error",
                              "source_file": str(f), "error": str(e)})
                continue
            add(f"{ds}_real_{Path(f).name}", "speech_real", x, source=str(f))

    speech = [t for t in tests if t["category"] == "speech_real"]
    nonspeech = [t for t in tests if t["category"] in ("silence", "tone", "noise")]
    matched = [t for t in tests if t.get("decision_matches_reference") is not None]
    mismatched = [t for t in matched if not t["decision_matches_reference"]]

    summary = {
        "n_real_speech": len(speech),
        "n_non_speech": len(nonspeech),
        "real_speech_detected_as_speech": sum(1 for t in speech if t["vad"]["is_speech"]),
        "non_speech_detected_as_speech": sum(1 for t in nonspeech if t["vad"]["is_speech"]),
        "file_valid_all": all(t.get("file_valid", False) for t in tests),
        "n_compared_with_reference": len(matched),
        "n_decision_mismatch_vs_reference": len(mismatched),
        "reference_summary": ref.get("summary"),
    }

    out = {
        "config": {"sr": SR, "duration_s": DURATION_S, "module": "vad_gate.evaluate_gate"},
        "vad_params": VAD_PARAMS,
        "summary": summary,
        "mismatches": [{"name": t["name"], "server": t["vad"]["is_speech"],
                        "reference": t.get("reference_is_speech")} for t in mismatched],
        "tests": tests,
    }
    (HERE / "vad_gate_server_validation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    print("=== Validasi gerbang VAD sisi server ===")
    print(f" sinyal non-suara          : {summary['n_non_speech']}")
    print(f" non-suara diterima (salah): {summary['non_speech_detected_as_speech']}")
    print(f" ucapan nyata              : {summary['n_real_speech']}")
    print(f" nyata diterima            : {summary['real_speech_detected_as_speech']}")
    print(f" dibandingkan battery lama : {summary['n_compared_with_reference']}")
    print(f" keputusan berbeda         : {summary['n_decision_mismatch_vs_reference']}")
    for m in out["mismatches"]:
        print("   MISMATCH", m)
    ok = (summary["non_speech_detected_as_speech"] == 0
          and summary["n_decision_mismatch_vs_reference"] == 0)
    print("STATUS:", "OK - server gate identik dengan battery" if ok else "PERHATIAN")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

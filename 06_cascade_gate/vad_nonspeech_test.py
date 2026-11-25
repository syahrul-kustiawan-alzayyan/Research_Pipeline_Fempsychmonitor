"""
R1.10 — VAD / non-speech behaviour test on REAL audio.
Tests: silence, pure tone, noise, real speech at various levels.
Separates file-validity check (11/11) from non-speech rejection.
Output: outputs/vad_nonspeech/vad_results.json
"""
from __future__ import annotations
import json, wave, math, random
from pathlib import Path
import numpy as np

BASE = Path(r"D:/model ser")
OUT = BASE / "outputs" / "vad_nonspeech"
OUT.mkdir(parents=True, exist_ok=True)

SR = 16000  # 16 kHz mono, as in the paper
DURATION_S = 3.0
N_SAMPLES = int(SR * DURATION_S)

# ---------- synthetic test signals ----------
def make_silence(n=N_SAMPLES):
    return np.zeros(n, dtype=np.float32)

def make_tone(freq=440.0, n=N_SAMPLES):
    t = np.arange(n) / SR
    return np.sin(2 * math.pi * freq * t).astype(np.float32)

def make_noise(n=N_SAMPLES, seed=0):
    rng = np.random.RandomState(seed)
    return rng.normal(0, 0.5, n).astype(np.float32)

def scale_signal(x, rms_db):
    """Scale signal to target RMS in dB."""
    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    target_rms = 10 ** (rms_db / 20)
    return (x * (target_rms / rms)).astype(np.float32)

# ---------- VAD rule: energy + SNR threshold ----------
def vad_energy_snr(x, frame_ms=20, energy_thr_db=-45, snr_thr_db=10):
    """
    Simple energy-based VAD.
    Returns (is_speech, details).
    energy_thr_db: dBFS threshold; snr_thr_db: signal vs noise floor ratio.
    """
    n = len(x)
    frame_len = int(SR * frame_ms / 1000)
    n_frames = max(1, n // frame_len)
    energy_db = []
    for i in range(n_frames):
        fr = x[i * frame_len:(i + 1) * frame_len]
        rms = np.sqrt(np.mean(fr ** 2)) + 1e-12
        energy_db.append(20 * np.log10(rms))
    energy_db = np.array(energy_db)
    noise_floor = np.percentile(energy_db, 10)  # estimated noise floor
    max_energy = np.max(energy_db)
    snr = max_energy - noise_floor
    speech_frames = np.sum(energy_db > energy_thr_db)
    speech_ratio = speech_frames / n_frames
    is_speech = (speech_ratio > 0.3) and (snr > snr_thr_db)
    return {
        "is_speech": bool(is_speech),
        "speech_ratio": float(speech_ratio),
        "max_energy_db": float(max_energy),
        "noise_floor_db": float(noise_floor),
        "snr_db": float(snr),
        "n_frames": int(n_frames),
    }

# ---------- load real audio ----------
def load_wav(path):
    with wave.open(str(path), "rb") as w:
        n_ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        n_frames = w.getnframes()
        raw = w.readframes(n_frames)
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        data = np.frombuffer(raw, dtype=np.float32)
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    # resample to 16k if needed (simple linear)
    if sr != SR:
        ratio = sr / SR
        idx = np.arange(0, len(data), ratio)
        idx = idx[idx < len(data)]
        data = np.interp(idx, np.arange(len(data)), data).astype(np.float32)
    return data, SR

# ---------- collect test files ----------
dataset_roots = {
    "TESS": BASE / "Dataset" / "Tess",
    "CREMA-D": BASE / "Dataset" / "Crema",
    "RAVDESS": BASE / "Dataset" / "Ravdess",
}

real_files = {}
for ds, root in dataset_roots.items():
    files = list(root.rglob("*.wav"))[:20]  # cap per dataset
    real_files[ds] = [str(f) for f in files]

# ---------- run tests ----------
results = {"config": {"sr": SR, "duration_s": DURATION_S}, "tests": []}

def add_test(name, category, signal, source_file=None):
    x = signal.astype(np.float32)
    # file validity: non-empty, mono, 16k, readable
    valid = len(x) > 0 and np.isfinite(x).all()
    vad = vad_energy_snr(x)
    results["tests"].append({
        "name": name,
        "category": category,  # silence | tone | noise | speech_real
        "source_file": source_file,
        "file_valid": bool(valid),
        "vad": vad,
        "rms_db": float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)),
        "max_abs": float(np.max(np.abs(x))),
    })

# Synthetic non-speech at various levels
for db in [-60, -50, -40, -30, -20]:
    add_test(f"silence_{db}dBFS", "silence", make_silence())
    add_test(f"tone_440Hz_{db}dBFS", "tone", scale_signal(make_tone(440.0), db))
    add_test(f"noise_{db}dBFS", "noise", scale_signal(make_noise(), db))

# Real speech files
for ds, files in real_files.items():
    for f in files:
        try:
            x, _ = load_wav(f)
            add_test(f"{ds}_real_{Path(f).name}", "speech_real", x[:N_SAMPLES] if len(x) >= N_SAMPLES else np.pad(x, (0, N_SAMPLES - len(x))), source_file=f)
        except Exception as e:
            results["tests"].append({
                "name": f"{ds}_load_error_{Path(f).name}",
                "category": "error",
                "source_file": f,
                "error": str(e),
            })

# Summary
speech_tests = [t for t in results["tests"] if t["category"] == "speech_real"]
non_speech_tests = [t for t in results["tests"] if t["category"] in ("silence", "tone", "noise")]

results["summary"] = {
    "n_real_speech": len(speech_tests),
    "n_non_speech": len(non_speech_tests),
    "real_speech_detected_as_speech": sum(1 for t in speech_tests if t.get("vad", {}).get("is_speech", False)),
    "non_speech_detected_as_speech": sum(1 for t in non_speech_tests if t.get("vad", {}).get("is_speech", False)),
    "file_valid_all": all(t.get("file_valid", False) for t in results["tests"]),
}

# Save
out_path = OUT / "vad_results.json"
out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

# Print summary
print("=== R1.10 VAD / Non-Speech Test Summary ===")
print(f"Real speech files tested: {results['summary']['n_real_speech']}")
print(f"Non-speech signals tested: {results['summary']['n_non_speech']}")
print(f"Real speech detected as speech: {results['summary']['real_speech_detected_as_speech']}")
print(f"Non-speech detected as speech: {results['summary']['non_speech_detected_as_speech']}")
print(f"All files valid: {results['summary']['file_valid_all']}")
print(f"\nSaved to: {out_path}")

# Detail: non-speech that leaked as speech
print("\n--- Non-speech signals incorrectly classified as speech ---")
for t in non_speech_tests:
    if t.get("vad", {}).get("is_speech", False):
        print(f"  {t['name']}: SNR={t['vad']['snr_db']:.1f} dB, speech_ratio={t['vad']['speech_ratio']:.2f}, RMS={t['rms_db']:.1f} dBFS")

print("\n--- Real speech signals NOT detected as speech ---")
for t in speech_tests:
    if not t.get("vad", {}).get("is_speech", False):
        print(f"  {t['name']}: SNR={t['vad']['snr_db']:.1f} dB, speech_ratio={t['vad']['speech_ratio']:.2f}, RMS={t['rms_db']:.1f} dBFS")

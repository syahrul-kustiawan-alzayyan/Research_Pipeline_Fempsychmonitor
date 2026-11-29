# -*- coding: utf-8 -*-
"""Gerbang voice-activity sisi server (fail-closed).

Aturan ini PERSIS sama dengan battery validasi `vad_nonspeech_test.py`
(06_cascade_gate/vad_nonspeech_test.py, output `vad_results.json`):

  * frame 20 ms, jendela analisis 3.0 s pada stream mono 16 kHz
  * frame dianggap AKTIF bila RMS frame > -45 dBFS
  * noise floor  = persentil-10 energi frame
  * peak-to-floor = max(energi frame) - noise floor
  * klip DITERIMA bila (rasio frame aktif > 30%) DAN (peak-to-floor > 10 dB)

Perbedaan satu-satunya terhadap skrip battery: untuk klip yang lebih pendek
dari 3.0 s, jendela TIDAK diisi nol (rasio dihitung atas frame yang benar-benar
diterima). Klip >= 3.0 s identik dengan battery.

Kontrak:
  * file tidak terbaca / kosong  -> HTTP 400 (validitas berkas)
  * tidak ada suara              -> HTTP 422 + kode galat machine-readable
  * ada suara                    -> lanjut ke inferensi

Fail-closed: bila audio tidak dapat dinilai, klip DITOLAK (bukan diteruskan).
"""
from __future__ import annotations

import numpy as np

SR = 16000
FRAME_MS = 20
WINDOW_S = 3.0
ENERGY_THR_DB = -45.0
SNR_THR_DB = 10.0
SPEECH_RATIO_MIN = 0.30

#: kode galat machine-readable untuk respons 422
ERROR_CODE = "no_speech_detected"

#: parameter gate yang dipublikasikan di /health agar klien & server tidak melenceng
VAD_PARAMS = {
    "rule": "frame_energy_snr",
    "sample_rate": SR,
    "frame_ms": FRAME_MS,
    "window_s": WINDOW_S,
    "energy_threshold_dbfs": ENERGY_THR_DB,
    "snr_threshold_db": SNR_THR_DB,
    "speech_ratio_min": SPEECH_RATIO_MIN,
    "noise_floor_percentile": 10,
    "error_code": ERROR_CODE,
}


def evaluate_gate(wav16: np.ndarray) -> dict:
    """Nilai klip mono 16 kHz terhadap aturan gerbang.

    Mengembalikan dict berisi `is_speech` dan metrik turunan. Tidak melempar
    galat; pemanggil yang memutuskan status HTTP.
    """
    x = np.asarray(wav16, dtype=np.float32).reshape(-1)
    n_max = int(SR * WINDOW_S)
    x = x[:n_max]
    frame_len = int(SR * FRAME_MS / 1000)
    n_frames = max(1, x.size // frame_len)

    energy_db = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        fr = x[i * frame_len:(i + 1) * frame_len]
        if fr.size == 0:
            energy_db[i] = -240.0
            continue
        rms = float(np.sqrt(np.mean(fr.astype(np.float64) ** 2))) + 1e-12
        energy_db[i] = 20.0 * np.log10(rms)

    noise_floor = float(np.percentile(energy_db, 10))
    peak = float(np.max(energy_db))
    snr = peak - noise_floor
    speech_ratio = float(np.sum(energy_db > ENERGY_THR_DB) / n_frames)
    is_speech = bool(speech_ratio > SPEECH_RATIO_MIN and snr > SNR_THR_DB)

    return {
        "is_speech": is_speech,
        "speech_ratio": speech_ratio,
        "max_energy_db": peak,
        "noise_floor_db": noise_floor,
        "snr_db": snr,
        "n_frames": int(n_frames),
        "analyzed_s": round(float(x.size) / SR, 3),
    }


def gate_response(details: dict) -> dict:
    """Bentuk payload 422 yang machine-readable."""
    return {
        "error": ERROR_CODE,
        "detail": "clip rejected by voice-activity gate: no speech detected",
        "vad": {
            "speech_ratio": round(details["speech_ratio"], 4),
            "max_energy_db": round(details["max_energy_db"], 2),
            "noise_floor_db": round(details["noise_floor_db"], 2),
            "snr_db": round(details["snr_db"], 2),
            "n_frames": details["n_frames"],
        },
        "params": VAD_PARAMS,
    }

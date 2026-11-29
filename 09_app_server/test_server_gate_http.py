# -*- coding: utf-8 -*-
"""Uji jalur HTTP gerbang VAD pada server inferensi terpasang.

Memverifikasi bahwa `ser_server/server_ssl.py` benar-benar menjawab
HTTP 422 + kode galat machine-readable untuk klip tanpa suara, pada kedua
endpoint yang diklaim dalam naskah (`/predict-ssl` dan `/transcribe`), dan
TIDAK menolak klip berisi bicara.

Encoder WavLM dan Whisper di-stub supaya uji tidak memerlukan unduhan model;
lapisan gerbang, validitas berkas, dan pembentukan respons diuji apa adanya.

Jalankan dari D:\\model ser:
    python test_server_gate_http.py
"""
from __future__ import annotations
import io, json, math, os, sys, types, wave
from pathlib import Path

import numpy as np

SR = 16000
BASE = Path(r"D:/model ser")
SERVER_DIR = Path(__file__).resolve().parent


# ---------- stub encoder (tidak ada unduhan model) ----------
class _DummyFe:
    def __call__(self, *a, **k):
        raise RuntimeError("stub feature extractor: uji gerbang tidak butuh encoder")


class _DummyModel:
    def eval(self):
        return self

    def __call__(self, *a, **k):
        raise RuntimeError("stub encoder: uji gerbang tidak butuh encoder")


def _install_stubs():
    tr = types.ModuleType("transformers")
    tr.AutoFeatureExtractor = types.SimpleNamespace(from_pretrained=lambda *a, **k: _DummyFe())
    tr.AutoModel = types.SimpleNamespace(from_pretrained=lambda *a, **k: _DummyModel())
    sys.modules["transformers"] = tr
    os.environ.setdefault("WHISPER_MODEL", "__no_such_model__")


def wav_bytes(x: np.ndarray, sr: int = SR) -> bytes:
    pcm = np.clip(x, -1.0, 1.0)
    pcm = (pcm * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def silence(sr=SR, secs=3.0):
    return np.zeros(int(sr * secs), dtype=np.float32)


def tone(freq=440.0, sr=SR, secs=3.0, db=-20.0):
    t = np.arange(int(sr * secs)) / sr
    x = np.sin(2 * math.pi * freq * t).astype(np.float32)
    rms = np.sqrt(np.mean(x ** 2))
    return (x * (10 ** (db / 20) / rms)).astype(np.float32)


def load_real_speech():
    for root in [BASE / "Dataset" / "Tess", BASE / "Dataset" / "Crema", BASE / "Dataset" / "Ravdess"]:
        if not root.exists():
            continue
        for f in sorted(root.rglob("*.wav")):
            with wave.open(str(f), "rb") as w:
                n_ch, sw, sr = w.getnchannels(), w.getsampwidth(), w.getframerate()
                raw = w.readframes(w.getnframes())
            if sw == 2:
                x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 1:
                x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
            else:
                continue
            if n_ch > 1:
                x = x.reshape(-1, n_ch).mean(axis=1)
            if sr != SR:
                idx = np.arange(0, len(x), sr / SR)
                idx = idx[idx < len(x)]
                x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
            return f, x[: SR * 3]
    return None, None


def main():
    _install_stubs()
    sys.path.insert(0, str(SERVER_DIR))
    from fastapi.testclient import TestClient
    import server_ssl  # noqa: E402  (memuat aplikasi FastAPI + gate)

    client = TestClient(server_ssl.app, raise_server_exceptions=False)
    results = []

    def check(label, endpoint, payload, expect_status):
        r = client.post(endpoint, files={"file": (f"{label}.wav", payload, "audio/wav")})
        body = {}
        try:
            body = r.json()
        except Exception:
            body = {"_raw": r.text[:200]}
        detail = body.get("detail", body)
        code = detail.get("error") if isinstance(detail, dict) else None
        ok = (r.status_code == expect_status)
        if expect_status == 422:
            ok = ok and (code == server_ssl.VAD_ERROR_CODE)
        results.append({
            "case": label, "endpoint": endpoint, "expected_status": expect_status,
            "status": r.status_code, "error_code": code, "ok": ok,
            "body": detail if isinstance(detail, (dict, list)) else str(detail)[:200],
        })
        print(f"  [{'OK ' if ok else 'GAGAL'}] {label:<28} {endpoint:<14} "
              f"status={r.status_code} (harus {expect_status}) code={code}")
        return ok

    print("=== Uji gerbang VAD pada HTTP ===")
    all_ok = True
    for ep in ("/predict-ssl", "/transcribe"):
        all_ok &= check("hening 0 dBFS", ep, wav_bytes(silence()), 422)
        all_ok &= check("hening -40 dBFS", ep, wav_bytes(silence() * 0.01), 422)
        all_ok &= check("nada 440 Hz -20 dBFS", ep, wav_bytes(tone()), 422)
    f_real, x_real = load_real_speech()
    if x_real is not None:
        #Accepted by the gate -> must NOT be 422 (inference may fail later because the encoder is stubbed)
        r = client.post("/predict-ssl", files={"file": (f"{f_real.name}", wav_bytes(x_real), "audio/wav")})
        ok = r.status_code != 422
        all_ok &= ok
        results.append({"case": f"bicara nyata ({f_real.parent.name})", "endpoint": "/predict-ssl",
                        "expected_status": "bukan 422", "status": r.status_code, "error_code": None,
                        "ok": ok, "body": "gate meloloskan (encoder di-stub)"})
        print(f"  [{'OK ' if ok else 'GAGAL'}] bicara nyata                /predict-ssl    "
              f"status={r.status_code} (harus != 422)")
    else:
        print("  [PERINGATAN] berkas bicara nyata tidak ditemukan")

    h = client.get("/health").json()
    ok_health = "vad" in h and h["vad"].get("error_code") == server_ssl.VAD_ERROR_CODE
    all_ok &= ok_health
    results.append({"case": "/health memublikasikan parameter gate", "endpoint": "/health",
                    "expected_status": 200, "status": 200, "error_code": None,
                    "ok": ok_health, "body": h.get("vad")})
    print(f"  [{'OK ' if ok_health else 'GAGAL'}] /health publikasi parameter gate  -> {h.get('vad')}")

    out = {
        "server": "ser_server/server_ssl.py",
        "vad_module": "ser_server/vad_gate.py",
        "summary": {
            "n_cases": len(results),
            "n_failed": sum(1 for r in results if not r["ok"]),
            "status": "OK" if all_ok else "GAGAL",
        },
        "cases": results,
    }
    dest = SERVER_DIR / "server_gate_http_test.json"
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nSTATUS: {out['summary']['status']}  -> {dest}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

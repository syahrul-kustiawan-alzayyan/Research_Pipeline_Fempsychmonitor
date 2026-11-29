# Application server code (deployed inference path)

This folder carries the part of the Fem-PsychMonitor server that the manuscript
makes a concrete claim about: the **voice-activity gate** that runs on the
server before inference and before transcription.

| File | What it is |
|---|---|
| `server_ssl.py` | The deployed FastAPI inference server (`POST /predict-ssl`, `POST /transcribe`, `GET /health`). |
| `vad_gate.py` | The voice-activity gate itself: the single source of truth for the rule and the thresholds. |
| `test_server_gate_http.py` | HTTP-level test: proves a clip without speech is answered with **HTTP 422** and the machine-readable error code `no_speech_detected` on both endpoints, and that a clip containing speech is not rejected. |
| `server_gate_http_test.json` | Result of that test (8 cases, all passing). |
| `vad_gate_server_validation.json` | Re-run of the 75-signal validation battery using the exact gate module the server imports, compared against the original battery in `06_cascade_gate/vad_results.json`. |

## The rule

20 ms frames on a 16 kHz mono stream, 3.0 s analysis window:

- a frame is **active** when its RMS is above **-45 dBFS**;
- the **noise floor** is the 10th percentile of frame energy;
- the clip is **accepted** when more than **30 %** of frames are active **and** the
  peak-to-floor ratio exceeds **10 dB**;
- otherwise it is **rejected** with HTTP 422 and the error code `no_speech_detected`.

The rule is fail-closed: audio that cannot be evaluated is rejected rather than
passed through. The same parameters are published on `GET /health` under `vad`,
so a client and the server can be checked for drift.

## Validation

`vad_gate_server_validation.json` reproduces the published battery exactly:
15 non-speech signals, 0 accepted; 60 real utterances, 46 accepted, 14 missed;
**0 decision differences** against `06_cascade_gate/vad_results.json`.

## Relation to the client

The Android client applies a **coarser pre-filter** before upload
(RMS >= 0.01, about -40 dBFS, in `lib/services/voice_activity_detector.dart`).
It is a cheap way to avoid uploading obvious silence; the **server rule is the
authoritative one** and is applied to every upload regardless of what the client
decided. The two are deliberately not identical, and the manuscript states this.

## Provenance

Origin: the private application repository `syahrul-kustiawan-alzayyan/fem_psychmonitor`,
folder `ser_server/` (commit `c9ee9d0d58671c5caaae2d98129ea90a352ace4b`).
The gate module and the server wiring were added in this release so that the
deployed behaviour described in the manuscript is reproducible from the deposit.

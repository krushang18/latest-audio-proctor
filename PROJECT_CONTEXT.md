# audioVideo Proctoring System — Project Context

## What this project does
AI/ML proctoring system that detects if the person speaking during an exam matches the enrolled candidate.
- **Primary signal**: Audio (speaker verification — is this the same voice?)
- **Secondary signal**: Video (lip movement — corroborates audio, prevents yawn false positives)
- Detects both normal speech AND whispers
- Minimises false positives — audio must confirm before any alert fires

## Final deployment target
- **Frontend**: Next.js website, runs detection in browser (WebRTC + ONNX Runtime Web)
- **Backend**: FastAPI + PostgreSQL — receives alerts with audio/video proof, stores session data
- **Current repo**: Python prototype that validates the full pipeline before browser port

## How to run
```bash
uv sync                    # install all dependencies
python main.py enroll      # record 15s voice sample (do this once per candidate)
python main.py run         # start live proctoring session (press Q to stop)
python main.py             # auto mode: enroll if missing, then run
```

---

## Project file structure
```
D:\VS Code\audioVideo\
├── pyproject.toml                  # UV dependencies
├── main.py                         # Entry point (enroll / run / auto)
├── models/
│   ├── enrollment.npy              # Saved 256-dim speaker embedding (resemblyzer)
│   └── face_landmarker.task        # MediaPipe model (~3MB, auto-downloaded on first run)
├── sessions/                       # One folder per session
│   └── TIMESTAMP_candidate/
│       ├── full_session.wav        # Complete session audio recording
│       ├── alert_001_unknown_speaker.wav  # Clipped audio per alert
│       └── session_report.json     # Timestamps, similarity scores, confidence
└── src/
    ├── audio/
    │   ├── vad.py                  # Voice Activity Detection (WebRTC + energy/ZCR whisper)
    │   ├── noise_filter.py         # Spectral noise reduction (noisereduce)
    │   └── speaker_verifier.py     # Speaker verification (resemblyzer neural, MFCC fallback)
    ├── video/
    │   └── lip_detector.py         # MediaPipe FaceLandmarker, MAR calc, yawn filter, overlay
    ├── fusion/
    │   └── detector.py             # Main engine: fuses audio+video, runs verification, fires alerts
    └── session/
        └── manager.py              # Session lifecycle, WAV recording, alert file saving, JSON report
```

---

## Tech stack
| Component | Library | Notes |
|---|---|---|
| Speaker verification | `resemblyzer` | GE2E neural encoder, 256-dim embeddings |
| VAD (normal speech) | `webrtcvad-wheels` | Frame-level, aggressiveness=1 |
| VAD (whispers) | Energy + ZCR (custom) | Amplify 20dB then detect |
| Noise reduction | `noisereduce` | First 2s of session = noise profile |
| Lip detection | MediaPipe `FaceLandmarker` | Tasks API (0.10.32+), NOT solutions API |
| Video capture | `opencv-python` | BGR frames from webcam |
| Audio capture | `sounddevice` | 16kHz mono, 30ms chunks |
| Package manager | `uv` | Run `uv sync` after any pyproject.toml change |

---

## Decision matrix (the 3 required cases)
| Voice detected | Similarity | Lips moving | Action |
|---------------|------------|-------------|--------|
| Yes | >= threshold | Yes | OK — enrolled speaking normally |
| Yes | >= threshold | No | FLAG `audio_no_lip_sync` — audio playback suspected |
| Yes | < threshold | Yes or No | FLAG `unknown_speaker` — someone else speaking |
| Yes (whisper) | < threshold | — | FLAG `whisper_unknown` |
| No | — | — | OK — silence |

Overlap (two people speaking simultaneously): blended embedding drops below threshold → flagged as unknown_speaker.
Turn-by-turn: each 1.5s verification window catches each speaker independently.

## Session phases
1. **Noise** (2 s) — stay quiet, captures ambient noise profile
2. **Calibration** (10 s voiced) — enrolled person speaks, system learns live threshold
   - Runs 5-7 verifications, threshold = `mean(scores) - 0.08`, clamped `[0.55, 0.82]`
3. **Monitoring** — actual detection using calibrated threshold

## Key architecture decisions
- **Audio is always primary** — lips never trigger an alert alone
- **First 2 seconds**: ambient noise profile captured — candidate should stay quiet
- **Verification cadence**: accumulate 1.5s voiced audio → verify → 2.5s cooldown
- **Alert cooldown**: same alert type won't repeat within 5s (prevents spam)
- **Yawn filter**: MAR > 0.22 sustained for >1.5s = yawn, ignored
- **Whisper pipeline**: filtered audio amplified 20dB → ZCR + energy thresholds

### Similarity thresholds (resemblyzer cosine similarity)
| Mode | Threshold | Notes |
|---|---|---|
| Normal speech | 0.75 | Below = unknown speaker alert |
| Whisper | 0.65 | Lower because whispers are harder to match |

---

## Alert types
| Alert | Meaning |
|---|---|
| `unknown_speaker` | Voice doesn't match enrolled candidate |
| `whisper_unknown` | Whisper detected, doesn't match enrolled |
| `audio_no_lip_sync` | Enrolled voice verified but lips not moving (possible audio playback) |

---

## Important fixes already applied (history)
1. **MediaPipe 0.10.32 removed `mp.solutions`** entirely — `lip_detector.py` rewritten using Tasks API (`FaceLandmarker` from `mediapipe.tasks.python.vision`)
2. **`BaseOptions` import path**: `mediapipe.tasks.python.core.base_options.BaseOptions` (not `core.BaseOptions`)
3. **`FaceLandmarkerOptions` param**: `min_face_presence_confidence` (not `min_face_presence_score`)
4. **resemblyzer broken**: `webrtcvad` stub needed `pkg_resources` (removed in Python 3.12) — fixed by adding `webrtcvad-wheels` + `setuptools` to pyproject.toml
5. **Unicode crash on Windows**: `→` / `←` in `print()` crashes cp1252 terminal — all replaced with `->` / `<-`
6. **Enrollment dim mismatch**: MFCC backend = 240-dim, resemblyzer = 256-dim — `load_enrollment()` now validates and raises a clear error

---

## Current status
- [x] Full pipeline implemented and running
- [x] resemblyzer working after webrtcvad-wheels fix
- [x] Face mesh + lip overlay rendering correctly
- [ ] **Need to re-enroll** — old `enrollment.npy` was deleted (was MFCC 240-dim, now resemblyzer 256-dim)
- [ ] Need to validate: enroll → play YouTube → confirm `UNKNOWN_SPEAKER` alert fires
- [ ] Tune thresholds after real-world testing

---

## What still needs to be built
1. **FastAPI backend**
   - `POST /enroll` — save voice embedding to PostgreSQL
   - `POST /session/start` and `/session/end`
   - `POST /alert` — receive alert + WAV proof from browser
   - SQLAlchemy models, Alembic migrations

2. **Next.js frontend**
   - WebRTC audio/video capture
   - ONNX Runtime Web — run Silero VAD in browser
   - ONNX export of resemblyzer GE2E model for browser-side speaker verification
   - MediaPipe JS for lip detection
   - Alert queue → send to FastAPI backend

3. **Model export**
   - Export resemblyzer encoder to ONNX for browser deployment

4. **Multiple speaker detection** — detect if >1 speaker present simultaneously

---

## Dependencies (pyproject.toml)
```toml
"resemblyzer>=0.1.1.dev0"
"webrtcvad-wheels>=2.0.14"
"setuptools>=75.0.0"
"noisereduce>=3.0.3"
"librosa>=0.10.2"
"soundfile>=0.12.1"
"sounddevice>=0.5.1"
"mediapipe>=0.10.18"
"opencv-python>=4.10.0.84"
"numpy>=1.26.4"
"scipy>=1.14.1"
"scikit-learn>=1.5.2"
"fastapi>=0.115.6"
"uvicorn[standard]>=0.32.1"
"sqlalchemy>=2.0.36"
"asyncpg>=0.30.0"
"python-multipart>=0.0.18"
"pydantic>=2.10.3"
"alembic>=1.14.0"
```

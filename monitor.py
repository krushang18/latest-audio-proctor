"""
Proctor monitor — v2
- Webcam feed with lip tracking overlay
- Silero VAD for live red-dot indicator and post-session speech extraction
- Session saved to sessions/<timestamp>/
    video.mp4        — annotated webcam feed
    audio_raw.wav    — raw mic audio (full session)
    audio_speech.wav — same length, non-speech replaced with silence
"""

import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyaudio
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from src.video.lip_detector import LipDetector

# ── Audio settings ─────────────────────────────────────────────────────────────
SAMPLE_RATE   = 16_000
CHANNELS      = 1
CHUNK_SAMPLES = 512    # Silero streaming chunk size at 16 kHz (32 ms)
SPEECH_THRESH = 0.5    # Silero probability threshold

# ── Shared state ───────────────────────────────────────────────────────────────
_speech_detected = False
_audio_frames: list[bytes] = []
_lock = threading.Lock()


def audio_thread() -> None:
    global _speech_detected
    model  = load_silero_vad()
    pa     = pyaudio.PyAudio()
    stream = pa.open(
        rate=SAMPLE_RATE,
        channels=CHANNELS,
        format=pyaudio.paInt16,
        input=True,
        frames_per_buffer=CHUNK_SAMPLES,
    )
    while True:
        data   = stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
        pcm    = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        tensor = torch.from_numpy(pcm)
        prob   = model(tensor, SAMPLE_RATE).item()
        is_sp  = prob >= SPEECH_THRESH
        with _lock:
            _speech_detected = is_sp
            _audio_frames.append(data)


def _write_wav(path: Path, data: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(data.astype(np.int16).tobytes())


def save_session(session_dir: Path) -> None:
    with _lock:
        raw_bytes = b"".join(_audio_frames)

    # ── Raw audio ───────────────────────────────────────────────────────────────
    raw_path = session_dir / "audio_raw.wav"
    raw_pcm  = np.frombuffer(raw_bytes, dtype=np.int16)
    _write_wav(raw_path, raw_pcm)
    print(f"  audio_raw    -> {raw_path}")

    # ── Silero VAD on full recording ────────────────────────────────────────────
    print("  Running Silero VAD …")
    model      = load_silero_vad()
    audio_f32  = raw_pcm.astype(np.float32) / 32768.0
    tensor     = torch.from_numpy(audio_f32)
    segments   = get_speech_timestamps(tensor, model, sampling_rate=SAMPLE_RATE,
                                       threshold=0.5, min_silence_duration_ms=300,
                                       min_speech_duration_ms=100)

    # ── Build speech-only audio (same length, silence outside speech) ───────────
    speech_pcm = np.zeros_like(raw_pcm)
    total_speech_s = 0.0
    for seg in segments:
        speech_pcm[seg["start"]: seg["end"]] = raw_pcm[seg["start"]: seg["end"]]
        total_speech_s += (seg["end"] - seg["start"]) / SAMPLE_RATE

    speech_path = session_dir / "audio_speech.wav"
    _write_wav(speech_path, speech_pcm)

    dur_s = len(raw_pcm) / SAMPLE_RATE
    print(f"  audio_speech -> {speech_path}")
    print(f"  {len(segments)} speech segments  |  "
          f"{total_speech_s:.1f}s speech / {dur_s:.1f}s total  "
          f"({total_speech_s/dur_s*100:.0f}%)")


def draw_dot(frame: np.ndarray, active: bool) -> None:
    h, w = frame.shape[:2]
    cx, cy = w - 30, 30
    color = (0, 0, 255) if active else (60, 60, 60)
    cv2.circle(frame, (cx, cy), 14, color, -1)
    cv2.circle(frame, (cx, cy), 14, (255, 255, 255), 1)


def main() -> None:
    # ── Session folder ──────────────────────────────────────────────────────────
    session_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path("sessions") / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    print(f"Session: {session_dir}")

    # ── Webcam ──────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_path   = session_dir / "video.mp4"
    video_writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    # ── Start threads ───────────────────────────────────────────────────────────
    lip = LipDetector()
    threading.Thread(target=audio_thread, daemon=True).start()

    start = time.monotonic()
    print("Running — press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ts    = time.monotonic() - start
        state = lip.process_frame(frame, ts)
        lip.draw_overlay(frame, state)

        with _lock:
            active = _speech_detected

        draw_dot(frame, active)
        video_writer.write(frame)

        cv2.imshow("Proctor Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ── Teardown & save ─────────────────────────────────────────────────────────
    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()
    lip.release()

    print(f"\nSaving session {session_id} …")
    print(f"  video        -> {video_path}")
    save_session(session_dir)
    print("Done.")


if __name__ == "__main__":
    main()

"""
Proctor monitor — v2
- Webcam feed with lip tracking overlay
- Silero VAD for live red-dot indicator and post-session speech extraction
- Speaker audio detection: flags when speech is active but lips are not moving
- Session saved to sessions/<timestamp>/
    video.mp4             — annotated webcam feed
    audio_raw.wav         — raw mic audio (full session)
    audio_speech.wav      — same length, non-speech replaced with silence
    speaker_events.json   — timestamped log of detected speaker-audio events
"""

import json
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

# ── Speaker-audio detection ────────────────────────────────────────────────────
# Flag when speech is active but lips haven't moved for this many seconds.
SPEAKER_HOLD_S = 1.5

# ── Shared state ───────────────────────────────────────────────────────────────
_speech_detected = False
_audio_frames: list[bytes] = []
_lock = threading.Lock()


# ──────────────────────────────────────────────────────────────────────────────
# Speaker audio detector
# ──────────────────────────────────────────────────────────────────────────────

class SpeakerAudioDetector:
    """
    Flags audio coming from a speaker rather than a live human.

    Logic: Silero says speech is active, but the candidate's lips are not
    moving (and their face is visible). If this persists for >= SPEAKER_HOLD_S
    seconds we consider it speaker-playback audio and fire a flag.

    The flag stays active until speech stops or lips start moving again.
    """

    def __init__(self, hold_s: float = SPEAKER_HOLD_S) -> None:
        self._hold_s          = hold_s
        self._no_lips_since:  float | None = None   # ts when desync started
        self._flagged:        bool          = False
        self.events:          list[dict]    = []     # logged for session save

    def update(self, speech_active: bool, lip_speaking: bool,
               face_detected: bool, ts: float) -> bool:
        """
        Returns True if speaker-audio is currently flagged.

        speech_active  – Silero VAD result this frame
        lip_speaking   – LipState.is_speaking (open + dynamic + not yawning)
        face_detected  – LipState.face_detected
        ts             – seconds since session start
        """
        desync = speech_active and face_detected and not lip_speaking

        if desync:
            if self._no_lips_since is None:
                self._no_lips_since = ts
            elif not self._flagged and (ts - self._no_lips_since) >= self._hold_s:
                self._flagged = True
                event = {
                    "timestamp_s":   round(ts, 2),
                    "timestamp_hms": _fmt_ts(ts),
                    "message":       "Speaker audio detected — speech active, lips not moving",
                }
                self.events.append(event)
                print(f"[SPEAKER AUDIO] {event['timestamp_hms']}  "
                      f"speech without lip movement >= {self._hold_s}s")
        else:
            # Reset as soon as desync clears (lips move or speech stops)
            self._no_lips_since = None
            self._flagged       = False

        return self._flagged


def _fmt_ts(ts: float) -> str:
    minutes = int(ts) // 60
    seconds = ts % 60
    return f"{minutes:02d}:{seconds:05.2f}"


# ──────────────────────────────────────────────────────────────────────────────
# Audio capture thread
# ──────────────────────────────────────────────────────────────────────────────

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


# ──────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────────────────

def draw_dot(frame: np.ndarray, active: bool) -> None:
    h, w = frame.shape[:2]
    cx, cy = w - 30, 30
    color = (0, 0, 255) if active else (60, 60, 60)
    cv2.circle(frame, (cx, cy), 14, color, -1)
    cv2.circle(frame, (cx, cy), 14, (255, 255, 255), 1)


def draw_speaker_alert(frame: np.ndarray, flagged: bool) -> None:
    """Overlay a prominent warning banner when speaker audio is detected."""
    if not flagged:
        return
    h, w = frame.shape[:2]

    # Semi-transparent red banner at the bottom
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 50), (w, h), (0, 0, 180), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(
        frame,
        "!! SPEAKER AUDIO DETECTED !!",
        (10, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Session save
# ──────────────────────────────────────────────────────────────────────────────

def _write_wav(path: Path, data: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(data.astype(np.int16).tobytes())


def save_session(session_dir: Path, speaker_detector: SpeakerAudioDetector) -> None:
    with _lock:
        raw_bytes = b"".join(_audio_frames)

    # ── Raw audio ───────────────────────────────────────────────────────────────
    raw_path = session_dir / "audio_raw.wav"
    raw_pcm  = np.frombuffer(raw_bytes, dtype=np.int16)
    _write_wav(raw_path, raw_pcm)
    print(f"  audio_raw        -> {raw_path}")

    # ── Silero VAD on full recording ────────────────────────────────────────────
    print("  Running Silero VAD ...")
    model      = load_silero_vad()
    audio_f32  = raw_pcm.astype(np.float32) / 32768.0
    tensor     = torch.from_numpy(audio_f32)
    segments   = get_speech_timestamps(tensor, model, sampling_rate=SAMPLE_RATE,
                                       threshold=0.5, min_silence_duration_ms=300,
                                       min_speech_duration_ms=100)

    # ── Build speech-only audio (same length, silence outside speech) ───────────
    speech_pcm     = np.zeros_like(raw_pcm)
    total_speech_s = 0.0
    for seg in segments:
        speech_pcm[seg["start"]: seg["end"]] = raw_pcm[seg["start"]: seg["end"]]
        total_speech_s += (seg["end"] - seg["start"]) / SAMPLE_RATE

    speech_path = session_dir / "audio_speech.wav"
    _write_wav(speech_path, speech_pcm)

    dur_s = len(raw_pcm) / SAMPLE_RATE
    print(f"  audio_speech     -> {speech_path}")
    print(f"  {len(segments)} speech segments  |  "
          f"{total_speech_s:.1f}s speech / {dur_s:.1f}s total  "
          f"({total_speech_s / dur_s * 100:.0f}%)")

    # ── Speaker audio events JSON ───────────────────────────────────────────────
    events_path = session_dir / "speaker_events.json"
    report = {
        "total_speaker_events": len(speaker_detector.events),
        "events":               speaker_detector.events,
    }
    events_path.write_text(json.dumps(report, indent=2))
    print(f"  speaker_events   -> {events_path}  "
          f"({len(speaker_detector.events)} event(s))")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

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
    lip              = LipDetector()
    speaker_detector = SpeakerAudioDetector()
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

        # ── Speaker audio detection ─────────────────────────────────────────────
        speaker_flagged = speaker_detector.update(
            speech_active=active,
            lip_speaking=state.is_speaking,
            face_detected=state.face_detected,
            ts=ts,
        )

        draw_dot(frame, active)
        draw_speaker_alert(frame, speaker_flagged)

        video_writer.write(frame)
        cv2.imshow("Proctor Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ── Teardown & save ─────────────────────────────────────────────────────────
    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()
    lip.release()

    print(f"\nSaving session {session_id} ...")
    print(f"  video            -> {video_path}")
    save_session(session_dir, speaker_detector)
    print("Done.")


if __name__ == "__main__":
    main()

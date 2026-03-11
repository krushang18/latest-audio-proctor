"""
Proctoring prototype — standalone test script.

Modes
─────
  python main.py enroll    → record a 15 s voice sample, save to models/enrollment.npy
  python main.py run       → start live proctoring session
  python main.py           → auto: enroll if no enrollment exists, then run

Controls (during 'run')
───────────────────────
  Q  → end session and print summary
"""

from __future__ import annotations
import queue
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import sounddevice as sd

from src.audio.speaker_verifier import SpeakerVerifier
from src.fusion.detector import SpeechDetector
from src.session.manager import SessionManager

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 480          # 30 ms
ENROLLMENT_PATH = Path("models/enrollment.npy")
ENROLLMENT_DURATION_S = 15   # seconds to record during enrollment


# ─────────────────────────────────────────────────────────────────────────────
# Enrollment
# ─────────────────────────────────────────────────────────────────────────────

def record_enrollment(verifier: SpeakerVerifier,
                      save_path: Path = ENROLLMENT_PATH,
                      duration: float = ENROLLMENT_DURATION_S) -> None:
    """Record candidate voice and save speaker embedding."""
    print(f"\n{'─'*50}")
    print("ENROLLMENT")
    print(f"{'─'*50}")
    print(f"Speak naturally for {duration} seconds.")
    print("Say something like: read a sentence from the instructions,")
    print("spell your name, describe what you see in the room, etc.")
    print("Starting in 3…", end="", flush=True)
    time.sleep(1)
    print(" 2…", end="", flush=True)
    time.sleep(1)
    print(" 1…", end="", flush=True)
    time.sleep(1)
    print(" GO!\n")

    audio = sd.rec(int(duration * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    for remaining in range(int(duration), 0, -1):
        print(f"  Recording… {remaining:2d}s remaining", end="\r", flush=True)
        time.sleep(1)
    sd.wait()
    print("\n  Done.\n")

    mono = audio[:, 0]
    int16 = (np.clip(mono, -1.0, 1.0) * 32_767).astype(np.int16)
    meta = verifier.enroll_from_audio(int16, SAMPLE_RATE, name="candidate")
    verifier.save_enrollment(save_path)
    print(f"Enrollment saved: {meta}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Proctoring loop
# ─────────────────────────────────────────────────────────────────────────────

def run_session(verifier: SpeakerVerifier) -> None:
    session_mgr = SessionManager()
    session_id = session_mgr.start("test_candidate")

    detector = SpeechDetector(verifier, on_alert=session_mgr.handle_alert)

    audio_q: queue.Queue[np.ndarray] = queue.Queue()

    def audio_callback(indata, frames, cb_time, status):
        # sounddevice calls this in a background thread
        audio_q.put(indata[:, 0].copy())

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera. Check webcam connection.")
        return

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SAMPLES,
        callback=audio_callback,
    )

    start_time = time.monotonic()
    print("\nSession live — press Q in the video window to stop.\n")
    print("[ First 2 seconds: ambient noise profile capture — stay quiet. ]\n")

    with stream:
        while True:
            # ── video frame ──────────────────────────────────────────────
            ok, frame = cap.read()
            if ok:
                ts = time.monotonic() - start_time
                lip_state = detector.feed_video_frame(frame, ts)
                frame = detector.draw_overlay(frame, lip_state)

                # Phase indicator
                phase = detector._phase
                if phase == "noise":
                    ph_text, ph_col = "Phase 1/3: Stay quiet (noise capture)", (180, 180, 0)
                elif phase == "calibration":
                    ph_text, ph_col = "Phase 2/3: Speak normally (calibrating)", (0, 200, 200)
                else:
                    ph_text, ph_col = "Phase 3/3: Monitoring active", (0, 200, 0)
                cv2.putText(frame, ph_text, (10, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, ph_col, 2)

                cv2.imshow("Proctoring Monitor  [Q = stop]", frame)

            # ── audio chunks ─────────────────────────────────────────────
            while not audio_q.empty():
                chunk_f32 = audio_q.get()
                chunk_i16 = (np.clip(chunk_f32, -1.0, 1.0) * 32_767).astype(np.int16)
                session_mgr.add_audio(chunk_i16)
                detector.feed_audio(chunk_i16, time.monotonic() - start_time)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    detector.release()

    summary = session_mgr.end()
    print(f"\n{'═'*50}")
    print("SESSION SUMMARY")
    print(f"{'═'*50}")
    print(f"Session ID  : {summary['session_id']}")
    print(f"Total alerts: {summary['total_alerts']}")
    for atype, count in summary["alerts_by_type"].items():
        print(f"  {atype:<30} {count}")
    print(f"Files saved : {summary['session_dir']}")
    print(f"{'═'*50}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "auto"
    verifier = SpeakerVerifier()

    if mode == "enroll":
        record_enrollment(verifier)
        return

    # Load or create enrollment
    if ENROLLMENT_PATH.exists():
        verifier.load_enrollment(ENROLLMENT_PATH)
    else:
        if mode == "run":
            print("[ERROR] No enrollment found. Run:  python main.py enroll")
            sys.exit(1)
        print("No enrollment found — starting enrollment first.\n")
        record_enrollment(verifier)
        verifier.load_enrollment(ENROLLMENT_PATH)

    if mode in ("run", "auto"):
        run_session(verifier)


if __name__ == "__main__":
    main()

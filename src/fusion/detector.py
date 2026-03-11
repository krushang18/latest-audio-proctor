"""
Audio-video fusion — core detection engine.

Pipeline
--------
Phase 1 — Noise profile (first 2 s, stay quiet)
Phase 2 — Calibration (next ~10 s, enrolled person speaks normally)
           System runs verifications and learns the LIVE similarity baseline
           so threshold adapts to mic conditions, room acoustics, distance.
Phase 3 — Monitoring (rest of session)

Decision matrix (audio is primary, lips are corroborating)
-----------------------------------------------------------
Voice detected?  | Similarity  | Lips moving? | Action
-----------------+-------------+--------------+-----------------------------
Yes              | >= threshold | Yes          | OK  — enrolled speaking
Yes              | >= threshold | No           | FLAG audio_no_lip_sync
Yes              | <  threshold | Yes or No    | FLAG unknown_speaker
Yes (whisper)    | <  threshold | —            | FLAG whisper_unknown
No               | —            | —            | OK  — silence

Overlap / turn-by-turn
----------------------
Turn-by-turn: each window captures one speaker, handled individually.
Overlap: mixed embedding -> similarity drops below threshold -> unknown_speaker alert.

False-positive protection
-------------------------
- Rolling window: last WINDOW_SIZE verifications tracked.
  Alert only fires when ALERT_TRIGGER_COUNT out of WINDOW_SIZE are below threshold.
- Alert cooldown: same type won't repeat within ALERT_COOLDOWN_S.
- Calibration adjusts threshold to the enrolled person's actual live voice.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import cv2
import numpy as np

from src.audio.vad import VoiceActivityDetector
from src.audio.noise_filter import NoiseFilter
from src.audio.speaker_verifier import SpeakerVerifier
from src.video.lip_detector import LipDetector, LipState

SAMPLE_RATE = 16_000

# ── Timing ────────────────────────────────────────────────────────────────────
NOISE_PROFILE_S  = 2.0   # silence — ambient noise capture
CALIBRATION_S    = 10.0  # enrolled person speaks — live threshold calibration
VERIFY_BUFFER_S  = 1.5   # accumulate this much voiced audio per verification
VERIFY_MIN_S     = 0.5   # minimum voiced content (after VAD trim) to attempt verify
VERIFY_COOLDOWN_S = 2.0  # minimum gap between verifications
ALERT_COOLDOWN_S  = 6.0  # same alert type won't repeat sooner than this

# ── Threshold ─────────────────────────────────────────────────────────────────
# Calibration computes a session-specific threshold.
# These are the hard bounds so calibration can't go out of range.
THRESHOLD_MAX    = 0.82   # never flag above this (too strict)
THRESHOLD_MIN    = 0.55   # never allow below this (too lenient)
THRESHOLD_MARGIN = 0.08   # subtract from calibration mean to get threshold

# ── Rolling window (false-positive protection) ────────────────────────────────
WINDOW_SIZE          = 4  # keep last N verification results
ALERT_TRIGGER_COUNT  = 2  # alert if >= this many of last N are "unknown"


class AlertType(Enum):
    UNKNOWN_SPEAKER   = "unknown_speaker"    # another person's voice detected
    WHISPER_UNKNOWN   = "whisper_unknown"    # unrecognised whisper
    AUDIO_NO_LIP_SYNC = "audio_no_lip_sync"  # enrolled voice but lips not moving


@dataclass
class Alert:
    alert_type: AlertType
    timestamp: float
    similarity: float
    confidence: float
    is_whisper: bool
    lip_state: LipState | None
    audio_clip: np.ndarray
    message: str


class SpeechDetector:
    """
    Feed 30 ms audio chunks (int16/float32, 16 kHz) + video frames.
    Fires on_alert whenever a cheating event is confirmed.
    """

    def __init__(self,
                 verifier: SpeakerVerifier,
                 on_alert: Callable[[Alert], None] | None = None):
        self.verifier    = verifier
        self.on_alert    = on_alert

        self._vad   = VoiceActivityDetector(aggressiveness=1)
        self._noise = NoiseFilter()
        self._lips  = LipDetector()

        # ── Phase tracking ────────────────────────────────────────────────
        self._phase = "noise"      # "noise" | "calibration" | "monitoring"
        self._noise_buf: list[np.ndarray] = []
        self._noise_samples = 0

        self._calib_scores: list[float] = []
        self._calib_voiced_s = 0.0   # voiced seconds collected during calibration
        self._threshold = 0.72       # default, overwritten after calibration

        # ── Voice buffer ──────────────────────────────────────────────────
        self._voice_buf: list[int] = []

        # ── Timing ───────────────────────────────────────────────────────
        self._last_verify_time = 0.0
        self._last_alert_times: dict[AlertType, float] = {}

        # ── Rolling window of recent verification results ─────────────────
        # Each entry: True = enrolled, False = unknown
        self._result_window: deque[bool] = deque(maxlen=WINDOW_SIZE)

        # ── Public state (read by main.py for display) ────────────────────
        self.is_speaking    = False
        self.is_whispering  = False
        self.last_similarity = 0.0
        self.phase_label    = "Calibrating noise..."

        self._last_lip: LipState | None = None

    # ------------------------------------------------------------------
    # Public feed methods
    # ------------------------------------------------------------------

    def feed_audio(self, chunk: np.ndarray, timestamp: float) -> dict | None:
        """Feed a 30 ms audio chunk (int16 or float32, 16 kHz mono)."""

        # ── Phase 1: noise profile ────────────────────────────────────────
        if self._phase == "noise":
            self._noise_buf.append(chunk.copy())
            self._noise_samples += len(chunk)
            if self._noise_samples >= int(SAMPLE_RATE * NOISE_PROFILE_S):
                profile = np.concatenate(self._noise_buf)
                if profile.dtype != np.int16:
                    profile = (np.clip(profile, -1.0, 1.0) * 32_767).astype(np.int16)
                self._noise.set_noise_profile(profile)
                self._noise_buf = []
                self._phase = "calibration"
                self.phase_label = "Calibrating voice... please speak normally."
                print("[Detector] Noise profile done. Speak normally for calibration (~10s).")
            return None

        # ── Common: filter + VAD ──────────────────────────────────────────
        filtered  = self._noise.filter(chunk)
        vad       = self._vad.analyze(filtered)
        amplified = self._noise.amplify_for_whisper(filtered, gain_db=20.0)
        wad       = self._vad.analyze(amplified)

        is_speech  = vad["speech_detected"]
        is_whisper = (not is_speech) and wad["any_voice"] and wad["energy"] > 0.0012

        self.is_speaking   = is_speech
        self.is_whispering = is_whisper

        if filtered.dtype != np.int16:
            filtered = (np.clip(filtered, -1.0, 1.0) * 32_767).astype(np.int16)

        if is_speech or is_whisper:
            self._voice_buf.extend(filtered.tolist())

        buf_s        = len(self._voice_buf) / SAMPLE_RATE
        since_verify = timestamp - self._last_verify_time

        # ── Phase 2: calibration ──────────────────────────────────────────
        if self._phase == "calibration":
            if is_speech:
                self._calib_voiced_s += len(chunk) / SAMPLE_RATE

            if buf_s >= VERIFY_BUFFER_S and since_verify >= VERIFY_COOLDOWN_S:
                self._calibrate_step(timestamp)
                self._last_verify_time = timestamp
                self._voice_buf.clear()

            if self._calib_voiced_s >= CALIBRATION_S and len(self._calib_scores) >= 3:
                self._finish_calibration()

            return {"phase": "calibration", "speech": is_speech,
                    "energy": vad["energy"], "timestamp": timestamp}

        # ── Phase 3: monitoring ───────────────────────────────────────────
        if buf_s >= VERIFY_BUFFER_S and since_verify >= VERIFY_COOLDOWN_S:
            self._verify(timestamp, is_whisper=is_whisper)
            self._last_verify_time = timestamp
            self._voice_buf.clear()

        return {"phase": "monitoring", "speech": is_speech,
                "whisper": is_whisper, "energy": vad["energy"],
                "timestamp": timestamp}

    def feed_video_frame(self, frame: np.ndarray, timestamp: float) -> LipState:
        state = self._lips.process_frame(frame, timestamp)
        self._last_lip = state
        return state

    def draw_overlay(self, frame: np.ndarray, lip_state: LipState) -> np.ndarray:
        frame = self._lips.draw_overlay(frame, lip_state)

        # Audio + phase status
        if self._phase != "monitoring":
            label = self.phase_label
            color = (0, 200, 200)
        elif self.is_speaking:
            label = "SPEAKING"
            color = (0, 0, 220)
        elif self.is_whispering:
            label = "WHISPER"
            color = (0, 140, 255)
        else:
            label = "SILENT"
            color = (150, 150, 150)

        sim_text = f"Sim:{self.last_similarity:.2f} Thr:{self._threshold:.2f}"
        cv2.putText(frame, f"Audio:{label}  {sim_text}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        return frame

    def release(self):
        self._lips.release()

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def _calibrate_step(self, timestamp: float):
        """Run one verification during calibration (enrolled person speaking)."""
        audio = np.array(self._voice_buf, dtype=np.int16)
        if len(audio) < SAMPLE_RATE * VERIFY_MIN_S:
            return
        result = self.verifier.verify(audio, SAMPLE_RATE, is_whisper=False)
        if result["verified"] is None:
            return
        score = result["similarity"]
        self._calib_scores.append(score)
        print(f"  [Calibration] similarity={score:.3f}  "
              f"({len(self._calib_scores)} sample(s))")

    def _finish_calibration(self):
        mean = float(np.mean(self._calib_scores))
        # Threshold = mean - margin, clamped to [THRESHOLD_MIN, THRESHOLD_MAX]
        self._threshold = max(THRESHOLD_MIN, min(THRESHOLD_MAX, mean - THRESHOLD_MARGIN))
        self._phase = "monitoring"
        self.phase_label = "Monitoring"
        print(f"[Detector] Calibration done. "
              f"Scores={[round(s,3) for s in self._calib_scores]}  "
              f"Mean={mean:.3f}  Threshold set to {self._threshold:.3f}")

    # ------------------------------------------------------------------
    # Monitoring verification
    # ------------------------------------------------------------------

    def _verify(self, timestamp: float, is_whisper: bool):
        audio = np.array(self._voice_buf, dtype=np.int16)
        if len(audio) < SAMPLE_RATE * VERIFY_MIN_S:
            return

        result = self.verifier.verify(audio, SAMPLE_RATE, is_whisper=is_whisper)
        if result["verified"] is None:
            return

        sim = result["similarity"]
        self.last_similarity = sim
        is_enrolled = sim >= self._threshold
        self._result_window.append(is_enrolled)

        lip = self._last_lip
        lips_moving = lip is not None and lip.face_detected and lip.is_speaking

        # Debug: always print so you can monitor live
        print(f"  [Verify @{timestamp:.1f}s] sim={sim:.3f} thr={self._threshold:.3f} "
              f"enrolled={is_enrolled} lips={lips_moving} "
              f"{'(whisper)' if is_whisper else ''}")

        # ── Rolling-window unknown count ──────────────────────────────────
        unknown_count = sum(1 for r in self._result_window if not r)

        # ── Decision matrix ───────────────────────────────────────────────
        if not is_enrolled:
            # Unknown voice — flag if ALERT_TRIGGER_COUNT in window confirm it
            if unknown_count >= ALERT_TRIGGER_COUNT:
                atype = AlertType.WHISPER_UNKNOWN if is_whisper else AlertType.UNKNOWN_SPEAKER
                msg = (
                    f"{'Whisper' if is_whisper else 'Voice'} does not match enrolled candidate "
                    f"(sim={sim:.2f}, threshold={self._threshold:.2f}). "
                    f"Confirmed {unknown_count}/{len(self._result_window)} windows."
                )
                self._fire_alert(atype, timestamp, sim,
                                 confidence=round(1.0 - sim, 3),
                                 is_whisper=is_whisper, audio=audio, message=msg)
        else:
            # Enrolled voice — check lip sync
            if not is_whisper and lip and lip.face_detected and not lips_moving:
                msg = (
                    f"Enrolled voice detected (sim={sim:.2f}) but candidate lips are "
                    f"not moving. Possible pre-recorded audio playback."
                )
                self._fire_alert(AlertType.AUDIO_NO_LIP_SYNC, timestamp, sim,
                                 confidence=0.6, is_whisper=False,
                                 audio=audio, message=msg)

    # ------------------------------------------------------------------

    def _fire_alert(self, atype: AlertType, timestamp: float,
                    similarity: float, confidence: float,
                    is_whisper: bool, audio: np.ndarray, message: str):
        last = self._last_alert_times.get(atype, 0.0)
        if timestamp - last < ALERT_COOLDOWN_S:
            return
        self._last_alert_times[atype] = timestamp

        alert = Alert(
            alert_type=atype,
            timestamp=timestamp,
            similarity=similarity,
            confidence=confidence,
            is_whisper=is_whisper,
            lip_state=self._last_lip,
            audio_clip=audio,
            message=message,
        )
        print(f"\n*** ALERT @{timestamp:.1f}s *** {atype.value.upper()}")
        print(f"    {message}\n")
        if self.on_alert:
            self.on_alert(alert)

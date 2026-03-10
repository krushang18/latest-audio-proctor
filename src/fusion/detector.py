"""
Audio-video fusion — the core detection engine.

Audio is the primary signal.  Lip movement is a corroborating signal.

Detection logic
───────────────
Every ~1.5 s of accumulated voiced audio triggers speaker verification.

Alert types:
  UNKNOWN_SPEAKER      – voice active, speaker verification fails
                         (someone else is speaking, or audio playback from another voice)
  WHISPER_UNKNOWN      – whisper detected, speaker verification fails
  AUDIO_NO_LIP_SYNC    – enrolled speaker verified BUT lips are not moving
                         (possible pre-recorded audio playing in background)

Cooldowns prevent alert spam:
  - Verification runs at most once every VERIFY_COOLDOWN_S seconds.
  - The same alert type is not repeated within ALERT_COOLDOWN_S seconds.

False-positive reduction
────────────────────────
  - Yawns are excluded by LipDetector (audio VAD should also not trigger on a yawn).
  - Verification requires a minimum of VERIFY_MIN_S of voiced audio.
  - Whisper verification uses a lower (more lenient) similarity threshold.
"""

from __future__ import annotations
import time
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
CHUNK_SAMPLES = 480               # 30 ms at 16 kHz — fed from audio callback

NOISE_PROFILE_S = 2.0             # first 2 s collected as ambient noise profile
VERIFY_BUFFER_S = 1.5             # accumulate this much voiced audio then verify
VERIFY_MIN_S = 0.5                # minimum voiced audio needed for verification
VERIFY_COOLDOWN_S = 2.5           # wait between verifications
ALERT_COOLDOWN_S = 5.0            # same alert type won't repeat sooner than this


# ---------------------------------------------------------------------------

class AlertType(Enum):
    UNKNOWN_SPEAKER   = "unknown_speaker"
    WHISPER_UNKNOWN   = "whisper_unknown"
    AUDIO_NO_LIP_SYNC = "audio_no_lip_sync"


@dataclass
class Alert:
    alert_type: AlertType
    timestamp: float          # seconds since session start
    similarity: float         # speaker verification score
    confidence: float         # certainty of alert (0–1)
    is_whisper: bool
    lip_state: LipState | None
    audio_clip: np.ndarray    # int16, 16 kHz — the offending segment
    message: str


# ---------------------------------------------------------------------------

class SpeechDetector:
    """
    Feed audio chunks (int16 / float32, 16 kHz) and video frames.
    Fires on_alert callback whenever a cheating event is detected.
    """

    def __init__(self,
                 verifier: SpeakerVerifier,
                 on_alert: Callable[[Alert], None] | None = None):
        self.verifier = verifier
        self.on_alert = on_alert

        self._vad = VoiceActivityDetector(aggressiveness=1)
        self._noise = NoiseFilter()
        self._lips = LipDetector()

        # Noise profile accumulation
        self._noise_buf: list[np.ndarray] = []
        self._noise_ready = False
        self._noise_samples = 0

        # Voice accumulation buffer
        self._voice_buf: deque[int] = deque()  # flat int16 samples
        self._voice_start: float | None = None

        # Cooldowns
        self._last_verify_time = 0.0
        self._last_alert_times: dict[AlertType, float] = {}

        # Latest state (read-only for callers)
        self.is_speaking = False
        self.is_whispering = False
        self.last_similarity = 0.0
        self._last_lip: LipState | None = None

    # ------------------------------------------------------------------
    # Public feed methods
    # ------------------------------------------------------------------

    def feed_audio(self, chunk: np.ndarray, timestamp: float) -> dict | None:
        """
        Feed a 30 ms audio chunk.
        Returns VAD result dict, or None during noise-profile capture phase.
        chunk: int16 or float32 numpy array, 16 kHz mono.
        """
        # ── phase 1: collect ambient noise profile ──────────────────────
        if not self._noise_ready:
            self._noise_buf.append(chunk.copy())
            self._noise_samples += len(chunk)
            if self._noise_samples >= int(SAMPLE_RATE * NOISE_PROFILE_S):
                profile = np.concatenate(self._noise_buf)
                if profile.dtype == np.float32:
                    profile = (np.clip(profile, -1.0, 1.0) * 32_767).astype(np.int16)
                self._noise.set_noise_profile(profile)
                self._noise_ready = True
                self._noise_buf = []
                print("[Detector] Noise profile captured. Monitoring active.")
            return None

        # ── phase 2: live detection ─────────────────────────────────────
        filtered = self._noise.filter(chunk)

        # Normal speech VAD on filtered audio
        vad = self._vad.analyze(filtered)

        # Whisper VAD: run on amplified filtered audio
        amplified = self._noise.amplify_for_whisper(filtered, gain_db=20.0)
        wad = self._vad.analyze(amplified)

        is_speech  = vad["speech_detected"]
        is_whisper = (not is_speech) and wad["any_voice"] and wad["energy"] > 0.0012

        self.is_speaking   = is_speech
        self.is_whispering = is_whisper

        if is_speech or is_whisper:
            if self._voice_start is None:
                self._voice_start = timestamp
            # accumulate (store int16)
            if filtered.dtype != np.int16:
                filtered = (np.clip(filtered, -1.0, 1.0) * 32_767).astype(np.int16)
            self._voice_buf.extend(filtered.tolist())
        else:
            self._voice_start = None

        # ── decide whether to verify ────────────────────────────────────
        buf_s = len(self._voice_buf) / SAMPLE_RATE
        since_verify = timestamp - self._last_verify_time
        if buf_s >= VERIFY_BUFFER_S and since_verify >= VERIFY_COOLDOWN_S:
            self._verify(timestamp, is_whisper=is_whisper)
            self._last_verify_time = timestamp
            self._voice_buf.clear()

        return {"speech": is_speech, "whisper": is_whisper,
                "energy": vad["energy"], "timestamp": timestamp}

    def feed_video_frame(self, frame: np.ndarray, timestamp: float) -> LipState:
        """Process a BGR video frame. Returns LipState."""
        state = self._lips.process_frame(frame, timestamp)
        self._last_lip = state
        return state

    def draw_overlay(self, frame: np.ndarray, lip_state: LipState) -> np.ndarray:
        """Draw lip + audio state overlay on frame."""
        frame = self._lips.draw_overlay(frame, lip_state)

        # Audio status line
        if self.is_speaking:
            a_label, a_color = "SPEAKING", (0, 0, 220)
        elif self.is_whispering:
            a_label, a_color = "WHISPER", (0, 140, 255)
        else:
            a_label, a_color = "SILENT", (160, 160, 160)

        cv2.putText(frame,
                    f"Audio:{a_label}  Sim:{self.last_similarity:.2f}",
                    (10, 60), 0, 0.58, a_color, 2)  # type: ignore[attr-defined]
        return frame

    def release(self):
        self._lips.release()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _verify(self, timestamp: float, is_whisper: bool):
        audio = np.array(list(self._voice_buf), dtype=np.int16)
        if len(audio) < SAMPLE_RATE * VERIFY_MIN_S:
            return

        result = self.verifier.verify(audio, SAMPLE_RATE, is_whisper=is_whisper)
        if result["verified"] is None:
            return  # not enough voiced content after trimming

        self.last_similarity = result["similarity"]

        # ── alert logic ─────────────────────────────────────────────────
        if not result["verified"]:
            atype = AlertType.WHISPER_UNKNOWN if is_whisper else AlertType.UNKNOWN_SPEAKER
            msg = (
                f"{'Whisper' if is_whisper else 'Voice'} does not match enrolled candidate "
                f"(similarity={result['similarity']:.2f}, threshold={result['threshold']:.2f})."
            )
            self._fire_alert(atype, timestamp, result["similarity"],
                             confidence=1.0 - result["similarity"],
                             is_whisper=is_whisper, audio=audio, message=msg)

        elif (self.is_speaking or is_whisper) and not is_whisper:
            # Enrolled speaker verified but lips not moving → possible audio playback
            lip = self._last_lip
            if lip and lip.face_detected and not lip.is_speaking:
                msg = ("Enrolled voice detected but candidate lips are not moving. "
                       "Possible pre-recorded audio playback.")
                self._fire_alert(AlertType.AUDIO_NO_LIP_SYNC, timestamp,
                                 result["similarity"],
                                 confidence=0.55,
                                 is_whisper=False, audio=audio, message=msg)

    def _fire_alert(self, atype: AlertType, timestamp: float,
                    similarity: float, confidence: float,
                    is_whisper: bool, audio: np.ndarray, message: str):
        # Cooldown check
        last = self._last_alert_times.get(atype, 0.0)
        if timestamp - last < ALERT_COOLDOWN_S:
            return

        self._last_alert_times[atype] = timestamp
        alert = Alert(
            alert_type=atype,
            timestamp=timestamp,
            similarity=similarity,
            confidence=round(confidence, 4),
            is_whisper=is_whisper,
            lip_state=self._last_lip,
            audio_clip=audio,
            message=message,
        )
        print(f"\n[ALERT @{timestamp:.1f}s] {atype.value.upper()} — {message}")
        if self.on_alert:
            self.on_alert(alert)

"""
Voice Activity Detection.

Strategy:
  - Primary: WebRTC VAD (via webrtcvad) for normal speech — very low CPU, high accuracy
  - Secondary: Energy + Zero-Crossing-Rate for whisper detection
    Whispers are largely unvoiced so WebRTC VAD misses them, but they have
    a distinct energy + spectral signature vs true silence.

Both operate on 30 ms frames at 16 kHz (480 samples).
"""

from __future__ import annotations
import numpy as np

SAMPLE_RATE = 16_000
FRAME_MS = 30
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)  # 480

# Whisper: energy between these bounds AND high ZCR
WHISPER_RMS_LOW = 0.0015
WHISPER_RMS_HIGH = 0.035
WHISPER_ZCR_MIN = 0.06   # Whispers are fricative-heavy → high ZCR

# Minimum fraction of frames that must be active to declare the buffer as speech/whisper
SPEECH_FRAME_RATIO = 0.30
WHISPER_FRAME_RATIO = 0.25

try:
    import webrtcvad as _webrtcvad
    _WEBRTCVAD_OK = True
except Exception:
    _WEBRTCVAD_OK = False


def _to_float32(audio: np.ndarray) -> np.ndarray:
    if audio.dtype == np.int16:
        return audio.astype(np.float32) / 32_768.0
    return audio.astype(np.float32)


def _to_int16_bytes(audio: np.ndarray) -> bytes:
    if audio.dtype != np.int16:
        audio = (np.clip(audio, -1.0, 1.0) * 32_767).astype(np.int16)
    return audio.tobytes()


class VoiceActivityDetector:
    """
    Detects normal speech and whispers in audio buffers.

    aggressiveness (0-3): WebRTC VAD aggressiveness.
      1 = lenient (catches more soft speech, some false positives)
      2 = balanced  ← recommended for proctoring
      3 = aggressive (fewer false positives, may miss soft speech)
    """

    def __init__(self, aggressiveness: int = 1):
        self._aggressiveness = aggressiveness
        if _WEBRTCVAD_OK:
            self._vad = _webrtcvad.Vad(aggressiveness)
        else:
            self._vad = None
            print("[VAD] webrtcvad not available — using energy-only VAD. "
                  "Install webrtcvad-wheels for better accuracy.")

    # ------------------------------------------------------------------
    # Frame-level helpers
    # ------------------------------------------------------------------

    def _is_speech_frame(self, frame: np.ndarray) -> bool:
        """WebRTC VAD on a single 30 ms frame."""
        if self._vad is None:
            # Fallback: energy threshold
            return float(np.sqrt(np.mean(_to_float32(frame) ** 2))) > 0.01
        try:
            return self._vad.is_speech(_to_int16_bytes(frame), SAMPLE_RATE)
        except Exception:
            return False

    def _is_whisper_frame(self, frame: np.ndarray) -> bool:
        """Energy + ZCR based whisper detector on a single 30 ms frame."""
        f = _to_float32(frame)
        rms = float(np.sqrt(np.mean(f ** 2)))
        if not (WHISPER_RMS_LOW < rms < WHISPER_RMS_HIGH):
            return False
        zcr = float(np.sum(np.abs(np.diff(np.sign(f)))) / (2 * len(f)))
        return zcr >= WHISPER_ZCR_MIN

    # ------------------------------------------------------------------
    # Buffer-level analysis  (main public API)
    # ------------------------------------------------------------------

    def analyze(self, audio: np.ndarray) -> dict:
        """
        Analyse a buffer of arbitrary length.

        Returns:
            speech_detected  – WebRTC VAD fired on ≥30 % of frames
            whisper_detected – Energy/ZCR whisper on ≥25 % of frames
                               (and WebRTC VAD did NOT fire)
            any_voice        – speech OR whisper
            energy           – RMS of the full buffer
            speech_ratio     – fraction of frames WebRTC called speech
        """
        frames = self._split_frames(audio)
        if not frames:
            return dict(speech_detected=False, whisper_detected=False,
                        any_voice=False, energy=0.0, speech_ratio=0.0)

        speech_hits = sum(self._is_speech_frame(f) for f in frames)
        speech_ratio = speech_hits / len(frames)
        speech_detected = speech_ratio >= SPEECH_FRAME_RATIO

        whisper_hits = 0
        if not speech_detected:
            whisper_hits = sum(self._is_whisper_frame(f) for f in frames)
        whisper_detected = (whisper_hits / len(frames)) >= WHISPER_FRAME_RATIO

        f32 = _to_float32(audio)
        energy = float(np.sqrt(np.mean(f32 ** 2)))

        return dict(
            speech_detected=speech_detected,
            whisper_detected=whisper_detected,
            any_voice=speech_detected or whisper_detected,
            energy=energy,
            speech_ratio=round(speech_ratio, 3),
        )

    # ------------------------------------------------------------------

    def _split_frames(self, audio: np.ndarray) -> list[np.ndarray]:
        return [audio[i: i + FRAME_SAMPLES]
                for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES)]

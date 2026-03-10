"""
Spectral noise reduction.

Flow:
  1. First NOISE_PROFILE_SEC seconds of a session are assumed to be ambient
     noise (candidate isn't speaking yet — just getting seated).
     That window is captured as the noise profile.
  2. Every subsequent chunk is filtered with noisereduce using that profile.
  3. amplify_for_whisper() boosts gain before whisper VAD so the ZCR/energy
     thresholds in vad.py remain consistent regardless of mic sensitivity.
"""

from __future__ import annotations
import numpy as np
import noisereduce as nr

SAMPLE_RATE = 16_000
NOISE_PROFILE_SEC = 2.0  # seconds used for ambient noise profile


def _to_float32(audio: np.ndarray) -> tuple[np.ndarray, bool]:
    if audio.dtype == np.int16:
        return audio.astype(np.float32) / 32_768.0, True
    return audio.astype(np.float32), False


def _to_int16(audio: np.ndarray) -> np.ndarray:
    return (np.clip(audio, -1.0, 1.0) * 32_767).astype(np.int16)


class NoiseFilter:
    def __init__(self):
        self._profile: np.ndarray | None = None
        self._profile_ready = False

    @property
    def profile_ready(self) -> bool:
        return self._profile_ready

    # ------------------------------------------------------------------
    # Profile management
    # ------------------------------------------------------------------

    def set_noise_profile(self, audio: np.ndarray) -> None:
        """Explicitly set the noise profile from a known-quiet segment."""
        f32, _ = _to_float32(audio)
        self._profile = f32
        self._profile_ready = True

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def filter(self, audio: np.ndarray, stationary: bool = False) -> np.ndarray:
        """
        Return noise-reduced audio in the same dtype as input.

        stationary=True  → assumes constant noise (AC hum, fan) — faster
        stationary=False → non-stationary reduction — better for variable noise
        """
        f32, was_int16 = _to_float32(audio)

        kwargs = dict(
            y=f32,
            sr=SAMPLE_RATE,
            stationary=stationary,
            prop_decrease=0.80,
        )
        if self._profile_ready and self._profile is not None:
            kwargs["y_noise"] = self._profile

        try:
            filtered = nr.reduce_noise(**kwargs)
        except Exception:
            filtered = f32  # passthrough on error

        return _to_int16(filtered) if was_int16 else filtered.astype(np.float32)

    def amplify_for_whisper(self, audio: np.ndarray, gain_db: float = 20.0) -> np.ndarray:
        """
        Boost gain so very quiet speech / whispers rise above detection thresholds.
        Hard-clips to prevent overflow — we only care about activity detection, not fidelity.
        """
        gain = 10 ** (gain_db / 20.0)
        f32, was_int16 = _to_float32(audio)
        amplified = np.clip(f32 * gain, -1.0, 1.0)
        return _to_int16(amplified) if was_int16 else amplified

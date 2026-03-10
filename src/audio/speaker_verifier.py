"""
Speaker verification — "is this the enrolled candidate's voice?"

Two backends, automatically selected:

  1. resemblyzer (preferred)
     A pretrained GE2E speaker encoder (d-vector).
     ~256-d embeddings, cosine similarity, very good on clean + whispered speech.
     Requires: resemblyzer package (pulls in webrtcvad).

  2. MFCC-statistics fallback
     Mean/std of MFCCs + deltas → 240-d vector, cosine similarity.
     No extra dependencies beyond librosa.  Reasonable accuracy for PoC.
     Activate automatically when resemblyzer is not installed.

Usage:
    v = SpeakerVerifier()
    v.enroll_from_audio(audio_int16, 16000, name="alice")
    v.save_enrollment(Path("models/alice.npy"))
    ...
    result = v.verify(test_audio, 16000)
    # {"verified": True, "similarity": 0.87, "threshold": 0.75}
"""

from __future__ import annotations
import numpy as np
import librosa
from pathlib import Path

SAMPLE_RATE = 16_000

# Thresholds  (tuned heuristically; re-evaluate after testing on real voices)
# resemblyzer cosine similarity is in [-1, 1] but practically 0.6–1.0 for speech
RESEMBLE_THRESHOLD_SPEECH = 0.75
RESEMBLE_THRESHOLD_WHISPER = 0.65

# MFCC cosine similarity (both vectors L2-normalised → dot product)
MFCC_THRESHOLD_SPEECH = 0.82
MFCC_THRESHOLD_WHISPER = 0.72

ENROLL_MIN_SEC = 8.0  # minimum enrollment duration

# ---------------------------------------------------------------------------
# Attempt to load resemblyzer
# ---------------------------------------------------------------------------
try:
    from resemblyzer import VoiceEncoder as _VoiceEncoder
    from resemblyzer import preprocess_wav as _preprocess_wav
    _RESEMBLYZER_OK = True
except Exception:
    _RESEMBLYZER_OK = False


def _to_float32_mono(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32_768.0
    else:
        audio = audio.astype(np.float32)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio


# ---------------------------------------------------------------------------
# MFCC backend  (no extra deps)
# ---------------------------------------------------------------------------

def _mfcc_features(audio: np.ndarray) -> np.ndarray | None:
    """
    Extract a 240-d speaker feature vector:
      40 MFCC + 40 Δ + 40 ΔΔ  ×  (mean + std)  =  240 dims.
    L2-normalised for cosine similarity.
    """
    audio = librosa.effects.preemphasis(audio)
    audio, _ = librosa.effects.trim(audio, top_db=20)
    if len(audio) < SAMPLE_RATE * 0.3:
        return None

    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40,
                                 n_fft=512, hop_length=160)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)

    vec = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        d1.mean(axis=1),   d1.std(axis=1),
        d2.mean(axis=1),   d2.std(axis=1),
    ])
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else None


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class SpeakerVerifier:
    def __init__(self):
        if _RESEMBLYZER_OK:
            self._encoder = _VoiceEncoder(device="cpu")
            self._backend = "resemblyzer"
            print("[SpeakerVerifier] backend=resemblyzer (neural GE2E)")
        else:
            self._encoder = None
            self._backend = "mfcc"
            print("[SpeakerVerifier] resemblyzer not found -> backend=mfcc (MFCC statistics). "
                  "Install resemblyzer for better accuracy.")

        self.enrolled_embedding: np.ndarray | None = None
        self.enrolled_name: str | None = None

    # ------------------------------------------------------------------
    # Enrollment
    # ------------------------------------------------------------------

    def enroll_from_audio(self, audio: np.ndarray, sr: int,
                          name: str = "candidate") -> dict:
        """
        Build enrollment embedding from a raw audio array.
        audio: int16 or float32, any sample rate (resampled internally).
        """
        f32 = _to_float32_mono(audio, sr)
        duration = len(f32) / SAMPLE_RATE

        if duration < ENROLL_MIN_SEC:
            raise ValueError(
                f"Enrollment too short: {duration:.1f}s — need ≥{ENROLL_MIN_SEC}s. "
                "Speak continuously during enrollment."
            )

        embedding = self._embed(f32, is_whisper=False)
        if embedding is None:
            raise ValueError("Could not extract features from enrollment audio. "
                             "Ensure the recording is not silent.")

        self.enrolled_embedding = embedding
        self.enrolled_name = name
        return {"name": name, "duration_s": round(duration, 1),
                "embedding_dim": len(embedding), "backend": self._backend}

    def enroll_from_file(self, path: Path, name: str = "candidate") -> dict:
        import soundfile as sf
        audio, sr = sf.read(str(path))
        return self.enroll_from_audio(audio, sr, name)

    def save_enrollment(self, path: Path) -> None:
        if self.enrolled_embedding is None:
            raise ValueError("Nothing enrolled yet.")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(path), self.enrolled_embedding)
        print(f"[SpeakerVerifier] Enrollment saved -> {path}")

    def load_enrollment(self, path: Path, name: str = "candidate") -> None:
        emb = np.load(str(path))
        expected_dim = 256 if self._backend == "resemblyzer" else 240
        if len(emb) != expected_dim:
            raise ValueError(
                f"Enrollment file has {len(emb)}-dim embedding but current backend "
                f"'{self._backend}' expects {expected_dim}-dim. "
                f"Delete {path} and re-run 'python main.py enroll'."
            )
        self.enrolled_embedding = emb
        self.enrolled_name = name
        print(f"[SpeakerVerifier] Enrollment loaded <- {path}")

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify(self, audio: np.ndarray, sr: int,
               is_whisper: bool = False) -> dict:
        """
        Compare audio against enrolled embedding.

        Returns dict:
            verified    – True / False / None (None = not enough audio)
            similarity  – cosine similarity score [0.0, 1.0]
            threshold   – threshold used
            backend     – "resemblyzer" or "mfcc"
        """
        if self.enrolled_embedding is None:
            raise RuntimeError("No enrollment. Call enroll_from_audio() first.")

        f32 = _to_float32_mono(audio, sr)
        if len(f32) < SAMPLE_RATE * 0.3:
            return dict(verified=None, similarity=0.0,
                        reason="audio_too_short", backend=self._backend)

        embedding = self._embed(f32, is_whisper=is_whisper)
        if embedding is None:
            return dict(verified=None, similarity=0.0,
                        reason="feature_extraction_failed", backend=self._backend)

        # Cosine similarity (embeddings are L2-normalised)
        similarity = float(np.dot(embedding, self.enrolled_embedding) /
                           (np.linalg.norm(embedding) *
                            np.linalg.norm(self.enrolled_embedding) + 1e-9))
        similarity = max(0.0, similarity)  # clip negatives — cosmetically cleaner

        if self._backend == "resemblyzer":
            threshold = RESEMBLE_THRESHOLD_WHISPER if is_whisper else RESEMBLE_THRESHOLD_SPEECH
        else:
            threshold = MFCC_THRESHOLD_WHISPER if is_whisper else MFCC_THRESHOLD_SPEECH

        return dict(
            verified=similarity >= threshold,
            similarity=round(similarity, 4),
            threshold=threshold,
            is_whisper=is_whisper,
            enrolled_name=self.enrolled_name,
            backend=self._backend,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _embed(self, f32: np.ndarray,
               is_whisper: bool) -> np.ndarray | None:
        if self._backend == "resemblyzer":
            try:
                # Amplify whispers before GE2E encoder
                wav = f32 * (4.0 if is_whisper else 1.0)
                wav = np.clip(wav, -1.0, 1.0)
                processed = _preprocess_wav(wav, source_sr=SAMPLE_RATE)
                if len(processed) < SAMPLE_RATE * 0.3:
                    return None
                emb = self._encoder.embed_utterance(processed)
                norm = np.linalg.norm(emb)
                return emb / norm if norm > 0 else None
            except Exception as e:
                print(f"[SpeakerVerifier] resemblyzer error: {e}. Falling back to MFCC.")
                return _mfcc_features(f32)
        else:
            return _mfcc_features(f32)

"""
Session manager.

Responsibilities:
  - Track session start/end and candidate metadata
  - Buffer the full-session audio
  - On alert: save clipped audio, append to JSON report
  - On session end: save full_session.wav + session_report.json

Directory layout (under sessions/):
    sessions/
    └── 20250101_120000_alice/
        ├── full_session.wav
        ├── alert_001_unknown_speaker.wav
        ├── alert_002_whisper_unknown.wav
        └── session_report.json
"""

from __future__ import annotations
import json
import threading
import wave
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from src.fusion.detector import Alert

SAMPLE_RATE = 16_000


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class AlertRecord:
    index: int
    alert_type: str
    timestamp_s: float
    timestamp_hms: str          # "MM:SS.ss" for easy timeline lookup
    similarity: float
    confidence: float
    is_whisper: bool
    lips_moving: Optional[bool]
    lip_mar: Optional[float]
    audio_file: Optional[str]
    message: str


@dataclass
class SessionReport:
    session_id: str
    candidate_name: str
    start_time: str
    end_time: Optional[str] = None
    total_alerts: int = 0
    alerts: list[AlertRecord] = field(default_factory=list)
    full_audio_file: Optional[str] = None


# ---------------------------------------------------------------------------

class SessionManager:
    def __init__(self, sessions_dir: Path = Path("sessions")):
        self._root = sessions_dir
        self._root.mkdir(exist_ok=True)

        self._report: Optional[SessionReport] = None
        self._session_dir: Optional[Path] = None
        self._audio_chunks: list[np.ndarray] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self, candidate_name: str) -> str:
        """Begin a new proctoring session. Returns session_id."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_id = f"{ts}_{candidate_name.replace(' ', '_')}"
        self._session_dir = self._root / session_id
        self._session_dir.mkdir()

        self._report = SessionReport(
            session_id=session_id,
            candidate_name=candidate_name,
            start_time=datetime.now().isoformat(),
        )
        self._audio_chunks = []
        print(f"[Session] Started -> {self._session_dir}")
        return session_id

    def end(self) -> dict:
        """Finalise session, write files, return summary dict."""
        if self._report is None:
            raise RuntimeError("No active session.")

        self._report.end_time = datetime.now().isoformat()

        with self._lock:
            chunks = list(self._audio_chunks)

        # Save full session audio
        if chunks and self._session_dir:
            full_audio = np.concatenate(chunks)
            audio_path = self._session_dir / "full_session.wav"
            _write_wav(full_audio, str(audio_path))
            self._report.full_audio_file = "full_session.wav"

        # Save JSON report
        report_path = self._session_dir / "session_report.json"
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self._report), fh, indent=2)

        summary = {
            "session_id": self._report.session_id,
            "total_alerts": self._report.total_alerts,
            "alerts_by_type": {},
            "session_dir": str(self._session_dir),
        }
        for a in self._report.alerts:
            summary["alerts_by_type"][a.alert_type] = (
                summary["alerts_by_type"].get(a.alert_type, 0) + 1
            )

        print(f"[Session] Ended - {self._report.total_alerts} alert(s). "
              f"Report -> {report_path}")
        return summary

    # ------------------------------------------------------------------
    # Audio buffering
    # ------------------------------------------------------------------

    def add_audio(self, chunk: np.ndarray) -> None:
        """Append a raw audio chunk (int16, 16 kHz) to the full-session buffer."""
        if chunk.dtype != np.int16:
            chunk = (np.clip(chunk.astype(np.float32), -1.0, 1.0) * 32_767).astype(np.int16)
        with self._lock:
            self._audio_chunks.append(chunk.copy())

    # ------------------------------------------------------------------
    # Alert handling
    # ------------------------------------------------------------------

    def handle_alert(self, alert: Alert) -> None:
        """Receive an Alert from SpeechDetector and persist it."""
        if self._report is None or self._session_dir is None:
            return

        idx = self._report.total_alerts + 1
        ts = alert.timestamp
        hms = f"{int(ts // 60):02d}:{ts % 60:05.2f}"

        # Save alert audio clip
        audio_file: Optional[str] = None
        if alert.audio_clip is not None and len(alert.audio_clip) > 0:
            fname = f"alert_{idx:03d}_{alert.alert_type.value}.wav"
            _write_wav(alert.audio_clip, str(self._session_dir / fname))
            audio_file = fname

        record = AlertRecord(
            index=idx,
            alert_type=alert.alert_type.value,
            timestamp_s=round(ts, 2),
            timestamp_hms=hms,
            similarity=alert.similarity,
            confidence=alert.confidence,
            is_whisper=alert.is_whisper,
            lips_moving=alert.lip_state.is_speaking if alert.lip_state else None,
            lip_mar=alert.lip_state.mar if alert.lip_state else None,
            audio_file=audio_file,
            message=alert.message,
        )

        with self._lock:
            self._report.alerts.append(record)
            self._report.total_alerts += 1

        # Live console output
        print(f"  [{hms}] #{idx:03d} {alert.alert_type.value.upper()} "
              f"sim={alert.similarity:.3f} conf={alert.confidence:.3f} "
              f"{'(whisper)' if alert.is_whisper else ''}")


# ---------------------------------------------------------------------------

def _write_wav(audio: np.ndarray, path: str) -> None:
    if audio.dtype != np.int16:
        audio = (np.clip(audio.astype(np.float32), -1.0, 1.0) * 32_767).astype(np.int16)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())

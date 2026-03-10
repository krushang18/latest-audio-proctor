"""
Lip movement detection — MediaPipe Tasks API (0.10.14+).

MediaPipe 0.10.14+ removed the old `solutions` / `drawing_utils` modules.
This module uses the new Tasks-based FaceLandmarker instead.

On first run the 3 MB face_landmarker.task model is downloaded automatically
to models/face_landmarker.task.

Mouth Aspect Ratio (MAR):
    MAR = vertical_opening / mouth_width

Key landmarks (478-point mesh with iris, Tasks API):
    13  → upper lip centre
    14  → lower lip centre
    78  → left mouth corner
    308 → right mouth corner

MAR thresholds:
    > MAR_SPEAKING  → mouth is open
    > MAR_YAWN      → very wide (likely yawn)
    sustained MAR_YAWN for > YAWN_DURATION_S → classified as yawn, not speech

Dynamic check:
    Speech produces rapid MAR variation (std of recent frames > DYNAMIC_STD_MIN).
    A sustained open mouth (yawn, hand over mouth) does not pass this check.
"""

from __future__ import annotations
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.core.base_options import BaseOptions

# ── Model ────────────────────────────────────────────────────────────────────
_MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
               "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
_MODEL_PATH = Path("models/face_landmarker.task")

# ── Landmark indices ──────────────────────────────────────────────────────────
_TOP   = 13
_BOT   = 14
_LEFT  = 78
_RIGHT = 308

# Outer lip contour (closed polygon for drawing)
_LIP_OUTLINE = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146, 61,
]

# Face mesh connections (subset: contours only — cheaper to draw than full tessellation)
# These are the canonical MediaPipe face-oval + lips contour index pairs.
# We build them manually since drawing_utils is gone.
_FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
]

# ── Thresholds ────────────────────────────────────────────────────────────────
MAR_SPEAKING    = 0.05
MAR_YAWN        = 0.22
YAWN_DURATION_S = 1.5
DYNAMIC_STD_MIN = 0.010
HISTORY         = 30

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
_C_OVAL    = (50,  50,  50)
_C_STILL   = (150, 150, 150)
_C_SPEAK   = (0,   210,  0)
_C_YAWN    = (0,   140, 255)
_C_MAR     = (0,   230, 230)


@dataclass
class LipState:
    mar: float = 0.0
    is_open: bool = False
    is_speaking: bool = False
    is_yawning: bool = False
    face_detected: bool = False


def _download_model() -> None:
    _MODEL_PATH.parent.mkdir(exist_ok=True)
    print(f"[LipDetector] Downloading face_landmarker model (~3 MB)…")
    urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    print(f"[LipDetector] Model saved -> {_MODEL_PATH}")


class LipDetector:
    def __init__(self):
        if not _MODEL_PATH.exists():
            _download_model()

        opts = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(_MODEL_PATH)),
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = FaceLandmarker.create_from_options(opts)
        self._mar_history: deque[float] = deque(maxlen=HISTORY)
        self._yawn_start: float | None = None
        self._last_lm: list | None = None   # cached landmark list for draw

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray, timestamp: float) -> LipState:
        """
        frame     – BGR numpy array (OpenCV format)
        timestamp – seconds since session start (monotonic)
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_img)

        if not result.face_landmarks:
            self._last_lm = None
            return LipState(face_detected=False)

        lm = result.face_landmarks[0]          # NormalizedLandmark list
        self._last_lm = lm
        h, w = frame.shape[:2]

        top   = np.array([lm[_TOP].x * w,   lm[_TOP].y * h])
        bot   = np.array([lm[_BOT].x * w,   lm[_BOT].y * h])
        left  = np.array([lm[_LEFT].x * w,  lm[_LEFT].y * h])
        right = np.array([lm[_RIGHT].x * w, lm[_RIGHT].y * h])

        vertical   = float(np.linalg.norm(top - bot))
        horizontal = float(np.linalg.norm(left - right))
        mar = vertical / (horizontal + 1e-6)

        self._mar_history.append(mar)

        is_open     = mar > MAR_SPEAKING
        is_yawning  = self._update_yawn(mar, timestamp)
        is_dynamic  = self._is_dynamic()
        is_speaking = is_open and is_dynamic and not is_yawning

        return LipState(
            mar=round(mar, 4),
            is_open=is_open,
            is_speaking=is_speaking,
            is_yawning=is_yawning,
            face_detected=True,
        )

    def draw_overlay(self, frame: np.ndarray, state: LipState) -> np.ndarray:
        """Annotate frame with face oval, lip contour, MAR line and status text."""
        h, w = frame.shape[:2]

        if not state.face_detected:
            cv2.putText(frame, "No face detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            return frame

        lm = self._last_lm  # type: ignore[union-attr]

        # ── face oval (subtle) ───────────────────────────────────────────
        oval_pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in _FACE_OVAL]
        for i in range(len(oval_pts) - 1):
            cv2.line(frame, oval_pts[i], oval_pts[i + 1], _C_OVAL, 1)

        # ── lip contour coloured by state ────────────────────────────────
        lip_col = _C_YAWN if state.is_yawning else (_C_SPEAK if state.is_speaking else _C_STILL)
        lip_pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in _LIP_OUTLINE]
        for i in range(len(lip_pts) - 1):
            cv2.line(frame, lip_pts[i], lip_pts[i + 1], lip_col, 2)

        # ── MAR measurement line ─────────────────────────────────────────
        pt_top = (int(lm[_TOP].x * w), int(lm[_TOP].y * h))
        pt_bot = (int(lm[_BOT].x * w), int(lm[_BOT].y * h))
        cv2.line(frame, pt_top, pt_bot, _C_MAR, 2)
        cv2.circle(frame, pt_top, 3, _C_MAR, -1)
        cv2.circle(frame, pt_bot, 3, _C_MAR, -1)

        # ── status text ──────────────────────────────────────────────────
        label = "YAWN" if state.is_yawning else ("LIPS MOVING" if state.is_speaking else "STILL")
        cv2.putText(frame, f"MAR:{state.mar:.3f}  {label}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, lip_col, 2)
        return frame

    def release(self):
        self._landmarker.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_yawn(self, mar: float, ts: float) -> bool:
        if mar > MAR_YAWN:
            if self._yawn_start is None:
                self._yawn_start = ts
            elif ts - self._yawn_start >= YAWN_DURATION_S:
                return True
        else:
            self._yawn_start = None
        return False

    def _is_dynamic(self) -> bool:
        if len(self._mar_history) < 6:
            return False
        return float(np.std(list(self._mar_history)[-12:])) >= DYNAMIC_STD_MIN

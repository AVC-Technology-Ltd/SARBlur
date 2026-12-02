"""Face detection (YuNet) and face re-identification (SFace), both from OpenCV Zoo."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

try:  # silence OpenCV's DNN backend chatter
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:  # pragma: no cover
    pass

MODEL_NAME = "face_detection_yunet_2023mar.onnx"   # MIT
SFACE_NAME = "face_recognition_sface_2021dec.onnx"  # Apache 2.0


def model_path(name: str = MODEL_NAME) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    for candidate in (base / "sarblur" / "models" / name, Path(__file__).resolve().parent / "models" / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Model {name} not found")


class FaceDetector:
    """Detects faces in BGR frames.

    The score threshold is set lower than YuNet's usual 0.9 on purpose: for
    redaction a false positive (blurring a bag) is cheap, a miss is not.
    Small frames (typical D1/720p CCTV) are upscaled so distant faces are
    big enough for the detector.
    """

    def __init__(self, score_threshold: float = 0.6, nms_threshold: float = 0.3,
                 min_side: int = 1280, max_side: int = 1920):
        self.score_threshold = score_threshold
        self.min_side = min_side
        self.max_side = max_side
        self._net = cv2.FaceDetectorYN.create(str(model_path()), "", (320, 320),
                                              score_threshold, nms_threshold, 5000)
        self._size: tuple[int, int] | None = None

    def detect_rows(self, frame: np.ndarray) -> np.ndarray:
        """YuNet rows (x, y, w, h, 5 landmark pairs, score) in source-frame pixels."""
        h, w = frame.shape[:2]
        longest = max(h, w)
        scale = 1.0
        if longest < self.min_side:
            scale = self.min_side / longest
        elif longest > self.max_side:
            scale = self.max_side / longest
        img = frame
        if scale != 1.0:
            interp = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
            img = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=interp)
        size = (img.shape[1], img.shape[0])
        if size != self._size:
            self._net.setInputSize(size)
            self._size = size
        _, faces = self._net.detect(img)
        if faces is None:
            return np.zeros((0, 15), np.float32)
        faces = faces.astype(np.float32).copy()
        faces[:, :14] /= scale
        return faces

    def detect(self, frame: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        return [(float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[-1]))
                for r in self.detect_rows(frame)]


class FaceEmbedder:
    """Turns a detected face into a 128-number appearance signature (SFace).

    Used only to keep following the same person through a video when they are
    briefly hidden. Signatures stay in memory during detection and are never
    saved or compared across videos.
    """

    MIN_FACE = 20  # px; smaller faces give unreliable signatures

    def __init__(self):
        self._rec = cv2.FaceRecognizerSF.create(str(model_path(SFACE_NAME)), "")

    def embed(self, frame: np.ndarray, row: np.ndarray) -> np.ndarray | None:
        if row[2] < self.MIN_FACE or row[3] < self.MIN_FACE:
            return None
        try:
            crop = self._rec.alignCrop(frame, row)
            f = self._rec.feature(crop).astype(np.float32).ravel()
        except cv2.error:
            return None
        n = float(np.linalg.norm(f))
        return f / n if n > 0 else None

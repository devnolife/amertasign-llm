"""Wrapper deteksi tangan MediaPipe Tasks (HandLandmarker) untuk ingest gambar/video.

Dipakai bersama oleh ingest_images.py & ingest_videos.py.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models_mp" / "hand_landmarker.task"


def _to_hands(result) -> list[dict]:
    hands: list[dict] = []
    landmarks_list = getattr(result, "hand_landmarks", None) or []
    handedness_list = getattr(result, "handedness", None) or []
    for i, hand_landmarks in enumerate(landmarks_list):
        label = "Right"
        score = 1.0
        if i < len(handedness_list) and handedness_list[i]:
            label = handedness_list[i][0].category_name or "Right"
            score = float(handedness_list[i][0].score)
        hands.append(
            {
                "handedness": label,
                "score": score,
                "landmarks": [
                    {"x": lm.x, "y": lm.y, "z": getattr(lm, "z", 0.0)}
                    for lm in hand_landmarks
                ],
            }
        )
    return hands


class HandDetector:
    """Detektor tangan dengan beberapa level confidence fallback.

    Beberapa gambar/frame dataset publik agak sulit dideteksi pada confidence
    default. Untuk memaksimalkan jumlah sampel terpakai (tanpa ada kelas yang
    di-skip), detektor mencoba beberapa confidence & pra-proses (equalisasi
    histogram) sebelum menyerah pada satu frame.
    """

    def __init__(self, model_path: Path = MODEL_PATH):
        # Selalu memakai IMAGE mode (stateless per-frame), termasuk untuk frame
        # video: menghindari kerumitan/kerapuhan timestamp monotonic pada VIDEO
        # mode, karena urutan temporal sudah ditangani lewat resample_sequence.
        if not model_path.exists():
            raise SystemExit(f"Model tidak ditemukan: {model_path}")
        self._confidences = [0.5, 0.3, 0.15]
        self._detectors = [
            HandLandmarker.create_from_options(
                HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(model_path)),
                    running_mode=RunningMode.IMAGE,
                    num_hands=2,
                    min_hand_detection_confidence=c,
                    min_hand_presence_confidence=c,
                    min_tracking_confidence=c,
                )
            )
            for c in self._confidences
        ]

    def close(self) -> None:
        for d in self._detectors:
            d.close()

    @staticmethod
    def _equalize(bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def detect_bgr(self, bgr: np.ndarray) -> list[dict]:
        """Deteksi tangan pada gambar BGR (OpenCV). Coba beberapa varian sebelum menyerah."""
        import mediapipe as mp

        variants = [bgr, self._equalize(bgr)]
        for variant in variants:
            rgb = cv2.cvtColor(variant, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            for detector in self._detectors:
                result = detector.detect(mp_image)
                hands = _to_hands(result)
                if hands:
                    return hands
        return []

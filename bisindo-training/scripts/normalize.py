"""Normalisasi landmark tangan BISINDO menjadi vektor fitur.

Tujuan: membuat fitur yang invarian terhadap translasi & skala (posisi tangan di
frame dan jarak ke kamera) sehingga model lebih robust.

Skema fitur:
- Tiap tangan: 21 titik (x, y, z) digeser relatif ke wrist (titik 0), lalu
  diskalakan dengan jarak wrist -> middle_finger_mcp (titik 9). Hasil: vektor
  63 dimensi.
- BISINDO memakai dua tangan: slot [Left, Right] digabung -> 126 dimensi.
  Slot tangan yang tidak terdeteksi diisi nol.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

WRIST = 0
MIDDLE_FINGER_MCP = 9
NUM_LANDMARKS = 21
FEATURES_PER_HAND = NUM_LANDMARKS * 3  # 63
HAND_ORDER = ("Left", "Right")
MAX_HANDS = 2  # BISINDO: dua tangan
FEATURE_DIM = FEATURES_PER_HAND * MAX_HANDS  # 126


def _hand_to_array(landmarks: Sequence) -> np.ndarray:
    pts = np.empty((NUM_LANDMARKS, 3), dtype=np.float32)
    for i, lm in enumerate(landmarks):
        if isinstance(lm, dict):
            pts[i] = (lm["x"], lm["y"], lm.get("z", 0.0))
        else:
            pts[i] = (lm.x, lm.y, getattr(lm, "z", 0.0))
    return pts


def normalize_hand(landmarks: Sequence) -> np.ndarray:
    """Normalisasi satu tangan -> vektor fitur (63,)."""
    pts = _hand_to_array(landmarks)
    pts = pts - pts[WRIST]
    scale = np.linalg.norm(pts[MIDDLE_FINGER_MCP])
    if scale < 1e-6:
        scale = 1.0
    pts = pts / scale
    return pts.reshape(-1).astype(np.float32)


def frame_to_features(hands: Iterable) -> np.ndarray:
    """Gabungkan tangan-tangan dalam satu frame -> vektor fitur (126,).

    Slot terurut [Left, Right]; slot kosong diisi nol sehingga posisi relatif
    kedua tangan konsisten antar sampel.
    """
    slots = {name: np.zeros(FEATURES_PER_HAND, dtype=np.float32) for name in HAND_ORDER}
    for hand in hands:
        handedness = hand["handedness"] if isinstance(hand, dict) else hand.handedness
        landmarks = hand["landmarks"] if isinstance(hand, dict) else hand.landmarks
        if handedness in slots:
            slots[handedness] = normalize_hand(landmarks)
    ordered = [slots[name] for name in HAND_ORDER]
    return np.concatenate(ordered, axis=0)


def resample_sequence(seq: np.ndarray, length: int) -> np.ndarray:
    """Resample urutan (T, F) menjadi (length, F) via interpolasi linear."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2:
        raise ValueError("seq harus 2D (T, F)")
    t = seq.shape[0]
    if t == 0:
        return np.zeros((length, seq.shape[1] if seq.ndim == 2 else 0), dtype=np.float32)
    if t == length:
        return seq
    src = np.linspace(0.0, 1.0, num=t)
    dst = np.linspace(0.0, 1.0, num=length)
    out = np.empty((length, seq.shape[1]), dtype=np.float32)
    for j in range(seq.shape[1]):
        out[:, j] = np.interp(dst, src, seq[:, j])
    return out

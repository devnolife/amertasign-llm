"""Pembersih kualitas deteksi tangan sebelum masuk pipeline fitur.

Perbaikan hasil kalibrasi lapangan (webtest bisindo-training, Agu 2026):

1. "Tangan hantu": MediaPipe kadang mengembalikan DUA deteksi untuk tangan
   fisik yang sama (landmark berimpit). Akibatnya gestur 1 tangan ("3")
   terbaca sebagai gestur 2 tangan ("13"). Kalibrasi empiris pada dataset:
   pasangan hantu punya >=11 landmark berimpit (nearest-neighbor < 0.02)
   dan overlap bbox 0.31-0.77; pasangan 2 tangan sungguhan selalu 0 pada
   kedua metrik — margin sangat lebar, threshold aman.

2. Handedness ganda: dua tangan berlabel sama ("Right"+"Right") saling
   menimpa satu slot fitur [Left, Right] sehingga tangan ke-2 hilang
   ("11" terbaca "1"). Diperbaiki lewat posisi x rata-rata: pada citra
   non-mirror, tangan kanan pengguna tampil di sisi kiri gambar.

Fungsi menerima list tangan berbentuk dict ({handedness, score, landmarks})
maupun objek pydantic (HandLandmarks) dan mengembalikan tipe yang sama.
"""
from __future__ import annotations

from typing import Any

import numpy as np

# Tangan ke-2 dengan skor handedness rendah rawan hantu/bayangan.
MIN_SECOND_HAND_SCORE = 0.7
# >= N landmark dengan jarak nearest-neighbor < eps dianggap deteksi ganda.
_COINCIDENT_MIN = 5
_COINCIDENT_EPS = 0.02
# Overlap bbox relatif terhadap bbox terkecil.
_BBOX_OVERLAP_MIN = 0.25


def _get(hand: Any, attr: str, default=None):
    if isinstance(hand, dict):
        return hand.get(attr, default)
    return getattr(hand, attr, default)


def _set(hand: Any, attr: str, value) -> None:
    if isinstance(hand, dict):
        hand[attr] = value
    else:
        setattr(hand, attr, value)


def _xy(hand: Any) -> np.ndarray:
    return np.array(
        [[_get(lm, "x", 0.0), _get(lm, "y", 0.0)] for lm in _get(hand, "landmarks", [])],
        dtype=np.float32,
    )


def _is_phantom_pair(h1: Any, h2: Any) -> bool:
    """True bila dua deteksi kemungkinan besar tangan fisik yang sama."""
    A, B = _xy(h1), _xy(h2)
    if len(A) == 0 or len(B) == 0:
        return False
    dists = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    if int((dists.min(axis=1) < _COINCIDENT_EPS).sum()) >= _COINCIDENT_MIN:
        return True
    amin, amax = A.min(0), A.max(0)
    bmin, bmax = B.min(0), B.max(0)
    inter = max(0.0, float(min(amax[0], bmax[0]) - max(amin[0], bmin[0]))) * max(
        0.0, float(min(amax[1], bmax[1]) - max(amin[1], bmin[1]))
    )
    area_a = float((amax[0] - amin[0]) * (amax[1] - amin[1]))
    area_b = float((bmax[0] - bmin[0]) * (bmax[1] - bmin[1]))
    return inter / max(min(area_a, area_b), 1e-9) >= _BBOX_OVERLAP_MIN


def dedupe_phantom_hands(hands: list) -> list:
    """Buang deteksi ganda atas tangan yang sama; pertahankan skor tertinggi.

    Tangan ke-2 juga harus punya skor handedness >= MIN_SECOND_HAND_SCORE;
    deteksi confidence rendah yang tumpang tindih dengan wajah/bayangan
    kerap muncul sebagai "tangan" palsu.
    """
    if len(hands) <= 1:
        return list(hands)
    ordered = sorted(hands, key=lambda h: -float(_get(h, "score", 1.0)))
    kept: list = []
    for hand in ordered:
        if any(_is_phantom_pair(hand, k) for k in kept):
            continue
        if kept and float(_get(hand, "score", 1.0)) < MIN_SECOND_HAND_SCORE:
            continue
        kept.append(hand)
        if len(kept) == 2:
            break
    return kept


def fix_duplicate_handedness(hands: list) -> list:
    """Pastikan 2 tangan menempati slot handedness berbeda.

    Bila keduanya berlabel sama, slot [Left, Right] akan saling menimpa di
    frame_to_features dan tangan ke-2 hilang. Tentukan ulang dari posisi x.
    """
    if len(hands) == 2 and _get(hands[0], "handedness") == _get(hands[1], "handedness"):
        xs = [float(_xy(h)[:, 0].mean()) if len(_xy(h)) else 0.5 for h in hands]
        left_of_image = 0 if xs[0] < xs[1] else 1
        # citra non-mirror: sisi kiri gambar = tangan kanan pengguna
        _set(hands[left_of_image], "handedness", "Right")
        _set(hands[1 - left_of_image], "handedness", "Left")
    return hands


def clean_hands(hands: list) -> list:
    """Pipeline gabungan: dedupe tangan hantu lalu perbaiki slot handedness."""
    return fix_duplicate_handedness(dedupe_phantom_hands(list(hands)))

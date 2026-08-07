"""Tes pembersih kualitas deteksi tangan (hand_quality).

Guard untuk bug lapangan nyata (kalibrasi webtest bisindo-training):
- "3" terbaca "13" karena tangan hantu (deteksi ganda tangan yang sama).
- "11" terbaca "1" karena dua tangan berlabel handedness sama menimpa slot.
"""
from __future__ import annotations

import numpy as np

from app.ml.hand_quality import (
    MIN_SECOND_HAND_SCORE,
    clean_hands,
    dedupe_phantom_hands,
    fix_duplicate_handedness,
)
from app.ml.normalize import frame_to_features


def _hand(handedness: str, cx: float, cy: float, score: float = 0.99, seed: int = 0) -> dict:
    """Tangan sintetis berukuran ~0.2 di sekitar (cx, cy)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.08, 0.08, (21, 3)).astype("float32")
    pts[:, 0] += cx
    pts[:, 1] += cy
    pts[0] = [cx, cy + 0.1, 0.0]   # wrist
    pts[9] = [cx, cy - 0.05, 0.0]  # middle_mcp
    return {
        "handedness": handedness,
        "score": score,
        "landmarks": [{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in pts],
    }


def _phantom_of(hand: dict, jitter: float = 0.005, handedness: str | None = None) -> dict:
    """Deteksi ganda: landmark hampir identik dengan tangan sumber."""
    rng = np.random.default_rng(99)
    return {
        "handedness": handedness or ("Left" if hand["handedness"] == "Right" else "Right"),
        "score": 0.95,
        "landmarks": [
            {
                "x": lm["x"] + float(rng.uniform(-jitter, jitter)),
                "y": lm["y"] + float(rng.uniform(-jitter, jitter)),
                "z": lm["z"],
            }
            for lm in hand["landmarks"]
        ],
    }


def test_phantom_pair_deduped_to_one():
    # Regresi: "3" jangan jadi "13" — deteksi ganda harus dibuang.
    real = _hand("Right", 0.65, 0.6, seed=1)
    hands = dedupe_phantom_hands([real, _phantom_of(real)])
    assert len(hands) == 1


def test_real_two_hands_kept():
    # Dua tangan sungguhan (terpisah jauh) tidak boleh ikut terbuang.
    left = _hand("Left", 0.7, 0.55, seed=2)
    right = _hand("Right", 0.3, 0.55, seed=3)
    hands = dedupe_phantom_hands([left, right])
    assert len(hands) == 2


def test_low_score_second_hand_dropped():
    strong = _hand("Right", 0.3, 0.5, score=0.99, seed=4)
    weak = _hand("Left", 0.7, 0.5, score=MIN_SECOND_HAND_SCORE - 0.2, seed=5)
    hands = dedupe_phantom_hands([strong, weak])
    assert len(hands) == 1
    assert hands[0]["score"] == strong["score"]


def test_duplicate_handedness_reassigned_by_position():
    # Regresi: "11" jangan jadi "1" — dua tangan tak boleh menimpa satu slot.
    a = _hand("Right", 0.3, 0.5, seed=6)   # kiri gambar -> tangan kanan user
    b = _hand("Right", 0.7, 0.5, seed=7)   # kanan gambar -> tangan kiri user
    fixed = fix_duplicate_handedness([a, b])
    assert {h["handedness"] for h in fixed} == {"Left", "Right"}
    assert a["handedness"] == "Right"
    assert b["handedness"] == "Left"


def test_clean_hands_fills_both_feature_slots():
    # Ujung-ke-ujung: setelah clean, kedua slot fitur [Left, Right] terisi.
    a = _hand("Right", 0.3, 0.5, seed=8)
    b = _hand("Right", 0.7, 0.5, seed=9)
    feats = frame_to_features(clean_hands([a, b]), max_hands=2)
    left_slot, right_slot = feats[:63], feats[63:]
    assert np.linalg.norm(left_slot) > 0.0
    assert np.linalg.norm(right_slot) > 0.0


def test_clean_hands_single_hand_passthrough():
    only = _hand("Left", 0.5, 0.5, seed=10)
    hands = clean_hands([only])
    assert len(hands) == 1
    assert hands[0]["handedness"] == "Left"

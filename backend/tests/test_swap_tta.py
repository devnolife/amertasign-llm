"""Tes swap-TTA kata: invarian slot tangan saat inferensi (tanpa retraining).

Latar: model kata tidak pernah dilatih invarian tangan; slot tertukar
meruntuhkan akurasi 0,995 -> 0,116. Swap-TTA menghitung proba dua kali
(asli + slot ditukar) dan memakai varian dgn PD top-1 tertinggi.
"""
from __future__ import annotations

import numpy as np

from app.ml import registry
from app.ml.registry import _swap_hand_slots
from app.schemas.landmarks import HandLandmarks, Landmark, SequencePayload


def _hand(handedness: str, x: float = 0.25) -> HandLandmarks:
    return HandLandmarks(
        handedness=handedness,
        score=0.9,
        landmarks=[Landmark(x=x, y=0.5, z=0.0) for _ in range(21)],
    )


def test_swap_hand_slots_tukar_label_tanpa_ubah_landmark() -> None:
    """Label handedness bertukar; landmark & frame asli tidak tersentuh."""
    frames = [[_hand("Left"), _hand("Right", x=0.75)], []]
    swapped = _swap_hand_slots(frames)

    assert [h.handedness for h in swapped[0]] == ["Right", "Left"]
    assert swapped[1] == []
    assert swapped[0][0].landmarks[0].x == 0.25  # landmark tidak dicermin
    assert frames[0][0].handedness == "Left"  # sumber tidak termutasi


def test_predict_sequence_memilih_varian_pd_tertinggi(monkeypatch) -> None:
    """Bila varian slot-ditukar lebih yakin, distribusi itulah yang dipakai."""
    labels = ["Dengar", "Tuli"]

    def fake_proba(bundle, frames, max_hands):
        # Frame asli (slot Left) ragu; varian ditukar (Right) sangat yakin.
        if frames and frames[0] and frames[0][0].handedness == "Left":
            return np.array([0.52, 0.48]), labels
        return np.array([0.05, 0.95]), labels

    monkeypatch.setattr(
        registry, "_load_bundle", lambda mode, stage: {"type": "ensemble"}
    )
    monkeypatch.setattr(registry, "_ensemble_sequence_proba", fake_proba)
    # Spesialis dilewati: yang diuji di sini hanya pemilihan varian TTA.
    monkeypatch.setattr(registry, "refine_proba", lambda p, l, f, m: p)

    payload = SequencePayload(
        mode="BISINDO", stage="kata", frames=[[_hand("Left")]] * 8
    )
    result = registry.predict_sequence(payload)

    assert result.text == "Tuli"
    assert result.confidence >= 0.9


def test_predict_sequence_varian_asli_menang_bila_lebih_yakin(monkeypatch) -> None:
    """Kasus normal (orientasi sama dgn dataset) tidak boleh terganggu TTA."""
    labels = ["Makan", "Minum"]

    def fake_proba(bundle, frames, max_hands):
        if frames and frames[0] and frames[0][0].handedness == "Left":
            return np.array([0.97, 0.03]), labels
        return np.array([0.60, 0.40]), labels

    monkeypatch.setattr(
        registry, "_load_bundle", lambda mode, stage: {"type": "ensemble"}
    )
    monkeypatch.setattr(registry, "_ensemble_sequence_proba", fake_proba)
    monkeypatch.setattr(registry, "refine_proba", lambda p, l, f, m: p)

    payload = SequencePayload(
        mode="BISINDO", stage="kata", frames=[[_hand("Left")]] * 8
    )
    result = registry.predict_sequence(payload)

    assert result.text == "Makan"
    np.testing.assert_allclose(result.confidence, 0.97, atol=1e-6)

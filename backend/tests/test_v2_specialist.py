"""Tes fitur v2 (posisi global + velocity) dan gating spesialis klaster."""
from __future__ import annotations

import numpy as np

from app.ml import specialist as spec_mod
from app.ml.normalize import (
    FEATURE_DIM_V2,
    sequence_feature_matrix_v2,
    sequence_to_features_v2,
)
from app.ml.specialist import refine_proba


def _hand(x: float, y: float, handedness: str = "Right") -> dict:
    return {
        "handedness": handedness,
        "score": 0.99,
        "landmarks": [
            {"x": x + i * 0.001, "y": y + i * 0.001, "z": 0.0} for i in range(21)
        ],
    }


def test_v2_shape_and_anchor() -> None:
    frames = [[_hand(0.5, 0.5)], [_hand(0.6, 0.5)], [_hand(0.7, 0.5)]]
    seq = sequence_to_features_v2(frames)
    assert seq.shape == (3, FEATURE_DIM_V2)
    # Anchor = wrist frame pertama -> posisi frame-0 (slot Right, kolom 129..131) = 0.
    assert np.allclose(seq[0, 129:132], 0.0, atol=1e-6)
    # Frame ke-1 bergeser +0.1 pada x global.
    assert abs(seq[1, 129] - 0.1) < 1e-5


def test_v2_velocity_channels() -> None:
    frames = [[_hand(0.5, 0.5)], [_hand(0.6, 0.5)], [_hand(0.6, 0.7)]]
    seq = sequence_to_features_v2(frames)
    # Velocity frame-0 selalu 0; frame-1 dx=0.1; frame-2 dy=0.2 (slot Right: 135..137).
    assert np.allclose(seq[0, 132:138], 0.0)
    assert abs(seq[1, 135] - 0.1) < 1e-5
    assert abs(seq[2, 136] - 0.2) < 1e-5


def test_v2_empty_and_resample() -> None:
    assert sequence_to_features_v2([]).shape == (0, FEATURE_DIM_V2)
    mat = sequence_feature_matrix_v2([[_hand(0.4, 0.4)]] * 5, seq_len=16)
    assert mat.shape == (16, FEATURE_DIM_V2)


def test_refine_proba_confident_prediction_untouched(monkeypatch) -> None:
    """Confidence >= gate -> spesialis TIDAK dipanggil (jalur utama utuh)."""
    called = {"n": 0}
    monkeypatch.setattr(
        spec_mod, "specialist_for_label", lambda label: called.update(n=called["n"] + 1)
    )
    proba = np.array([0.9, 0.06, 0.04])
    out = refine_proba(proba, ["Dia", "Kita", "Makan"], frames=[], max_hands=2)
    assert out is proba and called["n"] == 0


def test_refine_proba_out_of_cluster_untouched(monkeypatch) -> None:
    """Label di luar klaster mana pun -> distribusi kembali persis sama."""
    monkeypatch.setattr(spec_mod, "specialist_for_label", lambda label: None)
    proba = np.array([0.5, 0.3, 0.2])
    out = refine_proba(proba, ["Makan", "Minum", "Halo"], frames=[], max_hands=2)
    assert out is proba


def test_refine_proba_redistributes_cluster_mass_only(monkeypatch) -> None:
    """Spesialis hanya membagi ulang massa klaster; label lain tak berubah."""
    fake_bundle = {"labels": ["Dia", "Kita", "Mereka"]}
    monkeypatch.setattr(
        spec_mod, "specialist_for_label",
        lambda label: fake_bundle if label in fake_bundle["labels"] else None,
    )
    monkeypatch.setattr(
        spec_mod, "gru_predict_proba",
        lambda bundle, frames, max_hands: np.array([0.1, 0.8, 0.1]),
    )
    labels = ["Dia", "Kita", "Mereka", "Makan"]
    proba = np.array([0.40, 0.15, 0.15, 0.30])  # top1=Dia 0.40 (< gate)
    out = refine_proba(proba, labels, frames=[], max_hands=2)
    # Massa klaster 0.70 dibagi ulang 0.1/0.8/0.1 -> Kita menang.
    assert labels[int(np.argmax(out))] == "Kita"
    np.testing.assert_allclose(out[3], 0.30)          # Makan tak tersentuh
    np.testing.assert_allclose(out[:3].sum(), 0.70)   # total klaster terjaga
    np.testing.assert_allclose(out.sum(), 1.0)

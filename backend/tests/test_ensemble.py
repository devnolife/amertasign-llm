"""Tes ensemble kata: penggabungan distribusi GRU+MLP per nama label."""
from __future__ import annotations

import numpy as np

from app.ml.registry import combine_probas


def test_combine_probas_union_and_weights() -> None:
    """Label sama tergabung berbobot; label unik memakai kontribusi sendiri."""
    gru_labels = ["Makan", "Minum"]
    gru_proba = np.array([0.9, 0.1])
    mlp_labels = ["Makan", "10"]  # MLP kata lama masih memuat kelas digit
    mlp_proba = np.array([0.6, 0.4])

    proba, labels = combine_probas(
        gru_proba, gru_labels, mlp_proba, mlp_labels, w_gru=0.7, w_mlp=0.3
    )
    scores = dict(zip(labels, proba))

    np.testing.assert_allclose(scores["Makan"], 0.7 * 0.9 + 0.3 * 0.6)
    np.testing.assert_allclose(scores["Minum"], 0.7 * 0.1)
    np.testing.assert_allclose(scores["10"], 0.3 * 0.4)
    # Total massa = w_gru + w_mlp karena tiap softmax berjumlah 1.
    np.testing.assert_allclose(proba.sum(), 1.0)


def test_combine_probas_winner_stays_top() -> None:
    """Prediksi GRU yang kuat tidak boleh kalah oleh label unik MLP."""
    proba, labels = combine_probas(
        np.array([0.95, 0.05]), ["Halo", "Apa"],
        np.array([1.0]), ["19"],
    )
    best = labels[int(np.argmax(proba))]
    assert best == "Halo"

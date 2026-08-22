"""Tes ambang khusus stage kata + perekam payload live (diagnosis E4).

Latar: 11 kata "tidak terdeteksi" pada uji live Ronde 4 padahal model benar
dgn PD 0.99 di landmark dataset. Gejala cocok dgn prediksi benar yang PD-nya
jatuh di bawah min_confidence 0.6 lalu disembunyikan. Stage kata kini memakai
ambang sendiri (min_confidence_kata), stage lain tidak berubah.
"""
from __future__ import annotations

import json

import numpy as np

from app.config import settings
from app.ml.registry import _result_from_proba


def _proba(best: float, n: int = 5) -> np.ndarray:
    sisa = (1.0 - best) / (n - 1)
    return np.array([best] + [sisa] * (n - 1))


LABELS = ["Kuning", "Ingat", "Air", "Tuli", "Halo"]


def test_kata_lolos_dengan_pd_di_bawah_060():
    """PD 0.5 pada stage kata kini TAMPIL (dulu disembunyikan ambang 0.6)."""
    res = _result_from_proba(_proba(0.50), LABELS, "BISINDO", "kata", 3)
    assert res.text == "Kuning"
    assert res.note is None


def test_kata_tetap_tertahan_di_bawah_ambang_kata():
    res = _result_from_proba(_proba(0.30), LABELS, "BISINDO", "kata", 3)
    assert res.text == ""
    assert res.note is not None


def test_stage_lain_tetap_ambang_lama():
    """Abjad/angka tidak berubah: PD 0.5 tetap disembunyikan (ambang 0.6)."""
    res = _result_from_proba(_proba(0.50), LABELS, "BISINDO", "abjad", 3)
    assert res.text == ""
    assert res.note is not None


def test_perekam_payload_menulis_json(tmp_path, monkeypatch):
    from app.ml.live_recorder import record_kata_payload
    from app.schemas.landmarks import (
        Candidate,
        HandLandmarks,
        RecognitionResult,
        SequencePayload,
    )

    monkeypatch.setattr(settings, "record_kata_payloads", True)
    monkeypatch.setattr(settings, "data_dir", tmp_path)

    hand = HandLandmarks(
        handedness="Right",
        landmarks=[{"x": 0.5, "y": 0.5, "z": 0.0} for _ in range(21)],
    )
    payload = SequencePayload(mode="BISINDO", stage="kata", frames=[[hand], [hand]])
    result = RecognitionResult(
        text="Kuning",
        confidence=0.55,
        candidates=[Candidate(label="Kuning", confidence=0.55, kind=None)],
        mode="BISINDO",
        stage="kata",
        model_loaded=True,
    )
    record_kata_payload(payload, result)

    files = list((tmp_path / "live_payloads").glob("kata_*_Kuning.json"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text(encoding="utf-8"))
    assert rec["n_frames"] == 2
    assert rec["result"]["text"] == "Kuning"
    assert len(rec["frames"][0][0]["landmarks"]) == 21


def test_perekam_mati_secara_default(tmp_path, monkeypatch):
    from app.ml.live_recorder import record_kata_payload
    from app.schemas.landmarks import Candidate, RecognitionResult, SequencePayload

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    payload = SequencePayload(mode="BISINDO", stage="kata", frames=[])
    result = RecognitionResult(
        text="",
        confidence=0.0,
        candidates=[],
        mode="BISINDO",
        stage="kata",
        model_loaded=True,
    )
    record_kata_payload(payload, result)
    assert not (tmp_path / "live_payloads").exists()

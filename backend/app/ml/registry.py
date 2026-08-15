"""Registry & predictor model pengenalan.

Memuat model per kombinasi (mode, stage) dari MODELS_DIR bila tersedia.
Konvensi nama file: "{mode}_{stage}.joblib" (mis. SIBI_abjad.joblib).

Bundle model (disimpan via joblib) berupa dict:
    {
        "clf": estimator sklearn (punya predict_proba),
        "labels": list[str],
        "max_hands": int,
        "mode": str,
        "stage": str,
    }

Selama belum ada model terlatih (Fase 0/1), predictor mengembalikan stub
(model_loaded=False) sehingga pipeline end-to-end tetap dapat diuji.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from app.config import settings
from app.ml.hand_hints import expected_hands, hand_hint
from app.ml.hand_hints import reload_rules as reload_hand_rules
from app.ml.hand_quality import clean_hands
from app.ml.normalize import (
    frame_to_features,
    max_hands_for_mode,
    sequence_feature_vector,
)
from app.schemas.landmarks import (
    Candidate,
    FramePayload,
    RecognitionResult,
    SequencePayload,
)

_lock = threading.Lock()
_cache: dict[str, Optional[dict]] = {}


def _model_path(mode: str, stage: str) -> Path:
    return settings.models_dir / f"{mode}_{stage}.joblib"


def _load_bundle(mode: str, stage: str) -> Optional[dict]:
    key = f"{mode}_{stage}"
    if key in _cache:
        return _cache[key]
    with _lock:
        if key in _cache:
            return _cache[key]
        path = _model_path(mode, stage)
        bundle = joblib.load(path) if path.exists() else None
        _cache[key] = bundle
        return bundle


def reload_models() -> None:
    """Kosongkan cache agar model terbaru dimuat ulang (dipakai setelah training)."""
    with _lock:
        _cache.clear()
    reload_hand_rules()


def predict_frame(payload: FramePayload, top_k: int = 3) -> RecognitionResult:
    """Prediksi label dari satu frame (gestur statis, mis. abjad)."""
    bundle = _load_bundle(payload.mode, payload.stage)

    if bundle is None:
        return RecognitionResult(
            text="",
            confidence=0.0,
            mode=payload.mode,
            stage=payload.stage,
            model_loaded=False,
            note="Model belum dilatih untuk kombinasi ini. Kumpulkan data & latih (Fase 2-3).",
        )

    if not payload.hands:
        return RecognitionResult(
            text="",
            confidence=0.0,
            mode=payload.mode,
            stage=payload.stage,
            model_loaded=True,
            note="Tidak ada tangan terdeteksi.",
        )

    max_hands = bundle.get("max_hands", max_hands_for_mode(payload.mode))
    # Landmark kiriman klien belum tentu bersih: buang tangan hantu &
    # perbaiki handedness ganda (deteksi server sudah bersih dari sumbernya).
    hands = clean_hands(list(payload.hands))
    features = frame_to_features(hands, max_hands=max_hands).reshape(1, -1)
    return _predict_with_bundle(
        bundle, features, payload.mode, payload.stage, top_k, hands_detected=len(hands)
    )


def kind_for_label(stage: str, label: str) -> Optional[str]:
    """Jenis label berdasarkan model/kelas asalnya (bukan tebakan klien).

    Model "abjad" hanya berisi kelas huruf, model "angka" hanya kelas digit;
    pada model "kata", kelas angka memakai label digit ("1".."19") dan sisanya
    kelas kata.
    """
    if stage == "abjad":
        return "huruf"
    if stage == "angka":
        return "angka"
    if stage == "kata":
        return "angka" if label.isdigit() else "kata"
    return None


def predict_frame_labels(
    mode: str, stage: str, frames: list
) -> Optional[list[tuple[Optional[str], float]]]:
    """Label top-1 per frame dengan SATU panggilan predict_proba (untuk segmentasi).

    Mengembalikan (label, confidence) per frame; frame tanpa tangan -> (None, 0.0).
    None bila model belum tersedia.
    """
    bundle = _load_bundle(mode, stage)
    if bundle is None:
        return None
    max_hands = bundle.get("max_hands", max_hands_for_mode(mode))
    clf, labels = bundle["clf"], bundle["labels"]

    results: list[tuple[Optional[str], float]] = [(None, 0.0)] * len(frames)
    features: list[np.ndarray] = []
    indices: list[int] = []
    for i, hands in enumerate(frames):
        if hands:
            features.append(
                frame_to_features(clean_hands(list(hands)), max_hands=max_hands)
            )
            indices.append(i)
    if not features:
        return results
    proba = clf.predict_proba(np.stack(features))
    best = np.argmax(proba, axis=1)
    for row, frame_index in enumerate(indices):
        label_index = int(best[row])
        results[frame_index] = (
            str(labels[label_index]),
            float(proba[row, label_index]),
        )
    return results


def _predict_with_bundle(
    bundle: dict,
    features: np.ndarray,
    mode: str,
    stage: str,
    top_k: int,
    hands_detected: Optional[int] = None,
) -> RecognitionResult:
    clf = bundle["clf"]
    labels = bundle["labels"]
    proba = clf.predict_proba(features)[0]
    order = np.argsort(proba)[::-1][:top_k]
    candidates = [
        Candidate(
            label=str(labels[i]),
            confidence=float(proba[i]),
            kind=kind_for_label(stage, str(labels[i])),
        )
        for i in order
    ]

    best = candidates[0]
    passed = best.confidence >= settings.min_confidence
    # Hint jumlah tangan: murni bantuan UX, tidak mengubah model/threshold.
    expected = expected_hands(mode, stage, best.label)
    hint = (
        hand_hint(expected, hands_detected, best.label)
        if hands_detected is not None
        else None
    )
    return RecognitionResult(
        text=best.label if passed else "",
        kind=best.kind if passed else None,
        confidence=best.confidence,
        candidates=candidates,
        mode=mode,
        stage=stage,
        model_loaded=True,
        note=None if passed else "Isyarat belum dikenali, coba ulangi.",
        hands_detected=hands_detected,
        expected_hands=expected,
        hand_hint=hint,
    )


def predict_sequence(payload: SequencePayload, top_k: int = 3) -> RecognitionResult:
    """Prediksi label dari urutan frame (gestur dinamis, mis. kata)."""
    bundle = _load_bundle(payload.mode, payload.stage)

    if bundle is None:
        return RecognitionResult(
            text="",
            confidence=0.0,
            mode=payload.mode,
            stage=payload.stage,
            model_loaded=False,
            note="Model kata belum dilatih. Kumpulkan urutan & latih (Fase 4).",
        )

    if not payload.frames:
        return RecognitionResult(
            text="",
            confidence=0.0,
            mode=payload.mode,
            stage=payload.stage,
            model_loaded=True,
            note="Urutan kosong.",
        )

    max_hands = bundle.get("max_hands", max_hands_for_mode(payload.mode))
    seq_len = bundle.get("seq_len", 16)
    cleaned_frames = [clean_hands(list(frame)) for frame in payload.frames]
    features = sequence_feature_vector(
        cleaned_frames, max_hands=max_hands, seq_len=seq_len
    ).reshape(1, -1)
    detected = max((len(frame) for frame in cleaned_frames), default=0)
    return _predict_with_bundle(
        bundle, features, payload.mode, payload.stage, top_k, hands_detected=detected
    )

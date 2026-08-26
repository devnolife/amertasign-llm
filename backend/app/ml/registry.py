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

Khusus stage "kata": bila tersedia "{mode}_kata_gru.pt" (BiGRU PyTorch, akurasi
lebih tinggi dari MLP) DAN torch terpasang, model GRU dipakai; selain itu
fallback ke MLP joblib. Stage huruf (abjad) & angka tetap memakai MLP.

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
from app.ml.gru_kata import gru_predict_proba, load_gru_bundle
from app.ml.hand_quality import clean_hands
from app.ml.live_recorder import record_kata_payload
from app.ml.normalize import (
    frame_to_features,
    max_hands_for_mode,
    mirror_frame_features,
    sequence_feature_vector,
    sequence_feature_vector_v2,
)
from app.ml.specialist import refine_proba, reload_specialists
from app.schemas.landmarks import (
    Candidate,
    FramePayload,
    RecognitionResult,
    SequencePayload,
)

_lock = threading.Lock()
_cache: dict[str, Optional[dict]] = {}

# Bobot ensemble kata: GRU dominan (val acc 97,5-97,9% vs MLP 95,4%).
_ENSEMBLE_W_GRU = 0.7
_ENSEMBLE_W_MLP = 0.3

# Stage yang memakai model frame tunggal (MLP) dan karenanya bisa dibantu
# Mirror-TTA. Stage "kata" TIDAK termasuk: fiturnya vektor sekuens dan sudah
# ditangani Swap-TTA di predict_sequence.
_STATIS_STAGES = ("abjad", "angka", "statis")

# Orientasi cermin dipakai bila SKOR ORIENTASI unggul sebesar margin ini.
# Skor = kestabilan label antar-frame x rata-rata PD label modal. Kestabilan
# saja tidak cukup: pada gestur ANGKA yang ditahan diam, orientasi salah pun
# menghasilkan label konsisten sepanjang video. Confidence saja juga tidak
# cukup: orientasi salah tetap memberi PD 0,87-1,00 (salah dengan yakin).
# Hasil sapu parameter 26 Agu (52 video huruf + 28 video angka, tiap video
# diuji dalam 2 orientasi):
#                       huruf asli/cermin     angka asli/cermin
#   tanpa TTA           0,923 / 0,519         1,000 / 0,179
#   kestabilan  (0,03)  0,904 / 0,865         0,964 / 0,464
#   stabil x PD (0,03)  0,904 / 0,846         0,964 / 0,750   <- huruf
#   stabil x PD (0,01)  (tidak diuji utk huruf) 0,964 / 0,821  <- angka
# Margin per stage: digit BISINDO ditahan DIAM sehingga skor kestabilan kedua
# orientasi nyaris seri — angka butuh margin lebih tipis agar cermin terpilih;
# huruf punya fase transisi yang membedakan orientasi, 0,03 tetap terbaik.
# Augmentasi cermin saat TRAINING angka justru DILARANG: cermin antar kelas
# saling tabrak (cermin "13"="7", "2"="3", "5"="10"), terbukti val turun
# 0,931 -> 0,907 saat dicoba 26 Agu. Bukti: hasil_sapu_mirror4.json +
# hasil_sapu_mirror_angka4.json + logs/retrain-angka-cermin.log.
_MIRROR_MARGIN = 0.03
_MIRROR_MARGIN_STAGE = {"angka": 0.01}


def _kestabilan(proba: np.ndarray) -> float:
    """Rasio frame yang label top-1-nya sama dengan label terbanyak.

    Orientasi yang benar menghasilkan label yang konsisten sepanjang pose
    ditahan; orientasi yang salah lebih sering berpindah-pindah label.
    (Fungsi murni — diuji unit test.)
    """
    if proba.size == 0:
        return 0.0
    top = np.argmax(proba, axis=1)
    _, counts = np.unique(top, return_counts=True)
    return float(counts.max() / len(top))


def _skor_orientasi(proba: np.ndarray) -> float:
    """Kestabilan label x rata-rata PD pada frame berlabel modal.

    Menggabungkan dua sinyal yang masing-masing bisa ditipu: kestabilan buta
    pada pose diam, confidence buta pada "salah dengan yakin".
    """
    if proba.size == 0:
        return 0.0
    top = np.argmax(proba, axis=1)
    vals, counts = np.unique(top, return_counts=True)
    modal = vals[int(np.argmax(counts))]
    pilih = top == modal
    stabil = float(pilih.mean())
    pd_modal = float(proba[pilih].max(axis=1).mean())
    return stabil * pd_modal


def _mirror_tta_proba(
    clf, features: np.ndarray, max_hands: int, margin: float = _MIRROR_MARGIN
) -> np.ndarray:
    """Proba untuk SATU rekaman, memilih orientasi asli atau cerminnya.

    Model huruf/angka tidak pernah dilatih invarian pencerminan: rekaman
    ter-mirror (kamera depan HP / pengguna kidal) membuatnya salah DENGAN
    YAKIN, bukan ragu, sehingga tidak tersaring ambang confidence.

    Keputusan diambil SEKALI untuk seluruh rekaman — sebuah video seluruhnya
    tercermin atau seluruhnya tidak. Memilih per frame terbukti memunculkan
    huruf hantu baru karena frame transisi ikut menguat.
    """
    proba = clf.predict_proba(features)
    try:
        cermin = clf.predict_proba(mirror_frame_features(features, max_hands))
    except (ValueError, TypeError):
        # Lebar fitur tak terduga (mis. bundle lama) -> perilaku lama.
        return proba
    if cermin.shape != proba.shape:
        return proba
    if _skor_orientasi(cermin) - _skor_orientasi(proba) > margin:
        return cermin
    return proba


def _frame_proba(
    clf,
    features: np.ndarray,
    stage: str,
    max_hands: int,
    urutan: bool = False,
) -> np.ndarray:
    """predict_proba stage frame tunggal; Mirror-TTA hanya untuk urutan frame.

    `urutan=True` dipakai jalur VIDEO, yang mengirim seluruh frame sekaligus
    sehingga kestabilan antar-frame bisa dihitung. Jalur live (satu frame per
    panggilan) tidak memakai Mirror-TTA: tanpa konteks antar-frame, keputusan
    hanya bisa bersandar pada confidence, dan itu terbukti tidak dapat
    dipercaya untuk soal pencerminan.
    """
    if urutan and settings.mirror_tta_statis and stage in _STATIS_STAGES:
        return _mirror_tta_proba(
            clf,
            features,
            max_hands,
            _MIRROR_MARGIN_STAGE.get(stage, _MIRROR_MARGIN),
        )
    return clf.predict_proba(features)


def _model_path(mode: str, stage: str) -> Path:
    return settings.models_dir / f"{mode}_{stage}.joblib"


def _gru_model_path(mode: str) -> Path:
    return settings.models_dir / f"{mode}_kata_gru.pt"


def _kata_pair(mode: str) -> tuple[Optional[dict], Optional[dict]]:
    """Pasangan (gru, mlp) utk stage kata: prioritas berkas v2, fallback v1.

    Berkas v2 ({mode}_kata_gru_v2.pt + {mode}_kata_v2.joblib) memakai fitur
    138-dim (posisi global + velocity). Pasangan TIDAK dicampur antar versi:
    v2 dipakai hanya bila KEDUA berkas v2 ada (atau salah satu tanpa padanan
    v1); selain itu jatuh ke pasangan v1 (perilaku sekarang).
    """
    gru_v2 = load_gru_bundle(settings.models_dir / f"{mode}_kata_gru_v2.pt")
    mlp_v2_path = settings.models_dir / f"{mode}_kata_v2.joblib"
    mlp_v2 = joblib.load(mlp_v2_path) if mlp_v2_path.exists() else None
    if gru_v2 is not None or mlp_v2 is not None:
        return gru_v2, mlp_v2

    gru = load_gru_bundle(_gru_model_path(mode))
    path = _model_path(mode, "kata")
    mlp = joblib.load(path) if path.exists() else None
    return gru, mlp


def _load_bundle(mode: str, stage: str) -> Optional[dict]:
    key = f"{mode}_{stage}"
    if key in _cache:
        return _cache[key]
    with _lock:
        if key in _cache:
            return _cache[key]
        bundle = None
        if stage == "kata":
            # GRU (.pt) + MLP (.joblib) digabung (weighted) bila keduanya ada;
            # satu saja -> model itu sendiri; GRU None bila torch tak terpasang.
            gru, mlp = _kata_pair(mode)
            if gru is not None and mlp is not None:
                bundle = {
                    "type": "ensemble",
                    "gru": gru,
                    "mlp": mlp,
                    "max_hands": gru.get("max_hands", 2),
                }
            else:
                bundle = gru or mlp
        if bundle is None:
            path = _model_path(mode, stage)
            bundle = joblib.load(path) if path.exists() else None
        _cache[key] = bundle
        return bundle


def reload_models() -> None:
    """Kosongkan cache agar model terbaru dimuat ulang (dipakai setelah training)."""
    with _lock:
        _cache.clear()
    reload_specialists()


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
        bundle, features, payload.mode, payload.stage, top_k, max_hands
    )


def kind_for_label(stage: str, label: str) -> Optional[str]:
    """Jenis label berdasarkan model/kelas asalnya (bukan tebakan klien).

    Model "abjad" hanya berisi kelas huruf, model "angka" hanya kelas angka.
    Model "statis" memuat keduanya, jadi jenisnya ditentukan dari bentuk label.
    Pada model "kata", kelas angka memakai label digit ("1".."19") dan sisanya
    kelas kata — masih berlaku untuk SIBI_kata yang memuat digit.
    """
    if stage == "abjad":
        return "huruf"
    if stage == "angka":
        return "angka"
    if stage == "statis":
        return "angka" if label.isdigit() else "huruf"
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
    if bundle is None or "clf" not in bundle:
        # GRU/ensemble adalah model sekuens: tidak mendukung prediksi per-frame.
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
    # Satu keputusan orientasi untuk seluruh urutan (lihat _mirror_tta_proba).
    proba = _frame_proba(clf, np.stack(features), stage, max_hands, urutan=True)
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
    max_hands: int | None = None,
) -> RecognitionResult:
    clf = bundle["clf"]
    labels = bundle["labels"]
    if max_hands is None:
        max_hands = bundle.get("max_hands", max_hands_for_mode(mode))
    proba = _frame_proba(clf, features, stage, max_hands)[0]
    return _result_from_proba(proba, labels, mode, stage, top_k)


def _result_from_proba(
    proba: np.ndarray,
    labels: list,
    mode: str,
    stage: str,
    top_k: int,
) -> RecognitionResult:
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
    # Stage kata memakai ambang lebih rendah (63 kelas + spesialis/TTA
    # meratakan distribusi -> PD benar bisa jatuh di bawah 0.6; lihat E4).
    threshold = (
        settings.min_confidence_kata if stage == "kata" else settings.min_confidence
    )
    passed = best.confidence >= threshold
    return RecognitionResult(
        text=best.label if passed else "",
        kind=best.kind if passed else None,
        confidence=best.confidence,
        candidates=candidates,
        mode=mode,
        stage=stage,
        model_loaded=True,
        note=None if passed else "Isyarat belum dikenali, coba ulangi.",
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
    cleaned_frames = [clean_hands(list(frame)) for frame in payload.frames]

    if bundle.get("type") in ("ensemble", "gru"):
        # Swap-TTA: model kata tidak pernah dilatih invarian slot tangan —
        # slot tertukar meruntuhkan akurasi 0,995 -> 0,116 padahal PD tetap
        # tinggi (bukti: training-augmented/scripts_diag/uji_swap_tta.py).
        # Proba dihitung dua kali (frame apa adanya + label handedness
        # ditukar) lalu dipakai varian dgn PD top-1 tertinggi. Dilakukan
        # SEBELUM refine_proba supaya spesialis menerima orientasi benar.
        proba, labels = _sequence_proba(bundle, cleaned_frames, max_hands)
        swapped = _swap_hand_slots(cleaned_frames)
        swap_proba, _ = _sequence_proba(bundle, swapped, max_hands)
        if float(swap_proba.max()) > float(proba.max()):
            proba, cleaned_frames = swap_proba, swapped
        proba = refine_proba(proba, labels, cleaned_frames, max_hands)
        result = _result_from_proba(proba, labels, payload.mode, payload.stage, top_k)
        record_kata_payload(payload, result)
        return result

    features = _mlp_sequence_features(bundle, cleaned_frames, max_hands).reshape(1, -1)
    return _predict_with_bundle(
        bundle, features, payload.mode, payload.stage, top_k
    )


def _mlp_sequence_features(bundle: dict, cleaned_frames: list, max_hands: int):
    """Vektor fitur datar utk MLP kata, mengikuti feature_version bundle."""
    seq_len = bundle.get("seq_len", 16)
    if bundle.get("feature_version", 1) >= 2:
        return sequence_feature_vector_v2(cleaned_frames, seq_len=seq_len)
    return sequence_feature_vector(
        cleaned_frames,
        max_hands=bundle.get("max_hands", max_hands),
        seq_len=seq_len,
    )


def combine_probas(
    gru_proba: np.ndarray,
    gru_labels: list,
    mlp_proba: np.ndarray,
    mlp_labels: list,
    w_gru: float = _ENSEMBLE_W_GRU,
    w_mlp: float = _ENSEMBLE_W_MLP,
) -> tuple[np.ndarray, list[str]]:
    """Gabungkan dua distribusi per NAMA label (union).

    Label yang hanya ada di satu model memakai kontribusi model itu saja —
    set kelas GRU (63) dan MLP kata (64, masih memuat digit) tidak identik.
    (Fungsi murni — diuji unit test.)
    """
    scores: dict[str, float] = {}
    for label, p in zip(gru_labels, gru_proba):
        scores[str(label)] = scores.get(str(label), 0.0) + w_gru * float(p)
    for label, p in zip(mlp_labels, mlp_proba):
        scores[str(label)] = scores.get(str(label), 0.0) + w_mlp * float(p)
    labels = list(scores.keys())
    return np.array([scores[label] for label in labels], dtype=np.float64), labels


def _ensemble_sequence_proba(
    bundle: dict, cleaned_frames: list, max_hands: int
) -> tuple[np.ndarray, list[str]]:
    """Probabilitas gabungan GRU+MLP untuk satu urutan frame."""
    gru = bundle["gru"]
    mlp = bundle["mlp"]
    gru_proba = gru_predict_proba(gru, cleaned_frames, max_hands=max_hands)
    mlp_features = _mlp_sequence_features(mlp, cleaned_frames, max_hands).reshape(1, -1)
    mlp_proba = mlp["clf"].predict_proba(mlp_features)[0]
    return combine_probas(gru_proba, gru["labels"], mlp_proba, mlp["labels"])


_HANDEDNESS_SWAP = {"Left": "Right", "Right": "Left"}


def _swap_hand_slots(frames: list) -> list:
    """Salinan frame dgn label handedness ditukar Left<->Right.

    Landmark TIDAK diubah — hanya penempatan slot fitur yang berpindah,
    meniru pengguna yang tangan dominannya berbeda dari peraga dataset
    (atau handedness MediaPipe yang terbalik).
    """
    return [
        [
            hand.model_copy(
                update={
                    "handedness": _HANDEDNESS_SWAP.get(
                        hand.handedness, hand.handedness
                    )
                }
            )
            for hand in hands
        ]
        for hands in frames
    ]


def _sequence_proba(
    bundle: dict, frames: list, max_hands: int
) -> tuple[np.ndarray, list]:
    """Distribusi probabilitas urutan utk bundle kata (ensemble atau GRU)."""
    if bundle.get("type") == "ensemble":
        return _ensemble_sequence_proba(bundle, frames, max_hands)
    # Jalur GRU murni: sekuens 2D (seq_len, F) tanpa flatten.
    return gru_predict_proba(bundle, frames, max_hands=max_hands), bundle["labels"]

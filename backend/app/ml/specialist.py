"""Spesialis klaster kata — pemutus kebingungan antar kata bergerak-mirip.

Kata seperti Dia/Kalian/Kita/Mereka (menunjuk) atau Dengar/Tuli/Ingat (area
kepala) kerap saling tertukar pada model utama. Modul ini memuat model GRU
mini per klaster (dilatih HANYA pada anggota klaster, fitur v2 138-dim) dan
dipanggil registry SETELAH prediksi utama, HANYA bila:

    top-1 utama ∈ klaster  DAN  confidence < ambang (default 0.85)

sehingga 47+ kata di luar klaster TIDAK PERNAH melewati jalur ini — perilaku
mereka dijamin identik dengan sebelum modul ini ada. Tanpa berkas spesialis
(models/BISINDO_kata_spec_*.pt) seluruh modul menjadi no-op.

Format checkpoint spesialis (torch.save dict):
    model_state, labels (anggota klaster), feature_dim=138, feature_version=2,
    seq_len, hidden_dim, num_layers, mean, std, cluster_name, arch="bigru".
"""
from __future__ import annotations

import threading
from typing import Optional

import numpy as np

from app.config import settings
from app.ml.gru_kata import TORCH_AVAILABLE, gru_predict_proba, load_gru_bundle

# Spesialis hanya dipanggil bila model utama ragu; di atas ambang ini hasil
# utama dianggap final (mencegah spesialis mengutak-atik prediksi yang yakin).
SPECIALIST_CONFIDENCE_GATE = 0.85

_lock = threading.Lock()
_cache: Optional[list] = None  # list bundle spesialis; None = belum dipindai


def _scan() -> list:
    """Muat semua BISINDO_kata_spec_*.pt di MODELS_DIR (sekali, di-cache)."""
    if not TORCH_AVAILABLE:
        return []
    bundles = []
    for path in sorted(settings.models_dir.glob("BISINDO_kata_spec_*.pt")):
        bundle = load_gru_bundle(path)
        if bundle and len(bundle.get("labels", [])) >= 2:
            bundles.append(bundle)
    return bundles


def get_specialists() -> list:
    global _cache
    if _cache is None:
        with _lock:
            if _cache is None:
                _cache = _scan()
    return _cache


def reload_specialists() -> None:
    """Kosongkan cache (dipanggil registry.reload_models)."""
    global _cache
    with _lock:
        _cache = None


def specialist_for_label(label: str) -> Optional[dict]:
    for bundle in get_specialists():
        if label in bundle["labels"]:
            return bundle
    return None


def refine_proba(
    proba: np.ndarray,
    labels: list,
    frames: list,
    max_hands: int,
    gate: float = SPECIALIST_CONFIDENCE_GATE,
) -> np.ndarray:
    """Perhalus distribusi utama memakai spesialis klaster (bila layak).

    Massa probabilitas anggota klaster pada distribusi utama dipertahankan
    totalnya, lalu DIBAGI ULANG menurut keputusan spesialis. Label di luar
    klaster tidak berubah sama sekali — total distribusi tetap 1.
    """
    if not labels or proba.size == 0:
        return proba
    top = int(np.argmax(proba))
    top_label = str(labels[top])
    confidence = float(proba[top])
    if confidence >= gate:
        return proba

    bundle = specialist_for_label(top_label)
    if bundle is None:
        return proba

    cluster = [str(x) for x in bundle["labels"]]
    index_of = {str(label): i for i, label in enumerate(labels)}
    member_idx = [index_of[c] for c in cluster if c in index_of]
    if len(member_idx) < 2:
        return proba

    spec_proba = gru_predict_proba(bundle, frames, max_hands=max_hands)
    mass = float(sum(proba[i] for i in member_idx))
    refined = proba.astype(np.float64).copy()
    for c, p in zip(cluster, spec_proba):
        i = index_of.get(c)
        if i is not None:
            refined[i] = mass * float(p)
    return refined

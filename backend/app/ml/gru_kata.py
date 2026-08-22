"""Inference model kata berbasis GRU (PyTorch) — hasil eksperimen training.

Model dilatih di server oleh `bisindo-training-augmented/scripts/train_lstm_kata.py`
(arsitektur BiGRU) dan disimpan sebagai checkpoint .pt berisi:
    {
        "model_state": state_dict,
        "labels": list[str],
        "feature_dim": int,   # 126 (2 tangan x 21 titik x 3)
        "seq_len": int,       # panjang sekuens saat training (default 16)
        "hidden_dim": int,
        "num_layers": int,
        "mean": np.ndarray,   # normalisasi per-fitur dari data train
        "std": np.ndarray,
        "category": "kata",
        "arch": "bigru",
    }

Berbeda dengan MLP (joblib) yang menerima vektor datar (seq_len*126), GRU
menerima sekuens 2D (seq_len, 126) tanpa flatten. torch diimpor lazy agar
backend tetap berjalan (fallback MLP) bila torch tidak terpasang.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from app.ml.normalize import resample_sequence, sequence_to_features

try:  # torch opsional: tanpa torch, stage kata memakai fallback MLP joblib
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class GRUClassifier(nn.Module):
        """BiGRU -> dropout -> linear. HARUS identik dengan skrip training."""

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int,
            num_classes: int,
            num_layers: int = 1,
            dropout: float = 0.3,
        ):
            super().__init__()
            self.gru = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
            )
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x):
            # x: (B, T, F); ambil hidden terakhir arah maju+mundur
            _, h = self.gru(x)
            feat = torch.cat([h[-2], h[-1]], dim=1)
            feat = self.dropout(feat)
            return self.fc(feat)


def load_gru_bundle(path: Path) -> Optional[dict]:
    """Muat checkpoint .pt -> bundle dict kompatibel registry, None bila gagal."""
    if not TORCH_AVAILABLE or not path.exists():
        return None
    # weights_only=False: checkpoint memuat ndarray mean/std, bukan hanya tensor.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    labels = [str(label) for label in ckpt["labels"]]
    model = GRUClassifier(
        input_dim=int(ckpt["feature_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        num_classes=len(labels),
        num_layers=int(ckpt.get("num_layers", 1)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return {
        "type": "gru",
        "model": model,
        "labels": labels,
        "seq_len": int(ckpt.get("seq_len", 16)),
        "feature_dim": int(ckpt["feature_dim"]),
        # v1 = fitur 126 wrist-relative; v2 = 138 (+wrist global & velocity).
        "feature_version": int(ckpt.get("feature_version", 1)),
        "mean": np.asarray(ckpt["mean"], dtype=np.float32),
        "std": np.asarray(ckpt["std"], dtype=np.float32),
        "max_hands": 2,
    }


def _feature_windows(bundle: dict, frames: list, max_hands: int) -> list:
    """Matriks fitur (T, F) sesuai versi fitur bundle."""
    if bundle.get("feature_version", 1) >= 2:
        seq = sequence_to_features_v2_cached(frames)
    else:
        seq = sequence_to_features(frames, max_hands=max_hands)
    if seq.shape[0] == 0:
        seq = np.zeros((1, bundle["feature_dim"]), dtype=np.float32)
    return seq


def sequence_to_features_v2_cached(frames: list) -> np.ndarray:
    """Pemisah kecil agar mudah dipatch saat pengujian."""
    from app.ml.normalize import sequence_to_features_v2

    return sequence_to_features_v2(frames)


def gru_predict_proba(bundle: dict, frames: list, max_hands: int) -> np.ndarray:
    """Urutan frame landmark -> probabilitas kelas (softmax), shape (num_classes,).

    Smoothing temporal (test-time augmentation): softmax dirata-rata dari tiga
    jendela — sekuens penuh, potong ±10% awal, potong ±10% akhir — sehingga satu
    momen buruk (blur/lag di tepi rekaman) tidak menjatuhkan prediksi tunggal.
    Pipeline fitur mengikuti feature_version bundle (v1=126, v2=138).
    """
    seq = _feature_windows(bundle, frames, max_hands)  # (T, F)

    variants = [seq]
    t = seq.shape[0]
    crop = max(1, int(round(t * 0.1)))
    if t - crop >= 8:  # hanya bila sekuens cukup panjang utk dipotong
        variants.append(seq[crop:])
        variants.append(seq[:-crop])

    probas = []
    with torch.no_grad():
        for variant in variants:
            arr = resample_sequence(variant, bundle["seq_len"])  # (seq_len, F)
            arr = (arr - bundle["mean"]) / bundle["std"]
            x = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)  # (1, T, F)
            logits = bundle["model"](x)
            probas.append(torch.softmax(logits, dim=1)[0].numpy())
    return np.mean(probas, axis=0)

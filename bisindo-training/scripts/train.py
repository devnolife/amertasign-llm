#!/usr/bin/env python3
"""Training model BISINDO dari fitur landmark yang sudah di-ingest.

Kategori:
  - huruf : gestur statis (dari Gambar), fitur (126,) per sampel.
  - angka : gestur statis (dari Gambar), fitur (126,) per sampel.
  - kata  : gestur dinamis/urutan (dari Video), fitur (T,126) di-resample
            ke seq_len lalu diratakan.

Menyimpan bundle joblib: {clf, labels, feature_dim, category, seq_len(optional)}
ke models/bisindo_<category>.joblib

Penggunaan:
    python scripts/train.py --category huruf
    python scripts/train.py --category angka
    python scripts/train.py --category kata --seq-len 16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import FEATURE_DIM, resample_sequence  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LANDMARKS_DIR = ROOT / "data" / "landmarks"
MODELS_DIR = ROOT / "models"


def _load_manifest(category: str) -> list[dict]:
    manifest_path = LANDMARKS_DIR / category / "manifest.jsonl"
    if not manifest_path.exists():
        raise SystemExit(
            f"Manifest tidak ditemukan: {manifest_path}\n"
            f"Jalankan ingest_images.py/ingest_videos.py untuk kategori '{category}' dahulu."
        )
    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _record_source(rec: dict) -> str:
    """Sumber sampel: 'video' bila diekstrak dari frame video, selain itu 'gambar'."""
    return "video" if "source_video" in rec else "gambar"


def _collect_static(category: str) -> tuple[np.ndarray, list[str], list[float], list[str]]:
    records = _load_manifest(category)
    out_dir = LANDMARKS_DIR / category
    X, y, ts, src = [], [], [], []
    for rec in records:
        arr = np.load(out_dir / rec["path"])
        if arr.ndim != 1:
            continue
        X.append(arr)
        y.append(rec["label"])
        ts.append(rec.get("created_at", 0.0))
        src.append(_record_source(rec))
    if not X:
        return np.empty((0, FEATURE_DIM), dtype=np.float32), [], [], []
    return np.stack(X), y, ts, src


def _collect_sequence(category: str, seq_len: int) -> tuple[np.ndarray, list[str], list[float], list[str]]:
    records = _load_manifest(category)
    out_dir = LANDMARKS_DIR / category
    X, y, ts, src = [], [], [], []
    for rec in records:
        arr = np.load(out_dir / rec["path"])
        if arr.ndim != 2:
            continue
        X.append(resample_sequence(arr, seq_len).reshape(-1))
        y.append(rec["label"])
        ts.append(rec.get("created_at", 0.0))
        src.append(_record_source(rec))
    if not X:
        return np.empty((0, seq_len * FEATURE_DIM), dtype=np.float32), [], [], []
    return np.stack(X), y, ts, src


def _augment(X: np.ndarray, y: list[str], times: int, sigma: float, n_blocks_dim: int) -> tuple[np.ndarray, list[str]]:
    """Augmentasi geometris: rotasi in-plane + skala acak + jitter kecil per blok tangan (21x3)."""
    if times <= 0 or X.shape[0] == 0:
        return X, y
    n, d = X.shape
    if d % 63 != 0:
        rng = np.random.default_rng(42)
        parts = [X]
        labels = list(y)
        for _ in range(times):
            parts.append(X + rng.normal(0.0, sigma, size=X.shape).astype(np.float32))
            labels.extend(y)
        return np.concatenate(parts, axis=0), labels

    n_blocks = d // 63
    rng = np.random.default_rng(42)
    parts = [X]
    labels = list(y)
    for _ in range(times):
        pts = X.reshape(n, n_blocks, 21, 3).copy()
        angles = rng.normal(0.0, np.deg2rad(8.0), size=n)
        scales = rng.uniform(0.92, 1.08, size=n)
        cos, sin = np.cos(angles), np.sin(angles)
        x_old = pts[..., 0].copy()
        y_old = pts[..., 1].copy()
        c = cos[:, None, None]
        s = sin[:, None, None]
        pts[..., 0] = c * x_old - s * y_old
        pts[..., 1] = s * x_old + c * y_old
        pts *= scales[:, None, None, None]
        pts += rng.normal(0.0, sigma, size=pts.shape)
        mask = (X.reshape(n, n_blocks, 21, 3) == 0).all(axis=(2, 3))
        pts[mask] = 0.0
        parts.append(pts.reshape(n, d).astype(np.float32))
        labels.extend(y)
    return np.concatenate(parts, axis=0), labels


def _hand_invariant_expand(X: np.ndarray, y: list[str], mirror: bool = True) -> tuple[np.ndarray, list[str]]:
    """Perluas data statis (126,) dengan varian swap-slot (opsional + mirror)
    agar model invarian terhadap penukaran tangan Kiri/Kanan.

    Alasan: pada live inference (webcam) MediaPipe kerap menukar label
    handedness, dan user bisa memakai tangan kebalikan dari dataset —
    semantik isyarat tidak berubah, jadi model tidak boleh sensitif.
    Varian: (a) swap slot [L,R]; (b) mirror penuh (swap slot + negasi x).

    `mirror=False` (mode "swap") dipakai untuk kategori yang punya pasangan
    kelas saling bercermin — pada huruf BISINDO, varian mirror menabrakkan
    kelas seperti M/X, Q/O, G/J sehingga akurasi justru turun.
    """
    n, d = X.shape
    if d != 126:
        return X, y
    pts = X.reshape(n, 2, 21, 3)
    swapped = pts[:, ::-1, :, :].reshape(n, d).astype(np.float32).copy()
    if not mirror:
        return np.concatenate([X, swapped], axis=0), list(y) * 2
    mirrored = pts[:, ::-1, :, :].copy()
    mirrored[..., 0] *= -1.0
    mirrored = mirrored.reshape(n, d).astype(np.float32)
    return np.concatenate([X, swapped, mirrored], axis=0), list(y) * 3


def _clean_hand_count(X, y, ts, src):
    """Buang sampel yang jumlah tangan terdeteksinya menyimpang dari mayoritas kelas.

    Contoh: gestur '11' (2 tangan) yang saat ingest hanya terdeteksi 1 tangan
    menghasilkan fitur yang identik dengan gestur 1 tangan ('1') — sampel
    seperti ini meracuni decision boundary, terutama setelah hand-invariant.
    """
    n, d = X.shape
    if d != 126:
        return X, y, ts, src
    pts = X.reshape(n, 2, 21, 3)
    has_hand = ~(pts == 0).all(axis=(2, 3))  # (n, 2)
    counts = has_hand.sum(axis=1)
    y_arr = np.asarray(y)
    keep = np.ones(n, dtype=bool)
    dropped: dict[str, int] = {}
    for lbl in np.unique(y_arr):
        m = y_arr == lbl
        vals, cnts = np.unique(counts[m], return_counts=True)
        mode = vals[cnts.argmax()]
        bad = m & (counts != mode)
        if bad.any():
            dropped[str(lbl)] = int(bad.sum())
            keep[bad] = False
    if dropped:
        detail = ", ".join(f"{k}:{v}" for k, v in sorted(dropped.items()))
        print(f"clean-hands: buang {int((~keep).sum())} sampel menyimpang ({detail})")
    idx = np.where(keep)[0]
    return (
        X[keep],
        [y[i] for i in idx],
        [ts[i] for i in idx],
        [src[i] for i in idx],
    )


def _temporal_split(X, y, ts, test_size, src=None):
    """Split train/val urut waktu per label agar tidak bocor antar sesi.

    Bila `src` diberikan (mis. 'gambar' vs 'video'), stratifikasi dilakukan
    per (label, source) sehingga val set tetap merepresentasikan proporsi
    tiap sumber -- mencegah val set didominasi satu sumber saja ketika
    sumber yang berbeda di-ingest pada waktu yang jauh berbeda.
    """
    y_arr = np.asarray(y)
    ts_arr = np.asarray(ts)
    if src is None:
        group_arr = y_arr
    else:
        group_arr = np.array([f"{lbl}\0{s}" for lbl, s in zip(y_arr, src)])
    train_idx, val_idx = [], []
    for group in np.unique(group_arr):
        idx = np.where(group_arr == group)[0]
        idx = idx[np.argsort(ts_arr[idx])]
        if len(idx) < 3:
            train_idx.extend(idx.tolist())
            continue
        n_val = max(1, int(round(len(idx) * test_size)))
        train_idx.extend(idx[:-n_val].tolist())
        val_idx.extend(idx[-n_val:].tolist())
    if not val_idx:
        val_idx = train_idx
    return X[train_idx], X[val_idx], [y[i] for i in train_idx], [y[i] for i in val_idx]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--category", required=True, choices=["huruf", "angka", "kata"])
    ap.add_argument("--seq-len", type=int, default=16, help="hanya untuk kategori kata")
    ap.add_argument("--augment-times", type=int, default=3)
    ap.add_argument("--augment-sigma", type=float, default=0.01)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument(
        "--hand-invariant",
        action="store_true",
        help="tambah varian swap-slot & mirror (kategori statis) agar robust "
        "terhadap penukaran tangan Kiri/Kanan saat live inference",
    )
    ap.add_argument(
        "--invariance",
        choices=["none", "swap", "swap+mirror"],
        default=None,
        help="mode invarian tangan (kategori statis). 'swap' hanya menukar slot "
        "[Kiri,Kanan]; 'swap+mirror' juga menambah varian cermin. Huruf BISINDO "
        "punya pasangan kelas yang saling bercermin (M/X, Q/O, G/J) sehingga "
        "'swap' lebih akurat, sedangkan angka aman dengan 'swap+mirror'. "
        "Default mengikuti --hand-invariant.",
    )
    ap.add_argument(
        "--clean-hands",
        action="store_true",
        help="buang sampel statis yang jumlah tangannya menyimpang dari "
        "mayoritas kelasnya (deteksi ingest gagal sebagian)",
    )
    ap.add_argument(
        "--final",
        action="store_true",
        help="latih model final memakai SELURUH data (train+val digabung) "
        "setelah konfigurasi tervalidasi; val acc yang dilaporkan tetap dari "
        "split untuk referensi",
    )
    args = ap.parse_args()

    if args.category == "kata":
        X, y, ts, src = _collect_sequence(args.category, args.seq_len)
    else:
        X, y, ts, src = _collect_static(args.category)
        if args.clean_hands:
            X, y, ts, src = _clean_hand_count(X, y, ts, src)

    n_classes = len(set(y))
    n_gambar = sum(1 for s in src if s == "gambar")
    n_video = sum(1 for s in src if s == "video")
    print(f"Kategori={args.category} sampel={X.shape[0]} kelas={n_classes} (gambar={n_gambar} video={n_video})")
    if X.shape[0] < 2 or n_classes < 2:
        raise SystemExit("Data tidak cukup untuk training (butuh >=2 kelas & sampel).")

    X_train, X_val, y_train, y_val = _temporal_split(X, y, ts, args.test_size, src=src)
    if args.final:
        # model final: pakai seluruh data agar varian sesi terbaru ikut terlatih
        X_train = X
        y_train = list(y)
    invariance = args.invariance
    if invariance is None:
        invariance = "swap+mirror" if args.hand_invariant else "none"
    if invariance != "none" and args.category != "kata":
        X_train, y_train_list = _hand_invariant_expand(
            X_train, list(y_train), mirror=invariance == "swap+mirror"
        )
        y_train = y_train_list
    X_train_aug, y_train_aug = _augment(X_train, list(y_train), args.augment_times, args.augment_sigma, 63)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(256, 128) if args.category == "kata" else (128, 64),
                    activation="relu",
                    max_iter=1000,
                    early_stopping=False,
                    n_iter_no_change=20,
                    random_state=42,
                ),
            ),
        ]
    )
    clf.fit(X_train_aug, y_train_aug)

    train_acc = accuracy_score(y_train, clf.predict(X_train))
    val_acc = accuracy_score(y_val, clf.predict(X_val))

    bundle = {
        "clf": clf,
        "labels": list(clf.classes_),
        "feature_dim": X.shape[1],
        "category": args.category,
        "dataset": "BISINDO",
    }
    if args.category == "kata":
        bundle["seq_len"] = args.seq_len

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"bisindo_{args.category}.joblib"
    joblib.dump(bundle, model_path)

    print(f"Train acc={train_acc:.3f} Val acc={val_acc:.3f}")
    print(f"Labels ({len(bundle['labels'])}): {bundle['labels']}")
    print(f"Model disimpan: {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

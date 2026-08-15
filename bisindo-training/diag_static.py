#!/usr/bin/env python3
"""Diagnostik model statis (huruf/angka): akurasi per kelas + uji invarian tangan.

Menjawab dua pertanyaan yang menentukan kualitas live inference:
1. Kelas mana yang lemah (recall rendah) pada data validasi temporal.
2. Apakah model tahan terhadap penukaran slot tangan Kiri/Kanan (hand-invariant)
   dan pencerminan kamera -- kasus yang sering terjadi saat live tapi tidak ada
   pada data training.

Pemakaian:
    python diag_static.py --root ~/bisindo-training-augmented --category huruf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np


def load_manifest(landmarks_dir: Path, category: str) -> list[dict]:
    path = landmarks_dir / category / "manifest.jsonl"
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def collect_static(landmarks_dir: Path, category: str):
    records = load_manifest(landmarks_dir, category)
    out_dir = landmarks_dir / category
    X, y, ts = [], [], []
    for rec in records:
        arr = np.load(out_dir / rec["path"])
        if arr.ndim != 1:
            continue
        X.append(arr)
        y.append(rec["label"])
        ts.append(rec.get("created_at", 0.0))
    return np.stack(X), np.asarray(y), np.asarray(ts)


def swap_slots(X: np.ndarray) -> np.ndarray:
    """Tukar slot [Left, Right] -> [Right, Left]."""
    n = X.shape[0]
    pts = X.reshape(n, 2, 63)
    return pts[:, ::-1, :].reshape(n, 126)


def mirror(X: np.ndarray) -> np.ndarray:
    """Cerminkan sumbu x tiap landmark (kamera mirror) + tukar slot."""
    n = X.shape[0]
    pts = X.reshape(n, 2, 21, 3).copy()
    pts[:, :, :, 0] *= -1.0
    return pts[:, ::-1, :, :].reshape(n, 126)


def clean_hand_count(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Buang sampel yang jumlah tangan terdeteksinya menyimpang dari mayoritas kelas."""
    n = X.shape[0]
    pts = X.reshape(n, 2, 21, 3)
    counts = (~(pts == 0).all(axis=(2, 3))).sum(axis=1)
    keep = np.ones(n, dtype=bool)
    for label in np.unique(y):
        m = y == label
        vals, cnts = np.unique(counts[m], return_counts=True)
        keep[m & (counts != vals[cnts.argmax()])] = False
    return X[keep], y[keep]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--category", required=True, choices=["huruf", "angka"])
    ap.add_argument("--model", default=None, help="path model (default: <root>/models/bisindo_<cat>.joblib)")
    ap.add_argument("--top", type=int, default=10, help="jumlah kelas terlemah yang ditampilkan")
    ap.add_argument(
        "--clean",
        action="store_true",
        help="buang sampel yang jumlah tangannya menyimpang dari mayoritas kelas "
        "(meniru kondisi deteksi yang benar saat live)",
    )
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    model_path = Path(args.model).expanduser() if args.model else root / "models" / f"bisindo_{args.category}.joblib"
    bundle = joblib.load(model_path)
    clf = bundle["clf"]

    X, y, _ts = collect_static(root / "data" / "landmarks", args.category)
    if args.clean:
        X, y = clean_hand_count(X, y)
    print(f"model={model_path.name} sampel={X.shape[0]} kelas={len(set(y.tolist()))}")

    pred = clf.predict(X)
    acc = float((pred == y).mean())
    acc_swap = float((clf.predict(swap_slots(X)) == y).mean())
    acc_mirror = float((clf.predict(mirror(X)) == y).mean())
    print(f"acc_asli={acc:.3f} acc_slot_ditukar={acc_swap:.3f} acc_dicerminkan={acc_mirror:.3f}")

    rows = []
    for label in sorted(set(y.tolist())):
        m = y == label
        rows.append(
            (
                label,
                int(m.sum()),
                float((pred[m] == label).mean()),
                float((clf.predict(swap_slots(X[m])) == label).mean()),
            )
        )
    rows.sort(key=lambda r: (r[2], r[3]))
    print(f"{'label':<8}{'n':>7}{'recall':>9}{'recall_swap':>13}")
    for label, n, r, rs in rows[: args.top]:
        print(f"{label:<8}{n:>7}{r:>9.3f}{rs:>13.3f}")

    # Pasangan yang paling sering tertukar (sumber salah terjemah).
    confused: dict[tuple[str, str], int] = {}
    for actual, guess in zip(y.tolist(), pred.tolist()):
        if actual != guess:
            confused[(actual, guess)] = confused.get((actual, guess), 0) + 1
    if confused:
        print("tertukar terbanyak (asli -> tebakan: jumlah):")
        for (actual, guess), count in sorted(confused.items(), key=lambda kv: -kv[1])[:10]:
            print(f"  {actual} -> {guess}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

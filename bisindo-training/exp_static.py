#!/usr/bin/env python3
"""Eksperimen konfigurasi training model statis (huruf/angka).

Membandingkan beberapa strategi invarian tangan terhadap akurasi validasi
(temporal split, sama seperti scripts/train.py) DAN ketahanan saat slot tangan
Kiri/Kanan tertukar / kamera dicerminkan -- dua kondisi yang sering muncul saat
live inference tapi tidak terwakili di data training.

Pemakaian:
    python exp_static.py --root . --category huruf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import train as T  # noqa: E402


def swap_slots(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    return X.reshape(n, 2, 63)[:, ::-1, :].reshape(n, 126)


def mirror_swap(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    pts = X.reshape(n, 2, 21, 3).copy()
    pts[:, :, :, 0] *= -1.0
    return pts[:, ::-1, :, :].reshape(n, 126)


def swap_expand(X: np.ndarray, y: list[str]) -> tuple[np.ndarray, list[str]]:
    """Ekspansi hanya dengan penukaran slot (tanpa mirror).

    Mirror mengubah makna gestur pada beberapa huruf yang saling bercermin,
    sehingga menabrakkan kelas; penukaran slot murni tetap gestur yang sama.
    """
    return np.concatenate([X, swap_slots(X)], axis=0), list(y) * 2


def build(hidden: tuple[int, ...], max_iter: int = 1000) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=hidden,
                    activation="relu",
                    max_iter=max_iter,
                    early_stopping=False,
                    n_iter_no_change=20,
                    random_state=42,
                ),
            ),
        ]
    )


def run(name, X_tr, y_tr, X_val, y_val, expand, hidden, augment_times=3):
    if expand is not None:
        X_tr, y_tr = expand(X_tr, list(y_tr))
    X_aug, y_aug = T._augment(X_tr, list(y_tr), augment_times, 0.01, 63)
    clf = build(hidden)
    clf.fit(X_aug, y_aug)
    acc = accuracy_score(y_val, clf.predict(X_val))
    acc_swap = accuracy_score(y_val, clf.predict(swap_slots(X_val)))
    acc_mirror = accuracy_score(y_val, clf.predict(mirror_swap(X_val)))
    worst = float(min(acc, acc_swap))
    print(
        f"{name:<34} val={acc:.3f} val_swap={acc_swap:.3f} "
        f"val_mirror={acc_mirror:.3f} terburuk(asli/swap)={worst:.3f}",
        flush=True,
    )
    return clf, acc, acc_swap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--category", required=True, choices=["huruf", "angka"])
    args = ap.parse_args()

    T.LANDMARKS_DIR = Path(args.root).expanduser().resolve() / "data" / "landmarks"

    X, y, ts, src = T._collect_static(args.category)
    print(f"kategori={args.category} sampel={X.shape[0]} kelas={len(set(y))}")
    Xc, yc, tsc, srcc = T._clean_hand_count(X, y, ts, src)

    print("== tanpa clean-hands ==")
    X_tr, X_val, y_tr, y_val = T._temporal_split(X, y, ts, 0.2, src=src)
    run("A polos", X_tr, y_tr, X_val, y_val, None, (128, 64))
    run("B swap-only", X_tr, y_tr, X_val, y_val, swap_expand, (128, 64))
    run("C swap-only + MLP besar", X_tr, y_tr, X_val, y_val, swap_expand, (256, 128))
    run("D swap+mirror (sekarang)", X_tr, y_tr, X_val, y_val, T._hand_invariant_expand, (128, 64))

    print("== dengan clean-hands ==")
    X_tr, X_val, y_tr, y_val = T._temporal_split(Xc, yc, tsc, 0.2, src=srcc)
    run("E clean polos", X_tr, y_tr, X_val, y_val, None, (128, 64))
    run("F clean + swap-only", X_tr, y_tr, X_val, y_val, swap_expand, (128, 64))
    run("G clean + swap-only + MLP besar", X_tr, y_tr, X_val, y_val, swap_expand, (256, 128))
    run("H clean + swap+mirror", X_tr, y_tr, X_val, y_val, T._hand_invariant_expand, (128, 64))
    return 0


if __name__ == "__main__":
    sys.exit(main())

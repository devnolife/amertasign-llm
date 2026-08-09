"""Latih SATU model statis BISINDO untuk huruf + angka (45 kelas).

Masalah yang dipecahkan: model huruf dan angka terpisah sama-sama menghasilkan
softmax jenuh (~1.0), sehingga `stage=auto` yang membandingkan confidence
antar-model jadi tidak andal — foto huruf "B" (abjad 0.9991) kalah tipis dari
angka "5" (0.9998) walau abjad-nya benar.

Dengan satu model, huruf dan angka bersaing dalam softmax yang sama sehingga
perbandingannya sah. Model terpisah tetap dipakai bila klien menyebut
`stage=abjad` atau `stage=angka` secara eksplisit.

    .venv/bin/python ../bisindo-training/scripts/train_static_unified.py --extract
    .venv/bin/python ../bisindo-training/scripts/train_static_unified.py --train
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from train_combined import _extract_one, _hand_model, _split, _worker_init  # noqa: E402

CACHE = ROOT / "data" / "static_unified.npz"
HURUF_CACHE = ROOT / "data" / "combined_huruf.npz"
ANGKA_DIR = REPO_ROOT / "data" / "raw" / "Dataset" / "Gambar" / "Angka"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract(workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor

    if not HURUF_CACHE.exists():
        raise SystemExit(
            f"Cache huruf belum ada: {HURUF_CACHE}\n"
            "Jalankan train_combined.py --extract lebih dulu."
        )
    huruf = np.load(HURUF_CACHE, allow_pickle=True)
    X_huruf, y_huruf = huruf["X_img"], huruf["y_img"]
    print(f"Huruf (dari cache): {len(y_huruf)} sampel, {len(set(y_huruf))} kelas")

    jobs = [
        (str(file), label_dir.name)
        for label_dir in sorted(ANGKA_DIR.iterdir())
        if label_dir.is_dir()
        for file in sorted(label_dir.iterdir())
        if file.suffix.lower() in IMAGE_EXTS
    ]
    print(f"Ekstraksi {len(jobs)} gambar angka dengan {workers} proses...")

    features, labels = [], []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_worker_init, initargs=(str(_hand_model()),)
    ) as pool:
        for result in pool.map(_extract_one, jobs, chunksize=16):
            if result is None:
                continue
            label, vector = result
            labels.append(label)
            features.append(vector)

    X_angka = np.array(features, dtype=np.float32)
    y_angka = np.array(labels)
    print(f"Angka: {len(y_angka)}/{len(jobs)} terdeteksi ({len(set(y_angka))} kelas)")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE, X_huruf=X_huruf, y_huruf=y_huruf, X_angka=X_angka, y_angka=y_angka
    )
    print(f"Cache disimpan: {CACHE}")


def train(seed: int, test_size: float, augment_times: int, augment_sigma: float) -> None:
    import joblib
    from sklearn.metrics import accuracy_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from train import _augment, _hand_invariant_expand

    if not CACHE.exists():
        raise SystemExit(f"Cache belum ada: {CACHE}. Jalankan --extract dulu.")
    data = np.load(CACHE, allow_pickle=True)
    X_h, y_h, X_a, y_a = (
        data["X_huruf"],
        data["y_huruf"],
        data["X_angka"],
        data["y_angka"],
    )

    tr_h, va_h = _split(X_h, y_h, seed, test_size)
    tr_a, va_a = _split(X_a, y_a, seed, test_size)
    X_train = np.concatenate([X_h[tr_h], X_a[tr_a]])
    y_train = np.concatenate([y_h[tr_h], y_a[tr_a]])
    print(
        f"Train: {len(y_train)} (huruf {len(tr_h)} + angka {len(tr_a)}) | "
        f"kelas: {len(set(y_train))} | Val huruf: {len(va_h)} | Val angka: {len(va_a)}"
    )

    X_aug, y_aug = _hand_invariant_expand(X_train, list(y_train))
    X_aug, y_aug = _augment(X_aug, list(y_aug), augment_times, augment_sigma, 63)
    print(f"Setelah hand-invariant + augmentasi: {len(y_aug)} sampel")

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(256, 128),
                    activation="relu",
                    max_iter=1000,
                    early_stopping=False,
                    n_iter_no_change=20,
                    random_state=seed,
                ),
            ),
        ]
    )
    clf.fit(X_aug, y_aug)

    acc_h = accuracy_score(y_h[va_h], clf.predict(X_h[va_h]))
    acc_a = accuracy_score(y_a[va_a], clf.predict(X_a[va_a]))
    print(f"\nSATU MODEL 45 KELAS  val huruf={acc_h:.4f}  val angka={acc_a:.4f}")

    # Berapa sering huruf tertukar jadi angka (dan sebaliknya) — inilah kegagalan
    # yang tidak terlihat pada akurasi per-model terpisah.
    pred_h = clf.predict(X_h[va_h])
    pred_a = clf.predict(X_a[va_a])
    huruf_jadi_angka = sum(1 for p in pred_h if str(p).isdigit())
    angka_jadi_huruf = sum(1 for p in pred_a if not str(p).isdigit())
    print(
        f"  huruf terbaca angka: {huruf_jadi_angka}/{len(va_h)} "
        f"({huruf_jadi_angka / max(len(va_h), 1):.1%}) | "
        f"angka terbaca huruf: {angka_jadi_huruf}/{len(va_a)} "
        f"({angka_jadi_huruf / max(len(va_a), 1):.1%})"
    )

    out = ROOT / "models" / "bisindo_statis.joblib"
    joblib.dump(
        {
            "clf": clf,
            "labels": [str(label) for label in clf.classes_],
            "feature_dim": int(X_train.shape[1]),
            "category": "statis",
            "dataset": "BISINDO (huruf + angka, gambar)",
        },
        out,
    )
    print(f"\nModel disimpan: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--augment-times", type=int, default=2)
    parser.add_argument("--augment-sigma", type=float, default=0.01)
    args = parser.parse_args()

    if not args.extract and not args.train:
        parser.error("pilih --extract dan/atau --train")
    if args.extract:
        extract(args.workers)
    if args.train:
        train(args.seed, args.test_size, args.augment_times, args.augment_sigma)


if __name__ == "__main__":
    main()

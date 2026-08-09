"""Latih model huruf BISINDO gabungan: rekaman webcam + dataset gambar.

Latar: model huruf dari `bisindo-training` unggul pada foto ponsel (0,91) tapi
turun pada landmark webcam (0,72), sedangkan model lama kebalikannya (0,77 vs
0,95). Keduanya kuat hanya di domain latihnya sendiri, padahal produksi memakai
dua jalur sekaligus: /recognize (webcam browser) dan /sign-to-text (foto mobile).

Skrip ini menggabungkan kedua sumber menjadi satu model agar kuat di keduanya:

- `data/recordings`  : fitur 126-dim hasil webcam, sudah ternormalisasi.
- `data/raw/Dataset/Gambar/Huruf` : foto, diekstrak dengan HandDetector
  (fallback confidence + ekualisasi histogram) seperti pipeline aslinya.

Ekstraksi MediaPipe lambat, jadi hasilnya di-cache ke .npz.

    .venv/bin/python ../bisindo-training/scripts/train_combined.py --extract
    .venv/bin/python ../bisindo-training/scripts/train_combined.py --train
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(SCRIPTS_DIR))

CACHE = ROOT / "data" / "combined_huruf.npz"
IMAGE_DIR = REPO_ROOT / "data" / "raw" / "Dataset" / "Gambar" / "Huruf"
RECORDINGS = REPO_ROOT / "data" / "recordings"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Aset MediaPipe ikut repo web setelah frontend dipisah.
HAND_MODEL_CANDIDATES = (
    ROOT / "models_mp" / "hand_landmarker.task",
    REPO_ROOT.parent / "web" / "public" / "mediapipe" / "models" / "hand_landmarker.task",
)


def _hand_model() -> Path:
    for candidate in HAND_MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    raise SystemExit(
        "hand_landmarker.task tidak ditemukan di:\n  "
        + "\n  ".join(str(c) for c in HAND_MODEL_CANDIDATES)
    )


_detector = None


def _worker_init(model_path: str) -> None:
    global _detector
    from hand_detector import HandDetector

    _detector = HandDetector(Path(model_path))


def _extract_one(args: tuple[str, str]) -> tuple[str, list[float]] | None:
    """Ekstrak satu gambar -> (label, fitur 126-dim); None bila tangan tak terdeteksi."""
    import cv2
    from normalize import frame_to_features

    path, label = args
    image = cv2.imread(path)
    if image is None:
        return None
    hands = _detector.detect_bgr(image)
    if not hands:
        return None
    return label, frame_to_features(hands).astype(np.float32).tolist()


def extract(workers: int) -> None:
    if not IMAGE_DIR.exists():
        raise SystemExit(f"Dataset gambar tidak ada: {IMAGE_DIR}")

    jobs: list[tuple[str, str]] = []
    for label_dir in sorted(IMAGE_DIR.iterdir()):
        if not label_dir.is_dir():
            continue
        for file in sorted(label_dir.iterdir()):
            if file.suffix.lower() in IMAGE_EXTS:
                jobs.append((str(file), label_dir.name))

    print(f"Ekstraksi {len(jobs)} gambar dengan {workers} proses...")
    model_path = str(_hand_model())
    features: list[list[float]] = []
    labels: list[str] = []
    done = 0
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_worker_init, initargs=(model_path,)
    ) as pool:
        for result in pool.map(_extract_one, jobs, chunksize=16):
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(jobs)} | terdeteksi {len(labels)}", flush=True)
            if result is None:
                continue
            label, vector = result
            labels.append(label)
            features.append(vector)

    X_img = np.array(features, dtype=np.float32)
    y_img = np.array(labels)
    print(f"Gambar: {len(y_img)}/{len(jobs)} terdeteksi ({len(set(y_img))} kelas)")

    X_rec, y_rec = _load_recordings()
    print(f"Rekaman webcam: {len(y_rec)} sampel ({len(set(y_rec))} kelas)")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, X_img=X_img, y_img=y_img, X_rec=X_rec, y_rec=y_rec)
    print(f"Cache disimpan: {CACHE}")


def _load_recordings() -> tuple[np.ndarray, np.ndarray]:
    manifest = RECORDINGS / "manifest.jsonl"
    if not manifest.exists():
        return np.empty((0, 126), dtype=np.float32), np.array([])
    features, labels = [], []
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("mode") != "BISINDO" or record.get("stage") != "abjad":
                continue
            array = np.load(RECORDINGS / record["path"])
            features.append(array.reshape(-1).astype(np.float32))
            labels.append(str(record["label"]))
    return np.array(features, dtype=np.float32), np.array(labels)


def _split(X: np.ndarray, y: np.ndarray, seed: int, test_size: float):
    """Split acak berstratifikasi label; kelas langka tetap masuk train."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * test_size))
        if len(idx) < 3:
            n_val = 0
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    return np.array(train_idx), np.array(val_idx)


def train(
    seed: int,
    test_size: float,
    augment_times: int,
    augment_sigma: float,
    balance: bool,
) -> None:
    import joblib
    from sklearn.metrics import accuracy_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from train import _augment, _hand_invariant_expand

    if not CACHE.exists():
        raise SystemExit(f"Cache belum ada: {CACHE}. Jalankan --extract dulu.")
    data = np.load(CACHE, allow_pickle=True)
    X_img, y_img, X_rec, y_rec = data["X_img"], data["y_img"], data["X_rec"], data["y_rec"]

    # Split per domain supaya validasi mewakili KEDUA jalur produksi.
    tr_i, va_i = _split(X_img, y_img, seed, test_size)
    tr_r, va_r = _split(X_rec, y_rec, seed, test_size)

    X_train = np.concatenate([X_img[tr_i], X_rec[tr_r]])
    y_train = np.concatenate([y_img[tr_i], y_rec[tr_r]])
    if balance and len(tr_i) and len(tr_r):
        # Tanpa penyeimbangan, domain dengan sampel terbanyak menarik model ke
        # arahnya dan akurasi domain lain ikut turun.
        rng = np.random.default_rng(seed)
        target = max(len(tr_i), len(tr_r))
        parts_X, parts_y = [], []
        for X_dom, y_dom, idx in ((X_img, y_img, tr_i), (X_rec, y_rec, tr_r)):
            take = idx
            if len(idx) < target:
                extra = rng.choice(idx, size=target - len(idx), replace=True)
                take = np.concatenate([idx, extra])
            parts_X.append(X_dom[take])
            parts_y.append(y_dom[take])
        X_train = np.concatenate(parts_X)
        y_train = np.concatenate(parts_y)
        print(f"Domain diseimbangkan ke {target} sampel/domain")
    print(
        f"Train: {len(y_train)} (gambar {len(tr_i)} + webcam {len(tr_r)}) | "
        f"Val gambar: {len(va_i)} | Val webcam: {len(va_r)}"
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

    acc_img = accuracy_score(y_img[va_i], clf.predict(X_img[va_i])) if len(va_i) else float("nan")
    acc_rec = accuracy_score(y_rec[va_r], clf.predict(X_rec[va_r])) if len(va_r) else float("nan")
    print(f"\nGABUNGAN  val gambar={acc_img:.4f}  val webcam={acc_rec:.4f}")

    # Pembanding: model lain diuji pada validasi yang sama.
    for name, path in [
        ("bisindo-training (As'ad)", ROOT / "models" / "bisindo_huruf.joblib"),
        ("produksi saat ini", REPO_ROOT / "backend" / "models" / "BISINDO_abjad.joblib"),
    ]:
        if not Path(path).exists():
            continue
        other = joblib.load(path)["clf"]
        other_img = accuracy_score(y_img[va_i], other.predict(X_img[va_i])) if len(va_i) else float("nan")
        other_rec = accuracy_score(y_rec[va_r], other.predict(X_rec[va_r])) if len(va_r) else float("nan")
        print(f"{name:26s} val gambar={other_img:.4f}  val webcam={other_rec:.4f}")

    suffix = "_balanced" if balance else ""
    out = ROOT / "models" / f"bisindo_huruf_combined{suffix}.joblib"
    joblib.dump(
        {
            "clf": clf,
            "labels": [str(label) for label in clf.classes_],
            "feature_dim": int(X_train.shape[1]),
            "category": "huruf",
            "dataset": "BISINDO (gambar + rekaman webcam)",
        },
        out,
    )
    print(f"\nModel disimpan: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="ekstrak fitur gambar ke cache")
    parser.add_argument("--train", action="store_true", help="latih & evaluasi dari cache")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--augment-times", type=int, default=2)
    parser.add_argument("--augment-sigma", type=float, default=0.01)
    parser.add_argument(
        "--balance",
        action="store_true",
        help="samakan jumlah sampel kedua domain (upsample yang lebih sedikit)",
    )
    args = parser.parse_args()

    if not args.extract and not args.train:
        parser.error("pilih --extract dan/atau --train")
    if args.extract:
        extract(args.workers)
    if args.train:
        train(
            args.seed,
            args.test_size,
            args.augment_times,
            args.augment_sigma,
            args.balance,
        )


if __name__ == "__main__":
    main()

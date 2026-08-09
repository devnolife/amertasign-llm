#!/usr/bin/env python3
"""Ingest dataset GAMBAR (Huruf & Angka) BISINDO -> fitur landmark (.npy) + manifest.

Struktur input (label = nama subfolder):
    <input_dir>/<label>/*.jpg|png|...

Semua file gambar diproses (tidak ada yang di-skip menurut kelas/folder);
gambar yang gagal terdeteksi tangannya dicatat di log kegagalan tapi tetap
dihitung dalam laporan akhir. Diproses paralel per-label (multiprocessing)
untuk memanfaatkan banyak core CPU.

Penggunaan:
    python scripts/ingest_images.py --input-dir ~/dataset/Gambar/Huruf --category huruf
    python scripts/ingest_images.py --input-dir ~/dataset/Gambar/Angka --category angka
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}
HEIC_EXTS = {".heic", ".heif"}
ROOT = Path(__file__).resolve().parents[1]
LANDMARKS_DIR = ROOT / "data" / "landmarks"
LOGS_DIR = ROOT / "logs"

_detector = None


def _init_worker():
    global _detector
    from hand_detector import HandDetector

    _detector = HandDetector()


def _read_image_bgr(img_path: Path):
    """Baca gambar ke array BGR (uint8). Mendukung HEIC/HEIF via pillow-heif."""
    import cv2
    import numpy as np

    if img_path.suffix.lower() in HEIC_EXTS:
        import pillow_heif
        from PIL import Image

        pillow_heif.register_heif_opener()
        try:
            pil_img = Image.open(img_path).convert("RGB")
        except Exception:
            return None
        rgb = np.array(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.imread(str(img_path))


def _process_label(args_tuple):
    label_dir, category, out_dir = args_tuple
    import numpy as np

    from normalize import frame_to_features

    label = label_dir.name
    images = [p for p in sorted(label_dir.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    manifest_lines = []
    fail_lines = []
    saved = 0
    for img_path in images:
        img = _read_image_bgr(img_path)
        if img is None:
            fail_lines.append(f"{img_path}\tGAGAL_BACA")
            continue
        hands = _detector.detect_bgr(img)
        if not hands:
            fail_lines.append(f"{img_path}\tTANGAN_TIDAK_TERDETEKSI")
            continue
        features = frame_to_features(hands)
        sample_id = uuid.uuid4().hex
        npy_path = out_dir / label / f"{sample_id}.npy"
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, features.astype(np.float32))
        manifest_lines.append(
            json.dumps(
                {
                    "id": sample_id,
                    "category": category,
                    "label": label,
                    "path": str(npy_path.relative_to(out_dir)),
                    "source_image": str(img_path),
                    "created_at": time.time(),
                }
            )
        )
        saved += 1
    return label, len(images), saved, manifest_lines, fail_lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--category", required=True, choices=["huruf", "angka"])
    ap.add_argument("--workers", type=int, default=min(16, mp.cpu_count()))
    args = ap.parse_args()

    input_dir: Path = args.input_dir.expanduser()
    if not input_dir.is_dir():
        raise SystemExit(f"Folder tidak ditemukan: {input_dir}")

    out_dir = LANDMARKS_DIR / args.category
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fail_log_path = LOGS_DIR / f"ingest_images_{args.category}_gagal.log"

    label_dirs = sorted(p for p in input_dir.iterdir() if p.is_dir())
    if not label_dirs:
        raise SystemExit("Tidak ada subfolder label di input-dir.")

    print(f"Memproses {len(label_dirs)} label kategori={args.category} dengan {args.workers} worker...")

    total_saved = 0
    total_failed = 0
    total_files = 0
    jobs = [(d, args.category, out_dir) for d in label_dirs]

    with manifest_path.open("w", encoding="utf-8") as manifest, fail_log_path.open(
        "w", encoding="utf-8"
    ) as fail_log, mp.Pool(processes=args.workers, initializer=_init_worker) as pool:
        for label, n_files, saved, manifest_lines, fail_lines in pool.imap_unordered(
            _process_label, jobs
        ):
            for line in manifest_lines:
                manifest.write(line + "\n")
            for line in fail_lines:
                fail_log.write(line + "\n")
            failed = n_files - saved
            total_saved += saved
            total_failed += failed
            total_files += n_files
            print(f"[{label}] tersimpan {saved}/{n_files} (gagal: {failed})")

    print(
        f"\nSelesai kategori={args.category}. "
        f"Total file={total_files} tersimpan={total_saved} gagal={total_failed}"
    )
    print(f"Manifest: {manifest_path}")
    print(f"Log kegagalan: {fail_log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

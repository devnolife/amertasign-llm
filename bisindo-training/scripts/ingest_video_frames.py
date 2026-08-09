#!/usr/bin/env python3
"""Ingest dataset VIDEO Huruf (gestur statis) -> tambahan sampel fitur landmark statis.

Berbeda dari ingest_videos.py (yang menyimpan satu urutan (T,126) per video
untuk gestur dinamis seperti Kata), script ini memperlakukan setiap video
Huruf sebagai sumber beberapa FRAME STATIS tambahan: tiap video disampling
merata sejumlah --frames-per-video frame, tiap frame dideteksi tangannya lalu
disimpan sebagai sampel (126,) terpisah -- sama seperti sampel dari gambar.

Hasil ditambahkan (append) ke manifest.jsonl kategori yang sama (mis. huruf)
sehingga menyatu dengan sampel dari Gambar/Huruf saat training.

Semua video & label diproses (tidak ada yang di-skip); video yang gagal
menghasilkan minimal satu frame bertangan dicatat di log kegagalan tapi tetap
dihitung dalam laporan akhir.

Penggunaan:
    python scripts/ingest_video_frames.py --input-dir ~/dataset/Video/Huruf --category huruf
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

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ROOT = Path(__file__).resolve().parents[1]
LANDMARKS_DIR = ROOT / "data" / "landmarks"
LOGS_DIR = ROOT / "logs"

_detector = None


def _init_worker():
    global _detector
    from hand_detector import HandDetector

    _detector = HandDetector()


def _sample_indices(total_frames: int, n: int):
    import numpy as np

    if total_frames <= 0:
        return []
    if n <= 0 or total_frames <= n:
        return list(range(total_frames))
    return sorted(set(np.linspace(0, total_frames - 1, num=n).round().astype(int).tolist()))


def _extract_static_features(video_path: Path, frames_per_video: int):
    import cv2

    from normalize import frame_to_features

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], 0, 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = _sample_indices(total, frames_per_video)
    feats = []
    detected = 0
    if not indices:
        # metadata frame count tidak tersedia/invalid: baca berurutan & sampling manual
        read_count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            read_count += 1
            if frames_per_video > 0 and read_count % max(1, 1) == 0:
                hands = _detector.detect_bgr(frame)
                if hands:
                    detected += 1
                    feats.append(frame_to_features(hands))
        cap.release()
        return feats, detected, max(read_count, 1)

    idx_set = set(indices)
    max_idx = max(idx_set)
    frame_no = 0
    sampled = 0
    while frame_no <= max_idx:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no in idx_set:
            sampled += 1
            hands = _detector.detect_bgr(frame)
            if hands:
                detected += 1
                feats.append(frame_to_features(hands))
        frame_no += 1
    cap.release()
    return feats, detected, sampled


def _process_label(args_tuple):
    label_dir, category, out_dir, frames_per_video = args_tuple
    import numpy as np

    label = label_dir.name
    videos = [p for p in sorted(label_dir.iterdir()) if p.suffix.lower() in VIDEO_EXTS]
    manifest_lines = []
    fail_lines = []
    saved = 0
    for vid_path in videos:
        feats, detected, sampled = _extract_static_features(vid_path, frames_per_video)
        if not feats:
            fail_lines.append(f"{vid_path}\tTANGAN_TIDAK_TERDETEKSI(detected={detected}/{sampled})")
            continue
        for feat in feats:
            sample_id = uuid.uuid4().hex
            npy_path = out_dir / label / f"{sample_id}.npy"
            npy_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(npy_path, feat.astype(np.float32))
            manifest_lines.append(
                json.dumps(
                    {
                        "id": sample_id,
                        "category": category,
                        "label": label,
                        "path": str(npy_path.relative_to(out_dir)),
                        "source_video": str(vid_path),
                        "created_at": time.time(),
                    }
                )
            )
            saved += 1
    return label, len(videos), saved, manifest_lines, fail_lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--category", required=True)
    ap.add_argument("--frames-per-video", type=int, default=10)
    ap.add_argument("--workers", type=int, default=min(16, mp.cpu_count()))
    args = ap.parse_args()

    input_dir: Path = args.input_dir.expanduser()
    if not input_dir.is_dir():
        raise SystemExit(f"Folder tidak ditemukan: {input_dir}")

    out_dir = LANDMARKS_DIR / args.category
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fail_log_path = LOGS_DIR / f"ingest_video_frames_{args.category}_gagal.log"

    label_dirs = sorted(p for p in input_dir.iterdir() if p.is_dir())
    if not label_dirs:
        raise SystemExit("Tidak ada subfolder label di input-dir.")

    print(f"Memproses {len(label_dirs)} label video->frame statis kategori={args.category} dengan {args.workers} worker...")

    total_saved = 0
    total_failed = 0
    total_files = 0
    jobs = [(d, args.category, out_dir, args.frames_per_video) for d in label_dirs]

    # append ke manifest yang sudah ada (dari ingest_images.py) agar menyatu
    with manifest_path.open("a", encoding="utf-8") as manifest, fail_log_path.open(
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
            print(f"[{label}] video={n_files} frame_tersimpan={saved}")

    print(
        f"\nSelesai video->frame kategori={args.category}. "
        f"Total video={total_files} frame_tersimpan={total_saved}"
    )
    print(f"Manifest (append): {manifest_path}")
    print(f"Log kegagalan: {fail_log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

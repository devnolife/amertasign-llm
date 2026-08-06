#!/usr/bin/env python3
"""Ingest dataset VIDEO (Kata) BISINDO -> urutan fitur landmark (.npy) + manifest.

Struktur input (label = nama subfolder, boleh mengandung spasi):
    <input_dir>/<label>/*.mp4|mov|avi|...

Setiap video diproses menjadi urutan frame (disampling merata sejumlah
--max-frames agar biaya komputasi terkendali, default 32), lalu tiap frame
dideteksi tangannya -> fitur (126,). Hasil urutan (T, 126) disimpan sebagai
satu file .npy per video.

Semua video & label diproses (tidak ada yang di-skip); video yang gagal
menghasilkan cukup frame bertangan dicatat di log kegagalan tapi tetap
dihitung dalam laporan akhir. Diproses paralel per-label (multiprocessing)
untuk memanfaatkan banyak core CPU.

Penggunaan:
    python scripts/ingest_videos.py --input-dir ~/dataset/Video/Kata --category kata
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


def _sample_indices(total_frames: int, max_frames: int):
    import numpy as np

    if total_frames <= 0:
        return []
    if max_frames <= 0 or total_frames <= max_frames:
        return list(range(total_frames))
    return sorted(set(np.linspace(0, total_frames - 1, num=max_frames).round().astype(int).tolist()))


def _extract_frame_features(video_path: Path, max_frames: int):
    import cv2
    import numpy as np

    from normalize import frame_to_features

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, 0, 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = _sample_indices(total, max_frames)
    if not indices:
        feats = []
        detected = 0
        read_count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            read_count += 1
            hands = _detector.detect_bgr(frame)
            if hands:
                detected += 1
            feats.append(frame_to_features(hands))
        cap.release()
        if not feats:
            return None, 0, 0
        return np.stack(feats), detected, read_count

    feats = []
    detected = 0
    idx_set = set(indices)
    max_idx = max(idx_set)
    frame_no = 0
    while frame_no <= max_idx:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no in idx_set:
            hands = _detector.detect_bgr(frame)
            if hands:
                detected += 1
            feats.append(frame_to_features(hands))
        frame_no += 1
    cap.release()
    if not feats:
        return None, 0, 0
    return np.stack(feats), detected, len(indices)


def _process_label(args_tuple):
    label_dir, category, out_dir, max_frames, min_hand_ratio = args_tuple
    import numpy as np

    label = label_dir.name
    videos = [p for p in sorted(label_dir.iterdir()) if p.suffix.lower() in VIDEO_EXTS]
    manifest_lines = []
    fail_lines = []
    saved = 0
    for vid_path in videos:
        seq, detected, sampled = _extract_frame_features(vid_path, max_frames)
        if seq is None or sampled == 0 or (detected / sampled) < min_hand_ratio:
            fail_lines.append(
                f"{vid_path}\tTANGAN_KURANG_TERDETEKSI(detected={detected}/{sampled})"
            )
            continue
        sample_id = uuid.uuid4().hex
        npy_path = out_dir / label / f"{sample_id}.npy"
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, seq.astype(np.float32))
        manifest_lines.append(
            json.dumps(
                {
                    "id": sample_id,
                    "category": category,
                    "label": label,
                    "path": str(npy_path.relative_to(out_dir)),
                    "source_video": str(vid_path),
                    "num_frames": int(seq.shape[0]),
                    "frames_with_hand": int(detected),
                    "created_at": time.time(),
                }
            )
        )
        saved += 1
    return label, len(videos), saved, manifest_lines, fail_lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--category", default="kata")
    ap.add_argument("--max-frames", type=int, default=32, help="0 = semua frame")
    ap.add_argument(
        "--min-hand-ratio",
        type=float,
        default=0.15,
        help="minimum rasio frame bertangan agar video dianggap valid",
    )
    ap.add_argument("--workers", type=int, default=min(16, mp.cpu_count()))
    args = ap.parse_args()

    input_dir: Path = args.input_dir.expanduser()
    if not input_dir.is_dir():
        raise SystemExit(f"Folder tidak ditemukan: {input_dir}")

    out_dir = LANDMARKS_DIR / args.category
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fail_log_path = LOGS_DIR / f"ingest_videos_{args.category}_gagal.log"

    label_dirs = sorted(p for p in input_dir.iterdir() if p.is_dir())
    if not label_dirs:
        raise SystemExit("Tidak ada subfolder label di input-dir.")

    print(f"Memproses {len(label_dirs)} label kategori={args.category} dengan {args.workers} worker...")

    total_saved = 0
    total_failed = 0
    total_files = 0
    jobs = [(d, args.category, out_dir, args.max_frames, args.min_hand_ratio) for d in label_dirs]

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

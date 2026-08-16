"""Normalisasi aset video peraga BISINDO (idempoten).

Untuk setiap .mp4 di data/public/sign_media/bisindo (termasuk subfolder avatar
mis. female/):

1. Simpan salinan sumber asli ke data/sign_media_originals (sekali saja);
   proses ulang selalu membaca dari salinan asli agar kualitas tidak menurun.
2. Deteksi & potong frame diam di awal/akhir (freezedetect).
3. Deteksi & buang letterbox hitam (cropdetect) — crop, bukan pad.
4. Seragamkan ke rasio 4:3 960x720 (scale lalu center-crop), 30 fps.
5. Encode H.264 High, yuv420p, tanpa audio, -movflags +faststart, dengan
   penanda metadata agar file yang sudah dinormalisasi dilewati pada run
   berikutnya (idempoten; pakai --force untuk memproses ulang).
6. Sinkronkan tabel dictionary_entries + sign_media (duration_ms, URL ?v=hash).

Jalankan dari folder backend/:
    .venv/bin/python scripts/normalize_sign_media.py            # semua video
    .venv/bin/python scripts/normalize_sign_media.py --dry-run  # pratinjau
    .venv/bin/python scripts/normalize_sign_media.py --force    # paksa ulang
    .venv/bin/python scripts/normalize_sign_media.py --jobs 4   # paralel
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.mobile.db import init_db  # noqa: E402
from app.mobile.sign_media import media_root, sync_sign_media_dictionary  # noqa: E402

NORMALIZED_MARKER = "amertasign-normalized:v1"
TARGET_WIDTH = 960
TARGET_HEIGHT = 720
TARGET_FPS = 30
# Sisakan jeda tipis di sekitar gerakan agar potongan tidak terasa kasar.
TRIM_MARGIN_S = 0.12
MIN_OUTPUT_S = 0.4
FREEZE_NOISE = "-50dB"
FREEZE_MIN_S = 0.35

_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")
_FREEZE_START_RE = re.compile(r"freeze_start:\s*([0-9.]+)")
_FREEZE_END_RE = re.compile(r"freeze_end:\s*([0-9.]+)")


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


@dataclass
class ProbeInfo:
    duration_s: float
    width: int
    height: int
    comment: str


def probe(path: Path) -> ProbeInfo | None:
    result = run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-show_entries", "format=duration:format_tags=comment",
            "-of", "default=noprint_wrappers=1",
            str(path),
        ],
        timeout=60,
    )
    if result.returncode != 0:
        return None
    fields: dict[str, str] = {}
    for line in result.stdout.splitlines():
        key, _, value = line.partition("=")
        fields[key.strip()] = value.strip()
    try:
        return ProbeInfo(
            duration_s=float(fields.get("duration", "0") or 0),
            width=int(fields.get("width", "0") or 0),
            height=int(fields.get("height", "0") or 0),
            comment=fields.get("TAG:comment", ""),
        )
    except ValueError:
        return None


def detect_trim(path: Path, duration_s: float) -> tuple[float, float]:
    """Kembalikan (start, end) setelah membuang frame diam di tepi video."""
    result = run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-vf", f"freezedetect=n={FREEZE_NOISE}:d={FREEZE_MIN_S}",
            "-an", "-f", "null", "-",
        ]
    )
    log = result.stderr
    starts = [float(m) for m in _FREEZE_START_RE.findall(log)]
    ends = [float(m) for m in _FREEZE_END_RE.findall(log)]

    start, end = 0.0, duration_s
    if starts and starts[0] <= 0.15:
        # Video dibuka dengan frame diam → mulai dari akhir periode diam itu.
        first_end = ends[0] if ends and ends[0] > starts[0] else None
        if first_end is not None and first_end < duration_s:
            start = max(0.0, first_end - TRIM_MARGIN_S)
    if starts:
        last_start = starts[-1]
        last_has_end = len(ends) >= len(starts)
        last_end = ends[-1] if last_has_end else duration_s
        # Periode diam yang menempel ke akhir video → potong ekornya.
        if last_start > start and last_end >= duration_s - 0.15:
            end = min(duration_s, last_start + TRIM_MARGIN_S)
    if end - start < MIN_OUTPUT_S:
        return 0.0, duration_s
    return start, end


def detect_crop(path: Path, start: float, end: float) -> str | None:
    """Deteksi letterbox pada rentang terpotong; None bila tidak perlu crop."""
    result = run(
        [
            "ffmpeg", "-hide_banner", "-nostats",
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(path),
            "-vf", "cropdetect=limit=24:round=2:reset=0",
            "-an", "-f", "null", "-",
        ]
    )
    crops = Counter(_CROP_RE.findall(result.stderr))
    if not crops:
        return None
    (w, h, x, y), _ = crops.most_common(1)[0]
    width, height = int(w), int(h)
    info = probe(path)
    if info is None or width <= 0 or height <= 0:
        return None
    # Abaikan hasil tak masuk akal (crop < 50% luas frame).
    if width * height < 0.5 * info.width * info.height:
        return None
    if width == info.width and height == info.height:
        return None
    return f"crop={w}:{h}:{x}:{y}"


def normalize_video(src: Path, dst: Path, start: float, end: float, crop: str | None) -> bool:
    filters = []
    if crop:
        filters.append(crop)
    filters.extend(
        [
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase",
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT}",
            f"fps={TARGET_FPS}",
            "format=yuv420p",
        ]
    )
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-y",
        "-i", str(src),
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
        "-vf", ",".join(filters),
        "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "20",
        "-an",
        "-movflags", "+faststart",
        "-metadata", f"comment={NORMALIZED_MARKER}",
        str(dst),
    ]
    result = run(cmd, timeout=600)
    if result.returncode != 0:
        print(f"    GAGAL encode: {result.stderr.strip().splitlines()[-1] if result.stderr else '?'}")
        return False
    return True


def backup_path_for(video: Path) -> Path:
    root = media_root()
    backup_root = settings.data_dir / "sign_media_originals"
    return backup_root / video.relative_to(root.parent)


def process(video: Path, force: bool, dry_run: bool) -> str:
    info = probe(video)
    if info is None:
        return "gagal-probe"
    if info.comment == NORMALIZED_MARKER and not force:
        return "sudah"

    backup = backup_path_for(video)
    source = backup if backup.exists() else video
    src_info = probe(source) or info

    start, end = detect_trim(source, src_info.duration_s)
    crop = detect_crop(source, start, end)
    trimmed = end - start
    print(
        f"  {video.relative_to(media_root())}: {src_info.width}x{src_info.height} "
        f"{src_info.duration_s:.2f}s -> potong [{start:.2f}..{end:.2f}] "
        f"({trimmed:.2f}s){' + ' + crop if crop else ''}"
    )
    if dry_run:
        return "dry-run"

    if not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(video, backup)

    with tempfile.NamedTemporaryFile(
        suffix=".mp4", dir=str(video.parent), delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        if not normalize_video(source, tmp_path, start, end, crop):
            tmp_path.unlink(missing_ok=True)
            return "gagal-encode"
        tmp_path.replace(video)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="proses ulang semua video")
    parser.add_argument("--dry-run", action="store_true", help="tampilkan rencana tanpa menulis")
    parser.add_argument(
        "--jobs", type=int, default=1, help="jumlah video diproses paralel (default: 1)"
    )
    parser.add_argument("paths", nargs="*", help="file .mp4 tertentu (default: semua)")
    args = parser.parse_args()

    root = media_root()
    if not root.is_dir():
        print(f"Folder media tidak ditemukan: {root}")
        sys.exit(1)

    videos = (
        [Path(p).resolve() for p in args.paths]
        if args.paths
        else sorted(root.rglob("*.mp4"))
    )
    print(f"Menormalkan {len(videos)} video di {root}")
    stats: Counter[str] = Counter()
    if args.jobs > 1:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for result in pool.map(
                lambda video: process(video, force=args.force, dry_run=args.dry_run), videos
            ):
                stats[result] += 1
    else:
        for video in videos:
            stats[process(video, force=args.force, dry_run=args.dry_run)] += 1

    print(f"Hasil: {dict(stats)}")
    if not args.dry_run:
        init_db()
        changed = sync_sign_media_dictionary()
        print(f"Sinkronisasi kamus/sign_media: {changed} entri diperbarui.")


if __name__ == "__main__":
    main()

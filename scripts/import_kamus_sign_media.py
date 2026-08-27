#!/usr/bin/env python3
"""Impor video Kamus BISINDO (data/kamus) ke layout media kamus mobile.

Sumber (dataset peraga per avatar, hasil rekaman studio):
    data/kamus/Laki-laki/{Angka,Huruf,Kata}/*.mp4   -> avatar male (default)
    data/kamus/Perempuan/{Angka,Huruf,Kata}/*.mp4   -> avatar female

Target (layout yang dibaca app.mobile.sign_media):
    data/public/sign_media/bisindo/{alfabet,angka,kata}/<slug>.mp4
    data/public/sign_media/bisindo/female/{alfabet,angka,kata}/<slug>.mp4

Perilaku:
- Nama file di-slug-kan ("Apa Kabar.mp4" -> "apa-kabar.mp4").
- Stem yang hanya ada di Perempuan (mis. angka 50-90) ikut disalin ke folder
  male sebagai fallback agar entri kamus dasarnya tetap terbentuk (sinkronisasi
  melewati media avatar alternatif tanpa entri dasar).
- Saat file target diganti sumber baru, salinan asli lama di
  data/sign_media_originals ikut dihapus supaya normalize_sign_media memproses
  ulang dari sumber baru, bukan dari backup usang.
- Idempoten: sumber yang sudah pernah diimpor (checksum sama dengan backup
  atau target) dilewati.

Thumbnail (--thumbs) diambil dari frame tengah video untuk SEMUA kategori,
termasuk alfabet avatar male, agar preview menampilkan peraga yang sama dengan
videonya. Tambahkan --force untuk membuat ulang thumbnail yang sudah ada
(tanpa perlu menghapusnya manual), atau --pertahankan-foto-alfabet untuk
kembali ke perilaku lama yang menyimpan foto studio alfabet male.

Urutan pemakaian dari root repositori:
    backend/.venv/bin/python scripts/import_kamus_sign_media.py
    cd backend && .venv/bin/python scripts/normalize_sign_media.py --jobs 4 && cd ..
    backend/.venv/bin/python scripts/import_kamus_sign_media.py --thumbs
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings  # noqa: E402
from app.mobile.db import init_db  # noqa: E402
from app.mobile.sign_media import (  # noqa: E402
    DEFAULT_AVATAR,
    media_root,
    slugify,
    sync_sign_media_dictionary,
)

KAMUS_ROOT = ROOT / "data" / "kamus"
# folder kamus -> folder sign_media
_KAMUS_AVATARS = {"Laki-laki": "male", "Perempuan": "female"}
_KAMUS_CATEGORIES = {"Huruf": "alfabet", "Angka": "angka", "Kata": "kata"}


def _sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_file(a: Path, b: Path) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    return _sha1(a) == _sha1(b)


def _avatar_target_dir(avatar: str, folder_name: str) -> Path:
    root = media_root()
    base = root if avatar == DEFAULT_AVATAR else root / avatar
    return base / folder_name


def _backup_for(target: Path) -> Path:
    root = media_root()
    return settings.data_dir / "sign_media_originals" / target.relative_to(root.parent)


def _import_one(source: Path, target: Path) -> str:
    """Salin source -> target; kembalikan status untuk log."""
    backup = _backup_for(target)
    if backup.exists() and _same_file(source, backup):
        return "sudah"
    if not backup.exists() and target.exists() and _same_file(source, target):
        return "sudah"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if backup.exists():
        # Backup lama berasal dari sumber sebelumnya; buang agar normalisasi
        # membaca sumber baru.
        backup.unlink()
    return "impor"


def _collect_sources() -> dict[str, dict[str, dict[str, Path]]]:
    """{kategori_sign_media: {avatar: {slug: path_sumber}}}"""
    sources: dict[str, dict[str, dict[str, Path]]] = {
        folder: {avatar: {} for avatar in _KAMUS_AVATARS.values()}
        for folder in _KAMUS_CATEGORIES.values()
    }
    for kamus_avatar, avatar in _KAMUS_AVATARS.items():
        for kamus_cat, folder in _KAMUS_CATEGORIES.items():
            src_dir = KAMUS_ROOT / kamus_avatar / kamus_cat
            if not src_dir.is_dir():
                continue
            for video in sorted(src_dir.glob("*.mp4")):
                sources[folder][avatar][slugify(video.stem)] = video
    return sources


def import_videos() -> None:
    if not KAMUS_ROOT.is_dir():
        raise SystemExit(f"Folder kamus tidak ditemukan: {KAMUS_ROOT}")
    sources = _collect_sources()
    stats = {"impor": 0, "sudah": 0, "fallback": 0}
    for folder, per_avatar in sources.items():
        male = per_avatar[DEFAULT_AVATAR]
        for avatar, stems in per_avatar.items():
            for slug, source in stems.items():
                target = _avatar_target_dir(avatar, folder) / f"{slug}.mp4"
                stats[_import_one(source, target)] += 1
        # Stem yang hanya dimiliki avatar lain disalin ke male agar entri
        # kamus dasarnya terbentuk.
        for avatar, stems in per_avatar.items():
            if avatar == DEFAULT_AVATAR:
                continue
            for slug in sorted(set(stems) - set(male)):
                target = _avatar_target_dir(DEFAULT_AVATAR, folder) / f"{slug}.mp4"
                status = _import_one(stems[slug], target)
                if status == "impor":
                    stats["fallback"] += 1
                    print(f"  fallback male <- {avatar}: {folder}/{slug}")
                else:
                    stats[status] += 1
    print(f"Impor selesai: {stats}")
    print("Lanjutkan: cd backend && .venv/bin/python scripts/normalize_sign_media.py --jobs 4")


def _video_duration_s(path: Path) -> float:
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return max(float(result.stdout.strip() or 0), 0.0)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def build_thumbnails(*, force: bool = False, keep_alfabet_photos: bool = False) -> None:
    """Buat/segarkan thumbnail .jpg dari frame tengah tiap video.

    Semua kategori diperlakukan sama: preview diambil dari potongan video
    peraganya sendiri, sehingga orang di gambar selalu sama dengan orang di
    videonya.

    force: buat ulang walau .jpg sudah ada dan lebih baru dari videonya
        (menembus penyaring mtime, sehingga thumbnail lama benar-benar
        terganti tanpa perlu dihapus manual).
    keep_alfabet_photos: perilaku lama — foto studio alfabet avatar male
        (bentuk tangan statis) dipertahankan. Harus diminta eksplisit.
    """
    root = media_root()
    if not root.is_dir():
        raise SystemExit(f"Folder media tidak ditemukan: {root}")
    male_alfabet = root / "alfabet"
    made = skipped = failed = 0
    for video in sorted(root.rglob("*.mp4")):
        thumb = video.with_suffix(".jpg")
        if keep_alfabet_photos and video.parent == male_alfabet and thumb.exists():
            skipped += 1
            continue
        if not force and thumb.exists() and thumb.stat().st_mtime >= video.stat().st_mtime:
            skipped += 1
            continue
        midpoint = _video_duration_s(video) / 2
        # Tulis ke berkas sementara dulu: bila ffmpeg gagal di tengah jalan,
        # thumbnail lama tetap utuh.
        staged = thumb.with_name(f".{thumb.name}.tmp.jpg")
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{midpoint:.3f}", "-i", str(video),
                "-frames:v", "1", "-q:v", "3",
                str(staged),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0 and staged.exists() and staged.stat().st_size > 0:
            staged.replace(thumb)
            made += 1
        else:
            staged.unlink(missing_ok=True)
            failed += 1
            print(f"  GAGAL thumbnail {video.relative_to(root)}: {result.stderr.strip()[:120]}")
    print(f"Thumbnail: {made} dibuat, {skipped} dilewati, {failed} gagal")
    init_db()
    changed = sync_sign_media_dictionary()
    print(f"Sinkronisasi kamus/sign_media: {changed} entri diperbarui.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--thumbs",
        action="store_true",
        help="buat thumbnail dari video (jalankan setelah normalize_sign_media)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="buat ulang thumbnail walau .jpg sudah ada dan lebih baru dari videonya",
    )
    parser.add_argument(
        "--pertahankan-foto-alfabet",
        dest="keep_alfabet_photos",
        action="store_true",
        help="perilaku lama: foto studio alfabet avatar male tidak diganti",
    )
    args = parser.parse_args()
    if not args.thumbs and (args.force or args.keep_alfabet_photos):
        parser.error("--force dan --pertahankan-foto-alfabet hanya berlaku dengan --thumbs")
    if args.thumbs:
        build_thumbnails(force=args.force, keep_alfabet_photos=args.keep_alfabet_photos)
    else:
        import_videos()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

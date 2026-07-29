"""Sinkronisasi file media BISINDO ke tabel kamus mobile + aset per avatar.

Layout folder (data/public/sign_media/bisindo):
    <kategori>/<stem>.{jpg,mp4}          -> avatar default (male)
    female/<kategori>/<stem>.{jpg,mp4}   -> avatar female (opsional, boleh parsial)

Durasi video diukur sekali dengan ffprobe lalu disimpan di tabel sign_media;
file yang tidak berubah (mtime:size sama) tidak diprobe ulang. URL media diberi
query versi ?v=<hash isi file> agar aman di-cache immutable oleh klien.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import unicodedata
from pathlib import Path

from app.config import settings
from app.mobile.db import SessionLocal
from app.mobile.models import DictionaryEntry, SignMedia

AVATARS = ("male", "female")
DEFAULT_AVATAR = "male"
AVATAR_LABELS = {"male": "Laki-laki", "female": "Perempuan"}

_CATEGORIES = {
    "alfabet": "alfabet",
    "angka": "angka",
    "kata": "kata_umum",
}


def slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return "-".join(normalized.lower().strip().split())


def _display_word(stem: str, category: str) -> str:
    value = stem.replace("-", " ")
    if category == "alfabet":
        return value.upper()
    if category == "angka":
        return value
    return value.title()


def media_root() -> Path:
    return settings.data_dir / "public" / "sign_media" / "bisindo"


def _avatar_dir(avatar: str) -> Path:
    root = media_root()
    return root if avatar == DEFAULT_AVATAR else root / avatar


def _avatar_url_base(avatar: str, folder_name: str, stem: str) -> str:
    prefix = "/api/v1/media/bisindo"
    if avatar != DEFAULT_AVATAR:
        prefix = f"{prefix}/{avatar}"
    return f"{prefix}/{folder_name}/{stem}"


def _fingerprint(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def _content_version(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:10]


def probe_media(path: Path) -> tuple[int | None, int | None, int | None]:
    """Kembalikan (duration_ms, width, height) via ffprobe; None bila gagal."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-show_entries", "format=duration",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        payload = json.loads(result.stdout or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None, None, None

    streams = payload.get("streams") or [{}]
    width = streams[0].get("width")
    height = streams[0].get("height")
    duration_ms: int | None = None
    raw_duration = (payload.get("format") or {}).get("duration")
    try:
        if raw_duration is not None:
            duration_ms = round(float(raw_duration) * 1000)
            if duration_ms <= 0:
                duration_ms = None
    except (TypeError, ValueError):
        duration_ms = None
    return duration_ms, width, height


def _upsert_media(
    db, entry_id: str, avatar: str, media_type: str, path: Path, url_base: str
) -> SignMedia:
    media_id = f"{entry_id}:{avatar}:{media_type}"[:64]
    row = db.get(SignMedia, media_id)
    if row is None:
        row = SignMedia(id=media_id, entry_id=entry_id, avatar=avatar, media_type=media_type)
    fingerprint = _fingerprint(path)
    if row.src_fingerprint != fingerprint or not row.version:
        version = _content_version(path)
        if media_type == "video":
            duration_ms, width, height = probe_media(path)
        else:
            duration_ms, width, height = settings.sign_image_duration_ms, None, None
        row.duration_ms = duration_ms
        row.width = width
        row.height = height
        row.version = version
        row.src_fingerprint = fingerprint
    elif media_type == "image":
        # Durasi tahan gambar mengikuti konfigurasi terkini.
        row.duration_ms = settings.sign_image_duration_ms
    suffix = ".mp4" if media_type == "video" else ".jpg"
    row.url = f"{url_base}{suffix}?v={row.version}"
    db.add(row)
    return row


def sync_sign_media_dictionary() -> int:
    """Upsert media pada data/public/sign_media; aman dipanggil tiap startup."""
    root = media_root()
    if not root.is_dir():
        return 0
    changed = 0
    with SessionLocal() as db:
        seen_media_ids: set[str] = set()
        for avatar in AVATARS:
            avatar_root = _avatar_dir(avatar)
            if not avatar_root.is_dir():
                continue
            for folder_name, category in _CATEGORIES.items():
                folder = avatar_root / folder_name
                if not folder.is_dir():
                    continue
                stems = {path.stem for path in folder.iterdir() if path.is_file()}
                for stem in sorted(stems):
                    image = folder / f"{stem}.jpg"
                    video = folder / f"{stem}.mp4"
                    if not image.exists() and not video.exists():
                        continue
                    word = _display_word(stem, category)
                    entry_id = f"media-bi-{category[:4]}-{slugify(word)}"[:32]
                    entry = db.get(DictionaryEntry, entry_id)
                    if entry is None:
                        if avatar != DEFAULT_AVATAR:
                            # Media avatar alternatif tanpa entri dasar dilewati.
                            continue
                        entry = DictionaryEntry(id=entry_id)
                    if avatar == DEFAULT_AVATAR:
                        entry.word = word
                        entry.category = category
                        entry.type = "bisindo"
                        entry.description = (
                            f"Peragaan bentuk tangan BISINDO untuk huruf {word}."
                            if category == "alfabet"
                            else f"Peragaan gerakan BISINDO untuk {word}."
                        )
                    url_base = _avatar_url_base(avatar, folder_name, stem)
                    image_row = (
                        _upsert_media(db, entry_id, avatar, "image", image, url_base)
                        if image.exists()
                        else None
                    )
                    video_row = (
                        _upsert_media(db, entry_id, avatar, "video", video, url_base)
                        if video.exists()
                        else None
                    )
                    for row in (image_row, video_row):
                        if row is not None:
                            seen_media_ids.add(row.id)
                    if avatar == DEFAULT_AVATAR:
                        entry.image_url = image_row.url if image_row else ""
                        entry.video_url = video_row.url if video_row else ""
                        db.add(entry)
                    changed += 1
            # Flush agar entri baru pass male terlihat oleh db.get() pada pass
            # avatar berikutnya (session memakai autoflush=False).
            db.flush()
        # Bersihkan baris sign_media yang filenya sudah tidak ada.
        for row in db.query(SignMedia).all():
            if row.id not in seen_media_ids:
                db.delete(row)
        db.commit()
    return changed


def avatar_coverage(db) -> dict[str, float]:
    """Rasio entri kamus bisindo yang punya >=1 media untuk tiap avatar."""
    legacy_covered: set[str] = set()
    entry_ids: set[str] = set()
    rows = (
        db.query(DictionaryEntry.id, DictionaryEntry.image_url, DictionaryEntry.video_url)
        .filter(DictionaryEntry.type == "bisindo")
        .all()
    )
    for entry_id, image_url, video_url in rows:
        entry_ids.add(entry_id)
        if image_url or video_url:
            legacy_covered.add(entry_id)
    total = len(entry_ids)
    coverage: dict[str, float] = {}
    for avatar in AVATARS:
        if total == 0:
            coverage[avatar] = 0.0
            continue
        covered = {
            entry_id
            for (entry_id,) in db.query(SignMedia.entry_id)
            .filter(SignMedia.avatar == avatar, SignMedia.entry_id.in_(entry_ids))
            .distinct()
            .all()
        }
        if avatar == DEFAULT_AVATAR:
            # Kolom lama dictionary_entries tetap dihitung untuk DB yang belum
            # menjalankan sync sign_media.
            covered |= legacy_covered
        coverage[avatar] = round(len(covered) / total, 4)
    return coverage

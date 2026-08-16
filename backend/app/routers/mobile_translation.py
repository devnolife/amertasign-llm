"""Endpoint terjemahan mobile: teks → media isyarat BISINDO."""
from __future__ import annotations

import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Annotated, Callable, Literal

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.mobile.ai_client import recognize_media
from app.mobile.deps import ApiError, get_db, ok
from app.mobile.models import DictionaryEntry, SignMedia
from app.mobile.sign_media import AVATAR_LABELS, AVATARS, DEFAULT_AVATAR, avatar_coverage
from app.media_rules import (
    ALLOWED_MIME,
    IMAGE_EXTENSIONS,
    MAX_UPLOAD_BYTES,
    MAX_VIDEO_SECONDS,
    VIDEO_EXTENSIONS,
    video_duration_seconds,
)
from app.schemas.landmarks import RecognitionResult

router = APIRouter(prefix="/api/v1/translate", tags=["mobile-translation"])

_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ÿ]+(?:[-'][0-9A-Za-zÀ-ÿ]+)?", re.UNICODE)


class TextToSignRequest(BaseModel):
    """Body text-to-sign; field tak dikenal diabaikan demi kompatibilitas APK lama."""

    model_config = ConfigDict(extra="ignore")

    text: str = Field(min_length=1, max_length=500)
    signLanguageType: Literal["bisindo"] = "bisindo"
    # Avatar peraga opsional ("male"/"female"). Nilai tak dikenal diperlakukan
    # seperti tidak diisi agar request lama/baru tidak pernah gagal validasi.
    avatar: str | None = None


UploadedMedia = Annotated[UploadFile, File(description="Gambar atau video isyarat")]
RecognitionStage = Annotated[Literal["abjad", "angka", "kata", "auto"], Form()]

# Batas waktu pemrosesan AI (bagian 3 kontrak mobile); batasan berkas ada di
# app/media_rules.py agar sama persis dengan yang divalidasi ai-core.
_IMAGE_TIMEOUT_SECONDS = 45.0  # mobile menunggu 60 dtk untuk gambar
_VIDEO_TIMEOUT_SECONDS = 100.0  # mobile menunggu 120 dtk untuk video
_RECOGNITION_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sign-reco")


def _run_recognition(task: Callable[[], RecognitionResult], timeout_s: float) -> RecognitionResult:
    """Jalankan pengenalan dengan batas waktu agar request tidak menggantung."""
    future = _RECOGNITION_POOL.submit(task)
    try:
        return future.result(timeout=timeout_s)
    except FuturesTimeout:
        future.cancel()
        raise ApiError(
            504,
            "PROCESSING_TIMEOUT",
            "Analisis isyarat memakan waktu terlalu lama. Silakan coba lagi.",
        ) from None


def _absolute_url(request: Request, value: str) -> str:
    if not value or value.startswith(("http://", "https://")):
        return value
    return f"{str(request.base_url).rstrip('/')}/{value.lstrip('/')}"


_TEMPLATE_PREFIXES = (
    "peragaan bentuk tangan bisindo untuk ",
    "peragaan gerakan bisindo untuk ",
)


def _short_description(entry: DictionaryEntry) -> str:
    """Caption ringkas maks ~60 karakter; tanpa mengulang kata "BISINDO"."""
    if entry.category == "alfabet":
        return f"Huruf {entry.word.upper()}"
    if entry.category == "angka":
        return f"Angka {entry.word}"
    description = " ".join((entry.description or "").split())
    if not description or description.casefold().startswith(_TEMPLATE_PREFIXES):
        description = f"Isyarat {entry.word}"
    if len(description) > 60:
        description = description[:59].rstrip() + "…"
    return description


MediaMap = dict[tuple[str, str], dict[str, SignMedia]]


def _media_map(db: Session, entry_ids: set[str]) -> MediaMap:
    if not entry_ids:
        return {}
    rows = db.scalars(select(SignMedia).where(SignMedia.entry_id.in_(entry_ids))).all()
    mapping: MediaMap = {}
    for row in rows:
        mapping.setdefault((row.entry_id, row.avatar), {})[row.media_type] = row
    return mapping


def _unit(
    request: Request,
    entry: DictionaryEntry,
    token: str,
    match_type: str,
    avatar: str,
    media_map: MediaMap,
) -> dict:
    rows = media_map.get((entry.id, avatar), {})
    video = rows.get("video")
    image = rows.get("image")
    if avatar == DEFAULT_AVATAR:
        # Kolom lama dictionary_entries tetap jadi fallback untuk DB yang belum
        # menjalankan sync sign_media (kompatibilitas mundur).
        video_url = _absolute_url(request, video.url if video else entry.video_url)
        image_url = _absolute_url(request, image.url if image else entry.image_url)
    else:
        video_url = _absolute_url(request, video.url if video else "")
        image_url = _absolute_url(request, image.url if image else "")
    media_type = "video" if video_url else "image"
    if media_type == "video":
        duration_ms = video.duration_ms if video else None
    else:
        duration_ms = (
            image.duration_ms
            if image and image.duration_ms
            else settings.sign_image_duration_ms
        )
    return {
        "token": token,
        "word": entry.word,
        "category": entry.category,
        "description": _short_description(entry),
        "videoUrl": video_url,
        "imageUrl": image_url,
        "mediaUrl": video_url or image_url,
        "mediaType": media_type,
        "matchType": match_type,
        "durationMs": duration_ms,
        "avatar": avatar,
    }


@router.post("/text-to-sign")
def text_to_sign(
    body: TextToSignRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    """Petakan teks ke media kamus; kata tak dikenal dieja per huruf."""
    clean_text = " ".join(body.text.strip().split())
    if not clean_text:
        raise ApiError(400, "EMPTY_TEXT", "Teks tidak boleh kosong.")

    requested = (body.avatar or "").strip().lower()
    avatar_requested = requested if requested in AVATARS else DEFAULT_AVATAR

    entries = db.scalars(
        select(DictionaryEntry).where(DictionaryEntry.type == body.signLanguageType)
    ).all()
    if not entries:
        raise ApiError(
            503,
            "DICTIONARY_EMPTY",
            "Kamus media isyarat belum tersedia. Jalankan build_sign_media.py.",
        )

    media_map = _media_map(db, {entry.id for entry in entries})

    def resolve_avatar(entry: DictionaryEntry) -> str:
        # Fallback per unit: pakai avatar yang diminta hanya bila medianya ada;
        # avatar default selalu punya cadangan kolom lama dictionary_entries.
        if avatar_requested != DEFAULT_AVATAR and media_map.get((entry.id, avatar_requested)):
            return avatar_requested
        return DEFAULT_AVATAR

    def build_unit(entry: DictionaryEntry, token: str, match_type: str) -> dict:
        return _unit(request, entry, token, match_type, resolve_avatar(entry), media_map)

    by_word = {entry.word.casefold(): entry for entry in entries}
    by_letter = {
        entry.word.casefold(): entry
        for entry in entries
        if entry.category == "alfabet" and len(entry.word) == 1
    }

    # Utamakan kecocokan seluruh frasa/kata.
    exact = by_word.get(clean_text.casefold())
    if exact:
        units = [build_unit(exact, clean_text, "exact")]
        unmatched: list[str] = []
    else:
        units = []
        unmatched = []
        tokens = _TOKEN_RE.findall(clean_text)
        max_phrase_words = max((len(word.split()) for word in by_word), default=1)
        index = 0
        while index < len(tokens):
            # Cocokkan frasa terpanjang lebih dulu (mis. "terima kasih")
            # sebelum jatuh ke kata tunggal.
            entry = None
            span = 1
            for size in range(min(max_phrase_words, len(tokens) - index), 0, -1):
                candidate = " ".join(tokens[index : index + size])
                entry = by_word.get(candidate.casefold())
                if entry:
                    span = size
                    break
            if entry:
                units.append(build_unit(entry, " ".join(tokens[index : index + span]), "exact"))
                index += span
                continue

            token = tokens[index]
            index += 1
            # Fallback finger-spelling untuk kata yang belum ada di kamus.
            spelled = False
            for character in token:
                letter = by_letter.get(character.casefold())
                if letter:
                    units.append(build_unit(letter, character.upper(), "spelling"))
                    spelled = True
                elif character.isalnum():
                    unmatched.append(character)
            if not spelled:
                unmatched.append(token)

    if not units:
        raise ApiError(
            404,
            "SIGN_NOT_FOUND",
            "Belum ada media isyarat atau alfabet yang cocok untuk teks tersebut.",
        )

    avatar_fallback = any(unit["avatar"] != avatar_requested for unit in units)
    avatar_used = (
        avatar_requested
        if any(unit["avatar"] == avatar_requested for unit in units)
        else DEFAULT_AVATAR
    )

    return ok(
        {
            "text": clean_text,
            "signLanguageType": body.signLanguageType,
            "avatar": avatar_used,
            "avatarRequested": avatar_requested,
            "avatarFallback": avatar_fallback,
            "units": units,
            "unmatched": list(dict.fromkeys(unmatched)),
        }
    )


@router.get("/avatars")
def list_avatars(db: Session = Depends(get_db)) -> dict:
    """Ketersediaan karakter peraga beserta cakupan medianya."""
    coverage = avatar_coverage(db)
    return ok(
        {
            "avatars": [
                {
                    "id": avatar,
                    "label": AVATAR_LABELS[avatar],
                    "available": coverage.get(avatar, 0.0) > 0,
                    "coverage": coverage.get(avatar, 0.0),
                }
                for avatar in AVATARS
            ],
            "default": DEFAULT_AVATAR,
        }
    )


@router.post("/sign-to-text")
def sign_to_text(file: UploadedMedia, stage: RecognitionStage = "abjad") -> dict:
    """Kenali isyarat dari foto/video; stage "auto" memilih model terbaik sendiri."""
    suffix = Path(file.filename or "upload").suffix.lower()
    image_extensions = IMAGE_EXTENSIONS
    video_extensions = VIDEO_EXTENSIONS
    allowed = image_extensions | video_extensions
    if suffix not in allowed:
        raise ApiError(415, "UNSUPPORTED_MEDIA", "Gunakan gambar JPG/PNG atau video MP4/MOV.")
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type and content_type != "application/octet-stream" and content_type not in ALLOWED_MIME:
        raise ApiError(415, "UNSUPPORTED_MEDIA", "Format media tidak didukung. Gunakan JPG/PNG atau MP4.")
    if stage in {"abjad", "angka"} and suffix not in image_extensions:
        raise ApiError(
            400, "STAGE_MEDIA_MISMATCH", f"Mode {stage} membutuhkan gambar."
        )
    if stage == "kata" and suffix not in video_extensions:
        raise ApiError(400, "STAGE_MEDIA_MISMATCH", "Mode kata membutuhkan video.")

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp_path = Path(temp.name)
            total = 0
            while chunk := file.file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise ApiError(413, "FILE_TOO_LARGE", "Ukuran berkas maksimal 40 MB.")
                temp.write(chunk)

        if suffix in video_extensions:
            duration = video_duration_seconds(temp_path)
            if duration is not None and duration > MAX_VIDEO_SECONDS + 0.5:
                raise ApiError(400, "VIDEO_TOO_LONG", "Durasi video maksimal 15 detik.")

        media_path = temp_path
        filename = file.filename or f"upload{suffix}"
        timeout_s = (
            _IMAGE_TIMEOUT_SECONDS
            if suffix in image_extensions
            else _VIDEO_TIMEOUT_SECONDS
        )
        result = _run_recognition(
            lambda: recognize_media(media_path, stage, suffix, filename), timeout_s
        )
        return ok(result.model_dump())
    except ApiError:
        raise
    except ValueError as exc:
        raise ApiError(
            415, "UNSUPPORTED_MEDIA", "Media tidak dapat dibaca. Gunakan gambar JPG/PNG atau video MP4."
        ) from exc
    except RuntimeError as exc:
        raise ApiError(
            503, "AI_PROCESSING_FAILED", "Isyarat gagal dianalisis. Silakan coba lagi nanti."
        ) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

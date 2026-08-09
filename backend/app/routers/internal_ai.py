"""Endpoint internal ai-core: menerima berkas media dari backend mobile.

TIDAK boleh diekspos ke publik lewat nginx — hanya dijangkau backend mobile
melalui jaringan privat/tunnel, dan dilindungi token bersama bila diset.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, Header, UploadFile

from app.config import settings
from app.media_rules import MAX_VIDEO_SECONDS, VIDEO_EXTENSIONS, video_duration_seconds
from app.ml.media_recognition import recognize_media_file
from app.mobile.deps import ApiError, ok

router = APIRouter(prefix="/internal", tags=["internal"])


def _check_token(token: str | None) -> None:
    expected = settings.ai_core_token
    if expected and token != expected:
        raise ApiError(403, "FORBIDDEN", "Kamu tidak punya akses untuk tindakan ini.")


@router.post("/recognize-media")
def recognize_media(
    file: Annotated[UploadFile, File()],
    stage: Annotated[str, Form()] = "auto",
    x_internal_token: Annotated[str | None, Header()] = None,
) -> dict:
    _check_token(x_internal_token)

    suffix = Path(file.filename or "upload").suffix.lower()
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp_path = Path(temp.name)
            while chunk := file.file.read(1024 * 1024):
                temp.write(chunk)

        # Divalidasi ulang di sini: backend mobile boleh berjalan tanpa OpenCV,
        # sehingga pemeriksaan durasi di sisi sana bisa terlewat.
        if suffix in VIDEO_EXTENSIONS:
            duration = video_duration_seconds(temp_path)
            if duration is not None and duration > MAX_VIDEO_SECONDS + 0.5:
                raise ApiError(
                    400, "VIDEO_TOO_LONG", "Durasi video maksimal 15 detik."
                )

        result = recognize_media_file(temp_path, stage, suffix)
        return ok(result.model_dump())
    except ApiError:
        raise
    except ValueError as exc:
        raise ApiError(
            415, "UNSUPPORTED_MEDIA", "Media tidak dapat dibaca."
        ) from exc
    except RuntimeError as exc:
        raise ApiError(
            503, "AI_PROCESSING_FAILED", "Isyarat gagal dianalisis."
        ) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

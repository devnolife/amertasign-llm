"""Akses ke AI-core: langsung in-process atau lewat HTTP ke server AI.

Profil deploy diatur `AMERTASIGN_ROLE`:

- ``all`` / ``ai-core`` : model dimuat di proses ini, panggil langsung.
- ``mobile``            : proses ini tidak memuat model; berkas diunggah ke
  ai-core (``AMERTASIGN_AI_CORE_URL``) lewat endpoint internal.

Pemisahan ini membuat backend mobile di VPS tak perlu MediaPipe, scikit-learn,
maupun berkas model — cukup meneruskan berkas ke server AI.
"""
from __future__ import annotations

from pathlib import Path

from app.config import settings
from app.mobile.deps import ApiError
from app.schemas.landmarks import RecognitionResult

INTERNAL_RECOGNIZE_PATH = "/internal/recognize-media"


def is_remote() -> bool:
    return settings.role == "mobile"


def _remote_recognize(path: Path, stage: str, filename: str) -> RecognitionResult:
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - tergantung environment deploy
        raise ApiError(
            503, "AI_UNAVAILABLE", "Layanan pengenalan sedang tidak tersedia."
        ) from exc

    base_url = (settings.ai_core_url or "").rstrip("/")
    if not base_url:
        raise ApiError(
            503,
            "AI_UNAVAILABLE",
            "Layanan pengenalan belum dikonfigurasi. Hubungi admin.",
        )

    headers = {}
    if settings.ai_core_token:
        headers["X-Internal-Token"] = settings.ai_core_token

    try:
        with path.open("rb") as handle:
            response = httpx.post(
                f"{base_url}{INTERNAL_RECOGNIZE_PATH}",
                files={"file": (filename, handle, "application/octet-stream")},
                data={"stage": stage},
                headers=headers,
                timeout=settings.ai_core_timeout,
            )
    except httpx.TimeoutException as exc:
        raise ApiError(
            504,
            "PROCESSING_TIMEOUT",
            "Analisis isyarat memakan waktu terlalu lama. Silakan coba lagi.",
        ) from exc
    except httpx.HTTPError as exc:
        # Tunnel ke server AI putus: beri pesan jelas, bukan 500 tanpa konteks.
        raise ApiError(
            503, "AI_UNAVAILABLE", "Layanan pengenalan sedang tidak tersedia."
        ) from exc

    if response.status_code >= 400:
        payload = _safe_json(response)
        error = (payload or {}).get("error") or {}
        raise ApiError(
            response.status_code,
            str(error.get("code") or "AI_PROCESSING_FAILED"),
            str(error.get("message") or "Isyarat gagal dianalisis."),
        )

    payload = _safe_json(response) or {}
    data = payload.get("data", payload)
    return RecognitionResult.model_validate(data)


def _safe_json(response) -> dict | None:
    try:
        value = response.json()
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def recognize_media(path: Path, stage: str, suffix: str, filename: str) -> RecognitionResult:
    """Kenali isyarat pada berkas media, lokal atau lewat ai-core."""
    if is_remote():
        return _remote_recognize(path, stage, filename)

    from app.ml.media_recognition import recognize_media_file

    return recognize_media_file(path, stage, suffix)

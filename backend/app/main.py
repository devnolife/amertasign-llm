"""Entry point FastAPI untuk amertasign-llm backend."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

from app.config import settings
from app.mobile.db import init_db
from app.mobile.deps import ApiError
from app.mobile.sign_media import sync_sign_media_dictionary
from app.routers import health

logger = logging.getLogger("amertasign")

# Profil deploy menentukan router mana yang aktif (lihat AMERTASIGN_ROLE).
# Impor router AI sengaja ditunda: pada profil "mobile" paket berat (MediaPipe,
# scikit-learn, OpenCV) tidak perlu terpasang sama sekali.
_SERVES_AI = settings.role in {"all", "ai-core"}
_SERVES_MOBILE = settings.role in {"all", "mobile"}

app = FastAPI(title=settings.app_name, debug=settings.debug)
if _SERVES_MOBILE:
    init_db()
    if settings.auto_sync_sign_media:
        sync_sign_media_dictionary()


def _error_json(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "error": {"code": code, "message": message}},
    )


@app.exception_handler(ApiError)
async def api_error_handler(_: Request, exc: ApiError) -> JSONResponse:
    return _error_json(exc.status_code, exc.code, exc.message)


# Kode error stabil per status HTTP supaya mobile selalu menerima envelope
# JSON { success, error: { code, message } } — juga untuk error framework.
_HTTP_ERROR_CODES = {
    401: ("UNAUTHORIZED", "Sesi berakhir. Silakan masuk kembali."),
    403: ("FORBIDDEN", "Kamu tidak punya akses untuk tindakan ini."),
    404: ("NOT_FOUND", "Data yang diminta tidak ditemukan."),
    405: ("METHOD_NOT_ALLOWED", "Metode permintaan tidak didukung."),
    413: ("FILE_TOO_LARGE", "Berkas terlalu besar."),
    429: ("RATE_LIMITED", "Terlalu banyak permintaan. Coba lagi sebentar lagi."),
}


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    code, message = _HTTP_ERROR_CODES.get(
        exc.status_code, ("HTTP_ERROR", "Permintaan tidak dapat diproses.")
    )
    if isinstance(exc.detail, str) and exc.detail and exc.status_code not in _HTTP_ERROR_CODES:
        message = exc.detail
    return _error_json(exc.status_code, code, message)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    return _error_json(
        422, "VALIDATION_ERROR", "Data yang dikirim tidak valid. Periksa kembali isian kamu."
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    # Jangan bocorkan detail teknis ke klien; cukup catat di log server.
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return _error_json(
        500, "INTERNAL_ERROR", "Terjadi gangguan pada server. Silakan coba lagi."
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=settings.cors_origin_regex or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)

# Router AI — hanya di server AI (profil "ai-core"/"all").
if _SERVES_AI:
    from app.routers import compose, data, internal_ai, recognize, train

    app.include_router(recognize.router)
    app.include_router(data.router)
    app.include_router(train.router)
    app.include_router(compose.router)
    # Endpoint internal untuk backend mobile; jangan diekspos lewat nginx publik.
    app.include_router(internal_ai.router)

# API mobile (React Native / Expo) — lihat mobile.md
if _SERVES_MOBILE:
    from app.routers import (
        mobile_auth,
        mobile_dictionary,
        mobile_history,
        mobile_translation,
        mobile_users,
    )

    app.include_router(mobile_auth.router)
    app.include_router(mobile_history.router)
    app.include_router(mobile_dictionary.router)
    app.include_router(mobile_translation.router)
    app.include_router(mobile_users.router)

# Media peraga hasil scripts/build_sign_media.py. Folder selalu dibuat agar
# backend tetap bisa start sebelum proses build media pertama.
sign_media_dir = settings.data_dir / "public" / "sign_media"
if _SERVES_MOBILE:
    sign_media_dir.mkdir(parents=True, exist_ok=True)


class ImmutableStaticFiles(StaticFiles):
    """StaticFiles + Cache-Control immutable.

    Aset media memakai URL berversi (?v=<hash>), jadi konten pada satu URL tidak
    pernah berubah dan aman di-cache setahun tanpa revalidasi. Header ikut pada
    respons 200, 206 (Range), dan 304.
    """

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


if _SERVES_MOBILE:
    app.mount(
        "/api/v1/media",
        ImmutableStaticFiles(directory=sign_media_dir),
        name="sign-media",
    )


@app.get("/")
def root() -> dict:
    return {
        "app": settings.app_name,
        "role": settings.role,
        "docs": "/docs",
        "health": "/health",
    }

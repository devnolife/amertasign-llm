"""Endpoint health & info."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from fastapi import APIRouter

from app.config import settings

router = APIRouter(tags=["health"])

_STARTED_AT = datetime.now(timezone.utc).isoformat()


def _model_files() -> list:
    """Berkas model terpasang: MLP (.joblib) + GRU kata (.pt)."""
    files = list(settings.models_dir.glob("*.joblib"))
    files += list(settings.models_dir.glob("*.pt"))
    return sorted(files, key=lambda p: p.name)


@router.get("/health")
def health(models: bool = False) -> dict:
    names = [p.name for p in _model_files()]
    body = {
        "status": "ok",
        "app": settings.app_name,
        "models_available": names,
        "min_confidence": settings.min_confidence,
        "min_confidence_kata": settings.min_confidence_kata,
        "record_kata_payloads": settings.record_kata_payloads,
        "mirror_tta_statis": settings.mirror_tta_statis,
        "web_smoothing_statis": settings.web_smoothing_statis,
        "pembaca_web_statis": settings.pembaca_web_statis,
    }
    if models:
        # Fingerprint di bawah path /health agar tetap lolos routing tunnel
        # publik yang hanya meneruskan path tertentu ke backend.
        body.update(_models_fingerprint())
    return body


def _models_fingerprint() -> dict:
    models = {}
    for p in _model_files():
        models[p.name] = {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16],
            "size": p.stat().st_size,
            "modified_at": datetime.fromtimestamp(
                p.stat().st_mtime, tz=timezone.utc
            ).isoformat(),
        }
    return {"started_at": _STARTED_AT, "models": models}


@router.get("/health/models")
def health_models() -> dict:
    """Fingerprint model terpasang: checksum + mtime, untuk validasi deploy.

    Server memuat model secara lazy dan me-cache-nya di memori; started_at
    memastikan berkas di disk tidak lebih baru dari proses yang melayani.
    """
    return _models_fingerprint()

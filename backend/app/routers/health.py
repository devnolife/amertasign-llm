"""Endpoint health & info."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from fastapi import APIRouter

from app.config import settings

router = APIRouter(tags=["health"])

_STARTED_AT = datetime.now(timezone.utc).isoformat()


@router.get("/health")
def health() -> dict:
    models = sorted(p.name for p in settings.models_dir.glob("*.joblib"))
    return {
        "status": "ok",
        "app": settings.app_name,
        "models_available": models,
        "min_confidence": settings.min_confidence,
    }


@router.get("/health/models")
def health_models() -> dict:
    """Fingerprint model terpasang: checksum + mtime, untuk validasi deploy.

    Server memuat model secara lazy dan me-cache-nya di memori; started_at
    memastikan berkas di disk tidak lebih baru dari proses yang melayani.
    """
    models = {}
    for p in sorted(settings.models_dir.glob("*.joblib")):
        models[p.name] = {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16],
            "size": p.stat().st_size,
            "modified_at": datetime.fromtimestamp(
                p.stat().st_mtime, tz=timezone.utc
            ).isoformat(),
        }
    return {"started_at": _STARTED_AT, "models": models}

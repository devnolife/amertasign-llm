"""Perekam payload live stage kata untuk diagnosis live-vs-dataset (E4).

Aktif hanya bila settings.record_kata_payloads = True (env
AMERTASIGN_RECORD_KATA_PAYLOADS=1). Setiap panggilan /recognize_sequence stage
kata disimpan sebagai JSON berisi frame landmark mentah + hasil prediksi,
sehingga urutan yang benar-benar sampai ke backend saat live bisa dibandingkan
langsung dengan landmark dataset (jumlah frame, laju, tangan hilang, rentang
koordinat) tanpa mengubah frontend sama sekali.
"""
from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING

from app.config import settings

if TYPE_CHECKING:  # impor ringan; hindari siklus saat runtime
    from app.schemas.landmarks import RecognitionResult, SequencePayload

_MAX_FILES = 500  # jaga-jaga supaya folder tidak membengkak tanpa batas


def record_kata_payload(payload: "SequencePayload", result: "RecognitionResult") -> None:
    """Simpan payload+hasil ke data/live_payloads/ (best-effort, tak pernah raise)."""
    if not settings.record_kata_payloads:
        return
    try:
        out_dir = settings.data_dir / "live_payloads"
        out_dir.mkdir(parents=True, exist_ok=True)
        if sum(1 for _ in out_dir.glob("kata_*.json")) >= _MAX_FILES:
            return
        label = result.text or (result.candidates[0].label if result.candidates else "kosong")
        aman = re.sub(r"[^A-Za-z0-9_-]", "_", label) or "kosong"
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
        rec = {
            "ts": time.time(),
            "mode": payload.mode,
            "stage": payload.stage,
            "n_frames": len(payload.frames),
            "result": {
                "text": result.text,
                "confidence": result.confidence,
                "note": result.note,
                "candidates": [
                    {"label": c.label, "confidence": c.confidence}
                    for c in result.candidates
                ],
            },
            "frames": [
                [hand.model_dump() for hand in frame] for frame in payload.frames
            ],
        }
        path = out_dir / f"kata_{stamp}_{aman}.json"
        path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001 - perekam tak boleh mengganggu prediksi
        return

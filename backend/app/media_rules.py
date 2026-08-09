"""Aturan berkas media unggahan — sengaja bebas dependensi ML.

Dipakai router mobile (yang pada profil "mobile" tidak memuat MediaPipe/sklearn)
maupun inti pengenalan di ai-core, sehingga batasannya selalu sama di kedua sisi.
"""
from __future__ import annotations

from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

MAX_UPLOAD_BYTES = 40 * 1024 * 1024
MAX_VIDEO_SECONDS = 15.0

ALLOWED_MIME = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
    "video/mp4",
    "video/quicktime",
    "video/x-msvideo",
    "video/x-matroska",
    "video/webm",
}


def video_duration_seconds(path: Path) -> float | None:
    """Durasi video via metadata; None bila tidak bisa ditentukan (fail-open).

    OpenCV diimpor malas: pada profil "mobile" paket ini boleh tidak terpasang,
    dan pemeriksaan durasi tetap dilakukan ulang di ai-core.
    """
    try:
        import cv2
    except ImportError:
        return None
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if fps <= 0 or frames <= 0:
            return None
        return frames / fps
    finally:
        capture.release()

"""Ekstraksi landmark MediaPipe dari gambar/video yang diunggah mobile."""
from __future__ import annotations

from pathlib import Path

from app.config import PROJECT_ROOT, settings
from app.ml.hand_quality import clean_hands

# Lokasi berkas HandLandmarker. Sejak frontend dipindah ke repo terpisah
# (devnolife/amertasign-nextjs), aset ini tidak lagi ada di PROJECT_ROOT/frontend
# melainkan di repo web yang bersebelahan. Kandidat dicoba berurutan agar backend
# tetap jalan pada tata letak lama maupun baru; override lewat
# AMERTASIGN_HAND_MODEL_PATH.
_MODEL_RELATIVE = Path("public") / "mediapipe" / "models" / "hand_landmarker.task"
_HAND_MODEL_CANDIDATES = (
    PROJECT_ROOT.parent / "web" / _MODEL_RELATIVE,
    PROJECT_ROOT / "frontend" / _MODEL_RELATIVE,
    PROJECT_ROOT / "backend" / "models" / "hand_landmarker.task",
)


def hand_model_path() -> Path:
    """Cari berkas HandLandmarker; diselesaikan saat dipanggil, bukan saat impor.

    Resolusi saat impor membuat berkas yang baru disalin setelah proses hidup
    tidak pernah terbaca sampai backend di-restart.
    """
    override = (settings.hand_model_path or "").strip()
    if override:
        return Path(override).expanduser()
    for candidate in _HAND_MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    return _HAND_MODEL_CANDIDATES[0]


def _require_hand_model() -> Path:
    path = hand_model_path()
    if not path.exists():
        tried = "\n  ".join(str(c) for c in _HAND_MODEL_CANDIDATES)
        raise RuntimeError(
            "Model HandLandmarker tidak ditemukan. Setel AMERTASIGN_HAND_MODEL_PATH "
            f"atau letakkan berkas di salah satu lokasi:\n  {tried}"
        )
    return path


# Confidence bertingkat untuk gambar sulit; 0.5 adalah bawaan MediaPipe.
_DETECT_CONFIDENCES = (0.5, 0.3, 0.15)


def _equalize(bgr):
    """Ratakan histogram kanal luminance agar tangan lebih kontras."""
    import cv2

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _imports():
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import (
            HandLandmarker,
            HandLandmarkerOptions,
            RunningMode,
        )
    except ImportError as exc:  # pragma: no cover - tergantung environment deploy
        raise RuntimeError(
            "MediaPipe/OpenCV belum terpasang pada backend."
        ) from exc
    return cv2, mp, BaseOptions, HandLandmarker, HandLandmarkerOptions, RunningMode


def _to_hands(result) -> list[dict]:
    hands: list[dict] = []
    landmarks_list = getattr(result, "hand_landmarks", None) or []
    handedness_list = getattr(result, "handedness", None) or []
    for index, hand_landmarks in enumerate(landmarks_list):
        handedness = "Right"
        score = 1.0
        if index < len(handedness_list) and handedness_list[index]:
            category = handedness_list[index][0]
            handedness = category.category_name or "Right"
            score = float(category.score or 1.0)
        hands.append(
            {
                "handedness": handedness,
                "score": score,
                "landmarks": [
                    {"x": float(lm.x), "y": float(lm.y), "z": float(lm.z)}
                    for lm in hand_landmarks
                ],
            }
        )
    # Bersihkan tangan hantu & handedness ganda sebelum masuk pipeline fitur
    # (bug lapangan: "3" terbaca "13", "11" terbaca "1").
    return clean_hands(hands)


def image_hands(path: Path, num_hands: int = 2) -> list[dict]:
    """Landmark tangan dari satu gambar, dengan fallback bila deteksi gagal.

    Foto kiriman pengguna sering sulit: cahaya kurang, kontras rendah, atau
    tangan kecil di frame. Pada confidence bawaan MediaPipe banyak yang gagal
    total sehingga aplikasi hanya membalas "Tidak ada tangan terdeteksi".
    Karena itu deteksi diulang dengan confidence lebih longgar dan versi yang
    kontrasnya diratakan — mengikuti pipeline ingest bisindo-training. Percobaan
    tambahan hanya berjalan ketika percobaan sebelumnya gagal, jadi gambar yang
    mudah tetap secepat sebelumnya.
    """
    cv2, mp, BaseOptions, HandLandmarker, Options, RunningMode = _imports()
    model_path = _require_hand_model()
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError("Gambar tidak dapat dibaca.")

    for variant in (frame, _equalize(frame)):
        rgb = cv2.cvtColor(variant, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        for confidence in _DETECT_CONFIDENCES:
            options = Options(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=RunningMode.IMAGE,
                num_hands=num_hands,
                min_hand_detection_confidence=confidence,
                min_hand_presence_confidence=confidence,
            )
            with HandLandmarker.create_from_options(options) as detector:
                result = detector.detect(image)
            hands = _to_hands(result)
            if hands:
                return hands
    return []


def video_sampled_frame_hands(
    path: Path,
    positions: tuple[float, ...] = (0.35, 0.45, 0.5, 0.55, 0.65),
    num_hands: int = 2,
) -> list[list[dict]]:
    """Landmark dari beberapa frame diam di sekitar tengah video (untuk stage auto).

    Tiap frame dideteksi dalam mode IMAGE (independen), sehingga hasilnya setara
    dengan foto tunggal yang dikirim ke model abjad.
    """
    cv2, mp, BaseOptions, HandLandmarker, Options, RunningMode = _imports()
    model_path = _require_hand_model()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Video tidak dapat dibaca.")
    sampled: list[list[dict]] = []
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 0:
            return []
        indices = sorted(
            {min(frame_count - 1, max(0, int(frame_count * pos))) for pos in positions}
        )
        options = Options(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.IMAGE,
            num_hands=num_hands,
        )
        with HandLandmarker.create_from_options(options) as detector:
            for index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                )
                sampled.append(_to_hands(result))
    finally:
        capture.release()
    return sampled


def video_hands_timed(
    path: Path, num_hands: int = 2, stride: int = 2
) -> tuple[list[list[dict]], list[int]]:
    """Landmark per frame video + timestamp milidetiknya (untuk segmentasi).

    Frame tanpa deteksi di awal/akhir dibuang; yang di tengah dipertahankan
    (list tangan kosong) sebagai penanda jeda antar gerakan.
    """
    cv2, mp, BaseOptions, HandLandmarker, Options, RunningMode = _imports()
    model_path = _require_hand_model()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Video tidak dapat dibaca.")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    options = Options(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_hands=num_hands,
    )
    frames: list[list[dict]] = []
    timestamps: list[int] = []
    detected: list[bool] = []
    frame_index = 0
    try:
        with HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index % stride == 0:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    timestamp_ms = int(frame_index * 1000.0 / fps)
                    result = detector.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                        timestamp_ms,
                    )
                    hands = _to_hands(result)
                    frames.append(hands)
                    timestamps.append(timestamp_ms)
                    detected.append(bool(hands))
                frame_index += 1
    finally:
        capture.release()

    if not any(detected):
        return [], []
    first = detected.index(True)
    last = len(detected) - 1 - detected[::-1].index(True)
    return frames[first : last + 1], timestamps[first : last + 1]


def video_hands(path: Path, num_hands: int = 2, stride: int = 2) -> list[list[dict]]:
    frames, _ = video_hands_timed(path, num_hands=num_hands, stride=stride)
    return frames

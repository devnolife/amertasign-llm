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

# Video sulit (motion blur, cahaya kurang): pass standar bisa kehilangan
# mayoritas frame. Bila rasio frame bertangan < ambang ini, deteksi diulang
# dengan confidence longgar (lalu + perataan kontras); hasil terbaik dipakai.
_VIDEO_RETRY_RATIO = 0.25

# Jeda tanpa-deteksi DI TENGAH rentang bertangan yang lebih pendek dari ini
# kemungkinan besar dropout deteksi (motion blur kamera HP), bukan jeda
# sengaja pengguna — frame-frame itu dicoba ulang dengan tangga
# confidence+kontras supaya satu gestur tidak terbelah dua oleh aturan jeda
# 300 ms segmenter kata.
_GAP_REPAIR_MAX_MS = 900
# Batas total frame yang dicoba ulang per video (jaga biaya komputasi).
_GAP_REPAIR_MAX_FRAMES = 40


def _set_auto_orientation(capture) -> None:
    """Terapkan metadata rotasi video HP (portrait) bila OpenCV mendukungnya.

    Video ponsel disimpan landscape + tag rotasi; tanpa ini sebagian build
    OpenCV membaca frame miring 90 derajat sehingga tangan nyaris tak pernah
    terdeteksi dan landmark yang lolos pun salah orientasi.
    """
    import cv2

    prop = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    if prop is not None:
        capture.set(prop, 1)


def _interior_gap_runs(
    detected: list[bool], timestamps: list[int], max_ms: int = _GAP_REPAIR_MAX_MS
) -> list[list[int]]:
    """Run indeks frame tanpa deteksi yang DIAPIT deteksi dan berdurasi singkat.

    Durasi diukur dari deteksi terakhir sebelum run sampai deteksi pertama
    sesudahnya. Jeda panjang (pengguna memang berhenti antar kata) dan jeda di
    awal/akhir video TIDAK ikut — hanya kandidat dropout deteksi yang
    dikembalikan.
    """
    runs: list[list[int]] = []
    if not any(detected):
        return runs
    first = detected.index(True)
    last = len(detected) - 1 - detected[::-1].index(True)
    index = first + 1
    while index < last:
        if detected[index]:
            index += 1
            continue
        end = index
        while end <= last and not detected[end]:
            end += 1
        if timestamps[end] - timestamps[index - 1] <= max_ms:
            runs.append(list(range(index, end)))
        index = end
    return runs


def _repair_interior_gaps(
    path: Path,
    frames: list[list[dict]],
    timestamps: list[int],
    detected: list[bool],
    stride: int,
    num_hands: int,
) -> None:
    """Deteksi ulang frame dropout di tengah gestur (in-place pada frames/detected).

    Elemen ke-i berasal dari frame sumber i*stride (lihat _video_pass), jadi
    frame yang gagal bisa dibaca ulang lalu dilewatkan tangga retry
    _detect_frame_hands. Gagal lagi -> dibiarkan kosong (jeda asli tetap jeda).
    """
    indices = [i for run in _interior_gap_runs(detected, timestamps) for i in run]
    if not indices:
        return
    indices = indices[:_GAP_REPAIR_MAX_FRAMES]
    cv2, *_rest = _imports()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return
    try:
        _set_auto_orientation(capture)
        for i in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, i * stride)
            ok, frame = capture.read()
            if not ok:
                continue
            hands = _detect_frame_hands(frame, num_hands)
            if hands:
                frames[i] = hands
                detected[i] = True
    finally:
        capture.release()


def _equalize(bgr):
    """Ratakan histogram kanal luminance agar tangan lebih kontras."""
    import cv2

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


# Unggahan mobile kerap dikompresi aplikasi/OS ke resolusi rendah (mis. 240-360p)
# sebelum sampai server; pada frame sekecil itu tangan tinggal puluhan piksel
# dan deteksi MediaPipe gampang gagal. Frame bersisi terpendek < ambang ini
# diperbesar dulu (INTER_CUBIC) sampai sisi terpendeknya = ambang. Landmark
# keluaran MediaPipe ternormalisasi 0-1 sehingga tidak perlu koreksi koordinat;
# video/gambar beresolusi normal tidak tersentuh (no-op).
_MIN_SHORT_SIDE = 480


def _upscale_if_small(frame):
    """Perbesar frame BGR bila sisi terpendeknya < _MIN_SHORT_SIDE piksel."""
    import cv2

    height, width = frame.shape[:2]
    short = min(height, width)
    if short >= _MIN_SHORT_SIDE:
        return frame
    scale = _MIN_SHORT_SIDE / short
    return cv2.resize(
        frame,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_CUBIC,
    )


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


def _detect_frame_hands(frame, num_hands: int) -> list[dict]:
    """Deteksi satu frame BGR dengan tangga retry (confidence longgar + kontras).

    Urutan sama dengan pipeline ingest bisindo-training: varian asli lalu
    equalize, masing-masing dgn confidence menurun. Berhenti begitu ada tangan.
    """
    cv2, mp, BaseOptions, HandLandmarker, Options, RunningMode = _imports()
    model_path = _require_hand_model()
    frame = _upscale_if_small(frame)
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
    cv2, *_rest = _imports()
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError("Gambar tidak dapat dibaca.")
    return _detect_frame_hands(frame, num_hands)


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
    _set_auto_orientation(capture)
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
                rgb = cv2.cvtColor(_upscale_if_small(frame), cv2.COLOR_BGR2RGB)
                result = detector.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                )
                hands = _to_hands(result)
                if not hands:
                    # Frame sulit (blur/gelap): ulangi dgn tangga confidence+kontras.
                    hands = _detect_frame_hands(frame, num_hands)
                sampled.append(hands)
    finally:
        capture.release()
    return sampled


def _video_pass(
    path: Path,
    num_hands: int,
    stride: int,
    confidence: float | None = None,
    equalize: bool = False,
) -> tuple[list[list[dict]], list[int], list[bool]]:
    """Satu lintasan deteksi RunningMode.VIDEO; confidence None = bawaan."""
    cv2, mp, BaseOptions, HandLandmarker, Options, RunningMode = _imports()
    model_path = _require_hand_model()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Video tidak dapat dibaca.")
    _set_auto_orientation(capture)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    extra = (
        {
            "min_hand_detection_confidence": confidence,
            "min_hand_presence_confidence": confidence,
        }
        if confidence is not None
        else {}
    )
    options = Options(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_hands=num_hands,
        **extra,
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
                    if equalize:
                        frame = _equalize(frame)
                    rgb = cv2.cvtColor(_upscale_if_small(frame), cv2.COLOR_BGR2RGB)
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
    return frames, timestamps, detected


def video_hands_timed(
    path: Path, num_hands: int = 2, stride: int = 2
) -> tuple[list[list[dict]], list[int]]:
    """Landmark per frame video + timestamp milidetiknya (untuk segmentasi).

    Frame tanpa deteksi di awal/akhir dibuang; yang di tengah dipertahankan
    (list tangan kosong) sebagai penanda jeda antar gerakan.

    Video sulit (motion blur, cahaya kurang) kerap gagal pada confidence bawaan
    sehingga kata tak terdeteksi sama sekali. Bila frame bertangan < ambang,
    deteksi diulang bertingkat (confidence longgar, lalu + perataan kontras)
    dan lintasan dengan frame bertangan terbanyak dipakai — video mudah tetap
    satu lintasan cepat seperti sebelumnya.
    """
    best = _video_pass(path, num_hands, stride)
    ratio = (sum(best[2]) / len(best[2])) if best[2] else 0.0
    if ratio < _VIDEO_RETRY_RATIO:
        for confidence, equalize in ((0.3, False), (0.15, True)):
            attempt = _video_pass(path, num_hands, stride, confidence, equalize)
            attempt_ratio = (
                (sum(attempt[2]) / len(attempt[2])) if attempt[2] else 0.0
            )
            if attempt_ratio > ratio:
                best, ratio = attempt, attempt_ratio
            if ratio >= _VIDEO_RETRY_RATIO:
                break

    frames, timestamps, detected = best
    if not any(detected):
        return [], []
    # Dropout deteksi singkat di TENGAH gestur diperbaiki di sini, di sumbernya:
    # tanpa ini satu gestur bisa terbelah dua oleh aturan jeda 300 ms segmenter
    # (dua belahan pendek -> keduanya salah/di bawah ambang). Jeda panjang milik
    # pengguna tidak disentuh sehingga pemisahan multi-kata tetap bekerja.
    _repair_interior_gaps(path, frames, timestamps, detected, stride, num_hands)
    first = detected.index(True)
    last = len(detected) - 1 - detected[::-1].index(True)
    return frames[first : last + 1], timestamps[first : last + 1]


def video_hands(path: Path, num_hands: int = 2, stride: int = 2) -> list[list[dict]]:
    frames, _ = video_hands_timed(path, num_hands=num_hands, stride=stride)
    return frames

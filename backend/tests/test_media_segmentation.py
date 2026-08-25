"""Tes segmentasi gestur aturan-web pada pembaca video unggahan (media_recognition).

Menjamin jalur video HP memberi masukan yang SAMA ke model dengan jalur web
(lib/config.ts): hanya frame bertangan, throttle 50 ms, segmen ditutup pada
jeda tangan >=300 ms atau durasi >=4 dtk, segmen <8 frame dibuang.
"""
from __future__ import annotations

import app.ml.media_recognition as mr
from app.schemas.landmarks import Candidate, RecognitionResult


def _hand() -> dict:
    return {
        "handedness": "Right",
        "score": 0.99,
        "landmarks": [{"x": 0.5, "y": 0.5, "z": 0.0} for _ in range(21)],
    }


def _result(text: str, confidence: float) -> RecognitionResult:
    return RecognitionResult(
        text=text,
        kind="kata" if text else None,
        confidence=confidence,
        candidates=(
            [Candidate(label=text, confidence=confidence, kind="kata")] if text else []
        ),
        mode="BISINDO",
        stage="kata",
        model_loaded=True,
        note=None if text else "Isyarat belum dikenali, coba ulangi.",
    )


def test_gesture_segments_throttle_50ms() -> None:
    # Frame tiap 20 ms selama ~1 dtk: hanya yang berjarak >=50 ms yang diambil.
    timestamps = list(range(0, 1000, 20))
    frames = [[_hand()] for _ in timestamps]
    segments = mr._gesture_segments(frames, timestamps)
    assert len(segments) == 1
    _, _, seg_frames = segments[0]
    # 0, 60, 120, ... 960 -> 17 frame (kelipatan 60 karena 40<50 dilewati).
    assert len(seg_frames) == 17


def test_gesture_segments_split_on_hand_gap() -> None:
    # Dua gestur dipisah jeda tanpa tangan 400 ms -> dua segmen.
    timestamps = list(range(0, 550, 50)) + list(range(900, 1450, 50))
    frames = [[_hand()] for _ in timestamps]
    segments = mr._gesture_segments(frames, timestamps)
    assert len(segments) == 2
    assert all(len(seg) >= mr._SEQ_MIN_FRAMES for _, _, seg in segments)


def test_gesture_segments_split_on_max_duration() -> None:
    # Tangan terus terlihat 9 dtk -> terpecah tiap 4 dtk seperti web.
    timestamps = list(range(0, 9100, 100))
    frames = [[_hand()] for _ in timestamps]
    segments = mr._gesture_segments(frames, timestamps)
    assert len(segments) == 3


def test_gesture_segments_discard_short() -> None:
    # 5 frame bertangan (<8) tidak dianggap gestur valid.
    timestamps = list(range(0, 250, 50))
    frames = [[_hand()] for _ in timestamps]
    assert mr._gesture_segments(frames, timestamps) == []


def test_gesture_segments_skip_empty_frames() -> None:
    # Frame kosong di tengah tidak pernah masuk segmen (web tak mengirimnya).
    timestamps = list(range(0, 1000, 50))
    frames = [[_hand()] if i % 4 else [] for i in range(len(timestamps))]
    segments = mr._gesture_segments(frames, timestamps)
    for _, _, seg_frames in segments:
        assert all(hands for hands in seg_frames)


def test_kata_video_result_joins_two_gestures(monkeypatch) -> None:
    # Video berisi dua gestur terpisah jeda -> dua kata digabung spasi.
    timestamps = list(range(0, 500, 50)) + list(range(900, 1400, 50))
    frames = [[_hand()] for _ in timestamps]
    monkeypatch.setattr(mr, "video_hands_timed", lambda path: (frames, timestamps))

    answers = iter([_result("Halo", 0.91), _result("Makan", 0.87)])
    seen_lengths: list[int] = []

    def fake_predict(payload):
        seen_lengths.append(len(payload.frames))
        return next(answers)

    monkeypatch.setattr(mr, "predict_sequence", fake_predict)
    result = mr._kata_video_result(None)
    assert result.text == "Halo Makan"
    assert result.stage == "kata"
    # Model hanya menerima frame segmen (10+10), bukan seluruh video.
    assert seen_lengths == [10, 10]


def test_kata_video_result_short_clip_fallback(monkeypatch) -> None:
    # Rekaman terlalu singkat utk aturan web -> jatuh ke perilaku lama
    # (seluruh frame) supaya tetap ada jawaban.
    timestamps = list(range(0, 250, 50))
    frames = [[_hand()] for _ in timestamps]
    monkeypatch.setattr(mr, "video_hands_timed", lambda path: (frames, timestamps))

    captured: dict = {}

    def fake_predict(payload):
        captured["n"] = len(payload.frames)
        return _result("Air", 0.7)

    monkeypatch.setattr(mr, "predict_sequence", fake_predict)
    result = mr._kata_video_result(None)
    assert result.text == "Air"
    assert captured["n"] == len(frames)


def test_kata_video_result_rescues_split_gesture(monkeypatch) -> None:
    # Satu gestur terbelah dropout deteksi 450 ms -> kedua belahan di bawah
    # ambang; gabungan bertetangga dinilai ulang dan dipakai.
    timestamps = list(range(0, 500, 50)) + list(range(900, 1400, 50))
    frames = [[_hand()] for _ in timestamps]
    monkeypatch.setattr(mr, "video_hands_timed", lambda path: (frames, timestamps))

    seen_lengths: list[int] = []

    def fake_predict(payload):
        seen_lengths.append(len(payload.frames))
        if len(payload.frames) == 20:  # gabungan kedua belahan
            return _result("Halo", 0.72)
        return _result("", 0.31)  # belahan sendiri-sendiri gagal ambang

    monkeypatch.setattr(mr, "predict_sequence", fake_predict)
    result = mr._kata_video_result(None)
    assert result.text == "Halo"
    assert seen_lengths == [10, 10, 20]
    assert len(result.segments) == 1
    assert result.segments[0].startMs == 0
    assert result.segments[0].endMs == timestamps[-1]


def test_kata_video_result_collapses_repeated_label(monkeypatch) -> None:
    # Gestur terbelah tapi KEDUA belahan lolos ambang dgn label sama ->
    # digabung jadi satu kata, bukan "Halo Halo".
    timestamps = list(range(0, 500, 50)) + list(range(900, 1400, 50))
    frames = [[_hand()] for _ in timestamps]
    monkeypatch.setattr(mr, "video_hands_timed", lambda path: (frames, timestamps))

    def fake_predict(payload):
        if len(payload.frames) == 20:  # percobaan gabungan (tidak lebih yakin)
            return _result("Halo", 0.75)
        return _result("Halo", 0.80)

    monkeypatch.setattr(mr, "predict_sequence", fake_predict)
    result = mr._kata_video_result(None)
    assert result.text == "Halo"
    assert len(result.segments) == 1


def test_kata_video_result_no_rescue_when_confident(monkeypatch) -> None:
    # Dua gestur berbeda sama-sama lolos ambang -> multi-kata seperti biasa,
    # TANPA panggilan prediksi tambahan (penyelamat tidak boleh aktif).
    timestamps = list(range(0, 500, 50)) + list(range(900, 1400, 50))
    frames = [[_hand()] for _ in timestamps]
    monkeypatch.setattr(mr, "video_hands_timed", lambda path: (frames, timestamps))

    answers = iter([_result("Halo", 0.91), _result("Makan", 0.87)])
    seen_lengths: list[int] = []

    def fake_predict(payload):
        seen_lengths.append(len(payload.frames))
        return next(answers)

    monkeypatch.setattr(mr, "predict_sequence", fake_predict)
    result = mr._kata_video_result(None)
    assert result.text == "Halo Makan"
    assert seen_lengths == [10, 10]


def test_interior_gap_runs_only_short_interior() -> None:
    # Hanya jeda tanpa-deteksi yang DIAPIT deteksi dan <=900 ms yang jadi
    # kandidat perbaikan; jeda panjang (pengguna berhenti) & tepi video tidak.
    from app.ml.media_landmarks import _interior_gap_runs

    detected = (
        [False] * 2  # tepi awal: bukan kandidat
        + [True] * 5
        + [False] * 3  # dropout singkat (~264 ms): kandidat
        + [True] * 5
        + [False] * 20  # jeda panjang (~1,4 dtk): jeda asli pengguna
        + [True] * 3
        + [False] * 2  # tepi akhir: bukan kandidat
    )
    timestamps = [i * 66 for i in range(len(detected))]
    assert _interior_gap_runs(detected, timestamps) == [[7, 8, 9]]


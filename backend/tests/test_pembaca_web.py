"""Tes pembaca web utuh (label TAMPIL) & arbitrase auto kata-dulu (26 Agu).

Pembaca web utuh = salinan pengalaman pengguna web live untuk stage
abjad/angka pada video: gating ambang per frame (perilaku /recognize yang
me-reset jendela), majority-vote 5, dan hanya label tampil yang bertahan
>= 1,1 dtk yang dirangkai. Arbitrase auto: hasil model kata di atas ambang
menang atas frame statis (softmax statis jenuh ~0,99 tidak sah diadu mentah).
"""
from __future__ import annotations

import app.ml.media_recognition as mr
from app.schemas.landmarks import Candidate, RecognitionResult, Segment


def _grid(n: int, mulai: int = 0) -> list[int]:
    """Timestamp kisi 66 ms (sudah lewat _resample_web_grid)."""
    return [mulai + i * 66 for i in range(n)]


def _hand() -> dict:
    return {
        "handedness": "Right",
        "score": 0.99,
        "landmarks": [{"x": 0.5, "y": 0.5, "z": 0.0} for _ in range(21)],
    }


def _result(text: str, confidence: float, stage: str = "kata") -> RecognitionResult:
    kind = "kata" if stage == "kata" else "huruf"
    return RecognitionResult(
        text=text,
        kind=kind if text else None,
        confidence=confidence,
        candidates=(
            [Candidate(label=text, confidence=confidence, kind=kind)] if text else []
        ),
        mode="BISINDO",
        stage=stage,
        model_loaded=True,
        note=None,
    )


# ---------------------------------------------------------------- pembaca web


class TestWebReaderSegments:
    def test_hold_stabil_jadi_satu_segmen(self) -> None:
        per_frame = [("A", 0.95)] * 30  # 29*66 = 1914 ms
        segments, coverage = mr._web_reader_segments(
            per_frame, _grid(30), "huruf", 30
        )
        assert [s.label for s in segments] == ["A"]
        assert coverage == 1.0

    def test_huruf_hantu_transisi_tidak_terbaca(self) -> None:
        # Keluhan lapangan: 1 huruf diperagakan, 2 terbaca. Transisi 0,4 dtk
        # di ujung lolos pembaca run lama (>=330 ms) tapi tidak pernah TAMPIL
        # >= 1,1 dtk di web.
        per_frame = [("A", 0.95)] * 28 + [("X", 0.9)] * 6
        segments, _ = mr._web_reader_segments(per_frame, _grid(34), "huruf", 34)
        assert [s.label for s in segments] == ["A"]

    def test_kedip_deteksi_tidak_memutus_hold(self) -> None:
        # 0,7 dtk + kedip 2 sampel + 0,7 dtk: masing-masing < 1,1 dtk,
        # gabungan >= 1,1 dtk -> tetap satu huruf.
        per_frame = (
            [("A", 0.9)] * 11 + [(None, 0.0)] * 2 + [("A", 0.9)] * 11
        )
        segments, _ = mr._web_reader_segments(per_frame, _grid(24), "huruf", 24)
        assert [s.label for s in segments] == ["A"]

    def test_gating_ambang_mengosongkan_label_lemah(self) -> None:
        # /recognize live mengembalikan teks kosong di bawah min_confidence —
        # label lemah tidak pernah tampil, sepanjang apa pun.
        per_frame = [("A", 0.45)] * 40
        segments, coverage = mr._web_reader_segments(
            per_frame, _grid(40), "huruf", 40
        )
        assert segments == []
        assert coverage == 0.0

    def test_rekaman_singkat_kosong(self) -> None:
        per_frame = [("A", 0.95)] * 10  # 594 ms < 1,1 dtk
        segments, _ = mr._web_reader_segments(per_frame, _grid(10), "huruf", 10)
        assert segments == []

    def test_ejaan_dua_huruf(self) -> None:
        per_frame = (
            [("A", 0.95)] * 20 + [(None, 0.0)] * 10 + [("B", 0.92)] * 20
        )
        segments, _ = mr._web_reader_segments(per_frame, _grid(50), "huruf", 50)
        assert [s.label for s in segments] == ["A", "B"]


def test_static_segments_fallback_pembaca_lama(monkeypatch) -> None:
    # Rekaman sangat singkat (hold 462 ms): aturan web tidak menghasilkan apa
    # pun -> jatuh ke pembaca run 330 ms supaya tetap ada jawaban.
    timestamps = _grid(8)
    frames = [[_hand()] for _ in timestamps]
    monkeypatch.setattr(
        mr, "predict_frame_labels", lambda mode, stage, f: [("C", 0.9)] * len(f)
    )
    segments, _ = mr._static_segments(frames, timestamps, "abjad")
    assert [s.label for s in segments] == ["C"]


def test_static_segments_pakai_pembaca_web(monkeypatch) -> None:
    # Hold panjang + transisi 0,4 dtk: pembaca web membuang huruf hantu
    # sebelum _drop_ghost_letters ikut campur.
    n = 34
    timestamps = _grid(n)
    frames = [[_hand()] for _ in timestamps]
    labels = [("A", 0.95)] * 28 + [("X", 0.9)] * 6
    monkeypatch.setattr(
        mr, "predict_frame_labels", lambda mode, stage, f: labels[: len(f)]
    )
    segments, _ = mr._static_segments(frames, timestamps, "abjad")
    assert [s.label for s in segments] == ["A"]


# ------------------------------------------------------------- auto kata-dulu


def _siapkan_auto(
    monkeypatch,
    kata_conf: float,
    huruf_conf: float,
    letter_track: tuple[list, float] = ([], 0.0),
) -> None:
    timestamps = list(range(0, 1500, 50))
    frames = [[_hand()] for _ in timestamps]
    monkeypatch.setattr(mr, "video_hands_timed", lambda path: (frames, timestamps))
    monkeypatch.setattr(
        mr, "predict_sequence", lambda payload: _result("Halo", kata_conf)
    )
    monkeypatch.setattr(mr, "_rescue_merged_results", lambda *a, **k: iter([]))
    monkeypatch.setattr(
        mr, "video_sampled_frame_hands", lambda path: iter([[_hand()]])
    )
    monkeypatch.setattr(
        mr,
        "_static_frame_result",
        lambda hands, stage: _result("A", huruf_conf, stage="abjad"),
    )
    monkeypatch.setattr(mr, "_letter_segments", lambda f, t: letter_track)
    monkeypatch.setattr(mr, "_word_segments", lambda f, t: [])


def test_auto_kata_menang_di_atas_ambang(monkeypatch) -> None:
    # PD kata 0,62 < PD huruf 0,999, tapi kata >= ambang kata -> kata menang.
    _siapkan_auto(monkeypatch, kata_conf=0.62, huruf_conf=0.999)
    result = mr._auto_video_result(None)
    assert result.text == "Halo"
    assert result.kind == "kata"


def test_auto_huruf_menang_saat_kata_lemah(monkeypatch) -> None:
    # Kata di bawah ambang (0,30 < 0,45) -> frame statis boleh menang.
    _siapkan_auto(monkeypatch, kata_conf=0.30, huruf_conf=0.999)
    result = mr._auto_video_result(None)
    assert result.text == "A"


def _hold_track(label: str = "I") -> tuple[list, float]:
    return (
        [
            Segment(
                label=label, kind="huruf", confidence=0.98, startMs=0, endMs=1500
            )
        ],
        0.9,
    )


def test_auto_hold_statis_mengalahkan_kata_sedang(monkeypatch) -> None:
    # Pose huruf ditahan stabil >= 1,1 dtk (pembaca web) + kata hanya 0,82
    # (< 0,9): hold statis yang menang — mencegah model kata "mencuri" huruf
    # yang disengaja (kasus nyata: huruf I terbaca "Minum" 0,82).
    _siapkan_auto(
        monkeypatch, kata_conf=0.82, huruf_conf=0.999, letter_track=_hold_track()
    )
    result = mr._auto_video_result(None)
    assert result.text == "I"
    assert result.kind == "huruf"


def test_auto_kata_sangat_yakin_tetap_menang_atas_hold(monkeypatch) -> None:
    # Beberapa kata memang nyaris diam ("Ingat" di telinga, PD 1,0) — kata
    # >= 0,9 tidak boleh direbut hold statis.
    _siapkan_auto(
        monkeypatch, kata_conf=0.95, huruf_conf=0.999, letter_track=_hold_track()
    )
    result = mr._auto_video_result(None)
    assert result.text == "Halo"
    assert result.kind == "kata"

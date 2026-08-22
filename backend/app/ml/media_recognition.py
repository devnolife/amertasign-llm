"""Pengenalan isyarat dari berkas gambar/video (inti AI, tanpa lapisan HTTP).

Dipisah dari router mobile supaya dapat dipakai dua profil deploy:

- profil "ai-core"/"all": dipanggil langsung di dalam proses.
- profil "mobile"       : tidak dipakai; berkas diteruskan ke ai-core lewat
  `app.mobile.ai_client`, sehingga VPS mobile tak perlu MediaPipe & model ML.
"""
from __future__ import annotations

from pathlib import Path

from app.config import settings
from app.media_rules import IMAGE_EXTENSIONS
from app.ml.media_landmarks import (
    image_hands,
    video_hands,
    video_hands_timed,
    video_sampled_frame_hands,
)
from app.ml.registry import predict_frame, predict_frame_labels, predict_sequence
from app.schemas.landmarks import (
    Candidate,
    FramePayload,
    RecognitionResult,
    Segment,
    SequencePayload,
)


def _static_frame_result(hands: list, stage: str) -> RecognitionResult:
    """Kenali gestur statis (huruf/angka) dari satu frame landmark.

    Untuk stage "auto" kategori ditentukan model 45 kelas (huruf+angka) lebih
    dulu, baru labelnya diserahkan ke model spesialis. Membandingkan confidence
    dua model terpisah tidak sah: keduanya menghasilkan softmax jenuh (~1.0)
    sehingga foto "B" (abjad 0.9991) bisa kalah tipis oleh "5" (angka 0.9998).
    Model gabungan memakai satu softmax, jadi huruf dan angka benar-benar
    dibandingkan setara.
    """
    if stage != "auto":
        return predict_frame(FramePayload(mode="BISINDO", stage=stage, hands=hands))

    unified = predict_frame(FramePayload(mode="BISINDO", stage="statis", hands=hands))
    if not unified.model_loaded or not unified.text:
        # Model gabungan belum tersedia — kembali ke perilaku lama (abjad saja)
        # agar huruf tidak pernah tertukar jadi angka tanpa dasar.
        return predict_frame(FramePayload(mode="BISINDO", stage="abjad", hands=hands))

    kategori = "angka" if unified.text.isdigit() else "abjad"
    detail = predict_frame(FramePayload(mode="BISINDO", stage=kategori, hands=hands))
    if not detail.model_loaded or not detail.text:
        return unified
    # Kandidat digabung supaya klien tetap melihat alternatif lintas kategori.
    return detail.model_copy(
        update={"candidates": _merge_candidates([detail, unified])}
    )


def _predict_image_frame(temp_path: Path, stage: str) -> RecognitionResult:
    """Kenali satu gambar; stage "auto" memilih kategori huruf/angka sendiri."""
    hands = image_hands(temp_path)
    result = _static_frame_result(hands, stage)
    if stage != result.stage:
        result = result.model_copy(update={"stage": stage})
    return result


def _merge_candidates(results: list[RecognitionResult], limit: int = 5) -> list[Candidate]:
    """Gabungkan kandidat beberapa model, dedup per label, urut confidence."""
    best_by_label: dict[str, Candidate] = {}
    for result in results:
        for candidate in result.candidates:
            current = best_by_label.get(candidate.label)
            if current is None or candidate.confidence > current.confidence:
                best_by_label[candidate.label] = candidate
    ranked = sorted(best_by_label.values(), key=lambda c: c.confidence, reverse=True)
    return ranked[:limit]


# Parameter segmentasi multi-gerakan (frame ber-stride 2 ≈ 15 fps efektif).
_MIN_LETTER_RUN = 6  # ≈0,4 dtk menahan satu huruf agar dihitung sebagai segmen
_LETTER_MERGE_GAP = 3  # sela kecil (transisi) antar run label sama → digabung
_WORD_GAP_FRAMES = 5  # ≈0,33 dtk tanpa tangan = pemisah antar kata
_MIN_WORD_CHUNK = 6  # frame terdeteksi minimal agar potongan kata dianggap sah
_LETTER_COVERAGE_MIN = 0.55  # run huruf harus menutupi mayoritas frame bertangan
_WORD_OVERRIDE_CONF = 0.9  # model kata sangat yakin → 2 hold huruf dianggap bagian kata


def _static_segments(
    frames: list, timestamps: list[int], stage: str
) -> tuple[list[Segment], float]:
    """Deteksi rangkaian pose statis: run label stabil dari klasifikasi per frame.

    Berlaku untuk stage "abjad" (ejaan huruf) dan "angka" (deret angka).
    Mengembalikan (segments, coverage); coverage = rasio frame bertangan yang
    tercakup run valid — pembeda rangkaian asli dari hold sesaat dalam kata.
    """
    kind = "huruf" if stage == "abjad" else "angka"
    per_frame = predict_frame_labels("BISINDO", stage, frames)
    if not per_frame:
        return [], 0.0

    runs: list[dict] = []  # {label, start, end, confs}
    for index, (label, confidence) in enumerate(per_frame):
        if label is None:
            continue
        if runs and runs[-1]["label"] == label and index - runs[-1]["end"] <= 1:
            runs[-1]["end"] = index
            runs[-1]["confs"].append(confidence)
        else:
            runs.append(
                {"label": label, "start": index, "end": index, "confs": [confidence]}
            )

    valid = [
        run
        for run in runs
        if (run["end"] - run["start"] + 1) >= _MIN_LETTER_RUN
        and sum(run["confs"]) / len(run["confs"]) >= settings.min_confidence
    ]

    merged: list[dict] = []
    for run in valid:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous["label"] == run["label"]
            and run["start"] - previous["end"] <= _LETTER_MERGE_GAP
        ):
            previous["end"] = run["end"]
            previous["confs"].extend(run["confs"])
        else:
            merged.append(run)

    return [
        Segment(
            label=run["label"],
            kind=kind,
            confidence=round(sum(run["confs"]) / len(run["confs"]), 4),
            startMs=timestamps[run["start"]],
            endMs=timestamps[run["end"]],
        )
        for run in merged
    ], (
        sum(run["end"] - run["start"] + 1 for run in merged)
        / max(1, sum(1 for hands in frames if hands))
    )


def _letter_segments(frames: list, timestamps: list[int]) -> tuple[list[Segment], float]:
    """Deteksi rangkaian huruf (dipakai jalur stage auto)."""
    return _static_segments(frames, timestamps, "abjad")


def _word_segments(frames: list, timestamps: list[int]) -> list[Segment]:
    """Deteksi rangkaian kata: potong urutan pada jeda tanpa tangan, kenali per potongan."""
    chunks: list[tuple[int, int]] = []
    start: int | None = None
    empty_streak = 0
    for index, hands in enumerate(frames):
        if hands:
            if start is None:
                start = index
            empty_streak = 0
            continue
        if start is None:
            continue
        empty_streak += 1
        if empty_streak >= _WORD_GAP_FRAMES:
            chunks.append((start, index - empty_streak))
            start = None
            empty_streak = 0
    if start is not None:
        end = len(frames) - 1
        while end > start and not frames[end]:
            end -= 1
        chunks.append((start, end))

    chunks = [
        (s, e)
        for s, e in chunks
        if sum(1 for hands in frames[s : e + 1] if hands) >= _MIN_WORD_CHUNK
    ]
    if len(chunks) < 2:
        return []

    segments: list[Segment] = []
    for s, e in chunks:
        result = predict_sequence(
            SequencePayload(mode="BISINDO", stage="kata", frames=frames[s : e + 1])
        )
        if result.model_loaded and result.text:
            segments.append(
                Segment(
                    label=result.text,
                    kind=result.kind,
                    confidence=round(result.confidence, 4),
                    startMs=timestamps[s],
                    endMs=timestamps[e],
                )
            )
    return segments


def _multi_segment_result(
    segments: list[Segment], singles: list[RecognitionResult]
) -> RecognitionResult:
    """Susun hasil gabungan dari beberapa segmen gerakan berurutan."""
    kinds = {segment.kind for segment in segments}
    joiner = "" if kinds == {"huruf"} else " "
    text = joiner.join(segment.label for segment in segments)
    kind = kinds.pop() if len(kinds) == 1 else "kata"
    confidence = round(sum(s.confidence for s in segments) / len(segments), 4)

    candidates = [Candidate(label=text, confidence=confidence, kind=kind)]
    for candidate in _merge_candidates(singles, limit=4):
        if candidate.label != text:
            candidates.append(candidate)
    return RecognitionResult(
        text=text,
        kind=kind,
        confidence=confidence,
        candidates=candidates[:5],
        mode="BISINDO",
        stage="auto",
        model_loaded=True,
        note=None,
        segments=segments,
    )


def _static_video_result(temp_path: Path, stage: str) -> RecognitionResult:
    """Stage huruf/angka pada VIDEO: analisis SEMUA frame, bukan cuplikan.

    Rangkaian pose stabil dirangkai jadi teks (mis. ejaan "BUKU" atau "1 5 3");
    satu pose stabil → hasil tunggal. Tanpa run stabil (rekaman sangat singkat
    atau tangan terus bergerak), jatuh ke penilaian frame diam di sekitar
    tengah agar tetap ada jawaban.
    """
    frames, timestamps = video_hands_timed(temp_path)
    segments: list[Segment] = []
    if frames:
        segments, _ = _static_segments(frames, timestamps, stage)

    if len(segments) >= 2:
        result = _multi_segment_result(segments, [])
        return result.model_copy(update={"stage": stage})
    if len(segments) == 1:
        segment = segments[0]
        return RecognitionResult(
            text=segment.label,
            kind=segment.kind,
            confidence=segment.confidence,
            candidates=[
                Candidate(
                    label=segment.label,
                    confidence=segment.confidence,
                    kind=segment.kind,
                )
            ],
            mode="BISINDO",
            stage=stage,
            model_loaded=True,
            segments=segments,
        )

    best: RecognitionResult | None = None
    fallback: RecognitionResult | None = None
    for hands in video_sampled_frame_hands(temp_path):
        if not hands:
            continue
        result = _static_frame_result(hands, stage)
        fallback = fallback or result
        if not result.model_loaded:
            continue
        if best is None or result.confidence > best.confidence:
            best = result
    # Tanpa tangan sama sekali: biarkan predictor menyusun stub/nota yang tepat.
    chosen = best or fallback or _static_frame_result([], stage)
    return chosen.model_copy(update={"stage": stage})


def _auto_video_result(temp_path: Path) -> RecognitionResult:
    """Stage auto untuk video: baca SEMUA gerakan berurutan, lalu sambung hasilnya.

    1. Segmentasi huruf: klasifikasi per frame → run label stabil (ejaan huruf).
    2. Segmentasi kata: potong pada jeda tanpa tangan → model kata per potongan.
    3. Bila hanya satu gerakan, bandingkan model kata (urutan penuh) vs model
       abjad (sampling frame tengah) seperti sebelumnya.
    """
    frames, timestamps = video_hands_timed(temp_path)

    sequence_result: RecognitionResult | None = None
    if frames:
        sequence_result = predict_sequence(
            SequencePayload(mode="BISINDO", stage="kata", frames=frames)
        )

    # Model kata (64 kelas) tidak lagi memuat kelas angka seperti model lama,
    # jadi angka pada video hanya terjangkau lewat klasifikasi frame statis di
    # bawah ini — isyarat angka BISINDO memang gestur diam.
    frame_result: RecognitionResult | None = None
    for hands in video_sampled_frame_hands(temp_path):
        if not hands:
            continue
        result = _static_frame_result(hands, "auto")
        if not result.model_loaded:
            continue
        if frame_result is None or result.confidence > frame_result.confidence:
            frame_result = result

    singles = [
        result
        for result in (sequence_result, frame_result)
        if result is not None and result.model_loaded and result.candidates
    ]

    if frames:
        letter_track, letter_coverage = _letter_segments(frames, timestamps)
        word_track = _word_segments(frames, timestamps)
        word_conf = (
            sequence_result.confidence
            if sequence_result is not None
            and sequence_result.model_loaded
            and sequence_result.text
            else 0.0
        )
        # Ejaan huruf sah bila run-nya menutupi mayoritas rekaman DAN model kata
        # tidak sangat yakin (hold di tengah kata sering mirip huruf); rangkaian
        # ≥3 huruf berbeda selalu dianggap ejaan.
        letters_ok = (
            len(letter_track) >= 2
            and letter_coverage >= _LETTER_COVERAGE_MIN
            and (
                word_conf < _WORD_OVERRIDE_CONF
                or len({s.label for s in letter_track}) >= 3
            )
        )
        multi: list[Segment] | None = None
        if letters_ok and len(word_track) >= 2:
            letter_mean = sum(s.confidence for s in letter_track) / len(letter_track)
            word_mean = sum(s.confidence for s in word_track) / len(word_track)
            multi = letter_track if letter_mean >= word_mean else word_track
        elif letters_ok:
            multi = letter_track
        elif len(word_track) >= 2:
            multi = word_track
        if multi:
            return _multi_segment_result(multi, singles)

    if not singles:
        fallback = sequence_result or frame_result
        note = (
            fallback.note
            if fallback is not None and fallback.note
            else "Tidak ada tangan terdeteksi."
        )
        return RecognitionResult(
            text="",
            confidence=0.0,
            mode="BISINDO",
            stage="auto",
            model_loaded=any(
                result.model_loaded
                for result in (sequence_result, frame_result)
                if result is not None
            ),
            note=note,
        )

    winner = max(singles, key=lambda r: (bool(r.text), r.confidence))
    return RecognitionResult(
        text=winner.text,
        kind=winner.kind,
        confidence=winner.confidence,
        candidates=_merge_candidates(singles),
        mode="BISINDO",
        stage="auto",
        model_loaded=True,
        note=winner.note,
    )


def recognize_media_file(path: Path, stage: str, suffix: str) -> RecognitionResult:
    """Kenali isyarat pada berkas; pilih jalur gambar/video sesuai ekstensi."""
    if suffix.lower() in IMAGE_EXTENSIONS:
        return _predict_image_frame(path, stage)
    if stage == "auto":
        return _auto_video_result(path)
    if stage in {"abjad", "angka"}:
        # Video utuh utk pose statis: semua frame dinilai, bukan cuplikan.
        return _static_video_result(path, stage)
    frames = video_hands(path)
    return predict_sequence(
        SequencePayload(mode="BISINDO", stage="kata", frames=frames)
    )

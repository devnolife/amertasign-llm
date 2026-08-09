"""Endpoint terjemahan mobile: teks → media isyarat BISINDO."""
from __future__ import annotations

import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Annotated, Callable, Literal

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.mobile.deps import ApiError, get_db, ok
from app.mobile.models import DictionaryEntry, SignMedia
from app.mobile.sign_media import AVATAR_LABELS, AVATARS, DEFAULT_AVATAR, avatar_coverage
from app.ml.media_landmarks import (
    image_hands,
    video_hands,
    video_hands_timed,
    video_sampled_frame_hands,
)
from app.ml.registry import (
    predict_frame,
    predict_frame_labels,
    predict_sequence,
)
from app.schemas.landmarks import (
    Candidate,
    FramePayload,
    RecognitionResult,
    Segment,
    SequencePayload,
)

router = APIRouter(prefix="/api/v1/translate", tags=["mobile-translation"])

_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ÿ]+(?:[-'][0-9A-Za-zÀ-ÿ]+)?", re.UNICODE)


class TextToSignRequest(BaseModel):
    """Body text-to-sign; field tak dikenal diabaikan demi kompatibilitas APK lama."""

    model_config = ConfigDict(extra="ignore")

    text: str = Field(min_length=1, max_length=500)
    signLanguageType: Literal["bisindo"] = "bisindo"
    # Avatar peraga opsional ("male"/"female"). Nilai tak dikenal diperlakukan
    # seperti tidak diisi agar request lama/baru tidak pernah gagal validasi.
    avatar: str | None = None


UploadedMedia = Annotated[UploadFile, File(description="Gambar atau video isyarat")]
RecognitionStage = Annotated[Literal["abjad", "angka", "kata", "auto"], Form()]

# Batasan upload & pemrosesan AI (bagian 3 kontrak mobile).
_MAX_UPLOAD_BYTES = 40 * 1024 * 1024
_MAX_VIDEO_SECONDS = 15.0
_IMAGE_TIMEOUT_SECONDS = 45.0  # mobile menunggu 60 dtk untuk gambar
_VIDEO_TIMEOUT_SECONDS = 100.0  # mobile menunggu 120 dtk untuk video
_ALLOWED_MIME = {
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
_RECOGNITION_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sign-reco")


def _run_recognition(task: Callable[[], RecognitionResult], timeout_s: float) -> RecognitionResult:
    """Jalankan pengenalan dengan batas waktu agar request tidak menggantung."""
    future = _RECOGNITION_POOL.submit(task)
    try:
        return future.result(timeout=timeout_s)
    except FuturesTimeout:
        future.cancel()
        raise ApiError(
            504,
            "PROCESSING_TIMEOUT",
            "Analisis isyarat memakan waktu terlalu lama. Silakan coba lagi.",
        ) from None


def _video_duration_seconds(path: Path) -> float | None:
    """Durasi video via metadata; None bila tidak bisa ditentukan (fail-open)."""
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


def _absolute_url(request: Request, value: str) -> str:
    if not value or value.startswith(("http://", "https://")):
        return value
    return f"{str(request.base_url).rstrip('/')}/{value.lstrip('/')}"


_TEMPLATE_PREFIXES = (
    "peragaan bentuk tangan bisindo untuk ",
    "peragaan gerakan bisindo untuk ",
)


def _short_description(entry: DictionaryEntry) -> str:
    """Caption ringkas maks ~60 karakter; tanpa mengulang kata "BISINDO"."""
    if entry.category == "alfabet":
        return f"Huruf {entry.word.upper()}"
    if entry.category == "angka":
        return f"Angka {entry.word}"
    description = " ".join((entry.description or "").split())
    if not description or description.casefold().startswith(_TEMPLATE_PREFIXES):
        description = f"Isyarat {entry.word}"
    if len(description) > 60:
        description = description[:59].rstrip() + "…"
    return description


MediaMap = dict[tuple[str, str], dict[str, SignMedia]]


def _media_map(db: Session, entry_ids: set[str]) -> MediaMap:
    if not entry_ids:
        return {}
    rows = db.scalars(select(SignMedia).where(SignMedia.entry_id.in_(entry_ids))).all()
    mapping: MediaMap = {}
    for row in rows:
        mapping.setdefault((row.entry_id, row.avatar), {})[row.media_type] = row
    return mapping


def _unit(
    request: Request,
    entry: DictionaryEntry,
    token: str,
    match_type: str,
    avatar: str,
    media_map: MediaMap,
) -> dict:
    rows = media_map.get((entry.id, avatar), {})
    video = rows.get("video")
    image = rows.get("image")
    if avatar == DEFAULT_AVATAR:
        # Kolom lama dictionary_entries tetap jadi fallback untuk DB yang belum
        # menjalankan sync sign_media (kompatibilitas mundur).
        video_url = _absolute_url(request, video.url if video else entry.video_url)
        image_url = _absolute_url(request, image.url if image else entry.image_url)
    else:
        video_url = _absolute_url(request, video.url if video else "")
        image_url = _absolute_url(request, image.url if image else "")
    media_type = "video" if video_url else "image"
    if media_type == "video":
        duration_ms = video.duration_ms if video else None
    else:
        duration_ms = (
            image.duration_ms
            if image and image.duration_ms
            else settings.sign_image_duration_ms
        )
    return {
        "token": token,
        "word": entry.word,
        "category": entry.category,
        "description": _short_description(entry),
        "videoUrl": video_url,
        "imageUrl": image_url,
        "mediaUrl": video_url or image_url,
        "mediaType": media_type,
        "matchType": match_type,
        "durationMs": duration_ms,
        "avatar": avatar,
    }


@router.post("/text-to-sign")
def text_to_sign(
    body: TextToSignRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    """Petakan teks ke media kamus; kata tak dikenal dieja per huruf."""
    clean_text = " ".join(body.text.strip().split())
    if not clean_text:
        raise ApiError(400, "EMPTY_TEXT", "Teks tidak boleh kosong.")

    requested = (body.avatar or "").strip().lower()
    avatar_requested = requested if requested in AVATARS else DEFAULT_AVATAR

    entries = db.scalars(
        select(DictionaryEntry).where(DictionaryEntry.type == body.signLanguageType)
    ).all()
    if not entries:
        raise ApiError(
            503,
            "DICTIONARY_EMPTY",
            "Kamus media isyarat belum tersedia. Jalankan build_sign_media.py.",
        )

    media_map = _media_map(db, {entry.id for entry in entries})

    def resolve_avatar(entry: DictionaryEntry) -> str:
        # Fallback per unit: pakai avatar yang diminta hanya bila medianya ada;
        # avatar default selalu punya cadangan kolom lama dictionary_entries.
        if avatar_requested != DEFAULT_AVATAR and media_map.get((entry.id, avatar_requested)):
            return avatar_requested
        return DEFAULT_AVATAR

    def build_unit(entry: DictionaryEntry, token: str, match_type: str) -> dict:
        return _unit(request, entry, token, match_type, resolve_avatar(entry), media_map)

    by_word = {entry.word.casefold(): entry for entry in entries}
    by_letter = {
        entry.word.casefold(): entry
        for entry in entries
        if entry.category == "alfabet" and len(entry.word) == 1
    }

    # Utamakan kecocokan seluruh frasa/kata.
    exact = by_word.get(clean_text.casefold())
    if exact:
        units = [build_unit(exact, clean_text, "exact")]
        unmatched: list[str] = []
    else:
        units = []
        unmatched = []
        for token in _TOKEN_RE.findall(clean_text):
            entry = by_word.get(token.casefold())
            if entry:
                units.append(build_unit(entry, token, "exact"))
                continue

            # Fallback finger-spelling untuk kata yang belum ada di kamus.
            spelled = False
            for character in token:
                letter = by_letter.get(character.casefold())
                if letter:
                    units.append(build_unit(letter, character.upper(), "spelling"))
                    spelled = True
                elif character.isalnum():
                    unmatched.append(character)
            if not spelled:
                unmatched.append(token)

    if not units:
        raise ApiError(
            404,
            "SIGN_NOT_FOUND",
            "Belum ada media isyarat atau alfabet yang cocok untuk teks tersebut.",
        )

    avatar_fallback = any(unit["avatar"] != avatar_requested for unit in units)
    avatar_used = (
        avatar_requested
        if any(unit["avatar"] == avatar_requested for unit in units)
        else DEFAULT_AVATAR
    )

    return ok(
        {
            "text": clean_text,
            "signLanguageType": body.signLanguageType,
            "avatar": avatar_used,
            "avatarRequested": avatar_requested,
            "avatarFallback": avatar_fallback,
            "units": units,
            "unmatched": list(dict.fromkeys(unmatched)),
        }
    )


@router.get("/avatars")
def list_avatars(db: Session = Depends(get_db)) -> dict:
    """Ketersediaan karakter peraga beserta cakupan medianya."""
    coverage = avatar_coverage(db)
    return ok(
        {
            "avatars": [
                {
                    "id": avatar,
                    "label": AVATAR_LABELS[avatar],
                    "available": coverage.get(avatar, 0.0) > 0,
                    "coverage": coverage.get(avatar, 0.0),
                }
                for avatar in AVATARS
            ],
            "default": DEFAULT_AVATAR,
        }
    )


def _predict_image_frame(temp_path: Path, stage: str) -> RecognitionResult:
    """Kenali satu gambar; stage "auto" mencoba model abjad DAN angka.

    Huruf dan angka BISINDO sama-sama gestur statis, jadi keduanya dijalankan
    lalu diambil yang paling yakin. Kandidat kedua model digabung agar klien
    tetap melihat alternatif lintas model.
    """
    hands = image_hands(temp_path)
    stages = ("abjad", "angka") if stage == "auto" else (stage,)
    results = [
        predict_frame(FramePayload(mode="BISINDO", stage=s, hands=hands))
        for s in stages
    ]

    usable = [result for result in results if result.model_loaded and result.text]
    best = max(usable, key=lambda r: r.confidence) if usable else results[0]
    if len(usable) > 1:
        best = best.model_copy(update={"candidates": _merge_candidates(usable)})
    if stage != best.stage:
        best = best.model_copy(update={"stage": stage})
    return best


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


def _letter_segments(frames: list, timestamps: list[int]) -> tuple[list[Segment], float]:
    """Deteksi rangkaian huruf: run label stabil dari klasifikasi per frame.

    Mengembalikan (segments, coverage); coverage = rasio frame bertangan yang
    tercakup run huruf valid — pembeda ejaan asli dari hold sesaat dalam kata.
    """
    per_frame = predict_frame_labels("BISINDO", "abjad", frames)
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
            kind="huruf",
            confidence=round(sum(run["confs"]) / len(run["confs"]), 4),
            startMs=timestamps[run["start"]],
            endMs=timestamps[run["end"]],
        )
        for run in merged
    ], (
        sum(run["end"] - run["start"] + 1 for run in merged)
        / max(1, sum(1 for hands in frames if hands))
    )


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
        for static_stage in ("abjad", "angka"):
            result = predict_frame(
                FramePayload(mode="BISINDO", stage=static_stage, hands=hands)
            )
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


@router.post("/sign-to-text")
def sign_to_text(file: UploadedMedia, stage: RecognitionStage = "abjad") -> dict:
    """Kenali isyarat dari foto/video; stage "auto" memilih model terbaik sendiri."""
    suffix = Path(file.filename or "upload").suffix.lower()
    image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    video_extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    allowed = image_extensions | video_extensions
    if suffix not in allowed:
        raise ApiError(415, "UNSUPPORTED_MEDIA", "Gunakan gambar JPG/PNG atau video MP4/MOV.")
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type and content_type != "application/octet-stream" and content_type not in _ALLOWED_MIME:
        raise ApiError(415, "UNSUPPORTED_MEDIA", "Format media tidak didukung. Gunakan JPG/PNG atau MP4.")
    if stage in {"abjad", "angka"} and suffix not in image_extensions:
        raise ApiError(
            400, "STAGE_MEDIA_MISMATCH", f"Mode {stage} membutuhkan gambar."
        )
    if stage == "kata" and suffix not in video_extensions:
        raise ApiError(400, "STAGE_MEDIA_MISMATCH", "Mode kata membutuhkan video.")

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp_path = Path(temp.name)
            total = 0
            while chunk := file.file.read(1024 * 1024):
                total += len(chunk)
                if total > _MAX_UPLOAD_BYTES:
                    raise ApiError(413, "FILE_TOO_LARGE", "Ukuran berkas maksimal 40 MB.")
                temp.write(chunk)

        if suffix in video_extensions:
            duration = _video_duration_seconds(temp_path)
            if duration is not None and duration > _MAX_VIDEO_SECONDS + 0.5:
                raise ApiError(400, "VIDEO_TOO_LONG", "Durasi video maksimal 15 detik.")

        media_path = temp_path
        if suffix in image_extensions:
            # stage "abjad"/"angka" atau "auto" dengan gambar: jalur frame statis.
            result = _run_recognition(
                lambda: _predict_image_frame(media_path, stage), _IMAGE_TIMEOUT_SECONDS
            )
        elif stage == "auto":
            result = _run_recognition(
                lambda: _auto_video_result(media_path), _VIDEO_TIMEOUT_SECONDS
            )
        else:
            def _recognize_word() -> RecognitionResult:
                frames = video_hands(media_path)
                return predict_sequence(
                    SequencePayload(mode="BISINDO", stage="kata", frames=frames)
                )

            result = _run_recognition(_recognize_word, _VIDEO_TIMEOUT_SECONDS)
        return ok(result.model_dump())
    except ApiError:
        raise
    except ValueError as exc:
        raise ApiError(
            415, "UNSUPPORTED_MEDIA", "Media tidak dapat dibaca. Gunakan gambar JPG/PNG atau video MP4."
        ) from exc
    except RuntimeError as exc:
        raise ApiError(
            503, "AI_PROCESSING_FAILED", "Isyarat gagal dianalisis. Silakan coba lagi nanti."
        ) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

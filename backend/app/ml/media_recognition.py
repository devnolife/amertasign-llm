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


# Lapisan penghalus milik aplikasi WEB, dipindahkan apa adanya ke server
# (amertasign-nextjs: lib/config.ts SEND_INTERVAL_MS + SignRecognizer.tsx
# SMOOTH_WINDOW/handleStreamResult). Web tidak pernah membaca label per-frame
# mentah: ia mengirim frame pada kisi waktu tetap ~15 fps lalu menampilkan
# label MAYORITAS dari 5 hasil terakhir. Jalur video HP dulu memakai label
# per-frame mentah pada laju video apa adanya — dua skew sekaligus:
#   1. laju: stride 2 pada video 30 fps ≈ 66 ms (sama dgn web), tetapi pada
#      rekaman HP 60 fps jadi 33 ms → ambang berbasis-FRAME menyusut separuh;
#   2. kedip: satu frame transisi di tengah pose memecah run jadi dua potongan
#      pendek yang dua-duanya gugur (huruf hilang) atau lolos sbg huruf hantu.
_SEND_INTERVAL_MS = 66  # web SEND_INTERVAL_MS (~15 fps)
_SMOOTH_WINDOW = 5  # web SMOOTH_WINDOW

# Pembaca web UTUH (label TAMPIL) — jalur utama stage abjad/angka video sejak
# 26 Agu sore. Pengguna web tidak pernah membaca run label mentah: server
# (/recognize) mengosongkan teks di bawah min_confidence (dan hasil kosong
# me-reset jendela majority), lalu yang "terbaca" hanyalah label yang bertahan
# lama di layar. Label transisi sekejap — sumber keluhan "2 huruf terbaca
# padahal 1 yang diperagakan" — tidak pernah tampil cukup lama untuk terbaca.
_WEB_STABLE_MS = 1100  # label tampil harus bertahan selama ini agar dirangkai
_WEB_MERGE_GAP_MS = 350  # kedip deteksi singkat tidak memutus label tampil

# Parameter segmentasi rangkaian huruf — berbasis WAKTU (bukan jumlah frame)
# supaya hasilnya sama untuk video 30 fps maupun 60 fps. Nilainya menyamai
# aturan frame lama pada kisi 66 ms: 6 sampel ≈ 330 ms, 3 sampel ≈ 200 ms.
_MIN_LETTER_MS = 330  # ≈0,4 dtk menahan satu huruf agar dihitung sebagai segmen
_LETTER_MERGE_GAP_MS = 200  # sela kecil (transisi) antar run label sama → digabung
_LETTER_COVERAGE_MIN = 0.55  # run huruf harus menutupi mayoritas frame bertangan
# Penindasan huruf hantu (26 Agu). Frame transisi saat tangan bergerak masuk /
# keluar pose ikut diklasifikasi dan bisa lolos sebagai "huruf" kedua yang tak
# pernah diperagakan (mis. C -> "CO", Q -> "XL"). Aplikasi web tidak mengalami
# ini karena hanya merangkai label yang stabil >= 1,1 detik. Dua aturan di
# bawah meniru perilaku itu tanpa mengorbankan ejaan asli, yang tiap hurufnya
# ditahan kira-kira sama lama.
_GHOST_MAX_MS = 600  # run lebih lama dari ini tidak pernah dianggap hantu
_GHOST_RATIO = 0.5  # run < 50% durasi run terpanjang dianggap transisi
_LETTER_SAME_MERGE_MS = 1200  # run label sama & berdekatan -> satu huruf
_WORD_OVERRIDE_CONF = 0.9  # model kata sangat yakin → 2 hold huruf dianggap bagian kata

# Segmentasi gestur KATA meniru persis aturan web (amertasign-nextjs
# lib/config.ts + SignRecognizer.tsx), supaya model menerima masukan yang sama
# dari dua jalur: web mengirim HANYA frame bertangan, di-throttle ~20 fps,
# segmen ditutup saat tangan hilang >=0,3 dtk atau durasi >=4 dtk, dan segmen
# <8 frame dibuang. Jalur video unggahan HP dulu melempar SEMUA frame mentah
# (termasuk jeda kosong, tanpa batas durasi) langsung ke model — skew inilah
# salah satu sebab "web aman, mobile salah-salah".
_SEQ_ADD_INTERVAL_MS = 50  # web SEQ_ADD_INTERVAL_MS (~20 fps)
_SEQ_MAX_DURATION_MS = 4000  # web SEQ_MAX_DURATION_MS
_SEQ_GAP_MS = 300  # web SEQ_GAP_MS
_SEQ_MIN_FRAMES = 8  # web SEQ_MIN_FRAMES

# Jalur video unggahan punya kemewahan yang tidak dimiliki web (offline, semua
# frame tersedia): segmen bertetangga yang jedanya <= ambang ini bisa dinilai
# ULANG sebagai satu gestur utuh. Dropout deteksi 0,3-1 dtk (motion blur HP)
# membelah satu gestur jadi dua belahan yang masing-masing salah/di bawah
# ambang — penggabungan ini memberi gestur utuh kesempatan kedua TANPA
# mengubah model maupun perilaku ketika segmen asli sudah meyakinkan.
_RESCUE_MERGE_GAP_MS = 1000


def _gesture_segments(
    frames: list, timestamps: list[int]
) -> list[tuple[int, int, list]]:
    """Potong urutan frame video jadi segmen gestur persis aturan web.

    Mengembalikan (index_awal, index_akhir, frames_segmen); frames_segmen hanya
    berisi frame bertangan yang lolos throttle 50 ms. Jeda tangan-hilang diukur
    dari timestamp frame bertangan terakhir yang TERLIHAT (bukan yang lolos
    throttle) — sama seperti web yang mengukur jeda pada deteksi, bukan pada
    penambahan frame.
    """
    segments: list[tuple[int, int, list]] = []
    seg_frames: list = []
    seg_start_ms: int | None = None
    seg_first_idx: int | None = None
    seg_last_idx: int | None = None
    last_added_ms: int | None = None
    last_hand_ms: int | None = None

    def _close() -> None:
        nonlocal seg_frames, seg_start_ms, seg_first_idx, seg_last_idx, last_added_ms
        if len(seg_frames) >= _SEQ_MIN_FRAMES:
            segments.append((seg_first_idx, seg_last_idx, seg_frames))
        seg_frames = []
        seg_start_ms = None
        seg_first_idx = None
        seg_last_idx = None
        last_added_ms = None

    for index, (hands, ts) in enumerate(zip(frames, timestamps)):
        if not hands:
            continue
        if (
            seg_frames
            and last_hand_ms is not None
            and ts - last_hand_ms >= _SEQ_GAP_MS
        ):
            _close()
        if seg_start_ms is not None and ts - seg_start_ms >= _SEQ_MAX_DURATION_MS:
            # Web: segmen penuh difinalisasi, frame berjalan jadi awal segmen baru.
            _close()
        last_hand_ms = ts
        if seg_start_ms is None:
            seg_start_ms = ts
            seg_first_idx = index
        if last_added_ms is None or ts - last_added_ms >= _SEQ_ADD_INTERVAL_MS:
            seg_frames.append(hands)
            seg_last_idx = index
            last_added_ms = ts
    _close()
    return segments


def _merge_candidate_groups(
    segments: list[tuple[int, int, list]], timestamps: list[int]
) -> list[list[int]]:
    """Kelompok indeks segmen bertetangga (jeda antar <= 1 dtk, >=2 anggota)."""
    if not segments:
        return []
    groups: list[list[int]] = [[0]]
    for i in range(1, len(segments)):
        gap = timestamps[segments[i][0]] - timestamps[segments[i - 1][1]]
        if gap <= _RESCUE_MERGE_GAP_MS:
            groups[-1].append(i)
        else:
            groups.append([i])
    return [group for group in groups if len(group) >= 2]


def _rescue_merged_results(
    segments: list[tuple[int, int, list]], timestamps: list[int]
) -> list[tuple[int, int, RecognitionResult]]:
    """Nilai ulang gabungan segmen bertetangga sebagai satu gestur utuh.

    Dipanggil hanya ketika hasil per-segmen tidak memuaskan (tidak ada yang
    lolos ambang, atau baru satu yang lolos) — segmen yang sudah meyakinkan
    tidak pernah diutak-atik, sehingga multi-kata asli tetap bekerja.
    """
    rescued: list[tuple[int, int, RecognitionResult]] = []
    for group in _merge_candidate_groups(segments, timestamps):
        frames = [frame for i in group for frame in segments[i][2]]
        result = predict_sequence(
            SequencePayload(mode="BISINDO", stage="kata", frames=frames)
        )
        rescued.append((segments[group[0]][0], segments[group[-1]][1], result))
    return rescued


def _collapse_repeats(
    labelled: list[tuple[Segment, RecognitionResult]]
) -> list[tuple[Segment, RecognitionResult]]:
    """Gabungkan segmen bertetangga berlabel SAMA (jeda <= 1 dtk) jadi satu.

    Gestur yang terbelah dropout deteksi bisa menghasilkan dua belahan yang
    dua-duanya lolos ambang — tanpa ini pengguna melihat "Halo Halo" padahal
    hanya memperagakan satu kata.
    """
    merged: list[tuple[Segment, RecognitionResult]] = [labelled[0]]
    for segment, result in labelled[1:]:
        prev_segment, prev_result = merged[-1]
        if (
            segment.label == prev_segment.label
            and segment.startMs - prev_segment.endMs <= _RESCUE_MERGE_GAP_MS
        ):
            merged[-1] = (
                prev_segment.model_copy(
                    update={
                        "endMs": segment.endMs,
                        "confidence": max(
                            prev_segment.confidence, segment.confidence
                        ),
                    }
                ),
                result
                if result.confidence > prev_result.confidence
                else prev_result,
            )
        else:
            merged.append((segment, result))
    return merged


def _kata_video_result(temp_path: Path) -> RecognitionResult:
    """Stage kata pada VIDEO unggahan: pembaca disamakan dengan jalur web.

    Tiap segmen gestur dinilai lewat predict_sequence yang SAMA dengan
    /recognize_sequence (ensemble + Swap-TTA + spesialis + ambang kata),
    sehingga satu-satunya perbedaan mobile vs web tinggal transport
    (HP mengirim video, web mengirim landmark). Bedanya dgn web: karena video
    tersedia utuh, segmen yang gagal/terbelah mendapat kesempatan kedua lewat
    penggabungan segmen bertetangga (_rescue_merged_results).
    """
    frames, timestamps = video_hands_timed(temp_path)
    segments = _gesture_segments(frames, timestamps)
    if not segments:
        # Rekaman terlalu singkat utk aturan web (mis. <8 frame bertangan):
        # pertahankan perilaku lama supaya tetap ada jawaban.
        return predict_sequence(
            SequencePayload(mode="BISINDO", stage="kata", frames=frames)
        )

    results = [
        predict_sequence(
            SequencePayload(mode="BISINDO", stage="kata", frames=seg_frames)
        )
        for _, _, seg_frames in segments
    ]
    labelled: list[tuple[Segment, RecognitionResult]] = []
    for (start, end, _), result in zip(segments, results):
        if result.model_loaded and result.text:
            labelled.append(
                (
                    Segment(
                        label=result.text,
                        kind=result.kind,
                        confidence=round(result.confidence, 4),
                        startMs=timestamps[start],
                        endMs=timestamps[end],
                    ),
                    result,
                )
            )

    if not labelled:
        # Tak satu pun segmen lolos ambang: coba gabungan segmen bertetangga
        # (gestur mungkin terbelah dropout deteksi) sebelum menyerah.
        rescued = _rescue_merged_results(segments, timestamps)
        passing = [
            (start, end, result)
            for start, end, result in rescued
            if result.model_loaded and result.text
        ]
        if passing:
            start, end, result = max(passing, key=lambda item: item[2].confidence)
            segment = Segment(
                label=result.text,
                kind=result.kind,
                confidence=round(result.confidence, 4),
                startMs=timestamps[start],
                endMs=timestamps[end],
            )
            return result.model_copy(update={"segments": [segment]})
        # Tetap gagal: kembalikan hasil ter-yakin apa adanya (text kosong +
        # note "Isyarat belum dikenali"), persis perilaku web.
        pool = results + [result for _, _, result in rescued]
        return max(pool, key=lambda r: r.confidence)

    labelled = _collapse_repeats(labelled)
    if len(labelled) >= 2:
        multi = _multi_segment_result(
            [segment for segment, _ in labelled], [r for _, r in labelled]
        )
        return multi.model_copy(update={"stage": "kata"})

    segment, result = labelled[0]
    if len(segments) > 1:
        # Satu-satunya label yang lolos bisa jadi cuma BELAHAN gestur (belahan
        # lain di bawah ambang). Gabungan bertetangga dipakai hanya bila lebih
        # meyakinkan daripada belahan yang menang.
        for start, end, merged in _rescue_merged_results(segments, timestamps):
            if (
                merged.model_loaded
                and merged.text
                and merged.confidence > result.confidence
            ):
                segment = Segment(
                    label=merged.text,
                    kind=merged.kind,
                    confidence=round(merged.confidence, 4),
                    startMs=timestamps[start],
                    endMs=timestamps[end],
                )
                result = merged
    return result.model_copy(update={"segments": [segment]})


def _resample_web_grid(
    frames: list, timestamps: list[int]
) -> tuple[list, list[int]]:
    """Ambil ulang frame video pada kisi waktu 66 ms, persis laju kirim web.

    Web men-throttle pengiriman ke backend dengan SEND_INTERVAL_MS tanpa peduli
    laju rAF perangkat (30-120 fps). Jalur video harus melakukan hal yang sama,
    kalau tidak rekaman 60 fps menghasilkan dua kali lebih banyak sampel dan
    setiap ambang berbasis frame berubah artinya.

    Frame TANPA tangan ikut dipertahankan: web juga mengirimnya, dan jeda itulah
    yang memisahkan satu huruf dari huruf berikutnya. (Fungsi murni.)
    """
    if not frames or len(frames) != len(timestamps):
        return frames, timestamps
    terpilih: list[int] = []
    terakhir: int | None = None
    for index, waktu in enumerate(timestamps):
        if terakhir is None or waktu - terakhir >= _SEND_INTERVAL_MS:
            terpilih.append(index)
            terakhir = waktu
    return [frames[i] for i in terpilih], [timestamps[i] for i in terpilih]


def _majority_smooth(
    per_frame: list[tuple[str | None, float]],
) -> list[tuple[str | None, float]]:
    """Majority-vote jendela 5 — salinan SignRecognizer.tsx handleStreamResult.

    Untuk tiap sampel, label yang "terbaca" adalah label terbanyak di antara 5
    sampel terakhir, dengan confidence = rata-rata confidence label itu di dalam
    jendela. Sampel tanpa label mengosongkan jendela (di web: hasil tanpa
    model_loaded/text me-reset smoothBufRef).

    Seri dimenangkan label yang lebih dulu masuk jendela — dict Python
    mempertahankan urutan sisip persis seperti Map di JavaScript, jadi urutan
    penyelesaian seri sama dengan web. (Fungsi murni.)
    """
    hasil: list[tuple[str | None, float]] = []
    jendela: list[tuple[str, float]] = []
    for label, confidence in per_frame:
        if not label:
            jendela.clear()
            hasil.append((None, 0.0))
            continue
        jendela.append((label, confidence))
        if len(jendela) > _SMOOTH_WINDOW:
            jendela.pop(0)

        rekap: dict[str, list[float]] = {}
        for isi_label, isi_conf in jendela:
            catatan = rekap.setdefault(isi_label, [0.0, 0.0])
            catatan[0] += 1
            catatan[1] += isi_conf

        terbaik, jumlah, total = label, 0.0, 0.0
        for isi_label, (count, conf_sum) in rekap.items():
            if count > jumlah:
                terbaik, jumlah, total = isi_label, count, conf_sum
        hasil.append((terbaik, total / jumlah if jumlah else confidence))
    return hasil


def _web_reader_segments(
    per_frame: list[tuple[str | None, float]],
    timestamps: list[int],
    kind: str,
    n_bertangan: int,
) -> tuple[list[Segment], float]:
    """Pembaca web utuh: rangkaian label yang benar-benar TERBACA pengguna web.

    Tiga lapis, semuanya salinan perilaku web:
    1. Gating ambang per frame — /recognize live mengembalikan teks KOSONG di
       bawah min_confidence, dan hasil kosong me-reset jendela majority
       (SignRecognizer.tsx handleStreamResult).
    2. Majority-vote 5 sampel → label TAMPIL di layar.
    3. Hanya label tampil yang bertahan >= _WEB_STABLE_MS yang dirangkai; run
       label sama yang terputus kedip <= _WEB_MERGE_GAP_MS digabung dulu
       supaya kedipan deteksi tidak menggagalkan syarat stabil.
    (Fungsi murni — diuji unit test.)
    """
    gated = [
        (label, confidence)
        if label and confidence >= settings.min_confidence
        else (None, 0.0)
        for label, confidence in per_frame
    ]
    tampil = _majority_smooth(gated)

    runs: list[dict] = []  # {label, start, end, confs} — indeks kisi 66 ms
    for index, (label, confidence) in enumerate(tampil):
        if label is None:
            continue
        if runs and runs[-1]["label"] == label and index - runs[-1]["end"] <= 1:
            runs[-1]["end"] = index
            runs[-1]["confs"].append(confidence)
        else:
            runs.append(
                {"label": label, "start": index, "end": index, "confs": [confidence]}
            )

    merged: list[dict] = []
    for run in runs:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous["label"] == run["label"]
            and timestamps[run["start"]] - timestamps[previous["end"]]
            <= _WEB_MERGE_GAP_MS
        ):
            previous["end"] = run["end"]
            previous["confs"].extend(run["confs"])
        else:
            merged.append(run)

    stabil = [
        run
        for run in merged
        if timestamps[run["end"]] - timestamps[run["start"]] >= _WEB_STABLE_MS
    ]
    segments = [
        Segment(
            label=run["label"],
            kind=kind,
            confidence=round(sum(run["confs"]) / len(run["confs"]), 4),
            startMs=timestamps[run["start"]],
            endMs=timestamps[run["end"]],
        )
        for run in stabil
    ]
    coverage = sum(run["end"] - run["start"] + 1 for run in stabil) / n_bertangan
    return segments, coverage


def _static_segments(
    frames: list, timestamps: list[int], stage: str
) -> tuple[list[Segment], float]:
    """Deteksi rangkaian pose statis: run label stabil dari klasifikasi per frame.

    Berlaku untuk stage "abjad" (ejaan huruf) dan "angka" (deret angka).
    Jalur UTAMA = pembaca web utuh (_web_reader_segments) — persis yang dilihat
    pengguna web live. Rekaman terlalu singkat untuk aturan stabil 1,1 dtk
    jatuh ke pembaca run 330 ms lama di bawah, supaya tetap ada jawaban dan
    Mirror-TTA tetap bekerja (bukan ke frame tunggal).
    Mengembalikan (segments, coverage); coverage = rasio frame bertangan yang
    tercakup run valid — pembeda rangkaian asli dari hold sesaat dalam kata.
    """
    kind = "huruf" if stage == "abjad" else "angka"
    frames, timestamps = _resample_web_grid(frames, timestamps)
    per_frame = predict_frame_labels("BISINDO", stage, frames)
    if not per_frame:
        return [], 0.0
    per_frame = per_frame[: len(timestamps)]
    n_bertangan = max(1, sum(1 for hands in frames if hands))

    if settings.pembaca_web_statis:
        segments, coverage = _web_reader_segments(
            per_frame, timestamps, kind, n_bertangan
        )
        if segments:
            return segments, coverage
        # Tidak ada label yang stabil 1,1 dtk (rekaman sangat singkat) —
        # lanjut ke pembaca run lama di bawah.

    if settings.web_smoothing_statis:
        per_frame = _majority_smooth(per_frame)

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
        if (timestamps[run["end"]] - timestamps[run["start"]]) >= _MIN_LETTER_MS
        and sum(run["confs"]) / len(run["confs"]) >= settings.min_confidence
    ]

    merged: list[dict] = []
    for run in valid:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous["label"] == run["label"]
            and timestamps[run["start"]] - timestamps[previous["end"]]
            <= _LETTER_MERGE_GAP_MS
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


def _drop_ghost_letters(segments: list[Segment]) -> list[Segment]:
    """Buang segmen huruf yang hanya berupa fase transisi, lalu satukan kembaran.

    Dua aturan, keduanya berbasis WAKTU seperti aplikasi web:
    1. Segmen sangat pendek (< _GHOST_MAX_MS) yang berdampingan dengan segmen
       jauh lebih panjang (< _GHOST_RATIO x terpanjang) dibuang.
    2. Segmen bertetangga berlabel sama dengan jeda kecil digabung, supaya satu
       huruf yang sempat terputus tidak terbaca dua kali ("AA").

    Ejaan asli tidak terdampak: tiap hurufnya ditahan kira-kira sama lama,
    sehingga tak ada yang di bawah setengah durasi terpanjang.
    (Fungsi murni — diuji unit test.)
    """
    if len(segments) < 2:
        return segments

    terpanjang = max(s.endMs - s.startMs for s in segments)
    disaring = [
        s
        for s in segments
        if (s.endMs - s.startMs) >= _GHOST_MAX_MS
        or (s.endMs - s.startMs) >= _GHOST_RATIO * terpanjang
    ]
    if not disaring:
        disaring = list(segments)

    hasil: list[Segment] = [disaring[0]]
    for segment in disaring[1:]:
        sebelumnya = hasil[-1]
        if (
            segment.label == sebelumnya.label
            and segment.startMs - sebelumnya.endMs <= _LETTER_SAME_MERGE_MS
        ):
            hasil[-1] = sebelumnya.model_copy(
                update={
                    "endMs": segment.endMs,
                    "confidence": max(sebelumnya.confidence, segment.confidence),
                }
            )
        else:
            hasil.append(segment)
    return hasil


def _letter_segments(frames: list, timestamps: list[int]) -> tuple[list[Segment], float]:
    """Deteksi rangkaian huruf (dipakai jalur stage auto)."""
    return _static_segments(frames, timestamps, "abjad")


def _word_segments(frames: list, timestamps: list[int]) -> list[Segment]:
    """Deteksi rangkaian kata: segmen gestur aturan web, kenali per segmen."""
    chunks = _gesture_segments(frames, timestamps)
    if len(chunks) < 2:
        return []

    segments: list[Segment] = []
    for start, end, seg_frames in chunks:
        result = predict_sequence(
            SequencePayload(mode="BISINDO", stage="kata", frames=seg_frames)
        )
        if result.model_loaded and result.text:
            segments.append(
                Segment(
                    label=result.text,
                    kind=result.kind,
                    confidence=round(result.confidence, 4),
                    startMs=timestamps[start],
                    endMs=timestamps[end],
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
        segments = _drop_ghost_letters(segments)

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

    # Kata dinilai per segmen gestur (aturan sama dgn web), bukan pada frame
    # mentah seutuhnya; segmen ter-yakin mewakili jalur kata di arbitrase auto.
    sequence_result: RecognitionResult | None = None
    if frames:
        kata_segments = _gesture_segments(frames, timestamps)
        if kata_segments:
            sequence_result = max(
                (
                    predict_sequence(
                        SequencePayload(
                            mode="BISINDO", stage="kata", frames=seg_frames
                        )
                    )
                    for _, _, seg_frames in kata_segments
                ),
                key=lambda r: r.confidence,
            )
            if sequence_result.confidence < settings.min_confidence_kata:
                # Segmen ter-yakin pun di bawah ambang: mungkin gestur terbelah
                # dropout deteksi — beri kesempatan kedua lewat gabungan segmen
                # bertetangga (sama dgn jalur stage=kata).
                for _, _, merged in _rescue_merged_results(
                    kata_segments, timestamps
                ):
                    if merged.confidence > sequence_result.confidence:
                        sequence_result = merged
        else:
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

    letter_track: list[Segment] = []
    letter_coverage = 0.0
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
        if multi is letter_track and multi is not None:
            # Keputusan ejaan-vs-kata tetap memakai run asli (coverage), tetapi
            # yang ditampilkan sudah bersih dari huruf transisi.
            multi = _drop_ghost_letters(multi)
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

    # Arbitrase tunggal (permintaan Asad 26 Agu: "fokus kata dulu, baru huruf"):
    # 1. HOLD STATIS menang lebih dulu: satu label huruf yang TAMPIL stabil
    #    >= 1,1 dtk dan menutupi mayoritas rekaman (pembaca web) hampir pasti
    #    pose statis yang disengaja — kecuali model kata SANGAT yakin (>= 0,9;
    #    beberapa kata memang nyaris diam, mis. "Ingat" di telinga).
    # 2. KATA DULU: di luar hold statis, kata >= ambang kata menang tanpa adu
    #    PD lintas model — softmax frame statis (26/19 kelas) hampir selalu
    #    jenuh ~0,99, sedangkan PD kata wajar 0,5-0,9 (63 kelas), jadi adu PD
    #    mentah membuat huruf/angka hampir selalu mencuri kata yang benar.
    # 3. Sisanya: aturan lama (ada-teks, lalu confidence).
    word_conf_tunggal = (
        sequence_result.confidence
        if sequence_result is not None
        and sequence_result.model_loaded
        and sequence_result.text
        else 0.0
    )
    hold_statis = (
        len(letter_track) == 1 and letter_coverage >= _LETTER_COVERAGE_MIN
    )
    if hold_statis and word_conf_tunggal < _WORD_OVERRIDE_CONF:
        segment = letter_track[0]
        return RecognitionResult(
            text=segment.label,
            kind=segment.kind,
            confidence=segment.confidence,
            candidates=_merge_candidates(
                [
                    RecognitionResult(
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
                        stage="auto",
                        model_loaded=True,
                    )
                ]
                + singles
            ),
            mode="BISINDO",
            stage="auto",
            model_loaded=True,
            # Kontrak lama dipertahankan: satu gerakan -> tanpa segments[].
        )
    if word_conf_tunggal >= settings.min_confidence_kata:
        winner = sequence_result
    else:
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
    return _kata_video_result(path)

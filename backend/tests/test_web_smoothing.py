"""Uji lapisan penghalus aplikasi WEB yang dipindahkan ke server (PERUBAHAN 19).

Latar: web tidak pernah membaca label per-frame mentah. Ia mengirim frame pada
kisi waktu tetap (SEND_INTERVAL_MS 66 ms) lalu menampilkan label MAYORITAS dari
5 hasil terakhir (SMOOTH_WINDOW). Jalur video unggahan HP dulu melewatkan kedua
langkah itu, sehingga (a) rekaman 60 fps mengubah arti setiap ambang berbasis
frame, dan (b) satu frame transisi memecah run huruf jadi dua potongan pendek.

Berkas acuan: amertasign-nextjs/lib/config.ts + components/SignRecognizer.tsx.
"""
from __future__ import annotations

from app.ml.media_landmarks import _MIN_SHORT_SIDE, _upscale_if_small
from app.ml.media_recognition import (
    _SEND_INTERVAL_MS,
    _SMOOTH_WINDOW,
    _majority_smooth,
    _resample_web_grid,
)


def _labels(*runs: tuple[str | None, float, int]) -> list[tuple[str | None, float]]:
    """Susun deret (label, confidence) dari (label, pd, jumlah_sampel)."""
    keluar: list[tuple[str | None, float]] = []
    for label, pd, jumlah in runs:
        keluar.extend([(label, pd)] * jumlah)
    return keluar


class TestKisiWaktuWeb:
    def test_video_30fps_stride2_tidak_berubah(self) -> None:
        """Sumber 30 fps ber-stride 2 sudah ~66 ms: semua sampel dipertahankan."""
        frames = [[{"h": i}] for i in range(10)]
        timestamps = [i * 67 for i in range(10)]
        hasil_frames, hasil_ts = _resample_web_grid(frames, timestamps)
        assert hasil_frames == frames
        assert hasil_ts == timestamps

    def test_video_60fps_diturunkan_ke_kisi_66ms(self) -> None:
        """Sumber 60 fps ber-stride 2 = 33 ms: separuh sampel dibuang."""
        frames = [[{"h": i}] for i in range(12)]
        timestamps = [i * 33 for i in range(12)]
        _, hasil_ts = _resample_web_grid(frames, timestamps)
        assert hasil_ts == [0, 66, 132, 198, 264, 330]
        for sebelum, sesudah in zip(hasil_ts, hasil_ts[1:]):
            assert sesudah - sebelum >= _SEND_INTERVAL_MS

    def test_frame_tanpa_tangan_ikut_dipertahankan(self) -> None:
        """Jeda tangan-hilang memisahkan huruf; web pun tetap mengirimnya."""
        frames = [[{"h": 0}], [], [], [{"h": 1}]]
        timestamps = [0, 70, 140, 210]
        hasil_frames, _ = _resample_web_grid(frames, timestamps)
        assert hasil_frames == frames

    def test_masukan_tak_sepadan_dibiarkan(self) -> None:
        assert _resample_web_grid([], []) == ([], [])
        assert _resample_web_grid([[{"h": 0}]], []) == ([[{"h": 0}]], [])


class TestMajoritySmooth:
    def test_kedip_tunggal_diserap(self) -> None:
        """Satu frame transisi di tengah pose tidak boleh memecah run huruf."""
        mentah = _labels(("A", 0.9, 5), ("Q", 0.3, 1), ("A", 0.9, 5))
        halus = _majority_smooth(mentah)
        assert [label for label, _ in halus] == ["A"] * 11

    def test_label_kosong_mengosongkan_jendela(self) -> None:
        """Sama dgn web: hasil tanpa teks me-reset smoothBufRef."""
        mentah = _labels(("1", 0.9, 5), (None, 0.0, 2), ("5", 0.9, 1))
        halus = _majority_smooth(mentah)
        assert [label for label, _ in halus[5:]] == [None, None, "5"]

    def test_pergantian_label_tertunda_bukan_hilang(self) -> None:
        """Peralihan huruf tertunda ~2 sampel (mayoritas), lalu label baru menang."""
        mentah = _labels(("A", 0.9, 5), ("B", 0.9, 5))
        halus = [label for label, _ in _majority_smooth(mentah)]
        assert halus == ["A"] * 7 + ["B"] * 3

    def test_seri_dimenangkan_label_lebih_dulu_masuk(self) -> None:
        """Urutan sisip dict Python = urutan Map JS, jadi tie-break sama dgn web."""
        mentah = _labels(("A", 0.5, 1), ("B", 0.99, 1))
        halus = _majority_smooth(mentah)
        assert halus[1][0] == "A"

    def test_confidence_dirata_dalam_jendela(self) -> None:
        mentah = _labels(("A", 0.6, 1), ("A", 0.8, 1))
        halus = _majority_smooth(mentah)
        assert halus[1] == ("A", 0.7)

    def test_jendela_dibatasi_lima_sampel(self) -> None:
        """Label lama di luar jendela tidak lagi ikut menghitung."""
        mentah = _labels(("A", 0.9, 3), ("B", 0.9, _SMOOTH_WINDOW))
        halus = [label for label, _ in _majority_smooth(mentah)]
        assert halus[-1] == "B"

    def test_deret_kosong(self) -> None:
        assert _majority_smooth([]) == []


class TestUpscaleFrameKecil:
    """Penaik resolusi unggahan mobile terkompresi (sisi terpendek < 480 px)."""

    def test_frame_kecil_diperbesar_ke_ambang(self) -> None:
        import numpy as np

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        hasil = _upscale_if_small(frame)
        assert min(hasil.shape[:2]) == _MIN_SHORT_SIDE
        # Rasio aspek dipertahankan (320/240 = 4:3 -> 640x480).
        assert hasil.shape[:2] == (480, 640)

    def test_frame_portrait_kecil(self) -> None:
        import numpy as np

        frame = np.zeros((640, 360, 3), dtype=np.uint8)
        hasil = _upscale_if_small(frame)
        assert hasil.shape[:2] == (853, 480)

    def test_frame_normal_tidak_disentuh(self) -> None:
        import numpy as np

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        assert _upscale_if_small(frame) is frame

    def test_frame_tepat_di_ambang_tidak_disentuh(self) -> None:
        import numpy as np

        frame = np.zeros((_MIN_SHORT_SIDE, 854, 3), dtype=np.uint8)
        assert _upscale_if_small(frame) is frame

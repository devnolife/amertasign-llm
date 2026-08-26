"""Uji Mirror-TTA huruf/angka & penindasan huruf hantu (PERUBAHAN 18).

Latar: 26 Agu 2026 terbukti bahwa video ter-mirror (kamera depan HP / pengguna
kidal) menjatuhkan akurasi huruf 0,846 -> 0,462 pada jalur video, dengan PD
tetap 0,87-1,00 sehingga tidak tersaring ambang. Stage kata sudah kebal lewat
Swap-TTA; huruf/angka belum.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.ml.media_recognition import _drop_ghost_letters
from app.ml.normalize import (
    FEATURES_PER_HAND,
    frame_to_features,
    mirror_frame_features,
)
from app.schemas.landmarks import Segment


def _hand(handedness: str, dx: float) -> dict:
    """Tangan sederhana: 21 titik dgn pergeseran x berbeda per jari."""
    return {
        "handedness": handedness,
        "score": 0.9,
        "landmarks": [
            {"x": 0.5 + dx * i, "y": 0.5 + 0.01 * i, "z": 0.0} for i in range(21)
        ],
    }


def _segment(label: str, start: int, end: int, conf: float = 0.9) -> Segment:
    return Segment(
        label=label, kind="huruf", confidence=conf, startMs=start, endMs=end
    )


class TestMirrorFeatures:
    def test_dua_kali_cermin_kembali_ke_asal(self) -> None:
        fitur = frame_to_features([_hand("Left", 0.01)], max_hands=2)
        bolak_balik = mirror_frame_features(
            mirror_frame_features(fitur, max_hands=2), max_hands=2
        )
        assert np.allclose(fitur, bolak_balik)

    def test_cermin_menukar_slot_tangan(self) -> None:
        kiri = frame_to_features([_hand("Left", 0.01)], max_hands=2)
        cermin = mirror_frame_features(kiri, max_hands=2)
        # Slot Left semula terisi; setelah dicermin isinya pindah ke slot Right.
        assert np.allclose(cermin[:FEATURES_PER_HAND], 0.0)
        assert not np.allclose(cermin[FEATURES_PER_HAND:], 0.0)

    def test_cermin_menegasikan_sumbu_x_saja(self) -> None:
        fitur = frame_to_features([_hand("Right", 0.02)], max_hands=1)
        cermin = mirror_frame_features(fitur, max_hands=1)
        assert np.allclose(cermin[0::3], -fitur[0::3])
        assert np.allclose(cermin[1::3], fitur[1::3])
        assert np.allclose(cermin[2::3], fitur[2::3])

    def test_menerima_batch_dua_dimensi(self) -> None:
        fitur = np.stack(
            [
                frame_to_features([_hand("Left", 0.01)], max_hands=2),
                frame_to_features([_hand("Right", 0.02)], max_hands=2),
            ]
        )
        cermin = mirror_frame_features(fitur, max_hands=2)
        assert cermin.shape == fitur.shape

    def test_lebar_fitur_tidak_cocok_ditolak(self) -> None:
        with pytest.raises(ValueError):
            mirror_frame_features(np.zeros(10, dtype=np.float32), max_hands=2)


class TestMirrorTtaPrediksi:
    """Mirror-TTA memilih orientasi berdasarkan KESTABILAN label antar-frame."""

    class _Clf:
        """Classifier palsu: label stabil hanya bila jumlah sumbu x NEGATIF.

        Orientasi 'benar' (x negatif) -> semua frame label 1.
        Orientasi 'salah' -> label berganti-ganti (tidak stabil) meski PD tinggi.
        """

        def predict_proba(self, features: np.ndarray) -> np.ndarray:
            out = []
            for i, row in enumerate(np.atleast_2d(features)):
                if float(row[0::3].sum()) < 0:
                    out.append([0.05, 0.95])
                else:
                    # Sama-sama yakin, tetapi label berpindah-pindah.
                    out.append([0.95, 0.05] if i % 2 else [0.05, 0.95])
            return np.array(out)

    def _urutan(self, n: int = 6) -> np.ndarray:
        return np.stack(
            [
                frame_to_features([_hand("Left", 0.01 + 0.001 * i)], max_hands=2)
                for i in range(n)
            ]
        )

    def test_memakai_cermin_bila_labelnya_lebih_stabil(self) -> None:
        from app.ml.registry import _mirror_tta_proba

        proba = _mirror_tta_proba(self._Clf(), self._urutan(), max_hands=2)
        assert len({int(np.argmax(p)) for p in proba}) == 1

    def test_keputusan_seragam_untuk_semua_frame(self) -> None:
        from app.ml.registry import _mirror_tta_proba

        proba = _mirror_tta_proba(self._Clf(), self._urutan(), max_hands=2)
        assert len({round(float(p.max()), 6) for p in proba}) == 1

    def test_kestabilan_dihitung_benar(self) -> None:
        from app.ml.registry import _kestabilan

        stabil = np.array([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]])
        goyah = np.array([[0.1, 0.9], [0.9, 0.1], [0.2, 0.8], [0.8, 0.2]])
        assert _kestabilan(stabil) == pytest.approx(1.0)
        assert _kestabilan(goyah) == pytest.approx(0.5)

    def test_skor_orientasi_menggabungkan_stabil_dan_pd(self) -> None:
        """Pose diam yang salah-yakin harus kalah dari yang benar-yakin."""
        from app.ml.registry import _skor_orientasi

        yakin = np.array([[0.1, 0.9], [0.1, 0.9], [0.2, 0.8], [0.2, 0.8]])
        # Sama-sama stabil penuh, tetapi PD lebih rendah.
        ragu = np.array([[0.4, 0.6], [0.4, 0.6], [0.4, 0.6], [0.4, 0.6]])
        assert _skor_orientasi(yakin) == pytest.approx(0.85)
        assert _skor_orientasi(ragu) == pytest.approx(0.6)
        assert _skor_orientasi(np.empty((0, 2))) == 0.0

    def test_sama_stabil_tetap_memakai_orientasi_asli(self) -> None:
        """Tanpa keunggulan kestabilan, orientasi asli yang menang."""
        from app.ml.registry import _mirror_tta_proba

        class _Netral:
            def predict_proba(self, features: np.ndarray) -> np.ndarray:
                n = len(np.atleast_2d(features))
                # Selalu stabil, tetapi label berbeda per orientasi.
                baris = (
                    [0.2, 0.8]
                    if float(np.atleast_2d(features)[0][0::3].sum()) < 0
                    else [0.8, 0.2]
                )
                return np.array([baris] * n)

        proba = _mirror_tta_proba(_Netral(), self._urutan(), max_hands=2)
        assert int(np.argmax(proba[0])) == 0

    def test_lebar_fitur_aneh_kembali_ke_perilaku_lama(self) -> None:
        from app.ml.registry import _mirror_tta_proba

        aneh = np.zeros((1, 7), dtype=np.float32)
        proba = _mirror_tta_proba(self._Clf(), aneh, max_hands=2)
        assert proba.shape == (1, 2)

    def test_margin_per_stage_angka_lebih_tipis(self) -> None:
        """Digit ditahan diam: kedua orientasi hampir sama stabil, sehingga
        angka memakai margin 0,01 (huruf tetap 0,03). Bukti sapu 26 Agu:
        margin 0,01 menaikkan angka-cermin 0,750 -> 0,821 tanpa menurunkan
        asli. Margin longgar tidak boleh membalik keputusan; margin tipis
        harus membalik saat cermin unggul tipis."""
        from app.ml.registry import _MIRROR_MARGIN_STAGE, _mirror_tta_proba

        assert _MIRROR_MARGIN_STAGE["angka"] == pytest.approx(0.01)

        class _UnggulTipis:
            """Cermin (x negatif) sedikit lebih yakin: selisih skor ~0,02."""

            def predict_proba(self, features: np.ndarray) -> np.ndarray:
                rows = np.atleast_2d(features)
                cermin = float(rows[0][0::3].sum()) < 0
                baris = [0.08, 0.92] if cermin else [0.10, 0.90]
                return np.array([baris] * len(rows))

        urutan = self._urutan()
        tipis = _mirror_tta_proba(_UnggulTipis(), urutan, max_hands=2, margin=0.01)
        longgar = _mirror_tta_proba(_UnggulTipis(), urutan, max_hands=2, margin=0.03)
        assert int(np.argmax(tipis[0])) == 1  # cermin dipakai
        assert float(longgar[0][1]) == pytest.approx(0.90)  # tetap asli

    def test_jalur_frame_tunggal_tidak_memakai_mirror(self) -> None:
        """Jalur live (satu frame per panggilan) sengaja tidak dicermin."""
        from app.ml.registry import _frame_proba

        fitur = frame_to_features([_hand("Left", 0.01)], max_hands=2).reshape(1, -1)
        tanpa = _frame_proba(self._Clf(), fitur, "abjad", 2, urutan=False)
        assert np.allclose(tanpa, self._Clf().predict_proba(fitur))


class TestHurufHantu:
    def test_transisi_pendek_dibuang(self) -> None:
        # Kasus nyata: video huruf C terbaca "CO" (C 1133 ms + hantu O 533 ms).
        hasil = _drop_ghost_letters(
            [_segment("C", 0, 1133), _segment("O", 1200, 1733)]
        )
        assert [s.label for s in hasil] == ["C"]

    def test_huruf_kembar_digabung(self) -> None:
        # Kasus nyata: huruf A terbaca "AA" karena run-nya sempat terputus.
        hasil = _drop_ghost_letters(
            [_segment("A", 0, 900), _segment("A", 1100, 2000)]
        )
        assert [s.label for s in hasil] == ["A"]
        assert hasil[0].endMs == 2000

    def test_ejaan_asli_tidak_terganggu(self) -> None:
        # "BUKU" — tiap huruf ditahan kira-kira sama lama, tak ada yang dibuang.
        ejaan = [
            _segment("B", 0, 900),
            _segment("U", 1000, 1900),
            _segment("K", 2000, 2850),
            _segment("U", 2950, 3900),
        ]
        hasil = _drop_ghost_letters(ejaan)
        assert [s.label for s in hasil] == ["B", "U", "K", "U"]

    def test_satu_segmen_dibiarkan(self) -> None:
        satu = [_segment("Z", 0, 300)]
        assert _drop_ghost_letters(satu) == satu

    def test_semua_pendek_tidak_dikosongkan(self) -> None:
        pendek = [_segment("A", 0, 200), _segment("B", 300, 500)]
        hasil = _drop_ghost_letters(pendek)
        assert len(hasil) == 2

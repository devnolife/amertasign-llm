"""Normalisasi landmark tangan menjadi vektor fitur.

Tujuan: membuat fitur yang invarian terhadap translasi & skala (posisi tangan di
frame dan jarak ke kamera) sehingga model lebih robust.

Skema fitur:
- Tiap tangan: 21 titik (x, y, z) digeser relatif ke wrist (titik 0), lalu diskalakan
  dengan jarak wrist -> middle_finger_mcp (titik 9). Hasil: vektor 63 dimensi.
- Frame digabung mengikuti slot handedness yang konsisten: [Left, Right]. Tangan yang
  tidak terdeteksi diisi nol. BISINDO -> max_hands=2 (126 dim), SIBI -> max_hands=1 (63 dim).
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

WRIST = 0
MIDDLE_FINGER_MCP = 9
NUM_LANDMARKS = 21
FEATURES_PER_HAND = NUM_LANDMARKS * 3  # 63
HAND_ORDER = ("Left", "Right")


def _hand_to_array(landmarks: Sequence) -> np.ndarray:
    """Ubah daftar landmark (objek dengan .x/.y/.z atau dict) -> array (21, 3)."""
    pts = np.empty((NUM_LANDMARKS, 3), dtype=np.float32)
    for i, lm in enumerate(landmarks):
        if isinstance(lm, dict):
            pts[i] = (lm["x"], lm["y"], lm.get("z", 0.0))
        else:
            pts[i] = (lm.x, lm.y, getattr(lm, "z", 0.0))
    return pts


def normalize_hand(landmarks: Sequence) -> np.ndarray:
    """Normalisasi satu tangan -> vektor fitur (63,)."""
    pts = _hand_to_array(landmarks)
    # Translasi: jadikan wrist sebagai origin
    pts = pts - pts[WRIST]
    # Skala: jarak wrist -> middle_finger_mcp
    scale = np.linalg.norm(pts[MIDDLE_FINGER_MCP])
    if scale < 1e-6:
        scale = 1.0
    pts = pts / scale
    return pts.reshape(-1).astype(np.float32)


def frame_to_features(hands: Iterable, max_hands: int = 2) -> np.ndarray:
    """Gabungkan tangan-tangan dalam satu frame -> vektor fitur fixed-length.

    - max_hands == 1 (mis. SIBI): pakai SATU tangan dominan (skor tertinggi),
      tanpa peduli handedness. Mengikat ke slot handedness justru membuang tangan
      bila label-nya tak sesuai slot.
    - max_hands >= 2 (mis. BISINDO): pakai slot terurut [Left, Right]; slot kosong
      diisi nol sehingga posisi relatif kedua tangan konsisten.
    """
    hands = list(hands)

    if max_hands == 1:
        if not hands:
            return np.zeros(FEATURES_PER_HAND, dtype=np.float32)

        def _score(h):
            return h["score"] if isinstance(h, dict) else getattr(h, "score", 1.0)

        best = max(hands, key=_score)
        landmarks = best["landmarks"] if isinstance(best, dict) else best.landmarks
        return normalize_hand(landmarks)

    slots = {name: np.zeros(FEATURES_PER_HAND, dtype=np.float32) for name in HAND_ORDER}
    for hand in hands:
        handedness = hand["handedness"] if isinstance(hand, dict) else hand.handedness
        landmarks = hand["landmarks"] if isinstance(hand, dict) else hand.landmarks
        if handedness in slots:
            slots[handedness] = normalize_hand(landmarks)

    ordered = [slots[name] for name in HAND_ORDER[:max_hands]]
    return np.concatenate(ordered, axis=0)


def max_hands_for_mode(mode: str) -> int:
    """BISINDO umumnya dua tangan; SIBI (abjad) satu tangan."""
    return 2 if mode == "BISINDO" else 1


def mirror_frame_features(features: np.ndarray, max_hands: int = 2) -> np.ndarray:
    """Cerminkan vektor fitur frame secara horizontal (sumbu x).

    Bekerja langsung di ruang fitur `frame_to_features`, jadi tidak perlu
    mendeteksi ulang landmark: sumbu x tiap titik dinegasikan (fitur sudah
    relatif terhadap wrist, sehingga negasi = pencerminan sempurna) dan slot
    [Left, Right] ditukar karena tangan kiri pada cermin menjadi tangan kanan.

    Menerima (F,) maupun (n, F). Fungsi murni — diuji unit test.
    """
    arr = np.asarray(features, dtype=np.float32)
    satu_baris = arr.ndim == 1
    if satu_baris:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("features harus 1D (F,) atau 2D (n, F)")

    lebar = FEATURES_PER_HAND * max_hands
    if arr.shape[1] != lebar:
        raise ValueError(
            f"lebar fitur {arr.shape[1]} tidak cocok dgn max_hands={max_hands}"
        )

    out = arr.copy()
    out[:, 0::3] *= -1.0  # sumbu x tiap landmark
    if max_hands >= 2:
        kiri = out[:, :FEATURES_PER_HAND].copy()
        kanan = out[:, FEATURES_PER_HAND : FEATURES_PER_HAND * 2].copy()
        out[:, :FEATURES_PER_HAND] = kanan
        out[:, FEATURES_PER_HAND : FEATURES_PER_HAND * 2] = kiri
    return out[0] if satu_baris else out


def sequence_to_features(frames: Iterable[Iterable], max_hands: int = 2) -> np.ndarray:
    """Ubah urutan frame -> array (T, F) untuk model temporal."""
    feats = [frame_to_features(frame, max_hands=max_hands) for frame in frames]
    if not feats:
        return np.zeros((0, FEATURES_PER_HAND * max_hands), dtype=np.float32)
    return np.stack(feats, axis=0)


def resample_sequence(seq: np.ndarray, length: int) -> np.ndarray:
    """Resample urutan (T, F) menjadi (length, F) via interpolasi linear.

    Membuat panjang urutan seragam sehingga bisa diratakan jadi vektor fitur
    fixed-length untuk classifier non-temporal (MLP). Robust terhadap durasi
    gestur yang bervariasi.
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2:
        raise ValueError("seq harus 2D (T, F)")
    t = seq.shape[0]
    if t == 0:
        return np.zeros((length, seq.shape[1] if seq.ndim == 2 else 0), dtype=np.float32)
    if t == length:
        return seq
    src = np.linspace(0.0, 1.0, num=t)
    dst = np.linspace(0.0, 1.0, num=length)
    out = np.empty((length, seq.shape[1]), dtype=np.float32)
    for j in range(seq.shape[1]):
        out[:, j] = np.interp(dst, src, seq[:, j])
    return out


def sequence_feature_vector(
    frames: Iterable[Iterable], max_hands: int, seq_len: int
) -> np.ndarray:
    """Urutan frame -> vektor fitur datar (seq_len * F) untuk classifier kata."""
    seq = sequence_to_features(frames, max_hands=max_hands)
    if seq.shape[0] == 0:
        return np.zeros(seq_len * FEATURES_PER_HAND * max_hands, dtype=np.float32)
    return resample_sequence(seq, seq_len).reshape(-1).astype(np.float32)


# ---------------------------------------------------------------------------
# FITUR VERSI 2 (kata) — menambah informasi yang DIBUANG fitur v1.
#
# Fitur v1 menggeser tiap tangan relatif ke wrist-nya sendiri, sehingga POSISI
# tangan terhadap tubuh/wajah dan LINTASAN gerak hilang. Padahal justru itu
# pembeda kata bergerak-mirip (dia/kalian/kita/mereka = menunjuk arah beda;
# dengar/tuli/ingat = area telinga vs kepala). Fitur v2 per frame (138 dim):
#   [0:126)   fitur v1 (bentuk tangan, tidak berubah)
#   [126:132) posisi wrist global 2 tangan (x,y,z), di-anchor ke rata-rata
#             wrist FRAME PERTAMA yang bertangan (invarian letak kamera,
#             lintasan tetap terekam; slot kosong = 0)
#   [132:138) velocity wrist = delta posisi antar frame (frame pertama = 0)
# Fungsi v1 TIDAK diubah — model lama tetap berjalan persis seperti sebelumnya.
# ---------------------------------------------------------------------------

WRIST_COORDS_PER_FRAME = 6  # 2 tangan x (x, y, z)
FEATURE_DIM_V2 = FEATURES_PER_HAND * 2 + WRIST_COORDS_PER_FRAME * 2  # 138


def _frame_wrists(hands: Iterable) -> np.ndarray:
    """Posisi wrist mentah per slot [Left, Right] -> (6,); slot kosong NaN."""
    out = np.full(WRIST_COORDS_PER_FRAME, np.nan, dtype=np.float32)
    for hand in hands:
        handedness = hand["handedness"] if isinstance(hand, dict) else hand.handedness
        landmarks = hand["landmarks"] if isinstance(hand, dict) else hand.landmarks
        if handedness not in HAND_ORDER:
            continue
        slot = HAND_ORDER.index(handedness)
        wrist = list(landmarks)[WRIST]
        if isinstance(wrist, dict):
            out[slot * 3 : slot * 3 + 3] = (wrist["x"], wrist["y"], wrist.get("z", 0.0))
        else:
            out[slot * 3 : slot * 3 + 3] = (wrist.x, wrist.y, getattr(wrist, "z", 0.0))
    return out


def sequence_to_features_v2(frames: Iterable[Iterable]) -> np.ndarray:
    """Urutan frame -> matriks fitur v2 (T, 138) untuk model kata v2.

    Selalu 2 tangan (BISINDO). Anchor posisi = rata-rata wrist yang terdeteksi
    pada frame pertama yang bertangan; frame/slot tanpa tangan bernilai 0 pada
    kanal posisi & velocity (konsisten dengan slot-nol fitur v1).
    """
    frames = [list(frame) for frame in frames]
    if not frames:
        return np.zeros((0, FEATURE_DIM_V2), dtype=np.float32)

    base = sequence_to_features(frames, max_hands=2)  # (T, 126)
    wrists = np.stack([_frame_wrists(frame) for frame in frames])  # (T, 6) + NaN

    anchor = np.zeros(3, dtype=np.float32)
    for row in wrists:
        pts = row.reshape(2, 3)
        valid = ~np.isnan(pts[:, 0])
        if valid.any():
            anchor = pts[valid].mean(axis=0)
            break

    positions = wrists.reshape(-1, 2, 3) - anchor  # broadcast anchor
    positions = np.nan_to_num(positions, nan=0.0).reshape(-1, 6).astype(np.float32)

    velocity = np.zeros_like(positions)
    if positions.shape[0] > 1:
        velocity[1:] = positions[1:] - positions[:-1]
    # Slot yang baru muncul/hilang menghasilkan lompatan besar dari/ke 0 —
    # biarkan: model belajar pola itu sebagai sinyal kemunculan tangan.

    return np.concatenate([base, positions, velocity], axis=1)


def sequence_feature_matrix_v2(frames: Iterable[Iterable], seq_len: int) -> np.ndarray:
    """Urutan frame -> (seq_len, 138) siap masuk model temporal v2."""
    seq = sequence_to_features_v2(frames)
    if seq.shape[0] == 0:
        return np.zeros((seq_len, FEATURE_DIM_V2), dtype=np.float32)
    return resample_sequence(seq, seq_len)


def sequence_feature_vector_v2(frames: Iterable[Iterable], seq_len: int) -> np.ndarray:
    """Urutan frame -> vektor datar (seq_len * 138) untuk classifier MLP v2."""
    return sequence_feature_matrix_v2(frames, seq_len).reshape(-1).astype(np.float32)

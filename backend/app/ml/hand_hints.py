"""Aturan jumlah tangan yang diharapkan per label (hint UX, bukan model).

Beberapa gestur (mis. angka 6-9 dan 10-19 pada BISINDO) selalu memakai dua
tangan di data training. Kalau live inference hanya melihat satu tangan, hasil
prediksi kemungkinan besar salah. Alih-alih diam-diam menampilkan tebakan,
backend mengirim `hand_hint` agar frontend bisa memberi tahu pengguna.

Sumber aturan: file "{mode}_expected_hands.json" di MODELS_DIR, dihasilkan dari
data landmark training oleh `bisindo-training/export_expected_hands.py`. Hanya
label dengan konsistensi jumlah tangan >= 85% yang dimasukkan, sehingga label
yang datanya campur aduk (mis. huruf N/P/Y) sengaja tidak diberi hint.

Tidak ada model/threshold yang diubah di sini.
"""
from __future__ import annotations

import json
import threading
from typing import Optional

from app.config import settings

_lock = threading.Lock()
_cache: dict[str, dict[str, dict[str, int]]] = {}


def _rules_for_mode(mode: str) -> dict[str, dict[str, int]]:
    if mode in _cache:
        return _cache[mode]
    with _lock:
        if mode in _cache:
            return _cache[mode]
        path = settings.models_dir / f"{mode}_expected_hands.json"
        rules: dict[str, dict[str, int]] = {}
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                rules = {
                    str(stage): {str(k): int(v) for k, v in labels.items()}
                    for stage, labels in raw.items()
                }
            except (ValueError, AttributeError, TypeError):
                rules = {}
        _cache[mode] = rules
        return rules


def reload_rules() -> None:
    """Kosongkan cache aturan (dipakai setelah model/aturan diperbarui)."""
    with _lock:
        _cache.clear()


def expected_hands(mode: str, stage: str, label: str) -> Optional[int]:
    """Jumlah tangan mayoritas untuk label ini, None bila tidak ada aturan."""
    return _rules_for_mode(mode).get(stage, {}).get(label)


def hand_hint(expected: Optional[int], detected: int, label: str) -> Optional[str]:
    """Pesan bantuan bila jumlah tangan terdeteksi tidak sesuai harapan."""
    if expected is None or detected <= 0 or expected == detected:
        return None
    if expected > detected:
        return (
            f"Gestur '{label}' biasanya pakai {expected} tangan — "
            "coba tunjukkan kedua tangan ke kamera dengan jelas."
        )
    return (
        f"Gestur '{label}' biasanya pakai {expected} tangan — "
        "coba sembunyikan tangan yang tidak dipakai dari frame."
    )

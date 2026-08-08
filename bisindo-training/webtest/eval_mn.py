#!/usr/bin/env python3
"""Evaluasi confusion M vs N (dan pasangan kelas lain) pada val split huruf."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train import _collect_static, _temporal_split  # noqa: E402

X, y, ts, src = _collect_static("huruf")
X_train, X_val, y_train, y_val = _temporal_split(X, y, ts, 0.2, src=src)

bundle = joblib.load(ROOT / "models" / "bisindo_huruf.joblib")
clf = bundle["clf"]

pred = clf.predict(X_val)
y_val = np.asarray(y_val)

print(f"Val samples: {len(y_val)}  overall acc: {(pred == y_val).mean():.3f}")
print()

# Per-kelas akurasi dan kesalahan dominan
print(f"{'kelas':>5} {'n':>5} {'acc':>6}  salah terbanyak")
for lbl in sorted(set(y_val)):
    mask = y_val == lbl
    acc = (pred[mask] == lbl).mean()
    wrong = Counter(pred[mask][pred[mask] != lbl]).most_common(3)
    wrong_s = ", ".join(f"{w}={c}" for w, c in wrong)
    flag = " <<<" if lbl in ("M", "N") else ""
    print(f"{lbl:>5} {mask.sum():>5} {acc:>6.3f}  {wrong_s}{flag}")

print()
# Fokus M/N dua arah
for a, b in (("M", "N"), ("N", "M")):
    mask = y_val == a
    n_confused = int((pred[mask] == b).sum())
    print(f"{a} terbaca {b}: {n_confused}/{mask.sum()}")

# Jumlah sampel training M/N per sumber
y_tr = np.asarray(y_train)
print()
print("Distribusi train:")
for lbl in ("M", "N"):
    print(f"  {lbl}: {(y_tr == lbl).sum()} sampel train, {(y_val == lbl).sum()} val")

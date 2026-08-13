#!/usr/bin/env python3
"""Eksperimen: mirror augmentation untuk angka (gestur 2 tangan).

Hipotesis: live testing 11+ tidak akurat karena slot tangan Kiri/Kanan user
terbalik dibanding konvensi dataset. Mirror augment (x -> -x, tukar slot)
membuat model invarian terhadap penukaran tangan.

Ukur: val acc normal DAN val acc pada data yang di-mirror (simulasi user
dengan tangan tertukar).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train import _augment, _collect_static, _temporal_split  # noqa: E402


def mirror(X: np.ndarray) -> np.ndarray:
    """Mirror horizontal: negasikan x tiap landmark, tukar slot [Left, Right]."""
    n = X.shape[0]
    pts = X.reshape(n, 2, 21, 3).copy()
    pts = pts[:, ::-1, :, :]          # tukar slot tangan
    pts[..., 0] *= -1.0               # flip x
    # slot kosong (nol) tetap nol; -0.0 tidak masalah
    return pts.reshape(n, -1).astype(np.float32)


def per_class(pred, yv, tag):
    yv = np.asarray(yv)
    print(f"  {tag}: acc={(pred == yv).mean():.3f}")
    def key(l):
        try:
            return int(l)
        except ValueError:
            return 999
    bad = []
    for lbl in sorted(set(yv.tolist()), key=key):
        m = yv == lbl
        acc = (pred[m] == lbl).mean()
        if acc < 0.9:
            wrong = Counter(pred[m][pred[m] != lbl]).most_common(2)
            bad.append(f"{lbl}={acc:.2f}({','.join(w for w, _ in wrong)})")
    print(f"    kelas <0.9: {'; '.join(bad) if bad else '-'}")


X, y, ts, src = _collect_static("angka")
Xtr, Xv, ytr, yv = _temporal_split(X, y, ts, 0.2, src=src)
Xv_m = mirror(Xv)
print(f"train={Xtr.shape[0]} val={Xv.shape[0]}")

print("\n[BASELINE] model angka sekarang:")
cur = joblib.load(ROOT / "models" / "bisindo_angka.joblib")["clf"]
per_class(cur.predict(Xv), yv, "val normal")
per_class(cur.predict(Xv_m), yv, "val MIRROR (tangan tertukar)")


def make_clf():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier((128, 64), activation="relu", max_iter=1000,
                                  n_iter_no_change=20, random_state=42)),
        ]
    )


print("\n[A] retrain tanpa mirror (kontrol, augment std):")
Xa, ya = _augment(Xtr, list(ytr), 3, 0.01, 63)
ca = make_clf()
ca.fit(Xa, ya)
per_class(ca.predict(Xv), yv, "val normal")
per_class(ca.predict(Xv_m), yv, "val MIRROR")

print("\n[B] retrain + mirror augmentation:")
Xm = mirror(Xtr)
Xtr_b = np.concatenate([Xtr, Xm], axis=0)
ytr_b = list(ytr) + list(ytr)
Xb, yb = _augment(Xtr_b, ytr_b, 3, 0.01, 63)
cb = make_clf()
cb.fit(Xb, yb)
per_class(cb.predict(Xv), yv, "val normal")
per_class(cb.predict(Xv_m), yv, "val MIRROR")

out = ROOT / "models" / "bisindo_angka_mirror_exp.joblib"
joblib.dump({"clf": cb, "labels": [str(c) for c in cb.classes_],
             "feature_dim": X.shape[1], "category": "angka", "dataset": "BISINDO"}, out)
print(f"\nkandidat disimpan: {out}")

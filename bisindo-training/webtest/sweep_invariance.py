#!/usr/bin/env python3
"""Sweep augmentasi invariansi tangan utk angka.

Realita live: (a) MediaPipe kadang salah label Left/Right -> slot tertukar
tanpa flip x; (b) user pakai tangan kebalikan / kamera mirror -> slot tertukar
+ flip x. Keduanya semantik sama utk angka BISINDO -> model harus invarian.

Bandingkan pada val: normal / swap-only / mirror. Pilih worst-case terbaik.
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


def swap_slots(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    pts = X.reshape(n, 2, 21, 3)[:, ::-1, :, :]
    return pts.reshape(n, -1).astype(np.float32).copy()


def mirror(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    pts = X.reshape(n, 2, 21, 3)[:, ::-1, :, :].copy()
    pts[..., 0] *= -1.0
    return pts.reshape(n, -1).astype(np.float32)


X, y, ts, src = _collect_static("angka")
Xtr, Xv, ytr, yv = _temporal_split(X, y, ts, 0.2, src=src)
yv_arr = np.asarray(yv)
VARIANTS = {"normal": Xv, "swap": swap_slots(Xv), "mirror": mirror(Xv)}


def evaluate(clf, name):
    accs = {}
    for tag, Xq in VARIANTS.items():
        pred = clf.predict(Xq)
        accs[tag] = (pred == yv_arr).mean()
    worst = min(accs.values())
    print(f"{name:<28} normal={accs['normal']:.3f} swap={accs['swap']:.3f} "
          f"mirror={accs['mirror']:.3f}  worst={worst:.3f}")
    return worst


def make_clf(hidden=(128, 64)):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden, activation="relu", max_iter=1000,
                              n_iter_no_change=20, random_state=42)),
    ])


def train_variant(name, extra_fns, times=3, hidden=(128, 64)):
    parts = [Xtr] + [fn(Xtr) for fn in extra_fns]
    Xb = np.concatenate(parts, axis=0)
    yb = list(ytr) * len(parts)
    Xa, ya = _augment(Xb, yb, times, 0.01, 63)
    clf = make_clf(hidden)
    clf.fit(Xa, ya)
    worst = evaluate(clf, name)
    return clf, worst


print("baseline (model sekarang):")
cur = joblib.load(ROOT / "models" / "bisindo_angka.joblib")["clf"]
evaluate(cur, "  current")
print()

results = {}
results["swap-only"] = train_variant("swap-only", [swap_slots])
results["mirror-only"] = train_variant("mirror-only", [mirror])
results["swap+mirror"] = train_variant("swap+mirror", [swap_slots, mirror])
results["swap+mirror x5 256"] = train_variant("swap+mirror x5 256", [swap_slots, mirror], times=5, hidden=(256, 128))

best_name, (best_clf, best_worst) = max(results.items(), key=lambda kv: kv[1][1])
print(f"\nTERBAIK: {best_name} (worst={best_worst:.3f})")

# detail per kelas varian terbaik pada ketiga kondisi
def key(l):
    try:
        return int(l)
    except ValueError:
        return 999

for tag, Xq in VARIANTS.items():
    pred = best_clf.predict(Xq)
    bad = []
    for lbl in sorted(set(yv_arr.tolist()), key=key):
        m = yv_arr == lbl
        acc = (pred[m] == lbl).mean()
        if acc < 0.9:
            wrong = Counter(pred[m][pred[m] != lbl]).most_common(2)
            bad.append(f"{lbl}={acc:.2f}({','.join(w for w, _ in wrong)})")
    print(f"  [{tag}] kelas <0.9: {'; '.join(bad) if bad else '-'}")

out = ROOT / "models" / "bisindo_angka_robust.joblib"
joblib.dump({"clf": best_clf, "labels": [str(c) for c in best_clf.classes_],
             "feature_dim": X.shape[1], "category": "angka", "dataset": "BISINDO",
             "note": f"hand-invariant: {best_name}"}, out)
print(f"disimpan: {out}")

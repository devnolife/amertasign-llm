#!/usr/bin/env python3
"""Sweep solusi confusion M/N: fitur tambahan + berbagai classifier + blending.

Baseline model utama (val): M->N 5/83, N->M 13/86  => 18 salah dari 169.
Cari kombinasi yang menurunkan total salah pasangan M/N.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train import _augment, _collect_static, _temporal_split  # noqa: E402

PAIR = ("M", "N")
FINGERTIPS = [4, 8, 12, 16, 20]  # thumb..pinky
KNUCKLES = [2, 5, 9, 13, 17]


def engineered(X: np.ndarray) -> np.ndarray:
    """Tambah fitur jarak: antar ujung jari dalam 1 tangan + antar tangan."""
    n = X.shape[0]
    pts = X.reshape(n, 2, 21, 3)
    feats = [X]
    key = FINGERTIPS + KNUCKLES
    for h in range(2):
        P = pts[:, h, key, :]  # (n, 10, 3)
        d = np.linalg.norm(P[:, :, None, :] - P[:, None, :, :], axis=-1)
        iu = np.triu_indices(len(key), k=1)
        feats.append(d[:, iu[0], iu[1]])  # 45 per tangan
    # antar tangan: fingertips kiri vs (fingertips+knuckles+wrist) kanan
    L = pts[:, 0, FINGERTIPS, :]
    Rk = pts[:, 1, key + [0], :]
    d = np.linalg.norm(L[:, :, None, :] - Rk[:, None, :, :], axis=-1)
    feats.append(d.reshape(n, -1))  # 5*11 = 55
    R = pts[:, 1, FINGERTIPS, :]
    Lk = pts[:, 0, key + [0], :]
    d2 = np.linalg.norm(R[:, :, None, :] - Lk[:, None, :, :], axis=-1)
    feats.append(d2.reshape(n, -1))
    return np.concatenate(feats, axis=1).astype(np.float32)


X, y, ts, src = _collect_static("huruf")
y_arr = np.asarray(y)
mask = np.isin(y_arr, PAIR)
idx = np.where(mask)[0]
Xp, yp = X[mask], y_arr[mask].tolist()
tsp = [ts[i] for i in idx]
srcp = [src[i] for i in idx]

X_train, X_val, y_train, y_val = _temporal_split(Xp, yp, tsp, 0.2, src=srcp)
y_val_arr = np.asarray(y_val)
print(f"train={X_train.shape[0]} val={X_val.shape[0]}")

# Augment sekali, dipakai semua model
X_aug, y_aug = _augment(X_train, list(y_train), times=8, sigma=0.015, n_blocks_dim=63)

main = joblib.load(ROOT / "models" / "bisindo_huruf.joblib")["clf"]
main_labels = [str(c) for c in main.classes_]
mi, ni = main_labels.index("M"), main_labels.index("N")
main_proba_val = main.predict_proba(X_val)
p_main = main_proba_val[:, [mi, ni]]
p_main = p_main / np.clip(p_main.sum(axis=1, keepdims=True), 1e-9, None)


def report(name: str, pred: np.ndarray) -> int:
    errs = 0
    parts = []
    for a, b in (("M", "N"), ("N", "M")):
        m = y_val_arr == a
        e = int((pred[m] == b).sum())
        errs += e
        parts.append(f"{a}->{b} {e}/{int(m.sum())}")
    print(f"{name:<38} {'  '.join(parts)}   total salah={errs}")
    return errs


report("BASELINE model utama (restricted)", np.where(p_main[:, 0] >= 0.5, "M", "N"))

models = {
    "SVC-rbf": Pipeline([("sc", StandardScaler()), ("m", SVC(C=10, gamma="scale", probability=True, random_state=42))]),
    "kNN-15": Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier(15, weights="distance"))]),
    "HGB": HistGradientBoostingClassifier(random_state=42),
    "LogReg": Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=1.0, max_iter=3000))]),
    "MLP-64-32": Pipeline([("sc", StandardScaler()), ("m", MLPClassifier((64, 32), alpha=1e-3, max_iter=2000, random_state=42))]),
}

results = {}
for feat_name, tf in (("raw", None), ("raw+dist", engineered)):
    Xa = X_aug if tf is None else tf(X_aug)
    Xv = X_val if tf is None else tf(X_val)
    for name, model in models.items():
        model.fit(Xa, y_aug)
        pv = model.predict_proba(Xv)
        cls = [str(c) for c in (model.classes_ if hasattr(model, "classes_") else model[-1].classes_)]
        pm = pv[:, cls.index("M")]
        key = f"{name} [{feat_name}]"
        # expert sendiri
        e1 = report(key, np.where(pm >= 0.5, "M", "N"))
        # blending 50/50 dengan model utama
        blend = 0.5 * p_main[:, 0] + 0.5 * pm
        e2 = report(key + " +blend0.5", np.where(blend >= 0.5, "M", "N"))
        results[key] = (e1, e2, model, tf)

best = min(results.items(), key=lambda kv: min(kv[1][0], kv[1][1]))
print()
print(f"TERBAIK: {best[0]}  (expert={best[1][0]}, blend={best[1][1]})")

#!/usr/bin/env python3
"""Latih expert biner M vs N untuk memperbaiki confusion pasangan ini.

Dipakai sebagai cascade: bila model utama memprediksi M/N, expert yang
menentukan pembagian probabilitas antara keduanya.

Simpan: models/bisindo_huruf_mn.joblib  {clf, labels:["M","N"], feature_dim}
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train import _augment, _collect_static, _temporal_split  # noqa: E402

PAIR = ("M", "N")

X, y, ts, src = _collect_static("huruf")
y_arr = np.asarray(y)
mask = np.isin(y_arr, PAIR)
Xp = X[mask]
yp = y_arr[mask].tolist()
tsp = [ts[i] for i in np.where(mask)[0]]
srcp = [src[i] for i in np.where(mask)[0]]
print(f"Sampel pasangan M/N: {Xp.shape[0]} (M={yp.count('M')}, N={yp.count('N')})")

X_train, X_val, y_train, y_val = _temporal_split(Xp, yp, tsp, 0.2, src=srcp)
X_aug, y_aug = _augment(X_train, list(y_train), times=8, sigma=0.015, n_blocks_dim=63)
print(f"Train: {X_train.shape[0]} -> augmented {X_aug.shape[0]}, Val: {X_val.shape[0]}")

clf = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=1e-3,
                max_iter=2000,
                n_iter_no_change=30,
                random_state=42,
            ),
        ),
    ]
)
clf.fit(X_aug, y_aug)

train_acc = accuracy_score(y_train, clf.predict(X_train))
val_pred = clf.predict(X_val)
val_acc = accuracy_score(y_val, val_pred)
print(f"Expert M/N  train acc={train_acc:.3f}  val acc={val_acc:.3f}")
y_val_arr = np.asarray(y_val)
for a, b in (("M", "N"), ("N", "M")):
    m = y_val_arr == a
    print(f"  {a} terbaca {b}: {int((val_pred[m] == b).sum())}/{int(m.sum())}")

bundle = {
    "clf": clf,
    "labels": [str(c) for c in clf.classes_],
    "feature_dim": Xp.shape[1],
    "category": "huruf_mn_expert",
    "dataset": "BISINDO",
}
out = ROOT / "models" / "bisindo_huruf_mn.joblib"
joblib.dump(bundle, out)
print(f"Disimpan: {out}")

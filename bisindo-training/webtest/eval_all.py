#!/usr/bin/env python3
"""Evaluasi ulang SEMUA model BISINDO yang tersimpan, memakai split temporal
deterministik yang sama persis dengan train.py. Menghasilkan CSV laporan."""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train import _collect_sequence, _collect_static, _temporal_split  # noqa: E402

OUT = ROOT / "logs" / "laporan"
OUT.mkdir(parents=True, exist_ok=True)


def split_with_src(X, y, ts, src, test_size=0.2):
    y_arr = np.asarray(y)
    ts_arr = np.asarray(ts)
    group_arr = np.array([f"{a}\0{b}" for a, b in zip(y_arr, src)])
    tr, va = [], []
    for g in np.unique(group_arr):
        idx = np.where(group_arr == g)[0]
        idx = idx[np.argsort(ts_arr[idx])]
        if len(idx) < 3:
            tr.extend(idx.tolist())
            continue
        n_val = max(1, int(round(len(idx) * test_size)))
        tr.extend(idx[:-n_val].tolist())
        va.extend(idx[-n_val:].tolist())
    if not va:
        va = tr
    return tr, va


def top_k_acc(proba, classes, y_true, k=3):
    order = np.argsort(-proba, axis=1)[:, :k]
    cls = np.asarray(classes)
    hit = 0
    for i, t in enumerate(y_true):
        if t in cls[order[i]]:
            hit += 1
    return hit / len(y_true)


def evaluate(category: str) -> dict:
    mpath = ROOT / "models" / f"bisindo_{category}.joblib"
    bundle = joblib.load(mpath)
    clf = bundle["clf"]
    seq_len = bundle.get("seq_len", 16)

    if category == "kata":
        X, y, ts, src = _collect_sequence(category, seq_len)
    else:
        X, y, ts, src = _collect_static(category)

    if X.shape[1] != bundle["feature_dim"]:
        return {
            "kategori": category,
            "error": f"dimensi fitur data ({X.shape[1]}) != model ({bundle['feature_dim']})",
        }

    tr, va = split_with_src(X, y, ts, src)
    y = np.asarray(y)
    src = np.asarray(src)
    Xtr, Xva = X[tr], X[va]
    ytr, yva = y[tr], y[va]

    ptr = clf.predict(Xtr)
    pva = clf.predict(Xva)
    train_acc = accuracy_score(ytr, ptr)
    val_acc = accuracy_score(yva, pva)
    macro_f1 = f1_score(yva, pva, average="macro", zero_division=0)
    weighted_f1 = f1_score(yva, pva, average="weighted", zero_division=0)

    proba = clf.predict_proba(Xva)
    top3 = top_k_acc(proba, clf.classes_, yva, 3)
    conf = float(np.mean(np.max(proba, axis=1)))

    labels = sorted(set(y.tolist()))
    p, r, f, s = precision_recall_fscore_support(
        yva, pva, labels=labels, zero_division=0
    )
    with (OUT / f"per_kelas_{category}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kelas", "presisi", "recall", "f1", "dukungan_val", "total_sampel"])
        total = Counter(y.tolist())
        for i, lab in enumerate(labels):
            w.writerow([lab, f"{p[i]:.3f}", f"{r[i]:.3f}", f"{f[i]:.3f}", int(s[i]), total[lab]])

    pairs = Counter()
    for t, q in zip(yva, pva):
        if t != q:
            pairs[(t, q)] += 1
    with (OUT / f"kesalahan_{category}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kelas_asli", "diprediksi", "jumlah"])
        for (t, q), n in pairs.most_common(25):
            w.writerow([t, q, n])

    src_va = src[va]
    with (OUT / f"sumber_{category}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sumber", "sampel_total", "sampel_val", "akurasi_val"])
        for s_name in sorted(set(src.tolist())):
            m = src_va == s_name
            acc = accuracy_score(yva[m], pva[m]) if m.sum() else 0.0
            w.writerow([s_name, int((src == s_name).sum()), int(m.sum()), f"{acc:.3f}"])

    return {
        "kategori": category,
        "sampel": int(X.shape[0]),
        "kelas": len(labels),
        "n_train": len(tr),
        "n_val": len(va),
        "dim_fitur": int(X.shape[1]),
        "seq_len": seq_len if category == "kata" else None,
        "train_acc": round(float(train_acc), 4),
        "val_acc": round(float(val_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "top3_acc": round(float(top3), 4),
        "confidence_rata": round(conf, 4),
        "n_gambar": int((src == "gambar").sum()),
        "n_video": int((src == "video").sum()),
        "model_mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(mpath.stat().st_mtime)),
    }


def main() -> int:
    hasil = []
    for cat in ["huruf", "angka", "kata"]:
        print(f"--- evaluasi {cat} ...", flush=True)
        try:
            hasil.append(evaluate(cat))
        except Exception as e:  # noqa: BLE001
            hasil.append({"kategori": cat, "error": repr(e)})

    # model pakar M-vs-N (opsional)
    mn = ROOT / "models" / "bisindo_huruf_mn.joblib"
    if mn.exists():
        try:
            b = joblib.load(mn)
            c = b["clf"]
            X, y, ts, src = _collect_static("huruf")
            y = np.asarray(y)
            src = np.asarray(src)
            m = np.isin(y, ["M", "N"])
            Xm, ym, tsm, srcm = X[m], y[m], np.asarray(ts)[m], src[m]
            tr, va = split_with_src(Xm, ym.tolist(), tsm.tolist(), srcm.tolist())
            pv = c.predict(Xm[va])
            hasil.append(
                {
                    "kategori": "pakar_M_vs_N",
                    "sampel": int(Xm.shape[0]),
                    "kelas": 2,
                    "n_train": len(tr),
                    "n_val": len(va),
                    "dim_fitur": int(Xm.shape[1]),
                    "seq_len": None,
                    "train_acc": round(float(accuracy_score(ym[tr], c.predict(Xm[tr]))), 4),
                    "val_acc": round(float(accuracy_score(ym[va], pv)), 4),
                    "macro_f1": round(float(f1_score(ym[va], pv, average="macro", zero_division=0)), 4),
                    "weighted_f1": round(float(f1_score(ym[va], pv, average="weighted", zero_division=0)), 4),
                    "top3_acc": None,
                    "confidence_rata": round(float(np.mean(np.max(c.predict_proba(Xm[va]), axis=1))), 4),
                    "n_gambar": int((srcm == "gambar").sum()),
                    "n_video": int((srcm == "video").sum()),
                    "model_mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(mn.stat().st_mtime)),
                }
            )
        except Exception as e:  # noqa: BLE001
            hasil.append({"kategori": "pakar_M_vs_N", "error": repr(e)})

    (OUT / "metrik_utama.json").write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    cols = [
        "kategori", "sampel", "kelas", "n_train", "n_val", "dim_fitur", "seq_len",
        "train_acc", "val_acc", "macro_f1", "weighted_f1", "top3_acc",
        "confidence_rata", "n_gambar", "n_video", "model_mtime",
    ]
    with (OUT / "metrik_utama.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for h in hasil:
            w.writerow(h)

    print()
    print("=== HASIL EVALUASI ULANG (dari model tersimpan) ===")
    for h in hasil:
        if "error" in h:
            print(f"{h['kategori']:14s} GAGAL: {h['error']}")
        else:
            print(
                f"{h['kategori']:14s} n={h['sampel']:6d} kelas={h['kelas']:3d} "
                f"val={h['val_acc']:.4f} macroF1={h['macro_f1']:.4f} "
                f"top3={h['top3_acc']} model={h['model_mtime']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


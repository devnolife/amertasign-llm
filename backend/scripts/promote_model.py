"""Promosikan model hasil bisindo-training ke registry produksi.

Bundle dari `bisindo-training/scripts/train.py` berisi
{clf, labels, feature_dim, category, seq_len?} sedangkan registry produksi
(`app/ml/registry.py`) memuat berkas `{mode}_{stage}.joblib` dan membaca
metadata {max_hands, mode, stage}. Skrip ini menyalin bundle sambil menambah
metadata tersebut, setelah memverifikasi dimensi fitur benar-benar cocok
dengan yang dihasilkan `app/ml/normalize.py`.

Verifikasi dimensi penting: normalisasi latih dan inferensi harus identik,
kalau tidak model akan memberi prediksi ngawur tanpa error apa pun.

Jalankan dari folder backend/:
    .venv/bin/python scripts/promote_model.py --dry-run
    .venv/bin/python scripts/promote_model.py
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.ml.normalize import FEATURES_PER_HAND  # noqa: E402

SOURCE_DIR = Path(__file__).resolve().parents[2] / "bisindo-training" / "models"

# (berkas sumber, mode, stage tujuan)
PROMOTIONS = [
    ("bisindo_huruf.joblib", "BISINDO", "abjad"),
    ("bisindo_angka.joblib", "BISINDO", "angka"),
    ("bisindo_kata.joblib", "BISINDO", "kata"),
    # Model 45 kelas (huruf+angka) — dipakai stage "auto" untuk memutuskan
    # kategori sebelum menyerahkan label ke model spesialis.
    ("bisindo_statis.joblib", "BISINDO", "statis"),
]

MAX_HANDS = 2  # BISINDO selalu dua tangan


def _expected_dim(bundle: dict) -> int:
    """Dimensi fitur yang diharapkan registry untuk bundle ini."""
    seq_len = bundle.get("seq_len")
    per_frame = FEATURES_PER_HAND * MAX_HANDS
    return per_frame * seq_len if seq_len else per_frame


def _verify(bundle: dict, source: Path) -> None:
    clf = bundle.get("clf")
    if clf is None or not hasattr(clf, "predict_proba"):
        raise SystemExit(f"{source.name}: bundle tanpa clf ber-predict_proba")

    labels = bundle.get("labels")
    if not labels:
        raise SystemExit(f"{source.name}: bundle tanpa labels")

    expected = _expected_dim(bundle)
    declared = bundle.get("feature_dim")
    actual = getattr(clf, "n_features_in_", None)

    # feature_dim pada bundle kata mencatat dimensi per frame (126), sedangkan
    # classifier menerima vektor datar seq_len * 126. Yang mengikat adalah
    # n_features_in_ milik classifier.
    if actual is not None and actual != expected:
        raise SystemExit(
            f"{source.name}: dimensi fitur tidak cocok — classifier "
            f"n_features_in_={actual}, registry akan mengirim {expected}. "
            "Normalisasi latih dan inferensi berbeda; promosi dibatalkan."
        )
    if declared is not None and declared not in (expected, FEATURES_PER_HAND * MAX_HANDS):
        raise SystemExit(f"{source.name}: feature_dim={declared} tidak dikenali")


def promote(dry_run: bool = False) -> int:
    target_dir = settings.models_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    promoted = 0

    for filename, mode, stage in PROMOTIONS:
        source = SOURCE_DIR / filename
        if not source.exists():
            print(f"[lewat] {filename} tidak ada di {SOURCE_DIR}")
            continue

        bundle = joblib.load(source)
        _verify(bundle, source)

        target = target_dir / f"{mode}_{stage}.joblib"
        labels = [str(label) for label in bundle["labels"]]
        new_bundle = {
            **bundle,
            "clf": bundle["clf"],
            "labels": labels,
            "max_hands": MAX_HANDS,
            "mode": mode,
            "stage": stage,
        }

        old_info = ""
        if target.exists():
            old = joblib.load(target)
            old_labels = [str(label) for label in old.get("labels", [])]
            hilang = sorted(set(old_labels) - set(labels))
            old_info = f" | lama {len(old_labels)} kelas"
            if hilang:
                old_info += f", HILANG {len(hilang)}: {', '.join(hilang)}"

        print(
            f"[{'rencana' if dry_run else 'promosi'}] {filename} -> {target.name} "
            f"| {len(labels)} kelas | dim {_expected_dim(bundle)}"
            f"{' | seq_len ' + str(bundle['seq_len']) if bundle.get('seq_len') else ''}"
            f"{old_info}"
        )

        if dry_run:
            continue

        if target.exists():
            backup = target.with_suffix(f".joblib.bak-{stamp}")
            shutil.copy2(target, backup)
            print(f"          cadangan: {backup.name}")

        joblib.dump(new_bundle, target)
        promoted += 1

    return promoted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="tampilkan rencana tanpa menulis berkas"
    )
    args = parser.parse_args()
    count = promote(dry_run=args.dry_run)
    if not args.dry_run:
        print(f"\nSelesai: {count} model dipromosikan ke {settings.models_dir}")


if __name__ == "__main__":
    main()

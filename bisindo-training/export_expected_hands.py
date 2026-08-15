"""Hitung jumlah tangan mayoritas per label dari data landmark training.

Dipakai untuk membangun aturan hint "gestur ini biasanya pakai N tangan"
tanpa mengubah model. Output: JSON {stage: {label: n_hands}}.
"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(sys.argv[1]).expanduser()
OUT = Path(sys.argv[2]).expanduser()
MIN_FRAC = 0.85

# nama kategori di data training -> nama stage di backend
CATEGORY_TO_STAGE = {"huruf": "abjad", "angka": "angka"}

result = {}
for category, stage in CATEGORY_TO_STAGE.items():
    root = BASE / "data" / "landmarks" / category
    manifest = root / "manifest.jsonl"
    if not manifest.exists():
        print(f"SKIP {category}: {manifest} tidak ada")
        continue
    counts = {}
    for line in manifest.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        arr = np.load(root / rec["path"])
        if arr.ndim != 1:
            continue
        pts = arr.reshape(2, 21, 3)
        n_hands = int((~(pts == 0).all(axis=(1, 2))).sum())
        counts.setdefault(rec["label"], {}).setdefault(n_hands, 0)
        counts[rec["label"]][n_hands] += 1
    stage_map = {}
    for label, dist in counts.items():
        total = sum(dist.values())
        n_majority, c_majority = max(dist.items(), key=lambda kv: kv[1])
        if total > 0 and (c_majority / total) >= MIN_FRAC and n_majority > 0:
            stage_map[str(label)] = int(n_majority)
    result[stage] = dict(sorted(stage_map.items()))
    print(f"{category} -> stage {stage}: {len(stage_map)}/{len(counts)} label konsisten >= {MIN_FRAC}")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
print("tulis", OUT)
for stage, m in result.items():
    print(stage, m)

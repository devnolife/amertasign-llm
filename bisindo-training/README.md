# bisindo-training (kontribusi @muhasadhabib)

Pipeline & model BISINDO terpisah, dilatih dari dataset pribadi (~12GB):

- **Huruf**: diambil dari **Gambar** (`Gambar/Huruf`, termasuk file `.HEIC`), ditambah
  frame statis dari **Video** (`Video/Huruf`, 10 frame/video) sebagai sampel tambahan.
- **Angka**: diambil dari **Gambar** (`Gambar/Angka`).
- **Kata**: diambil dari **Video** (`Video/Kata`), diproses sebagai urutan (sequence)
  landmark tangan (bukan frame statis) karena gestur dinamis.

Tidak ada kelas maupun file yang di-skip; file yang gagal dideteksi tangannya oleh
MediaPipe tetap dicatat di log kegagalan namun tetap dihitung dalam laporan akhir.

## Hasil

| Kategori | Sumber | Kelas | Sampel | Train acc | Val acc |
|---|---|---|---|---|---|
| Huruf | Gambar + Video (frame statis) | 26 (A-Z) | 11.256 | 0.986 | 0.908 |
| Angka | Gambar | 19 | 797 | 1.000 | 1.000 |
| Kata  | Video (sequence) | 64 kata | 3.612 | 1.000 | 0.707 |

> Update huruf: val acc sebelumnya (0.750) bias karena `_temporal_split` hanya
> mengelompokkan per label, sehingga val set didominasi frame video (di-ingest
> belakangan, `created_at` lebih baru) yang polanya beda dari mayoritas data
> training (gambar). Diperbaiki dengan stratifikasi split per (label, sumber)
> di `scripts/train.py`, sehingga val set kini representatif dari kedua sumber.
> Angka & Kata belum diubah -- masih memakai split lama, menunggu retraining
> berikutnya.

Model tersimpan di `models/bisindo_{huruf,angka,kata}.joblib` (bundle joblib berisi
`clf` (sklearn Pipeline: StandardScaler + MLPClassifier), daftar `labels`,
`feature_dim`, dan `seq_len` untuk kategori kata).

## Menjalankan ulang

```bash
pip install -r requirements.txt
python scripts/ingest_images.py --input-dir <dataset>/Gambar/Huruf --category huruf
python scripts/ingest_images.py --input-dir <dataset>/Gambar/Angka --category angka
python scripts/ingest_videos.py --input-dir <dataset>/Video/Kata --category kata
python scripts/ingest_video_frames.py --input-dir <dataset>/Video/Huruf --category huruf
python scripts/train.py --category huruf
python scripts/train.py --category angka
python scripts/train.py --category kata --seq-len 16
```

`models_mp/hand_landmarker.task` (MediaPipe HandLandmarker) diperlukan di root
proyek ini — unduh via `scripts/fetch-assets.sh` yang sudah ada di repo utama, atau
dari MediaPipe model zoo.

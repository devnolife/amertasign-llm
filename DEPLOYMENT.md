# Deployment — amertasign-llm

Dua layanan: **backend** (FastAPI, port 8000) dan **frontend** (Next.js, port 3030).

> Frontend berada di repo terpisah
> [devnolife/amertasign-nextjs](https://github.com/devnolife/amertasign-nextjs).
> Clone bersebelahan dengan repo ini (`../web`) sebelum deploy;
> override lokasinya lewat env `FRONTEND_DIR` (skrip) atau `FRONTEND_CONTEXT`
> (docker compose).

## Profil deploy (`AMERTASIGN_ROLE`)

Backend yang sama bisa dijalankan dengan tiga peran berbeda:

| Peran | Router aktif | Dipakai di |
|---|---|---|
| `all` (bawaan) | semua | pengembangan lokal, satu mesin |
| `ai-core` | `/recognize`, `/train`, `/compose`, `/datasets`, `/ws`, `/internal` | server AI (punya GPU, model & dataset) |
| `mobile` | `/api/v1/*` + `/api/v1/media` | VPS gateway (backend aplikasi Expo) |

Pada peran `mobile`, pengenalan isyarat **tidak** dijalankan lokal: berkas
diteruskan ke ai-core lewat `POST /internal/recognize-media`. Karena itu profil
ini cukup memasang `backend/requirements-mobile.txt` (tanpa MediaPipe, OpenCV,
scikit-learn — venv ~83 MB, bukan ~1,5 GB).

```bash
# VPS gateway (backend mobile)
AMERTASIGN_ROLE=mobile
AMERTASIGN_AI_CORE_URL=http://127.0.0.1:8000   # tunnel SSH ke server AI
AMERTASIGN_AI_CORE_TOKEN=<opsional, disamakan di kedua sisi>

# Server AI
AMERTASIGN_ROLE=ai-core
```

> `/internal/*` **tidak boleh** diekspos lewat nginx publik — endpoint ini hanya
> untuk backend mobile melalui jaringan privat/tunnel.

### Susunan produksi saat ini

```
Klien (Expo / web)
      │  https://amertasign.lab-if.tech
      ▼
VPS gateway ── nginx ─┬─ /api/v1/*  ──▶ 127.0.0.1:8020  backend mobile (ROLE=mobile)
                      │                      └── meneruskan berkas ke ai-core
                      ├─ /recognize, /train, /compose, /datasets, /ws
                      │                 ──▶ 127.0.0.1:8000 ──(autossh)──▶ server AI :8010
                      └─ /            ──▶ 127.0.0.1:3002  frontend Next.js

Server AI (ROLE=ai-core, systemd user unit amertasign-backend)
  model BISINDO/SIBI + dataset + MediaPipe
```

Restart backend di server AI: `./scripts/ai-server.sh` (me-restart systemd unit,
bukan menjalankan uvicorn lepas — hindari dua instance berebut port).

## Opsi 1 — Docker Compose (disarankan)

```bash
docker compose up --build
```

- Frontend: http://localhost:3030
- Backend:  http://localhost:8000 (docs: `/docs`)

Data rekaman & model tersimpan di volume `amerta-data` dan `amerta-models`
sehingga bertahan antar restart.

> **Penting (HTTPS & kamera):** browser hanya mengizinkan akses webcam pada
> `localhost` atau origin **HTTPS**. Untuk deploy ke domain, sajikan frontend via
> HTTPS (mis. di belakang reverse proxy seperti Caddy/Nginx/Cloudflare).

### Mengarahkan ke domain lain
URL backend di-bake ke bundle browser saat build. Override lewat build args:
```bash
docker compose build \
  --build-arg NEXT_PUBLIC_API_URL=https://api.contoh.id \
  --build-arg NEXT_PUBLIC_WS_URL=wss://api.contoh.id
```
Dan set `AMERTASIGN_CORS_ORIGINS='["https://contoh.id"]'` pada service backend.

## Opsi 2 — Manual (tanpa Docker)

```bash
# Backend
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Frontend (terminal lain)
cd ../web
pnpm install && pnpm build
NEXT_PUBLIC_API_URL=http://localhost:8000 \
NEXT_PUBLIC_WS_URL=ws://localhost:8000 \
pnpm start -- --port 3030
```

## Konfigurasi LLM (tahap kalimat)

Default memakai `stub` (heuristik lokal, tanpa API). Untuk LLM nyata, set pada
service backend (lihat `backend/.env.example`):

```
AMERTASIGN_LLM_PROVIDER=openai-compatible
AMERTASIGN_LLM_BASE_URL=https://api.openai.com/v1   # atau endpoint lokal (vLLM/Ollama)
AMERTASIGN_LLM_API_KEY=sk-...
AMERTASIGN_LLM_MODEL=gpt-4o-mini
```

## Model

Image dibangun tanpa model terlatih. Latih model lewat UI `/collect` (tombol
"Latih model") atau CLI:

```bash
python scripts/train.py --mode SIBI                 # abjad
python scripts/train.py --mode BISINDO --stage kata # kata
```

Model `*.joblib` tersimpan di volume `amerta-models` dan dimuat otomatis.

### Konvensi nama & promosi model

Registry memuat `backend/models/{MODE}_{stage}.joblib` dengan
stage `abjad | angka | kata | kalimat`. Model hasil `bisindo-training/`
memakai nama lain (`bisindo_{huruf,angka,kata}.joblib`) dan tanpa metadata
`max_hands/mode/stage`, jadi promosikan lewat:

```bash
cd backend
.venv/bin/python scripts/promote_model.py --dry-run   # lihat rencana + kelas hilang
.venv/bin/python scripts/promote_model.py             # salin + tambah metadata
```

Skrip menolak menimpa bila dimensi fitur tidak cocok dengan
`app/ml/normalize.py`, dan mencadangkan model lama sebagai `*.joblib.bak-<stamp>`.

## Media kamus mobile (peraga BISINDO)

Video peraga per avatar bersumber dari dataset `data/kamus/` (tracked di git)
dan disajikan dari `data/public/sign_media/` (tidak di-git). Setelah
`data/kamus/` berubah, jalankan di server berperan `mobile`/`all` dari root
repositori:

```bash
backend/.venv/bin/python scripts/import_kamus_sign_media.py        # salin + slug
cd backend && .venv/bin/python scripts/normalize_sign_media.py --jobs 4 && cd ..
backend/.venv/bin/python scripts/import_kamus_sign_media.py --thumbs  # thumbnail + sync DB
```

Butuh `ffmpeg`/`ffprobe` di PATH. Proses idempoten: video yang sudah pernah
diimpor/dinormalisasi dilewati; tabel `dictionary_entries` + `sign_media`
tersinkron otomatis di akhir (juga saat startup backend).

## Tes

```bash
cd backend && pytest          # tes pipeline & API
cd ../web && pnpm lint && pnpm build
```

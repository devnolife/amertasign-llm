"""Konfigurasi aplikasi backend amertasign-llm."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# Root project (amertasign-llm/) = dua level di atas file ini (app/ -> backend/ -> root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "backend" / "models"


class Settings(BaseSettings):
    """Pengaturan yang dapat dioverride lewat environment / file .env."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="AMERTASIGN_", extra="ignore")

    app_name: str = "amertasign-llm backend"
    debug: bool = True

    # CORS: origin frontend (Next.js dev default 3030)
    cors_origins: list[str] = ["http://localhost:3030", "http://127.0.0.1:3030"]
    # Regex origin tambahan (mis. URL tunnel publik). Kosong = nonaktif.
    # Default mengizinkan domain quick-tunnel Cloudflare & VS Code Dev Tunnels.
    cors_origin_regex: str = r"https://.*\.(trycloudflare\.com|devtunnels\.ms)"

    # Lokasi penyimpanan
    data_dir: Path = DATA_DIR
    models_dir: Path = MODELS_DIR

    # Ambang batas confidence minimum agar prediksi ditampilkan
    min_confidence: float = 0.6
    # Ambang khusus stage kata. Diagnosis E4 (21 Agu): pada 11 kata "tidak
    # terdeteksi", model benar dgn PD 0.99 di landmark dataset dan lolos uji
    # ketahanan — gejala live cocok dgn prediksi BENAR yang PD-nya jatuh di
    # 0.45-0.6 lalu disembunyikan ambang 0.6. Kata punya 63 kelas (vs 26
    # huruf) sehingga PD wajar lebih rendah; spesialis & swap-TTA juga
    # meratakan distribusi. Tetap di atas tebakan acak (1/63 = 0.016).
    min_confidence_kata: float = 0.45

    # Perekam payload kata utk diagnosis live-vs-dataset (E4). Bila aktif,
    # setiap panggilan /recognize_sequence stage kata disimpan ke
    # data/live_payloads/ (JSON: frames mentah + hasil + PD). Dimatikan
    # default supaya produksi tidak menulis berkas.
    record_kata_payloads: bool = False

    # Mirror-TTA stage huruf/angka. Diagnosis 26 Agu: video yang tercermin
    # (kamera depan HP kerap menyimpan berkas ter-mirror, dan pengguna kidal
    # menghasilkan bentuk cermin dari peraga dataset) menjatuhkan akurasi
    # huruf 0.846 -> 0.462 dengan PD tetap 0.87-1.00 (salah dengan yakin).
    # Stage kata sudah kebal lewat Swap-TTA; huruf/angka belum. Bila aktif,
    # proba dihitung dua kali (apa adanya + cermin) dan varian dengan PD
    # top-1 tertinggi yang dipakai. Biaya: satu predict_proba MLP tambahan.
    mirror_tta_statis: bool = True

    # Penghalus majority-vote milik aplikasi web (SignRecognizer.tsx
    # SMOOTH_WINDOW=5) yang dipindahkan ke jalur video. TERUKUR 26 Agu pada
    # bench cermin (n=1/label, server uji): huruf asli 0.808/0.808 sama,
    # huruf CERMIN 0.885 (tanpa) -> 0.808 (dengan) — jalur video sudah punya
    # penstabil run + penindasan huruf hantu, smoothing dobel hanya menunda
    # transisi antar huruf. Default MATI; saklar dipertahankan untuk eksperimen.
    # CATATAN: saklar ini hanya menyentuh jalur FALLBACK (rekaman singkat) —
    # jalur utama kini pembaca_web_statis di bawah.
    web_smoothing_statis: bool = False

    # Pembaca web UTUH untuk stage huruf/angka pada VIDEO (26 Agu sore).
    # Meniru persis apa yang DILIHAT pengguna web: label per-frame di bawah
    # ambang dikosongkan (perilaku /recognize live yang me-reset jendela),
    # majority-vote 5, lalu hanya label TAMPIL yang bertahan >= 1,1 dtk yang
    # dirangkai jadi teks. Bukti simulasi-live pada dataset (26 Agu): angka
    # 28/28, huruf 23/26 — dan keluhan "2 huruf terbaca padahal 1 yang
    # diperagakan" (huruf hantu transisi) mati oleh syarat stabil 1,1 dtk.
    # Rekaman terlalu singkat jatuh ke pembaca run 330 ms lama, bukan ke
    # frame tunggal, supaya Mirror-TTA tetap bekerja.
    pembaca_web_statis: bool = True

    # Konfigurasi LLM (dipakai pada tahap kalimat / Fase 5) — pluggable
    llm_provider: str = "stub"  # stub | openai-compatible
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""

    # API mobile (/api/v1): database & JWT
    mobile_db_url: str = f"sqlite:///{DATA_DIR / 'mobile.db'}"
    # WAJIB dioverride di produksi via AMERTASIGN_JWT_SECRET (min. 32 karakter)
    jwt_secret: str = "dev-only-insecure-secret-ganti-di-produksi!!"
    access_token_minutes: int = 15
    refresh_token_days: int = 30

    # Google OAuth Web flow untuk aplikasi Expo. Kosong = endpoint mengembalikan
    # GOOGLE_NOT_CONFIGURED dengan pesan yang jelas.
    google_client_ids: str = ""  # beberapa ID dipisahkan koma
    google_client_secret: str = ""
    public_base_url: str = ""

    # SMTP untuk email OTP reset password. Kosong = email tidak terkirim,
    # endpoint tetap membalas sukses generik (anti user-enumeration) dan server
    # mencatat peringatan TANPA menulis OTP ke log.
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from: str = "AmertaSign <no-reply@amertasign.lab-if.tech>"
    smtp_starttls: bool = True

    # Kebijakan reset password (bagian 1 kontrak mobile)
    password_reset_otp_minutes: int = 10
    password_reset_token_minutes: int = 15
    password_reset_max_attempts: int = 5

    # Profil deploy. "all" = satu proses berisi semua router (perilaku lama),
    # "ai-core" = hanya AI (recognize/train/compose) di server AI, "mobile" =
    # hanya API mobile di VPS dengan AI diteruskan ke ai-core.
    role: Literal["all", "ai-core", "mobile"] = "all"
    # Dipakai profil "mobile": alamat internal ai-core (mis. lewat tunnel SSH).
    ai_core_url: str = ""
    ai_core_token: str = ""
    ai_core_timeout: float = 120.0

    # Aset HandLandmarker (~7,8 MB) dipakai backend untuk mengekstrak landmark
    # dari gambar/video unggahan. Kosong = cari otomatis di lokasi bawaan.
    hand_model_path: str = ""

    auto_sync_sign_media: bool = True
    # Durasi tahan (ms) yang disarankan untuk unit bergambar (ejaan huruf).
    sign_image_duration_ms: int = 1600
    # Avatar peraga default bila klien tidak meminta / data belum tersedia.
    sign_default_avatar: str = "male"


settings = Settings()
settings.models_dir.mkdir(parents=True, exist_ok=True)

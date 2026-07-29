"""Tes API mobile: auth, riwayat, kamus, favorit, profil.

Memakai SQLite in-file sementara agar tidak mengganggu data nyata.
"""
from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AMERTASIGN_MOBILE_DB_URL", f"sqlite:///{tmp_path / 'mobile.db'}")
    monkeypatch.setenv("AMERTASIGN_JWT_SECRET", "test-secret-panjang-minimal-32-karakter!!")
    monkeypatch.setenv("AMERTASIGN_AUTO_SYNC_SIGN_MEDIA", "false")
    # Isolasi folder media & netralkan kredensial Google dari .env produksi.
    monkeypatch.setenv("AMERTASIGN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AMERTASIGN_GOOGLE_CLIENT_IDS", "")
    monkeypatch.setenv("AMERTASIGN_GOOGLE_CLIENT_SECRET", "")

    # Import semua modul dulu, lalu reload berurutan agar Base & settings segar.
    import app.config as config
    import app.mobile.db as db
    import app.mobile.models as models
    import app.mobile.security as security
    import app.mobile.deps as deps
    import app.mobile.serializers as serializers
    import app.mobile.sign_media as sign_media

    importlib.reload(config)
    importlib.reload(db)
    importlib.reload(models)
    importlib.reload(security)
    importlib.reload(deps)
    importlib.reload(serializers)
    importlib.reload(sign_media)
    import app.routers.mobile_auth as auth_router
    import app.routers.mobile_history as history_router
    import app.routers.mobile_dictionary as dictionary_router
    import app.routers.mobile_translation as translation_router
    import app.routers.mobile_users as users_router

    importlib.reload(auth_router)
    importlib.reload(history_router)
    importlib.reload(dictionary_router)
    importlib.reload(translation_router)
    importlib.reload(users_router)
    import app.main as main

    importlib.reload(main)
    return TestClient(main.app)


def register(client: TestClient, username: str = "budi.s", password: str = "rahasia1") -> dict:
    res = client.post("/api/v1/auth/register", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["data"]


def auth_headers(data: dict) -> dict:
    return {"Authorization": f"Bearer {data['accessToken']}"}


def test_register_login_me(client: TestClient) -> None:
    data = register(client)
    assert data["user"]["username"] == "budi.s"
    assert data["user"]["preferredSignLanguage"] == "bisindo"
    assert data["accessToken"] and data["refreshToken"]

    # Username duplikat
    res = client.post("/api/v1/auth/register", json={"username": "budi.s", "password": "rahasia1"})
    assert res.status_code == 409
    assert res.json()["error"]["code"] == "USERNAME_TAKEN"

    # Username tidak valid
    res = client.post("/api/v1/auth/register", json={"username": "AB", "password": "rahasia1"})
    assert res.status_code == 400

    # Login salah
    res = client.post("/api/v1/auth/login", json={"username": "budi.s", "password": "salah!"})
    assert res.status_code == 401
    assert res.json()["error"]["code"] == "INVALID_CREDENTIALS"

    # Login benar + me
    res = client.post("/api/v1/auth/login", json={"username": "budi.s", "password": "rahasia1"})
    assert res.status_code == 200
    res = client.get("/api/v1/auth/me", headers=auth_headers(res.json()["data"]))
    assert res.status_code == 200
    assert res.json()["data"]["user"]["username"] == "budi.s"


def test_refresh_and_logout(client: TestClient) -> None:
    data = register(client)

    res = client.post("/api/v1/auth/refresh", json={"refreshToken": data["refreshToken"]})
    assert res.status_code == 200
    assert res.json()["data"]["accessToken"]

    res = client.post("/api/v1/auth/logout", headers=auth_headers(data))
    assert res.status_code == 200

    # Refresh token sudah direvoke
    res = client.post("/api/v1/auth/refresh", json={"refreshToken": data["refreshToken"]})
    assert res.status_code == 401


def test_history_crud_and_scoping(client: TestClient) -> None:
    a = register(client, "user.a")
    b = register(client, "user.b")

    # Tanpa token → 401
    assert client.get("/api/v1/history").status_code == 401

    for i in range(3):
        res = client.post(
            "/api/v1/history",
            json={"kind": "isyarat-ke-teks", "text": f"halo {i}", "signLanguageType": "bisindo"},
            headers=auth_headers(a),
        )
        assert res.status_code == 200

    res = client.get("/api/v1/history?limit=2", headers=auth_headers(a))
    body = res.json()["data"]
    assert len(body["items"]) == 2
    assert body["nextCursor"]

    # Halaman berikutnya
    res = client.get(f"/api/v1/history?limit=2&cursor={body['nextCursor']}", headers=auth_headers(a))
    assert len(res.json()["data"]["items"]) == 1

    # User B tidak melihat riwayat A dan tidak bisa menghapusnya
    res = client.get("/api/v1/history", headers=auth_headers(b))
    assert res.json()["data"]["items"] == []
    item_id = body["items"][0]["id"]
    assert client.delete(f"/api/v1/history/{item_id}", headers=auth_headers(b)).status_code == 404

    # A hapus satu lalu semua
    assert client.delete(f"/api/v1/history/{item_id}", headers=auth_headers(a)).status_code == 200
    assert client.delete("/api/v1/history", headers=auth_headers(a)).status_code == 200
    res = client.get("/api/v1/history", headers=auth_headers(a))
    assert res.json()["data"]["items"] == []


def test_dictionary_and_favorites(client: TestClient) -> None:
    data = register(client)

    # Isi kamus langsung lewat DB
    import app.mobile.db as db
    from app.mobile.models import DictionaryEntry

    with db.SessionLocal() as session:
        for word in ["Apel", "Ayam", "Buku"]:
            session.add(
                DictionaryEntry(
                    word=word,
                    category="kata_umum",
                    type="bisindo",
                    description=f"Isyarat {word}",
                    image_url=f"/img/{word}.png",
                    video_url=f"/vid/{word}.mp4",
                )
            )
        session.commit()

    res = client.get("/api/v1/dictionary?type=bisindo&search=a")
    items = res.json()["data"]["items"]
    assert {i["word"] for i in items} == {"Apel", "Ayam"}

    res = client.get("/api/v1/dictionary/daily")
    assert res.status_code == 200

    entry_id = items[0]["id"]
    res = client.get(f"/api/v1/dictionary/{entry_id}")
    assert res.status_code == 200
    assert res.json()["data"]["entry"]["id"] == entry_id

    # Favorit
    assert client.put(f"/api/v1/favorites/{entry_id}", headers=auth_headers(data)).status_code == 200
    res = client.get("/api/v1/favorites", headers=auth_headers(data))
    assert res.json()["data"]["ids"] == [entry_id]
    assert client.delete(f"/api/v1/favorites/{entry_id}", headers=auth_headers(data)).status_code == 200
    res = client.get("/api/v1/favorites", headers=auth_headers(data))
    assert res.json()["data"]["ids"] == []


def test_profile_update_and_password(client: TestClient) -> None:
    data = register(client)

    res = client.patch(
        "/api/v1/users/me",
        json={"name": "Budi Santoso", "preferredSignLanguage": "sibi"},
        headers=auth_headers(data),
    )
    user = res.json()["data"]["user"]
    assert user["name"] == "Budi Santoso"
    assert user["preferredSignLanguage"] == "sibi"

    # Ganti password: salah dulu, lalu benar
    res = client.patch(
        "/api/v1/users/me/password",
        json={"currentPassword": "salah!", "newPassword": "barubaru"},
        headers=auth_headers(data),
    )
    assert res.status_code == 401
    res = client.patch(
        "/api/v1/users/me/password",
        json={"currentPassword": "rahasia1", "newPassword": "barubaru"},
        headers=auth_headers(data),
    )
    assert res.status_code == 200

    res = client.post("/api/v1/auth/login", json={"username": "budi.s", "password": "barubaru"})
    assert res.status_code == 200


def test_email_profile_and_forgot_password(client: TestClient) -> None:
    res = client.post(
        "/api/v1/auth/register",
        json={"username": "sari", "password": "rahasia1", "email": "sari@example.com"},
    )
    assert res.status_code == 200
    data = res.json()["data"]
    assert data["user"]["email"] == "sari@example.com"
    assert data["user"]["hasPassword"] is True

    res = client.patch(
        "/api/v1/users/me",
        json={"username": "sari.baru", "email": "baru@example.com"},
        headers=auth_headers(data),
    )
    assert res.status_code == 200
    assert res.json()["data"]["user"]["username"] == "sari.baru"

    res = client.post(
        "/api/v1/auth/forgot-password",
        json={
            "username": "sari.baru",
            "email": "baru@example.com",
            "newPassword": "passwordbaru",
        },
    )
    assert res.status_code == 200
    assert client.post(
        "/api/v1/auth/login",
        json={"username": "sari.baru", "password": "passwordbaru"},
    ).status_code == 200

    # Konfigurasi OAuth sengaja kosong pada test.
    res = client.get("/api/v1/auth/google/start?returnUrl=amertasign%3A%2F%2Fgoogle-auth")
    assert res.status_code == 503
    assert res.json()["error"]["code"] == "GOOGLE_NOT_CONFIGURED"


def _seed_translate_entries(with_video_media: bool = True) -> None:
    """Isi kamus untuk tes translate; opsional dengan baris sign_media male."""
    import app.mobile.db as db
    from app.mobile.models import DictionaryEntry, SignMedia

    with db.SessionLocal() as session:
        session.add_all(
            [
                DictionaryEntry(
                    id="word-makan",
                    word="Makan",
                    category="kata_umum",
                    type="bisindo",
                    description="Gerakan makan",
                    image_url="/api/v1/media/bisindo/kata/makan.jpg",
                    video_url="/api/v1/media/bisindo/kata/makan.mp4",
                ),
                *[
                    DictionaryEntry(
                        id=f"letter-{letter.lower()}",
                        word=letter,
                        category="alfabet",
                        type="bisindo",
                        description=f"Peragaan bentuk tangan BISINDO untuk huruf {letter}.",
                        image_url=f"/api/v1/media/bisindo/alfabet/{letter.lower()}.jpg",
                        video_url="",
                    )
                    for letter in "ABC"
                ],
            ]
        )
        if with_video_media:
            session.add_all(
                [
                    SignMedia(
                        id="word-makan:male:video",
                        entry_id="word-makan",
                        avatar="male",
                        media_type="video",
                        url="/api/v1/media/bisindo/kata/makan.mp4?v=abc123",
                        duration_ms=2400,
                        width=960,
                        height=720,
                        version="abc123",
                        src_fingerprint="1:1",
                    ),
                    SignMedia(
                        id="word-makan:male:image",
                        entry_id="word-makan",
                        avatar="male",
                        media_type="image",
                        url="/api/v1/media/bisindo/kata/makan.jpg?v=def456",
                        duration_ms=1600,
                        version="def456",
                        src_fingerprint="1:2",
                    ),
                ]
            )
        session.commit()


def test_text_to_sign_exact_and_spelling(client: TestClient) -> None:
    _seed_translate_entries()

    res = client.post(
        "/api/v1/translate/text-to-sign",
        json={"text": "Makan cab", "signLanguageType": "bisindo"},
    )
    assert res.status_code == 200, res.text
    result = res.json()["data"]
    assert [unit["word"] for unit in result["units"]] == ["Makan", "C", "A", "B"]
    assert result["units"][0]["mediaType"] == "video"
    assert result["units"][1]["matchType"] == "spelling"
    assert result["units"][0]["videoUrl"].startswith("http://testserver/api/v1/media/")

    # Kontrak baru: avatar di level data & unit.
    assert result["avatar"] == "male"
    assert result["avatarRequested"] == "male"
    assert result["avatarFallback"] is False
    assert all(unit["avatar"] == "male" for unit in result["units"])

    # Kontrak baru: durationMs (video = durasi asli, image = durasi saran).
    assert result["units"][0]["durationMs"] == 2400
    assert all(unit["durationMs"] == 1600 for unit in result["units"][1:])

    # Deskripsi ringkas untuk caption 2 baris.
    assert result["units"][1]["description"] == "Huruf C"
    assert "BISINDO" not in result["units"][1]["description"]
    assert len(result["units"][0]["description"]) <= 61


def test_text_to_sign_avatar_fallback_and_extra_fields(client: TestClient) -> None:
    _seed_translate_entries()

    # Field asing + avatar female (medianya belum ada) → tetap 200, fallback male.
    res = client.post(
        "/api/v1/translate/text-to-sign",
        json={
            "text": "makan",
            "signLanguageType": "bisindo",
            "avatar": "female",
            "speed": 1.5,
            "clientVersion": "9.9.9",
        },
    )
    assert res.status_code == 200, res.text
    result = res.json()["data"]
    assert result["avatar"] == "male"
    assert result["avatarRequested"] == "female"
    assert result["avatarFallback"] is True
    assert result["units"][0]["avatar"] == "male"
    assert result["units"][0]["durationMs"] == 2400

    # avatar male eksplisit → tanpa fallback.
    res = client.post(
        "/api/v1/translate/text-to-sign",
        json={"text": "makan", "signLanguageType": "bisindo", "avatar": "male"},
    )
    assert res.status_code == 200
    assert res.json()["data"]["avatarFallback"] is False

    # Nilai avatar tak dikenal diperlakukan seperti default (bukan 422).
    res = client.post(
        "/api/v1/translate/text-to-sign",
        json={"text": "makan", "signLanguageType": "bisindo", "avatar": "robot"},
    )
    assert res.status_code == 200
    assert res.json()["data"]["avatarRequested"] == "male"


def test_text_to_sign_female_media_used_when_available(client: TestClient) -> None:
    _seed_translate_entries()
    import app.mobile.db as db
    from app.mobile.models import SignMedia

    with db.SessionLocal() as session:
        session.add(
            SignMedia(
                id="word-makan:female:video",
                entry_id="word-makan",
                avatar="female",
                media_type="video",
                url="/api/v1/media/bisindo/female/kata/makan.mp4?v=fff999",
                duration_ms=2100,
                version="fff999",
                src_fingerprint="1:3",
            )
        )
        session.commit()

    res = client.post(
        "/api/v1/translate/text-to-sign",
        json={"text": "makan", "signLanguageType": "bisindo", "avatar": "female"},
    )
    assert res.status_code == 200, res.text
    result = res.json()["data"]
    assert result["avatar"] == "female"
    assert result["avatarFallback"] is False
    unit = result["units"][0]
    assert unit["avatar"] == "female"
    assert unit["durationMs"] == 2100
    assert "/female/" in unit["videoUrl"]

    # Kata yang belum punya media female tetap dieja dengan fallback male per unit.
    res = client.post(
        "/api/v1/translate/text-to-sign",
        json={"text": "makan ab", "signLanguageType": "bisindo", "avatar": "female"},
    )
    result = res.json()["data"]
    assert result["avatar"] == "female"
    assert result["avatarFallback"] is True
    assert result["units"][0]["avatar"] == "female"
    assert all(unit["avatar"] == "male" for unit in result["units"][1:])


def test_translate_avatars_endpoint(client: TestClient) -> None:
    _seed_translate_entries()

    res = client.get("/api/v1/translate/avatars")
    assert res.status_code == 200, res.text
    data = res.json()["data"]
    assert data["default"] == "male"
    avatars = {item["id"]: item for item in data["avatars"]}
    assert set(avatars) == {"male", "female"}
    assert avatars["male"]["label"] == "Laki-laki"
    assert avatars["male"]["available"] is True
    assert avatars["male"]["coverage"] == 1.0
    assert avatars["female"]["label"] == "Perempuan"
    assert avatars["female"]["available"] is False
    assert avatars["female"]["coverage"] == 0.0

    # Setelah satu media female tersedia, coverage naik dan menjadi available.
    import app.mobile.db as db
    from app.mobile.models import SignMedia

    with db.SessionLocal() as session:
        session.add(
            SignMedia(
                id="word-makan:female:video",
                entry_id="word-makan",
                avatar="female",
                media_type="video",
                url="/api/v1/media/bisindo/female/kata/makan.mp4?v=fff999",
                duration_ms=2100,
                version="fff999",
                src_fingerprint="1:3",
            )
        )
        session.commit()

    data = client.get("/api/v1/translate/avatars").json()["data"]
    avatars = {item["id"]: item for item in data["avatars"]}
    assert avatars["female"]["available"] is True
    assert avatars["female"]["coverage"] == 0.25


def test_sign_media_sync_populates_durations_and_versions(client: TestClient) -> None:
    import app.mobile.db as db
    import app.mobile.sign_media as sign_media
    from app.mobile.models import DictionaryEntry, SignMedia

    root = sign_media.media_root()
    (root / "alfabet").mkdir(parents=True, exist_ok=True)
    (root / "alfabet" / "a.jpg").write_bytes(b"jpg-male-a")
    (root / "female" / "alfabet").mkdir(parents=True, exist_ok=True)
    (root / "female" / "alfabet" / "a.jpg").write_bytes(b"jpg-female-a")

    changed = sign_media.sync_sign_media_dictionary()
    assert changed >= 1

    with db.SessionLocal() as session:
        entry = session.query(DictionaryEntry).filter_by(word="A").one()
        assert "?v=" in entry.image_url
        rows = {
            (row.avatar, row.media_type): row
            for row in session.query(SignMedia).filter_by(entry_id=entry.id).all()
        }
        assert ("male", "image") in rows
        assert ("female", "image") in rows
        assert rows[("male", "image")].duration_ms == 1600
        assert rows[("female", "image")].duration_ms == 1600
        assert "?v=" in rows[("female", "image")].url
        assert "/female/" in rows[("female", "image")].url

    # Sync idempoten: menjalankan ulang tidak menggandakan baris.
    sign_media.sync_sign_media_dictionary()
    with db.SessionLocal() as session:
        assert session.query(SignMedia).count() == 2

    res = client.post(
        "/api/v1/translate/text-to-sign",
        json={"text": "a", "signLanguageType": "bisindo", "avatar": "female"},
    )
    assert res.status_code == 200, res.text
    result = res.json()["data"]
    assert result["avatar"] == "female"
    assert result["avatarFallback"] is False
    assert result["units"][0]["durationMs"] == 1600


def test_media_static_cache_control_and_range(client: TestClient) -> None:
    import app.mobile.sign_media as sign_media

    folder = sign_media.media_root() / "kata"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "demo.mp4").write_bytes(b"x" * 4096)

    url = "/api/v1/media/bisindo/kata/demo.mp4?v=abc123"
    res = client.get(url)
    assert res.status_code == 200
    assert res.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert res.headers["accept-ranges"] == "bytes"
    etag = res.headers["etag"]

    # Permintaan Range tetap 206 dan ikut membawa Cache-Control.
    res = client.get(url, headers={"Range": "bytes=0-1023"})
    assert res.status_code == 206
    assert res.headers["content-range"] == "bytes 0-1023/4096"
    assert len(res.content) == 1024
    assert res.headers["cache-control"] == "public, max-age=31536000, immutable"

    # Revalidasi ETag → 304 juga membawa Cache-Control.
    res = client.get(url, headers={"If-None-Match": etag})
    assert res.status_code == 304
    assert res.headers["cache-control"] == "public, max-age=31536000, immutable"

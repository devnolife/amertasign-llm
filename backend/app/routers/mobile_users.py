"""Endpoint profil & preferensi user mobile."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Annotated, Literal, Optional

from fastapi import APIRouter, Depends, File, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.mobile.deps import ApiError, get_current_user, get_db, ok
from app.mobile.models import User
from app.mobile.security import hash_password, verify_password
from app.mobile.serializers import user_to_dict

router = APIRouter(prefix="/api/v1/users", tags=["mobile-users"])
USERNAME_RE = re.compile(r"^[a-z0-9._-]{3,20}$")
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")

# Avatar profil: disimpan di bawah mount /api/v1/media (subfolder "avatars"
# tidak disentuh sync_sign_media_dictionary yang hanya memindai male/female).
_AVATAR_DIR = settings.data_dir / "public" / "sign_media" / "avatars"
_AVATAR_URL_PREFIX = "/api/v1/media/avatars"
_AVATAR_MAX_BYTES = 5 * 1024 * 1024
_AVATAR_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_AVATAR_MIME = {"image/jpeg", "image/png", "image/webp"}


class UpdateProfileRequest(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=64)
    username: Optional[str] = Field(None, min_length=3, max_length=20)
    email: Optional[str] = Field(None, max_length=254)
    avatarUrl: Optional[str] = Field(None, max_length=512)
    preferredSignLanguage: Optional[Literal["bisindo", "sibi"]] = None


class ChangePasswordRequest(BaseModel):
    currentPassword: str
    newPassword: str


class DeleteAccountRequest(BaseModel):
    password: Optional[str] = None


def _remove_local_avatars(user_id: str) -> None:
    if not _AVATAR_DIR.is_dir():
        return
    for old in _AVATAR_DIR.glob(f"{user_id}-*"):
        old.unlink(missing_ok=True)


@router.patch("/me")
def update_profile(
    body: UpdateProfileRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if body.name is not None:
        user.name = body.name.strip()
    if body.username is not None:
        username = body.username.strip().lower()
        if not USERNAME_RE.match(username):
            raise ApiError(400, "INVALID_USERNAME", "Format username tidak valid.")
        owner = db.scalar(select(User).where(User.username == username, User.id != user.id))
        if owner:
            raise ApiError(409, "USERNAME_TAKEN", "Username sudah dipakai.")
        user.username = username
    if body.email is not None:
        email = body.email.strip().lower()
        if email and not EMAIL_RE.match(email):
            raise ApiError(400, "INVALID_EMAIL", "Format email tidak valid.")
        owner = db.scalar(select(User).where(User.email == email, User.id != user.id)) if email else None
        if owner:
            raise ApiError(409, "EMAIL_TAKEN", "Email sudah dipakai.")
        user.email = email or None
    if body.avatarUrl is not None:
        user.avatar_url = body.avatarUrl
    if body.preferredSignLanguage is not None:
        user.preferred_sign_language = body.preferredSignLanguage
    db.add(user)
    db.commit()
    return ok({"user": user_to_dict(user)})


@router.patch("/me/avatar")
def upload_avatar(
    avatar: Annotated[UploadFile, File(description="Berkas gambar avatar (JPG/PNG/WebP)")],
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Unggah avatar via multipart/form-data field "avatar" (maks 5 MB)."""
    suffix = Path(avatar.filename or "avatar").suffix.lower()
    if suffix == ".jpeg":
        suffix = ".jpg"
    if suffix not in _AVATAR_EXTENSIONS:
        raise ApiError(415, "UNSUPPORTED_MEDIA", "Avatar harus berupa gambar JPG, PNG, atau WebP.")
    content_type = (avatar.content_type or "").split(";")[0].strip().lower()
    if content_type and content_type != "application/octet-stream" and content_type not in _AVATAR_MIME:
        raise ApiError(415, "UNSUPPORTED_MEDIA", "Avatar harus berupa gambar JPG, PNG, atau WebP.")

    chunks: list[bytes] = []
    total = 0
    while chunk := avatar.file.read(1024 * 1024):
        total += len(chunk)
        if total > _AVATAR_MAX_BYTES:
            raise ApiError(413, "FILE_TOO_LARGE", "Ukuran avatar maksimal 5 MB.")
        chunks.append(chunk)
    if total == 0:
        raise ApiError(400, "UPLOAD_ERROR", "Berkas avatar kosong atau gagal diunggah.")
    payload = b"".join(chunks)

    _AVATAR_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(payload).hexdigest()[:10]
    filename = f"{user.id}-{digest}{suffix}"
    # Nama file berversi konten: aman terhadap cache immutable di mount media.
    _remove_local_avatars(user.id)
    (_AVATAR_DIR / filename).write_bytes(payload)

    user.avatar_url = f"{_AVATAR_URL_PREFIX}/{filename}"
    db.add(user)
    db.commit()
    return ok({"user": user_to_dict(user)})


@router.delete("/me")
def delete_account(
    body: DeleteAccountRequest | None = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Hapus akun beserta riwayat, favorit, sesi, dan avatar tersimpan.

    Akun lokal wajib konfirmasi password; akun Google (tanpa password) tidak.
    """
    if user.password_hash:
        password = body.password if body else None
        if not password or not verify_password(password, user.password_hash):
            raise ApiError(
                401, "INVALID_PASSWORD", "Konfirmasi password salah. Akun tidak dihapus."
            )
    _remove_local_avatars(user.id)
    # Cascade ORM menghapus riwayat terjemahan, favorit, dan refresh token.
    db.delete(user)
    db.commit()
    return ok({"deleted": True})


@router.patch("/me/password")
def change_password(
    body: ChangePasswordRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if not user.password_hash:
        raise ApiError(400, "NO_PASSWORD", "Akun Google belum memiliki password lokal.")
    if not verify_password(body.currentPassword, user.password_hash):
        raise ApiError(401, "INVALID_PASSWORD", "Password saat ini salah.")
    if len(body.newPassword) < 6:
        raise ApiError(400, "INVALID_PASSWORD", "Password baru minimal 6 karakter.")
    user.password_hash = hash_password(body.newPassword)
    db.add(user)
    db.commit()
    return ok({"changed": True})

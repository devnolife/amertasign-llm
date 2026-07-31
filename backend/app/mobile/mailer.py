"""Pengiriman email (SMTP) untuk OTP reset password.

Catatan privasi: modul ini TIDAK PERNAH menulis OTP, password, atau isi email
ke log — hanya status terkirim/gagal.
"""
from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage

from app.config import settings

logger = logging.getLogger("amertasign.mailer")


def smtp_configured() -> bool:
    return bool(settings.smtp_host)


def send_password_reset_otp(to_email: str, otp: str, ttl_minutes: int) -> bool:
    """Kirim OTP reset password. Balikan True bila terkirim."""
    if not smtp_configured():
        logger.warning(
            "SMTP belum dikonfigurasi; email OTP reset password tidak terkirim."
        )
        return False

    message = EmailMessage()
    message["Subject"] = "Kode reset password AmertaSign"
    message["From"] = settings.smtp_from
    message["To"] = to_email
    message.set_content(
        "Halo,\n\n"
        "Kami menerima permintaan reset password untuk akun AmertaSign kamu.\n"
        f"Kode verifikasi (OTP): {otp}\n\n"
        f"Kode berlaku {ttl_minutes} menit dan hanya bisa dipakai sekali.\n"
        "Abaikan email ini bila kamu tidak meminta reset password.\n\n"
        "Salam,\nTim AmertaSign"
    )

    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as client:
            if settings.smtp_starttls:
                client.starttls()
            if settings.smtp_username:
                client.login(settings.smtp_username, settings.smtp_password)
            client.send_message(message)
        return True
    except (smtplib.SMTPException, OSError):
        logger.exception("Gagal mengirim email OTP reset password.")
        return False

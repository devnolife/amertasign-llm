"""Konfigurasi bersama pytest.

Tes menguji seluruh permukaan API, jadi harus lepas dari profil deploy yang
kebetulan aktif di mesin ini: pada server AI `backend/.env` berisi
`AMERTASIGN_ROLE=ai-core` sehingga router mobile tidak terdaftar dan tes API
mobile gagal tanpa ada yang rusak pada kodenya.

Variabel environment menang atas berkas `.env` pada pydantic-settings, jadi
cukup dipaksa di sini sebelum `app.config` di-reload oleh fixture masing-masing.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _force_all_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMERTASIGN_ROLE", "all")

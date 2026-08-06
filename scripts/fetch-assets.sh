#!/usr/bin/env bash
# Menyiapkan aset MediaPipe yang di-host lokal (WASM + model hand_landmarker).
# Frontend kini berada di repo terpisah (devnolife/amertasign-nextjs) yang
# sudah membawa skrip aset sendiri, jadi di sini cukup mendelegasikan.
# Dipanggil oleh setup.sh; aman diulang.
set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FRONTEND_DIR="${FRONTEND_DIR:-$ROOT_DIR/../amertasign-nextjs}"

if [ ! -d "$FRONTEND_DIR" ]; then
  echo "[assets] Dilewati — frontend tidak ditemukan di $FRONTEND_DIR." >&2
  echo "[assets] Clone dulu: git clone git@github.com:devnolife/amertasign-nextjs.git \"$FRONTEND_DIR\"" >&2
  exit 0
fi

exec bash "$FRONTEND_DIR/scripts/fetch-assets.sh"

#!/usr/bin/env bash
# Jalankan aplikasi penerjemah (macOS / Linux):  ./jalankan_app.sh
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && source .venv/bin/activate
python3 app/app_translator.py

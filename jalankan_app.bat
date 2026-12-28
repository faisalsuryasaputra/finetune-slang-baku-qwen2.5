@echo off
REM Klik dua kali file ini untuk membuka aplikasi penerjemah (Windows)
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python app\app_translator.py
pause

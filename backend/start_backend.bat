@echo off
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | Where-Object { $_ -gt 0 } | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }"
timeout /t 1 /nobreak >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [*] Sanal ortam olusturuluyor...
  python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
echo [*] Backend http://127.0.0.1:8000 adresinde baslatiliyor...
".venv\Scripts\python.exe" main.py
pause

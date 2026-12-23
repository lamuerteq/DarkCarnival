@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
rem The shared launcher installs if necessary and selects .venv or system Python.
start "Dark Carnaval (фон)" /min cmd /d /c ""%~dp0DarkCarnaval.bat" live --background %*"
if errorlevel 1 pause

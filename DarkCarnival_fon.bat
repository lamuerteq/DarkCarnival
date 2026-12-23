@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
rem The shared launcher installs if necessary and selects .venv or system Python.
start "Dark Carnival (фон)" /min cmd /d /c ""%~dp0DarkCarnival.bat" live --background %*"
if errorlevel 1 pause

@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Dark Carnival Tracker
if exist ".venv\Scripts\python.exe" goto select_python
call "%~dp0install.bat"
if errorlevel 1 echo Установка не завершена. Пробую доступный Python...
:select_python
call "%~dp0_python.bat"
if errorlevel 1 goto no_python
if "%~1"=="" (
    %PY% -m darkcarnival.main gui
) else (
    %PY% -m darkcarnival.main %*
)
set "DC_EXIT=%ERRORLEVEL%"
if errorlevel 1 pause
exit /b %DC_EXIT%
:no_python
echo Не найден Python 3.10+. Запусти install.bat или установи Python:
echo https://www.python.org/downloads/ - галочка Add to PATH.
pause
exit /b 1

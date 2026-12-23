@echo off
chcp 65001 >nul
rem Sets PY in the caller. /system skips the local virtual environment.
set "PY="
if /i "%~1"=="/system" goto system
if not exist "%~dp0.venv\Scripts\python.exe" goto system
"%~dp0.venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>nul
if errorlevel 1 goto system
set PY="%~dp0.venv\Scripts\python.exe"
exit /b 0
:system
py -3 -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>nul
if errorlevel 1 goto try_python
set "PY=py -3"
exit /b 0
:try_python
python -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>nul
if errorlevel 1 goto try_local
set "PY=python"
exit /b 0
:try_local
if not exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" goto try_launcher
"%LOCALAPPDATA%\Programs\Python\Python313\python.exe" -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>nul
if errorlevel 1 goto try_launcher
set PY="%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
exit /b 0
:try_launcher
if not exist "%LOCALAPPDATA%\Programs\Python\Launcher\py.exe" exit /b 1
"%LOCALAPPDATA%\Programs\Python\Launcher\py.exe" -3 -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>nul
if errorlevel 1 exit /b 1
set PY="%LOCALAPPDATA%\Programs\Python\Launcher\py.exe" -3
exit /b 0

@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Dark Carnaval - установка
set "DC_ROOT=%CD%"
echo Dark Carnaval: установка / восстановление.
echo Папка: %CD%
if not exist "requirements.txt" goto missing_requirements
call "%~dp0_python.bat" /system
if not errorlevel 1 goto python_ready
echo Нужен Python 3.10 или новее. Подходящий Python не найден.
choice /c YN /n /m "Установить Python 3.13 через winget? [Y/N]: "
if errorlevel 2 goto manual_python
if errorlevel 1 goto install_python
goto manual_python
:install_python
where winget >nul 2>nul
if errorlevel 1 goto manual_python
echo Устанавливаю Python для текущего пользователя...
winget install -e --id Python.Python.3.13 --scope user
if errorlevel 1 goto winget_failed
call "%~dp0_python.bat" /system
if errorlevel 1 goto refresh_python
goto python_ready
:python_ready
echo Проверяю tkinter...
%PY% -c "import tkinter" >nul 2>nul
if errorlevel 1 goto tkinter_failed
echo Создаю или восстанавливаю локальное окружение .venv...
%PY% -m venv ".venv"
if errorlevel 1 goto venv_failed
echo Обновляю pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto pip_failed
echo Устанавливаю зависимости из requirements.txt...
".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
if errorlevel 1 goto deps_failed
".venv\Scripts\python.exe" -c "import tkinter" >nul 2>nul
if errorlevel 1 goto tkinter_failed
echo Создаю ярлык на рабочем столе...
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $root=$env:DC_ROOT; $desktop=[Environment]::GetFolderPath('Desktop'); $shell=New-Object -ComObject WScript.Shell; $link=$shell.CreateShortcut((Join-Path $desktop 'Dark Carnaval.lnk')); $link.TargetPath=Join-Path $root 'DarkCarnaval.bat'; $link.WorkingDirectory=$root; $link.Save()"
if errorlevel 1 goto shortcut_failed
choice /c YN /n /m "Создать второй ярлык Dark Carnaval (фон)? [Y/N]: "
if errorlevel 2 goto success
if not errorlevel 1 goto success
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $root=$env:DC_ROOT; $desktop=[Environment]::GetFolderPath('Desktop'); $shell=New-Object -ComObject WScript.Shell; $link=$shell.CreateShortcut((Join-Path $desktop 'Dark Carnaval (фон).lnk')); $link.TargetPath=Join-Path $root 'DarkCarnaval_fon.bat'; $link.WorkingDirectory=$root; $link.Save()"
if errorlevel 1 goto shortcut_failed
:success
echo.
echo Готово! Запускай Dark Carnaval с рабочего стола.
echo Фоновый запуск: DarkCarnaval_fon.bat. F8 немедленно освобождает мышь.
echo Повторный запуск install.bat обновляет зависимости и восстанавливает ярлыки.
pause
exit /b 0
:missing_requirements
echo ОШИБКА: нет requirements.txt. Распакуй весь архив в одну папку.
goto failed
:winget_failed
echo ОШИБКА: winget не смог установить Python.
goto manual_python
:refresh_python
echo Python установлен, но пока не найден. Закрой окно и запусти install.bat снова.
goto manual_python
:manual_python
echo Скачай Python 3.10+ здесь: https://www.python.org/downloads/
echo При установке нужна галочка Add to PATH и компонент Tcl/Tk and IDLE.
echo Затем снова запусти install.bat.
goto failed
:tkinter_failed
echo ОШИБКА: не загружается tkinter. В установщике Python включи Tcl/Tk and IDLE.
goto failed
:venv_failed
echo ОШИБКА: не удалось создать .venv. Проверь доступ на запись в папку.
echo Если окружение повреждено, удали только папку .venv и запусти install.bat снова.
goto failed
:pip_failed
echo ОШИБКА обновления pip. Проверь интернет и повтори install.bat.
goto failed
:deps_failed
echo ОШИБКА установки библиотек. Проверь интернет и сообщения pip выше.
echo Нужен 64-разрядный Python с доступными колёсами библиотек из requirements.txt.
goto failed
:shortcut_failed
echo ОШИБКА создания ярлыка. Окружение готово; можно запустить DarkCarnaval.bat вручную.
:failed
pause
exit /b 1

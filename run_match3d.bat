@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERRORE] Ambiente .venv non trovato!
    echo Esegui prima setup_windows.bat facendo doppio click su di esso.
    pause
    exit /b 1
)

REM Avoid OpenMP duplicate DLL warnings on Windows
set "KMP_DUPLICATE_LIB_OK=TRUE"

if "%~1"=="" (
    echo ============================================================================
    echo  Match3D Studio — Avvio Web App Locale (100%% Offline, Zero API)
    echo  URL: http://127.0.0.1:8765
    echo ============================================================================
    REM Attende 3 secondi l'avvio del server prima di aprire il browser automaticamente
    start /b cmd /c "timeout /t 3 /nobreak >nul & start \"\" \"http://127.0.0.1:8765/?view=tactical&tab=extract2d\""
    "%VENV_PY%" -m match3d.cli serve --host 127.0.0.1 --port 8765
) else (
    "%VENV_PY%" -m match3d.cli %*
)

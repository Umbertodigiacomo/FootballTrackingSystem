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
    echo Avvio Match3D Studio Web App su http://127.0.0.1:8765 ...
    start "" "http://127.0.0.1:8765/?view=tactical&tab=batch"
    "%VENV_PY%" -m match3d.cli serve --host 127.0.0.1 --port 8765
) else (
    "%VENV_PY%" -m match3d.cli %*
)

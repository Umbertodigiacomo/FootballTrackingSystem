@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERRORE] Ambiente .venv non trovato! Esegui prima setup_windows.bat.
    pause
    exit /b 1
)
set "KMP_DUPLICATE_LIB_OK=TRUE"

echo ============================================================================
echo   Match3D Studio — Gestione Database 1.500 Partite (Solo Zone Indifendibili)
echo ============================================================================
echo.
echo Scegli l'operazione da eseguire:
echo   [1] TEST RAPIDO 5 PARTITE — Solo Zone Indifendibili & Come Attaccarle (YOLO11n 0.5 fps)
echo   [2] MEGA-DATABASE 1.500 PARTITE — Solo Zone Indifendibili Veloce (YOLO11n 0.5 fps, crash-safe)
echo   [3] MEGA-DATABASE 1.500 PARTITE — Solo Zone Indifendibili Alta Precisione (YOLO11s 0.5 fps)
echo   [4] APRI WEB APP (Estrai Lavagna 2D Singola Partita + Palle Inattive + Playbook)
echo   [5] ESPORTA DATASET ZONE INDIFENDIBILI (.csv + .npz + .zip)
echo.
set /p CHOICE="Scelta [1-5]: "

if "%CHOICE%"=="4" (
    call "%~dp0run_match3d.bat"
    goto :end
)

set /p DB_PATH="Percorso database SQLite (premi INVIO per default tactical_db\tactical_knowledge.sqlite): "
set "DB_ARG="
if not "%DB_PATH%"=="" set "DB_ARG=--db \"%DB_PATH%\""

if "%CHOICE%"=="5" (
    "%VENV_PY%" -m match3d.cli export-undefendable-dataset -o colab_training\undefendable_dataset %DB_ARG%
    goto :end
)

set /p MATCH_DIR="Inserisci percorso cartella partite (es. E:\Partite): "

if "%CHOICE%"=="1" (
    "%VENV_PY%" -m match3d.cli tactical-index "%MATCH_DIR%" --zones-only --quality fast --fps 0.5 --limit 5 --recursive %DB_ARG%
) else if "%CHOICE%"=="2" (
    "%VENV_PY%" -m match3d.cli tactical-index "%MATCH_DIR%" --zones-only --quality fast --fps 0.5 --recursive %DB_ARG%
) else if "%CHOICE%"=="3" (
    "%VENV_PY%" -m match3d.cli tactical-index "%MATCH_DIR%" --zones-only --quality high --fps 0.5 --recursive %DB_ARG%
) else (
    echo Scelta non valida.
)

:end
echo.
pause

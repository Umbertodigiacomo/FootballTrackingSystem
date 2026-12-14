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
echo   Match3D Studio - Generatore Database 1.500 Partite & Dataset Colab AI
echo ============================================================================
echo.
set /p MATCH_DIR="Inserisci il percorso cartella partite (es. E:\Partite): "
set /p DB_PATH="Percorso database SQLite (INVIO per default tactical_db\tactical_knowledge.sqlite): "

set "DB_ARG="
if not "%DB_PATH%"=="" set "DB_ARG=--db \"%DB_PATH%\""

echo.
echo Scegli l'operazione da eseguire:
echo   [1] TEST RAPIDO: Indicizza solo 5 partite (Zone Indifendibili + Lavagna 2D)
echo   [2] BATCH COMPLETO 1.500 PARTITE (crash-safe, riprende se chiuso!)
echo   [3] ESPORTA DATASET ZONE INDIFENDIBILI (.csv + .npz + .zip per Colab / Dashboard)
echo   [4] ESPORTA DATASET SELF-TRAINING PALLONE (35 partite -> ball_dataset.zip per Colab)
echo   [5] ESPORTA DATASET POSTURA / ORIENTAMENTO CORPO GIOCATORI (pose_dataset.zip per Colab)
echo.
set /p CHOICE="Scelta [1-5]: "

if "%CHOICE%"=="1" (
    "%VENV_PY%" -m match3d.cli tactical-index "%MATCH_DIR%" --quality high --fps 0.5 --limit 5 --recursive %DB_ARG%
) else if "%CHOICE%"=="2" (
    "%VENV_PY%" -m match3d.cli tactical-index "%MATCH_DIR%" --quality high --fps 0.5 --recursive %DB_ARG%
) else if "%CHOICE%"=="3" (
    "%VENV_PY%" -m match3d.cli export-undefendable-dataset -o colab_training\undefendable_dataset %DB_ARG%
) else if "%CHOICE%"=="4" (
    "%VENV_PY%" -m match3d.cli export-ball-dataset "%MATCH_DIR%" --max-matches 35 --clips-per-match 3 --clip-sec 25 -o colab_training\ball_dataset
) else if "%CHOICE%"=="5" (
    "%VENV_PY%" -m match3d.cli export-pose-dataset "%MATCH_DIR%" --max-matches 30 --frames-per-match 15 -o colab_training\pose_dataset
) else (
    echo Scelta non valida.
)

echo.
pause

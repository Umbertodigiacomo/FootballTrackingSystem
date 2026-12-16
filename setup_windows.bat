@echo off
setlocal enabledelayedexpansion

echo ============================================================================
echo  Match3D Studio — Setup Automatico Windows (100%% Locale, Zero API)
echo ============================================================================
echo.

cd /d "%~dp0"

REM 1. Find Python 3.10+ (prefer Windows py launcher, fallback to python)
set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [ERRORE] Python 3 non trovato!
    echo Installa Python 3.11 o 3.12 da https://www.python.org/downloads/windows/
    echo IMPORTANTE: spunta "Add python.exe to PATH" durante l'installazione.
    pause
    exit /b 1
)

echo [1/4] Python rilevato:
%PY_CMD% --version
echo.

REM 2. Create isolated virtual environment (.venv)
if not exist ".venv\Scripts\python.exe" (
    echo [2/4] Creazione ambiente virtuale .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERRORE] Impossibile creare .venv
        pause
        exit /b 1
    )
) else (
    echo [2/4] Ambiente virtuale .venv gia presente.
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip

REM 3. Auto-detect NVIDIA GPU for CUDA acceleration (2x-6x faster than CPU/MPS!)
echo.
echo [3/4] Rilevamento GPU NVIDIA (CUDA) ...
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo     GPU NVIDIA trovata! Installazione PyTorch con accelerazione CUDA 12.4 ...
    "%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
) else (
    echo     Nessuna GPU NVIDIA rilevata (uso CPU Windows — funziona 100%% offline).
    "%VENV_PY%" -m pip install torch torchvision
)

REM 4. Install remaining local dependencies
echo.
echo [4/4] Installazione librerie locali (FastAPI, OpenCV, Ultralytics, SciPy) ...
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERRORE] Installazione dipendenze fallita.
    pause
    exit /b 1
)

REM 5. Download 32-keypoint FIFA pitch calibration model once (134 MB -> then 100% offline forever!)
if not exist "match3d\models\pitch_keypoints_yolo.pt" (
    echo.
    echo [5/5] Download modello 32-keypoint campo FIFA ^(una sola volta, 134 MB^)...
    "%VENV_PY%" -c "import urllib.request, pathlib; p = pathlib.Path('match3d/models/pitch_keypoints_yolo.pt'); p.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve('https://huggingface.co/martinjolif/yolo-football-pitch-detection/resolve/main/yolo-football-pitch-detection.pt', p); print('OK:', p, round(p.stat().st_size/1e6, 1), 'MB')"
)

echo.
echo ============================================================================
echo  Verifica Hardware ^& Modelli Offline
echo ============================================================================
"%VENV_PY%" -c "import torch, cv2, ultralytics, pathlib; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('YOLO11n:', pathlib.Path('match3d/models/yolo11n.pt').exists(), '| YOLO11s:', pathlib.Path('match3d/models/yolo11s.pt').exists(), '| Ball Pro:', pathlib.Path('match3d/models/ball_yolo11_martinjolif.pt').exists(), '| Pitch 32-Kpts:', pathlib.Path('match3d/models/pitch_keypoints_yolo.pt').exists())"

echo.
echo Setup completato! Ora puoi:
echo   - Fare doppio click su run_match3d.bat per aprire la Web App (Lavagna 2D + Palle Inattive + Database)
echo   - Oppure fare doppio click su build_tactical_db_windows.bat per indicizzare le 1.500 partite (Solo Zone Indifendibili)
echo.
pause

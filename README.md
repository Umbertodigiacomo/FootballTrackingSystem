# ⚽ Match3D Studio — Analisi Tattica Locale, Zone Indifendibili, Lavagna 2D & Ball Tracking Pro 25/50 Hz (100% Offline, Zero API)

Suite completa **100% locale (zero API esterne)** per analisi calcistica da club:
- **Database "Zone Indifendibili" su 1.500+ partite** (crash-safe & resumable su hard disk esterno, Windows NVIDIA CUDA FP16 + macOS Apple MPS).
- **Lavagna Tattica 2D Interattiva Split-Screen** sincronizzata 1:1 col video reale: metti in pausa, sposta le pedine (`What-If` heatmap in tempo reale `<1ms`), disegna frecce/zone, salva situazioni e esporta PNG.
- **Motore Pallone Pro v4 (`25 Hz` / `50 Hz`)**: modello dedicato `5.3 MB` (`YOLO11n`) con griglia asimmetrica `4+3`, **Super-Zoom `1.5×`** sul lato lontano del campo, auto-calibrazione colore palla, esclusione automatica di conetti/scarpini fluo, accoppiamento al possesso giocatori, **parabola aerea 3D** con ombra a terra e riconoscimento automatico di **palla fuori / rimesse**.
- **Self-Training Flywheel + Google Colab / VS Code**: estrai automaticamente positivi + **Hard Negatives** (scarpini, conetti, pali) da 30–50 partite diverse del tuo hard disk e addestra in ~20–45 minuti su GPU Colab (`L4` / `A100`) un modello **Universale (`ball_yolo11_universal.pt`)** che poi gira offline per sempre!

---

## Installazione Rapida

### Windows (NVIDIA GPU CUDA o CPU)
```powershell
git clone <URL_DEL_TUO_REPO>
cd football
setup_windows.bat
```
Avvia l'app web (Lavagna 2D + Zone Indifendibili + 3D):
```bat
run_match3d.bat
```

### macOS (Apple Silicon MPS / Intel)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run_match3d.sh serve --port 8765
```
Apri **http://127.0.0.1:8765**.

---

## Comandi Principali (CLI)

### 1. Indicizzazione Database 1.500 Partite (Zone Indifendibili + Lavagna 2D Giocatori)
```bat
:: Test rapido su 3 partite prima di lanciare tutto l'hard disk:
run_match3d.bat tactical-index "E:\Partite" --quality high --fps 0.5 --limit 3 --db "E:\match3d_db\tactical.sqlite"

:: Lancio completo crash-safe su tutto l'hard disk (riprende da dove si era fermato!):
run_match3d.bat tactical-index "E:\Partite" --quality high --fps 0.5 --recursive --db "E:\match3d_db\tactical.sqlite"
```
Qualità disponibili: `fast` (YOLO11n), `high` (YOLO11s 1280px, consigliata per 1.500 partite), `patches` (3×2 SAHI 640px), `ultra` (3×2 SAHI 800px).

### 2. Upgrade Pallone Pro (`25 Hz` o `50 Hz`) sulle Partite da Studiare in Lavagna 2D
```bat
:: Modalità Pro 25 Hz (~20-25 min/partita su NVIDIA RTX, ~6 min su clip da 4 min su M1 Pro):
run_match3d.bat upgrade-ball-50hz <match_id> --ball-hz 25 --db "E:\match3d_db\tactical.sqlite"

:: Modalità Ultra 50 Hz su uno spezzone specifico + video di verifica con Zoom 5x:
run_match3d.bat upgrade-ball-50hz <match_id> --ball-hz 50 --start-sec 60 --duration 60 --verify-video verify_50hz.mp4
```

### 3. Self-Training Modello Pallone Universale su GPU Google Colab da VS Code
Leggi la guida passo-passo completa: **[colab_training/COLAB_VSCODE_GUIDE.md](colab_training/COLAB_VSCODE_GUIDE.md)**!

1. **Estrai automaticamente il dataset locale** (positivi + Hard Negatives di scarpini/conetti, zero etichettatura manuale):
   ```bat
   run_match3d.bat export-ball-dataset "E:\Partite" --max-matches 35 --clips-per-match 3 --clip-sec 25 -o colab_training/ball_dataset
   ```
2. **Apri `colab_training/Match3D_Universal_Ball_Colab.ipynb` in VS Code**, collega il kernel a **Google Colab GPU (`L4` / `A100` / `T4`)** e avvia il training (~20–45 min).
3. **Copia `ball_yolo11_universal.pt` dentro `match3d/models/`** → viene rilevato e usato automaticamente offline!

---

## Struttura del Repository
- `match3d/` — Motore Python locale (`ball_tracker_50hz.py`, `self_train_dataset.py`, `coherent_tracker_2d.py`, `neural_detector.py`, `tactical_scanner.py`, `tactical_engine.py`, `tactical_db.py`, `pitch_calibration.py`, `app.py`, `cli.py`).
- `match3d/models/` — Pesi starter inclusi (`ball_yolo11_martinjolif.pt`, `yolo11n.pt`, `yolo11s.pt`) per funzionare subito 100% offline.
- `match3d/web/` — Web App completa (Lavagna 2D Split-Screen con pedine scalabili `S/M/L`, Zone Indifendibili, Studio 3D Three.js).
- `colab_training/` — Script training GPU (`train_universal_ball.py`), notebook VS Code/Colab (`Match3D_Universal_Ball_Colab.ipynb`) e guida completa (`COLAB_VSCODE_GUIDE.md`).
- `setup_windows.bat`, `run_match3d.bat`, `run_match3d.sh`, `requirements.txt` — Launcher pronti per Windows e macOS.

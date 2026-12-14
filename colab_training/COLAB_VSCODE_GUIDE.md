# 🚀 Guida Completa: Training su Google Colab Cloud da VS Code (`OmniPitch` End-to-End + Workflow 1.500 Partite)

Questa guida copre **due flussi pronti all'uso** direttamente da **VS Code collegato alle GPU Cloud di Google Colab (`A100` / `L4` / `T4`)**:
1. **⚡ Modello Unico End-to-End `OmniPitch-YOLO11-Pose`** (*giocatori + 17 keypoint postura/orientamento corpo + pallone in un singolo forward pass*) → notebook **`colab_training/Match3D_OmniPitch_End2End_Colab.ipynb`** (pronto subito su Man City–Tottenham con `omnipitch_dataset.zip` da soli **76 MB**!).
2. **🏆 Workflow Completo 1.500 Partite** sul PC Windows dell'amico → indicizzazione Zone Indifendibili + Self-Training Universale (`Match3D_Universal_Ball_Colab.ipynb` & `Match3D_Coach_AI_Models_Colab.ipynb`).

---

## ⚡ Quickstart Immediato: Lanciare `OmniPitch` End-to-End su Colab Cloud da VS Code (3 minuti!)

1. **Copia i 3 file pronti su Google Drive** nella cartella `My Drive/match3d_training/` *(~99 MB totali!)*:
   - `colab_training/omnipitch_dataset.zip` (**76 MB** — 1.330 patch train + 187 val mai viste, 9.938 scheletri 17-kpt, 634 palle verificate, 373 patch sintetiche palla bianca & maglie multi-colore, 237 hard negative!)
   - *(Opzionale per test immediato su GPU Cloud)* `colab_training/test_unseen_mcitot_12s.mp4` (**5.7 MB**, min `95:00–95:12` mai visti) e `chunks/chunk_02.mp4` (**17 MB**, Liverpool–Real Madrid 360p palla bianca!).
2. **Apri `colab_training/Match3D_OmniPitch_End2End_Colab.ipynb` in VS Code** *(assicurati di avere le estensioni `google.colab` e `ms-toolsai.jupyter`)*.
3. Clicca in alto a destra su **`Select Kernel`** → **`Colab`** → **`New Colab Server`** → scegli GPU (**`A100`** → `YOLO11l-Pose 960px`, **`L4`** → `YOLO11m-Pose 800px`, oppure **`T4`** gratis → `YOLO11m-Pose 640px`).
4. Premi **`Run All`**: in ~12–16 minuti salva automaticamente su Google Drive (`My Drive/match3d_training/outputs/`):
   - **`omnipitch_yolo11_pose.pt`** (il modello End-to-End addestrato!)
   - **`results.png` + `val_batch0_pred.jpg`** (metriche e predizioni visive)
   - **`omnipitch_unseen_mcitot.mp4`** e **`omnipitch_zeroshot_ucl.mp4`** + griglie 6-frame!
5. Copia `omnipitch_yolo11_pose.pt` dentro **`match3d/models/omnipitch_yolo11_pose.pt`** sul tuo Mac e testalo offline su qualunque nuova partita scaricherai:
   ```bash
   ./run_match3d.sh test-omnipitch <nuova_partita.mp4> --start-sec 60 --duration 15 --out-video tactical_db/screenshots/test_nuova.mp4
   ```

---

## Parte 1 — Setup sul PC Windows (con l'hard disk delle 1.500 partite)

1. **Clona il repository** (apri PowerShell o Git Bash):
   ```powershell
   git clone <URL_DEL_TUO_REPOSITORY_GIT>
   cd football
   ```
2. **Installa l'ambiente Python + PyTorch CUDA** (un solo comando / doppio click):
   ```bat
   setup_windows.bat
   ```
   *(Rileva automaticamente la GPU NVIDIA e installa PyTorch con CUDA FP16!)*

3. **Testa subito il sistema su 3 partite** (prima di lanciare tutte le 1.500!):
   ```bat
   run_match3d.bat tactical-index "E:\Partite" --quality high --fps 0.5 --limit 3 --db "E:\match3d_db\tactical.sqlite"
   ```
   Apri poi la web app con doppio click su `run_match3d.bat` (oppure `run_match3d.bat serve --db "E:\match3d_db\tactical.sqlite"`).

---

## Parte 2 — Generare il Dataset di Self-Training in Locale (ZERO etichettatura manuale!)

Scegli la cartella delle partite (es. `E:\Partite`): lo script pescherà automaticamente **35 partite distribuite lungo tutto l'archivio** (stadi, orari, campionati e palloni diversi!), estrarrà 3 brevi spezzoni da 25s ciascuno (1° e 2° tempo) e minerà sia **positivi verificati** che **Hard Negatives** (falsi positivi reali su scarpini fluo/bianchi, conetti, pali, teste di allenatori):

```bat
run_match3d.bat export-ball-dataset "E:\Partite" --max-matches 35 --clips-per-match 3 --clip-sec 25 -o colab_training/ball_dataset
```
*(Su Mac usa `./run_match3d.sh export-ball-dataset ...`)*

- **Tempo sul PC Windows RTX**: ~15–25 minuti (~50–70 minuti su Mac M1 Pro).
- **Output generati**:
  - `colab_training/ball_dataset/preview_samples.jpg` → aprilo per verificare ad occhio le box verdi (palla) e i riquadri rossi (Hard Negatives)!
  - `colab_training/ball_dataset.zip` (~500 MB – 1.4 GB, pronto per Colab!).
- **Carica solo `ball_dataset.zip` su Google Drive** dentro una cartella `MyDrive/match3d_training/ball_dataset.zip` (upload in 2–5 minuti!).

---

## Parte 3 — Collegare VS Code direttamente alle GPU di Google Colab

Non serve nemmeno usare il browser: puoi lanciare il training direttamente da **VS Code**!

### Metodo Consigliato — Estensione Ufficiale **Google Colab per VS Code** (2 minuti di setup)
1. Apri questa cartella (`football`) in **VS Code**.
2. Vai in **Extensions** (`Cmd+Shift+X` su Mac / `Ctrl+Shift+X` su Windows) e installa:
   - **Jupyter** (`ms-toolsai.jupyter`)
   - **Google Colab** (`google.colab` — estensione ufficiale di Google!)
3. Apri il notebook **`colab_training/Match3D_Universal_Ball_Colab.ipynb`** in VS Code.
4. Clicca in alto a destra su **`Select Kernel`** → **`Colab`** → **`New Colab Server`**:
   - Fai login con il tuo account Google (se hai Colab Pro / Pro+, seleziona GPU **`L4`** o **`A100`**, altrimenti **`T4`** gratis!).
5. Nella **Cella 2** inserisci l'URL del tuo repo Git (oppure se vuoi usare i file locali carica `train_universal_ball.py` in Colab), nella **Cella 3** controlla il percorso su Google Drive (`ball_dataset.zip`), e premi **Run All**!

### Tempi stimati di training su Colab (15.000 patch, 55 epoche, `imgsz=640`)
| GPU Colab / Cloud | `BASE_MODEL = "nano"` (5.3 MB) | `BASE_MODEL = "small"` (18 MB, consigliato!) | Costo stimato |
|---|---:|---:|---:|
| **Colab T4** (16 GB, free/Pro) | ~45 min | ~1h 30m | Gratis / inclusa |
| **Colab L4** (24 GB, Pro) | ~25 min | **~45–55 min** | ~1–2€ di compute units |
| **Colab A100** (40/80 GB, Pro+) | **~12 min** | **~20–25 min** | ~2–3€ di compute units |
| **RunPod / Vast.ai RTX 4090** (via SSH Remote di VS Code!) | **~10 min** | **~18–22 min** | **~$0.20 (20 centesimi!)** |

> **Alternativa pro via SSH in VS Code (RunPod / Vast.ai)**: se noleggi una RTX 4090 su RunPod (~0.40$/ora), ti colleghi da VS Code con l'estensione **Remote - SSH** e lanci direttamente da terminale:
> ```bash
> python colab_training/train_universal_ball.py --dataset ball_dataset.zip --base small --epochs 55 --output match3d/models/ball_yolo11_universal.pt
> ```

---

## Parte 4 — Attivare il Nuovo Modello Universale (100% Offline per Sempre!)

1. Scarica da Google Drive il file **`ball_yolo11_universal.pt`** (`~18 MB` se `small`, `~5.3 MB` se `nano`).
2. Copialo dentro **`match3d/models/ball_yolo11_universal.pt`** sul PC Windows (e/o sul tuo Mac).
3. **Fatto!** Il motore `ball_tracker_50hz.py` rileva automaticamente `ball_yolo11_universal.pt` al posto del modello base:
   ```bat
   run_match3d.bat upgrade-ball-50hz <match_id> --ball-hz 25
   ```
   *(Zero API, zero internet, gira per sempre in locale sul PC dell'amico!)*

---

## Parte 5 — Workflow Consigliato per le 1.500 Partite del Tuo Amico

1. **Indicizzazione di tutto l'hard disk (Database Zone Indifendibili + Lavagna 2D Giocatori)**:
   ```bat
   run_match3d.bat tactical-index "E:\Partite" --quality high --fps 0.5 --recursive --db "E:\match3d_db\tactical.sqlite"
   ```
   *(Crash-safe: se spegne il PC e rilancia lo stesso comando, riprende esattamente dalla partita successiva!)*
2. **Upgrade Pallone Pro (`25 Hz` o `50 Hz`) sulle partite specifiche da studiare in Lavagna 2D**:
   ```bat
   run_match3d.bat upgrade-ball-50hz <match_id> --ball-hz 25 --db "E:\match3d_db\tactical.sqlite"
   ```

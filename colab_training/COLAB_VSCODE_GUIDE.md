# 🚀 Guida Completa: Self-Training su Google Colab da VS Code + Workflow 1.500 Partite

Questa guida spiega passo-passo come:
1. Installare il repository sul **PC Windows** (o Mac) dove c'è l'hard disk con le partite.
2. Estrarre automaticamente il **dataset compatto (`ball_dataset.zip`, ~0.5–1.5 GB)** da 30–50 partite diverse (con **Hard Negatives** automatici di scarpini, conetti e pali!).
3. Collegare **VS Code direttamente alle GPU di Google Colab (`L4` / `A100` / `T4`)** per addestrare in 20–45 minuti il modello **Universale (`ball_yolo11_universal.pt`)**.
4. Copiare il file `.pt` sul PC locale per usarlo **100% offline per sempre**!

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

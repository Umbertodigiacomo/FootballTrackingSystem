# ⚽ Match3D Studio — Guida Rapida Windows (100% Locale, Zero API)

Applicazione **100% offline** (nessun costo API, nessun upload sul cloud) progettata per due flussi di lavoro distinti:
1. **📚 Mega-Database 1.500 Partite → SOLO Zone Indifendibili & Come Attaccarle** (veloce, leggero su disco, crash-safe e riprendibile in qualsiasi momento).
2. **📋 Lavagna 2D su Singola Partita → Solo Giocatori + Ball Tracking Pro 25/50 Hz** *(modello verificato su Man City–Tottenham, senza postura)* + **Suggerimenti Tattici Live** + **Focus Palle Inattive** (Corner, Punizioni, Rimesse dal Fondo & Laterali) + **Lavagna Interattiva in Pausa** (sposta pedine, disegna frecce/zone, salva situazioni).

---

## 1. Installazione su Windows (solo la prima volta — 3 minuti)

1. Assicurati di avere **Python 3.11 o 3.12** installato (spuntando **"Add python.exe to PATH"**).
2. Apri la cartella del progetto e fai **doppio click su `setup_windows.bat`**:
   - Crea l'ambiente isolato `.venv`
   - Rileva automaticamente la **GPU NVIDIA (CUDA)** se presente *(3×–5× più veloce della CPU!)*
   - Verifica che i modelli offline siano già pronti (`yolo11n.pt`, `yolo11s.pt`, `ball_yolo11_martinjolif.pt`).

---

## 2. Avvio della Web App

Fai **doppio click su `run_match3d.bat`**: si apre automaticamente il browser su **`http://127.0.0.1:8765`**.

---

## 3. Flusso A — Lavagna 2D su Singola Partita (+ Suggerimenti Tattici & Palle Inattive)

Nel tab **`📋 Estrai Lavagna 2D (Singola Partita)`**:
1. Incolla il percorso della partita (es. `E:\Partite\Inter_Milan.mp4`) oppure trascinala nel riquadro.
2. Scegli la porzione (puoi fare prima un **Test da 4 minuti** in ~35 secondi, oppure **Tutta la Partita**) e uno dei **4 profili con tempi stimati in tempo reale**:

| Profilo Estrazione | Modello Giocatori | Ball Tracking (senza postura) | 90 min su Windows RTX | 90 min su CPU Windows |
|---|---|---|---:|---:|
| **⚡ Test Rapido** | `YOLO11n` @ 1.5 fps | Base | **~3 min** | ~18 min |
| **🎯 Pro Consigliato (Modello City–Tottenham)** | `YOLO11s` @ 2.0 fps | **25 Hz Pro (modello dedicato + 3D + Rimesse)** | **~12 min** | ~65 min |
| **🧩 Alta Precisione Patch 3×2 + 25 Hz** | `SAHI 3×2 640px` @ 2.5 fps | **25 Hz Pro** | **~20 min** | ~105 min |
| **🔬 Ultra Massima 50 Hz** | `SAHI 3×2 800px` @ 3.0 fps | **50 Hz Ultra nativo** | **~35 min** | ~180 min |

3. Al termine clicca **`📋 Apri Lavagna 2D Interattiva`**:
   - **Sinistra:** Video reale della partita sincronizzato 1:1 (`Spazio` = Play/Pausa).
   - **Destra:** Lavagna Tattica 2D `105×68m` con **solo Giocatori + Pallone** — appena metti in pausa puoi **trascinare qualsiasi pedina**, vedere la heatmap delle Zone Indifendibili aggiornarsi dal vivo (*What-If*), **disegnare frecce/zone** e salvare/esportare in PNG!
   - **Sotto a Sinistra — 🧠 Suggerimenti Tattici Live:** spiega al secondo corrente cosa sta succedendo (modulo, altezza blocco, gap tra le linee, ampiezza, lato debole scoperto, profondità alle spalle, superiorità in zona palla).
   - **Sotto a Destra — 🚩 Focus Palle Inattive:** filtra per **Corner**, **Punizioni**, **Rimesse dal Fondo**, **Rimesse Laterali**. Cliccando una scheda salta a `-2.0s` prima della battuta, mette in pausa e **evidenzia in giallo sulla lavagna la zona chiave da attaccare/difendere**!

---

## 4. Flusso B — Mega-Database 1.500 Partite (SOLO Zone Indifendibili & Come Attaccarle)

Nel tab **`📚 Database 1.500 Partite (Solo Zone)`** *(oppure con doppio click su `build_tactical_db_windows.bat`)*:
- Lascia spuntata l'opzione **`⚡ Solo Zone Indifendibili & Pattern d'Attacco`** (salva solo SQLite: **~0.8 GB** totali per 1.500 partite invece di 6.5 GB!).
- **Crash-Safe & Resumable:** salva su SQLite dopo ogni singola partita. Puoi fare prima **Test 5 partite**, spegnere il PC quando vuoi e riprendere esattamente dalla partita successiva!
- **Tempi stimati su 1.500 partite (`YOLO11n` @ `0.5 fps`, Solo Zone):**
  - **1 partita:** ~45 sec su Windows RTX (GPU NVIDIA) · ~4 min su CPU
  - **1.500 partite:** **~18–22 ore** su Windows RTX (1–2 notti!) · ~4 giorni su CPU
- Una volta indicizzato l'archivio:
  - Vai in **`🧩 Playbook Moduli`** per vedere contro ogni modulo (`4-4-2`, `5-4-1`, `4-3-3`, `5-3-2`, ecc.) le **Zone Indifendibili** e **come le squadre le hanno attaccate** (con clip video esatte).
  - Dalla tabella partite del database, su qualsiasi partita interessante puoi cliccare **`⚡ Estrai 2D`** per estrarre in 1 click la Lavagna 2D completa (25 Hz + Palle Inattive)!

# Photo Booth — Filtri Webcam Real Time

Applicazione desktop Python con webcam, filtri in tempo reale, effetti AR, gioco integrato e output su virtual cam per Meet/Zoom.

---

## Requisiti

| Componente | Requisito |
|---|---|
| OS | Windows 10+, macOS 12+, Ubuntu 20.04+ |
| Python | 3.10 o superiore |
| Hardware | Webcam USB o integrata |
| RAM | 256 MB liberi |

---

## Installazione

```bash
git clone https://github.com/tuo-utente/photo-booth.git
cd photo-booth

python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

---

## Avvio

```bash
python main.py
```

oppure

```bash
# macOS / Linux
chmod +x run.sh && ./run.sh

# Windows
run.bat
```

---

## Tasti

| Tasto | Azione |
|---|---|
| `←` `→` | Filtro precedente / successivo |
| `1` | Sfondo sfocato ON/OFF |
| `2` | Rilevamento movimento ON/OFF |
| `3` | Cappello ON/OFF (assets/cappello.png) |
| `4` | Occhiali ON/OFF (assets/occhiali.png) |
| `5` | Maschera ON/OFF (assets/maschera.png) |
| `6` | Etichetta viso ON/OFF |
| `G` | Nose Pong ON/OFF |
| `S` | Scatta foto → `/Foto/YYYYMMDD_HHMMSS.jpg` |
| `R` | Avvia/ferma registrazione → `/Video/` |
| `T` | Modalità auto (cambia filtro ogni 3s) |
| `V` | Virtual cam ON/OFF (per Meet/Zoom) |
| `H` | Mostra/nascondi legenda |
| `Q` / `ESC` | Esci |

---

## Filtri disponibili

Normal · Grigi · Negativo · Sepia · Heatmap · Cartoon · Pixelate · Vignetta · Ghost · Glitch · Specchio · **Neon** · **ASCII** · **Matrix**

---

## Virtual cam su Windows (Meet/Zoom)

```bash
# 1. Installa OBS Studio: https://obsproject.com
#    Aprilo almeno una volta per installare il driver virtual cam

# 2. Installa pyvirtualcam
pip install pyvirtualcam

# 3. Avvia Photo Booth, premi V
# 4. In Meet/Zoom → impostazioni video → seleziona "OBS Virtual Camera"
```

---

## Nose Pong

Premi **G** per avviare. Il paddle sinistro segue il tuo naso (Haar Cascade, nessuna dipendenza extra). La palla accelera ad ogni rimbalzo. Primo a 7 punti vince. **G** di nuovo per uscire o rigiocare.

---

## Asset PNG

Metti in `assets/` file PNG con canale alpha (RGBA):

```
assets/
├── cappello.png
├── occhiali.png
└── maschera.png
```

Se assenti i tasti 3/4/5 non producono effetti ma l'app non crasha.

---

## Struttura

```
photo-booth/
├── main.py          loop principale, tasti, orchestrazione
├── filters.py       filtri colore e artistici
├── effects.py       face detection, sfondo blur, overlay PNG
├── ui.py            HUD, barra filtri, messaggi
├── game.py          Nose Pong
├── requirements.txt
├── run.sh           avvio macOS/Linux
├── run.bat          avvio Windows
└── assets/          PNG con canale alpha
```

---

## Note Raspberry Pi

```bash
# Abbassa risoluzione in main.py per 30fps stabili
FRAME_W = 640
FRAME_H = 480

# OpenCV ARM ottimizzato
pip install opencv-contrib-python-headless
```

Verifica webcam: `ls /dev/video*` poi imposta `CAM_INDEX` di conseguenza.

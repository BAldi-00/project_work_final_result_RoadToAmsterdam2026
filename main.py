"""
main.py — Loop principale ottimizzato.

Ottimizzazioni:
  - Thread dedicato alla cattura webcam (producer/consumer con deque)
  - Frame processing solo se arriva un frame nuovo
  - Face detection delegata a effects.py (cache ogni 3 frame)
  - Virtual cam opzionale via pyvirtualcam

Tasti:
  a d     filtro precedente / successivo
  1       sfondo sfocato ON/OFF
  2       rilevamento movimento ON/OFF
  3       cappello ON/OFF
  4       occhiali ON/OFF
  5       maschera ON/OFF
  6       etichetta viso ON/OFF
  G       Nose Pong ON/OFF
  S       scatta foto
  R       avvia/ferma registrazione
  T       modalità auto ON/OFF
  V       virtual cam ON/OFF
  H       legenda ON/OFF
  Q/ESC   esci
"""

import cv2
import time
import os
import threading
import numpy as np
from collections import deque
from datetime import datetime

import filters as flt
import effects  as eff
import ui
from game import pong

# ------------------------------------------------------------------ #
#  VIRTUAL CAM                                                        #
# ------------------------------------------------------------------ #

try:
    import pyvirtualcam
    _VCAM_OK = True
except ImportError:
    _VCAM_OK = False

# ------------------------------------------------------------------ #
#  CONFIGURAZIONE                                                     #
# ------------------------------------------------------------------ #

CAM_INDEX         = 0
FRAME_W           = 1280
FRAME_H           = 720
TARGET_FPS        = 30
AUTO_INTERVAL     = 3.0    # secondi tra cambi filtro in auto-mode
FACE_LABEL        = "Utente"

os.makedirs("Foto",  exist_ok=True)
os.makedirs("Video", exist_ok=True)

# ------------------------------------------------------------------ #
#  THREAD WEBCAM                                                      #
# ------------------------------------------------------------------ #

class CamThread:
    """
    Cattura frame in un thread separato e li mette in un deque(maxlen=1).
    Il loop principale legge sempre l'ultimo frame disponibile senza bloccarsi.
    """
    def __init__(self, index: int, w: int, h: int):
        self._cap = cv2.VideoCapture(index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self._cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        # Buffer MJPEG se disponibile (riduce latenza USB)
        self._cap.set(cv2.CAP_PROP_FOURCC,
                      cv2.VideoWriter_fourcc(*'MJPG'))
        self._buf   = deque(maxlen=1)
        self._alive = True
        self._t     = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while self._alive:
            ret, frame = self._cap.read()
            if ret:
                self._buf.append(cv2.flip(frame, 1))

    def read(self):
        """Restituisce l'ultimo frame o None se non ancora disponibile."""
        return self._buf[-1].copy() if self._buf else None

    def stop(self):
        self._alive = False
        self._t.join(timeout=1)
        self._cap.release()

    @property
    def opened(self): return self._cap.isOpened()

# ------------------------------------------------------------------ #
#  STATO APPLICAZIONE                                                 #
# ------------------------------------------------------------------ #

class _S:
    filter_idx    = 0
    bg_blur       = False
    motion        = False
    hat           = False
    glasses       = False
    mask_ov       = False
    label         = False
    game          = False
    recording     = False
    writer        = None
    auto          = False
    auto_last     = 0.0
    help          = True
    vcam_on       = False
    vcam          = None
    fps_times     : list = []

S = _S()

# ------------------------------------------------------------------ #
#  UTILITÀ                                                            #
# ------------------------------------------------------------------ #

def _ts():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def _fps() -> float:
    now = time.perf_counter()
    S.fps_times.append(now)
    S.fps_times = [t for t in S.fps_times if now - t < 1.0]
    return float(len(S.fps_times))

def _start_rec(w, h) -> str:
    path = os.path.join("Video", f"{_ts()}.avi")
    S.writer    = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"XVID"),
                                  20.0, (w, h))
    S.recording = True
    return path

def _stop_rec():
    S.recording = False
    if S.writer:
        S.writer.release()
        S.writer = None

def _start_vcam(w, h) -> bool:
    if not _VCAM_OK:
        ui.show_message("pip install pyvirtualcam  +  OBS Studio necessari")
        return False
    try:
        S.vcam    = pyvirtualcam.Camera(width=w, height=h, fps=30)
        S.vcam_on = True
        ui.show_message(f"Virtual cam: {S.vcam.device}")
        return True
    except Exception as e:
        ui.show_message(f"vcam errore: {e}")
        return False

def _stop_vcam():
    S.vcam_on = False
    if S.vcam:
        S.vcam.close()
        S.vcam = None

def _send_vcam(frame: np.ndarray):
    if S.vcam_on and S.vcam:
        try:
            S.vcam.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            S.vcam.sleep_until_next_frame()
        except Exception:
            pass

# ------------------------------------------------------------------ #
#  GESTIONE TASTI                                                     #
# ------------------------------------------------------------------ #

def _key(k: int, fw: int, fh: int, out: np.ndarray) -> bool:
    n = len(flt.FILTER_NAMES)

    if k in (ord('q'), ord('Q'), 27):
        return False

    # Freccia sinistra oppure tasto A
    elif k in (81, 2, 2424832, ord('a'), ord('A')):
        S.filter_idx = (S.filter_idx - 1) % n

    # Freccia destra oppure tasto D
    elif k in (83, 3, 2555904, ord('d'), ord('D')):
        S.filter_idx = (S.filter_idx + 1) % n

    elif k == ord('1'):
        S.bg_blur = not S.bg_blur
        ui.show_message("Sfondo sfocato: " + ("ON" if S.bg_blur else "OFF"))
    elif k == ord('2'):
        S.motion = not S.motion
        ui.show_message("Movimento: " + ("ON" if S.motion else "OFF"))
    elif k == ord('3'):
        S.hat = not S.hat
        ui.show_message("Cappello: " + ("ON" if S.hat else "OFF"))
    elif k == ord('4'):
        S.glasses = not S.glasses
        ui.show_message("Occhiali: " + ("ON" if S.glasses else "OFF"))
    elif k == ord('5'):
        S.mask_ov = not S.mask_ov
        ui.show_message("Maschera: " + ("ON" if S.mask_ov else "OFF"))
    elif k == ord('6'):
        S.label = not S.label
        ui.show_message("Etichetta: " + ("ON" if S.label else "OFF"))

    elif k in (ord('g'), ord('G')):
        if not S.game:
            S.game = True
            pong.start()
            ui.show_message("Nose Pong! Muovi il naso")
        elif pong.state == "won":
            pong.start()
        else:
            S.game = False
            ui.show_message("Gioco uscito")

    elif k in (ord('s'), ord('S')):
        path = os.path.join("Foto", f"{_ts()}.jpg")
        cv2.imwrite(path, out)
        ui.show_message(f"Foto salvata: {os.path.basename(path)}")

    elif k in (ord('r'), ord('R')):
        if S.recording:
            _stop_rec()
            ui.show_message("Registrazione fermata — file in /Video")
        else:
            ui.show_message(f"REC: {os.path.basename(_start_rec(fw, fh))}")

    elif k in (ord('t'), ord('T')):
        S.auto = not S.auto
        ui.show_message("Auto: " + ("ON" if S.auto else "OFF"))

    elif k in (ord('v'), ord('V')):
        if S.vcam_on:
            _stop_vcam()
            ui.show_message("Virtual cam OFF")
        else:
            _start_vcam(fw, fh)

    elif k in (ord('h'), ord('H')):
        S.help = not S.help

    return True

# ------------------------------------------------------------------ #
#  LOOP PRINCIPALE                                                    #
# ------------------------------------------------------------------ #

def main():
    cam = CamThread(CAM_INDEX, FRAME_W, FRAME_H)
    if not cam.opened:
        print("Errore: webcam non disponibile.")
        return

    # Aspetta primo frame
    for _ in range(30):
        if cam.read() is not None:
            break
        time.sleep(0.05)

    frame = cam.read()
    if frame is None:
        print("Errore: nessun frame dalla webcam.")
        cam.stop()
        return

    fh, fw = frame.shape[:2]
    cv2.namedWindow("Photo Booth", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Photo Booth", fw, fh)

    print("Photo Booth — H: legenda  G: Nose Pong  V: virtual cam  Q: esci")

    # Pre-alloca array grigio per evitare allocazione ogni frame
    gray = np.empty((fh, fw), dtype=np.uint8)
    out  = np.empty_like(frame)

    while True:
        frame = cam.read()
        if frame is None:
            time.sleep(0.005)
            continue

        # Face detection (con cache interna in effects.py)
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY, dst=gray)
        faces = eff.detect_faces(gray)

        # ---- Auto mode ----
        if S.auto:
            now = time.time()
            if now - S.auto_last >= AUTO_INTERVAL:
                S.filter_idx = (S.filter_idx + 1) % len(flt.FILTER_NAMES)
                S.auto_last  = now

        name = flt.FILTER_NAMES[S.filter_idx]

        # ---- GIOCO ----
        if S.game:
            out = pong.update(frame, faces)
            fps = _fps()
            cv2.putText(out, f"FPS {int(fps)}  G=esci",
                        (10, out.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 180), 1, cv2.LINE_AA)
            ui.draw_message(out)

        # ---- FILTRI ----
        else:
            out = flt.apply_filter(name, frame)

            if S.bg_blur:  out = eff.background_blur(out, faces)
            if S.motion:   out = eff.motion_detect(out)
            if S.hat:      out = eff.overlay_hat(out, faces)
            if S.glasses:  out = eff.overlay_glasses(out, faces, gray)
            if S.mask_ov:  out = eff.overlay_mask(out, faces)
            if S.label:    out = eff.face_label(out, faces, FACE_LABEL)

            fps = _fps()
            ui.draw_hud(out, fps, len(faces), name, S.recording)
            ui.draw_filter_bar(out, flt.FILTER_NAMES, S.filter_idx)
            ui.draw_message(out)
            if S.help:
                ui.draw_help(out)

        # ---- Registrazione ----
        if S.recording and S.writer:
            S.writer.write(out)

        # ---- Virtual cam ----
        _send_vcam(out)

        # ---- Display ----
        cv2.imshow("Photo Booth", out)

        k = cv2.waitKey(1) & 0xFF
        if k != 255 and not _key(k, fw, fh, out):
            break

    _stop_rec()
    _stop_vcam()
    cam.stop()
    cv2.destroyAllWindows()
    print("Uscita pulita.")


if __name__ == "__main__":
    main()

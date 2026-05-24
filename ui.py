"""
ui.py — HUD, barra filtri, messaggi temporanei.
Ottimizzazioni: overlay calcolato in-place, maschera barra pre-allocata.
"""

import cv2
import numpy as np
import time

FONT      = cv2.FONT_HERSHEY_SIMPLEX
C_GREEN   = (0, 255, 180)
C_DIM     = (130, 130, 130)
C_RED     = (0, 0, 220)
C_SEL_BG  = (0, 70, 50)
C_BAR_BG  = (20, 20, 20)

# ------------------------------------------------------------------ #
#  HUD                                                                #
# ------------------------------------------------------------------ #

def draw_hud(frame: np.ndarray, fps: float,
             face_count: int, filter_name: str,
             recording: bool = False) -> None:
    """HUD nell'angolo in alto a sinistra — modifica in-place."""
    # Sfondo semitrasparente diretto (evita copia full-frame)
    roi = frame[0:80, 0:260]
    roi[:] = (roi.astype(np.float32) * 0.45).astype(np.uint8)

    cv2.putText(frame, f"FPS:    {int(fps):>3}",
                (10, 22), FONT, 0.58, C_GREEN, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Facce:  {face_count}",
                (10, 44), FONT, 0.58, C_GREEN, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Filtro: {filter_name}",
                (10, 66), FONT, 0.58, C_GREEN, 1, cv2.LINE_AA)

    if recording:
        blink = int(time.time() * 2) % 2 == 0
        if blink:
            w = frame.shape[1]
            cv2.circle(frame, (w - 20, 20), 7, C_RED, -1)
            cv2.putText(frame, "REC", (w - 58, 26),
                        FONT, 0.5, C_RED, 1, cv2.LINE_AA)


# ------------------------------------------------------------------ #
#  BARRA FILTRI                                                       #
# ------------------------------------------------------------------ #

def draw_filter_bar(frame: np.ndarray, names: list[str],
                    active: int) -> None:
    """Barra filtri in basso — modifica in-place."""
    h, w = frame.shape[:2]
    bar_h = 26
    y0    = h - bar_h

    # Sfondo barra in-place
    roi = frame[y0:h, 0:w]
    roi[:] = (roi.astype(np.float32) * 0.3).astype(np.uint8)

    n      = len(names)
    cell_w = w // n

    for i, name in enumerate(names):
        x = i * cell_w
        if i == active:
            cv2.rectangle(frame, (x, y0), (x + cell_w, h), C_SEL_BG, -1)
        color = C_GREEN if i == active else C_DIM
        label = name[:6]
        tx    = x + max(2, (cell_w - len(label) * 7) // 2)
        cv2.putText(frame, label, (tx, h - 7),
                    FONT, 0.38, color, 1, cv2.LINE_AA)

    cv2.line(frame, (0, y0), (w, y0), (50, 50, 50), 1)


# ------------------------------------------------------------------ #
#  MESSAGGI TEMPORANEI                                                #
# ------------------------------------------------------------------ #

_msg      = ""
_msg_end  = 0.0


def show_message(text: str, duration: float = 2.2) -> None:
    global _msg, _msg_end
    _msg     = text
    _msg_end = time.time() + duration


def draw_message(frame: np.ndarray) -> None:
    global _msg, _msg_end
    if not _msg or time.time() > _msg_end:
        return
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(_msg, FONT, 0.75, 2)
    x = (w - tw) // 2
    y = h // 2
    frame[y-th-6:y+8, x-8:x+tw+8] = 0
    cv2.putText(frame, _msg, (x, y), FONT, 0.75, C_GREEN, 2, cv2.LINE_AA)


# ------------------------------------------------------------------ #
#  HELP                                                               #
# ------------------------------------------------------------------ #

_HELP_LINES = [
    "← → : filtro",
    "1 : bg blur",
    "2 : movimento",
    "3 : cappello",
    "4 : occhiali",
    "5 : maschera",
    "6 : etichetta",
    "G : Nose Pong",
    "S : foto",
    "R : rec",
    "T : auto",
    "V : vcam",
    "H : help",
    "Q : esci",
]

def draw_help(frame: np.ndarray) -> None:
    """Legenda comandi in alto a destra — modifica in-place."""
    h, w   = frame.shape[:2]
    box_h  = len(_HELP_LINES) * 17 + 8
    box_w  = 148
    x0     = w - box_w
    roi    = frame[0:box_h, x0:w]
    roi[:] = (roi.astype(np.float32) * 0.35).astype(np.uint8)

    for i, line in enumerate(_HELP_LINES):
        cv2.putText(frame, line, (x0 + 6, 16 + i * 17),
                    FONT, 0.40, C_DIM, 1, cv2.LINE_AA)

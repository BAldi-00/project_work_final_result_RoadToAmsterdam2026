"""
effects.py — Effetti con face/eye detection (Haar Cascade).
Ottimizzazioni:
  - Face detection ogni 3 frame con cache (riduce carico ~66%)
  - Resize frame per detection (più veloce su frame piccolo)
  - Array pre-allocati per sfondo blur
  - Loop Python eliminato dove possibile
"""

import cv2
import numpy as np
import os

# ------------------------------------------------------------------ #
#  HAAR CASCADE                                                       #
# ------------------------------------------------------------------ #

_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
_eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# ------------------------------------------------------------------ #
#  CACHE FACE DETECTION                                               #
# ------------------------------------------------------------------ #

_face_cache        = []          # ultimo risultato
_face_cache_frame  = -1          # numero frame dell'ultimo rilevamento
_DETECT_EVERY      = 3           # rilevamento ogni N frame
_DETECT_SCALE      = 0.5         # scala frame per detection
_frame_counter     = 0


def detect_faces(gray: np.ndarray) -> list:
    """
    Rileva volti con cache: ricalcola ogni _DETECT_EVERY frame,
    restituisce cache negli altri. Detection su frame ridotto (più veloce).
    """
    global _face_cache, _face_cache_frame, _frame_counter
    _frame_counter += 1

    if _frame_counter - _face_cache_frame >= _DETECT_EVERY:
        _face_cache_frame = _frame_counter
        # Riduce frame per detection più rapida
        h, w = gray.shape
        small = cv2.resize(gray, (w // 2, h // 2))
        faces_small = _face_cascade.detectMultiScale(
            small,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(40, 40),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        if len(faces_small) > 0:
            # Riporta coordinate a scala originale
            _face_cache = [(x*2, y*2, w*2, h*2) for (x, y, w, h) in faces_small]
        else:
            _face_cache = []

    return _face_cache


def detect_eyes(face_gray: np.ndarray) -> list:
    """Rileva occhi nel ROI del viso (già in scala originale)."""
    return _eye_cascade.detectMultiScale(
        face_gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(15, 15)
    )


# ------------------------------------------------------------------ #
#  SFONDO SFOCATO                                                     #
# ------------------------------------------------------------------ #

# Buffer pre-allocati (evita riallocazione ogni frame)
_blur_mask   : np.ndarray | None = None
_blur_mask_f : np.ndarray | None = None


def background_blur(frame: np.ndarray, faces: list) -> np.ndarray:
    """
    Sfoca lo sfondo mantenendo nitide le facce.
    Blur su frame ridotto (più veloce), mask con ellissi sfumate.
    """
    global _blur_mask, _blur_mask_f
    h, w = frame.shape[:2]

    # Pre-alloca maschere se necessario
    if _blur_mask is None or _blur_mask.shape != (h, w):
        _blur_mask   = np.zeros((h, w), dtype=np.uint8)
        _blur_mask_f = np.empty((h, w, 1), dtype=np.float32)

    # Sfocatura su frame ridotto poi upscale (molto più veloce)
    small_blur  = cv2.resize(frame, (w // 2, h // 2))
    blurred_small = cv2.GaussianBlur(small_blur, (21, 21), 0)
    blurred = cv2.resize(blurred_small, (w, h))

    _blur_mask[:] = 0
    for (x, y, fw, fh) in faces:
        pad = int(fh * 0.3)
        cx  = x + fw // 2
        cy  = y + fh // 2
        cv2.ellipse(_blur_mask, (cx, cy),
                    (fw // 2 + pad, fh // 2 + pad),
                    0, 0, 360, 255, -1)

    # Sfuma maschera (kernel piccolo = più veloce)
    cv2.GaussianBlur(_blur_mask, (31, 31), 0, dst=_blur_mask)

    # Blend vettorizzato
    _blur_mask_f[:, :, 0] = _blur_mask.astype(np.float32) / 255.0
    fg = (frame.astype(np.float32)   * _blur_mask_f)
    bg = (blurred.astype(np.float32) * (1.0 - _blur_mask_f))
    return (fg + bg).astype(np.uint8)


# ------------------------------------------------------------------ #
#  RILEVAMENTO MOVIMENTO                                              #
# ------------------------------------------------------------------ #

_prev_gray : np.ndarray | None = None


def motion_detect(frame: np.ndarray) -> np.ndarray:
    """
    Evidenzia in rosso le zone in movimento (absdiff su frame ridotto).
    """
    global _prev_gray
    h, w = frame.shape[:2]
    # Lavora a metà risoluzione
    small = cv2.resize(frame, (w // 2, h // 2))
    gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    cv2.GaussianBlur(gray, (7, 7), 0, dst=gray)

    result = frame.copy()

    if _prev_gray is not None and _prev_gray.shape == gray.shape:
        diff = cv2.absdiff(gray, _prev_gray)
        _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=1)
        # Upscale maschera a dimensione originale
        thresh_full = cv2.resize(thresh, (w, h),
                                  interpolation=cv2.INTER_NEAREST)
        # Overlay rosso semitrasparente (vettorizzato)
        mask3 = thresh_full[:, :, None].astype(np.float32) / 255.0
        red   = np.zeros_like(frame)
        red[:, :, 2] = 200
        result = (result.astype(np.float32) * (1 - mask3 * 0.5) +
                  red.astype(np.float32)    * mask3 * 0.5).astype(np.uint8)

    _prev_gray = gray
    return result


# ------------------------------------------------------------------ #
#  OVERLAY PNG                                                        #
# ------------------------------------------------------------------ #

def _load_asset(filename: str):
    path = os.path.join("assets", filename)
    if not os.path.exists(path):
        return None, None
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None or img.shape[2] < 4:
        return None, None
    return img[:, :, :3], img[:, :, 3]


def _overlay_png(frame: np.ndarray, bgr, alpha,
                 x: int, y: int, tw: int, th: int) -> np.ndarray:
    """Sovrappone PNG con alpha. Clamp automatico ai bordi del frame."""
    if bgr is None:
        return frame
    fh, fw = frame.shape[:2]
    res_bgr   = cv2.resize(bgr,   (tw, th))
    res_alpha = cv2.resize(alpha, (tw, th)).astype(np.float32) / 255.0

    x1 = max(0, x);  y1 = max(0, y)
    x2 = min(fw, x + tw); y2 = min(fh, y + th)
    ax1 = x1 - x;  ay1 = y1 - y
    ax2 = ax1 + (x2 - x1); ay2 = ay1 + (y2 - y1)

    if x2 <= x1 or y2 <= y1:
        return frame

    roi   = frame[y1:y2, x1:x2].astype(np.float32)
    asset = res_bgr[ay1:ay2, ax1:ax2].astype(np.float32)
    a     = res_alpha[ay1:ay2, ax1:ax2, None]
    frame[y1:y2, x1:x2] = (asset * a + roi * (1 - a)).astype(np.uint8)
    return frame


_hat_b,  _hat_a  = _load_asset("cappello.png")
_gls_b,  _gls_a  = _load_asset("occhiali.png")
_mask_b, _mask_a = _load_asset("maschera.png")


def overlay_hat(frame: np.ndarray, faces: list) -> np.ndarray:
    """Cappello sopra ogni viso, scalato in base alla larghezza del viso."""
    if _hat_b is None:
        return frame
    result = frame.copy()
    for (x, y, w, h) in faces:
        tw = int(w * 1.4)
        th = int(_hat_b.shape[0] * tw / _hat_b.shape[1])
        hx = x - (tw - w) // 2
        hy = y - th
        result = _overlay_png(result, _hat_b, _hat_a, hx, hy, tw, th)
    return result


def overlay_glasses(frame: np.ndarray, faces: list,
                    gray: np.ndarray) -> np.ndarray:
    """Occhiali all'altezza degli occhi rilevati."""
    if _gls_b is None:
        return frame
    result = frame.copy()
    for (fx, fy, fw, fh) in faces:
        roi_g = gray[fy:fy+fh, fx:fx+fw]
        eyes  = detect_eyes(roi_g)
        if len(eyes) == 0:
            continue
        ex1 = min(e[0] for e in eyes)
        ey1 = min(e[1] for e in eyes)
        ex2 = max(e[0]+e[2] for e in eyes)
        gw  = int((ex2 - ex1) * 2.2)
        gh  = int(_gls_b.shape[0] * gw / _gls_b.shape[1])
        gx  = fx + ex1 - (gw - (ex2 - ex1)) // 2
        gy  = fy + ey1 - gh // 4
        result = _overlay_png(result, _gls_b, _gls_a, gx, gy, gw, gh)
    return result

'''
def overlay_mask(frame: np.ndarray, faces: list) -> np.ndarray:
    """Maschera nella metà inferiore di ogni viso."""
    if _mask_b is None:
        return frame
    result = frame.copy()
    for (x, y, w, h) in faces:
        mw = int(w * 1.1)
        mh = int(_mask_b.shape[0] * mw / _mask_b.shape[1])
        mx = x - (mw - w) // 2
        my = y + h // 2
        result = _overlay_png(result, _mask_b, _mask_a, mx, my, mw, mh)
    return result
'''


def overlay_mask(frame: np.ndarray, faces: list) -> np.ndarray:
    """Maschera che copre il volto mantenendo le proporzioni."""

    if _mask_b is None:
        return frame

    result = frame.copy()

    mask_h, mask_w = _mask_b.shape[:2]
    mask_ratio = mask_w / mask_h

    for (x, y, w, h) in faces:
        # Scala basata sulla larghezza del volto
        mw = int(w * 1.2)

        # Altezza calcolata automaticamente
        mh = int(mw / mask_ratio)

        # Centratura sul volto
        mx = x + w // 2 - mw // 2
        my = y + h // 2 - mh // 2

        result = _overlay_png(
            result,
            _mask_b,
            _mask_a,
            mx,
            my,
            mw,
            mh
        )

    return result

def face_label(frame: np.ndarray, faces: list,
               label: str = "Utente") -> np.ndarray:
    """Etichetta testuale sopra ogni viso."""
    result = frame.copy()
    for (x, y, w, h) in faces:
        cv2.putText(result, label, (x, max(0, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 180), 2, cv2.LINE_AA)
    return result

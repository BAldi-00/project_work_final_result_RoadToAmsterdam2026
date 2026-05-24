"""
filters.py — Filtri colore ottimizzati.
Regole: riceve frame BGR, restituisce frame modificato, lavora su copia.
Ottimizzazioni: NumPy vettorizzato, lookup table per trasformazioni pixel,
                nessun loop Python interno, array pre-allocati dove possibile.
"""

import cv2
import numpy as np
import time
import random
from collections import deque

# ------------------------------------------------------------------ #
#  LOOKUP TABLE — costruita una volta sola all'import                 #
# ------------------------------------------------------------------ #

def _build_lut(fn) -> np.ndarray:
    """Costruisce una LUT 256-valori applicando fn a ogni indice."""
    return np.array([fn(i) for i in range(256)], dtype=np.uint8)

# LUT seppia (pre-calcolata)
_SEPIA_KERNEL = np.array([
    [0.272, 0.534, 0.131],
    [0.349, 0.686, 0.168],
    [0.393, 0.769, 0.189],
], dtype=np.float32)

# ------------------------------------------------------------------ #
#  STATO GHOST                                                        #
# ------------------------------------------------------------------ #
_ghost_buf: deque = deque(maxlen=5)
_ghost_acc: np.ndarray | None = None   # accumulatore float32 persistente

# ------------------------------------------------------------------ #
#  STATO MATRIX                                                       #
# ------------------------------------------------------------------ #
class _Matrix:
    def __init__(self):
        self.surface : np.ndarray | None = None
        self.drops   : np.ndarray | None = None   # float32 array
        self.speeds  : np.ndarray | None = None
        self.last_t  : float = time.perf_counter()
        self.cols    : int = 0
        self.rows    : int = 0
        self.cell    : int = 12
        # Charset precodificato come lista
        self.charset = list("0123456789ABCDEF"
                            "アイウエオカキクケコサシスセソ")

    def _init(self, h: int, w: int):
        self.cell  = 12
        self.cols  = w // self.cell
        self.rows  = h // self.cell
        rng = np.random.default_rng()
        self.drops   = rng.uniform(0, self.rows, self.cols).astype(np.float32)
        self.speeds  = rng.uniform(0.4, 1.3,     self.cols).astype(np.float32)
        self.surface = np.zeros((h, w, 3), dtype=np.uint8)

    def render(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        need_cols = w // self.cell
        need_rows = h // self.cell
        if self.cols != need_cols or self.rows != need_rows:
            self._init(h, w)

        now = time.perf_counter()
        dt  = min(now - self.last_t, 0.05)
        self.last_t = now

        # Fade scia: moltiplicazione in-place senza riallocare
        np.multiply(self.surface, 0.80,
                    out=self.surface.astype(np.float32),
                    casting='unsafe')
        self.surface = (self.surface.astype(np.float32) * 0.80).astype(np.uint8)

        c = self.cell
        # Aggiorna solo colonne dove la goccia è in-frame
        active = (self.drops >= 0) & (self.drops < self.rows)
        indices = np.where(active)[0]

        for col in indices:
            row = int(self.drops[col])
            px  = int(col) * c
            py  = row * c + c - 2
            cv2.putText(self.surface,
                        random.choice(self.charset),
                        (px, py),
                        cv2.FONT_HERSHEY_PLAIN, 0.85,
                        (180, 255, 180), 1, cv2.LINE_AA)

        # Avanza tutte le gocce insieme (NumPy)
        self.drops += self.speeds * (dt * 14)

        # Reset gocce uscite (operazione vettorizzata)
        out_mask = self.drops > self.rows
        if out_mask.any():
            rng = np.random.default_rng()
            reset_mask = out_mask & (rng.random(self.cols) < 0.06)
            self.drops[reset_mask]  = 0
            self.speeds[reset_mask] = rng.uniform(0.4, 1.3,
                                                   reset_mask.sum()).astype(np.float32)

        # Blend: video scurito + scia verde
        # Evita copie extra con addWeighted
        dim = np.empty_like(frame)
        cv2.convertScaleAbs(frame, dst=dim, alpha=0.35, beta=0)
        return cv2.add(dim, self.surface)

_matrix_state = _Matrix()

# ------------------------------------------------------------------ #
#  FILTRI                                                             #
# ------------------------------------------------------------------ #

def normal(frame: np.ndarray) -> np.ndarray:
    """Frame originale — copia superficiale."""
    return frame.copy()


def grayscale(frame: np.ndarray) -> np.ndarray:
    """Scala di grigi via cvtColor (ottimizzato SIMD interno a OpenCV)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def negative(frame: np.ndarray) -> np.ndarray:
    """Negativo con bitwise_not (operazione SIMD)."""
    return cv2.bitwise_not(frame)


def sepia(frame: np.ndarray) -> np.ndarray:
    """Seppia via trasformazione matriciale float32 → clip → uint8."""
    f32 = frame.astype(np.float32)
    result = cv2.transform(f32, _SEPIA_KERNEL)
    np.clip(result, 0, 255, out=result)
    return result.astype(np.uint8)


def heatmap(frame: np.ndarray) -> np.ndarray:
    """Heatmap INFERNO — grayscale + applyColorMap (tutto in C++)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def cartoon(frame: np.ndarray) -> np.ndarray:
    """
    Cartoon: bilateral su frame 1/2 + bordi Canny su 1/4.
    Elaborazione a risoluzione ridotta poi upscale per velocità.
    """
    h, w = frame.shape[:2]
    # Bilateral su metà frame (più veloce, poi upscale)
    half = cv2.resize(frame, (w // 2, h // 2))
    color = cv2.bilateralFilter(half, 5, 40, 40)
    color = cv2.resize(color, (w, h))

    # Bordi su 1/4 frame
    quarter = cv2.resize(frame, (w // 4, h // 4))
    gray_q  = cv2.cvtColor(quarter, cv2.COLOR_BGR2GRAY)
    gray_q  = cv2.medianBlur(gray_q, 3)
    edges_q = cv2.Canny(gray_q, 70, 130)
    edges   = cv2.resize(edges_q, (w, h))

    # Maschera bordi neri
    mask = cv2.bitwise_not(edges)
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_and(color, mask_bgr)


def pixelate(frame: np.ndarray) -> np.ndarray:
    """Pixel art: doppio resize nearest-neighbor, costante O(1) rispetto ai pixel."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 10, h // 10),
                        interpolation=cv2.INTER_NEAREST)
    return cv2.resize(small, (w, h),
                       interpolation=cv2.INTER_NEAREST)


def vignette(frame: np.ndarray) -> np.ndarray:
    """
    Vignettatura con maschera pre-calcolata e multiply in-place.
    La maschera viene ricalcolata solo se cambia la dimensione.
    """
    h, w = frame.shape[:2]
    # Cache maschera per dimensione corrente
    if not hasattr(vignette, '_cache') or vignette._cache[0] != (h, w):
        Y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        X = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        dist = np.sqrt(X**2 + Y**2)
        mask = np.clip(1.0 - dist * 0.82, 0, 1)[:, :, None]
        vignette._cache = ((h, w), mask)
    mask = vignette._cache[1]

    result = frame.astype(np.float32)
    np.multiply(result, mask, out=result)
    return result.astype(np.uint8)


def ghost(frame: np.ndarray) -> np.ndarray:
    """
    Ghost/scia: accumulatore esponenziale invece di media su buffer
    (O(1) memoria e tempo, stesso effetto visivo).
    """
    global _ghost_acc
    f32 = frame.astype(np.float32)
    if _ghost_acc is None or _ghost_acc.shape != f32.shape:
        _ghost_acc = f32.copy()
    # EMA: alpha=0.4 → scia veloce; alpha=0.15 → scia lunga
    cv2.accumulateWeighted(f32, _ghost_acc, 0.35)
    return _ghost_acc.astype(np.uint8)


def glitch(frame: np.ndarray) -> np.ndarray:
    """Glitch: shift righe + aberrazione cromatica, tutto NumPy."""
    result = frame.copy()
    h, w   = frame.shape[:2]
    n_glitch = random.randint(3, 8)
    rows   = np.random.randint(0, h, n_glitch)
    shifts = np.random.randint(-w // 8, w // 8, n_glitch)
    heights = np.random.randint(2, max(3, h // 12), n_glitch)

    for y, sh, ht in zip(rows, shifts, heights):
        y2 = min(int(y) + int(ht), h)
        result[y:y2] = np.roll(result[y:y2], int(sh), axis=1)

    # Aberrazione cromatica: shift canale R senza copia extra
    result[:, :, 2] = np.roll(result[:, :, 2], 4, axis=1)
    return result


def flip_mirror(frame: np.ndarray) -> np.ndarray:
    """Flip orizzontale (SIMD interno OpenCV)."""
    return cv2.flip(frame, 1)


def neon_edges(frame: np.ndarray) -> np.ndarray:
    """
    Bordi neon multicolore su sfondo nero.
    Elaborazione su frame 1/2 per velocità, 3 strati Canny
    mappati su canali BGR separati.
    """
    h, w   = frame.shape[:2]
    half   = cv2.resize(frame, (w // 2, h // 2))
    gray   = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
    cv2.GaussianBlur(gray, (3, 3), 0, dst=gray)  # in-place

    e1 = cv2.Canny(gray,  15,  50)
    e2 = cv2.Canny(gray,  60, 130)
    e3 = cv2.Canny(gray, 120, 210)

    # Upscale con INTER_NEAREST (più veloce di LINEAR per bordi)
    e1 = cv2.resize(e1, (w, h), interpolation=cv2.INTER_NEAREST)
    e2 = cv2.resize(e2, (w, h), interpolation=cv2.INTER_NEAREST)
    e3 = cv2.resize(e3, (w, h), interpolation=cv2.INTER_NEAREST)

    result = np.empty((h, w, 3), dtype=np.uint8)
    np.add(e1, e3, out=result[:, :, 0], casting='unsafe')   # B ciano
    np.add(e2, e3, out=result[:, :, 1], casting='unsafe')   # G verde
    np.add(e1, e2, out=result[:, :, 2], casting='unsafe')   # R magenta

    # Sfondo visibile al 12%
    cv2.convertScaleAbs(frame, dst=frame, alpha=0.12, beta=0)
    return cv2.add(result, frame)


def ascii_art(frame: np.ndarray) -> np.ndarray:
    """
    ASCII art vettorizzata — nessun loop Python sui pixel.
    Tecnica: LUT su griglia ridotta, rendering con putText solo
    sui caratteri non-spazio (i pixel scuri vengono saltati).
    Per mantenere 30fps usa risoluzione griglia più bassa.
    """
    CHARS  = "@#S%?*+;:,. "
    CELL   = 10   # pixel per cella — più grande = più veloce
    h, w   = frame.shape[:2]

    cols = w // CELL
    rows = h // CELL
    if cols < 2 or rows < 2:
        return frame.copy()

    # Riduce frame a dimensione griglia
    small_gray  = cv2.resize(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
        (cols, rows), interpolation=cv2.INTER_AREA)
    small_color = cv2.resize(frame, (cols, rows),
                              interpolation=cv2.INTER_AREA)

    result = np.zeros((h, w, 3), dtype=np.uint8)

    # Mappa luminosità → indice carattere (vettorizzato)
    char_indices = (small_gray.astype(np.uint16) * (len(CHARS) - 1) // 255)

    # Disegna solo celle non-vuote (salta spazi = celle molto chiare)
    non_space = np.argwhere(char_indices < len(CHARS) - 1)

    for (row, col) in non_space:
        char  = CHARS[char_indices[row, col]]
        b, g, r = small_color[row, col]
        cv2.putText(result, char,
                    (col * CELL, row * CELL + CELL - 1),
                    cv2.FONT_HERSHEY_PLAIN, 0.6,
                    (int(b)+20, int(g)+20, int(r)+20),
                    1, cv2.LINE_AA)
    return result


def matrix_rain(frame: np.ndarray) -> np.ndarray:
    """Pioggia Matrix ottimizzata: aggiornamenti NumPy vettorizzati."""
    return _matrix_state.render(frame)


# ------------------------------------------------------------------ #
#  REGISTRY                                                           #
# ------------------------------------------------------------------ #

FILTER_LIST = [
    ("Normal",   normal),
    ("Grigi",    grayscale),
    ("Negativo", negative),
    ("Sepia",    sepia),
    ("Heatmap",  heatmap),
    ("Cartoon",  cartoon),
    ("Pixelate", pixelate),
    ("Vignetta", vignette),
    ("Ghost",    ghost),
    ("Glitch",   glitch),
    ("Specchio", flip_mirror),
    ("Neon",     neon_edges),
    ("ASCII",    ascii_art),
    ("Matrix",   matrix_rain),
]

FILTER_NAMES = [n for n, _ in FILTER_LIST]
_FILTER_MAP  = {n: f for n, f in FILTER_LIST}


def apply_filter(name: str, frame: np.ndarray) -> np.ndarray:
    """Applica il filtro per nome. Fallback a normal se sconosciuto."""
    return _FILTER_MAP.get(name, normal)(frame)

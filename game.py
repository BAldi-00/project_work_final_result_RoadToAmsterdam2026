"""
game.py — Nose Pong: paddle sinistro controllato dal naso (Haar Cascade).
Nessuna dipendenza esterna oltre a OpenCV e NumPy.
"""

import cv2
import numpy as np
import random
import time

PADDLE_W  = 13
PADDLE_H  = 78
BALL_R    = 9
WIN_SCORE = 7
FONT      = cv2.FONT_HERSHEY_SIMPLEX
C_PLAYER  = (0, 255, 180)
C_CPU     = (0, 120, 255)
C_BALL    = (255, 255, 255)
C_NET     = (35, 35, 35)
C_HUD     = (0, 255, 180)
C_WIN     = (0, 220, 255)


class _Ball:
    def __init__(self, fw: int, fh: int):
        self.fw = fw; self.fh = fh
        self.reset()

    def reset(self):
        self.x  = float(self.fw // 2)
        self.y  = float(self.fh // 2)
        angle   = random.uniform(-30, 30)
        sign    = random.choice([-1, 1])
        speed   = self.fw * 0.007
        rad     = np.radians(angle)
        self.vx = sign  * speed * np.cos(rad)
        self.vy = speed * np.sin(rad)
        self._max_speed = self.fw * 0.016

    def update(self, dt: float):
        self.x += self.vx * dt * 60
        self.y += self.vy * dt * 60
        if self.y - BALL_R <= 0:
            self.y  = float(BALL_R)
            self.vy = abs(self.vy)
        elif self.y + BALL_R >= self.fh:
            self.y  = float(self.fh - BALL_R)
            self.vy = -abs(self.vy)

    def accelerate(self, rel: float):
        self.vx = np.clip(self.vx * 1.07, -self._max_speed, self._max_speed)
        self.vy = np.clip(self.vy + rel * 2.2,
                          -self._max_speed, self._max_speed)


class NosePong:
    def __init__(self):
        self._fw = self._fh = 0
        self._ball    = None
        self._py_p    = 0.0   # paddle giocatore
        self._py_cpu  = 0.0   # paddle CPU
        self._sc_p    = 0
        self._sc_cpu  = 0
        self._state   = "ready"  # ready|playing|scored|won
        self._msg     = ""
        self._msg_t   = 0.0
        self._last_t  = time.perf_counter()

    def start(self):
        self._sc_p = self._sc_cpu = 0
        self._state = "playing"
        if self._ball:
            self._ball.reset()

    def update(self, frame: np.ndarray, faces: list) -> np.ndarray:
        fh, fw = frame.shape[:2]
        if fw != self._fw or fh != self._fh:
            self._fw = fw; self._fh = fh
            self._py_p   = fh / 2
            self._py_cpu = fh / 2
            self._ball   = _Ball(fw, fh)

        now = time.perf_counter()
        dt  = min(now - self._last_t, 0.05)
        self._last_t = now

        # Sfondo scuro in-place
        result = frame.copy()
        result[:] = (result.astype(np.float32) * 0.22).astype(np.uint8)

        # Rete
        for ny in range(0, fh, 18):
            cv2.rectangle(result, (fw//2-2, ny), (fw//2+2, ny+9), C_NET, -1)

        # Logica
        self._move_player(faces)
        if   self._state == "playing":
            self._cpu_ai(dt)
            self._physics(dt)
        elif self._state == "scored":
            if now - self._msg_t > 1.6:
                self._state = "playing"
                self._ball.reset()
        elif self._state == "ready":
            self._draw_ready(result)
        elif self._state == "won":
            self._draw_won(result)

        self._draw_paddles(result)
        self._draw_ball(result)
        self._draw_score(result)
        self._draw_nose(result, faces)

        # Messaggio punto
        if self._state == "scored":
            self._draw_center_text(result, self._msg, 1.1, C_WIN)

        return result

    # ---- logica ----

    def _move_player(self, faces):
        if faces:
            x, y, w, h = faces[0]
            ny = float(y + int(h * 0.65))
            self._py_p += (ny - self._py_p) * 0.38
        self._py_p = float(np.clip(self._py_p,
                                    PADDLE_H//2, self._fh - PADDLE_H//2))

    def _cpu_ai(self, dt):
        diff  = self._ball.y - self._py_cpu
        speed = self._fh * 0.52 * dt
        self._py_cpu += np.clip(diff, -speed, speed) * 0.90
        self._py_cpu  = float(np.clip(self._py_cpu,
                                       PADDLE_H//2, self._fh - PADDLE_H//2))

    def _physics(self, dt):
        b = self._ball
        b.update(dt)
        px_l = PADDLE_W + 8
        px_r = self._fw - PADDLE_W - 8

        # Collisione paddle giocatore
        if (b.x - BALL_R <= px_l + PADDLE_W and
                b.x >= px_l and
                abs(b.y - self._py_p) < PADDLE_H//2 + BALL_R):
            b.x  = float(px_l + PADDLE_W + BALL_R + 1)
            b.vx = abs(b.vx)
            b.accelerate((b.y - self._py_p) / (PADDLE_H/2))

        # Collisione paddle CPU
        if (b.x + BALL_R >= px_r and
                b.x <= px_r + PADDLE_W and
                abs(b.y - self._py_cpu) < PADDLE_H//2 + BALL_R):
            b.x  = float(px_r - BALL_R - 1)
            b.vx = -abs(b.vx)
            b.accelerate((b.y - self._py_cpu) / (PADDLE_H/2))

        if b.x < 0:
            self._sc_cpu += 1
            self._state   = "scored"
            self._msg     = "Punto CPU"
            self._msg_t   = time.perf_counter()
        elif b.x > self._fw:
            self._sc_p += 1
            self._state  = "scored"
            self._msg    = "Punto!"
            self._msg_t  = time.perf_counter()

        if self._sc_p   >= WIN_SCORE:
            self._state = "won"; self._msg = "HAI VINTO!"
        elif self._sc_cpu >= WIN_SCORE:
            self._state = "won"; self._msg = "CPU vince..."

    # ---- disegno ----

    def _draw_paddles(self, f):
        hh = PADDLE_H // 2
        x1 = 8
        y1 = int(self._py_p) - hh
        cv2.rectangle(f, (x1, y1), (x1+PADDLE_W, y1+PADDLE_H), C_PLAYER, -1)
        x2 = self._fw - PADDLE_W - 8
        y2 = int(self._py_cpu) - hh
        cv2.rectangle(f, (x2, y2), (x2+PADDLE_W, y2+PADDLE_H), C_CPU, -1)

    def _draw_ball(self, f):
        if self._state in ("playing", "scored"):
            cv2.circle(f, (int(self._ball.x), int(self._ball.y)),
                       BALL_R, C_BALL, -1)

    def _draw_score(self, f):
        fw = self._fw
        cv2.putText(f, str(self._sc_p),   (fw//2-55, 48),
                    FONT, 1.7, C_HUD,  3, cv2.LINE_AA)
        cv2.putText(f, str(self._sc_cpu), (fw//2+28, 48),
                    FONT, 1.7, C_CPU,  3, cv2.LINE_AA)

    def _draw_ready(self, f):
        self._draw_center_text(f, "NOSE PONG", 2.0, C_WIN, offset=-40)
        self._draw_center_text(f, "Muovi il naso per giocare", 0.7, C_HUD, offset=20)
        self._draw_center_text(f, "G per iniziare", 0.65, C_HUD, offset=55)

    def _draw_won(self, f):
        self._draw_center_text(f, self._msg, 2.0, C_WIN, offset=-20)
        self._draw_center_text(f, "G per rigiocare", 0.7, C_HUD, offset=40)

    def _draw_center_text(self, f, text, scale, color, offset=0):
        fh, fw = f.shape[:2]
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, 2)
        cv2.putText(f, text, ((fw-tw)//2, fh//2 + offset),
                    FONT, scale, color, 2, cv2.LINE_AA)

    def _draw_nose(self, f, faces):
        if faces:
            x, y, w, h = faces[0]
            nx = x + w//2
            ny = y + int(h*0.65)
            cv2.circle(f, (nx, ny), 5, (0, 255, 255), -1)

    @property
    def state(self): return self._state


pong = NosePong()

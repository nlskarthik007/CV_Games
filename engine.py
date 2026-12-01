import json
import math
import os
import random
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

W, H = 1280, 720
MODELS_DIR = "models"
SCORES_PATH = "arcade_scores.json"

MODEL_URLS = {
    "face": (
        os.path.join(MODELS_DIR, "face_landmarker.task"),
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    ),
    "pose": (
        os.path.join(MODELS_DIR, "pose_landmarker_lite.task"),
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    ),
    "hand": (
        os.path.join(MODELS_DIR, "hand_landmarker.task"),
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    ),
}

# Tactical Neon Palette (BGR)
C_GREEN = (110, 255, 90)
C_CYAN = (255, 225, 45)
C_MAGENTA = (220, 70, 255)
C_AMBER = (0, 195, 255)
C_RED = (55, 55, 255)
C_GOLD = (40, 215, 255)
C_WHITE = (242, 248, 255)
C_DIM = (120, 136, 158)
C_DARK = (12, 16, 24)


class ModelHub:
    """Lazy-loads MediaPipe Tasks bundles and guarantees monotonic VIDEO timestamps."""

    def __init__(self):
        os.makedirs(MODELS_DIR, exist_ok=True)
        self._detectors = {}
        self._last_ts = {"face": 0, "pose": 0, "hand": 0}

    def _ensure_file(self, key):
        path, url = MODEL_URLS[key]
        if not os.path.exists(path):
            print(f"[ModelHub] Downloading {os.path.basename(path)}...")
            urllib.request.urlretrieve(url, path)
        return path

    def preload(self, keys):
        for k in keys:
            if k not in self._detectors:
                path = self._ensure_file(k)
                if k == "face":
                    self._detectors[k] = vision.FaceLandmarker.create_from_options(
                        vision.FaceLandmarkerOptions(
                            base_options=python.BaseOptions(model_asset_path=path),
                            output_face_blendshapes=True,
                            num_faces=2,
                            running_mode=vision.RunningMode.VIDEO,
                        )
                    )
                elif k == "pose":
                    self._detectors[k] = vision.PoseLandmarker.create_from_options(
                        vision.PoseLandmarkerOptions(
                            base_options=python.BaseOptions(model_asset_path=path),
                            num_poses=1,
                            running_mode=vision.RunningMode.VIDEO,
                        )
                    )
                elif k == "hand":
                    self._detectors[k] = vision.HandLandmarker.create_from_options(
                        vision.HandLandmarkerOptions(
                            base_options=python.BaseOptions(model_asset_path=path),
                            num_hands=2,
                            running_mode=vision.RunningMode.VIDEO,
                        )
                    )

    def detect(self, key, mp_img, ts_ms):
        if key not in self._detectors:
            self.preload([key])
        safe_ts = max(self._last_ts[key] + 1, int(ts_ms))
        self._last_ts[key] = safe_ts
        return self._detectors[key].detect_for_video(mp_img, safe_ts)

    def close(self):
        for det in self._detectors.values():
            try:
                det.close()
            except Exception:
                pass


class ScoreStore:
    def __init__(self, path=SCORES_PATH):
        self.path = path
        self.data = self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return {}
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    def top(self, game_id, limit=5):
        return self.data.get(game_id, [])[:limit]

    def record(self, game_id, name, score, lower_is_better=False):
        board = self.data.get(game_id, [])
        board.append({"name": name, "score": score})
        board.sort(key=lambda x: x["score"], reverse=not lower_is_better)
        self.data[game_id] = board[:5]
        self._save()
        return self.data[game_id]

    def best_label(self, game_id, fmt="${:,}"):
        board = self.top(game_id, 1)
        if not board:
            return "NO RECORD"
        val = board[0]["score"]
        try:
            return f"{board[0]['name']} ({fmt.format(val)})"
        except Exception:
            return f"{board[0]['name']} ({val})"


class Particle:
    def __init__(self, x, y, vx, vy, color, size=4, life=0.6, target=None, gravity=240.0):
        self.x, self.y = float(x), float(y)
        self.vx, self.vy = float(vx), float(vy)
        self.color = color
        self.size = size
        self.life = life
        self.max_life = life
        self.target = target
        self.gravity = gravity

    def update(self, dt):
        if self.target is not None:
            tx, ty = self.target
            self.vx += (tx - self.x) * 4.8 * dt
            self.vy += (ty - self.y) * 4.8 * dt
            self.vx *= 0.91
            self.vy *= 0.91
        else:
            self.vy += self.gravity * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.life -= dt
        return self.life > 0


class FloatingText:
    def __init__(self, x, y, text, color, scale=0.85, life=0.8):
        self.x, self.y = float(x), float(y)
        self.text = text
        self.color = color
        self.scale = scale
        self.life = life

    def update(self, dt):
        self.y -= 62.0 * dt
        self.life -= dt
        return self.life > 0


class FXLayer:
    def __init__(self):
        self.particles = []
        self.popups = []

    def clear(self):
        self.particles.clear()
        self.popups.clear()

    def burst(self, x, y, color, count=14, speed=220.0, size=4, life=0.55, target=None):
        for _ in range(count):
            ang = random.uniform(0, math.tau)
            spd = random.uniform(speed * 0.35, speed)
            self.particles.append(
                Particle(x, y, math.cos(ang) * spd, math.sin(ang) * spd, color, size, life, target=target)
            )

    def popup(self, x, y, text, color, scale=0.85, life=0.8):
        self.popups.append(FloatingText(x, y, text, color, scale, life))

    def step_and_draw(self, canvas, glow, dt):
        h, w = canvas.shape[:2]
        alive_p = []
        for p in self.particles:
            if p.update(dt):
                alive_p.append(p)
                px, py = int(p.x), int(p.y)
                if 0 <= px < w and 0 <= py < h:
                    r = max(1, int(p.size * (p.life / p.max_life)))
                    cv2.circle(canvas, (px, py), r, C_WHITE, -1)
                    cv2.circle(glow, (px, py), r + 3, p.color, -1)
        self.particles = alive_p

        alive_t = []
        for ft in self.popups:
            if ft.update(dt):
                alive_t.append(ft)
                cv2.putText(
                    canvas, ft.text, (int(ft.x), int(ft.y)),
                    cv2.FONT_HERSHEY_DUPLEX, ft.scale, ft.color, 2, cv2.LINE_AA
                )
        self.popups = alive_t


def build_vignette_mask(w=W, h=H):
    kx = cv2.getGaussianKernel(w, w * 0.44)
    ky = cv2.getGaussianKernel(h, h * 0.44)
    mask = ky @ kx.T
    mask = mask / mask.max()
    mask = np.clip(0.36 + 0.64 * mask, 0.0, 1.0)
    return mask[:, :, None].astype(np.float32)


def draw_chamfer_panel(img, glow, x1, y1, x2, y2, border_color, alpha=0.76, cut=14):
    h, w = img.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))
    if x2 <= x1 + cut * 2 or y2 <= y1 + cut * 2:
        return

    pts = np.array([
        [x1 + cut, y1], [x2 - cut, y1],
        [x2, y1 + cut], [x2, y2 - cut],
        [x2 - cut, y2], [x1 + cut, y2],
        [x1, y2 - cut], [x1, y1 + cut],
    ], dtype=np.int32)

    roi = img[y1:y2 + 1, x1:x2 + 1]
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts - np.array([x1, y1])], 255)
    dark = np.full_like(roi, C_DARK)
    blended = cv2.addWeighted(roi, 1.0 - alpha, dark, alpha, 0)
    roi[mask == 255] = blended[mask == 255]

    dim_col = tuple(int(c * 0.45) for c in border_color)
    cv2.polylines(img, [pts], True, dim_col, 1, cv2.LINE_AA)
    cv2.polylines(glow, [pts], True, tuple(int(c * 0.35) for c in border_color), 2, cv2.LINE_AA)
    for i in (0, 2, 4, 6):
        cv2.line(img, tuple(pts[i - 1]), tuple(pts[i]), border_color, 2, cv2.LINE_AA)
        cv2.line(glow, tuple(pts[i - 1]), tuple(pts[i]), border_color, 2, cv2.LINE_AA)


def put_centered(img, text, cx, y, scale, color, thickness=2, font=cv2.FONT_HERSHEY_DUPLEX, glow=None):
    (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
    x = int(cx - tw * 0.5)
    cv2.putText(img, text, (x, int(y)), font, scale, color, thickness, cv2.LINE_AA)
    if glow is not None:
        cv2.putText(glow, text, (x, int(y)), font, scale, color, thickness + 2, cv2.LINE_AA)


def apply_bloom(canvas, glow):
    small = cv2.resize(glow, (W // 2, H // 2), interpolation=cv2.INTER_LINEAR)
    small = cv2.GaussianBlur(small, (17, 17), 0)
    return cv2.add(canvas, cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR))


def apply_glitch(frame, intensity=12):
    h, _ = frame.shape[:2]
    b, g, r = cv2.split(frame)
    shift = random.randint(4, intensity)
    out = cv2.merge([np.roll(b, -shift, axis=1), g, np.roll(r, shift, axis=1)])
    for _ in range(4):
        sy = random.randint(0, h - 24)
        sh = random.randint(6, 18)
        out[sy:sy + sh] = np.roll(out[sy:sy + sh], random.randint(-26, 26), axis=1)
    return out


def draw_game_topbar(canvas, glow, title, accent, right_text="[ESC] ARCADE HUB  |  [F] FULLSCREEN"):
    draw_chamfer_panel(canvas, glow, 8, 8, W - 8, 56, accent, alpha=0.84, cut=10)
    cv2.putText(canvas, f"// {title}", (26, 39), cv2.FONT_HERSHEY_DUPLEX, 0.76, accent, 2, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(canvas, right_text, (W - tw - 26, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_DIM, 1, cv2.LINE_AA)


class BaseGame:
    game_id = "base"
    title = "BASE GAME"
    tag = "1P"
    sensors = []
    accent = C_CYAN
    blurb = ""
    controls = "SPACE: Start"
    score_fmt = "{}"
    lower_is_better = False

    def __init__(self, scores: ScoreStore):
        self.scores = scores
        self.fx = FXLayer()
        self.state = "READY"

    def enter(self):
        self.state = "READY"
        self.fx.clear()

    def on_key(self, key, now):
        pass

    def update(self, raw_frame, mp_img, canvas, glow, models: ModelHub, ts_ms, dt, now):
        raise NotImplementedError
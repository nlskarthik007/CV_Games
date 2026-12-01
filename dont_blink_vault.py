from collections import deque
import json
import math
import os
import random
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

FACE_MODEL_PATH = "face_landmarker.task"
POSE_MODEL_PATH = "pose_landmarker_lite.task"
LEADERBOARD_PATH = "vault_leaderboard.json"

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

# --- Game & Stricter Red-Mode Sensor Tuning ---
TARGET_W, TARGET_H = 1280, 720
ROUND_DURATION = 35.0
BLINK_THRESHOLD = 0.42       # Baseline-adjusted blink score (stricter)
MOVE_THRESHOLD = 0.16        # Max single-joint drift in shoulder-width units
WATCH_GRACE_SEC = 0.30       # Tighter settle window after red eye locks on
BLINK_CONFIRM_FRAMES = 2     # Catches fast blinks cleanly
MOVE_CONFIRM_FRAMES = 3      # Filters single-frame pose noise
FACE_LOST_MAX_FRAMES = 8     # Anti-cheat: hiding face during RED triggers alarm
POSE_EMA_ALPHA = 0.55        # Smoothing factor for pose landmarks

# --- Cyberpunk Tactical Palette (BGR) ---
C_GREEN = (110, 255, 90)
C_CYAN = (255, 225, 45)
C_AMBER = (0, 195, 255)
C_RED = (55, 55, 255)
C_GOLD = (40, 215, 255)
C_WHITE = (242, 248, 255)
C_DIM = (110, 125, 145)
C_DARK = (12, 16, 24)


def ensure_models():
    for path, url in [(FACE_MODEL_PATH, FACE_MODEL_URL), (POSE_MODEL_PATH, POSE_MODEL_URL)]:
        if not os.path.exists(path):
            print(f"Downloading {path}...")
            urllib.request.urlretrieve(url, path)


def load_leaderboard():
    if not os.path.exists(LEADERBOARD_PATH):
        return []
    try:
        with open(LEADERBOARD_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_score(name, score):
    board = load_leaderboard()
    board.append({"name": name, "score": int(score)})
    board = sorted(board, key=lambda x: x["score"], reverse=True)[:5]
    with open(LEADERBOARD_PATH, "w", encoding="utf-8") as f:
        json.dump(board, f, indent=2)
    return board


class Particle:
    def __init__(self, x, y, vx, vy, color, size, life, target=None):
        self.x = float(x)
        self.y = float(y)
        self.vx = float(vx)
        self.vy = float(vy)
        self.color = color
        self.size = size
        self.life = life
        self.max_life = life
        self.target = target

    def update(self, dt):
        if self.target is not None:
            tx, ty = self.target
            self.vx += (tx - self.x) * 4.8 * dt
            self.vy += (ty - self.y) * 4.8 * dt
            self.vx *= 0.91
            self.vy *= 0.91
        else:
            self.vy += 260.0 * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.life -= dt
        return self.life > 0


class FloatingText:
    def __init__(self, x, y, text, color, scale=0.85, life=0.8):
        self.x = float(x)
        self.y = float(y)
        self.text = text
        self.color = color
        self.scale = scale
        self.life = life

    def update(self, dt):
        self.y -= 65.0 * dt
        self.life -= dt
        return self.life > 0


def build_vignette_mask(w, h):
    kx = cv2.getGaussianKernel(w, w * 0.44)
    ky = cv2.getGaussianKernel(h, h * 0.44)
    mask = ky @ kx.T
    mask = mask / mask.max()
    mask = np.clip(0.35 + 0.65 * mask, 0.0, 1.0)
    return mask[:, :, None].astype(np.float32)


def draw_chamfer_panel(img, glow, x1, y1, x2, y2, border_color, alpha=0.74, cut=14):
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 + cut * 2 or y2 <= y1 + cut * 2:
        return

    pts = np.array([
        [x1 + cut, y1],
        [x2 - cut, y1],
        [x2, y1 + cut],
        [x2, y2 - cut],
        [x2 - cut, y2],
        [x1 + cut, y2],
        [x1, y2 - cut],
        [x1, y1 + cut],
    ], dtype=np.int32)

    roi = img[y1:y2 + 1, x1:x2 + 1]
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    local_pts = pts - np.array([x1, y1])
    cv2.fillPoly(mask, [local_pts], 255)

    dark = np.full_like(roi, C_DARK)
    blended = cv2.addWeighted(roi, 1.0 - alpha, dark, alpha, 0)
    roi[mask == 255] = blended[mask == 255]

    dim_col = tuple(int(c * 0.45) for c in border_color)
    cv2.polylines(img, [pts], True, dim_col, 1, cv2.LINE_AA)
    cv2.polylines(glow, [pts], True, tuple(int(c * 0.35) for c in border_color), 2, cv2.LINE_AA)

    for i in (0, 2, 4, 6):
        p_a = tuple(pts[i - 1])
        p_b = tuple(pts[i])
        cv2.line(img, p_a, p_b, border_color, 2, cv2.LINE_AA)
        cv2.line(glow, p_a, p_b, border_color, 2, cv2.LINE_AA)


def draw_tactical_chrome(canvas, glow, w, h, now, fps, frame_idx, accent):
    for y in range(190, h - 120, 24):
        tick_len = 14 if (y % 72 == 0) else 6
        cv2.line(canvas, (10, y), (10 + tick_len, y), (65, 80, 95), 1)
        cv2.line(canvas, (w - 10 - tick_len, y), (w - 10, y), (65, 80, 95), 1)

    b = 26
    for (cx, cy, dx, dy) in [(12, 12, 1, 1), (w - 12, 12, -1, 1), (12, h - 12, 1, -1), (w - 12, h - 12, -1, -1)]:
        cv2.line(canvas, (cx, cy), (cx + dx * b, cy), accent, 2)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * b), accent, 2)

    if int(now * 2.5) % 2 == 0:
        cv2.circle(canvas, (30, 28), 5, C_RED, -1, cv2.LINE_AA)
        cv2.circle(glow, (30, 28), 7, C_RED, -1, cv2.LINE_AA)
    cv2.putText(canvas, f"REC // SEC-VAULT-09  |  FPS: {fps:04.1f}  |  FRM: {frame_idx:06d}",
                (44, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.44, C_DIM, 1, cv2.LINE_AA)


def draw_cyber_eye(canvas, glow, cx, cy, phase, pupil_offset_x, lid_open, now):
    if phase == "WATCH":
        core_col = C_RED
        ring_col = (100, 100, 255)
    elif phase == "WARNING":
        core_col = C_AMBER
        ring_col = (90, 235, 255)
    else:
        core_col = C_GREEN
        ring_col = (150, 255, 130)

    cv2.ellipse(canvas, (cx, cy), (176, 70), 0, 0, 360, (18, 22, 32), -1)
    cv2.ellipse(canvas, (cx, cy), (176, 70), 0, 0, 360, (85, 100, 120), 2, cv2.LINE_AA)
    cv2.ellipse(glow, (cx, cy), (176, 70), 0, 0, 360, tuple(int(c * 0.45) for c in core_col), 3, cv2.LINE_AA)

    for side in (-1, 1):
        sx = cx + side * 195
        cv2.line(canvas, (sx, cy - 18), (sx + side * 14, cy), ring_col, 2, cv2.LINE_AA)
        cv2.line(canvas, (sx, cy + 18), (sx + side * 14, cy), ring_col, 2, cv2.LINE_AA)
        cv2.line(glow, (sx, cy - 18), (sx + side * 14, cy), core_col, 2, cv2.LINE_AA)
        cv2.line(glow, (sx, cy + 18), (sx + side * 14, cy), core_col, 2, cv2.LINE_AA)

    open_ry = max(6, int(54 * lid_open))
    cv2.ellipse(canvas, (cx, cy), (150, open_ry), 0, 0, 360, (24, 30, 42), -1)

    px = int(cx + pupil_offset_x)
    py = cy

    spin_a = now * (5.5 if phase == "WATCH" else 1.5)
    spin_b = -now * 2.4
    for i in range(12):
        ang = spin_a + i * (math.pi / 6.0)
        x1, y1 = int(px + math.cos(ang) * 34), int(py + math.sin(ang) * 34)
        x2, y2 = int(px + math.cos(ang) * 48), int(py + math.sin(ang) * 48)
        if abs(y1 - cy) < open_ry and abs(y2 - cy) < open_ry:
            cv2.line(canvas, (x1, y1), (x2, y2), ring_col, 2, cv2.LINE_AA)
            cv2.line(glow, (x1, y1), (x2, y2), core_col, 2, cv2.LINE_AA)

    for deg in range(0, 360, 90):
        d = int(math.degrees(spin_b)) + deg
        cv2.ellipse(canvas, (px, py), (54, min(54, open_ry)), 0, d, d + 35, ring_col, 1, cv2.LINE_AA)

    iris_r = min(38, open_ry + 4)
    cv2.circle(canvas, (px, py), iris_r, core_col, -1, cv2.LINE_AA)
    cv2.circle(glow, (px, py), iris_r + 3, core_col, 4, cv2.LINE_AA)
    cv2.circle(canvas, (px, py), max(4, int(iris_r * 0.44)), (8, 10, 16), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px - 9, py - 9), 5, C_WHITE, -1, cv2.LINE_AA)

    top_y, bot_y = cy - open_ry, cy + open_ry
    cv2.rectangle(canvas, (cx - 180, cy - 78), (cx + 180, top_y), C_DARK, -1)
    cv2.rectangle(canvas, (cx - 180, bot_y), (cx + 180, cy + 78), C_DARK, -1)
    cv2.line(canvas, (cx - 152, top_y), (cx + 152, top_y), ring_col, 2)
    cv2.line(canvas, (cx - 152, bot_y), (cx + 152, bot_y), ring_col, 2)
    return (px, py)


def draw_biometric_widget(canvas, glow, x, y, w, h, history, value, threshold, color, title, unit_tag):
    draw_chamfer_panel(canvas, glow, x, y, x + w, y + h, color, alpha=0.78, cut=12)

    ratio = min(1.35, value / max(1e-5, threshold))
    danger = value > threshold
    active_col = C_RED if danger else color

    cv2.putText(canvas, title, (x + 14, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_WHITE, 1, cv2.LINE_AA)
    val_txt = f"{unit_tag}: {value:.2f} / {threshold:.2f}"
    cv2.putText(canvas, val_txt, (x + w - 160, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, active_col, 1, cv2.LINE_AA)

    gx1, gy1, gx2, gy2 = x + 14, y + 32, x + w - 14, y + h - 30
    cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (18, 24, 34), -1)
    cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (48, 60, 76), 1)

    th_y = int(gy2 - (gy2 - gy1) * 0.74)
    for dx in range(gx1 + 2, gx2 - 4, 10):
        cv2.line(canvas, (dx, th_y), (min(dx + 5, gx2), th_y), (40, 45, 190), 1)

    if len(history) >= 2:
        pts = []
        n = len(history)
        span_x = gx2 - gx1
        span_y = gy2 - gy1
        for i, v in enumerate(history):
            px = int(gx1 + (i / max(1, n - 1)) * span_x)
            norm_v = min(1.0, (v / max(1e-5, threshold)) * 0.74)
            py = int(gy2 - norm_v * span_y)
            pts.append([px, py])
        poly = np.array(pts, dtype=np.int32)
        cv2.polylines(canvas, [poly], False, active_col, 2, cv2.LINE_AA)
        cv2.polylines(glow, [poly], False, active_col, 2, cv2.LINE_AA)

    bx, by, bw, bh = x + 14, y + h - 22, w - 28, 11
    segs = 20
    seg_w = (bw - (segs - 1) * 3) // segs
    filled = int(round(min(1.0, ratio) * segs))
    for i in range(segs):
        sx = bx + i * (seg_w + 3)
        if i < filled:
            sc = C_RED if i >= segs - 4 else color
            cv2.rectangle(canvas, (sx, by), (sx + seg_w, by + bh), sc, -1)
            cv2.rectangle(glow, (sx, by), (sx + seg_w, by + bh), sc, -1)
        else:
            cv2.rectangle(canvas, (sx, by), (sx + seg_w, by + bh), (34, 42, 54), -1)


def draw_face_hud(canvas, glow, eye_centers, face_bbox, color, status_tag, now):
    if face_bbox is not None:
        x1, y1, x2, y2 = face_bbox
        c = 18
        for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(canvas, (px, py), (px + dx * c, py), color, 2, cv2.LINE_AA)
            cv2.line(canvas, (px, py), (px, py + dy * c), color, 2, cv2.LINE_AA)
            cv2.line(glow, (px, py), (px + dx * c, py), color, 2, cv2.LINE_AA)
            cv2.line(glow, (px, py), (px, py + dy * c), color, 2, cv2.LINE_AA)
        cv2.putText(canvas, status_tag, (x1, max(185, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

    rot = int((now * 120) % 360)
    for ex, ey, er in eye_centers:
        r = max(14, int(er))
        for start_deg in (0, 90, 180, 270):
            cv2.ellipse(canvas, (ex, ey), (r, r), 0, start_deg + rot, start_deg + rot + 42, color, 2, cv2.LINE_AA)
            cv2.ellipse(glow, (ex, ey), (r, r), 0, start_deg + rot, start_deg + rot + 42, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, (ex, ey), 2, C_WHITE, -1)


def draw_ghost_anchor(canvas, anchor, w, h):
    for a, b in [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]:
        if a in anchor and b in anchor:
            pa = (int(anchor[a][0] * w), int(anchor[a][1] * h))
            pb = (int(anchor[b][0] * w), int(anchor[b][1] * h))
            cv2.line(canvas, pa, pb, (80, 80, 160), 1, cv2.LINE_AA)
    for pt in anchor.values():
        px, py = int(pt[0] * w), int(pt[1] * h)
        cv2.circle(canvas, (px, py), 4, (90, 90, 190), 1, cv2.LINE_AA)


def apply_glitch(frame, intensity=14):
    h, _ = frame.shape[:2]
    b, g, r = cv2.split(frame)
    shift = random.randint(5, intensity)
    out = cv2.merge([np.roll(b, -shift, axis=1), g, np.roll(r, shift, axis=1)])
    for _ in range(5):
        sy = random.randint(0, h - 24)
        sh = random.randint(6, 20)
        out[sy:sy + sh] = np.roll(out[sy:sy + sh], random.randint(-30, 30), axis=1)
    return out


def main():
    ensure_models()

    face_landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
            output_face_blendshapes=True,
            num_faces=1,
            running_mode=vision.RunningMode.VIDEO,
        )
    )
    pose_landmarker = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
            num_poses=1,
            running_mode=vision.RunningMode.VIDEO,
        )
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_H)

    win_name = "DON'T BLINK: SECURITY VAULT // TACTICAL HUD"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    fullscreen = False

    state = "ATTRACT"
    phase = "LOOT"
    phase_start = 0.0
    phase_dur = 3.0
    look_dir = -1

    pupil_offset_x = 0.0
    lid_open = 1.0

    game_start = 0.0
    score = 0.0
    combo = 1.0
    alarms = 0
    blink_frames = 0
    move_frames = 0
    face_lost_frames = 0
    agent_counter = len(load_leaderboard()) + 1
    last_player_name = ""

    pose_smooth = {}
    prev_wrists = None
    freeze_anchor = {}
    alarm_flash_until = 0.0
    alarm_reason = ""
    cooldown_until = 0.0

    open_eye_samples = deque(maxlen=45)
    blink_hist = deque([0.0] * 60, maxlen=60)
    move_hist = deque([0.0] * 60, maxlen=60)

    particles = []
    popups = []
    vignette = build_vignette_mask(TARGET_W, TARGET_H)

    start_ts = time.perf_counter()
    prev_time = start_ts
    fps_ema = 30.0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        if frame.shape[1] != TARGET_W or frame.shape[0] != TARGET_H:
            frame = cv2.resize(frame, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
        h, w = TARGET_H, TARGET_W

        now = time.perf_counter()
        dt = min(0.05, max(0.001, now - prev_time))
        prev_time = now
        fps_ema = fps_ema * 0.9 + (1.0 / dt) * 0.1
        frame_idx += 1
        ts_ms = int((now - start_ts) * 1000) + 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        face_res = face_landmarker.detect_for_video(mp_img, ts_ms)
        pose_res = pose_landmarker.detect_for_video(mp_img, ts_ms)

        canvas = (frame.astype(np.float32) * vignette * 0.72).astype(np.uint8)
        canvas[::4, :, :] = (canvas[::4, :, :] * 0.86).astype(np.uint8)
        glow = np.zeros_like(canvas)

        # --- Face & Auto-Calibrated Blink Extraction ---
        raw_blink = 0.0
        face_detected = False
        eye_centers = []
        face_bbox = None

        if face_res.face_blendshapes:
            face_detected = True
            bs = {c.category_name: c.score for c in face_res.face_blendshapes[0]}
            bl = bs.get("eyeBlinkLeft", 0.0)
            br = bs.get("eyeBlinkRight", 0.0)
            avg_b = 0.5 * (bl + br)
            max_b = max(bl, br)
            raw_blink = 0.6 * avg_b + 0.4 * max_b

            # Sample resting open-eye baseline outside WATCH phase
            if state != "PLAYING" or phase != "WATCH":
                open_eye_samples.append(raw_blink)

        blink_baseline = (
            min(0.22, float(np.percentile(open_eye_samples, 20)))
            if len(open_eye_samples) >= 10 else 0.0
        )
        blink_score = max(0.0, raw_blink - blink_baseline)

        if face_res.face_landmarks:
            flm = face_res.face_landmarks[0]
            xs = [p.x * w for p in flm]
            ys = [p.y * h for p in flm]
            pad = 16
            face_bbox = (
                max(10, int(min(xs)) - pad),
                max(175, int(min(ys)) - pad),
                min(w - 10, int(max(xs)) + pad),
                min(h - 10, int(max(ys)) + pad),
            )
            for a, b in [(33, 133), (362, 263)]:
                ex = int((flm[a].x + flm[b].x) * 0.5 * w)
                ey = int((flm[a].y + flm[b].y) * 0.5 * h)
                er = math.hypot((flm[a].x - flm[b].x) * w, (flm[a].y - flm[b].y) * h) * 0.72
                eye_centers.append((ex, ey, er))

        # --- Pose Extraction with EMA Smoothing & Shoulder-Width Scale ---
        pose_map = {}
        wrist_speed = 0.0
        wrist_pixels = []
        body_scale = 0.22

        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks[0]
            tracked_ids = [0, 11, 12, 13, 14, 15, 16]
            for i in tracked_ids:
                vis = lm[i].visibility if lm[i].visibility is not None else 1.0
                if vis > 0.65:
                    raw_pt = np.array([lm[i].x, lm[i].y], dtype=np.float32)
                    if i in pose_smooth:
                        pose_smooth[i] = POSE_EMA_ALPHA * raw_pt + (1.0 - POSE_EMA_ALPHA) * pose_smooth[i]
                    else:
                        pose_smooth[i] = raw_pt
                    pose_map[i] = pose_smooth[i]
                elif i in pose_smooth:
                    del pose_smooth[i]

            if 11 in pose_map and 12 in pose_map:
                sw = float(np.linalg.norm(pose_map[11] - pose_map[12]))
                body_scale = max(0.10, min(0.50, sw))

            if 15 in pose_map and 16 in pose_map:
                wrists = np.stack([pose_map[15], pose_map[16]], axis=0)
                wrist_pixels = [
                    (int(pose_map[15][0] * w), int(pose_map[15][1] * h)),
                    (int(pose_map[16][0] * w), int(pose_map[16][1] * h)),
                ]
                if prev_wrists is not None:
                    wrist_speed = float(np.linalg.norm(wrists - prev_wrists, axis=1).sum())
                prev_wrists = wrists
            else:
                prev_wrists = None

            skel_col = C_GOLD if (state == "PLAYING" and phase == "LOOT" and combo >= 2.0) else (
                C_GREEN if phase == "LOOT" else (C_AMBER if phase == "WARNING" else C_RED)
            )
            for a, b in [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]:
                if a in pose_map and b in pose_map:
                    pa = (int(pose_map[a][0] * w), int(pose_map[a][1] * h))
                    pb = (int(pose_map[b][0] * w), int(pose_map[b][1] * h))
                    cv2.line(canvas, pa, pb, C_WHITE, 2, cv2.LINE_AA)
                    cv2.line(glow, pa, pb, skel_col, 6, cv2.LINE_AA)
            for jid in (11, 12, 13, 14, 15, 16):
                if jid in pose_map:
                    jx, jy = int(pose_map[jid][0] * w), int(pose_map[jid][1] * h)
                    cv2.circle(canvas, (jx, jy), 6, skel_col, 2, cv2.LINE_AA)
                    cv2.circle(canvas, (jx, jy), 2, C_WHITE, -1)
                    if jid in (15, 16):
                        cv2.circle(glow, (jx, jy), 14, skel_col, 2, cv2.LINE_AA)
        else:
            pose_smooth.clear()
            prev_wrists = None

        accent_col = C_CYAN if state != "PLAYING" else (
            C_GREEN if phase == "LOOT" else (C_AMBER if phase == "WARNING" else C_RED)
        )

        draw_chamfer_panel(canvas, glow, 8, 8, w - 8, 166, accent_col, alpha=0.84, cut=18)
        draw_tactical_chrome(canvas, glow, w, h, now, fps_ema, frame_idx, accent_col)

        move_delta = 0.0

        # --- State Machine ---
        if state == "ATTRACT":
            target_px = math.sin(now * 1.8) * 68.0
            pupil_offset_x += (target_px - pupil_offset_x) * min(1.0, dt * 8.0)
            lid_open += (1.0 - lid_open) * min(1.0, dt * 8.0)
            draw_cyber_eye(canvas, glow, w // 2, 86, "LOOT", pupil_offset_x, lid_open, now)
            draw_face_hud(canvas, glow, eye_centers, face_bbox, C_CYAN, "BIO-SCAN // STANDBY", now)

            draw_chamfer_panel(canvas, glow, w // 2 - 405, 192, w // 2 + 405, 412, C_CYAN, alpha=0.76, cut=20)
            cv2.putText(canvas, "DON'T BLINK // VAULT HEIST", (w // 2 - 335, 252),
                        cv2.FONT_HERSHEY_DUPLEX, 1.32, C_CYAN, 3, cv2.LINE_AA)
            cv2.putText(glow, "DON'T BLINK // VAULT HEIST", (w // 2 - 335, 252),
                        cv2.FONT_HERSHEY_DUPLEX, 1.32, C_CYAN, 5, cv2.LINE_AA)

            cv2.putText(canvas, "[01] GREEN EYE  >>  PUMP HANDS TO SIPHON GOLD (UP TO 3.0x)", (w // 2 - 340, 304),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.66, C_GREEN, 2, cv2.LINE_AA)
            cv2.putText(canvas, "[02] RED EYE    >>  FREEZE BODY & HOLD BLINK LOCK", (w // 2 - 340, 338),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.66, C_RED, 2, cv2.LINE_AA)

            pulse = 0.55 + 0.45 * math.sin(now * 5.0)
            p_col = tuple(int(c * pulse) for c in C_WHITE)
            cv2.putText(canvas, ">> PRESS [SPACE] TO INITIATE 35s BREACH <<", (w // 2 - 285, 388),
                        cv2.FONT_HERSHEY_DUPLEX, 0.78, p_col, 2, cv2.LINE_AA)

            board = load_leaderboard()
            if board:
                draw_chamfer_panel(canvas, glow, w // 2 - 270, 436, w // 2 + 270, 682, C_GOLD, alpha=0.80, cut=18)
                cv2.putText(canvas, "TOP 5 VAULT BREACHERS", (w // 2 - 165, 474),
                            cv2.FONT_HERSHEY_DUPLEX, 0.78, C_GOLD, 2, cv2.LINE_AA)
                for idx, entry in enumerate(board):
                    row_col = C_GOLD if idx == 0 else C_WHITE
                    line = f"0{idx + 1} // {entry['name']:<10}  ${entry['score']:,}"
                    cv2.putText(canvas, line, (w // 2 - 205, 518 + idx * 33),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.74, row_col, 2, cv2.LINE_AA)

        elif state == "PLAYING":
            elapsed = now - game_start
            remaining = max(0.0, ROUND_DURATION - elapsed)

            if remaining <= 0.0:
                state = "GAMEOVER"
                last_player_name = f"AGENT-{agent_counter:02d}"
                agent_counter += 1
                save_score(last_player_name, score)
            else:
                p_elapsed = now - phase_start
                if p_elapsed >= phase_dur:
                    phase_start = now
                    if phase == "LOOT":
                        phase = "WARNING"
                        phase_dur = 0.80
                    elif phase == "WARNING":
                        phase = "WATCH"
                        phase_dur = random.uniform(2.5, 4.0)
                        freeze_anchor = {k: v.copy() for k, v in pose_map.items()}
                        blink_frames = 0
                        move_frames = 0
                        face_lost_frames = 0
                        combo = 1.0
                    elif phase == "WATCH":
                        phase = "LOOT"
                        phase_dur = random.uniform(2.4, 3.8)
                        look_dir = random.choice([-1, 1])

                target_px = 0.0 if phase == "WATCH" else (look_dir * 22.0 if phase == "WARNING" else look_dir * 72.0)
                target_lid = 0.70 if phase == "WARNING" else 1.0
                pupil_offset_x += (target_px - pupil_offset_x) * min(1.0, dt * 12.0)
                lid_open += (target_lid - lid_open) * min(1.0, dt * 10.0)
                eye_pos = draw_cyber_eye(canvas, glow, w // 2, 86, phase, pupil_offset_x, lid_open, now)

                cv2.rectangle(glow, (4, 4), (w - 4, h - 4), accent_col, 5)

                if phase == "LOOT":
                    blink_frames = 0
                    move_frames = 0
                    face_lost_frames = 0
                    if wrist_speed > 0.015:
                        combo = min(3.0, combo + dt * 0.85)
                        gained = wrist_speed * 2600.0 * combo
                        score += gained
                        for wx, wy in wrist_pixels:
                            for _ in range(2):
                                particles.append(Particle(
                                    wx + random.randint(-10, 10),
                                    wy + random.randint(-10, 10),
                                    random.uniform(-160, 160),
                                    random.uniform(-220, -40),
                                    C_GOLD if combo < 2.2 else C_CYAN,
                                    random.randint(3, 6),
                                    random.uniform(0.45, 0.72),
                                    target=(155, 85),
                                ))
                        if random.random() < 0.22 and wrist_pixels:
                            wx, wy = random.choice(wrist_pixels)
                            popups.append(FloatingText(wx - 30, wy - 20, f"+${int(gained)}", C_GOLD, 0.72, 0.65))
                    else:
                        combo = max(1.0, combo - dt * 1.2)
                    banner = f"SIPHONING GOLD // {combo:.1f}x MULTIPLIER"
                    draw_face_hud(canvas, glow, eye_centers, face_bbox, C_CYAN, "ID: INTRUDER // UNDETECTED", now)

                elif phase == "WARNING":
                    banner = "ALERT // SCANNER ROTATING TO TARGET"
                    draw_face_hud(canvas, glow, eye_centers, face_bbox, C_AMBER, "BIO-LOCK // ACQUIRING...", now)

                else:
                    # Horizontal laser scanner sweep
                    sweep_y = int(175 + ((math.sin(now * 7.2) + 1.0) * 0.5) * (h - 320))
                    cv2.line(canvas, (14, sweep_y), (w - 14, sweep_y), (170, 170, 255), 1)
                    cv2.line(glow, (14, sweep_y), (w - 14, sweep_y), C_RED, 4)

                    for ex, ey, _ in eye_centers:
                        cv2.line(glow, eye_pos, (ex, ey), C_RED, 5, cv2.LINE_AA)
                        cv2.line(canvas, eye_pos, (ex, ey), (190, 190, 255), 1, cv2.LINE_AA)

                    if p_elapsed < WATCH_GRACE_SEC:
                        banner = "LOCKING BIOMETRICS // HOLD STILL"
                        freeze_anchor = {k: v.copy() for k, v in pose_map.items()}
                        blink_frames = 0
                        move_frames = 0
                        face_lost_frames = 0
                        draw_face_hud(canvas, glow, eye_centers, face_bbox, C_AMBER, "BIO-LOCK // CALIBRATING", now)
                    else:
                        banner = "LOCKED // FREEZE & DO NOT BLINK"
                        draw_ghost_anchor(canvas, freeze_anchor, w, h)
                        draw_face_hud(canvas, glow, eye_centers, face_bbox, C_RED, "BIO-LOCK // ARMED", now)

                        # Peak single-joint displacement normalized by shoulder width
                        worst_joint = None
                        joint_deltas = {}
                        for k in pose_map:
                            if k in freeze_anchor:
                                joint_deltas[k] = float(np.linalg.norm(pose_map[k] - freeze_anchor[k])) / body_scale
                        if joint_deltas:
                            worst_joint, move_delta = max(joint_deltas.items(), key=lambda kv: kv[1])
                            # Highlight joint approaching or exceeding motion limit
                            if move_delta > MOVE_THRESHOLD * 0.70 and worst_joint in pose_map:
                                jx, jy = int(pose_map[worst_joint][0] * w), int(pose_map[worst_joint][1] * h)
                                cv2.circle(canvas, (jx, jy), 18, C_RED, 2, cv2.LINE_AA)
                                cv2.circle(glow, (jx, jy), 22, C_RED, 3, cv2.LINE_AA)
                        elif pose_map:
                            freeze_anchor = {k: v.copy() for k, v in pose_map.items()}

                        blink_frames = blink_frames + 1 if (face_detected and blink_score > BLINK_THRESHOLD) else 0
                        move_frames = move_frames + 1 if (move_delta > MOVE_THRESHOLD) else 0
                        face_lost_frames = face_lost_frames + 1 if not face_detected else 0

                        if now > cooldown_until:
                            triggered = False
                            if blink_frames >= BLINK_CONFIRM_FRAMES:
                                alarm_reason = "ERR_BLINK // -25% LOOT"
                                triggered = True
                            elif move_frames >= MOVE_CONFIRM_FRAMES:
                                alarm_reason = "ERR_MOTION // -25% LOOT"
                                triggered = True
                            elif face_lost_frames >= FACE_LOST_MAX_FRAMES:
                                alarm_reason = "ERR_FACE_HIDDEN // -25% LOOT"
                                triggered = True

                            if triggered:
                                alarms += 1
                                lost = int(score * 0.25)
                                score *= 0.75
                                alarm_flash_until = now + 1.05
                                cooldown_until = now + 1.35
                                blink_frames = 0
                                move_frames = 0
                                face_lost_frames = 0
                                popups.append(FloatingText(w // 2 - 90, h // 2 - 50, f"-${lost:,}", C_RED, 1.3, 1.0))
                                freeze_anchor = {k: v.copy() for k, v in pose_map.items()}

                draw_chamfer_panel(canvas, glow, w // 2 - 265, 174, w // 2 + 265, 218, accent_col, alpha=0.76, cut=10)
                cv2.putText(canvas, banner, (w // 2 - 225, 203),
                            cv2.FONT_HERSHEY_DUPLEX, 0.72, accent_col, 2, cv2.LINE_AA)

                cv2.putText(canvas, f"${int(score):,}", (36, 102),
                            cv2.FONT_HERSHEY_DUPLEX, 1.55, C_GOLD, 3, cv2.LINE_AA)
                cv2.putText(glow, f"${int(score):,}", (36, 102),
                            cv2.FONT_HERSHEY_DUPLEX, 1.55, C_GOLD, 5, cv2.LINE_AA)
                cv2.putText(canvas, f"ALARMS: {alarms:02d}   //   MULT: {combo:.1f}x", (38, 142),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, C_WHITE, 1, cv2.LINE_AA)

                t_col = C_CYAN if remaining > 8.0 else C_RED
                cv2.putText(canvas, f"T-{remaining:04.1f}s", (w - 275, 100),
                            cv2.FONT_HERSHEY_DUPLEX, 1.42, t_col, 3, cv2.LINE_AA)
                bar_w = 240
                rem_ratio = remaining / ROUND_DURATION
                cv2.rectangle(canvas, (w - 275, 122), (w - 35, 136), (32, 38, 50), -1)
                cv2.rectangle(canvas, (w - 275, 122), (w - 275 + int(bar_w * rem_ratio), 136), t_col, -1)
                cv2.rectangle(glow, (w - 275, 122), (w - 275 + int(bar_w * rem_ratio), 136), t_col, -1)

                blink_hist.append(blink_score)
                move_hist.append(move_delta)

                draw_biometric_widget(
                    canvas, glow, 22, h - 134, 370, 114,
                    blink_hist, blink_score, BLINK_THRESHOLD, C_CYAN, "OPTIC BLINK TELEMETRY", "BLINK"
                )
                draw_biometric_widget(
                    canvas, glow, w - 392, h - 134, 370, 114,
                    move_hist, move_delta, MOVE_THRESHOLD, C_GREEN, "PEAK JOINT DRIFT (SW)", "DRIFT"
                )

        elif state == "GAMEOVER":
            draw_cyber_eye(canvas, glow, w // 2, 86, "WATCH", 0.0, 1.0, now)
            draw_chamfer_panel(canvas, glow, w // 2 - 340, 200, w // 2 + 340, 585, C_GOLD, alpha=0.84, cut=24)

            cv2.putText(canvas, "BREACH COMPLETE", (w // 2 - 205, 268),
                        cv2.FONT_HERSHEY_DUPLEX, 1.3, C_GOLD, 3, cv2.LINE_AA)
            cv2.putText(glow, "BREACH COMPLETE", (w // 2 - 205, 268),
                        cv2.FONT_HERSHEY_DUPLEX, 1.3, C_GOLD, 5, cv2.LINE_AA)

            cv2.putText(canvas, f"AGENT ID    ::  {last_player_name}", (w // 2 - 220, 336),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.86, C_CYAN, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"TOTAL LOOT  ::  ${int(score):,}", (w // 2 - 220, 402),
                        cv2.FONT_HERSHEY_DUPLEX, 1.15, C_GREEN, 3, cv2.LINE_AA)
            cv2.putText(canvas, f"ALARMS      ::  {alarms:02d}", (w // 2 - 220, 460),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.84, C_RED, 2, cv2.LINE_AA)
            cv2.putText(canvas, "[SPACE] NEXT CHALLENGER   |   [R] LEADERBOARD", (w // 2 - 275, 540),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.66, C_WHITE, 2, cv2.LINE_AA)

        # --- Particles & Floating Text ---
        alive_particles = []
        for p in particles:
            if p.update(dt):
                alive_particles.append(p)
                px, py = int(p.x), int(p.y)
                if 0 <= px < w and 0 <= py < h:
                    r = max(1, int(p.size * (p.life / p.max_life)))
                    cv2.circle(canvas, (px, py), r, C_WHITE, -1)
                    cv2.circle(glow, (px, py), r + 3, p.color, -1)
        particles = alive_particles

        alive_popups = []
        for ft in popups:
            if ft.update(dt):
                alive_popups.append(ft)
                cv2.putText(canvas, ft.text, (int(ft.x), int(ft.y)),
                            cv2.FONT_HERSHEY_DUPLEX, ft.scale, ft.color, 2, cv2.LINE_AA)
        popups = alive_popups

        # --- Half-Res Additive Neon Bloom ---
        small_glow = cv2.resize(glow, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        small_glow = cv2.GaussianBlur(small_glow, (17, 17), 0)
        canvas = cv2.add(canvas, cv2.resize(small_glow, (w, h), interpolation=cv2.INTER_LINEAR))

        # --- Alarm Glitch & Camera Shake ---
        if state == "PLAYING" and now < alarm_flash_until:
            canvas = apply_glitch(canvas, intensity=14)
            M = np.float32([[1, 0, random.randint(-12, 12)], [0, 1, random.randint(-10, 10)]])
            canvas = cv2.warpAffine(canvas, M, (w, h))
            red_tint = np.full_like(canvas, (0, 0, 210))
            canvas = cv2.addWeighted(canvas, 0.74, red_tint, 0.26, 0)
            cv2.putText(canvas, alarm_reason, (w // 2 - 275, h // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 1.25, C_WHITE, 3, cv2.LINE_AA)

        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("f"):
            fullscreen = not fullscreen
            prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, prop)
        elif key == ord(" "):
            if state in ("ATTRACT", "GAMEOVER"):
                state = "PLAYING"
                phase = "LOOT"
                phase_start = now
                phase_dur = 3.0
                game_start = now
                score = 0.0
                combo = 1.0
                alarms = 0
                blink_frames = 0
                move_frames = 0
                face_lost_frames = 0
                freeze_anchor = {}
                alarm_flash_until = 0.0
                blink_hist.clear()
                blink_hist.extend([0.0] * 60)
                move_hist.clear()
                move_hist.extend([0.0] * 60)
                particles.clear()
                popups.clear()
        elif key == ord("r"):
            state = "ATTRACT"

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
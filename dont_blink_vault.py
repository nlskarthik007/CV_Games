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

ROUND_DURATION = 35.0
BLINK_THRESHOLD = 0.48
MOVE_THRESHOLD = 0.032

# Colors (BGR)
C_GREEN = (120, 255, 80)
C_CYAN = (255, 225, 60)
C_AMBER = (0, 195, 255)
C_RED = (55, 55, 255)
C_GOLD = (40, 215, 255)
C_WHITE = (245, 248, 255)
C_DARK = (16, 18, 26)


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
            dx, dy = tx - self.x, ty - self.y
            self.vx += dx * 4.5 * dt
            self.vy += dy * 4.5 * dt
            self.vx *= 0.92
            self.vy *= 0.92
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
        self.max_life = life

    def update(self, dt):
        self.y -= 65.0 * dt
        self.life -= dt
        return self.life > 0


def build_vignette_mask(w, h):
    kx = cv2.getGaussianKernel(w, w * 0.42)
    ky = cv2.getGaussianKernel(h, h * 0.42)
    mask = ky @ kx.T
    mask = mask / mask.max()
    mask = np.clip(0.38 + 0.62 * mask, 0.0, 1.0)
    return mask[:, :, None].astype(np.float32)


def draw_glass_panel(img, x1, y1, x2, y2, border_color, alpha=0.68, corner=14):
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    dark = np.full_like(roi, C_DARK)
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1.0 - alpha, dark, alpha, 0)

    # Tech corner brackets
    cv2.rectangle(img, (x1, y1), (x2, y2), tuple(int(c * 0.45) for c in border_color), 1)
    t = 2
    # Top-left
    cv2.line(img, (x1, y1), (x1 + corner, y1), border_color, t)
    cv2.line(img, (x1, y1), (x1, y1 + corner), border_color, t)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - corner, y1), border_color, t)
    cv2.line(img, (x2, y1), (x2, y1 + corner), border_color, t)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + corner, y2), border_color, t)
    cv2.line(img, (x1, y2), (x1, y2 - corner), border_color, t)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - corner, y2), border_color, t)
    cv2.line(img, (x2, y2), (x2, y2 - corner), border_color, t)


def draw_cyber_eye(canvas, glow, cx, cy, phase, pupil_offset_x, lid_open, now):
    # Color palette by phase
    if phase == "WATCH":
        core_col = C_RED
        ring_col = (90, 90, 255)
    elif phase == "WARNING":
        core_col = C_AMBER
        ring_col = (80, 230, 255)
    else:
        core_col = C_GREEN
        ring_col = (160, 255, 130)

    # Mechanical outer housing
    cv2.ellipse(canvas, (cx, cy), (168, 72), 0, 0, 360, (24, 26, 36), -1)
    cv2.ellipse(canvas, (cx, cy), (168, 72), 0, 0, 360, (90, 100, 120), 2)
    cv2.ellipse(glow, (cx, cy), (168, 72), 0, 0, 360, tuple(int(c * 0.45) for c in core_col), 3)

    # Sclera (dark tech visor style)
    open_ry = max(6, int(56 * lid_open))
    cv2.ellipse(canvas, (cx, cy), (146, open_ry), 0, 0, 360, (32, 38, 48), -1)

    px = int(cx + pupil_offset_x)
    py = cy

    # Rotating mechanical aperture ticks
    spin = now * (4.5 if phase == "WATCH" else 1.4)
    for i in range(12):
        ang = spin + i * (math.pi / 6.0)
        r1, r2 = 34, 46
        x1, y1 = int(px + math.cos(ang) * r1), int(py + math.sin(ang) * r1)
        x2, y2 = int(px + math.cos(ang) * r2), int(py + math.sin(ang) * r2)
        if abs(y1 - cy) < open_ry and abs(y2 - cy) < open_ry:
            cv2.line(canvas, (x1, y1), (x2, y2), ring_col, 2, cv2.LINE_AA)
            cv2.line(glow, (x1, y1), (x2, y2), core_col, 2, cv2.LINE_AA)

    # Iris & Pupil
    iris_r = min(40, open_ry + 4)
    cv2.circle(canvas, (px, py), iris_r, core_col, -1, cv2.LINE_AA)
    cv2.circle(glow, (px, py), iris_r + 3, core_col, 4, cv2.LINE_AA)
    cv2.circle(canvas, (px, py), max(4, int(iris_r * 0.45)), (10, 10, 16), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px - 10, py - 9), 5, C_WHITE, -1, cv2.LINE_AA)

    # Eyelid shutters
    shutter_y_top = cy - open_ry
    shutter_y_bot = cy + open_ry
    cv2.rectangle(canvas, (cx - 175, cy - 82), (cx + 175, shutter_y_top), C_DARK, -1)
    cv2.rectangle(canvas, (cx - 175, shutter_y_bot), (cx + 175, cy + 82), C_DARK, -1)
    cv2.line(canvas, (cx - 150, shutter_y_top), (cx + 150, shutter_y_top), ring_col, 2)
    cv2.line(canvas, (cx - 150, shutter_y_bot), (cx + 150, shutter_y_bot), ring_col, 2)
    return (px, py)


def draw_segmented_meter(canvas, glow, x, y, w, h, ratio, color, label, segments=16):
    ratio = max(0.0, min(1.0, ratio))
    cv2.putText(canvas, label, (x, y - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_WHITE, 1, cv2.LINE_AA)
    seg_w = (w - (segments - 1) * 4) // segments
    filled = int(round(ratio * segments))
    for i in range(segments):
        sx = x + i * (seg_w + 4)
        if i < filled:
            c = C_RED if i >= segments - 4 else color
            cv2.rectangle(canvas, (sx, y), (sx + seg_w, y + h), c, -1)
            cv2.rectangle(glow, (sx, y), (sx + seg_w, y + h), c, -1)
        else:
            cv2.rectangle(canvas, (sx, y), (sx + seg_w, y + h), (42, 46, 58), -1)


def draw_eye_reticle(canvas, glow, cx, cy, r, color, now):
    r = max(14, int(r))
    # Corner arcs
    rot = int((now * 110) % 360)
    for start_deg in (0, 90, 180, 270):
        cv2.ellipse(canvas, (cx, cy), (r, r), 0, start_deg + rot, start_deg + rot + 45, color, 2, cv2.LINE_AA)
        cv2.ellipse(glow, (cx, cy), (r, r), 0, start_deg + rot, start_deg + rot + 45, color, 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 2, color, -1)


def apply_glitch(frame, intensity=10):
    h, w = frame.shape[:2]
    b, g, r = cv2.split(frame)
    shift = random.randint(4, intensity)
    r_shifted = np.roll(r, shift, axis=1)
    b_shifted = np.roll(b, -shift, axis=1)
    out = cv2.merge([b_shifted, g, r_shifted])

    # Horizontal slice tears
    for _ in range(4):
        sy = random.randint(0, h - 25)
        sh = random.randint(6, 20)
        dx = random.randint(-28, 28)
        out[sy:sy + sh] = np.roll(out[sy:sy + sh], dx, axis=1)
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
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    win_name = "DON'T BLINK: SECURITY VAULT"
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
    agent_counter = len(load_leaderboard()) + 1
    last_player_name = ""

    prev_wrists = None
    freeze_anchor = None
    alarm_flash_until = 0.0
    alarm_reason = ""
    cooldown_until = 0.0

    particles = []
    popups = []
    vignette = None

    start_ts = time.perf_counter()
    prev_time = start_ts

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        if vignette is None or vignette.shape[0] != h or vignette.shape[1] != w:
            vignette = build_vignette_mask(w, h)

        now = time.perf_counter()
        dt = min(0.05, max(0.001, now - prev_time))
        prev_time = now
        ts_ms = int((now - start_ts) * 1000) + 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        face_res = face_landmarker.detect_for_video(mp_img, ts_ms)
        pose_res = pose_landmarker.detect_for_video(mp_img, ts_ms)

        # Cinematic dark vignette base
        canvas = (frame.astype(np.float32) * vignette * 0.78).astype(np.uint8)
        # Subtle scanlines every 4 rows
        canvas[::4, :, :] = (canvas[::4, :, :] * 0.88).astype(np.uint8)
        glow = np.zeros_like(canvas)

        # --- Face & Eye Extraction ---
        blink_score = 0.0
        face_detected = False
        eye_centers = []
        if face_res.face_blendshapes:
            face_detected = True
            bs = {c.category_name: c.score for c in face_res.face_blendshapes[0]}
            blink_score = max(bs.get("eyeBlinkLeft", 0.0), bs.get("eyeBlinkRight", 0.0))

        if face_res.face_landmarks:
            flm = face_res.face_landmarks[0]
            # Left eye (33, 133), Right eye (362, 263)
            for a, b in [(33, 133), (362, 263)]:
                ex = int((flm[a].x + flm[b].x) * 0.5 * w)
                ey = int((flm[a].y + flm[b].y) * 0.5 * h)
                er = math.hypot((flm[a].x - flm[b].x) * w, (flm[a].y - flm[b].y) * h) * 0.72
                eye_centers.append((ex, ey, er))

        # --- Pose & Wrist Extraction ---
        pose_pts = None
        wrist_speed = 0.0
        wrist_pixels = []
        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks[0]
            tracked_ids = [0, 11, 12, 13, 14, 15, 16]
            pose_pts = np.array([[lm[i].x, lm[i].y] for i in tracked_ids], dtype=np.float32)

            wrists = np.array([[lm[15].x, lm[15].y], [lm[16].x, lm[16].y]], dtype=np.float32)
            wrist_pixels = [(int(lm[15].x * w), int(lm[15].y * h)), (int(lm[16].x * w), int(lm[16].y * h))]
            if prev_wrists is not None:
                wrist_speed = float(np.linalg.norm(wrists - prev_wrists, axis=1).sum())
            prev_wrists = wrists

            # Neon cyber-skeleton overlay
            skel_col = C_GOLD if (state == "PLAYING" and phase == "LOOT" and combo >= 2.0) else (
                C_GREEN if phase == "LOOT" else (C_AMBER if phase == "WARNING" else C_RED)
            )
            for a, b in [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]:
                pa = (int(lm[a].x * w), int(lm[a].y * h))
                pb = (int(lm[b].x * w), int(lm[b].y * h))
                cv2.line(canvas, pa, pb, C_WHITE, 2, cv2.LINE_AA)
                cv2.line(glow, pa, pb, skel_col, 7, cv2.LINE_AA)
            for wx, wy in wrist_pixels:
                cv2.circle(canvas, (wx, wy), 8, C_WHITE, -1, cv2.LINE_AA)
                cv2.circle(glow, (wx, wy), 15, skel_col, -1, cv2.LINE_AA)

        # Top header bar
        draw_glass_panel(canvas, 0, 0, w, 168, C_CYAN if state != "PLAYING" else (
            C_GREEN if phase == "LOOT" else (C_AMBER if phase == "WARNING" else C_RED)
        ), alpha=0.82, corner=24)

        # --- State Machine ---
        if state == "ATTRACT":
            target_px = math.sin(now * 1.8) * 68.0
            pupil_offset_x += (target_px - pupil_offset_x) * min(1.0, dt * 8.0)
            lid_open += (1.0 - lid_open) * min(1.0, dt * 8.0)
            draw_cyber_eye(canvas, glow, w // 2, 84, "LOOT", pupil_offset_x, lid_open, now)

            # Title Card
            draw_glass_panel(canvas, w // 2 - 390, 195, w // 2 + 390, 415, C_CYAN, alpha=0.72, corner=20)
            cv2.putText(canvas, "DON'T BLINK: VAULT HEIST", (w // 2 - 335, 255),
                        cv2.FONT_HERSHEY_DUPLEX, 1.35, C_CYAN, 3, cv2.LINE_AA)
            cv2.putText(glow, "DON'T BLINK: VAULT HEIST", (w // 2 - 335, 255),
                        cv2.FONT_HERSHEY_DUPLEX, 1.35, C_CYAN, 5, cv2.LINE_AA)

            cv2.putText(canvas, "GREEN EYE  >>  WAVE HANDS TO STEAL GOLD", (w // 2 - 295, 308),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.78, C_GREEN, 2, cv2.LINE_AA)
            cv2.putText(canvas, "RED EYE    >>  FREEZE & DO NOT BLINK!", (w // 2 - 295, 344),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.78, C_RED, 2, cv2.LINE_AA)

            # Pulsing start prompt
            pulse = 0.6 + 0.4 * math.sin(now * 5.0)
            p_col = tuple(int(c * pulse) for c in C_WHITE)
            cv2.putText(canvas, "PRESS [SPACE] TO START 35s HEIST", (w // 2 - 250, 392),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85, p_col, 2, cv2.LINE_AA)

            board = load_leaderboard()
            if board:
                draw_glass_panel(canvas, w // 2 - 260, 440, w // 2 + 260, 675, C_GOLD, alpha=0.78, corner=18)
                cv2.putText(canvas, "STALL TOP 5 LEADERBOARD", (w // 2 - 178, 478),
                            cv2.FONT_HERSHEY_DUPLEX, 0.8, C_GOLD, 2, cv2.LINE_AA)
                for idx, entry in enumerate(board):
                    row_col = C_GOLD if idx == 0 else C_WHITE
                    line = f"#{idx + 1}   {entry['name']}      ${entry['score']:,}"
                    cv2.putText(canvas, line, (w // 2 - 190, 522 + idx * 32),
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
                        phase_dur = 0.85
                    elif phase == "WARNING":
                        phase = "WATCH"
                        phase_dur = random.uniform(2.2, 3.6)
                        freeze_anchor = pose_pts.copy() if pose_pts is not None else None
                        combo = 1.0
                    elif phase == "WATCH":
                        phase = "LOOT"
                        phase_dur = random.uniform(2.5, 4.0)
                        look_dir = random.choice([-1, 1])

                # Smooth eye animation
                target_px = 0.0 if phase == "WATCH" else (look_dir * 20.0 if phase == "WARNING" else look_dir * 72.0)
                target_lid = 0.72 if phase == "WARNING" else 1.0
                pupil_offset_x += (target_px - pupil_offset_x) * min(1.0, dt * 11.0)
                lid_open += (target_lid - lid_open) * min(1.0, dt * 10.0)
                eye_pos = draw_cyber_eye(canvas, glow, w // 2, 84, phase, pupil_offset_x, lid_open, now)

                move_delta = 0.0
                phase_col = C_GREEN if phase == "LOOT" else (C_AMBER if phase == "WARNING" else C_RED)

                # Neon perimeter frame
                cv2.rectangle(glow, (4, 4), (w - 4, h - 4), phase_col, 6)
                cv2.rectangle(canvas, (4, 4), (w - 4, h - 4), phase_col, 2)

                if phase == "LOOT":
                    if wrist_speed > 0.015:
                        combo = min(3.0, combo + dt * 0.85)
                        gained = wrist_speed * 2600.0 * combo
                        score += gained
                        # Spawn gold particles flying from wrists toward score HUD
                        for wx, wy in wrist_pixels:
                            for _ in range(2):
                                particles.append(Particle(
                                    wx + random.randint(-12, 12),
                                    wy + random.randint(-12, 12),
                                    random.uniform(-160, 160),
                                    random.uniform(-220, -40),
                                    C_GOLD if combo < 2.2 else C_CYAN,
                                    random.randint(3, 6),
                                    random.uniform(0.45, 0.75),
                                    target=(150, 60),
                                ))
                        if random.random() < 0.22 and wrist_pixels:
                            wx, wy = random.choice(wrist_pixels)
                            popups.append(FloatingText(wx - 30, wy - 20, f"+${int(gained)}", C_GOLD, 0.75, 0.65))
                    else:
                        combo = max(1.0, combo - dt * 1.2)
                    banner = f"STEAL GOLD!  {combo:.1f}x COMBO"
                elif phase == "WARNING":
                    banner = "WARNING! SCANNER ROTATING..."
                else:
                    banner = "FREEZE! DO NOT BLINK!"
                    # Laser targeting beams from cyber-eye to player's eyes
                    for ex, ey, er in eye_centers:
                        cv2.line(glow, eye_pos, (ex, ey), C_RED, 5, cv2.LINE_AA)
                        cv2.line(canvas, eye_pos, (ex, ey), (180, 180, 255), 1, cv2.LINE_AA)
                        draw_eye_reticle(canvas, glow, ex, ey, er + 6, C_RED, now)

                    if pose_pts is not None:
                        if freeze_anchor is None:
                            freeze_anchor = pose_pts.copy()
                        else:
                            move_delta = float(np.linalg.norm(pose_pts - freeze_anchor, axis=1).mean())

                    if now > cooldown_until:
                        triggered = False
                        if face_detected and blink_score > BLINK_THRESHOLD:
                            alarm_reason = "BLINK DETECTED! -25% LOOT"
                            triggered = True
                        elif move_delta > MOVE_THRESHOLD:
                            alarm_reason = "MOTION DETECTED! -25% LOOT"
                            triggered = True

                        if triggered:
                            alarms += 1
                            lost = int(score * 0.25)
                            score *= 0.75
                            alarm_flash_until = now + 1.05
                            cooldown_until = now + 1.4
                            popups.append(FloatingText(w // 2 - 90, h // 2 - 50, f"-${lost:,}", C_RED, 1.3, 1.0))
                            if pose_pts is not None:
                                freeze_anchor = pose_pts.copy()

                # Eye reticles in non-WATCH phases (cool cyan biometric lock)
                if phase != "WATCH":
                    r_col = C_AMBER if phase == "WARNING" else C_CYAN
                    for ex, ey, er in eye_centers:
                        draw_eye_reticle(canvas, glow, ex, ey, er + 4, r_col, now)

                # Phase Banner Pill
                draw_glass_panel(canvas, w // 2 - 240, 178, w // 2 + 240, 224, phase_col, alpha=0.72, corner=10)
                cv2.putText(canvas, banner, (w // 2 - 205, 210),
                            cv2.FONT_HERSHEY_DUPLEX, 0.82, phase_col, 2, cv2.LINE_AA)

                # Top-Left Loot HUD
                cv2.putText(canvas, f"${int(score):,}", (36, 76),
                            cv2.FONT_HERSHEY_DUPLEX, 1.55, C_GOLD, 3, cv2.LINE_AA)
                cv2.putText(glow, f"${int(score):,}", (36, 76),
                            cv2.FONT_HERSHEY_DUPLEX, 1.55, C_GOLD, 5, cv2.LINE_AA)
                cv2.putText(canvas, f"ALARMS: {alarms}   MULTIPLIER: {combo:.1f}x", (38, 122),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_WHITE, 2, cv2.LINE_AA)

                # Top-Right Countdown Timer + Progress Bar
                t_col = C_WHITE if remaining > 8.0 else C_RED
                cv2.putText(canvas, f"{remaining:04.1f}s", (w - 235, 78),
                            cv2.FONT_HERSHEY_DUPLEX, 1.5, t_col, 3, cv2.LINE_AA)
                bar_w = 220
                rem_ratio = remaining / ROUND_DURATION
                cv2.rectangle(canvas, (w - 255, 102), (w - 35, 118), (40, 44, 56), -1)
                cv2.rectangle(canvas, (w - 255, 102), (w - 255 + int(bar_w * rem_ratio), 118), t_col, -1)
                cv2.rectangle(glow, (w - 255, 102), (w - 255 + int(bar_w * rem_ratio), 118), t_col, -1)

                # Bottom Biometric Glass Panels
                draw_glass_panel(canvas, 24, h - 88, 330, h - 18, C_CYAN, alpha=0.72, corner=12)
                draw_segmented_meter(canvas, glow, 40, h - 50, 272, 20,
                                     blink_score / BLINK_THRESHOLD, C_CYAN, "EYELID BLINK SENSOR")

                draw_glass_panel(canvas, w - 330, h - 88, w - 24, h - 18, C_GREEN, alpha=0.72, corner=12)
                draw_segmented_meter(canvas, glow, w - 314, h - 50, 272, 20,
                                     move_delta / MOVE_THRESHOLD, C_GREEN, "BODY MOTION SENSOR")

        elif state == "GAMEOVER":
            draw_cyber_eye(canvas, glow, w // 2, 84, "WATCH", 0.0, 1.0, now)
            draw_glass_panel(canvas, w // 2 - 330, 200, w // 2 + 330, 585, C_GOLD, alpha=0.82, corner=24)

            cv2.putText(canvas, "HEIST COMPLETE", (w // 2 - 195, 268),
                        cv2.FONT_HERSHEY_DUPLEX, 1.3, C_GOLD, 3, cv2.LINE_AA)
            cv2.putText(glow, "HEIST COMPLETE", (w // 2 - 195, 268),
                        cv2.FONT_HERSHEY_DUPLEX, 1.3, C_GOLD, 5, cv2.LINE_AA)

            cv2.putText(canvas, f"AGENT TAG:  {last_player_name}", (w // 2 - 205, 335),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, C_CYAN, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"TOTAL LOOT: ${int(score):,}", (w // 2 - 220, 405),
                        cv2.FONT_HERSHEY_DUPLEX, 1.25, C_GREEN, 3, cv2.LINE_AA)
            cv2.putText(canvas, f"ALARMS TRIGGERED: {alarms}", (w // 2 - 185, 462),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, C_RED, 2, cv2.LINE_AA)
            cv2.putText(canvas, "PRESS [SPACE] FOR NEXT PLAYER  |  [R] LEADERBOARD", (w // 2 - 295, 540),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.68, C_WHITE, 2, cv2.LINE_AA)

        # --- Update & Render Particles + Popups ---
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

        # --- Fast Half-Res Additive Neon Bloom ---
        small_glow = cv2.resize(glow, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        small_glow = cv2.GaussianBlur(small_glow, (19, 19), 0)
        bloom = cv2.resize(small_glow, (w, h), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.add(canvas, bloom)

        # --- Alarm Glitch & Screen Shake ---
        if state == "PLAYING" and now < alarm_flash_until:
            canvas = apply_glitch(canvas, intensity=14)
            sx, sy = random.randint(-12, 12), random.randint(-10, 10)
            M = np.float32([[1, 0, sx], [0, 1, sy]])
            canvas = cv2.warpAffine(canvas, M, (w, h))

            red_tint = np.full_like(canvas, (0, 0, 210))
            canvas = cv2.addWeighted(canvas, 0.72, red_tint, 0.28, 0)
            cv2.putText(canvas, alarm_reason, (w // 2 - 295, h // 2),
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
                freeze_anchor = None
                alarm_flash_until = 0.0
                particles.clear()
                popups.clear()
        elif key == ord("r"):
            state = "ATTRACT"

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
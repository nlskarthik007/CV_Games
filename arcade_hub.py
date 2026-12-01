import glob
import math
import os
import random
import textwrap
import time

import cv2
import mediapipe as mp
import numpy as np

from engine import (
    C_AMBER, C_CYAN, C_DARK, C_DIM, C_GOLD, C_GREEN, C_MAGENTA, C_RED, C_WHITE,
    H, W, ModelHub, ScoreStore, apply_bloom, build_vignette_mask,
    draw_chamfer_panel, put_centered,
)
from games_face import (
    ChompBlitzGame, DontBlinkGame, HeadTowerGame, NosePictionaryGame, PokerFaceGame,
)
from games_hand_cv import (
    ColorThiefGame, CyberSlashGame, FingerSprintGame, MindReaderRPSGame,
)

WIN_NAME = "INNOVATION CENTER // CV CARNIVAL ARCADE"
LOGO_VIDEO_CANDIDATES = [
    "video_1.mp4",
    "ic_logo.mp4",
    "WhatsApp Video 2026-12-01 at 10.45.10 PM.mp4",
    os.path.join("assets", "video_1.mp4"),
]

# Retro pixel-art mascot tuning
DANCE_FPS = 7.0       # Low-FPS stepped dance & sprite animation cadence
PIXEL_SCALE = 4       # 72x66 grid * 4 -> 288x264 crisp pixel sprite
GRID_W, GRID_H = 72, 66

MASCOT_TAUNTS = {
    "dont_blink": (
        "curious",
        [
            "Don't blink? Hehe, you already blinked reading this!",
            "My red laser sees every tiny twitch. Think you can freeze?",
            "35 seconds without blinking? Good luck, champ!",
        ],
    ),
    "cyber_slash": (
        "smug",
        [
            "Careful with those fingers! One red bomb and boom!",
            "Got ninja reflexes? Let's see you top the board!",
            "Slice the gold, dodge the red. Easy... right?",
        ],
    ),
    "chomp_blitz": (
        "laugh",
        [
            "Chomping imaginary snacks in front of everyone? Love it!",
            "Watch out for red bombs unless you like brain freeze!",
            "Fastest jaw in the booth wins. Ready, set, chomp!",
        ],
    ),
    "poker_face": (
        "mischievous",
        [
            "Bet you giggle in 5 seconds once the fish-eye warp hits!",
            "Raise your eyebrows to warp your friend's face. Do it!",
            "Trying to keep a straight face? You're already smiling!",
        ],
    ),
    "color_thief": (
        "excited",
        [
            "Quick! Borrow your friend's shoe if it matches the color!",
            "First to 5 wins! Hope you wore something bright today!",
            "Anything in the booth counts. Go, go, go!",
        ],
    ),
    "mind_reader_rps": (
        "smug",
        [
            "My Markov brain already guesses you'll throw Rock first!",
            "Can you outsmart an AI in Best-of-7? Let's find out!",
            "I'm learning your habits already... try to surprise me!",
        ],
    ),
    "nose_pictionary": (
        "laugh",
        [
            "Drawing masterpieces with your nose? Peak engineering!",
            "Lift your eyebrows to raise the pen. Don't get dizzy!",
            "If your teammate can't guess it, blame the nose-artist!",
        ],
    ),
    "finger_sprint": (
        "excited",
        [
            "Let's see if those two fingers beat campus Wi-Fi speed!",
            "Alternate index and middle! Don't trip on the track!",
            "100-meter dash on a tabletop. Stretch those knuckles!",
        ],
    ),
    "head_tower": (
        "mischievous",
        [
            "One tiny sneeze and that neon tower goes timber!",
            "Tilt your head to balance! Gravity loves a good prank.",
            "How tall can you stack before physics humbles you?",
        ],
    ),
}


def alpha_blit(dst, src_bgr, src_alpha, cx, cy):
    """Alpha-blends src_bgr (H,W,3) with src_alpha (H,W) float32 [0..1] centered at (cx, cy)."""
    sh, sw = src_bgr.shape[:2]
    dh, dw = dst.shape[:2]
    x1 = int(cx - sw // 2)
    y1 = int(cy - sh // 2)
    x2, y2 = x1 + sw, y1 + sh

    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(dw, x2), min(dh, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return

    sx1, sy1 = cx1 - x1, cy1 - y1
    sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)

    roi = dst[cy1:cy2, cx1:cx2].astype(np.float32)
    fg = src_bgr[sy1:sy2, sx1:sx2].astype(np.float32)
    a = src_alpha[sy1:sy2, sx1:sx2, None]
    dst[cy1:cy2, cx1:cx2] = np.clip(fg * a + roi * (1.0 - a), 0, 255).astype(np.uint8)


class PixelLogoSprite:
    """Preloads the IC logo video at low FPS and downsamples it to crisp pixel-art frames."""

    def __init__(self, sprite_size=36, target_fps=DANCE_FPS):
        self.size = sprite_size
        self.fps = target_fps
        self.frames_bgr = []
        self.frames_alpha = []
        self._load_video()

    def _find_video_path(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        for rel in LOGO_VIDEO_CANDIDATES:
            for candidate in (rel, os.path.join(base_dir, rel)):
                if os.path.exists(candidate):
                    return candidate
        # Fallback: first .mp4 in the repo folder
        mp4s = sorted(glob.glob(os.path.join(base_dir, "*.mp4")))
        return mp4s[0] if mp4s else None

    def _load_video(self):
        path = self._find_video_path()
        if not path:
            print("[IC Mascot] Logo video not found — using pixel-art fallback emblem.")
            return

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / self.fps)))
        self.fps = src_fps / step

        crop_box = None
        radial_mask = None
        idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step != 0:
                idx += 1
                continue
            idx += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if crop_box is None:
                _, thresh = cv2.threshold(gray, 26, 255, cv2.THRESH_BINARY)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
                contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    main_c = max(contours, key=cv2.contourArea)
                    x, y, bw, bh = cv2.boundingRect(main_c)
                    cx, cy = x + bw // 2, y + bh // 2
                    side = int(max(bw, bh) * 1.06)
                else:
                    fh, fw = gray.shape
                    cx, cy, side = fw // 2, fh // 2, int(min(fw, fh) * 0.8)
                crop_box = (cx, cy, side)

                yy, xx = np.mgrid[0:self.size, 0:self.size].astype(np.float32)
                rr = np.sqrt((xx - self.size * 0.5) ** 2 + (yy - self.size * 0.5) ** 2)
                radial_mask = (rr <= self.size * 0.49).astype(np.float32)

            cx, cy, side = crop_box
            half = side // 2
            fh, fw = frame.shape[:2]
            x1, y1 = max(0, cx - half), max(0, cy - half)
            x2, y2 = min(fw, cx + half), min(fh, cy + half)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Downsample to pixel-art size + retro color quantization
            small = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
            small = ((small.astype(np.int32) // 24) * 24 + 12).clip(0, 255).astype(np.uint8)
            r_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            # Hard binary alpha for crisp retro pixel edges
            alpha = ((r_gray > 24).astype(np.float32)) * radial_mask

            self.frames_bgr.append(small)
            self.frames_alpha.append(alpha)

        cap.release()
        if self.frames_bgr:
            print(f"[IC Mascot] Loaded {len(self.frames_bgr)} pixel frames from {os.path.basename(path)}")

    def get_frame(self, stepped_t):
        if self.frames_bgr:
            idx = int(stepped_t * self.fps) % len(self.frames_bgr)
            return self.frames_bgr[idx], self.frames_alpha[idx]
        return self._fallback_frame()

    def _fallback_frame(self):
        s = self.size
        c = s // 2
        r = int(s * 0.44)
        bgr = np.zeros((s, s, 3), dtype=np.uint8)
        alpha = np.zeros((s, s), dtype=np.float32)
        cv2.circle(bgr, (c, c), r, (180, 188, 198), -1)
        cv2.circle(bgr, (c, c), r, (235, 240, 248), 1)
        cv2.rectangle(bgr, (c - 2, c - 4), (c + 2, c + 8), (45, 52, 64), -1)
        cv2.rectangle(bgr, (c - 2, c - 9), (c + 2, c - 6), (45, 52, 64), -1)
        cv2.circle(alpha, (c, c), r, 1.0, -1)
        return bgr, alpha


class ICMascot:
    """Pixelated, low-FPS dancing IC mascot with playful eyebrows and taunts."""

    def __init__(self):
        self.sprite = PixelLogoSprite(sprite_size=36, target_fps=DANCE_FPS)
        self.mood = "smug"
        self.full_text = ""
        self.taunt_start = 0.0
        self.last_game_id = None
        self.taunt_idx = 0
        self.pop_until = 0.0

    def set_game(self, game_id, now, force_next=False):
        mood, lines = MASCOT_TAUNTS.get(game_id, ("smug", ["Pick a game and show me what you've got!"]))
        if game_id != self.last_game_id:
            self.last_game_id = game_id
            self.taunt_idx = random.randrange(len(lines))
            self.pop_until = now + 0.45
        elif force_next:
            self.taunt_idx = (self.taunt_idx + 1) % len(lines)
            self.pop_until = now + 0.30
        else:
            return
        self.mood = mood
        self.full_text = lines[self.taunt_idx]
        self.taunt_start = now

    def _transform_pixel_sprite(self, bgr, alpha, angle_deg, sx, sy):
        s = bgr.shape[0]
        out_s = s + 12
        c_in = s * 0.5
        c_out = out_s * 0.5
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        M = np.array([
            [ca * sx, -sa * sy, c_out - (ca * sx * c_in - sa * sy * c_in)],
            [sa * sx,  ca * sy, c_out - (sa * sx * c_in + ca * sy * c_in)],
        ], dtype=np.float32)
        t_bgr = cv2.warpAffine(bgr, M, (out_s, out_s), flags=cv2.INTER_NEAREST, borderValue=(0, 0, 0))
        t_alpha = cv2.warpAffine(alpha, M, (out_s, out_s), flags=cv2.INTER_NEAREST, borderValue=0.0)
        return t_bgr, (t_alpha > 0.5).astype(np.float32)

    def draw_mini_header_logo(self, canvas, cx, cy, now):
        stepped_t = math.floor(now * DANCE_FPS) / DANCE_FPS
        bgr, alpha = self.sprite.get_frame(stepped_t)
        # Pixelated 11x11 upscaled 4x -> 44x44
        tiny_bgr = cv2.resize(bgr, (11, 11), interpolation=cv2.INTER_AREA)
        tiny_a = (cv2.resize(alpha, (11, 11), interpolation=cv2.INTER_AREA) > 0.35).astype(np.float32)
        up_bgr = cv2.resize(tiny_bgr, (44, 44), interpolation=cv2.INTER_NEAREST)
        up_a = cv2.resize(tiny_a, (44, 44), interpolation=cv2.INTER_NEAREST)
        alpha_blit(canvas, up_bgr, up_a, cx, cy)

    def draw(self, canvas, glow, cx, cy, target_xy, accent, now, dt):
        if now - self.taunt_start > 9.0 and self.last_game_id:
            self.set_game(self.last_game_id, now, force_next=True)

        # Quantize animation time to retro low FPS (7 FPS)
        stepped_t = math.floor(now * DANCE_FPS) / DANCE_FPS
        beat_idx = int(math.floor(now * DANCE_FPS))

        # --- Low-FPS Stepped Choreography ---
        pop_hop = 4 if now < self.pop_until else 0
        if self.mood == "excited":
            dx = int(round(math.sin(stepped_t * 5.0) * 4.0))
            dy = -int(round(abs(math.sin(stepped_t * 6.0)) * 5.0)) - pop_hop
            ang = math.sin(stepped_t * 5.0) * 10.0
            sq = 0.08 if (beat_idx % 2 == 0) else -0.06
        elif self.mood == "laugh":
            dx = int(round(math.sin(stepped_t * 5.5) * 3.0))
            dy = -int(round(abs(math.sin(stepped_t * 6.5)) * 4.0)) - pop_hop
            ang = math.sin(stepped_t * 6.5) * 9.0
            sq = 0.07 if (beat_idx % 2 == 0) else -0.05
        elif self.mood == "mischievous":
            dx = int(round(math.sin(stepped_t * 4.2) * 5.0))
            dy = int(round(math.sin(stepped_t * 8.4) * 2.0)) - pop_hop
            ang = math.cos(stepped_t * 4.2) * 11.0
            sq = 0.05 if (beat_idx % 2 == 0) else -0.04
        elif self.mood == "curious":
            dx = int(round(math.sin(stepped_t * 3.2) * 3.0))
            dy = -int(round(abs(math.sin(stepped_t * 3.2)) * 2.0)) - pop_hop
            ang = math.sin(stepped_t * 3.2) * 7.0
            sq = 0.03 if (beat_idx % 2 == 0) else -0.02
        else:  # smug
            dx = int(round(math.sin(stepped_t * 4.0) * 4.0))
            dy = -int(round(abs(math.sin(stepped_t * 4.0)) * 3.0)) - pop_hop
            ang = math.sin(stepped_t * 4.0) * 8.0
            sq = 0.05 if (beat_idx % 2 == 0) else -0.04

        sx, sy = 1.0 + sq, 1.0 - sq

        # --- Offscreen Low-Res Pixel Canvas (72 x 66) ---
        px_bgr = np.zeros((GRID_H, GRID_W, 3), dtype=np.uint8)
        px_alpha = np.zeros((GRID_H, GRID_W), dtype=np.float32)

        def p_line(p1, p2, col, thick=1):
            cv2.line(px_bgr, p1, p2, col, thick)
            cv2.line(px_alpha, p1, p2, 1.0, thick)

        def p_rect(p1, p2, col, thick=-1):
            cv2.rectangle(px_bgr, p1, p2, col, thick)
            cv2.rectangle(px_alpha, p1, p2, 1.0, thick)

        def p_circ(center, r, col, thick=-1):
            cv2.circle(px_bgr, center, r, col, thick)
            cv2.circle(px_alpha, center, r, 1.0, thick)

        mcx = GRID_W // 2 + dx
        mcy = 32 + dy
        floor_y = 60

        # Dynamic floor shadow (pixelated oval)
        sh_rx = max(7, 13 + dy // 2)
        cv2.ellipse(px_bgr, (mcx, floor_y + 1), (sh_rx, 2), 0, 0, 360, (16, 20, 30), -1)
        cv2.ellipse(px_alpha, (mcx, floor_y + 1), (sh_rx, 2), 0, 0, 360, 0.75, -1)

        # --- Stepped Pixel Legs & Boots ---
        for side in (-1, 1):
            step_up = 3 if ((beat_idx + (0 if side == -1 else 1)) % 2 == 0) else 0
            sway = (2 if (beat_idx % 2 == 0) else -2) * side
            hip = (mcx + side * 6, mcy + 15)
            knee = (mcx + side * 7 + sway // 2, mcy + 21 - step_up // 2)
            foot = (mcx + side * 7 + sway, min(floor_y - 1, mcy + 26 - step_up))
            p_line(hip, knee, C_DARK, 3)
            p_line(knee, foot, C_DARK, 3)
            p_line(hip, knee, accent, 1)
            p_line(knee, foot, accent, 1)
            # Chunky pixel boot
            bx = foot[0] + (side * 1)
            p_rect((bx - 3, foot[1] - 1), (bx + 3, foot[1] + 1), C_DARK, -1)
            p_rect((bx - 2, foot[1] - 1), (bx + 2, foot[1]), C_WHITE, -1)

        # --- Stepped Pixel Arms & Mittens ---
        arm_up_l = -5 if (beat_idx % 2 == 0) else 2
        arm_up_r = 2 if (beat_idx % 2 == 0) else -6
        # Left arm (grooves toward the game cards)
        l_sh = (mcx - 16, mcy + 2)
        l_el = (mcx - 22, mcy + 4 + arm_up_l // 2)
        l_hd = (mcx - 26, mcy - 1 + arm_up_l)
        p_line(l_sh, l_el, C_DARK, 3)
        p_line(l_el, l_hd, C_DARK, 3)
        p_line(l_sh, l_el, accent, 1)
        p_line(l_el, l_hd, accent, 1)
        p_circ(l_hd, 3, C_DARK, -1)
        p_circ(l_hd, 2, C_WHITE, -1)

        # Right arm (counter-grooves / waves)
        r_sh = (mcx + 16, mcy + 2)
        r_el = (mcx + 22, mcy + 4 + arm_up_r // 2)
        r_hd = (mcx + 26, mcy - 2 + arm_up_r)
        p_line(r_sh, r_el, C_DARK, 3)
        p_line(r_el, r_hd, C_DARK, 3)
        p_line(r_sh, r_el, accent, 1)
        p_line(r_el, r_hd, accent, 1)
        p_circ(r_hd, 3, C_DARK, -1)
        p_circ(r_hd, 2, C_WHITE, -1)

        # --- Blit Pixelated IC Logo Frame ---
        raw_bgr, raw_alpha = self.sprite.get_frame(stepped_t)
        t_bgr, t_alpha = self._transform_pixel_sprite(raw_bgr, raw_alpha, ang, sx, sy)
        # Add 1px dark pixel-art outline around the logo silhouette
        dilated = cv2.dilate(t_alpha, np.ones((3, 3), np.uint8))
        outline_mask = np.clip(dilated - t_alpha, 0.0, 1.0)
        outline_bgr = np.full_like(t_bgr, C_DARK)
        alpha_blit(px_bgr, outline_bgr, outline_mask, mcx, mcy)
        alpha_blit(px_bgr, t_bgr, t_alpha, mcx, mcy)

        # Update px_alpha with dilated logo footprint
        sh, sw = dilated.shape
        x1, y1 = mcx - sw // 2, mcy - sh // 2
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(GRID_W, x1 + sw), min(GRID_H, y1 + sh)
        if cx2 > cx1 and cy2 > cy1:
            sub = dilated[cy1 - y1:cy2 - y1, cx1 - x1:cx2 - x1]
            px_alpha[cy1:cy2, cx1:cx2] = np.maximum(px_alpha[cy1:cy2, cx1:cx2], sub)

        # --- Expressive Pixel Eyes & Playful Eyebrows ---
        tx, ty = target_xy
        g_dx, g_dy = tx - cx, ty - cy
        dist = max(1.0, math.hypot(g_dx, g_dy))
        look_x = int(round((g_dx / dist) * 1.2))
        look_y = int(round((g_dy / dist) * 1.0))

        is_blinking = (beat_idx % 24) == 23
        brow_wiggle = 1 if (beat_idx % 2 == 0) else 0

        for side in (-1, 1):
            ex = mcx + side * 6
            ey = mcy - 2

            # Eyes
            if is_blinking:
                p_line((ex - 2, ey), (ex + 2, ey), C_DARK, 2)
                p_line((ex - 2, ey), (ex + 2, ey), C_WHITE, 1)
            elif self.mood == "laugh":
                # Happy ^ ^ pixel eyes
                p_line((ex - 3, ey + 1), (ex, ey - 2), C_DARK, 2)
                p_line((ex, ey - 2), (ex + 3, ey + 1), C_DARK, 2)
                p_line((ex - 2, ey + 1), (ex, ey - 1), C_WHITE, 1)
                p_line((ex, ey - 1), (ex + 2, ey + 1), C_WHITE, 1)
            else:
                eh = 4 if self.mood == "excited" else 3
                p_rect((ex - 3, ey - eh), (ex + 3, ey + eh), C_DARK, -1)
                p_rect((ex - 2, ey - eh + 1), (ex + 2, ey + eh - 1), C_WHITE, -1)
                # Pupil + sparkle
                px_e = max(ex - 1, min(ex + 1, ex + look_x))
                py_e = max(ey - eh + 2, min(ey + eh - 2, ey + look_y))
                p_rect((px_e, py_e), (px_e + 1, py_e + 1), C_DARK, -1)
                px_bgr[max(0, py_e - 1), max(0, px_e - 1)] = C_WHITE

            # Playful Expressive Eyebrows (Always arched/lifted — NEVER angry V!)
            brow_col = C_GOLD
            if self.mood == "curious":
                # Classic playful "oh really?" asymmetric eyebrow raise
                if side == -1:
                    pts = [(ex - 3, ey - 6), (ex, ey - 7), (ex + 3, ey - 6)]
                else:
                    lift = 1 + brow_wiggle
                    pts = [(ex - 3, ey - 7 - lift), (ex, ey - 9 - lift), (ex + 3, ey - 7 - lift)]
            elif self.mood == "mischievous":
                # Playful alternating wiggling eyebrows ("hehe, watch this!")
                w_off = brow_wiggle if side == -1 else (1 - brow_wiggle)
                pts = [(ex - 3, ey - 6 - w_off), (ex, ey - 8 - w_off), (ex + 3, ey - 6 - w_off)]
            elif self.mood == "excited":
                # Both brows super high & happy
                pts = [(ex - 3, ey - 7 - brow_wiggle), (ex, ey - 9 - brow_wiggle), (ex + 3, ey - 7 - brow_wiggle)]
            elif self.mood == "laugh":
                # Cheerful high curved brows
                pts = [(ex - 3, ey - 6), (ex, ey - 8), (ex + 3, ey - 6)]
            else:  # smug — playful confident high curve, right brow slightly cocked
                cock = 1 if side == 1 else 0
                pts = [(ex - 3, ey - 6 - cock), (ex, ey - 8 - cock), (ex + 3, ey - 6 - cock)]

            # Draw outlined pixel eyebrow so it pops crisply over silver
            for i in range(len(pts) - 1):
                p_line(pts[i], pts[i + 1], C_DARK, 3)
            for i in range(len(pts) - 1):
                p_line(pts[i], pts[i + 1], brow_col, 1)

        # --- Playful Talking Pixel Mouth ---
        chars_shown = int((now - self.taunt_start) * 58.0)
        is_talking = chars_shown < len(self.full_text)
        mx, my = mcx, mcy + 6

        if is_talking:
            if beat_idx % 2 == 0:
                p_rect((mx - 4, my - 1), (mx + 4, my + 3), C_DARK, -1)
                p_rect((mx - 3, my), (mx + 3, my + 2), (80, 90, 240), -1)
                p_line((mx - 3, my - 1), (mx + 3, my - 1), C_WHITE, 1)
            else:
                p_rect((mx - 3, my), (mx + 3, my + 2), C_DARK, -1)
                p_line((mx - 2, my), (mx + 2, my), C_WHITE, 1)
        elif self.mood in ("laugh", "excited"):
            # Big happy pixel D-grin
            p_rect((mx - 5, my - 1), (mx + 5, my + 3), C_DARK, -1)
            p_rect((mx - 4, my), (mx + 4, my + 2), (85, 95, 245), -1)
            p_line((mx - 4, my - 1), (mx + 4, my - 1), C_WHITE, 1)
        elif self.mood == "curious":
            # Cheeky playful side-smirk
            p_line((mx - 3, my + 1), (mx + 1, my + 1), C_DARK, 3)
            p_line((mx + 1, my + 1), (mx + 4, my - 1), C_DARK, 3)
            p_line((mx - 3, my + 1), (mx + 1, my + 1), C_WHITE, 1)
            p_line((mx + 1, my + 1), (mx + 4, my - 1), C_WHITE, 1)
        else:
            # Warm playful smile
            p_line((mx - 4, my), (mx - 2, my + 2), C_DARK, 3)
            p_line((mx - 2, my + 2), (mx + 2, my + 2), C_DARK, 3)
            p_line((mx + 2, my + 2), (mx + 4, my), C_DARK, 3)
            p_line((mx - 4, my), (mx - 2, my + 2), C_WHITE, 1)
            p_line((mx - 2, my + 2), (mx + 2, my + 2), C_WHITE, 1)
            p_line((mx + 2, my + 2), (mx + 4, my), C_WHITE, 1)

        # --- Subtle Neon Glow Halo Behind the Pixel Sprite ---
        halo_r = int(78 + (6 if beat_idx % 2 == 0 else 0))
        cv2.circle(glow, (int(cx + dx * PIXEL_SCALE), int(cy + dy * PIXEL_SCALE - 6)), halo_r,
                   tuple(int(c * 0.45) for c in accent), 4)

        # --- Nearest-Neighbor 4x Upscale onto Main Canvas ---
        up_bgr = cv2.resize(px_bgr, (GRID_W * PIXEL_SCALE, GRID_H * PIXEL_SCALE), interpolation=cv2.INTER_NEAREST)
        up_alpha = cv2.resize(px_alpha, (GRID_W * PIXEL_SCALE, GRID_H * PIXEL_SCALE), interpolation=cv2.INTER_NEAREST)
        alpha_blit(canvas, up_bgr, up_alpha, cx, cy)

        return self.full_text[: min(len(self.full_text), max(1, chars_shown))]


class ArcadeHub:
    def __init__(self):
        self.scores = ScoreStore()
        self.models = ModelHub()
        self.mascot = ICMascot()
        self.games = [
            DontBlinkGame(self.scores),
            CyberSlashGame(self.scores),
            ChompBlitzGame(self.scores),
            PokerFaceGame(self.scores),
            ColorThiefGame(self.scores),
            MindReaderRPSGame(self.scores),
            NosePictionaryGame(self.scores),
            FingerSprintGame(self.scores),
            HeadTowerGame(self.scores),
        ]
        self.selected = 0
        self.active_game = None
        self.card_rects = self._build_grid_rects()
        self.launch_rect = (902, 622, 1236, 682)
        self.clicked_launch = False
        self.hover_idx = None

    def _build_grid_rects(self):
        rects = []
        cols = 3
        left_x, top_y = 26, 94
        gap_x, gap_y = 16, 16
        grid_w = 834
        card_w = (grid_w - gap_x * (cols - 1)) // cols
        card_h = 160
        for idx in range(9):
            r, c = divmod(idx, cols)
            x1 = left_x + c * (card_w + gap_x)
            y1 = top_y + r * (card_h + gap_y)
            rects.append((x1, y1, x1 + card_w, y1 + card_h))
        return rects

    def on_mouse(self, event, x, y, flags, param):
        if self.active_game is not None:
            return
        lx1, ly1, lx2, ly2 = self.launch_rect
        if event == cv2.EVENT_LBUTTONDOWN and lx1 <= x <= lx2 and ly1 <= y <= ly2:
            self.clicked_launch = True
            return

        self.hover_idx = None
        for idx, (x1, y1, x2, y2) in enumerate(self.card_rects):
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.hover_idx = idx
                if event == cv2.EVENT_LBUTTONDOWN:
                    if self.selected == idx:
                        self.clicked_launch = True
                    else:
                        self.selected = idx
                break

    def launch(self, idx, canvas, glow):
        g = self.games[idx]
        if g.sensors:
            draw_chamfer_panel(canvas, glow, W // 2 - 270, H // 2 - 58, W // 2 + 270, H // 2 + 58, g.accent, 0.94, 16)
            put_centered(canvas, f"INITIALIZING {g.title}...", W // 2, H // 2 + 8, 0.72, g.accent, 2)
            cv2.imshow(WIN_NAME, apply_bloom(canvas, glow))
            cv2.waitKey(1)
            self.models.preload(g.sensors)
        g.enter()
        self.active_game = g

    def draw_hub(self, canvas, glow, now, dt):
        sg = self.games[self.selected]
        self.mascot.set_game(sg.game_id, now)

        # --- Top Header Bar with Pixelated Mini IC Logo ---
        draw_chamfer_panel(canvas, glow, 26, 14, W - 26, 76, C_CYAN, 0.88, 12)
        self.mascot.draw_mini_header_logo(canvas, 58, 45, now)
        cv2.putText(canvas, "INNOVATION CENTER // CV ARCADE", (92, 53),
                    cv2.FONT_HERSHEY_DUPLEX, 0.92, C_WHITE, 2, cv2.LINE_AA)
        cv2.putText(glow, "INNOVATION CENTER // CV ARCADE", (92, 53),
                    cv2.FONT_HERSHEY_DUPLEX, 0.92, C_CYAN, 3, cv2.LINE_AA)
        cv2.putText(canvas, "[ARROWS / CLICK] BROWSE   |   [ENTER] LAUNCH   |   [T] NEW TAUNT   |   [F] FULLSCREEN",
                    (W - 635, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.43, C_DIM, 1, cv2.LINE_AA)

        # --- Left 3x3 Clean Game Grid ---
        for idx, g in enumerate(self.games):
            x1, y1, x2, y2 = self.card_rects[idx]
            sel = idx == self.selected
            hov = idx == self.hover_idx
            border = C_GOLD if sel else (g.accent if hov else (68, 82, 102))
            alpha = 0.90 if sel else (0.80 if hov else 0.72)

            draw_chamfer_panel(canvas, glow, x1, y1, x2, y2, border, alpha, cut=12)

            bar_col = C_GOLD if sel else g.accent
            cv2.rectangle(canvas, (x1 + 2, y1 + 14), (x1 + 7, y2 - 14), bar_col, -1)
            if sel:
                cv2.rectangle(glow, (x1 + 2, y1 + 14), (x1 + 7, y2 - 14), C_GOLD, -1)

            cv2.putText(canvas, f"0{idx + 1}", (x1 + 20, y1 + 36),
                        cv2.FONT_HERSHEY_DUPLEX, 0.78, bar_col, 2, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(g.tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            cv2.rectangle(canvas, (x2 - tw - 26, y1 + 14), (x2 - 14, y1 + 38), (28, 36, 48), -1)
            cv2.putText(canvas, g.tag, (x2 - tw - 20, y1 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, C_WHITE if sel else C_DIM, 1, cv2.LINE_AA)

            title_lines = textwrap.wrap(g.title, width=18)
            for li, line in enumerate(title_lines[:2]):
                cv2.putText(canvas, line, (x1 + 20, y1 + 76 + li * 24),
                            cv2.FONT_HERSHEY_DUPLEX, 0.62, C_WHITE, 2 if sel else 1, cv2.LINE_AA)

            cv2.line(canvas, (x1 + 20, y2 - 40), (x2 - 18, y2 - 40), (42, 52, 68), 1)
            best = self.scores.best_label(g.game_id, g.score_fmt)
            cv2.putText(canvas, f"BEST: {best}", (x1 + 20, y2 - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, C_GOLD if best != "NO RECORD" else C_DIM, 1, cv2.LINE_AA)

        # --- Bottom Left: Selected Game Brief ---
        draw_chamfer_panel(canvas, glow, 26, 622, 860, 700, sg.accent, 0.88, 12)
        sensor_txt = " + ".join(s.upper() for s in sg.sensors) if sg.sensors else "OPENCV LAB"
        cv2.putText(canvas, f"{sg.title}   //   {sensor_txt}", (44, 650),
                    cv2.FONT_HERSHEY_DUPLEX, 0.64, sg.accent, 2, cv2.LINE_AA)
        cv2.putText(canvas, sg.blurb, (44, 678),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, C_WHITE, 1, cv2.LINE_AA)

        # --- Right Panel: Pixel-Art Dancing IC Mascot Stage ---
        rx1, ry1, rx2, ry2 = 880, 94, W - 26, 700
        draw_chamfer_panel(canvas, glow, rx1, ry1, rx2, ry2, C_GOLD, 0.88, 16)
        put_centered(canvas, "IC MASCOT // PIXEL BOOTH HOST", (rx1 + rx2) // 2, ry1 + 30, 0.52, C_GOLD, 1, cv2.FONT_HERSHEY_SIMPLEX)
        cv2.line(canvas, (rx1 + 22, ry1 + 42), (rx2 - 22, ry1 + 42), (48, 58, 76), 1)

        sx1, sy1, sx2, sy2 = self.card_rects[self.selected]
        target_xy = ((sx1 + sx2) * 0.5, (sy1 + sy2) * 0.5)

        mascot_cx = (rx1 + rx2) // 2
        mascot_cy = 278
        typed_taunt = self.mascot.draw(canvas, glow, mascot_cx, mascot_cy, target_xy, sg.accent, now, dt)

        # Speech Bubble
        bx1, by1, bx2, by2 = rx1 + 20, 428, rx2 - 20, 598
        draw_chamfer_panel(canvas, glow, bx1, by1, bx2, by2, sg.accent, 0.82, 12)
        tri = np.array([[mascot_cx - 12, by1], [mascot_cx + 12, by1], [mascot_cx, by1 - 14]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri], C_DARK)
        cv2.polylines(canvas, [tri], True, sg.accent, 2, cv2.LINE_AA)

        cv2.putText(canvas, f"ON {sg.title}:", (bx1 + 16, by1 + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, C_GOLD, 1, cv2.LINE_AA)
        wrapped = textwrap.wrap(f'"{typed_taunt}"', width=30)
        for li, line in enumerate(wrapped[:4]):
            cv2.putText(canvas, line, (bx1 + 16, by1 + 58 + li * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_WHITE, 1, cv2.LINE_AA)

        # Launch CTA Button
        lx1, ly1, lx2, ly2 = self.launch_rect
        pulse = 0.72 + 0.28 * math.sin(now * 5.0)
        btn_col = tuple(int(c * pulse) for c in C_GREEN)
        draw_chamfer_panel(canvas, glow, lx1, ly1, lx2, ly2, btn_col, 0.90, 10)
        put_centered(canvas, "LAUNCH GAME  [ENTER]", (lx1 + lx2) // 2, (ly1 + ly2) // 2 + 8, 0.72, C_GREEN, 2, glow=glow)

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WIN_NAME, self.on_mouse)
        fullscreen = False
        vignette = build_vignette_mask(W, H)

        start_ts = time.perf_counter()
        prev_t = start_ts

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            if frame.shape[1] != W or frame.shape[0] != H:
                frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR)

            now = time.perf_counter()
            dt = min(0.05, max(0.001, now - prev_t))
            prev_t = now
            ts_ms = int((now - start_ts) * 1000) + 1

            if self.active_game is None:
                bg = cv2.GaussianBlur(frame, (21, 21), 0)
                canvas = (bg.astype(np.float32) * vignette * 0.42).astype(np.uint8)
            else:
                canvas = (frame.astype(np.float32) * vignette * 0.70).astype(np.uint8)
                canvas[::4, :, :] = (canvas[::4, :, :] * 0.88).astype(np.uint8)
            glow = np.zeros_like(canvas)

            if self.active_game is None:
                self.draw_hub(canvas, glow, now, dt)
                if self.clicked_launch:
                    self.clicked_launch = False
                    self.launch(self.selected, canvas, glow)
                    continue
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                self.active_game.update(frame, mp_img, canvas, glow, self.models, ts_ms, dt, now)
                self.active_game.fx.step_and_draw(canvas, glow, dt)

            cv2.imshow(WIN_NAME, apply_bloom(canvas, glow))

            raw_key = cv2.waitKeyEx(1)
            key = raw_key & 0xFF

            if key == ord("f"):
                fullscreen = not fullscreen
                prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, prop)
                continue

            if self.active_game is None:
                if key == ord("q") or key == 27:
                    break
                elif key == ord("t"):
                    self.mascot.set_game(self.games[self.selected].game_id, now, force_next=True)
                elif key == ord("d") or raw_key in (2555904, 65363):
                    self.selected = (self.selected + 1) % 9
                elif key == ord("a") or raw_key in (2424832, 65361):
                    self.selected = (self.selected - 1) % 9
                elif key == ord("s") or raw_key in (2621440, 65364):
                    self.selected = (self.selected + 3) % 9
                elif key == ord("w") or raw_key in (2490368, 65362):
                    self.selected = (self.selected - 3) % 9
                elif ord("1") <= key <= ord("9"):
                    self.selected = key - ord("1")
                elif key in (13, ord(" ")):
                    self.launch(self.selected, canvas, glow)
            else:
                if key == 27 or key == ord("b"):
                    self.active_game = None
                else:
                    self.active_game.on_key(key, now)

        self.models.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ArcadeHub().run()
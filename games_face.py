from collections import deque
import math
import random

import cv2
import numpy as np

from engine import (
    BaseGame, C_AMBER, C_CYAN, C_DARK, C_DIM, C_GOLD, C_GREEN, C_MAGENTA,
    C_RED, C_WHITE, H, W, apply_glitch, draw_chamfer_panel, draw_game_topbar,
    put_centered,
)


def _draw_biometric_widget(canvas, glow, x, y, w, h, history, value, threshold, color, title, unit):
    draw_chamfer_panel(canvas, glow, x, y, x + w, y + h, color, alpha=0.78, cut=12)
    danger = value > threshold
    active_col = C_RED if danger else color
    cv2.putText(canvas, title, (x + 14, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, C_WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{unit}: {value:.2f}/{threshold:.2f}", (x + w - 150, y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, active_col, 1, cv2.LINE_AA)

    gx1, gy1, gx2, gy2 = x + 14, y + 30, x + w - 14, y + h - 26
    cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (18, 24, 34), -1)
    cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (48, 60, 76), 1)
    th_y = int(gy2 - (gy2 - gy1) * 0.74)
    for dx in range(gx1 + 2, gx2 - 4, 10):
        cv2.line(canvas, (dx, th_y), (min(dx + 5, gx2), th_y), (40, 45, 190), 1)

    if len(history) >= 2:
        pts = []
        n = len(history)
        for i, v in enumerate(history):
            px = int(gx1 + (i / max(1, n - 1)) * (gx2 - gx1))
            nv = min(1.0, (v / max(1e-5, threshold)) * 0.74)
            py = int(gy2 - nv * (gy2 - gy1))
            pts.append([px, py])
        poly = np.array(pts, dtype=np.int32)
        cv2.polylines(canvas, [poly], False, active_col, 2, cv2.LINE_AA)
        cv2.polylines(glow, [poly], False, active_col, 2, cv2.LINE_AA)


# =============================================================================
# GAME 1: DON'T BLINK — VAULT HEIST (Strict Auto-Calibrated Red-Eye Mode)
# =============================================================================
class DontBlinkGame(BaseGame):
    game_id = "dont_blink"
    title = "DON'T BLINK: VAULT HEIST"
    tag = "1P // 35s"
    sensors = ["face", "pose"]
    accent = C_RED
    blurb = "Wave hands on Green Eye to siphon gold. Freeze & don't blink on Red Eye."
    controls = "SPACE: Start 35s Run  |  ESC: Hub"
    score_fmt = "${:,}"

    ROUND_DUR = 35.0
    BLINK_TH = 0.42
    MOVE_TH = 0.16
    GRACE_SEC = 0.30

    def enter(self):
        super().enter()
        self.phase = "LOOT"
        self.phase_start = 0.0
        self.phase_dur = 3.0
        self.look_dir = -1
        self.pupil_x = 0.0
        self.lid_open = 1.0
        self.game_start = 0.0
        self.score = 0.0
        self.combo = 1.0
        self.alarms = 0
        self.blink_frames = 0
        self.move_frames = 0
        self.face_lost_frames = 0
        self.pose_smooth = {}
        self.prev_wrists = None
        self.freeze_anchor = {}
        self.alarm_until = 0.0
        self.alarm_reason = ""
        self.cooldown_until = 0.0
        self.open_samples = deque(maxlen=45)
        self.blink_hist = deque([0.0] * 60, maxlen=60)
        self.move_hist = deque([0.0] * 60, maxlen=60)

    def on_key(self, key, now):
        if key == ord(" ") and self.state in ("READY", "GAMEOVER"):
            self.enter()
            self.state = "PLAYING"
            self.game_start = now
            self.phase_start = now

    def _draw_eye(self, canvas, glow, cx, cy, now):
        col = C_RED if self.phase == "WATCH" else (C_AMBER if self.phase == "WARNING" else C_GREEN)
        cv2.ellipse(canvas, (cx, cy), (155, 58), 0, 0, 360, (18, 22, 32), -1)
        cv2.ellipse(canvas, (cx, cy), (155, 58), 0, 0, 360, (85, 100, 120), 2, cv2.LINE_AA)
        cv2.ellipse(glow, (cx, cy), (155, 58), 0, 0, 360, tuple(int(c * 0.45) for c in col), 3)
        open_ry = max(6, int(44 * self.lid_open))
        cv2.ellipse(canvas, (cx, cy), (132, open_ry), 0, 0, 360, (24, 30, 42), -1)
        px, py = int(cx + self.pupil_x), cy
        spin = now * (5.5 if self.phase == "WATCH" else 1.6)
        for i in range(10):
            ang = spin + i * (math.tau / 10)
            x1, y1 = int(px + math.cos(ang) * 28), int(py + math.sin(ang) * 28)
            x2, y2 = int(px + math.cos(ang) * 40), int(py + math.sin(ang) * 40)
            if abs(y1 - cy) < open_ry and abs(y2 - cy) < open_ry:
                cv2.line(canvas, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                cv2.line(glow, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        ir = min(32, open_ry + 3)
        cv2.circle(canvas, (px, py), ir, col, -1, cv2.LINE_AA)
        cv2.circle(glow, (px, py), ir + 3, col, 4, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), max(4, int(ir * 0.42)), (8, 10, 16), -1)
        cv2.circle(canvas, (px - 7, py - 7), 4, C_WHITE, -1)
        return (px, py)

    def update(self, raw_frame, mp_img, canvas, glow, models, ts_ms, dt, now):
        face_res = models.detect("face", mp_img, ts_ms)
        pose_res = models.detect("pose", mp_img, ts_ms)

        # Pick primary face closest to center
        raw_blink = 0.0
        face_detected = False
        eye_centers = []
        if face_res.face_landmarks:
            best_idx = min(
                range(len(face_res.face_landmarks)),
                key=lambda idx: abs(face_res.face_landmarks[idx][1].x - 0.5),
            )
            flm = face_res.face_landmarks[best_idx]
            face_detected = True
            for a, b in [(33, 133), (362, 263)]:
                ex = int((flm[a].x + flm[b].x) * 0.5 * W)
                ey = int((flm[a].y + flm[b].y) * 0.5 * H)
                er = math.hypot((flm[a].x - flm[b].x) * W, (flm[a].y - flm[b].y) * H) * 0.7
                eye_centers.append((ex, ey, er))
            if face_res.face_blendshapes and best_idx < len(face_res.face_blendshapes):
                bs = {c.category_name: c.score for c in face_res.face_blendshapes[best_idx]}
                bl, br = bs.get("eyeBlinkLeft", 0.0), bs.get("eyeBlinkRight", 0.0)
                raw_blink = 0.6 * (0.5 * (bl + br)) + 0.4 * max(bl, br)
                if self.state != "PLAYING" or self.phase != "WATCH":
                    self.open_samples.append(raw_blink)

        baseline = min(0.22, float(np.percentile(self.open_samples, 20))) if len(self.open_samples) >= 10 else 0.0
        blink_score = max(0.0, raw_blink - baseline)

        pose_map = {}
        wrist_speed = 0.0
        wrist_pixels = []
        body_scale = 0.22
        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks[0]
            for i in [0, 11, 12, 13, 14, 15, 16]:
                vis = lm[i].visibility if lm[i].visibility is not None else 1.0
                if vis > 0.65:
                    pt = np.array([lm[i].x, lm[i].y], dtype=np.float32)
                    self.pose_smooth[i] = 0.55 * pt + 0.45 * self.pose_smooth[i] if i in self.pose_smooth else pt
                    pose_map[i] = self.pose_smooth[i]
                elif i in self.pose_smooth:
                    del self.pose_smooth[i]
            if 11 in pose_map and 12 in pose_map:
                body_scale = max(0.10, min(0.50, float(np.linalg.norm(pose_map[11] - pose_map[12]))))
            if 15 in pose_map and 16 in pose_map:
                wrists = np.stack([pose_map[15], pose_map[16]], axis=0)
                wrist_pixels = [(int(pose_map[15][0] * W), int(pose_map[15][1] * H)),
                                (int(pose_map[16][0] * W), int(pose_map[16][1] * H))]
                if self.prev_wrists is not None:
                    wrist_speed = float(np.linalg.norm(wrists - self.prev_wrists, axis=1).sum())
                self.prev_wrists = wrists
            else:
                self.prev_wrists = None

            scol = C_GREEN if self.phase == "LOOT" else (C_AMBER if self.phase == "WARNING" else C_RED)
            for a, b in [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]:
                if a in pose_map and b in pose_map:
                    pa = (int(pose_map[a][0] * W), int(pose_map[a][1] * H))
                    pb = (int(pose_map[b][0] * W), int(pose_map[b][1] * H))
                    cv2.line(canvas, pa, pb, C_WHITE, 2, cv2.LINE_AA)
                    cv2.line(glow, pa, pb, scol, 6, cv2.LINE_AA)
        else:
            self.pose_smooth.clear()
            self.prev_wrists = None

        accent = C_GREEN if self.phase == "LOOT" else (C_AMBER if self.phase == "WARNING" else C_RED)
        draw_game_topbar(canvas, glow, self.title, accent if self.state == "PLAYING" else C_CYAN)
        draw_chamfer_panel(canvas, glow, 8, 62, W - 8, 192, accent if self.state == "PLAYING" else C_CYAN, 0.82, 14)

        move_delta = 0.0
        if self.state == "READY":
            self.pupil_x = math.sin(now * 2.0) * 60.0
            self.phase = "LOOT"
            self._draw_eye(canvas, glow, W // 2, 127, now)
            draw_chamfer_panel(canvas, glow, W // 2 - 360, 250, W // 2 + 360, 480, C_CYAN, 0.80, 18)
            put_centered(canvas, "DON'T BLINK // VAULT HEIST", W // 2, 310, 1.15, C_CYAN, 2, glow=glow)
            put_centered(canvas, "GREEN EYE = PUMP HANDS FOR GOLD (UP TO 3x)", W // 2, 360, 0.68, C_GREEN, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "RED EYE = FREEZE BODY & HOLD BLINK LOCK", W // 2, 396, 0.68, C_RED, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "PRESS [SPACE] TO START 35s HEIST", W // 2, 448, 0.82, C_WHITE, 2)

        elif self.state == "PLAYING":
            remaining = max(0.0, self.ROUND_DUR - (now - self.game_start))
            if remaining <= 0.0:
                self.state = "GAMEOVER"
                self.scores.record(self.game_id, f"AGENT-{random.randint(10,99)}", int(self.score))
            else:
                p_elapsed = now - self.phase_start
                if p_elapsed >= self.phase_dur:
                    self.phase_start = now
                    if self.phase == "LOOT":
                        self.phase, self.phase_dur = "WARNING", 0.80
                    elif self.phase == "WARNING":
                        self.phase, self.phase_dur = "WATCH", random.uniform(2.4, 3.8)
                        self.freeze_anchor = {k: v.copy() for k, v in pose_map.items()}
                        self.blink_frames = self.move_frames = self.face_lost_frames = 0
                        self.combo = 1.0
                    else:
                        self.phase, self.phase_dur = "LOOT", random.uniform(2.4, 3.8)
                        self.look_dir = random.choice([-1, 1])

                tpx = 0.0 if self.phase == "WATCH" else (self.look_dir * 20.0 if self.phase == "WARNING" else self.look_dir * 62.0)
                self.pupil_x += (tpx - self.pupil_x) * min(1.0, dt * 12.0)
                self.lid_open += ((0.70 if self.phase == "WARNING" else 1.0) - self.lid_open) * min(1.0, dt * 10.0)
                eye_pos = self._draw_eye(canvas, glow, W // 2, 127, now)

                if self.phase == "LOOT":
                    if wrist_speed > 0.015:
                        self.combo = min(3.0, self.combo + dt * 0.85)
                        gained = wrist_speed * 2600.0 * self.combo
                        self.score += gained
                        for wx, wy in wrist_pixels:
                            self.fx.burst(wx, wy, C_GOLD, count=2, speed=140, size=4, life=0.55, target=(140, 115))
                    else:
                        self.combo = max(1.0, self.combo - dt * 1.2)
                    banner = f"SIPHON GOLD // {self.combo:.1f}x COMBO"
                elif self.phase == "WARNING":
                    banner = "ALERT // SCANNER ROTATING..."
                else:
                    for ex, ey, _ in eye_centers:
                        cv2.line(glow, eye_pos, (ex, ey), C_RED, 5, cv2.LINE_AA)
                        cv2.line(canvas, eye_pos, (ex, ey), (200, 200, 255), 1, cv2.LINE_AA)
                    if p_elapsed < self.GRACE_SEC:
                        banner = "LOCKING BIOMETRICS // HOLD STILL"
                        self.freeze_anchor = {k: v.copy() for k, v in pose_map.items()}
                    else:
                        banner = "LOCKED // FREEZE & DO NOT BLINK"
                        for a, b in [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]:
                            if a in self.freeze_anchor and b in self.freeze_anchor:
                                pa = (int(self.freeze_anchor[a][0] * W), int(self.freeze_anchor[a][1] * H))
                                pb = (int(self.freeze_anchor[b][0] * W), int(self.freeze_anchor[b][1] * H))
                                cv2.line(canvas, pa, pb, (80, 80, 165), 1, cv2.LINE_AA)
                        jd = {k: float(np.linalg.norm(pose_map[k] - self.freeze_anchor[k])) / body_scale
                              for k in pose_map if k in self.freeze_anchor}
                        if jd:
                            wj, move_delta = max(jd.items(), key=lambda kv: kv[1])
                            if move_delta > self.MOVE_TH * 0.72:
                                jx, jy = int(pose_map[wj][0] * W), int(pose_map[wj][1] * H)
                                cv2.circle(glow, (jx, jy), 20, C_RED, 3, cv2.LINE_AA)
                        self.blink_frames = self.blink_frames + 1 if (face_detected and blink_score > self.BLINK_TH) else 0
                        self.move_frames = self.move_frames + 1 if (move_delta > self.MOVE_TH) else 0
                        self.face_lost_frames = self.face_lost_frames + 1 if not face_detected else 0

                        if now > self.cooldown_until:
                            reason = ""
                            if self.blink_frames >= 2:
                                reason = "ERR_BLINK // -25% LOOT"
                            elif self.move_frames >= 3:
                                reason = "ERR_MOTION // -25% LOOT"
                            elif self.face_lost_frames >= 8:
                                reason = "ERR_FACE_HIDDEN // -25% LOOT"
                            if reason:
                                self.alarms += 1
                                self.score *= 0.75
                                self.alarm_reason = reason
                                self.alarm_until = now + 1.0
                                self.cooldown_until = now + 1.35
                                self.blink_frames = self.move_frames = self.face_lost_frames = 0
                                self.freeze_anchor = {k: v.copy() for k, v in pose_map.items()}

                cv2.putText(canvas, f"${int(self.score):,}", (34, 134), cv2.FONT_HERSHEY_DUPLEX, 1.45, C_GOLD, 3, cv2.LINE_AA)
                cv2.putText(canvas, f"ALARMS: {self.alarms:02d}  //  MULT: {self.combo:.1f}x", (36, 172),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.56, C_WHITE, 1, cv2.LINE_AA)
                tcol = C_CYAN if remaining > 8 else C_RED
                cv2.putText(canvas, f"T-{remaining:04.1f}s", (W - 260, 136), cv2.FONT_HERSHEY_DUPLEX, 1.35, tcol, 3, cv2.LINE_AA)
                put_centered(canvas, banner, W // 2, 224, 0.75, accent, 2)

                self.blink_hist.append(blink_score)
                self.move_hist.append(move_delta)
                _draw_biometric_widget(canvas, glow, 20, H - 124, 355, 108, self.blink_hist, blink_score, self.BLINK_TH, C_CYAN, "OPTIC BLINK", "BLINK")
                _draw_biometric_widget(canvas, glow, W - 375, H - 124, 355, 108, self.move_hist, move_delta, self.MOVE_TH, C_GREEN, "PEAK JOINT DRIFT", "DRIFT")

                if now < self.alarm_until:
                    canvas[:] = apply_glitch(canvas, 14)
                    put_centered(canvas, self.alarm_reason, W // 2, H // 2, 1.2, C_WHITE, 3, glow=glow)

        elif self.state == "GAMEOVER":
            self._draw_eye(canvas, glow, W // 2, 127, now)
            draw_chamfer_panel(canvas, glow, W // 2 - 320, 240, W // 2 + 320, 520, C_GOLD, 0.85, 20)
            put_centered(canvas, "BREACH COMPLETE", W // 2, 310, 1.2, C_GOLD, 3, glow=glow)
            put_centered(canvas, f"FINAL LOOT: ${int(self.score):,}   |   ALARMS: {self.alarms}", W // 2, 385, 0.85, C_GREEN, 2)
            put_centered(canvas, "[SPACE] PLAY AGAIN   |   [ESC] ARCADE HUB", W // 2, 465, 0.68, C_WHITE, 2, cv2.FONT_HERSHEY_SIMPLEX)


# =============================================================================
# GAME 3: CHOMP BLITZ DUEL (1v1 Split-Screen Mouth Catcher)
# =============================================================================
class ChompBlitzGame(BaseGame):
    game_id = "chomp_blitz"
    title = "CHOMP BLITZ DUEL"
    tag = "1v1 // 35s"
    sensors = ["face"]
    accent = C_GOLD
    blurb = "1v1 Split-Screen: Open your mouth to eat falling gold snacks, dodge bombs!"
    controls = "SPACE: Start 1v1  |  ESC: Hub"
    score_fmt = "{} PTS"

    def enter(self):
        super().enter()
        self.p_scores = [0, 0]
        self.freeze_until = [0.0, 0.0]
        self.items = []
        self.spawn_cd = 0.0
        self.start_t = 0.0

    def on_key(self, key, now):
        if key == ord(" ") and self.state in ("READY", "GAMEOVER"):
            self.enter()
            self.state = "PLAYING"
            self.start_t = now

    def update(self, raw_frame, mp_img, canvas, glow, models, ts_ms, dt, now):
        res = models.detect("face", mp_img, ts_ms)
        draw_game_topbar(canvas, glow, self.title, self.accent)
        cv2.line(canvas, (W // 2, 60), (W // 2, H), C_DIM, 2)

        mouths = [None, None]
        if res.face_landmarks:
            for idx, flm in enumerate(res.face_landmarks):
                mx = int((flm[13].x + flm[14].x) * 0.5 * W)
                my = int((flm[13].y + flm[14].y) * 0.5 * H)
                jaw = 0.0
                if res.face_blendshapes and idx < len(res.face_blendshapes):
                    bs = {c.category_name: c.score for c in res.face_blendshapes[idx]}
                    jaw = bs.get("jawOpen", 0.0)
                side = 0 if mx < W // 2 else 1
                mouths[side] = (mx, my, jaw > 0.28, jaw)

        for side in (0, 1):
            col = C_CYAN if side == 0 else C_MAGENTA
            if mouths[side] is not None:
                mx, my, is_open, _ = mouths[side]
                r = 46 if is_open else 22
                c = C_GOLD if is_open else col
                cv2.circle(canvas, (mx, my), r, c, 2, cv2.LINE_AA)
                cv2.circle(glow, (mx, my), r, c, 3, cv2.LINE_AA)
                if is_open:
                    put_centered(canvas, "CHOMP!", mx, my - r - 8, 0.55, C_GOLD, 2, cv2.FONT_HERSHEY_SIMPLEX)

        if self.state == "READY":
            draw_chamfer_panel(canvas, glow, W // 2 - 360, 240, W // 2 + 360, 470, C_GOLD, 0.84, 18)
            put_centered(canvas, "CHOMP BLITZ // 1v1 DUEL", W // 2, 305, 1.15, C_GOLD, 2, glow=glow)
            put_centered(canvas, "LEFT = PLAYER 1   |   RIGHT = PLAYER 2", W // 2, 355, 0.72, C_CYAN, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "OPEN MOUTH TO EAT GOLD (+25)  |  DODGE RED BOMBS (-30)", W // 2, 392, 0.62, C_WHITE, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "PRESS [SPACE] TO START", W // 2, 442, 0.82, C_GREEN, 2)
            return

        if self.state == "PLAYING":
            rem = max(0.0, 35.0 - (now - self.start_t))
            if rem <= 0:
                self.state = "GAMEOVER"
                winner = 0 if self.p_scores[0] >= self.p_scores[1] else 1
                self.scores.record(self.game_id, f"P{winner+1}", max(self.p_scores))
                return

            self.spawn_cd -= dt
            if self.spawn_cd <= 0:
                self.spawn_cd = 0.52
                for side in (0, 1):
                    x_min = 70 if side == 0 else W // 2 + 70
                    x_max = W // 2 - 70 if side == 0 else W - 70
                    kind = random.choices(["SNACK", "GOLD", "BOMB"], weights=[55, 22, 23])[0]
                    self.items.append({
                        "side": side, "x": random.randint(x_min, x_max), "y": 75.0,
                        "vy": random.uniform(210, 330), "kind": kind,
                    })

            kept = []
            for it in self.items:
                it["y"] += it["vy"] * dt
                if it["y"] > H - 20:
                    continue
                ix, iy, s = int(it["x"]), int(it["y"]), it["side"]
                col = C_GREEN if it["kind"] == "SNACK" else (C_GOLD if it["kind"] == "GOLD" else C_RED)
                r = 24 if it["kind"] != "GOLD" else 28
                cv2.circle(canvas, (ix, iy), r, col, -1, cv2.LINE_AA)
                cv2.circle(glow, (ix, iy), r + 4, col, 3, cv2.LINE_AA)
                lbl = "+15" if it["kind"] == "SNACK" else ("+35" if it["kind"] == "GOLD" else "X")
                put_centered(canvas, lbl, ix, iy + 6, 0.55, C_DARK, 2, cv2.FONT_HERSHEY_SIMPLEX)

                eaten = False
                if mouths[s] is not None and now > self.freeze_until[s]:
                    mx, my, is_open, _ = mouths[s]
                    if is_open and math.hypot(mx - ix, my - iy) < 62:
                        eaten = True
                        if it["kind"] == "BOMB":
                            self.p_scores[s] = max(0, self.p_scores[s] - 30)
                            self.freeze_until[s] = now + 1.4
                            self.fx.burst(ix, iy, C_RED, 18, 280)
                            self.fx.popup(ix - 30, iy, "FROZEN -30!", C_RED, 0.8)
                        else:
                            pts = 35 if it["kind"] == "GOLD" else 15
                            self.p_scores[s] += pts
                            self.fx.burst(ix, iy, col, 14, 220)
                            self.fx.popup(ix - 20, iy, f"+{pts}", col, 0.8)
                if not eaten:
                    kept.append(it)
            self.items = kept

            # HUD scores
            draw_chamfer_panel(canvas, glow, 20, 68, 250, 128, C_CYAN, 0.78, 10)
            cv2.putText(canvas, f"P1: {self.p_scores[0]}", (42, 110), cv2.FONT_HERSHEY_DUPLEX, 1.05, C_CYAN, 2, cv2.LINE_AA)
            draw_chamfer_panel(canvas, glow, W - 250, 68, W - 20, 128, C_MAGENTA, 0.78, 10)
            cv2.putText(canvas, f"P2: {self.p_scores[1]}", (W - 228, 110), cv2.FONT_HERSHEY_DUPLEX, 1.05, C_MAGENTA, 2, cv2.LINE_AA)
            put_centered(canvas, f"{rem:04.1f}s", W // 2, 112, 1.15, C_GOLD if rem > 7 else C_RED, 2, glow=glow)

        elif self.state == "GAMEOVER":
            win_txt = "PLAYER 1 WINS!" if self.p_scores[0] > self.p_scores[1] else (
                "PLAYER 2 WINS!" if self.p_scores[1] > self.p_scores[0] else "TIE GAME!"
            )
            draw_chamfer_panel(canvas, glow, W // 2 - 310, 240, W // 2 + 310, 480, C_GOLD, 0.86, 18)
            put_centered(canvas, win_txt, W // 2, 315, 1.25, C_GOLD, 3, glow=glow)
            put_centered(canvas, f"P1: {self.p_scores[0]}   VS   P2: {self.p_scores[1]}", W // 2, 378, 0.9, C_WHITE, 2)
            put_centered(canvas, "[SPACE] REMATCH   |   [ESC] HUB", W // 2, 442, 0.68, C_CYAN, 2, cv2.FONT_HERSHEY_SIMPLEX)


# =============================================================================
# GAME 4: POKER FACE GAUNTLET (1v1 Try-Not-To-Laugh + Live Fish-Eye Sabotage)
# =============================================================================
class PokerFaceGame(BaseGame):
    game_id = "poker_face"
    title = "POKER FACE GAUNTLET"
    tag = "1v1 // 45s"
    sensors = ["face"]
    accent = C_MAGENTA
    blurb = "Don't smile or laugh! Raise eyebrows to hit your opponent with Fish-Eye warp."
    controls = "SPACE: Start Duel  |  ESC: Hub"
    score_fmt = "{}% HP"

    def enter(self):
        super().enter()
        self.hp = [100.0, 100.0]
        self.sabotage_until = [0.0, 0.0]
        self.sabotage_cd = [0.0, 0.0]
        self.start_t = 0.0

    def on_key(self, key, now):
        if key == ord(" ") and self.state in ("READY", "GAMEOVER"):
            self.enter()
            self.state = "PLAYING"
            self.start_t = now

    def _fisheye_face(self, canvas, cx, cy, rad=125):
        x1, y1 = max(0, cx - rad), max(0, cy - rad)
        x2, y2 = min(W, cx + rad), min(H, cy + rad)
        if x2 - x1 < 40 or y2 - y1 < 40:
            return
        roi = canvas[y1:y2, x1:x2]
        rh, rw = roi.shape[:2]
        ys, xs = np.mgrid[0:rh, 0:rw].astype(np.float32)
        nx = (xs - rw * 0.5) / (rw * 0.5)
        ny = (ys - rh * 0.5) / (rh * 0.5)
        r = np.sqrt(nx * nx + ny * ny)
        factor = np.where(r < 1.0, np.power(np.clip(r, 1e-4, 1.0), 0.55) / np.clip(r, 1e-4, 1.0), 1.0)
        map_x = (nx * factor * rw * 0.5 + rw * 0.5).astype(np.float32)
        map_y = (ny * factor * rh * 0.5 + rh * 0.5).astype(np.float32)
        canvas[y1:y2, x1:x2] = cv2.remap(roi, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def update(self, raw_frame, mp_img, canvas, glow, models, ts_ms, dt, now):
        res = models.detect("face", mp_img, ts_ms)
        draw_game_topbar(canvas, glow, self.title, self.accent)
        cv2.line(canvas, (W // 2, 60), (W // 2, H), C_DIM, 2)

        faces = [None, None]
        if res.face_landmarks:
            for idx, flm in enumerate(res.face_landmarks):
                cx, cy = int(flm[1].x * W), int(flm[1].y * H)
                side = 0 if cx < W // 2 else 1
                smile = brow = 0.0
                if res.face_blendshapes and idx < len(res.face_blendshapes):
                    bs = {c.category_name: c.score for c in res.face_blendshapes[idx]}
                    smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
                    smile += 0.3 * 0.5 * (bs.get("cheekSquintLeft", 0.0) + bs.get("cheekSquintRight", 0.0))
                    brow = bs.get("browInnerUp", 0.0)
                faces[side] = (cx, cy, smile, brow, flm)

        if self.state == "READY":
            draw_chamfer_panel(canvas, glow, W // 2 - 370, 240, W // 2 + 370, 475, C_MAGENTA, 0.84, 18)
            put_centered(canvas, "POKER FACE GAUNTLET // 1v1", W // 2, 305, 1.12, C_MAGENTA, 2, glow=glow)
            put_centered(canvas, "SMILING DRAINS YOUR STONE-FACE SHIELD!", W // 2, 358, 0.70, C_RED, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "RAISE EYEBROWS TO FISH-EYE WARP YOUR OPPONENT!", W // 2, 396, 0.66, C_GOLD, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "PRESS [SPACE] TO START", W // 2, 446, 0.82, C_WHITE, 2)
            return

        if self.state == "PLAYING":
            rem = max(0.0, 45.0 - (now - self.start_t))
            for s in (0, 1):
                opp = 1 - s
                if faces[s] is not None:
                    cx, cy, smile, brow, flm = faces[s]
                    if now < self.sabotage_until[s]:
                        self._fisheye_face(canvas, cx, cy, 130)
                        for eid in (33, 263):
                            ex, ey = int(flm[eid].x * W), int(flm[eid].y * H)
                            cv2.circle(canvas, (ex, ey), 20, C_WHITE, -1)
                            cv2.circle(canvas, (ex + int(math.sin(now * 16) * 7), ey), 9, (0, 0, 0), -1)
                        put_centered(canvas, "SABOTAGED!", cx, cy - 135, 0.85, C_AMBER, 2, glow=glow)

                    if smile > 0.30:
                        self.hp[s] = max(0.0, self.hp[s] - dt * 42.0 * (smile / 0.35))
                        put_centered(canvas, "CRACKING!", cx, cy + 125, 0.82, C_RED, 2)

                    if brow > 0.55 and now > self.sabotage_cd[s]:
                        self.sabotage_cd[s] = now + 3.8
                        self.sabotage_until[opp] = now + 2.6
                        self.fx.popup(cx - 80, cy - 110, "WARP FIRED!", C_GOLD, 0.85)

            # Shield bars
            for s in (0, 1):
                bx = 30 if s == 0 else W // 2 + 30
                bw = W // 2 - 60
                col = C_CYAN if s == 0 else C_MAGENTA
                draw_chamfer_panel(canvas, glow, bx, 68, bx + bw, 132, col, 0.8, 10)
                cv2.putText(canvas, f"P{s+1} STONE SHIELD: {int(self.hp[s])}%", (bx + 16, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, C_WHITE, 2, cv2.LINE_AA)
                cv2.rectangle(canvas, (bx + 16, 106), (bx + bw - 16, 122), (35, 40, 52), -1)
                fill_w = int((bw - 32) * (self.hp[s] / 100.0))
                bar_col = col if self.hp[s] > 35 else C_RED
                cv2.rectangle(canvas, (bx + 16, 106), (bx + 16 + fill_w, 122), bar_col, -1)
                cv2.rectangle(glow, (bx + 16, 106), (bx + 16 + fill_w, 122), bar_col, -1)

            put_centered(canvas, f"{rem:04.1f}s", W // 2, 165, 0.9, C_GOLD, 2)
            if rem <= 0 or self.hp[0] <= 0 or self.hp[1] <= 0:
                self.state = "GAMEOVER"
                winner = 0 if self.hp[0] >= self.hp[1] else 1
                self.scores.record(self.game_id, f"P{winner+1}", int(max(self.hp)))

        elif self.state == "GAMEOVER":
            win_txt = "PLAYER 1 KEPT A POKER FACE!" if self.hp[0] > self.hp[1] else "PLAYER 2 KEPT A POKER FACE!"
            draw_chamfer_panel(canvas, glow, W // 2 - 340, 250, W // 2 + 340, 470, C_MAGENTA, 0.86, 18)
            put_centered(canvas, win_txt, W // 2, 320, 1.0, C_GOLD, 2, glow=glow)
            put_centered(canvas, f"P1: {int(self.hp[0])}%   |   P2: {int(self.hp[1])}%", W // 2, 380, 0.85, C_WHITE, 2)
            put_centered(canvas, "[SPACE] REMATCH   |   [ESC] HUB", W // 2, 438, 0.68, C_CYAN, 2, cv2.FONT_HERSHEY_SIMPLEX)


# =============================================================================
# GAME 7: NOSE-BRUSH SPEED PICTIONARY (2P Co-op)
# =============================================================================
class NosePictionaryGame(BaseGame):
    game_id = "nose_pictionary"
    title = "NOSE-BRUSH PICTIONARY"
    tag = "2P CO-OP // 60s"
    sensors = ["face"]
    accent = C_CYAN
    blurb = "Draw secret words with your nose tip! Raise eyebrows to lift the pen."
    controls = "SPACE: Start | Y/ENTER: Guessed | N: Skip | C: Clear"
    score_fmt = "{} WORDS"

    WORDS = [
        "ROCKET", "UMBRELLA", "GUITAR", "HOUSE", "CROWN", "PIZZA", "GLASSES",
        "TREE", "BICYCLE", "LIGHTNING", "HEART", "SWORD", "CLOCK", "SUN", "FISH", "ROBOT",
    ]

    def enter(self):
        super().enter()
        self.paint = np.zeros((H, W, 3), dtype=np.uint8)
        self.smooth_nose = None
        self.prev_pt = None
        self.word = random.choice(self.WORDS)
        self.guessed = 0
        self.start_t = 0.0

    def on_key(self, key, now):
        if key == ord(" ") and self.state in ("READY", "GAMEOVER"):
            self.enter()
            self.state = "PLAYING"
            self.start_t = now
        elif self.state == "PLAYING":
            if key in (ord("y"), 13):
                self.guessed += 1
                self.fx.popup(W // 2 - 60, H // 2, "GUESSED +1!", C_GREEN, 1.2)
                self.paint[:] = 0
                self.prev_pt = None
                self.word = random.choice(self.WORDS)
            elif key == ord("n"):
                self.paint[:] = 0
                self.prev_pt = None
                self.word = random.choice(self.WORDS)
            elif key == ord("c"):
                self.paint[:] = 0
                self.prev_pt = None

    def update(self, raw_frame, mp_img, canvas, glow, models, ts_ms, dt, now):
        res = models.detect("face", mp_img, ts_ms)
        draw_game_topbar(canvas, glow, self.title, self.accent, "[Y/ENTER] GUESSED  [N] SKIP  [C] CLEAR  [ESC] HUB")

        pen_up = False
        nose_px = None
        if res.face_landmarks:
            flm = res.face_landmarks[0]
            raw_pt = np.array([flm[1].x * W, flm[1].y * H], dtype=np.float32)
            self.smooth_nose = raw_pt if self.smooth_nose is None else 0.45 * raw_pt + 0.55 * self.smooth_nose
            nose_px = (int(self.smooth_nose[0]), int(self.smooth_nose[1]))
            if res.face_blendshapes:
                bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
                pen_up = bs.get("browInnerUp", 0.0) > 0.45

        if self.state == "READY":
            draw_chamfer_panel(canvas, glow, W // 2 - 360, 240, W // 2 + 360, 470, C_CYAN, 0.84, 18)
            put_centered(canvas, "NOSE-BRUSH PICTIONARY", W // 2, 305, 1.15, C_CYAN, 2, glow=glow)
            put_centered(canvas, "DRAW WITH YOUR NOSE  |  RAISE EYEBROWS = PEN UP", W // 2, 360, 0.66, C_WHITE, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "TEAMMATE GUESSES -> PRESS [ENTER] OR [Y] FOR +1", W // 2, 396, 0.66, C_GREEN, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "PRESS [SPACE] TO START 60s ROUND", W // 2, 445, 0.80, C_GOLD, 2)
            return

        if self.state == "PLAYING":
            rem = max(0.0, 60.0 - (now - self.start_t))
            if rem <= 0:
                self.state = "GAMEOVER"
                self.scores.record(self.game_id, f"DUO-{random.randint(10,99)}", self.guessed)
                return

            if nose_px is not None:
                if not pen_up and self.prev_pt is not None:
                    cv2.line(self.paint, self.prev_pt, nose_px, C_CYAN, 6, cv2.LINE_AA)
                self.prev_pt = None if pen_up else nose_px

            canvas[:] = cv2.add(canvas, self.paint)
            glow[:] = cv2.add(glow, self.paint)

            if nose_px is not None:
                col = C_AMBER if pen_up else C_GREEN
                cv2.circle(canvas, nose_px, 10, col, 2, cv2.LINE_AA)
                cv2.putText(canvas, "PEN UP" if pen_up else "DRAWING", (nose_px[0] + 14, nose_px[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)

            draw_chamfer_panel(canvas, glow, 20, 68, 340, 134, C_GOLD, 0.82, 10)
            cv2.putText(canvas, f"PROMPT: {self.word}", (36, 110), cv2.FONT_HERSHEY_DUPLEX, 0.88, C_GOLD, 2, cv2.LINE_AA)
            draw_chamfer_panel(canvas, glow, W - 300, 68, W - 20, 134, C_CYAN, 0.82, 10)
            cv2.putText(canvas, f"SCORE: {self.guessed}  |  {rem:04.1f}s", (W - 280, 110),
                        cv2.FONT_HERSHEY_DUPLEX, 0.78, C_WHITE, 2, cv2.LINE_AA)

        elif self.state == "GAMEOVER":
            draw_chamfer_panel(canvas, glow, W // 2 - 300, 245, W // 2 + 300, 465, C_CYAN, 0.86, 18)
            put_centered(canvas, "TIME'S UP!", W // 2, 315, 1.25, C_GOLD, 3, glow=glow)
            put_centered(canvas, f"WORDS GUESSED: {self.guessed}", W // 2, 378, 0.95, C_GREEN, 2)
            put_centered(canvas, "[SPACE] PLAY AGAIN   |   [ESC] HUB", W // 2, 435, 0.68, C_WHITE, 2, cv2.FONT_HERSHEY_SIMPLEX)


# =============================================================================
# GAME 9: HEAD-TOWER BALANCE STACKER (1P Forehead Physics Tray)
# =============================================================================
class HeadTowerGame(BaseGame):
    game_id = "head_tower"
    title = "HEAD-TOWER STACKER"
    tag = "1P // 45s"
    sensors = ["face"]
    accent = C_GREEN
    blurb = "Balance falling neon blocks on a virtual tray anchored to your forehead!"
    controls = "SPACE: Start 45s Stack  |  ESC: Hub"
    score_fmt = "{} BLOCKS"

    def enter(self):
        super().enter()
        self.stack = []
        self.best_stack = 0
        self.sway = 0.0
        self.sway_vel = 0.0
        self.prev_tx = W * 0.5
        self.falling = None
        self.start_t = 0.0

    def on_key(self, key, now):
        if key == ord(" ") and self.state in ("READY", "GAMEOVER"):
            self.enter()
            self.state = "PLAYING"
            self.start_t = now

    def update(self, raw_frame, mp_img, canvas, glow, models, ts_ms, dt, now):
        res = models.detect("face", mp_img, ts_ms)
        draw_game_topbar(canvas, glow, self.title, self.accent)

        tx, ty, roll = W * 0.5, H * 0.65, 0.0
        if res.face_landmarks:
            flm = res.face_landmarks[0]
            tx = flm[10].x * W
            ty = max(210.0, flm[10].y * H - 22.0)
            roll = math.atan2((flm[263].y - flm[33].y) * H, (flm[263].x - flm[33].x) * W)

        # Draw forehead tray
        half_w = 82
        p1 = (int(tx - math.cos(roll) * half_w), int(ty - math.sin(roll) * half_w))
        p2 = (int(tx + math.cos(roll) * half_w), int(ty + math.sin(roll) * half_w))
        cv2.line(canvas, p1, p2, C_WHITE, 6, cv2.LINE_AA)
        cv2.line(glow, p1, p2, C_GREEN, 10, cv2.LINE_AA)

        if self.state == "READY":
            draw_chamfer_panel(canvas, glow, W // 2 - 360, 240, W // 2 + 360, 460, C_GREEN, 0.84, 18)
            put_centered(canvas, "HEAD-TOWER STACKER", W // 2, 305, 1.2, C_GREEN, 2, glow=glow)
            put_centered(canvas, "MOVE LEFT/RIGHT TO CATCH CRATES ON YOUR FOREHEAD", W // 2, 358, 0.64, C_WHITE, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "COUNTER-TILT YOUR HEAD SO THE TOWER DOESN'T TOPPLE!", W // 2, 392, 0.64, C_GOLD, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "PRESS [SPACE] TO START", W // 2, 438, 0.82, C_CYAN, 2)
            return

        if self.state == "PLAYING":
            rem = max(0.0, 45.0 - (now - self.start_t))
            if rem <= 0:
                self.state = "GAMEOVER"
                self.scores.record(self.game_id, f"STACK-{random.randint(10,99)}", self.best_stack)
                return

            # Tower sway physics
            lateral_v = (tx - self.prev_tx) / max(0.001, dt)
            self.prev_tx = tx
            n = len(self.stack)
            if n > 0:
                gravity_torque = math.sin(self.sway) * (2.6 + n * 0.42)
                head_torque = (roll * 5.2) - (lateral_v * 0.0016)
                self.sway_vel += (gravity_torque + head_torque) * dt
                self.sway_vel *= 0.94
                self.sway += self.sway_vel * dt

                if abs(self.sway) > 0.56:  # ~32 deg topple
                    self.fx.burst(tx, ty - n * 28, C_RED, 26, 300)
                    self.fx.popup(tx - 70, ty - 60, "TOPPLED!", C_RED, 1.1)
                    self.stack.clear()
                    self.sway = self.sway_vel = 0.0

            # Draw stacked blocks
            top_x, top_y = tx, ty
            for idx, col in enumerate(self.stack):
                bx = tx + math.sin(self.sway) * ((idx + 1) * 32)
                by = ty - math.cos(self.sway) * ((idx + 1) * 32)
                cv2.rectangle(canvas, (int(bx - 42), int(by - 15)), (int(bx + 42), int(by + 15)), col, -1)
                cv2.rectangle(canvas, (int(bx - 42), int(by - 15)), (int(bx + 42), int(by + 15)), C_WHITE, 2)
                cv2.rectangle(glow, (int(bx - 42), int(by - 15)), (int(bx + 42), int(by + 15)), col, 2)
                top_x, top_y = bx, by - 16

            # Falling crate
            if self.falling is None:
                self.falling = {
                    "x": random.randint(240, W - 240), "y": 80.0,
                    "vy": 210.0 + len(self.stack) * 14.0,
                    "col": random.choice([C_CYAN, C_GOLD, C_MAGENTA, C_AMBER]),
                }
            f = self.falling
            f["y"] += f["vy"] * dt
            fx, fy = int(f["x"]), int(f["y"])
            cv2.rectangle(canvas, (fx - 42, fy - 15), (fx + 42, fy + 15), f["col"], -1)
            cv2.rectangle(glow, (fx - 42, fy - 15), (fx + 42, fy + 15), f["col"], 3)

            if abs(fy - top_y) < 28 and abs(fx - top_x) < 76:
                self.stack.append(f["col"])
                self.best_stack = max(self.best_stack, len(self.stack))
                self.sway_vel += ((fx - top_x) / 76.0) * 0.45
                self.fx.burst(fx, fy, f["col"], 12, 180)
                self.fx.popup(fx - 25, fy - 20, f"HEIGHT {len(self.stack)}!", C_GOLD, 0.8)
                self.falling = None
            elif fy > H:
                self.falling = None

            draw_chamfer_panel(canvas, glow, 20, 68, 310, 134, C_GREEN, 0.82, 10)
            cv2.putText(canvas, f"STACK: {len(self.stack)}  (BEST: {self.best_stack})", (36, 110),
                        cv2.FONT_HERSHEY_DUPLEX, 0.78, C_GREEN, 2, cv2.LINE_AA)
            draw_chamfer_panel(canvas, glow, W - 210, 68, W - 20, 134, C_CYAN, 0.82, 10)
            cv2.putText(canvas, f"{rem:04.1f}s", (W - 175, 112), cv2.FONT_HERSHEY_DUPLEX, 1.0, C_WHITE, 2, cv2.LINE_AA)

        elif self.state == "GAMEOVER":
            draw_chamfer_panel(canvas, glow, W // 2 - 300, 245, W // 2 + 300, 465, C_GREEN, 0.86, 18)
            put_centered(canvas, "STACK COMPLETE!", W // 2, 315, 1.2, C_GOLD, 3, glow=glow)
            put_centered(canvas, f"PEAK TOWER HEIGHT: {self.best_stack} BLOCKS", W // 2, 378, 0.88, C_GREEN, 2)
            put_centered(canvas, "[SPACE] PLAY AGAIN   |   [ESC] HUB", W // 2, 438, 0.68, C_WHITE, 2, cv2.FONT_HERSHEY_SIMPLEX)
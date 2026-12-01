from collections import defaultdict, deque
import math
import random

import cv2
import numpy as np

from engine import (
    BaseGame, C_AMBER, C_CYAN, C_DARK, C_DIM, C_GOLD, C_GREEN, C_MAGENTA,
    C_RED, C_WHITE, H, W, draw_chamfer_panel, draw_game_topbar, put_centered,
)


# =============================================================================
# GAME 2: CYBER-SLASH DUEL (1v1 Split-Screen Hand Blade Arcade)
# =============================================================================
class CyberSlashGame(BaseGame):
    game_id = "cyber_slash"
    title = "CYBER-SLASH DUEL"
    tag = "1v1 // 35s"
    sensors = ["hand"]
    accent = C_CYAN
    blurb = "1v1 Fruit Ninja: Slice glowing orbs with your index-finger laser blade!"
    controls = "SPACE: Start 1v1  |  ESC: Hub"
    score_fmt = "{} PTS"

    def enter(self):
        super().enter()
        self.p_scores = [0, 0]
        self.trails = [deque(maxlen=10), deque(maxlen=10)]
        self.orbs = []
        self.spawn_cd = 0.0
        self.start_t = 0.0

    def on_key(self, key, now):
        if key == ord(" ") and self.state in ("READY", "GAMEOVER"):
            self.enter()
            self.state = "PLAYING"
            self.start_t = now

    def update(self, raw_frame, mp_img, canvas, glow, models, ts_ms, dt, now):
        res = models.detect("hand", mp_img, ts_ms)
        draw_game_topbar(canvas, glow, self.title, self.accent)
        cv2.line(canvas, (W // 2, 60), (W // 2, H), C_DIM, 2)

        tips = [None, None]
        if res.hand_landmarks:
            for hlm in res.hand_landmarks:
                tx, ty = int(hlm[8].x * W), int(hlm[8].y * H)
                side = 0 if tx < W // 2 else 1
                tips[side] = (tx, ty)

        for s in (0, 1):
            col = C_CYAN if s == 0 else C_MAGENTA
            if tips[s] is not None:
                self.trails[s].append(tips[s])
            elif len(self.trails[s]) > 0:
                self.trails[s].popleft()
            pts = list(self.trails[s])
            for i in range(1, len(pts)):
                thick = max(2, int((i / len(pts)) * 10))
                cv2.line(canvas, pts[i - 1], pts[i], C_WHITE, max(1, thick // 2), cv2.LINE_AA)
                cv2.line(glow, pts[i - 1], pts[i], col, thick + 3, cv2.LINE_AA)

        if self.state == "READY":
            draw_chamfer_panel(canvas, glow, W // 2 - 360, 240, W // 2 + 360, 470, C_CYAN, 0.84, 18)
            put_centered(canvas, "CYBER-SLASH // 1v1 BLADE DUEL", W // 2, 305, 1.1, C_CYAN, 2, glow=glow)
            put_centered(canvas, "SWIPE INDEX FINGER TO SLICE CYAN (+10) & GOLD (+30) ORBS", W // 2, 360, 0.62, C_WHITE, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "AVOID RED HAZARD MINES (-25)", W // 2, 396, 0.68, C_RED, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "PRESS [SPACE] TO START", W // 2, 444, 0.82, C_GOLD, 2)
            return

        if self.state == "PLAYING":
            rem = max(0.0, 35.0 - (now - self.start_t))
            if rem <= 0:
                self.state = "GAMEOVER"
                w_idx = 0 if self.p_scores[0] >= self.p_scores[1] else 1
                self.scores.record(self.game_id, f"P{w_idx+1}", max(self.p_scores))
                return

            self.spawn_cd -= dt
            if self.spawn_cd <= 0:
                self.spawn_cd = 0.58
                for s in (0, 1):
                    x_min = 90 if s == 0 else W // 2 + 90
                    x_max = W // 2 - 90 if s == 0 else W - 90
                    kind = random.choices(["CORE", "GOLD", "BOMB"], weights=[55, 22, 23])[0]
                    self.orbs.append({
                        "side": s, "x": float(random.randint(x_min, x_max)), "y": float(H - 10),
                        "vx": random.uniform(-110, 110), "vy": random.uniform(-760, -610), "kind": kind,
                    })

            kept = []
            for o in self.orbs:
                o["vy"] += 760.0 * dt
                o["x"] += o["vx"] * dt
                o["y"] += o["vy"] * dt
                s = o["side"]
                lo, hi = (35, W // 2 - 35) if s == 0 else (W // 2 + 35, W - 35)
                if o["x"] < lo or o["x"] > hi:
                    o["vx"] *= -1
                    o["x"] = max(lo, min(hi, o["x"]))
                if o["y"] > H + 40:
                    continue

                ox, oy = int(o["x"]), int(o["y"])
                col = C_CYAN if o["kind"] == "CORE" else (C_GOLD if o["kind"] == "GOLD" else C_RED)
                r = 30 if o["kind"] != "GOLD" else 24
                cv2.circle(canvas, (ox, oy), r, col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (ox, oy), r, C_WHITE, 2, cv2.LINE_AA)
                cv2.circle(glow, (ox, oy), r + 5, col, 4, cv2.LINE_AA)

                hit = False
                if len(self.trails[s]) >= 2:
                    p_cur, p_prev = self.trails[s][-1], self.trails[s][-2]
                    speed = math.hypot(p_cur[0] - p_prev[0], p_cur[1] - p_prev[1])
                    if speed > 8 and math.hypot(p_cur[0] - ox, p_cur[1] - oy) < r + 26:
                        hit = True
                        if o["kind"] == "BOMB":
                            self.p_scores[s] = max(0, self.p_scores[s] - 25)
                            self.fx.burst(ox, oy, C_RED, 22, 320)
                            self.fx.popup(ox - 25, oy, "-25!", C_RED, 0.9)
                        else:
                            pts = 30 if o["kind"] == "GOLD" else 10
                            self.p_scores[s] += pts
                            self.fx.burst(ox, oy, col, 16, 260)
                            self.fx.popup(ox - 20, oy, f"+{pts}", col, 0.85)
                if not hit:
                    kept.append(o)
            self.orbs = kept

            draw_chamfer_panel(canvas, glow, 20, 68, 250, 128, C_CYAN, 0.8, 10)
            cv2.putText(canvas, f"P1: {self.p_scores[0]}", (42, 110), cv2.FONT_HERSHEY_DUPLEX, 1.05, C_CYAN, 2, cv2.LINE_AA)
            draw_chamfer_panel(canvas, glow, W - 250, 68, W - 20, 128, C_MAGENTA, 0.8, 10)
            cv2.putText(canvas, f"P2: {self.p_scores[1]}", (W - 228, 110), cv2.FONT_HERSHEY_DUPLEX, 1.05, C_MAGENTA, 2, cv2.LINE_AA)
            put_centered(canvas, f"{rem:04.1f}s", W // 2, 112, 1.15, C_GOLD if rem > 7 else C_RED, 2, glow=glow)

        elif self.state == "GAMEOVER":
            win_txt = "PLAYER 1 WINS!" if self.p_scores[0] > self.p_scores[1] else (
                "PLAYER 2 WINS!" if self.p_scores[1] > self.p_scores[0] else "DRAW!"
            )
            draw_chamfer_panel(canvas, glow, W // 2 - 300, 245, W // 2 + 300, 470, C_CYAN, 0.86, 18)
            put_centered(canvas, win_txt, W // 2, 315, 1.2, C_GOLD, 3, glow=glow)
            put_centered(canvas, f"P1: {self.p_scores[0]}   VS   P2: {self.p_scores[1]}", W // 2, 380, 0.9, C_WHITE, 2)
            put_centered(canvas, "[SPACE] REMATCH   |   [ESC] HUB", W // 2, 440, 0.68, C_CYAN, 2, cv2.FONT_HERSHEY_SIMPLEX)


# =============================================================================
# GAME 5: COLOR-THIEF SCAVENGER BLITZ (1v1 Pure OpenCV CIELAB Match)
# =============================================================================
class ColorThiefGame(BaseGame):
    game_id = "color_thief"
    title = "COLOR-THIEF BLITZ"
    tag = "1v1 // FIRST TO 5"
    sensors = []
    accent = C_AMBER
    blurb = "First player to shove a real-world object matching the target color wins the point!"
    controls = "SPACE: Start Blitz  |  N: New Color  |  ESC: Hub"
    score_fmt = "{} PTS"

    PALETTE = [
        ("CRIMSON RED", (45, 45, 225)),
        ("ELECTRIC BLUE", (225, 95, 35)),
        ("NEON GREEN", (65, 210, 65)),
        ("SUN YELLOW", (45, 225, 235)),
        ("BRIGHT ORANGE", (30, 140, 240)),
        ("ROYAL PURPLE", (200, 65, 165)),
    ]

    def enter(self):
        super().enter()
        self.p_scores = [0, 0]
        self.target = random.choice(self.PALETTE)
        self.round_start = 0.0
        self.hold_frames = [0, 0]
        self.last_winner = ""

    def _next_color(self, now):
        choices = [c for c in self.PALETTE if c[0] != self.target[0]]
        self.target = random.choice(choices)
        self.round_start = now
        self.hold_frames = [0, 0]

    def on_key(self, key, now):
        if key == ord(" ") and self.state in ("READY", "GAMEOVER"):
            self.enter()
            self.state = "PLAYING"
            self._next_color(now)
        elif key == ord("n") and self.state == "PLAYING":
            self._next_color(now)

    def _color_match_ratio(self, bgr_roi, target_bgr):
        hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
        sat_ok = (hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 55)
        lab_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        t_lab = cv2.cvtColor(np.uint8([[target_bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        # Weight chroma channels (a, b) heavily to resist booth lighting shifts
        da = lab_roi[:, :, 1] - t_lab[1]
        db = lab_roi[:, :, 2] - t_lab[2]
        dl = (lab_roi[:, :, 0] - t_lab[0]) * 0.35
        dist = np.sqrt(da * da + db * db + dl * dl)
        matched = (dist < 36.0) & sat_ok
        return float(np.mean(matched))

    def update(self, raw_frame, mp_img, canvas, glow, models, ts_ms, dt, now):
        draw_game_topbar(canvas, glow, self.title, self.accent)
        boxes = [(110, 260, 410, 560), (W - 410, 260, W - 110, 560)]

        if self.state == "READY":
            draw_chamfer_panel(canvas, glow, W // 2 - 370, 240, W // 2 + 370, 470, C_AMBER, 0.84, 18)
            put_centered(canvas, "COLOR-THIEF SCAVENGER BLITZ", W // 2, 305, 1.1, C_AMBER, 2, glow=glow)
            put_centered(canvas, "GRAB ANYTHING (PHONES, SHOES, BOTTLES, LANYARDS)!", W // 2, 360, 0.65, C_WHITE, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "SHOVE THE TARGET COLOR INTO YOUR BOX FIRST -> 5 POINTS WINS", W // 2, 396, 0.62, C_GREEN, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "PRESS [SPACE] TO START", W // 2, 444, 0.82, C_GOLD, 2)
            return

        if self.state == "PLAYING":
            t_name, t_bgr = self.target
            rem = max(0.0, 9.0 - (now - self.round_start))
            if rem <= 0:
                self._next_color(now)

            # Target Color Swatch Center HUD
            draw_chamfer_panel(canvas, glow, W // 2 - 220, 72, W // 2 + 220, 222, t_bgr, 0.84, 14)
            cv2.rectangle(canvas, (W // 2 - 190, 90), (W // 2 - 105, 175), t_bgr, -1)
            cv2.rectangle(canvas, (W // 2 - 190, 90), (W // 2 - 105, 175), C_WHITE, 2)
            cv2.putText(canvas, "FIND COLOR:", (W // 2 - 88, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_DIM, 1, cv2.LINE_AA)
            cv2.putText(canvas, t_name, (W // 2 - 88, 156), cv2.FONT_HERSHEY_DUPLEX, 0.82, C_WHITE, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"TIME: {rem:03.1f}s", (W // 2 - 88, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.64, C_GOLD, 2, cv2.LINE_AA)

            for s, (x1, y1, x2, y2) in enumerate(boxes):
                col = C_CYAN if s == 0 else C_MAGENTA
                roi = raw_frame[y1:y2, x1:x2]
                ratio = self._color_match_ratio(roi, t_bgr)
                self.hold_frames[s] = self.hold_frames[s] + 1 if ratio > 0.36 else 0

                # Bright border pulses green as fill nears lock
                bcol = C_GREEN if ratio > 0.36 else col
                cv2.rectangle(canvas, (x1, y1), (x2, y2), bcol, 3)
                cv2.rectangle(glow, (x1, y1), (x2, y2), bcol, 4)
                put_centered(canvas, f"P{s+1} ZONE  |  SCORE: {self.p_scores[s]}/5", (x1 + x2) // 2, y1 - 14, 0.72, col, 2)

                # Fill meter bar
                pct = min(1.0, ratio / 0.36)
                cv2.rectangle(canvas, (x1, y2 + 12), (x2, y2 + 30), (35, 42, 54), -1)
                cv2.rectangle(canvas, (x1, y2 + 12), (x1 + int((x2 - x1) * pct), y2 + 30), bcol, -1)

                if self.hold_frames[s] >= 5:
                    self.p_scores[s] += 1
                    self.fx.burst((x1 + x2) // 2, (y1 + y2) // 2, t_bgr, 24, 300)
                    self.fx.popup((x1 + x2) // 2 - 70, y1 + 80, f"P{s+1} SCORES!", C_GOLD, 1.1)
                    if self.p_scores[s] >= 5:
                        self.state = "GAMEOVER"
                        self.last_winner = f"PLAYER {s+1}"
                        self.scores.record(self.game_id, f"P{s+1}", self.p_scores[s])
                        return
                    self._next_color(now)
                    break

        elif self.state == "GAMEOVER":
            draw_chamfer_panel(canvas, glow, W // 2 - 310, 245, W // 2 + 310, 470, C_AMBER, 0.86, 18)
            put_centered(canvas, f"{self.last_winner} WINS!", W // 2, 318, 1.25, C_GOLD, 3, glow=glow)
            put_centered(canvas, f"FINAL SCORE  P1 {self.p_scores[0]}  -  {self.p_scores[1]} P2", W // 2, 382, 0.88, C_WHITE, 2)
            put_centered(canvas, "[SPACE] REMATCH   |   [ESC] HUB", W // 2, 442, 0.68, C_CYAN, 2, cv2.FONT_HERSHEY_SIMPLEX)


# =============================================================================
# GAME 6: MIND-READER RPS AI (1P Best-of-7 + 2nd-Order Markov Predictor)
# =============================================================================
class MindReaderRPSGame(BaseGame):
    game_id = "mind_reader_rps"
    title = "MIND-READER RPS AI"
    tag = "1P // BEST OF 7"
    sensors = ["hand"]
    accent = C_GREEN
    blurb = "Beat an AI using a 2nd-order Markov brain that learns your RPS habits!"
    controls = "SPACE: Start / Next Throw  |  ESC: Hub"
    score_fmt = "{} WINS"

    BEATS = {"ROCK": "SCISSORS", "PAPER": "ROCK", "SCISSORS": "PAPER"}
    COUNTER = {"ROCK": "PAPER", "PAPER": "SCISSORS", "SCISSORS": "ROCK"}

    def enter(self):
        super().enter()
        self.p_wins = 0
        self.ai_wins = 0
        self.history = []
        self.markov = defaultdict(lambda: defaultdict(int))
        self.substate = "WAIT"  # COUNTDOWN, RESULT
        self.sub_t = 0.0
        self.ai_move = "ROCK"
        self.p_move = "NONE"
        self.taunt = "SHOW ME YOUR HAND. I ALREADY KNOW YOUR NEXT MOVE."

    def on_key(self, key, now):
        if key == ord(" "):
            if self.state in ("READY", "GAMEOVER"):
                self.enter()
                self.state = "PLAYING"
                self.substate = "COUNTDOWN"
                self.sub_t = now
            elif self.state == "PLAYING" and self.substate == "RESULT":
                if self.p_wins >= 4 or self.ai_wins >= 4:
                    self.state = "GAMEOVER"
                    self.scores.record(self.game_id, f"HUMAN-{random.randint(10,99)}", self.p_wins)
                else:
                    self.substate = "COUNTDOWN"
                    self.sub_t = now

    def _classify_hand(self, hlm):
        wrist = np.array([hlm[0].x, hlm[0].y])
        extended = []
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            d_tip = np.linalg.norm(np.array([hlm[tip].x, hlm[tip].y]) - wrist)
            d_pip = np.linalg.norm(np.array([hlm[pip].x, hlm[pip].y]) - wrist)
            extended.append(d_tip > d_pip * 1.12)
        cnt = sum(extended)
        if cnt == 0:
            return "ROCK"
        if cnt >= 4:
            return "PAPER"
        if extended[0] and extended[1] and not extended[2] and not extended[3]:
            return "SCISSORS"
        return "UNKNOWN"

    def _predict_counter(self):
        if len(self.history) >= 2:
            key = (self.history[-2], self.history[-1])
            counts = self.markov[key]
            if counts:
                pred = max(counts.items(), key=lambda kv: kv[1])[0]
                return self.COUNTER[pred], f"PATTERN DETECTED -> PREDICTED {pred}!"
        if self.history:
            pred = self.history[-1]
            return self.COUNTER[pred], f"HUMANS REPEAT OR COUNTER {pred}. LOCKED."
        return random.choice(["ROCK", "PAPER", "SCISSORS"]), "CALIBRATING YOUR NEURAL HABITS..."

    def update(self, raw_frame, mp_img, canvas, glow, models, ts_ms, dt, now):
        res = models.detect("hand", mp_img, ts_ms)
        draw_game_topbar(canvas, glow, self.title, self.accent)

        live_gesture = "NONE"
        if res.hand_landmarks:
            hlm = res.hand_landmarks[0]
            live_gesture = self._classify_hand(hlm)
            for lm in hlm:
                cv2.circle(canvas, (int(lm.x * W), int(lm.y * H)), 4, C_GREEN, -1)

        if self.state == "READY":
            draw_chamfer_panel(canvas, glow, W // 2 - 360, 240, W // 2 + 360, 470, C_GREEN, 0.84, 18)
            put_centered(canvas, "MIND-READER RPS // AI DUEL", W // 2, 305, 1.15, C_GREEN, 2, glow=glow)
            put_centered(canvas, "FIRST TO 4 WINS  |  HOLD ROCK, PAPER, OR SCISSORS ON SHOOT!", W // 2, 362, 0.62, C_WHITE, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, f"LIVE HAND READOUT: {live_gesture}", W // 2, 400, 0.70, C_GOLD, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "PRESS [SPACE] TO CHALLENGE THE AI", W // 2, 446, 0.80, C_CYAN, 2)
            return

        if self.state == "PLAYING":
            draw_chamfer_panel(canvas, glow, 30, 70, 310, 140, C_CYAN, 0.82, 10)
            cv2.putText(canvas, f"HUMAN: {self.p_wins}/4", (52, 116), cv2.FONT_HERSHEY_DUPLEX, 1.0, C_CYAN, 2, cv2.LINE_AA)
            draw_chamfer_panel(canvas, glow, W - 310, 70, W - 30, 140, C_RED, 0.82, 10)
            cv2.putText(canvas, f"AI: {self.ai_wins}/4", (W - 265, 116), cv2.FONT_HERSHEY_DUPLEX, 1.0, C_RED, 2, cv2.LINE_AA)

            draw_chamfer_panel(canvas, glow, W // 2 - 390, H - 96, W // 2 + 390, H - 24, C_GOLD, 0.82, 10)
            put_centered(canvas, self.taunt, W // 2, H - 52, 0.62, C_GOLD, 2, cv2.FONT_HERSHEY_SIMPLEX)

            if self.substate == "COUNTDOWN":
                el = now - self.sub_t
                if el < 2.2:
                    beat = "ROCK..." if el < 0.7 else ("PAPER..." if el < 1.4 else "SCISSORS...")
                    put_centered(canvas, beat, W // 2, H // 2, 2.0, C_AMBER, 4, glow=glow)
                    put_centered(canvas, f"DETECTED: {live_gesture}", W // 2, H // 2 + 75, 0.75, C_WHITE, 2)
                else:
                    self.p_move = live_gesture
                    self.ai_move, self.taunt = self._predict_counter()
                    if self.p_move in ("ROCK", "PAPER", "SCISSORS"):
                        if len(self.history) >= 2:
                            self.markov[(self.history[-2], self.history[-1])][self.p_move] += 1
                        self.history.append(self.p_move)
                        if self.p_move == self.ai_move:
                            self.taunt = "DRAW! MY NEURAL WEIGHTS ARE LOCKING ON..."
                        elif self.BEATS[self.p_move] == self.ai_move:
                            self.p_wins += 1
                            self.taunt = "IMPOSSIBLE! YOU GOT LUCKY. RECALIBRATING..."
                            self.fx.burst(W // 2, H // 2, C_GREEN, 22, 280)
                        else:
                            self.ai_wins += 1
                            self.taunt = f"TOO EASY. {self.ai_move} CRUSHES {self.p_move}!"
                            self.fx.burst(W // 2, H // 2, C_RED, 22, 280)
                    else:
                        self.taunt = "NO VALID HAND DETECTED! HOLD CLOSER & PRESS SPACE."
                    self.substate = "RESULT"
            else:
                draw_chamfer_panel(canvas, glow, W // 2 - 340, 220, W // 2 + 340, 460, C_CYAN, 0.85, 18)
                put_centered(canvas, f"YOU: {self.p_move}   VS   AI: {self.ai_move}", W // 2, 310, 1.05, C_WHITE, 2, glow=glow)
                put_centered(canvas, "PRESS [SPACE] FOR NEXT ROUND", W // 2, 405, 0.8, C_GREEN, 2)

        elif self.state == "GAMEOVER":
            win_txt = "YOU OUTSMARTED THE AI!" if self.p_wins > self.ai_wins else "THE AI READ YOUR MIND!"
            draw_chamfer_panel(canvas, glow, W // 2 - 330, 245, W // 2 + 330, 470, C_GREEN, 0.86, 18)
            put_centered(canvas, win_txt, W // 2, 318, 1.1, C_GOLD, 3, glow=glow)
            put_centered(canvas, f"FINAL  HUMAN {self.p_wins}  -  {self.ai_wins} AI", W // 2, 382, 0.9, C_WHITE, 2)
            put_centered(canvas, "[SPACE] REMATCH   |   [ESC] HUB", W // 2, 442, 0.68, C_CYAN, 2, cv2.FONT_HERSHEY_SIMPLEX)


# =============================================================================
# GAME 8: FINGER-SPRINT 100M DASH (1v1 Tabletop Index/Middle Gait Race)
# =============================================================================
class FingerSprintGame(BaseGame):
    game_id = "finger_sprint"
    title = "FINGER-SPRINT 100M"
    tag = "1v1 // RACE"
    sensors = ["hand"]
    accent = C_GOLD
    blurb = "Alternate your index & middle fingers like running legs to sprint 100m!"
    controls = "SPACE: Start Race  |  ESC: Hub"
    score_fmt = "{:.2f}s"
    lower_is_better = True

    def enter(self):
        super().enter()
        self.dist = [0.0, 0.0]
        self.last_leg = [0, 0]  # -1 = index higher, +1 = middle higher
        self.start_t = 0.0
        self.win_time = 0.0
        self.winner = 0

    def on_key(self, key, now):
        if key == ord(" ") and self.state in ("READY", "GAMEOVER"):
            self.enter()
            self.state = "PLAYING"
            self.start_t = now

    def update(self, raw_frame, mp_img, canvas, glow, models, ts_ms, dt, now):
        res = models.detect("hand", mp_img, ts_ms)
        draw_game_topbar(canvas, glow, self.title, self.accent)
        cv2.line(canvas, (W // 2, 60), (W // 2, H - 240), C_DIM, 2)

        if res.hand_landmarks:
            for hlm in res.hand_landmarks:
                ix, iy = int(hlm[8].x * W), int(hlm[8].y * H)
                mx, my = int(hlm[12].x * W), int(hlm[12].y * H)
                side = 0 if (ix + mx) * 0.5 < W // 2 else 1
                col = C_CYAN if side == 0 else C_MAGENTA
                cv2.circle(canvas, (ix, iy), 10, col, -1)
                cv2.circle(canvas, (mx, my), 10, C_GOLD, -1)
                cv2.line(glow, (ix, iy), (mx, my), col, 4)

                if self.state == "PLAYING":
                    diff = hlm[12].y - hlm[8].y  # positive = index higher
                    cur_leg = 1 if diff > 0.028 else (-1 if diff < -0.028 else 0)
                    if cur_leg != 0 and cur_leg != self.last_leg[side]:
                        self.last_leg[side] = cur_leg
                        self.dist[side] = min(100.0, self.dist[side] + 3.4)
                        self.fx.burst((ix + mx) // 2, (iy + my) // 2, col, 4, 120, 3, 0.35)

        if self.state == "READY":
            draw_chamfer_panel(canvas, glow, W // 2 - 370, 200, W // 2 + 370, 425, C_GOLD, 0.84, 18)
            put_centered(canvas, "FINGER-SPRINT 100M DASH", W // 2, 265, 1.15, C_GOLD, 2, glow=glow)
            put_centered(canvas, "HOLD 1 HAND ON YOUR SIDE (LEFT = P1, RIGHT = P2)", W // 2, 318, 0.66, C_CYAN, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "RUN YOUR INDEX & MIDDLE FINGERS ALTERNATELY TO SPRINT!", W // 2, 354, 0.64, C_WHITE, 2, cv2.FONT_HERSHEY_SIMPLEX)
            put_centered(canvas, "PRESS [SPACE] FOR STARTING GUN", W // 2, 400, 0.82, C_GREEN, 2)
            return

        # Stadium Track Overlay (Bottom)
        draw_chamfer_panel(canvas, glow, 30, H - 220, W - 30, H - 20, C_GOLD, 0.86, 14)
        tx1, tx2 = 120, W - 110
        cv2.line(canvas, (tx2, H - 205), (tx2, H - 35), C_WHITE, 4)
        for s, y in [(0, H - 155), (1, H - 80)]:
            col = C_CYAN if s == 0 else C_MAGENTA
            cv2.line(canvas, (tx1, y), (tx2, y), (60, 72, 90), 4)
            rx = int(tx1 + (self.dist[s] / 100.0) * (tx2 - tx1))
            cv2.line(glow, (tx1, y), (rx, y), col, 8)
            cv2.circle(canvas, (rx, y), 16, C_WHITE, -1)
            cv2.circle(glow, (rx, y), 20, col, 4)
            cv2.putText(canvas, f"P{s+1}: {self.dist[s]:04.1f}m", (42, y + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)

        if self.state == "PLAYING":
            el = now - self.start_t
            put_centered(canvas, f"RACE CLOCK: {el:05.2f}s", W // 2, 112, 1.05, C_GOLD, 2, glow=glow)
            for s in (0, 1):
                if self.dist[s] >= 100.0:
                    self.state = "GAMEOVER"
                    self.winner = s + 1
                    self.win_time = round(el, 2)
                    self.scores.record(self.game_id, f"P{self.winner}", self.win_time, lower_is_better=True)
                    break

        elif self.state == "GAMEOVER":
            draw_chamfer_panel(canvas, glow, W // 2 - 300, 175, W // 2 + 300, 395, C_GOLD, 0.86, 18)
            put_centered(canvas, f"PLAYER {self.winner} WINS!", W // 2, 248, 1.25, C_GOLD, 3, glow=glow)
            put_centered(canvas, f"100M TIME: {self.win_time:.2f}s", W // 2, 308, 0.95, C_GREEN, 2)
            put_centered(canvas, "[SPACE] REMATCH   |   [ESC] HUB", W // 2, 365, 0.68, C_CYAN, 2, cv2.FONT_HERSHEY_SIMPLEX)
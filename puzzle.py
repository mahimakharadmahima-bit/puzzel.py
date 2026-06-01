"""
GravShift — Face-Controlled Gravity Puzzle Game
------------------------------------------------
Controls:
  Tilt head left/right  → rotates gravity direction
  Smile                 → freeze gravity (ball floats)
  Wink                  → activate nearest switch (unlocks doors)

Requirements:
  pip install pygame opencv-python mediapipe numpy

Uses MediaPipe 0.10+ Tasks API. Upgrade if needed:
  pip install -U mediapipe
"""

import sys
import math
import json
import os
import urllib.request

import pygame
import cv2
import numpy as np
import mediapipe as mp

# ── MediaPipe 0.10+ Tasks API ──────────────────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
WIN_W, WIN_H = 720, 520
CAM_W, CAM_H = 200, 150
GAME_W, GAME_H = 520, 480
GAME_X, GAME_Y = 0, 40
HUD_H = 40
SIDEBAR_X = GAME_W

GRAVITY_STR = 0.22
FRICTION    = 0.985
BOUNCE      = 0.35
FPS         = 60

BG          = (10,  10,  18)
WALL_FILL   = (26,  26,  46)
WALL_EDGE   = (42,  42,  78)
DOOR_FILL   = (58,  26,  46)
DOOR_EDGE   = (255, 107, 107)
SWITCH_OFF  = (58,  58,  110)
SWITCH_ON   = (92,  255, 160)
SWITCH_NEAR = (255, 217,  61)
GOAL_COLOR  = (92,  255, 160)
BALL_COLOR  = (124, 111, 255)
BALL_FROZEN = (255, 217,  61)
PURPLE      = (124, 111, 255)
GREEN       = (92,  255, 160)
YELLOW      = (255, 217,  61)
RED         = (255, 107, 107)
MUTED       = (100, 100, 130)
WHITE       = (255, 255, 255)
BLACK       = (0,   0,   0)

# ──────────────────────────────────────────────
# Level definitions
# ──────────────────────────────────────────────
LEVELS = [
    {
        "label": "BASIC",
        "walls": [
            (0,0,520,20),(0,460,520,20),(0,0,20,480),(500,0,20,480),
            (150,100,20,200),(300,200,20,200),
        ],
        "ball": (60, 60),
        "goal": (460, 420, 20),
        "switches": [{"x":250,"y":80,"active":False,"unlocks":1}],
        "doors": [{"x":300,"y":200,"w":20,"h":200,"locked":True,"id":1}],
    },
    {
        "label": "MAZE",
        "walls": [
            (0,0,520,20),(0,460,520,20),(0,0,20,480),(500,0,20,480),
            (100,100,320,20),(100,100,20,220),(100,300,200,20),(300,180,20,120),
        ],
        "ball": (50, 300),
        "goal": (460, 60, 20),
        "switches": [
            {"x":200,"y":260,"active":False,"unlocks":2},
            {"x":420,"y":200,"active":False,"unlocks":3},
        ],
        "doors": [
            {"x":300,"y":180,"w":20,"h":120,"locked":True,"id":2},
            {"x":100,"y":100,"w":320,"h":20,"locked":True,"id":3},
        ],
    },
    {
        "label": "PLATFORMS",
        "walls": [
            (0,0,520,20),(0,460,520,20),(0,0,20,480),(500,0,20,480),
            (80,150,180,15),(260,280,180,15),(150,350,15,110),(355,150,15,130),
        ],
        "ball": (50, 400),
        "goal": (460, 40, 22),
        "switches": [{"x":320,"y":420,"active":False,"unlocks":4}],
        "doors": [{"x":355,"y":150,"w":15,"h":130,"locked":True,"id":4}],
    },
    {
        "label": "LABYRINTH",
        "walls": [
            (0,0,520,20),(0,460,520,20),(0,0,20,480),(500,0,20,480),
            (60,200,15,260),(140,60,15,200),(200,200,120,15),(380,120,15,200),(200,350,180,15),
        ],
        "ball": (300, 400),
        "goal": (70, 60, 22),
        "switches": [
            {"x":430,"y":400,"active":False,"unlocks":5},
            {"x":270,"y":100,"active":False,"unlocks":6},
        ],
        "doors": [
            {"x":200,"y":200,"w":120,"h":15,"locked":True,"id":5},
            {"x":140,"y":60,"w":15,"h":200,"locked":True,"id":6},
        ],
    },
    {
        "label": "FINALE",
        "walls": [
            (0,0,520,20),(0,460,520,20),(0,0,20,480),(500,0,20,480),
            (100,120,150,15),(270,240,150,15),(100,360,150,15),
            (270,120,15,120),(120,240,15,120),(270,360,15,100),
        ],
        "ball": (50, 50),
        "goal": (460, 420, 24),
        "switches": [
            {"x":440,"y":60, "active":False,"unlocks":7},
            {"x":200,"y":200,"active":False,"unlocks":8},
            {"x":380,"y":300,"active":False,"unlocks":9},
        ],
        "doors": [
            {"x":270,"y":120,"w":15,"h":120,"locked":True,"id":7},
            {"x":120,"y":240,"w":15,"h":120,"locked":True,"id":8},
            {"x":270,"y":360,"w":15,"h":100,"locked":True,"id":9},
        ],
    },
]

# ──────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────
def lerp(a, b, t):
    return a + (b - a) * t

def ensure_model(model_path="face_landmarker.task"):
    if not os.path.exists(model_path):
        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        )
        print(f"Downloading face landmarker model (~2 MB) from:\n  {url}")
        urllib.request.urlretrieve(url, model_path)
        print("Model downloaded successfully.")
    return model_path

# ──────────────────────────────────────────────
# Game class
# ──────────────────────────────────────────────
class GravShift:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("GravShift — Face Gravity Puzzle")
        self.clock = pygame.time.Clock()

        self.font_lg = pygame.font.SysFont("Courier New", 18, bold=True)
        self.font_md = pygame.font.SysFont("Courier New", 13)
        self.font_sm = pygame.font.SysFont("Courier New", 11)

        self.game_surf = pygame.Surface((GAME_W, GAME_H))

        # Face state
        self.tilt_raw     = 0.0
        self.tilt_smooth  = 0.0
        self.is_smiling   = False
        self.is_winking   = False
        self.face_detected = False
        self.cam_frame    = None

        # Physics
        self.room_angle   = 0.0
        self.target_angle = 0.0
        self.grav_x = 0.0
        self.grav_y = GRAVITY_STR
        self.grav_frozen  = False

        self.ball_x  = 60.0
        self.ball_y  = 60.0
        self.ball_vx = 0.0
        self.ball_vy = 0.0
        self.ball_r  = 12

        self.wink_cooldown = 0
        self.score = 0
        self.current_level = 0
        self.level = None
        self.win = False
        self.win_timer = 0
        self.tick = 0

        # ── MediaPipe Tasks API (0.10+) ──────────
        model_path = ensure_model()
        options = FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.face_landmarker = FaceLandmarker.create_from_options(options)

        # OpenCV camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Warning: No camera found. Running in keyboard mode.")
            print("  A/D = tilt  |  S = freeze  |  W = wink  |  ENTER = next level")

        self.load_level(0)

    # ── Level management ──────────────────────
    def load_level(self, idx):
        self.level = json.loads(json.dumps(LEVELS[idx]))
        bx, by = self.level["ball"]
        self.ball_x, self.ball_y = float(bx), float(by)
        self.ball_vx = self.ball_vy = 0.0
        self.room_angle = self.target_angle = 0.0
        self.grav_frozen = False
        self.win = False
        self.win_timer = 0

    def next_level(self):
        self.score += 100
        self.current_level = (self.current_level + 1) % len(LEVELS)
        self.load_level(self.current_level)

    # ── Camera / face update ─────────────────
    def update_face(self):
        if not self.cap.isOpened():
            return
        ret, frame = self.cap.read()
        if not ret:
            return
        frame = cv2.flip(frame, 1)

        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )
        result = self.face_landmarker.detect(mp_image)

        h, w = frame.shape[:2]

        if result.face_landmarks:
            self.face_detected = True
            # result.face_landmarks[0] is a list of NormalizedLandmark
            lm = result.face_landmarks[0]

            # Tilt from ear-to-ear slope
            le = lm[234]; re = lm[454]
            dy = (re.y - le.y) * h
            dx = (re.x - le.x) * w
            self.tilt_raw = math.degrees(math.atan2(dy, dx))

            # Smile: mouth width vs height ratio
            ml = lm[61]; mr = lm[291]; mt = lm[13]; mb = lm[14]
            mw = abs(mr.x - ml.x)
            mh = abs(mb.y - mt.y) + 1e-5
            self.is_smiling = (mw / mh) > 5.5

            # Wink: eye aspect ratio difference
            let_ = lm[159]; leb = lm[145]
            ret_ = lm[386]; reb = lm[374]
            left_ear  = abs(let_.y - leb.y)
            right_ear = abs(ret_.y - reb.y)
            diff = abs(left_ear - right_ear)
            self.is_winking = diff > 0.018 and min(left_ear, right_ear) < 0.01

            # Draw face outline dots
            for i in [10,338,297,332,284,251,389,356,454,323,361,288,397,365,
                      379,378,400,377,152,148,176,149,150,136,172,58,132,93,
                      234,127,162,21,54,103,67,109]:
                p = lm[i]
                cv2.circle(frame, (int(p.x*w), int(p.y*h)), 1, (92, 255, 160), -1)

            # Eye dots
            eye_col = (107, 107, 255) if self.is_winking else (255, 111, 124)
            for i in [159, 145, 386, 374]:
                p = lm[i]
                cv2.circle(frame, (int(p.x*w), int(p.y*h)), 2, eye_col, -1)

            # Mouth dots
            mouth_col = (61, 217, 255) if self.is_smiling else (180, 120, 255)
            for i in [61, 291, 13, 14]:
                p = lm[i]
                cv2.circle(frame, (int(p.x*w), int(p.y*h)), 2, mouth_col, -1)

        else:
            self.face_detected = False
            self.tilt_raw  = 0.0
            self.is_smiling = False
            self.is_winking = False

        self.cam_frame = cv2.resize(frame, (CAM_W, CAM_H))

    # ── Physics update ────────────────────────
    def update_physics(self):
        if self.win:
            return

        self.tilt_smooth = lerp(self.tilt_smooth, self.tilt_raw, 0.15)
        self.target_angle = self.tilt_smooth * 2.5
        self.room_angle   = lerp(self.room_angle, self.target_angle, 0.08)

        rad = math.radians(self.room_angle)
        self.grav_x = math.sin(rad) * GRAVITY_STR
        self.grav_y = math.cos(rad) * GRAVITY_STR

        self.grav_frozen = self.is_smiling

        if self.is_winking and self.wink_cooldown <= 0:
            self._activate_nearest_switch()
            self.wink_cooldown = 40
        if self.wink_cooldown > 0:
            self.wink_cooldown -= 1

        if not self.grav_frozen:
            self.ball_vx += self.grav_x
            self.ball_vy += self.grav_y
        self.ball_vx *= FRICTION
        self.ball_vy *= FRICTION
        self.ball_x  += self.ball_vx
        self.ball_y  += self.ball_vy

        for w in self._active_walls():
            self._resolve_rect(w)

        gx, gy, gr = self.level["goal"]
        if math.hypot(self.ball_x - gx, self.ball_y - gy) < gr + self.ball_r:
            if not self.win:
                self.win = True
                self.win_timer = 0

    def _active_walls(self):
        walls = list(self.level["walls"])
        for d in self.level.get("doors", []):
            if d["locked"]:
                walls.append((d["x"], d["y"], d["w"], d["h"]))
        return walls

    def _resolve_rect(self, r):
        rx, ry, rw, rh = r
        br = self.ball_r
        bx, by = self.ball_x, self.ball_y
        if bx+br > rx and bx-br < rx+rw and by+br > ry and by-br < ry+rh:
            ol  = (bx+br) - rx
            orr = (rx+rw) - (bx-br)
            ot  = (by+br) - ry
            ob  = (ry+rh) - (by-br)
            mn  = min(ol, orr, ot, ob)
            if   mn == ol:  self.ball_x = rx - br;       self.ball_vx *= -BOUNCE
            elif mn == orr: self.ball_x = rx+rw + br;    self.ball_vx *= -BOUNCE
            elif mn == ot:  self.ball_y = ry - br;       self.ball_vy *= -BOUNCE
            else:           self.ball_y = ry+rh + br;    self.ball_vy *= -BOUNCE

    def _activate_nearest_switch(self):
        closest, closest_d = None, 120
        for s in self.level.get("switches", []):
            if s["active"]:
                continue
            d = math.hypot(self.ball_x - s["x"], self.ball_y - s["y"])
            if d < closest_d:
                closest_d = d; closest = s
        if closest:
            closest["active"] = True
            for door in self.level.get("doors", []):
                if door["id"] == closest["unlocks"]:
                    door["locked"] = False
            self.score += 20

    # ── Drawing ───────────────────────────────
    def draw_game(self):
        gs = self.game_surf
        gs.fill(BG)

        for x in range(0, GAME_W, 32):
            pygame.draw.line(gs, (20,20,36), (x,0), (x,GAME_H))
        for y in range(0, GAME_H, 32):
            pygame.draw.line(gs, (20,20,36), (0,y), (GAME_W,y))

        # Gravity arrow
        cx, cy, ln = 470, 35, 24
        rad = math.radians(self.room_angle)
        tx = int(cx + math.sin(rad)*ln)
        ty = int(cy + math.cos(rad)*ln)
        pygame.draw.circle(gs, (30,25,60), (cx,cy), 18, 1)
        pygame.draw.line(gs, PURPLE, (cx,cy), (tx,ty), 2)
        pygame.draw.circle(gs, PURPLE, (tx,ty), 3)

        # Walls
        for w in self.level["walls"]:
            pygame.draw.rect(gs, WALL_FILL, w)
            pygame.draw.rect(gs, WALL_EDGE, w, 1)

        # Doors
        for d in self.level.get("doors", []):
            if d["locked"]:
                r = (d["x"],d["y"],d["w"],d["h"])
                pygame.draw.rect(gs, DOOR_FILL, r)
                pygame.draw.rect(gs, DOOR_EDGE, r, 2)

        # Switches
        for s in self.level.get("switches", []):
            dist = math.hypot(self.ball_x - s["x"], self.ball_y - s["y"])
            near = dist < 80
            col = SWITCH_ON if s["active"] else (SWITCH_NEAR if near else SWITCH_OFF)
            pygame.draw.circle(gs, col, (s["x"],s["y"]), 10)
            pygame.draw.circle(gs, PURPLE if not s["active"] else SWITCH_ON,
                               (s["x"],s["y"]), 10, 2)
            lbl = self.font_sm.render("S", True, BLACK if s["active"] else WHITE)
            gs.blit(lbl, (s["x"]-lbl.get_width()//2, s["y"]-lbl.get_height()//2))
            if near and not s["active"]:
                for a in range(0, 360, 30):
                    ax = int(s["x"] + math.cos(math.radians(a))*42)
                    ay = int(s["y"] + math.sin(math.radians(a))*42)
                    pygame.draw.circle(gs, (80,70,20), (ax,ay), 1)

        # Goal
        gx, gy, gr = self.level["goal"]
        pulse = (math.sin(self.tick*0.06)+1)/2
        pygame.draw.circle(gs, (20,50,35), (gx,gy), int(gr+6*pulse))
        pygame.draw.circle(gs, GOAL_COLOR, (gx,gy), gr, 2)
        star = self.font_md.render("*", True, GOAL_COLOR)
        gs.blit(star, (gx-star.get_width()//2, gy-star.get_height()//2))

        # Ball trail
        if abs(self.ball_vx)+abs(self.ball_vy) > 1:
            for i in range(1, 5):
                tx2 = int(self.ball_x - self.ball_vx*i*0.8)
                ty2 = int(self.ball_y - self.ball_vy*i*0.8)
                r2 = self.ball_r - i*2
                if r2 > 0:
                    s2 = pygame.Surface((r2*2, r2*2), pygame.SRCALPHA)
                    a_val = max(0, 80-i*18)
                    tc = BALL_FROZEN if self.grav_frozen else BALL_COLOR
                    pygame.draw.circle(s2, (*tc, a_val), (r2,r2), r2)
                    gs.blit(s2, (tx2-r2, ty2-r2))

        # Ball
        bc = BALL_FROZEN if self.grav_frozen else BALL_COLOR
        pygame.draw.circle(gs, bc, (int(self.ball_x),int(self.ball_y)), self.ball_r)
        pygame.draw.circle(gs, WHITE, (int(self.ball_x)-3,int(self.ball_y)-3), 3)

        # Freeze overlay
        if self.grav_frozen:
            ov = pygame.Surface((GAME_W,GAME_H), pygame.SRCALPHA)
            ov.fill((255,217,61,15))
            gs.blit(ov, (0,0))
            msg = self.font_sm.render("GRAVITY FROZEN", True, YELLOW)
            gs.blit(msg, (30,30))

        # Win overlay
        if self.win:
            self.win_timer += 1
            ov = pygame.Surface((GAME_W,GAME_H), pygame.SRCALPHA)
            ov.fill((10,10,18,min(180, self.win_timer*4)))
            gs.blit(ov, (0,0))
            if self.win_timer > 20:
                w1 = self.font_lg.render("LEVEL CLEAR", True, GREEN)
                w2 = self.font_md.render("Press ENTER for next level", True, MUTED)
                gs.blit(w1, (GAME_W//2-w1.get_width()//2, GAME_H//2-24))
                gs.blit(w2, (GAME_W//2-w2.get_width()//2, GAME_H//2+10))

        self.screen.blit(gs, (GAME_X, GAME_Y))

    def draw_hud(self):
        pygame.draw.rect(self.screen, (8,8,16), (0,0,WIN_W,HUD_H))
        pygame.draw.line(self.screen, (30,30,50), (0,HUD_H),(WIN_W,HUD_H))
        logo = self.font_lg.render("GRAVSHIFT", True, PURPLE)
        lvl  = self.font_sm.render(
            f"LEVEL {self.current_level+1}/{len(LEVELS)}  {self.level['label']}", True, MUTED)
        sc   = self.font_md.render(f"* {self.score}", True, GREEN)
        self.screen.blit(logo, (12,10))
        self.screen.blit(lvl,  (WIN_W//2-lvl.get_width()//2, 14))
        self.screen.blit(sc,   (WIN_W-sc.get_width()-12, 12))

    def draw_sidebar(self):
        sx = SIDEBAR_X
        sw = WIN_W - SIDEBAR_X
        pygame.draw.rect(self.screen, (10,10,20), (sx,HUD_H,sw,WIN_H-HUD_H))
        pygame.draw.line(self.screen, (30,30,50),(sx,HUD_H),(sx,WIN_H))

        y = HUD_H + 10

        if self.cam_frame is not None:
            frame_rgb = cv2.cvtColor(self.cam_frame, cv2.COLOR_BGR2RGB)
            cam_surf = pygame.surfarray.make_surface(np.rot90(frame_rgb))
            self.screen.blit(cam_surf, (sx+8, y))
            pygame.draw.rect(self.screen, (30,30,50), (sx+8,y,CAM_W,CAM_H), 1)
        else:
            pygame.draw.rect(self.screen, (20,20,35), (sx+8,y,CAM_W,CAM_H))
            nc = self.font_sm.render("NO CAMERA", True, MUTED)
            self.screen.blit(nc, (sx+8+CAM_W//2-nc.get_width()//2, y+CAM_H//2))
        y += CAM_H + 6

        face_col = GREEN if self.face_detected else RED
        face_txt = "FACE DETECTED" if self.face_detected else "NO FACE"
        fl = self.font_sm.render(face_txt, True, face_col)
        self.screen.blit(fl, (sx+CAM_W//2+8-fl.get_width()//2, y))
        y += 20

        bar_w = sw - 16
        pygame.draw.rect(self.screen, (20,20,35), (sx+8,y,bar_w,6), border_radius=3)
        pct = max(0, min(1, 0.5+self.tilt_smooth/90))
        pygame.draw.rect(self.screen, PURPLE, (sx+8,y,int(bar_w*pct),6), border_radius=3)
        y += 10
        at = self.font_sm.render(f"TILT: {int(self.tilt_smooth)}deg", True, MUTED)
        self.screen.blit(at, (sx+8,y)); y += 18

        sep = self.font_sm.render("-- GESTURES --", True, (40,40,70))
        self.screen.blit(sep, (sx+8,y)); y += 16

        gestures = [
            ("tilt", "Tilt = Rotate",  abs(self.tilt_smooth) > 5),
            ("smile","Smile = Freeze", self.is_smiling),
            ("wink", "Wink = Switch",  self.is_winking),
        ]
        for _, desc, active in gestures:
            dot_col = GREEN if active else (40,40,70)
            pygame.draw.circle(self.screen, dot_col, (sx+18, y+7), 5)
            row = self.font_sm.render(desc, True, WHITE if active else MUTED)
            self.screen.blit(row, (sx+28, y)); y += 18

        y += 6
        sep2 = self.font_sm.render("-- STATUS ------", True, (40,40,70))
        self.screen.blit(sep2, (sx+8,y)); y += 14

        gv = self.font_lg.render(f"GRAV {self._grav_dir()}", True, PURPLE)
        self.screen.blit(gv, (sx+8,y)); y += 22

        fr_col = YELLOW if self.grav_frozen else GREEN
        fv = self.font_md.render("FROZEN: YES" if self.grav_frozen else "FROZEN: NO",
                                  True, fr_col)
        self.screen.blit(fv, (sx+8,y))

        hint  = self.font_sm.render("A/D=tilt  S=freeze  W=wink", True, (40,40,70))
        hint2 = self.font_sm.render("ENTER=next  ESC=quit", True, (40,40,70))
        self.screen.blit(hint,  (sx+4, WIN_H-36))
        self.screen.blit(hint2, (sx+4, WIN_H-22))

    def _grav_dir(self):
        a = self.room_angle % 360
        if a < 0: a += 360
        dirs = ["v","SW","<","NW","^","NE",">","SE"]
        return dirs[int((a+22.5)/45) % 8]

    # ── Main loop ─────────────────────────────
    def run(self):
        keyboard_tilt = 0.0
        while True:
            self.tick += 1
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.quit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.quit()
                    if event.key == pygame.K_RETURN and self.win:
                        self.next_level()

            keys = pygame.key.get_pressed()
            if keys[pygame.K_a]: keyboard_tilt = max(-45, keyboard_tilt-2)
            elif keys[pygame.K_d]: keyboard_tilt = min(45, keyboard_tilt+2)
            else: keyboard_tilt *= 0.85

            if not self.face_detected:
                self.tilt_raw   = keyboard_tilt
                self.is_smiling = bool(keys[pygame.K_s])
                self.is_winking = bool(keys[pygame.K_w]) and self.tick % 60 < 30

            self.update_face()
            self.update_physics()

            self.screen.fill(BG)
            self.draw_hud()
            self.draw_game()
            self.draw_sidebar()
            pygame.display.flip()
            self.clock.tick(FPS)

    def quit(self):
        if self.cap.isOpened():
            self.cap.release()
        self.face_landmarker.close()
        pygame.quit()
        sys.exit()


# ──────────────────────────────────────────────
if __name__ == "__main__":
    game = GravShift()
    game.run() 
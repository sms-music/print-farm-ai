#!/usr/bin/env python3
"""YOLO Print farm Management | Raspberry Pi
Use the workshop Python environment. Put your print-failure best.pt beside this
file. Start with a clear sweep and slack cables.
Space starts. T guides you through center, left, right. Tap to nudge or use WASD.
Space saves each view. The third save starts patrol. Q exits.
"""

import json
import os
from pathlib import Path
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent))
from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts  # noqa: E402

TITLE = "YOLO Print farm Management"
PORT, CAMERA, IDS = "/dev/ttyUSB0", 0, (1, 2)
ZERO, SPAN = 2048, round(4096 * 60 / 360)
LABELS = ("LEFT", "CENTER", "RIGHT")
ORDER = (1, 0, 2)
FILE = ROOT / "print_farm_angles.json"
WHITE, INK, CYAN = (255, 255, 255), (39, 30, 19), (220, 235, 91)
COLORS = {"GOOD": (55, 206, 0), "BAD": (24, 15, 240)}


def checked(reply):
    *data, result, error = reply
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f"Servo communication {result}, servo error {error}")
    return data[0] if data else None


def angle(count):
    return (count - ZERO) * 360 / 4096


def distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def inspect(model, frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gray.std() < 10 or gray.mean() < 12 or gray.mean() > 245:
        return "CHECK VIEW"
    result = model.predict(frame, imgsz=416, conf=0.30, device="cpu", verbose=False)[0]
    return "BAD" if len(result.boxes) else "GOOD"


def sense(bus):
    p = tuple(checked(bus.ReadPos(i)) for i in IDS)
    moving = [checked(bus.ReadMoving(i)) for i in IDS]
    if any(not 0 <= v <= 4095 for v in p) or any(m not in (0, 1) for m in moving):
        raise RuntimeError("Invalid encoder feedback")
    return p, any(moving)


def in_range(p, extra=0):
    return (
        isinstance(p, (list, tuple))
        and len(p) == 2
        and all(type(x) is int for x in p)
        and abs(p[0] - ZERO) <= SPAN + extra
        and abs(p[1] - ZERO) <= 280 + extra
    )


def distinct(stops):
    return all(distance(stops[i], stops[j]) > 20 for i, j in ((0, 1), (1, 2), (0, 2)))


def load_positions(offsets, tilt):
    defaults = [(ZERO + s, tilt) for s in (-SPAN, 0, SPAN)]
    if not FILE.exists():
        return defaults, "Default positions"
    try:
        data = json.loads(FILE.read_text())
        pts = data["positions"]
        if (
            data["offsets"] == offsets
            and isinstance(pts, list)
            and len(pts) == 3
            and all(in_range(p, 10) for p in pts)
            and distinct(pts)
        ):
            return [tuple(p) for p in pts], "Saved positions"
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return defaults, "Route reset - check positions"


def save_positions(stops, offsets):
    with tempfile.NamedTemporaryFile("w", dir=ROOT, delete=False) as f:
        json.dump({"positions": stops, "offsets": offsets}, f)
    os.replace(f.name, FILE)


class Panel:
    """Render the live feed and map clicks in OpenCV image coordinates."""

    def __init__(self):
        self.aim = False
        self.buttons = []
        self.key = ""
        self.h = 720
        cv2.namedWindow(
            TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO | cv2.WINDOW_GUI_NORMAL
        )
        cv2.setWindowProperty(TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(TITLE, self.click)

    def click(self, event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN:
            for left, top, right, bottom, key in self.buttons:
                if left <= x < right and top <= y < bottom:
                    self.key = key
                    return
            if self.aim and 75 < y < self.h - 90:
                dx, dy = x - 480, self.h // 2 - y
                if max(abs(dx), abs(dy)) > 16:
                    self.key = (
                        ("d" if dx > 0 else "a")
                        if abs(dx) > abs(dy)
                        else ("w" if dy > 0 else "s")
                    )

    def draw(self, frame, pos, mode, label, station, settled):
        self.aim = mode == "TEACH" and settled
        try:
            _, _, w, h = cv2.getWindowImageRect(TITLE)
            if w >= 320 and h >= 200:
                self.h = max(480, min(900, round(960 * h / w)))
        except (cv2.error, AttributeError):
            pass
        h = self.h
        scale = min(960 / frame.shape[1], h / frame.shape[0])
        w1, h1 = round(frame.shape[1] * scale), round(frame.shape[0] * scale)
        x, y = (960 - w1) // 2, (h - h1) // 2
        img = np.full((h, 960, 3), INK, np.uint8)
        cv2.resize(frame, (w1, h1), dst=img[y : y + h1, x : x + w1])
        self.buttons = []
        verdict = label if mode == "RESULT" else ""
        if verdict in COLORS:
            # Tint every pixel, including side margins. Never modify model input.
            cv2.addWeighted(img, 0.52, np.full_like(img, COLORS[verdict]), 0.48, 0, img)
            cv2.rectangle(img, (0, 0), (959, h - 1), COLORS[verdict], 15)

        def text(s, x, y, size=0.6, color=WHITE, stroke=1, center=False):
            font = cv2.FONT_HERSHEY_SIMPLEX
            width = cv2.getTextSize(s, font, size, stroke)[0][0]
            x = x - width // 2 if center else x
            cv2.putText(img, s, (x, y), font, size, color, stroke, cv2.LINE_AA)
            return x + width

        def pill(cx, cy, width, title, key="", primary=False):
            shade = WHITE if primary else INK
            height = 26
            left, right = cx - width // 2, cx + width // 2
            cv2.rectangle(
                img,
                (left + height, cy - height),
                (right - height, cy + height),
                shade,
                -1,
            )
            for px in (left + height, right - height):
                cv2.circle(img, (px, cy), height, shade, -1, cv2.LINE_AA)
            if key:
                self.buttons.append((left, cy - 30, right, cy + 30, key))
            if title:
                text(title, cx, cy + 8, 0.72, INK if primary else WHITE, 2, True)

        # Keep only the measured angles, exit and the current action on screen.
        pill(157, 43, 282, "")
        for i, name in enumerate(("Pan", "Tilt")):
            end = text(f"{name} {angle(pos[i]):+.1f}", 35 + i * 138, 50, 0.56, WHITE, 1)
            cv2.circle(img, (end + 5, 38), 3, WHITE, 1, cv2.LINE_AA)
        pill(915, 43, 52, "", "q")
        cv2.drawMarker(
            img, (915, 43), WHITE, cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA
        )

        def caption(title, cy):
            for color, thickness in ((INK, 5), (WHITE, 2)):
                text(title, 480, cy, 0.66, color, thickness, True)

        if mode == "TEACH":
            cv2.drawMarker(img, (480, h // 2), INK, cv2.MARKER_CROSS, 30, 4)
            cv2.drawMarker(img, (480, h // 2), CYAN, cv2.MARKER_CROSS, 30, 2)
            if settled:
                caption(label or "Tap to adjust", h - 92)
                action = "Save " + station.lower()
                if station == "RIGHT":
                    action += " & start"
                pill(480, h - 49, 298, action, " ", True)
            else:
                caption("Aiming " + station.lower(), h - 40)
        else:
            pill(91, h - 48, 148, "Teach", "t")
            if mode == "READY":
                if label.startswith("Route reset"):
                    caption(label, h - 96)
                pill(480, h - 48, 196, "Start", " ", True)
            elif verdict:
                size = 1.85 if verdict in COLORS else 1.15
                caption(station.title(), h - 99)
                for color, thickness in ((INK, 10), (WHITE, 4)):
                    text(verdict, 480, h - 32, size, color, thickness, True)
            else:
                caption(
                    ("Checking " if mode == "CHECKING" else "Moving to ")
                    + station.lower(),
                    h - 40,
                )
        cv2.imshow(TITLE, img)
        k = cv2.waitKey(1) & 255
        key, self.key = self.key, ""
        if (
            k in (27, 81, 113)
            or key == "q"
            or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1
        ):
            raise KeyboardInterrupt
        return chr(k).lower() if k < 128 else key


def scan(bus, camera, model, worker):
    for i in IDS:
        if (
            checked(bus.read1ByteTxRx(i, 33)) != 0
            or checked(bus.read1ByteTxRx(i, 40)) != 1
        ):
            raise RuntimeError(f"Check servo {i} position mode and torque.")
    offsets = [checked(bus.read2ByteTxRx(i, 31)) for i in IDS]
    pos, moving = sense(bus)
    if moving or not in_range(pos, 10):
        raise RuntimeError(
            "Start stationary with pan within 60 degrees and tilt within 25 degrees of center."
        )
    stops, note = load_positions(offsets, pos[1])
    view = Panel()
    mode, step = "READY", 0
    target, stable, deadline = None, 0, 0
    task, votes = None, []
    due = 0

    def move(goal):
        nonlocal target, stable, deadline
        if not in_range(goal, 10):
            raise RuntimeError("Position outside sweep.")
        for i, old, new in zip(IDS, pos, goal):
            if abs(old - new) > 3:
                checked(bus.WritePosEx(i, new, 500, 50))
        target, stable, deadline = goal, 0, time.monotonic() + 5

    while True:
        ok, frame = camera.read()
        if not ok or frame is None:
            raise RuntimeError("Lost webcam feed.")
        previous = pos
        pos, moving = sense(bus)
        now = time.monotonic()
        if not in_range(pos, 14):
            raise RuntimeError("Encoder outside allowed travel.")
        still = not moving and distance(previous, pos) <= 3
        if target is not None:
            still = still and distance(pos, target) <= 10
            if now > deadline:
                raise RuntimeError(f"Motion timeout at {pos}. Check the gimbal.")
        stable = stable + 1 if still else 0
        settled = stable >= 3
        if settled:
            target = None
        if mode in ("CHECKING", "RESULT") and (
            moving or distance(pos, stops[ORDER[step]]) > 10
        ):
            raise RuntimeError("Camera moved during inspection.")
        station = LABELS[ORDER[step]]
        if mode == "TEACH" and note == "Wait" and settled:
            move(stops[ORDER[0]])
            note, settled = "", False
        key = view.draw(frame, pos, mode, note, station, settled)
        if key == "t" and mode != "TEACH":
            if task is not None:
                task.cancel()
            task, votes = None, []
            step, mode, note = 0, "TEACH", "Wait"
            continue
        if mode in ("TEACH", "READY"):
            if not settled or note == "Wait":
                continue
            if mode == "TEACH" and key in ("a", "d", "w", "s"):
                axis = int(key in ("w", "s"))
                delta = 24 if key in ("d", "w") else -24
                goal = list(pos)
                limit = (SPAN, 280)[axis]
                goal[axis] = max(ZERO - limit, min(ZERO + limit, pos[axis] + delta))
                note = "Travel limit" if abs(goal[axis] - pos[axis]) <= 3 else ""
                move(tuple(goal))
            elif key in ("e", " ", "\r", "\n"):
                if mode == "TEACH":
                    if any(distance(pos, stops[i]) <= 20 for i in ORDER[:step]):
                        note = "Too close to the previous view"
                        continue
                    stops[ORDER[step]] = pos
                    if step < 2:
                        step += 1
                        note = ""
                        move(stops[ORDER[step]])
                        continue
                    try:
                        save_positions(stops, offsets)
                    except OSError as exc:
                        note = "Cannot save positions"
                        print(exc, flush=True)
                        continue
                step, mode, note = 0, "MOVING", "Moving"
                move(stops[ORDER[step]])
            continue
        if mode == "MOVING" and settled:
            mode, note, due, votes = "CHECKING", "Checking", now + 0.45, []
        elif mode == "CHECKING" and now >= due:
            if task is None:
                task = worker.submit(inspect, model, frame.copy())
            elif task.done():
                vote, task = task.result(), None
                votes.append(vote)
                if votes.count(vote) >= 2 or len(votes) == 3:
                    note = vote if votes.count(vote) >= 2 else "CHECK VIEW"
                    mode, due = "RESULT", now + 2
                    print(station, note, flush=True)
        elif mode == "RESULT" and now >= due:
            step = (step + 1) % 3
            mode, note = "MOVING", "Moving"
            move(stops[ORDER[step]])


def main():
    path = ROOT / "best.pt"
    if not path.is_file():
        raise FileNotFoundError(
            "Put the trusted print-failure model best.pt beside print_farm.py."
        )
    model = YOLO(str(path))
    if set(model.names.values()) != {"spaghetti", "stringing", "zits"}:
        raise RuntimeError("Unexpected detector classes.")
    camera = cv2.VideoCapture(CAMERA)
    port = PortHandler(PORT)
    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open USB webcam.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not port.openPort() or not port.setBaudRate(115200):
            raise RuntimeError("Cannot open " + PORT)
        with ThreadPoolExecutor(max_workers=1) as worker:
            scan(sms_sts(port), camera, model, worker)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if getattr(port, "is_open", True):
            port.closePort()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")

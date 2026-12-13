#!/usr/bin/env python3
"""YOLO Print farm Management | Raspberry Pi
Use the workshop Python environment. Put your print-failure best.pt beside this
file. Start with a clear sweep and slack cables.
Space starts the automatic scan. T pauses for optional aim correction.
Tap the picture or use WASD. Space resumes. Q quits.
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
ORDER = (1, 0, 2)
FILE = ROOT / "print_farm_angles.json"
WHITE, BLACK, GRAY = (255, 255, 255), (0, 0, 0), (192, 192, 192)
COLORS = {"GOOD": (0, 210, 0), "BAD": (0, 0, 240)}
BAR = 48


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
        return "CHECK VIEW", []
    result = model.predict(frame, imgsz=416, conf=0.30, device="cpu", verbose=False)[0]
    # Save the original camera coordinates, confidence and model class.
    boxes = [
        (x0, y0, x1, y1, result.names[int(cls)], float(conf))
        for x0, y0, x1, y1, conf, cls in result.boxes.data.cpu().tolist()
    ]
    return ("BAD" if boxes else "GOOD"), boxes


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
            if self.aim and 0 <= y < self.h - BAR:
                dx, dy = x - 480, (self.h - BAR) // 2 - y
                if max(abs(dx), abs(dy)) > 16:
                    self.key = (
                        ("d" if dx > 0 else "a")
                        if abs(dx) > abs(dy)
                        else ("w" if dy > 0 else "s")
                    )

    def draw(self, frame, pos, mode, label, station, settled, boxes):
        self.aim = mode == "TEACH" and settled
        try:
            _, _, w, h = cv2.getWindowImageRect(TITLE)
            if w >= 320 and h >= 200:
                self.h = max(480, min(900, round(960 * h / w)))
        except (cv2.error, AttributeError):
            pass
        h = self.h
        # Reserve a single gray control strip below the image.
        top = h - BAR
        fh, fw = frame.shape[:2]
        scale = min(960 / fw, top / fh)
        width, height = round(fw * scale), round(fh * scale)
        ox, oy = (960 - width) // 2, (top - height) // 2
        img = np.zeros((h, 960, 3), np.uint8)
        cv2.resize(frame, (width, height), dst=img[oy : oy + height, ox : ox + width])
        verdict = label if mode == "RESULT" else ""
        if verdict in COLORS:
            cv2.addWeighted(
                img[:top],
                0.55,
                np.full_like(img[:top], COLORS[verdict]),
                0.45,
                0,
                img[:top],
            )

        def text(string, x, y, color=BLACK, size=1.3, weight=1):
            cv2.putText(
                img,
                string,
                (x, y),
                cv2.FONT_HERSHEY_PLAIN,
                size,
                color,
                weight,
                cv2.LINE_8,
            )

        # Scale each detector rectangle into the actual camera area on screen.
        tags = []
        for x0, y0, x1, y1, name, confidence in boxes:
            left = max(ox, ox + round(x0 * width / fw))
            right = min(ox + width - 1, ox + round(x1 * width / fw))
            upper = max(oy, oy + round(y0 * height / fh))
            lower = min(oy + height - 1, oy + round(y1 * height / fh))
            for color, weight in ((BLACK, 5), (WHITE, 2)):
                cv2.rectangle(img, (left, upper), (right, lower), color, weight)
            tag = f"{name} {confidence:.0%}"
            tw = cv2.getTextSize(tag, cv2.FONT_HERSHEY_PLAIN, 1.3, 1)[0][0] + 10
            tx = max(0, min(960 - tw, left))
            ty = upper - 26 if upper >= 26 else upper + 2
            ty = max(0, min(top - 26, ty))
            for _ in range(len(tags) + 1):
                if not any(
                    tx < r and tx + tw > lft and abs(ty - y) < 26
                    for lft, r, y, _ in tags
                ):
                    break
                ty = ty - 26 if ty >= 26 else min(top - 26, lower + 3)
            tags.append((tx, tx + tw, ty, tag))
        for tx, end, ty, tag in tags:
            cv2.rectangle(img, (tx, ty), (end, ty + 24), BLACK, -1)
            text(tag, tx + 5, ty + 18, WHITE)

        self.buttons = []
        img[top:] = GRAY
        cv2.line(img, (0, top), (959, top), WHITE, 1)

        def button(x, w, title, key):
            y = top + 5
            cv2.rectangle(img, (x, y), (x + w - 1, h - 5), BLACK, 1)
            cv2.line(img, (x, y), (x + w - 2, y), WHITE, 2)
            cv2.line(img, (x, y), (x, h - 6), WHITE, 2)
            cv2.line(img, (x + 2, h - 6), (x + w - 2, h - 6), (100, 100, 100), 1)
            self.buttons.append((x, top, x + w, h, key))
            tw = cv2.getTextSize(title, cv2.FONT_HERSHEY_PLAIN, 1.3, 1)[0][0]
            text(title, x + (w - tw) // 2, top + 31)

        if mode == "TEACH":
            cv2.drawMarker(img, (480, top // 2), BLACK, cv2.MARKER_CROSS, 32, 4)
            cv2.drawMarker(img, (480, top // 2), WHITE, cv2.MARKER_CROSS, 32, 1)
            text(label or "Tap to aim", 12, top + 31)
            button(756, 120, "Resume", " ")
        else:
            status = verdict or {
                "READY": "Ready",
                "CHECKING": "Checking",
                "MOVING": "Moving",
            }.get(mode, "")
            text(status, 12, top + 32, BLACK, 1.55, 2)
            text(station, 194, top + 31)
            if mode == "READY":
                button(646, 98, "Start", " ")
            button(756, 120, "Teach", "t")
        for x, name, count in zip((295, 461), ("Pan", "Tilt"), pos):
            reading = f"{name} {angle(count):+.1f}"
            text(reading, x, top + 31)
            width = cv2.getTextSize(reading, cv2.FONT_HERSHEY_PLAIN, 1.3, 1)[0][0]
            cv2.circle(img, (x + width + 4, top + 17), 3, BLACK, 1)
        button(888, 65, "X", "q")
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
    task, votes, boxes = None, [], []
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
        station = f"{step + 1}/3"
        key = view.draw(frame, pos, mode, note, station, settled, boxes)
        if key == "t" and mode != "TEACH":
            if task is not None:
                task.cancel()
            task, votes, boxes = None, [], []
            mode, note = "TEACH", ""
            continue
        if mode in ("READY", "TEACH"):
            if not settled:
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
                    revised = stops.copy()
                    revised[ORDER[step]] = pos
                    if not distinct(revised):
                        note = "Positions overlap"
                        continue
                    try:
                        save_positions(revised, offsets)
                    except OSError as exc:
                        note = "Cannot save"
                        print(exc, flush=True)
                        continue
                    stops = revised
                mode, note = "MOVING", ""
                move(stops[ORDER[step]])
            continue
        if mode == "MOVING" and settled:
            mode, note, due, votes, boxes = "CHECKING", "", now + 0.45, [], []
        elif mode == "RESULT" and now >= due:
            if task is not None:
                task.cancel()
            task, boxes = None, []
            step = (step + 1) % 3
            mode, note = "MOVING", ""
            move(stops[ORDER[step]])
        elif (mode == "CHECKING" and now >= due) or mode == "RESULT":
            if task is None:
                task = worker.submit(inspect, model, frame.copy())
            elif task.done():
                vote, boxes = task.result()
                task = None
                votes = (votes + [vote])[-3:]
                if mode == "CHECKING" and (votes.count(vote) >= 2 or len(votes) == 3):
                    mode, due = "RESULT", now + 2
                if mode == "RESULT":
                    # Unstable classifications never carry over a red/green overlay.
                    verdict = vote if votes.count(vote) >= 2 else "CHECK VIEW"
                    if note != verdict:
                        print(station, verdict, flush=True)
                    note = verdict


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

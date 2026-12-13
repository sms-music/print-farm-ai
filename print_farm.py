import json
import os
import sys
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts
except ModuleNotFoundError as exc:
    if exc.name != "scservo_sdk":
        raise
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts

ROOT = Path(__file__).resolve().parent

TITLE = "YOLO Print farm Management"
FILE = ROOT / "print_farm_angles.json"
PORT = os.environ.get("PRINT_PORT", "/dev/ttyUSB0")
CAMERA = int(os.environ.get("PRINT_CAMERA", "0"))
IDS = (1, 2)
ZERO = 2048
LIMITS = (round(4096 / 6), 280)
COLORS = {"GOOD": (0, 210, 0), "BAD": (0, 0, 240)}


def checked(reply):
    *data, result, error = reply
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f"Servo communication {result}, servo error {error}")
    return data[0] if data else None


def angle(count):
    return (count - ZERO) * 360 / 4096


def distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def valid(pos, margin=10):
    return (
        isinstance(pos, (list, tuple))
        and len(pos) == 2
        and all(
            type(v) is int and abs(v - ZERO) <= limit + margin
            for v, limit in zip(pos, LIMITS)
        )
    )


def positions(offsets):
    empty = [None] * 3
    if not FILE.exists():
        return empty
    try:
        data = json.loads(FILE.read_text())
        saved = data["positions"]
        if data["offsets"] != offsets or not isinstance(saved, list) or len(saved) != 3:
            return empty
        if any(p is not None and not valid(p) for p in saved):
            return empty
        if any(
            p and q and distance(p, q) <= 20
            for i, p in enumerate(saved)
            for q in saved[:i]
        ):
            return empty
        return [tuple(p) if p else None for p in saved]
    except (KeyError, TypeError, ValueError):
        return empty


class Rig:
    def __init__(self, bus, camera):
        self.bus = bus
        self.camera = camera
        self.goal = None
        self.stable = 0
        disabled = self.disabled_motors()
        self.offsets = [checked(bus.read2ByteTxRx(i, 31)) for i in IDS]
        self.pos, moving = self.sense()
        if moving:
            raise RuntimeError("Wait for the gimbal to stop before opening the app.")
        self.stops = positions(self.offsets)
        if disabled:
            self.enable(disabled)

    def disabled_motors(self):
        disabled = []
        for i in IDS:
            mode = checked(self.bus.read1ByteTxRx(i, 33))
            torque = checked(self.bus.read1ByteTxRx(i, 40))
            if mode != 0:
                raise RuntimeError(
                    f"Servo {i} is in mode {mode}. Position mode 0 is required."
                )
            if torque not in (0, 1):
                raise RuntimeError(
                    f"Servo {i} reports unexpected torque state {torque}."
                )
            if torque == 0:
                disabled.append(i)
        return disabled

    def enable(self, disabled):
        motors = " and ".join(str(i) for i in disabled)
        if not messagebox.askyesno(
            TITLE,
            f"Enable motor torque for servo IDs {motors}?",
            detail="The gimbal may move. Clear its path and keep hands away.",
            default="yes",
        ):
            raise SystemExit(0)

        if self.disabled_motors() != disabled:
            raise RuntimeError("Servo state changed. Reopen the app.")
        limits = {}
        for i in disabled:
            low = checked(self.bus.read2ByteTxRx(i, 9))
            high = checked(self.bus.read2ByteTxRx(i, 11))
            if not 0 <= low < high <= 4095:
                raise RuntimeError(f"Check servo {i} travel limits.")
            limits[i] = (low, high)
        start, moving = self.sense()
        if moving:
            raise RuntimeError("Wait for the gimbal to stop and try again.")

        def stationary():
            pos, moving = self.sense()
            if moving or distance(pos, start) > 3 or not valid(pos, 0):
                raise RuntimeError("Keep the gimbal still and within its travel range.")
            for i, (low, high) in limits.items():
                if not low <= pos[IDS.index(i)] <= high:
                    raise RuntimeError(f"Servo {i} is outside its travel limits.")
            return pos

        time.sleep(0.15)
        for i in disabled:
            target = stationary()[IDS.index(i)]
            checked(self.bus.WritePosEx(i, target, 60, 10))
            if checked(self.bus.read2ByteTxRx(i, 42)) != target:
                raise RuntimeError(f"Servo {i} did not accept its hold position.")
            stationary()
            if checked(self.bus.read1ByteTxRx(i, 40)) == 0:
                checked(self.bus.write1ByteTxRx(i, 40, 1))
        time.sleep(0.1)
        failed = self.disabled_motors()
        if failed:
            raise RuntimeError(
                f"Servo {failed[0]} torque is still off. Check servo power."
            )
        self.pos = stationary()

    def sense(self):
        pos = tuple(checked(self.bus.ReadPos(i)) for i in IDS)
        moving = [checked(self.bus.ReadMoving(i)) for i in IDS]
        if not valid(pos, 14) or any(x not in (0, 1) for x in moving):
            raise RuntimeError("Check encoder readings and travel limits.")
        return pos, any(moving)

    def update(self):
        old = self.pos
        self.pos, moving = self.sense()
        still = not moving and distance(old, self.pos) <= 3
        if self.goal is not None:
            still = still and distance(self.goal, self.pos) <= 10
            if time.monotonic() > self.deadline:
                raise RuntimeError("Gimbal did not reach its position.")
        self.stable = self.stable + 1 if still else 0
        if self.stable >= 3:
            self.goal = None

    @property
    def ready(self):
        return self.goal is None and self.stable >= 3

    def move(self, goal):
        if not valid(goal):
            raise RuntimeError("Outside the allowed travel.")
        self.goal = tuple(goal)
        self.deadline = time.monotonic() + 5
        self.stable = 0
        for i, current, target in zip(IDS, self.pos, self.goal):
            if abs(target - current) > 3:
                checked(self.bus.WritePosEx(i, target, 500, 50))

    def stop(self):
        if self.goal is not None:
            current, moving = self.sense()
            for i, value, target in zip(IDS, current, self.goal):
                if moving or abs(value - target) > 3:
                    checked(self.bus.WritePosEx(i, value, 500, 50))
            self.goal = None
            self.stable = 0


@contextmanager
def devices():
    import fcntl

    with Path(__file__).open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Close the other print monitor window first.") from None
        port = PortHandler(PORT)
        camera = cv2.VideoCapture(CAMERA)
        try:
            if not camera.isOpened():
                raise RuntimeError(f"Cannot open webcam {CAMERA}.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not port.openPort() or not port.setBaudRate(115200):
                raise RuntimeError(f"Cannot open {PORT}.")
            yield Rig(sms_sts(port), camera)
        finally:
            camera.release()
            if port.is_open:
                port.closePort()


class Window:
    def __init__(self, root, rig):
        self.root, self.rig = root, rig
        root.title(TITLE)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", self.close)
        root.bind("q", self.close)
        width = min(960, root.winfo_screenwidth())
        height = min(int(width * 0.75) + 46, root.winfo_screenheight() - 65)
        root.geometry(f"{width}x{height}")
        self.bar = tk.Frame(root, padx=4, pady=4)
        self.bar.pack(side="bottom", fill="x")
        self.status = tk.Label(self.bar, anchor="w", font=("Helvetica", 12, "bold"))
        self.status.pack(side="left", fill="x", expand=True)
        self.canvas = tk.Canvas(root, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.item = self.canvas.create_image(0, 0)
        self.closed = False

    def button(self, text, command, **options):
        b = tk.Button(self.bar, text=text, command=command, **options)
        b.pack(side="left", padx=2)
        return b

    def close(self, event=None):
        if not self.closed:
            self.closed = True
            try:
                self.rig.stop()
            finally:
                self.root.quit()

    def tick(self):
        if self.closed:
            return
        ok, frame = self.rig.camera.read()
        if not ok or frame is None:
            raise RuntimeError("Webcam disconnected.")
        self.rig.update()
        frame, background = self.render(frame)
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        fh, fw = frame.shape[:2]
        scale = min(w / fw, h / fh)
        size = (max(1, round(fw * scale)), max(1, round(fh * scale)))
        rgb = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.configure(bg=background)
        self.canvas.coords(self.item, w // 2, h // 2)
        self.canvas.itemconfigure(self.item, image=self.photo)
        self.root.after(16, self.tick)


def show(factory):
    root = tk.Tk()
    root.withdraw()
    errors = []

    def failed(kind, error, traceback):
        errors.append(error)
        root.quit()

    root.report_callback_exception = failed
    try:
        with devices() as rig:
            window = factory(root, rig)
            root.deiconify()
            root.after(30, window.tick)
            try:
                root.mainloop()
            finally:
                window.close()
            if errors:
                raise errors[0]
    except (OSError, RuntimeError, cv2.error) as error:
        print(error, file=sys.stderr)
        messagebox.showerror(TITLE, str(error), parent=root)
        raise SystemExit(1) from error
    finally:
        root.destroy()


def load_model():
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    path = ROOT / "best.pt"
    if not path.is_file():
        raise FileNotFoundError("Missing best.pt. Check your clone.")
    model = YOLO(str(path))
    if set(model.names.values()) != {"spaghetti", "stringing", "zits"}:
        raise RuntimeError("Unexpected detector classes.")
    return model


def inspect(model, frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gray.std() < 10 or gray.mean() < 12 or gray.mean() > 245:
        return "CHECK VIEW", []
    result = model.predict(frame, imgsz=416, conf=0.30, device="cpu", verbose=False)[0]
    boxes = [
        (round(x0), round(y0), round(x1), round(y1), result.names[int(cls)], conf)
        for x0, y0, x1, y1, conf, cls in result.boxes.data.cpu().tolist()
    ]
    return ("BAD" if boxes else "GOOD"), boxes


def overlay(frame, verdict, boxes):
    if verdict in COLORS:
        frame = cv2.addWeighted(
            frame, 0.55, np.full_like(frame, COLORS[verdict]), 0.45, 0
        )
    for x0, y0, x1, y1, name, score in boxes:
        for color, width in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, width)
        tag = f"{name} {score:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        width = cv2.getTextSize(tag, font, 0.52, 1)[0][0] + 8
        x, y = max(0, min(x0, frame.shape[1] - width)), max(21, y0)
        cv2.rectangle(frame, (x, y - 21), (x + width, y), (0, 0, 0), -1)
        cv2.putText(
            frame, tag, (x + 4, y - 5), font, 0.52, (255, 255, 255), 1, cv2.LINE_AA
        )
    return frame, {"GOOD": "#005e00", "BAD": "#6c0000"}.get(verdict, "black")


class Monitor(Window):
    def __init__(self, root, rig, model, worker):
        super().__init__(root, rig)
        self.model, self.worker = model, worker
        self.running = False
        self.complete = all(rig.stops)
        self.task = None
        self.control = self.button("Start", self.toggle, width=8, state="disabled")
        root.bind("<space>", lambda event: self.control.invoke())

    def toggle(self):
        if self.running:
            self.running = False
            if self.task:
                self.task.cancel()
            self.rig.stop()
            self.control.configure(text="Start")
        elif self.complete and self.rig.ready:
            self.running = True
            self.control.configure(text="Stop")
            self.visit(0)

    def visit(self, index):
        if self.task:
            self.task.cancel()
        self.index = index
        self.rig.move(self.rig.stops[index])
        self.check_at, self.leave_at, self.task = None, None, None
        self.votes, self.boxes, self.verdict = [], [], ""

    def render(self, frame):
        if not self.running:
            self.control.configure(
                state="normal" if self.complete and self.rig.ready else "disabled"
            )
            self.status.configure(
                text="Ready"
                if self.complete
                else "Save all 3 positions in teach.py first"
            )
            return frame, "black"
        now = time.monotonic()
        if self.leave_at is not None and now >= self.leave_at:
            self.visit((self.index + 1) % 3)
        if self.rig.ready:
            if distance(self.rig.pos, self.rig.stops[self.index]) > 10:
                raise RuntimeError("Gimbal moved during inspection.")
            if self.check_at is None:
                self.check_at = now + 0.45
            if now >= self.check_at:
                if self.task is None:
                    self.task = self.worker.submit(inspect, self.model, frame.copy())
                elif self.task.done():
                    vote, self.boxes = self.task.result()
                    self.task = None
                    self.votes = (self.votes + [vote])[-3:]
                    agreed = self.votes.count(vote) >= 2
                    if agreed or len(self.votes) == 3 or self.leave_at is not None:
                        self.verdict = vote if agreed else "CHECK VIEW"
                        if self.leave_at is None:
                            self.leave_at = now + 2
        elif self.check_at is not None:
            raise RuntimeError("Gimbal moved during inspection.")
        caption = self.verdict or ("Checking" if self.rig.ready else "Moving")
        self.status.configure(text=f"Printer {self.index + 1}     {caption}")
        return overlay(frame, self.verdict, self.boxes)


def main():
    model = load_model()
    with ThreadPoolExecutor(max_workers=1) as worker:
        show(lambda root, rig: Monitor(root, rig, model, worker))


if __name__ == "__main__":
    main()

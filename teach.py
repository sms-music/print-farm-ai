import json
import os
import tempfile
from pathlib import Path

from run import prepare

if __name__ == "__main__":
    prepare()

import cv2
import tkinter as tk
from print_farm import FILE, LIMITS, TITLE, ZERO, Window, angle, distance, show, valid


def save(stops, offsets):
    with tempfile.NamedTemporaryFile(mode="w", dir=FILE.parent, delete=False) as f:
        temp = Path(f.name)
        json.dump({"offsets": offsets, "positions": stops}, f)
    try:
        os.replace(temp, FILE)
    finally:
        temp.unlink(missing_ok=True)


class Teach(Window):
    def __init__(self, root, rig):
        super().__init__(root, rig)
        root.title(f"{TITLE} - Teach")
        self.message = ""
        self.status.pack_forget()
        row = tk.Frame(self.bar)
        row.pack(side="top", fill="x")
        self.info = tk.Label(row, anchor="w")
        self.info.pack(side="left", fill="x", expand=True)
        self.status = tk.Label(row, anchor="e")
        self.status.pack(side="right", padx=6)
        self.arrows = []
        for title, key, axis, step in (
            ("←", "Left", 0, -24),
            ("→", "Right", 0, 24),
            ("↑", "Up", 1, 24),
            ("↓", "Down", 1, -24),
        ):

            def jog(event=None, axis=axis, step=step):
                self.jog(axis, step)

            self.arrows.append(
                self.button(title, jog, repeatdelay=300, repeatinterval=130)
            )
            root.bind(f"<{key}>", jog)
        self.buttons = []
        for index in range(3):

            def record(event=None, index=index):
                self.record(index)

            self.buttons.append(
                self.button(f"Save {index + 1}", record, state="disabled")
            )
            root.bind(str(index + 1), record)
        self.button("Done", self.close)

    def jog(self, axis, step):
        if not self.rig.ready:
            return
        pos = list(self.rig.pos)
        limit = LIMITS[axis]
        target = max(ZERO - limit, min(ZERO + limit, pos[axis] + step))
        if abs(target - pos[axis]) <= 3:
            self.message = "Limit"
            return
        pos[axis] = target
        self.message = ""
        self.rig.move(pos)

    def record(self, index):
        rig = self.rig
        if not rig.ready:
            return
        pos, moving = rig.sense()
        if moving or not valid(pos) or distance(pos, rig.pos) > 3:
            self.message = "Wait"
            return
        for i, other in enumerate(rig.stops):
            if i != index and other and distance(pos, other) <= 20:
                self.message = f"Near {i + 1}"
                return
        updated = rig.stops.copy()
        updated[index] = pos
        save(updated, rig.offsets)
        rig.stops = updated
        self.message = ""

    def render(self, frame):
        pan, tilt = map(angle, self.rig.pos)
        self.info.configure(text=f"Pan {pan:+.1f}°   Tilt {tilt:+.1f}°")
        saved = " ".join(str(i + 1) for i, stop in enumerate(self.rig.stops) if stop)
        self.status.configure(text=self.message or (f"Saved {saved}" if saved else ""))
        for button in self.buttons:
            button.configure(state="normal" if self.rig.ready else "disabled")
        h, w = frame.shape[:2]
        for color, width in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.drawMarker(frame, (w // 2, h // 2), color, cv2.MARKER_CROSS, 26, width)
        return frame, "black"


if __name__ == "__main__":
    show(Teach)

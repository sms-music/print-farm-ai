import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import imageio_ffmpeg

FPS = 15


class Recorder:
    def __init__(self, frame):
        folder = Path.home() / "Videos"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.path = folder / f"PrintFarm-{stamp}.mp4"
        binary = imageio_ffmpeg.get_ffmpeg_exe()
        h, w = frame.shape[:2]
        args = (
            f"-hide_banner -loglevel error -nostdin -y -f rawvideo -pix_fmt bgr24 "
            f"-s {w}x{h} -r {FPS} -i pipe:0 -an -c:v libx264 -threads 1 "
            "-preset ultrafast -tune zerolatency -crf 24 -maxrate 1000k "
            "-bufsize 1500k -pix_fmt yuv420p -movflags +faststart -f mp4"
        )
        with NamedTemporaryFile(dir=folder, prefix=".PrintFarm-", delete=False) as temp:
            self.temp = Path(temp.name)
        try:
            self.process = subprocess.Popen(
                [binary, *args.split(), str(self.temp)], stdin=subprocess.PIPE
            )
        except OSError:
            self.temp.unlink(missing_ok=True)
            raise
        self.frame = frame
        self.shape = frame.shape
        self.error = None
        self.done = threading.Event()
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self.encode)
        self.thread.start()

    @property
    def elapsed(self):
        return int(time.monotonic() - self.started)

    def encode(self):
        deadline = self.started
        try:
            with self.process.stdin as stream:
                while True:
                    frame = self.frame
                    if frame.shape != self.shape:
                        raise ValueError("Camera resolution changed.")
                    stream.write(memoryview(frame))
                    deadline += 1 / FPS
                    if self.done.wait(max(0, deadline - time.monotonic())):
                        last = self.frame
                        if last is not frame and last.shape == self.shape:
                            stream.write(memoryview(last))
                        break
            if self.process.wait(timeout=5) or not self.temp.stat().st_size:
                raise RuntimeError("MP4 encoding failed.")
            self.temp.replace(self.path)
        except Exception as exc:
            self.error = exc
            self.process.kill()
            self.process.wait()
            self.temp.unlink(missing_ok=True)

    def stop(self):
        self.done.set()
        self.thread.join(timeout=6)
        if self.thread.is_alive():
            self.process.kill()
            self.thread.join()
        if self.error:
            raise RuntimeError(str(self.error)) from self.error
        return self.path

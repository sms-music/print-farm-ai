from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def prepare():
    try:
        __import__("tkinter")
    except ImportError:
        raise SystemExit("Install Tk with sudo apt install python3-tk") from None
    if sys.version_info < (3, 10) or sys.version_info >= (3, 14):
        raise SystemExit("Use Python 3.10 to 3.13 on 64-bit Raspberry Pi OS.")
    if sys.maxsize <= 2**32:
        raise SystemExit("Use 64-bit Raspberry Pi OS for the PyTorch packages.")

    env = ROOT / ".venv"
    python = env / "bin" / "python"
    requirements = ROOT / "requirements.txt"
    marker = env / ".print-farm-packages"
    if not python.is_file() or not (env / "pyvenv.cfg").is_file():
        if subprocess.call([sys.executable, "-m", "venv", str(env)]):
            raise SystemExit("Install python3-venv and try again.")
    wanted = requirements.read_bytes()
    if not marker.is_file() or marker.read_bytes() != wanted:
        print("Installing print monitor packages...", flush=True)
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--only-binary=:all:",
                "-r",
                str(requirements),
            ],
            check=True,
        )
        marker.write_bytes(wanted)
    if Path(sys.prefix).resolve() != env.resolve():
        os.execv(python, [str(python), *sys.argv])


def main():
    if sys.argv[1:] not in ([], ["--check"]):
        raise SystemExit("Usage: python3 run.py [--check]")
    prepare()
    import print_farm

    if sys.argv[1:]:
        model = print_farm.load_model()
        sample = print_farm.np.zeros((360, 640, 3), dtype="uint8")
        model.predict(sample, imgsz=416, conf=0.30, device="cpu", verbose=False)
        print("OK: Tkinter, OpenCV, servo driver and best.pt. No devices opened.")
        return
    print_farm.main()


if __name__ == "__main__":
    main()

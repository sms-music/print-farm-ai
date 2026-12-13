import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ORIGIN = "https://github.com/sms-music/print-farm-ai"


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        timeout=15,
        text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    ).strip()


def update():
    try:
        if not (ROOT / ".git").is_dir() or (
            git("remote", "get-url", "origin") not in (ORIGIN, ORIGIN + ".git")
            or git("branch", "--show-current") != "main"
            or git("status", "--porcelain", "--untracked-files=no")
        ):
            print("Using local code.", flush=True)
            return
        git("fetch", "--no-tags", "origin", "main")
        print(git("merge", "--ff-only", "FETCH_HEAD"), flush=True)
    except (OSError, subprocess.SubprocessError) as exc:
        print("Update unavailable. Using local code.", exc, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--offline"]):
        raise SystemExit("Usage: python3 start.py [--offline]")
    if not sys.argv[1:]:
        update()
    os.execv(sys.executable, [sys.executable, str(ROOT / "run.py")])

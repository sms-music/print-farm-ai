#!/usr/bin/env python3
"""Pi launcher for sms-music/print-farm-ai. Run as your normal desktop user.

Each launch trusts the controller on this repository's main branch.
Use python3 start.py --offline to skip the check. The standalone distribution
includes the initial controller and model. For a Git checkout supply best.pt.
"""

import ast
import base64
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from urllib.request import Request, urlopen
import zlib

ROOT = Path(__file__).resolve().parent
# Pin the numeric GitHub repository ID so a name change cannot retarget updates.
URL = "https://api.github.com/repositories/1494638837/contents/print_farm.py?ref=main"
LIVE = ROOT / "print_farm_live.py"
MODEL = ROOT / "best.pt"
HEADER = b"# Managed by start.py | SHA256 "
MAX_SIZE = 512 * 1024


def verify(source):
    """Reject malformed downloads before changing the on-disk copy."""
    if not source or len(source) > MAX_SIZE:
        raise ValueError("Unexpected controller size")
    tree = ast.parse(source, filename=str(LIVE))
    if not any(
        isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body
    ):
        raise ValueError("Missing controller entry point")
    compile(tree, str(LIVE), "exec")


def fetch():
    request = Request(
        URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "print-farm-pi",
            "Cache-Control": "no-cache",
        },
    )
    with urlopen(request, timeout=4) as response:
        if response.geturl() != URL:
            raise ValueError("Unexpected update URL")
        metadata = json.loads(response.read(MAX_SIZE * 2))
    if (metadata["type"], metadata["path"], metadata["encoding"]) != (
        "file",
        "print_farm.py",
        "base64",
    ):
        raise ValueError("Unexpected file from GitHub")
    source = base64.b64decode("".join(metadata["content"].split()), validate=True)
    blob = b"blob %d\0" % len(source) + source
    if (
        len(source) != metadata["size"]
        or hashlib.sha1(blob).hexdigest() != metadata["sha"]
    ):
        raise ValueError("Download does not match the GitHub file")
    verify(source)
    return source


def digest(data):
    return hashlib.sha256(data).hexdigest().encode("ascii")


def install(path, data, replace=False):
    """Finish writes in the same folder before publishing a complete file."""
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    try:
        if replace:
            os.replace(name, path)
        else:
            # An existing model or user file is never replaced on first install.
            os.link(name, path)
    finally:
        name.unlink(missing_ok=True)


def prepare(offline=False):
    if not MODEL.is_file():
        if not PACKED_MODEL:
            raise FileNotFoundError("Place your trusted best.pt beside start.py.")
        weights = zlib.decompress(base64.b64decode(PACKED_MODEL))
        if (
            digest(weights)
            != b"62280c0d45c743c288f4e5906bd8dec51ca13057253c6f4f14192709bf094815"
        ):
            raise ValueError("Copy start.py again. The embedded model is incomplete.")
        install(MODEL, weights)

    before = LIVE.read_bytes() if LIVE.exists() else None
    if before is not None:
        line, _, source = before.partition(b"\n")
        if line != HEADER + digest(source) or LIVE.is_symlink():
            print(
                "Local changes detected. Running the local file without overwriting it."
            )
            return LIVE

    if not offline:
        try:
            remote = fetch()
            payload = HEADER + digest(remote) + b"\n" + remote
            if before == payload:
                print("Controller up to date.")
            elif before is None or LIVE.read_bytes() == before:
                if before is not None:
                    install(ROOT / ".print_farm_previous", before, replace=True)
                install(LIVE, payload, replace=before is not None)
                print("Controller updated from GitHub.")
            else:
                print("Local edits detected during update. Keeping them.")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            SyntaxError,
            EOFError,
            HTTPException,
        ) as exc:
            print("Update unavailable. Using local code.", exc)
    if LIVE.is_file():
        return LIVE
    if PACKED_SOURCE:
        initial = zlib.decompress(base64.b64decode(PACKED_SOURCE))
        verify(initial)
        install(LIVE, HEADER + digest(initial) + b"\n" + initial)
        return LIVE
    return ROOT / "print_farm.py"


def main():
    if sys.argv[1:] not in ([], ["--offline"]):
        raise SystemExit("Usage: python3 start.py [--offline]")
    controller = prepare(offline="--offline" in sys.argv)
    sys.argv = [str(controller)]
    runpy.run_path(str(controller), run_name="__main__")


# Standalone distribution only. The repository contains code only.
PACKED_SOURCE = b""
PACKED_MODEL = b""

if __name__ == "__main__":
    main()

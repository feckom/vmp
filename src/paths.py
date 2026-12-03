"""Resolution of application files (next to vmp.py / vmp.exe) and bundled resources."""

from __future__ import annotations

import sys
from pathlib import Path


# Project root (folder containing vmp.py), one level above src/
APP_DIR = Path(__file__).resolve().parent.parent

# Folder with user data (vmp.json, music/, backgrounds/, logs/): next to vmp.exe when frozen, else the project root
BASE_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else APP_DIR


def resolve_user_dir(path: str) -> Path:
    """Resolve a user folder: absolute as-is; relative from the working dir if it exists there, else next to the app."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    if (Path.cwd() / p).exists():
        return Path.cwd() / p
    return BASE_DIR / p


def _resolve_resource(filename: str) -> Path:
    candidates = [APP_DIR / filename, Path.cwd() / filename]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / filename)
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]

FONT_PATH = _resolve_resource("vmp.ttf")

ICON_PATH = _resolve_resource("vmp.png")

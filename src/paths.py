"""Resolution of application files (next to vmp.py / vmp.exe) and bundled resources."""

from __future__ import annotations

import sys
from pathlib import Path


# Project root (folder containing vmp.py), one level above src/
APP_DIR = Path(__file__).resolve().parent.parent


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

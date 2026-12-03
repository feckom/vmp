"""User settings (vmp.json) load/save."""

from __future__ import annotations

import json
import os
import numpy as np
from pathlib import Path
from typing import Dict, Optional

from src.logs import log
from src.paths import BASE_DIR


DEFAULT_SETTINGS: Dict[str, object] = {
    "volume": 0.85,
    "muted": False,
    "view_mode": 0,
    "shuffle": False,
    "repeat_mode": "off",
    "bg_enabled": True,
    "colors_from_background": True,
    "last_track": "",
}

def get_settings_path() -> Path:
    return BASE_DIR / "vmp.json"

def load_settings(path: Optional[Path] = None) -> Dict[str, object]:
    cfg = dict(DEFAULT_SETTINGS)
    p = path or get_settings_path()
    legacy = p.with_name("settings.json")
    src = p if p.exists() else (legacy if legacy.exists() else None)
    if src is None:
        save_settings(cfg, p)
        return cfg
    try:
        raw = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return cfg
        if isinstance(raw.get("volume"), (int, float)):
            cfg["volume"] = float(np.clip(raw["volume"], 0.0, 1.0))
        if isinstance(raw.get("muted"), bool):
            cfg["muted"] = raw["muted"]
        if isinstance(raw.get("view_mode"), int):
            cfg["view_mode"] = max(0, min(3, raw["view_mode"]))
        if isinstance(raw.get("shuffle"), bool):
            cfg["shuffle"] = raw["shuffle"]
        if raw.get("repeat_mode") in ("off", "all", "one"):
            cfg["repeat_mode"] = raw["repeat_mode"]
        if isinstance(raw.get("bg_enabled"), bool):
            cfg["bg_enabled"] = raw["bg_enabled"]
        if isinstance(raw.get("colors_from_background"), bool):
            cfg["colors_from_background"] = raw["colors_from_background"]
        elif isinstance(raw.get("dynamic_colors"), bool):
            cfg["colors_from_background"] = raw["dynamic_colors"]
        if isinstance(raw.get("last_track"), str):
            cfg["last_track"] = raw["last_track"]
        if not p.exists() or "colors_from_background" not in raw:
            save_settings(cfg, p)
    except Exception as e:
        log.debug("Failed to load settings from %s: %s", src, e)
    return cfg

def save_settings(data: Dict[str, object], path: Optional[Path] = None) -> None:
    p = path or get_settings_path()
    tmp = p.with_name(p.name + ".tmp")
    try:
        # Atomic write: a crash mid-write never leaves a truncated vmp.json behind
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    except Exception as e:
        log.debug("Failed to save settings to %s: %s", p, e)

"""logs module of VMP (split from vmp.py)."""

from __future__ import annotations

import logging
import logging.handlers
import sys


log = logging.getLogger("vmp")

# ========== LOGGING & METADATA ==========
def setup_logging(debug: bool = False) -> logging.Logger:
    lg = logging.getLogger("vmp")
    for h in list(lg.handlers):
        lg.removeHandler(h)
    lg.setLevel(logging.DEBUG if debug else logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    ch.setLevel(logging.DEBUG if debug else logging.INFO)
    lg.addHandler(ch)
    try:
        from src.paths import BASE_DIR

        log_dir = BASE_DIR / "logs"
        log_dir.mkdir(exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_dir / "player.log", maxBytes=4_000_000, backupCount=5, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        fh.setLevel(logging.DEBUG)
        lg.addHandler(fh)
    except Exception as e:
        print("Log file init failed:", e, file=sys.stderr)
    logging.getLogger().setLevel(logging.WARNING)
    return lg

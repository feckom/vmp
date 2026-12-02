"""util module of VMP (split from vmp.py)."""

from __future__ import annotations




def format_time(sec: float) -> str:
    sec_i = max(0, int(sec))
    if sec_i >= 3600:
        h, rem = divmod(sec_i, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}"
    m, s = divmod(sec_i, 60)
    return f"{m:02d}:{s:02d}"

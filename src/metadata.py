"""metadata module of VMP (split from vmp.py)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Tuple


_CLEAN_PAT = re.compile(
    r"(?i)\b(official\svideo|lyrics?|audio|hd|hq|remaster(?:ed)?|live|clip|mv|"
    r"visualizer|topic|karaoke|instrumental|mono|stereo|remix|mix|edit|radio\sedit|"
    r"feat\.?.+|ft\.?.+)\b"
)

_BRACKETS = re.compile(r"[\(\[\{].*?[\)\]\}]")

_MULTI_SPACE = re.compile(r"\s{2,}")

_SMALL_WORDS_RE = re.compile(
    r"\b(And|Or|The|Of|Ft\.|Feat\.|Vs\.|A|An|To|In|On|For|With|From|By|At|As|But)\b"
)

def smart_titlecase(s: str) -> str:
    return _SMALL_WORDS_RE.sub(lambda m: m.group(0).lower(), s.strip().title())

def guess_from_filename(path: Path) -> Tuple[Optional[str], Optional[str]]:
    name = path.stem.replace("_", " ").replace(".", " ")
    name = re.sub(r"^\s*\d{1,3}\s*[-. ]\s*", "", name)
    name = _MULTI_SPACE.sub(" ", _CLEAN_PAT.sub(" ", _BRACKETS.sub(" ", name))).strip(" -")
    artist, title = None, None
    for sep in (" - ", " – ", " — "):
        if sep in name:
            parts = [x.strip() for x in name.split(sep, 1)]
            if len(parts) == 2 and all(parts):
                artist, title = smart_titlecase(parts[0]), smart_titlecase(parts[1])
                break
    if not title and name:
        title = smart_titlecase(name)
    if not artist:
        parent = _MULTI_SPACE.sub(" ", _BRACKETS.sub(" ", path.parent.name.replace("_", " "))).strip()
        if parent and parent.lower() not in ("music", "mp3", "tracks", "songs"):
            artist = smart_titlecase(parent)
    return (title or None, artist or None)

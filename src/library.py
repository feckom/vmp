"""library module of VMP (split from vmp.py)."""

from __future__ import annotations

import miniaudio
import numpy as np
import threading
from functools import lru_cache
from collections import OrderedDict
from mutagen import File as MutaFile
from mutagen.easyid3 import EasyID3
from pathlib import Path
from typing import List, Optional, Tuple

from src.logs import log
from src.metadata import guess_from_filename


@lru_cache(maxsize=8192)
def _norm_key(path: Path | str) -> str:
    # Memoized: Path.resolve() is a filesystem call and this runs per FFT tick / per frame near track end
    try:
        return str(Path(path).resolve()).lower()
    except Exception:
        return str(path).replace("\\", "/").lower()

class Track:
    def __init__(self, path: Path, no_tags: bool = False):
        self.path = path
        self.title, self.artist = guess_from_filename(path) if no_tags else self._read_or_guess_tags()
        self.duration_sec = self._fast_length()

    def _read_or_guess_tags(self) -> Tuple[Optional[str], Optional[str]]:
        title: Optional[str] = None
        artist: Optional[str] = None
        try:
            tags = EasyID3(str(self.path))
            title = tags.get("title", [None])[0]
            artist = tags.get("artist", [None])[0]
        except Exception:
            try:
                mf = MutaFile(str(self.path), easy=True)
                if mf:
                    title = (mf.get("title") or [None])[0]
                    artist = (mf.get("artist") or [None])[0]
            except Exception:
                pass
        if not title or not str(title).strip() or not artist or not str(artist).strip():
            g_title, g_artist = guess_from_filename(self.path)
            title = title if title and str(title).strip() else g_title
            artist = artist if artist and str(artist).strip() else g_artist
        return (
            str(title).strip() if title and str(title).strip() else None,
            str(artist).strip() if artist and str(artist).strip() else None,
        )

    def _fast_length(self) -> float:
        try:
            mf = MutaFile(str(self.path))
            if mf and mf.info and getattr(mf.info, "length", None):
                return float(mf.info.length)
        except Exception:
            pass
        try:
            info = miniaudio.get_file_info(str(self.path))
            if info and info.duration > 0:
                return float(info.duration)
        except Exception:
            pass
        return 0.0

    def display_title(self) -> str:
        if self.artist and self.title:
            return f"{self.artist} — {self.title}"
        return self.title or self.path.stem

class Library:
    def __init__(self, exts: Tuple[str, ...], ignore_dirs: List[str], no_tags: bool):
        self.tracks: List[Track] = []
        self.exts = tuple(x.lower().strip() for x in exts)
        self.ignore_dirs = {d.lower() for d in ignore_dirs}
        self.no_tags = no_tags

    def scan(self, base_dir: Path) -> None:
        for p in base_dir.rglob("*"):
            try:
                if any(part.lower() in self.ignore_dirs for part in p.parts):
                    continue
                if p.is_file() and p.suffix.lower() in self.exts:
                    self.tracks.append(Track(p, no_tags=self.no_tags))
            except Exception as e:
                log.debug("Skipping path %s: %s", p, e)
        self.tracks.sort(key=lambda t: str(t.path).lower())

# ========== AUDIO DECODING & FFT ==========
class AnalysisCache:
    def __init__(self, capacity: int = 16):
        self.cap = max(1, int(capacity))
        self.od: "OrderedDict[str, Tuple[np.ndarray, int, float]]" = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: str) -> Optional[Tuple[np.ndarray, int, float]]:
        with self.lock:
            val = self.od.get(key)
            if val is not None:
                self.od.move_to_end(key)
            return val

    def contains(self, key: str) -> bool:
        with self.lock:
            return key in self.od

    def put(self, key: str, samples: np.ndarray, sr: int, dur: float) -> None:
        with self.lock:
            if key in self.od:
                self.od.move_to_end(key)
            self.od[key] = (samples, sr, dur)
            while len(self.od) > self.cap:
                self.od.popitem(last=False)

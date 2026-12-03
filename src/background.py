"""background module of VMP (split from vmp.py)."""

from __future__ import annotations

import pygame
import random
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.config import VIS
from src.logs import log
from src.palette import DEFAULT_PALETTE, ThemePalette, blend_palette, extract_palette_from_surface


# ========== BACKGROUND & UI RENDERERS ==========
class BackgroundManager:
    CACHE_MAX = 6

    def __init__(self, bg_dir: str, enabled: bool = True, dynamic_colors: bool = True):
        self.paths: List[Path] = []
        if bg_dir:
            d = Path(bg_dir).expanduser()
            if d.exists():
                self.paths = [p for p in sorted(d.rglob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        self.enabled = bool(enabled) and bool(self.paths)
        self.dynamic_colors = bool(dynamic_colors)
        self.index = 0
        self._orig: Optional[pygame.Surface] = None
        self.current: Optional[pygame.Surface] = None
        self.dark: Optional[pygame.Surface] = None
        self._cache: "OrderedDict[Tuple[int, int], pygame.Surface]" = OrderedDict()
        self._palette_cache: Dict[Path, ThemePalette] = {}
        self._bg_palette: Optional[ThemePalette] = None
        self.active_palette: ThemePalette = DEFAULT_PALETTE

    @property
    def target_palette(self) -> ThemePalette:
        if self.enabled and self.dynamic_colors and self._bg_palette is not None:
            return self._bg_palette
        return DEFAULT_PALETTE

    def update_palette(self, dt: float) -> ThemePalette:
        self.active_palette = blend_palette(self.active_palette, self.target_palette, min(1.0, max(0.05, dt * 3.5)))
        return self.active_palette

    def toggle_dynamic_colors(self) -> bool:
        self.dynamic_colors = not self.dynamic_colors
        if self.dynamic_colors and self.enabled and self._orig is not None and self._bg_palette is None:
            p = self.paths[self.index] if self.paths and 0 <= self.index < len(self.paths) else None
            pal = self._palette_cache.get(p) if p is not None else None
            if pal is None:
                pal = extract_palette_from_surface(self._orig)
                if p is not None:
                    self._palette_cache[p] = pal
            self._bg_palette = pal
        return self.dynamic_colors

    def _ensure_dark(self, size: Tuple[int, int]) -> None:
        if self.dark is None or self.dark.get_size() != size:
            self.dark = pygame.Surface(size, pygame.SRCALPHA)
            self.dark.fill((0, 0, 0, 110))

    @staticmethod
    def _scale_cover(src: pygame.Surface, w: int, h: int) -> pygame.Surface:
        iw, ih = src.get_width(), src.get_height()
        scale = max(w / max(1, iw), h / max(1, ih))
        img = pygame.transform.smoothscale(src, (max(w, int(iw * scale)), max(h, int(ih * scale))))
        x, y = max(0, (img.get_width() - w) // 2), max(0, (img.get_height() - h) // 2)
        return img.subsurface(pygame.Rect(x, y, w, h)).copy()

    def choose(self, size: Tuple[int, int], keep_index: bool = False) -> None:
        if not self.enabled or not self.paths:
            self.clear()
            return
        self.index = max(0, min(self.index, len(self.paths) - 1)) if keep_index else random.randrange(len(self.paths))
        p = self.paths[self.index]
        try:
            img = pygame.image.load(str(p))
            self._orig = img.convert_alpha() if p.suffix.lower() == ".png" else img.convert()
            if self.dynamic_colors:
                pal = self._palette_cache.get(p)
                if pal is None:
                    pal = extract_palette_from_surface(self._orig)
                    self._palette_cache[p] = pal
                self._bg_palette = pal
            else:
                self._bg_palette = None
            self._cache.clear()
            self.current = self._scale_cover(self._orig, *size)
            self._cache[size] = self.current
            self._ensure_dark(size)
        except Exception as e:
            log.debug("Background load failed %s: %s", p, e)
            self.clear()

    def rescale(self, size: Tuple[int, int]) -> None:
        if self._orig is None:
            return
        cached = self._cache.get(size)
        if cached is not None:
            self._cache.move_to_end(size)
            self.current = cached
        else:
            self.current = self._scale_cover(self._orig, *size)
            self._cache[size] = self.current
            while len(self._cache) > self.CACHE_MAX:
                self._cache.popitem(last=False)
        self._ensure_dark(size)

    def clear(self) -> None:
        self._orig = None
        self.current = None
        self.dark = None
        self._bg_palette = None
        self._cache.clear()

    def toggle(self, size: Tuple[int, int]) -> None:
        self.enabled = not self.enabled
        if self.enabled:
            self.choose(size, keep_index=True)
        else:
            self.clear()

    def step(self, delta: int, size: Tuple[int, int]) -> None:
        if self.paths:
            self.index = (self.index + delta) % len(self.paths)
            self.choose(size, keep_index=True)

    def draw(self, screen: pygame.Surface, allow_rescale: bool = True) -> None:
        size = screen.get_size()
        if self.enabled and self.current is not None:
            if self.current.get_size() != size:
                if allow_rescale:
                    self.rescale(size)
                else:
                    # Window is being resized: show the stale scale (no costly smoothscale per drag frame)
                    screen.fill(VIS.bg_color)
            screen.blit(self.current, (0, 0))
            if self.dark is not None:
                screen.blit(self.dark, (0, 0))
        else:
            screen.fill(VIS.bg_color)

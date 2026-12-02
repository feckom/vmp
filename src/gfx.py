"""gfx module of VMP (split from vmp.py)."""

from __future__ import annotations

import math
import pygame
import pygame.gfxdraw as gfxdraw
from collections import OrderedDict
from typing import Tuple


_glow_cache: "OrderedDict[Tuple[int, int, Tuple[int, int, int], int], pygame.Surface]" = OrderedDict()

_GLOW_CACHE_MAX = 64

# ========== FERROFLUID & VISUALIZER ==========
def build_glow_circle_surface(
    radius: int, glow: int, color_rgb: Tuple[int, int, int], thickness: int = 2
) -> pygame.Surface:
    key = (radius, glow, color_rgb, thickness)
    cached = _glow_cache.get(key)
    if cached is not None:
        _glow_cache.move_to_end(key)
        return cached
    size = (radius + glow + thickness + 2) * 2
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    center = size // 2
    r, g, b = color_rgb
    for i in range(glow, 0, -1):
        gfxdraw.filled_circle(surf, center, center, radius + i, (r, g, b, min(255, 12 * i)))
    _glow_cache[key] = surf
    while len(_glow_cache) > _GLOW_CACHE_MAX:
        _glow_cache.popitem(last=False)
    return surf

def lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (int(c1[0] + (c2[0] - c1[0]) * t), int(c1[1] + (c2[1] - c1[1]) * t), int(c1[2] + (c2[2] - c1[2]) * t))

def draw_progress_arc_aa(
    surf: pygame.Surface, rect: pygame.Rect, start_angle: float, fraction: float, color_rgb: Tuple[int, int, int], width: int
) -> None:
    fraction = max(0.0, min(1.0, fraction))
    if fraction <= 0.0005:
        return
    color = (*color_rgb, 255)
    end_angle = start_angle + 2.0 * math.pi * fraction
    pygame.draw.arc(surf, color, rect, start_angle, end_angle, width)
    for d in (-width // 2, width // 2):
        pygame.draw.arc(surf, color, rect.inflate(d, d), start_angle, end_angle, 1)

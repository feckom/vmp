"""palette module of VMP (split from vmp.py)."""

from __future__ import annotations

import colorsys
import math
import numpy as np
import pygame
from dataclasses import dataclass
from typing import Tuple

from src.config import VIS
from src.logs import log


@dataclass(frozen=True)
class ThemePalette:
    bar_color: Tuple[int, int, int] = VIS.bar_color
    accent_color: Tuple[int, int, int] = VIS.yellow
    alert_color: Tuple[int, int, int] = VIS.red
    voice_color: Tuple[int, int, int] = VIS.voice_base_color

DEFAULT_PALETTE = ThemePalette()

def _hsv_to_rgb255(h: float, s: float, v: float) -> Tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0.0, min(1.0, s)), max(0.0, min(1.0, v)))
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))

def extract_palette_from_surface(surf: pygame.Surface) -> ThemePalette:
    """Extract a vivid, readable accent palette from a background image using HSV vibrancy binning."""
    try:
        small = pygame.transform.smoothscale(surf, (48, 48))
        arr = pygame.surfarray.array3d(small).reshape(-1, 3).astype(np.float32) * (1.0 / 255.0)
        r, g, b = arr[:, 0], arr[:, 1], arr[:, 2]
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        delta = cmax - cmin
        val = cmax
        sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)

        mask = (sat >= 0.22) & (val >= 0.18) & (val <= 0.96)
        if int(mask.sum()) < 20:
            mask = (sat >= 0.12) & (val >= 0.15)
        if int(mask.sum()) < 10:
            return DEFAULT_PALETTE

        rm, gm, bm = r[mask], g[mask], b[mask]
        dm = np.maximum(delta[mask], 1e-6)
        cm = cmax[mask]
        sm, vm = sat[mask], val[mask]

        hue = np.zeros_like(cm)
        m_r = cm == rm
        m_g = (~m_r) & (cm == gm)
        m_b = (~m_r) & (~m_g)
        hue[m_r] = ((gm[m_r] - bm[m_r]) / dm[m_r]) % 6.0
        hue[m_g] = ((bm[m_g] - rm[m_g]) / dm[m_g]) + 2.0
        hue[m_b] = ((rm[m_b] - gm[m_b]) / dm[m_b]) + 4.0
        hue = (hue / 6.0) % 1.0

        weights = (sm ** 1.5) * vm
        n_bins = 24
        bins = np.clip((hue * n_bins).astype(np.int32), 0, n_bins - 1)
        hist = np.bincount(bins, weights=weights, minlength=n_bins)
        peak_bin = int(np.argmax(hist))
        near = ((bins - peak_bin + 1) % n_bins) <= 2

        h_sel = hue[near]
        w_sel = weights[near]
        angles = h_sel * (2.0 * np.pi)
        h_dom = (math.atan2(float(np.sum(np.sin(angles) * w_sel)), float(np.sum(np.cos(angles) * w_sel))) / (2.0 * np.pi)) % 1.0
        s_dom = float(np.average(sm[near], weights=w_sel)) if float(w_sel.sum()) > 1e-6 else 0.78

        return ThemePalette(
            bar_color=_hsv_to_rgb255(h_dom, float(np.clip(s_dom, 0.65, 0.90)), 0.88),
            accent_color=_hsv_to_rgb255((h_dom + 0.08) % 1.0, 0.52, 0.98),
            alert_color=_hsv_to_rgb255((h_dom + 0.45) % 1.0, 0.82, 0.95),
            voice_color=_hsv_to_rgb255(h_dom, 0.28, 0.84),
        )
    except Exception as e:
        log.debug("Palette extraction failed: %s", e)
        return DEFAULT_PALETTE

def _step_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    """Move c1 toward c2 by fraction t, always at least 1 unit per channel so the blend converges exactly."""
    out = []
    for a, b in zip(c1, c2):
        d = b - a
        if d == 0:
            out.append(a)
            continue
        step = int(round(d * t))
        if step == 0:
            step = 1 if d > 0 else -1
        out.append(b if abs(step) >= abs(d) else a + step)
    return (out[0], out[1], out[2])

def blend_palette(a: ThemePalette, b: ThemePalette, t: float) -> ThemePalette:
    if t >= 0.995 or a == b:
        return b
    return ThemePalette(
        bar_color=_step_color(a.bar_color, b.bar_color, t),
        accent_color=_step_color(a.accent_color, b.accent_color, t),
        alert_color=_step_color(a.alert_color, b.alert_color, t),
        voice_color=_step_color(a.voice_color, b.voice_color, t),
    )

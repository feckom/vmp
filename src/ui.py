"""ui module of VMP (split from vmp.py)."""

from __future__ import annotations

import pygame
import time
from typing import Dict, List, Optional, Tuple

from src.audio import AudioEngine
from src.beat import BeatTracker
from src.config import UI, VIS
from src.paths import FONT_PATH
from src.util import format_time
from src.visualizer import Visualizer


def load_system(size: int, bold: bool = True) -> pygame.font.Font:
    name = pygame.font.match_font("segoe ui,segoeui,arial,tahoma,verdana,calibri,dejavusans", bold=bold)
    return pygame.font.Font(name, size) if name else pygame.font.SysFont(None, size, bold=bold)

def load_cyber(size: int) -> pygame.font.Font:
    try:
        return pygame.font.Font(str(FONT_PATH), size)
    except Exception:
        return load_system(size, bold=True)

def ellipsize_text(font: pygame.font.Font, txt: str, max_w: int) -> str:
    if not txt or max_w <= 0:
        return ""
    if font.size(txt)[0] <= max_w:
        return txt
    ell = "…"
    lo, hi = 0, len(txt)
    while lo < hi:
        mid = (lo + hi) // 2
        if font.size(txt[:mid] + ell)[0] <= max_w:
            lo = mid + 1
        else:
            hi = mid
    return txt[: max(0, lo - 1)] + ell

def render_with_outline(
    font: pygame.font.Font, txt: str, fill_rgb: Tuple[int, int, int], outline_px: int = 2
) -> Optional[pygame.Surface]:
    if not txt:
        return None
    base = font.render(txt, True, fill_rgb)
    if outline_px <= 0:
        return base
    surf = pygame.Surface((base.get_width() + 2 * outline_px, base.get_height() + 2 * outline_px), pygame.SRCALPHA)
    out = font.render(txt, True, (0, 0, 0))
    for dx in (-outline_px, 0, outline_px):
        for dy in (-outline_px, 0, outline_px):
            if dx or dy:
                surf.blit(out, (dx + outline_px, dy + outline_px))
    surf.blit(base, (outline_px, outline_px))
    return surf

class UiRenderer:
    """Unified bottom-center text stack (title, time, HUD, debug, volume, toast) + help overlay."""

    # 4 clean view modes (keys 1..4 or V to cycle)
    MODES = (
        {"title": True, "time": True, "hud": False, "fps": False},   # 1: Track + Time (default)
        {"title": True, "time": True, "hud": True, "fps": False},    # 2: Track + Time + HUD
        {"title": True, "time": True, "hud": True, "fps": True},     # 3: Full Debug
        {"title": False, "time": False, "hud": False, "fps": False}, # 4: Clean (visuals only)
    )

    def __init__(self):
        self.title_font = load_cyber(VIS.title_font_size)
        self.time_font = load_system(VIS.time_font_size, bold=True)
        self.small_font = load_system(16, bold=True)
        self.vol_font = load_system(18, bold=True)
        self.mode_idx = 0
        self.help_visible = False
        self._cache: Dict[str, object] = {}
        self._ell_cache: Dict[Tuple[int, str, int], str] = {}
        self._help_surf: Optional[pygame.Surface] = None

    def _ellipsize(self, font: pygame.font.Font, txt: str, max_w: int) -> str:
        """Memoized ellipsize_text (font.size() measuring every frame is wasted work for static strings)."""
        key = (id(font), txt, max_w)
        res = self._ell_cache.get(key)
        if res is None:
            if len(self._ell_cache) > 128:
                self._ell_cache.clear()
            res = ellipsize_text(font, txt, max_w)
            self._ell_cache[key] = res
        return res

    def _cached_render(self, slot: str, key: object, fn) -> Optional[pygame.Surface]:
        if self._cache.get(f"{slot}_k") != key:
            self._cache[f"{slot}_k"] = key
            self._cache[f"{slot}_s"] = fn()
        return self._cache.get(f"{slot}_s")  # type: ignore[return-value]

    def draw(
        self,
        screen: pygame.Surface,
        audio: AudioEngine,
        beat: BeatTracker,
        viz: Visualizer,
        pos_now: float,
        dur_now: float,
        fps_val: float,
        last_vol_t: float,
        toast_msg: str,
        toast_until: float,
        text_color: Tuple[int, int, int] = VIS.yellow,
        dynamic_colors: bool = True,
    ) -> None:
        w, h = screen.get_size()
        mode = self.MODES[self.mode_idx]
        now = time.time()
        vol_active = (now - last_vol_t) < UI.volume_popup_sec
        toast_active = bool(toast_msg) and now < toast_until

        if any(mode.values()) or vol_active or toast_active:
            # Rows are per-pixel-alpha surfaces blitted straight to the screen (no full-screen overlay pass)
            col = text_color
            x_center = w // 2
            max_w = max(80, w - 80)
            rows: List[pygame.Surface] = []

            if mode["title"]:
                t_ell = self._ellipsize(self.title_font, audio.current_track.display_title(), max_w)
                s = self._cached_render("title", (t_ell, col), lambda: render_with_outline(self.title_font, t_ell, col, 2))
                if s:
                    rows.append(s)

            if mode["time"]:
                time_txt = f"{format_time(pos_now)} / {format_time(dur_now)}"
                s = self._cached_render("time", (time_txt, col), lambda: render_with_outline(self.time_font, time_txt, col, 1))
                if s:
                    rows.append(s)

            if mode["hud"]:
                rep = "ONE" if audio.repeat_one else ("ALL" if audio.repeat_all else "OFF")
                hud_txt = self._ellipsize(
                    self.small_font,
                    f"[S]huffle: {'ON' if audio.shuffle else 'OFF'}  [R]epeat: {rep}  [C]olors: {'DYN' if dynamic_colors else 'DEF'}  [F] Fullscreen  [V/1..4] View: {self.mode_idx + 1}  [H] Help",
                    max_w,
                )
                s = self._cached_render("hud", (hud_txt, col), lambda: self.small_font.render(hud_txt, True, col))
                if s:
                    rows.append(s)

            if mode["fps"]:
                bpm_txt = f"{beat.bpm:5.1f}" if beat.bpm > 0.0 else "--"
                dbg = ellipsize_text(self.small_font, f"FPS {fps_val:4.1f} | BPM {bpm_txt} | Ferro: {viz.ferro.status_label}", max_w)
                s = self._cached_render("fps", (dbg, col), lambda: self.small_font.render(dbg, True, col))
                if s:
                    rows.append(s)

            gap = 8
            bot_pad = min(max(VIS.bottom_text_margin_px, int(h * VIS.bottom_text_margin_frac)), max(gap, h // 4))
            y_top = h - bot_pad
            if rows:
                total_h = sum(r.get_height() for r in rows) + gap * (len(rows) - 1)
                y = max(gap, h - bot_pad - total_h)
                y_top = y
                for r in rows:
                    screen.blit(r, r.get_rect(centerx=x_center, y=y))
                    y += r.get_height() + gap

            if vol_active:
                vol_txt = f"VOL {int(round(audio.volume * 100))}%"
                vs = self._cached_render("vol", (vol_txt, col), lambda: render_with_outline(self.vol_font, vol_txt, col, 2))
                if vs:
                    vy = max(gap, y_top - vs.get_height() - gap)
                    screen.blit(vs, vs.get_rect(centerx=x_center, y=vy))
                    y_top = vy

            if toast_active:
                tmsg = self._ellipsize(self.vol_font, toast_msg, max_w)
                ts = self._cached_render("toast", (tmsg, col), lambda: self.vol_font.render(tmsg, True, col))
                if ts:
                    screen.blit(ts, ts.get_rect(centerx=x_center, y=max(gap, y_top - ts.get_height() - 4)))

        if self.help_visible:
            if self._help_surf is None or self._help_surf.get_size() != (w, h):
                self._help_surf = self._build_help(w, h)
            screen.blit(self._help_surf, (0, 0))

    def _build_help(self, w: int, h: int) -> pygame.Surface:
        pad = 14
        lines = [
            "Visualized Music Player", "-----------------------",
            "H – Help (toggle)", "V / 1..4 – Switch view mode",
            "F – Toggle Fullscreen", "B – Toggle Backgrounds",
            "[ / ] – Prev / Next Background", "C – Dynamic Colors (toggle)",
            "Space – Pause / Resume", "N / P – Next / Previous Track",
            "S – Toggle Shuffle", "R – Repeat (OFF / ALL / ONE)",
            "← / → – Seek -5s / +5s", "↑ / ↓ / Wheel – Volume",
            "M – Mute / Unmute", "Esc / Q – Quit",
        ]
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        texts = [self.small_font.render(s, True, VIS.white) for s in lines]
        tw = max(t.get_width() for t in texts)
        th = sum(t.get_height() + 4 for t in texts)
        box = pygame.Surface((tw + pad * 2, th + pad * 2 + 6), pygame.SRCALPHA)
        box.fill((0, 0, 0, 180))
        pygame.draw.rect(box, (255, 255, 255, 60), box.get_rect(), width=2, border_radius=8)
        cy = pad + 3
        for t_s in texts:
            box.blit(t_s, (pad, cy))
            cy += t_s.get_height() + 4
        surf.blit(box, (20, 20))
        return surf

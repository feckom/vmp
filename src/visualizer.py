"""visualizer module of VMP (split from vmp.py)."""

from __future__ import annotations

import math
import numpy as np
import pygame
import pygame.gfxdraw as gfxdraw
import time
from typing import Dict, List, Optional, Tuple

from src.beat import BeatTracker
from src.config import VIS
from src.ferrofluid import FerrofluidSim
from src.gfx import build_glow_circle_surface, draw_progress_arc_aa, lerp_color
from src.library import Track
from src.palette import DEFAULT_PALETTE, ThemePalette


class Visualizer:
    """Ferrofluid liquid-metal centerpiece with rotating spectral beams, voice ring, glow, and beat ripples."""

    def __init__(self):
        self.n_bands = int(VIS.n_bands)
        self._rng = np.random.default_rng(1337)

        self._pos = np.zeros(2, dtype=np.float32)
        self._vel = np.zeros(2, dtype=np.float32)
        self._rot_phase = 0.0
        self._base_angles = np.linspace(0.0, 2.0 * np.pi, self.n_bands, endpoint=False).astype(np.float32)
        self._ema = np.zeros(self.n_bands, dtype=np.float32)
        self._bar_len_ema = np.zeros(self.n_bands, dtype=np.float32)
        self._bar_w_ema = np.zeros(self.n_bands, dtype=np.float32)
        self._beam_peaks = np.zeros(self.n_bands, dtype=np.float32)

        self.ferro = FerrofluidSim(grid_size=VIS.ferro_grid, n_blobs=VIS.ferro_droplets)
        self._ripples: List[Dict[str, float]] = []
        self._satellites: List[Dict[str, float]] = []
        self._sat_spawn_cd = 0.0
        self._sat_retire_cd = 0.0
        self._sat_speed_ema = 0.65
        self._sat_pulse_r = 0.0
        self._sat_target_ema = 0.0

        # Subtle procedural noise tile
        ns = 128
        noise = pygame.Surface((ns, ns), pygame.SRCALPHA)
        noise.fill((255, 255, 255, 255))
        rng_n = np.random.default_rng(2024)
        for _ in range(800):
            col = int(rng_n.integers(200, 245))
            gfxdraw.filled_circle(
                noise, int(rng_n.integers(0, ns)), int(rng_n.integers(0, ns)), int(rng_n.integers(1, 3)), (col, col, col, 255)
            )
        self._noise_small = noise
        self._noise_size: Optional[Tuple[int, int]] = None
        self._noise_surf: Optional[pygame.Surface] = None
        self._last_pos = -1.0
        self._pre_end_morph_fired = False

    def reset_for_track(self, keep_morph: bool = False) -> None:
        self.ferro.reset(keep_morph=keep_morph)
        self._ripples.clear()
        self._satellites.clear()
        self._sat_spawn_cd = 0.0
        self._sat_retire_cd = 0.0
        self._sat_speed_ema = 0.65
        self._sat_pulse_r = 0.0
        self._sat_target_ema = 0.0
        self._last_pos = -1.0
        self._pre_end_morph_fired = False

    @staticmethod
    def _track_theme_text(trk: Optional[Track]) -> str:
        if trk is None:
            return ""
        return f"{trk.title} {trk.artist} {trk.path.stem}"

    def set_track_context(self, cur_track: Optional[Track], next_track: Optional[Track] = None) -> None:
        self.ferro.set_track_themes(self._track_theme_text(cur_track), self._track_theme_text(next_track))

    def on_track_switched(
        self,
        manual: bool = False,
        cur_track: Optional[Track] = None,
        next_track: Optional[Track] = None,
    ) -> None:
        """Handle manual (N/P) or automatic track change with a smooth ~5s title-themed ferrofluid morph."""
        if cur_track is not None:
            self.set_track_context(cur_track, next_track)
        if manual:
            self.reset_for_track(keep_morph=True)
            self.ferro.start_transition_morph(duration=5.0, quiet=False, use_next_theme=False)
        elif self.ferro.morph_active:
            # Pre-end morph already started ~2.5s before track end: let it finish seamlessly into the next track!
            self.reset_for_track(keep_morph=True)
        else:
            self.reset_for_track(keep_morph=False)
            self.ferro.start_transition_morph(duration=5.0, quiet=False, use_next_theme=False)

    def draw(
        self,
        vis_surf: pygame.Surface,
        pos_s: float,
        dur_s: float,
        bands: np.ndarray,
        beat: BeatTracker,
        beat_triggered: bool,
        fps: float,
        palette: ThemePalette = DEFAULT_PALETTE,
        frame_dt: Optional[float] = None,
    ) -> pygame.Rect:
        """Draw the visualization; returns the bounding rect of everything drawn (callers clear/blit only that)."""
        w, h = vis_surf.get_size()
        cx, cy = w // 2, h // 2
        min_dim = min(w, h)
        radius = int(min_dim * VIS.ring_radius_frac)
        max_bar_out = int(min_dim * VIS.bar_max_len_frac)
        t = pygame.time.get_ticks() / 1000.0
        # Real frame time (smooth under FPS jitter); fall back to the averaged FPS. Capped at 1/24 s for stability.
        dt = min(1.0 / 24.0, frame_dt) if frame_dt and frame_dt > 0.0 else 1.0 / max(24.0, fps)

        # Backward seek within the same track: keep the ferrofluid's mood/morph state (track changes reset via on_track_switched)
        if pos_s < self._last_pos - 1.0:
            self._pre_end_morph_fired = False
        self._last_pos = pos_s

        # Trigger ~5s transition morph ~2.5s before track end so it bridges smoothly into the next track
        if dur_s > 12.0:
            rem_s = dur_s - pos_s
            if rem_s > 4.0:
                self._pre_end_morph_fired = False
            elif 0.15 < rem_s <= 2.55 and not self._pre_end_morph_fired and (not self.ferro.morph_active or self.ferro.morph_is_quiet):
                # Foreshadow the upcoming track's theme smoothly across the track boundary
                self.ferro.start_transition_morph(duration=5.0, quiet=False, use_next_theme=True)
                self._pre_end_morph_fired = True

        bass_env = beat.bass_env
        voice_env = beat.voice_env
        bpm = beat.bpm

        energy = float(np.clip((bpm - 60.0) / 120.0, 0.0, 1.0)) if bpm > 1.0 else 0.2
        energy_s = energy * energy * (3.0 - 2.0 * energy)
        k = 8.0 - 1.2 * energy_s
        c = 4.8 - 3.0 * energy_s
        bar_len_mul = 0.9 + 0.65 * energy_s
        bar_thick_mul = 1.1 + 0.85 * energy_s

        if beat_triggered:
            ang = float(self._rng.uniform(0.0, 2.0 * np.pi))
            imp = 0.055 * min_dim * (0.5 + 0.5 * bass_env)
            self._vel += np.array([math.cos(ang) * imp, math.sin(ang) * imp], dtype=np.float32)
            if len(self._ripples) < 16:
                self._ripples.append({"r": radius * 0.95, "a": 200.0, "w": 2, "dr": 14.0, "da": 8.0})
                self._ripples.append({"r": radius * 0.85, "a": 140.0, "w": 1, "dr": 18.0, "da": 10.0})

        acc = np.clip(-k * self._pos - c * self._vel, -1000.0, 1000.0)
        self._vel = np.clip(self._vel + acc * dt, -200.0, 200.0)
        lim = 0.08 * min_dim
        self._pos = np.clip(self._pos + self._vel * dt, -lim, lim)
        cx_off = cx + int(self._pos[0])
        cy_off = cy + int(self._pos[1])

        # --- Rotating spectral beams ---
        omega = (0.02 + 1.28 * energy_s) * (1.0 - 0.1 * (1.0 - beat.confidence)) if bpm > 1.0 else 0.0
        self._rot_phase = (self._rot_phase + omega * dt) % (2.0 * np.pi)
        cur_angles = (self._base_angles + self._rot_phase).astype(np.float32)
        cos_cur = np.cos(cur_angles)
        sin_cur = np.sin(cur_angles)
        r0 = radius + 6
        x0 = cx_off + r0 * cos_cur
        y0 = cy_off + r0 * sin_cur

        bands_c = np.clip(np.nan_to_num(bands, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        self._ema[:] = 0.75 * self._ema + 0.25 * bands_c
        bpm_pulse = 0.5 + 0.5 * math.sin(t * (0.7 + 0.012 * max(0.0, bpm)))
        vv = np.clip(self._ema * (0.85 + 0.30 * bpm_pulse) * (0.9 + 0.3 * bass_env), 0.0, 1.0)
        self._bar_len_ema[:] = 0.65 * self._bar_len_ema + 0.35 * (4.0 + vv * max_bar_out * 1.10 * bar_len_mul)
        self._bar_w_ema[:] = 0.55 * self._bar_w_ema + 0.45 * (1.0 + vv * VIS.bar_thickness * bar_thick_mul)
        np.maximum(self._beam_peaks * 0.98, vv, out=self._beam_peaks)

        l_arr = np.maximum(1.0, self._bar_len_ema)
        th_arr = np.clip(self._bar_w_ema, 1.0, VIS.bar_thickness * 2.1).astype(np.int32).tolist()
        pl_arr = np.maximum(1.0, (4.0 + self._beam_peaks * max_bar_out * 1.15 * bar_len_mul) * 1.05)

        x0_i, y0_i = x0.astype(np.int32).tolist(), y0.astype(np.int32).tolist()
        x1_i = (x0 + l_arr * cos_cur).astype(np.int32).tolist()
        y1_i = (y0 + l_arr * sin_cur).astype(np.int32).tolist()
        px1_i = (x0 + pl_arr * cos_cur).astype(np.int32).tolist()
        py1_i = (y0 + pl_arr * sin_cur).astype(np.int32).tolist()
        l_i, pl_i = l_arr.astype(np.int32).tolist(), pl_arr.astype(np.int32).tolist()

        bar_rgba = (*palette.bar_color, 255)
        peak_rgba = (*palette.accent_color, 255)
        # Bounding extent (px from the ring center) of everything drawn this frame
        ext = float(r0) + float(max(np.max(l_arr), np.max(pl_arr))) + VIS.bar_thickness * 2.1 + 4.0
        step = 2 if (VIS.low_cpu or fps < 30.0) else 1
        for i in range(0, self.n_bands, step):
            pygame.draw.line(vis_surf, bar_rgba, (x0_i[i], y0_i[i]), (x1_i[i], y1_i[i]), width=th_arr[i])
            if pl_i[i] > l_i[i] + 2:
                pygame.draw.line(vis_surf, peak_rgba, (x1_i[i], y1_i[i]), (px1_i[i], py1_i[i]), width=max(1, th_arr[i] // 2))

        # --- Backlight chamber glow halo (behind ferrofluid so dark liquid silhouettes crisply) ---
        glow_col = tuple(int(round(c / 255.0 * 15) * 17) for c in palette.bar_color)
        if not VIS.low_cpu:
            g_far = build_glow_circle_surface(int(radius * 1.08), 18, lerp_color(glow_col, (255, 255, 255), 0.25), 1)
            vis_surf.blit(g_far, g_far.get_rect(center=(cx_off, cy_off)))
        g_near = build_glow_circle_surface(int(radius * 0.96), 10, glow_col, 2)
        vis_surf.blit(g_near, g_near.get_rect(center=(cx_off, cy_off)))
        ext = max(ext, int(radius * 1.08) + 18 + 1 + 2 + 2)

        # --- Voice energy ring ---
        if voice_env > 0.01:
            vr = int(radius * 0.72 * (1.0 + 0.35 * voice_env))
            va = int(np.interp(voice_env, [0.0, 1.0], [VIS.voice_alpha_min, VIS.voice_alpha_max]))
            pygame.draw.circle(vis_surf, (*palette.voice_color, va), (cx_off, cy_off), vr, width=2)

        # --- Ferrofluid metaball liquid simulation & glossy render ---
        self.ferro.step(
            dt, t, bands_c, bass_env, voice_env, beat.flash, bpm, beat_triggered,
            beat.confidence, beat.has_bass_drums, beat.guitar_env,
            beat.bass_raw, beat.voice_raw, beat.guitar_raw,
            beat_eta=beat.next_beat_eta(time.monotonic()),
        )
        ferro_raw = self.ferro.render_surface(t, bass_env, voice_env, beat.flash, palette)
        box_px = max(64, int(radius * VIS.ferro_box_scale * self.ferro.render_span))
        ferro_scaled = pygame.transform.smoothscale(ferro_raw, (box_px, box_px))
        fx = cx_off + int(round(self.ferro.leap_offset[0] * radius))
        fy = cy_off + int(round(self.ferro.leap_offset[1] * radius))
        vis_surf.blit(ferro_scaled, ferro_scaled.get_rect(center=(fx, fy)))
        ext = max(ext, box_px / 2.0 + max(abs(fx - cx_off), abs(fy - cy_off)) + 2.0)

        # --- Subtle noise texture (same layer order as before: beams/glow/ferro only; limited to their region) ---
        if not VIS.low_cpu:
            if self._noise_size != (w, h) or self._noise_surf is None:
                self._noise_surf = pygame.transform.smoothscale(self._noise_small, (w, h))
                self._noise_size = (w, h)
            en = int(math.ceil(ext))
            n_rect = pygame.Rect(cx_off - en, cy_off - en, 2 * en + 1, 2 * en + 1).clip(vis_surf.get_rect())
            if n_rect.width > 0 and n_rect.height > 0:
                vis_surf.blit(self._noise_surf, n_rect.topleft, area=n_rect, special_flags=pygame.BLEND_RGBA_MULT)

        # --- Music-reactive orbiting satellites (voice-driven population, live speed, Kepler orbits & trails) ---
        guitar_env = beat.guitar_env
        max_sats = 12 if VIS.low_cpu else 20

        # Smooth target population driven by vocals + musical intensity/mood (0 when silent/instrumental)
        if voice_env > 0.24:
            v_act = float(np.clip((voice_env - 0.24) / 0.72, 0.0, 1.0))
            pop_boost = 0.58 + 0.28 * self.ferro.mood + 0.18 * max(guitar_env, bass_env)
            raw_target = float(np.clip((2.0 + (max_sats - 2.0) * (v_act ** 0.85)) * pop_boost, 0.0, float(max_sats)))
        else:
            raw_target = 0.0
        tgt_rate = 2.8 if raw_target > self._sat_target_ema else 0.95
        self._sat_target_ema += (raw_target - self._sat_target_ema) * min(1.0, dt * tgt_rate)
        target_count = int(round(self._sat_target_ema))

        # Live orbital speed multiplier (60..180 BPM smoothstep + vocal/guitar/mood energy + subtle beat impulse)
        tempo_mul = 0.42 + 1.38 * energy_s
        dyn_mul = 0.52 + 0.58 * voice_env + 0.34 * guitar_env + 0.28 * self.ferro.mood
        target_speed_mul = tempo_mul * dyn_mul
        spd_rate = 5.0 if target_speed_mul > self._sat_speed_ema else 2.2
        self._sat_speed_ema += (target_speed_mul - self._sat_speed_ema) * min(1.0, dt * spd_rate)
        if beat_triggered and beat.has_bass_drums:
            self._sat_speed_ema = min(3.6, self._sat_speed_ema + 0.26 * bass_env)
            self._sat_pulse_r = min(0.16, self._sat_pulse_r + 0.055 + 0.075 * bass_env)
        self._sat_pulse_r *= math.exp(-6.5 * dt)

        # Count non-retiring satellites and gracefully add or retire to match target_count
        active_sats = [s for s in self._satellites if not s["retiring"]]
        self._sat_spawn_cd = max(0.0, self._sat_spawn_cd - dt)
        self._sat_retire_cd = max(0.0, self._sat_retire_cd - dt)

        if voice_env > 0.28 and len(active_sats) < target_count and len(self._satellites) < max_sats + 4 and self._sat_spawn_cd <= 0.0:
            deficit = target_count - len(active_sats)
            n_spawn = 2 if (deficit >= 4 and voice_env > 0.62 and not VIS.low_cpu) else 1
            for _ in range(n_spawn):
                if len(active_sats) >= target_count or len(self._satellites) >= max_sats + 4:
                    break
                direction = 1.0 if self._rng.random() >= 0.5 else -1.0
                tgt_df = float(self._rng.uniform(1.16, 1.72))
                sat_new = {
                    "angle": float(self._rng.uniform(0.0, 2.0 * np.pi)),
                    "dist_frac": 1.02,  # emerges smoothly from the outer ring onto its orbit
                    "target_dist_frac": tgt_df,
                    "kepler": float(1.0 / (tgt_df ** 1.35)),  # inner orbits spin faster than outer
                    "base_size": float(self._rng.uniform(2.6, 5.8)),
                    "base_speed": float(self._rng.uniform(0.75, 1.55)),
                    "dir": direction,
                    "omega": 0.0,
                    "life": 0.0,
                    "age": 0.0,
                    "max_life": float(self._rng.uniform(8.5, 14.5)),
                    "retiring": 0.0,
                    "retire_in": 1.0 if self._rng.random() < 0.68 else 0.0,  # mostly pulled back by gravity
                }
                self._satellites.append(sat_new)
                active_sats.append(sat_new)
            cd_scale = 0.55 if deficit >= 4 else 1.0
            self._sat_spawn_cd = float(self._rng.uniform(0.16, 0.34) * (1.25 - 0.55 * voice_env) * cd_scale)

        # Cascade-retire oldest excess satellites when vocals fade out
        if len(active_sats) > target_count and self._sat_retire_cd <= 0.0:
            oldest = max(active_sats, key=lambda s: s["age"])
            oldest["retiring"] = 1.0
            excess = len(active_sats) - target_count
            self._sat_retire_cd = float(np.clip(0.32 / max(1, excess), 0.06, 0.28))

        alive_sats = []
        sat_r, sat_g, sat_b = palette.accent_color
        trail_r, trail_g, trail_b = lerp_color(palette.accent_color, palette.voice_color, 0.42)
        for sat in self._satellites:
            sat["age"] += dt
            if sat["age"] >= sat["max_life"]:
                sat["retiring"] = 1.0

            if sat["retiring"] > 0.5:
                fade_rate = 1.15 if voice_env < 0.22 else 0.78
                sat["life"] -= dt * fade_rate
                if sat["life"] <= 0.0:
                    continue
                if sat["retire_in"] > 0.5:
                    # Gently pulled back toward the core ring as it fades
                    sat["dist_frac"] += (0.94 - sat["dist_frac"]) * min(1.0, dt * 2.2)
                else:
                    # Drifts softly outward and dissolves
                    sat["dist_frac"] += dt * 0.28
            else:
                sat["life"] = min(1.0, sat["life"] + dt * 2.2)
                # Emerge smoothly from ring onto target orbit
                sat["dist_frac"] += (sat["target_dist_frac"] - sat["dist_frac"]) * min(1.0, dt * 3.8)

            retire_slow = (0.50 + 0.50 * sat["life"]) if sat["retiring"] > 0.5 else 1.0
            cur_omega = sat["base_speed"] * sat["kepler"] * self._sat_speed_ema * retire_slow * sat["dir"]
            sat["omega"] = cur_omega
            sat["angle"] = (sat["angle"] + cur_omega * dt) % (2.0 * math.pi)

            r_px = radius * (sat["dist_frac"] + self._sat_pulse_r * sat["life"])
            alpha = int(max(0.0, min(245.0, (150.0 + 95.0 * voice_env) * sat["life"])))
            if alpha > 4:
                sz_f = sat["base_size"] * (0.78 + 0.34 * voice_env) * (0.55 + 0.45 * sat["life"])
                sz = max(1, int(round(sz_f)))

                # Dynamic speed-proportional luminous trail along the orbital arc
                if not VIS.low_cpu:
                    trail_span = float(np.clip(abs(cur_omega) * 0.16, 0.025, 0.42))
                    sgn = 1.0 if cur_omega >= 0.0 else -1.0
                    for ti, (frac, a_mul, s_mul) in enumerate(((0.28, 0.46, 0.78), (0.56, 0.28, 0.60), (0.84, 0.16, 0.45), (1.0, 0.09, 0.32))):
                        t_ang = sat["angle"] - sgn * trail_span * frac
                        tx = int(cx_off + r_px * math.cos(t_ang))
                        ty = int(cy_off + r_px * math.sin(t_ang))
                        ta = int(alpha * a_mul)
                        ts = max(1, int(round(sz_f * s_mul)))
                        if ta > 5:
                            gfxdraw.filled_circle(vis_surf, tx, ty, ts, (trail_r, trail_g, trail_b, ta))

                sx = int(cx_off + r_px * math.cos(sat["angle"]))
                sy = int(cy_off + r_px * math.sin(sat["angle"]))
                gfxdraw.filled_circle(vis_surf, sx, sy, sz, (sat_r, sat_g, sat_b, alpha))
                if not VIS.low_cpu:
                    rim_a = int(min(255.0, alpha * (0.38 + 0.32 * voice_env)))
                    gfxdraw.aacircle(vis_surf, sx, sy, sz, (255, 255, 255, rim_a))
                ext = max(ext, r_px + sz + 3.0)
            alive_sats.append(sat)
        self._satellites = alive_sats

        # --- Progress arc & beat ripples ---
        pad = VIS.progress_width // 2 + 8
        arc_rect = pygame.Rect(cx_off - radius - pad, cy_off - radius - pad, 2 * (radius + pad), 2 * (radius + pad))
        draw_progress_arc_aa(vis_surf, arc_rect, -math.pi / 2.0, 0.0 if dur_s <= 0.0 else pos_s / dur_s, palette.alert_color, VIS.progress_width)
        ext = max(ext, radius + pad + VIS.progress_width + 2)

        max_r = max(w, h)
        rip_scale = dt * 60.0
        alive_rip = []
        for rr in self._ripples:
            rr["r"] += rr["dr"] * rip_scale
            rr["a"] = max(0.0, rr["a"] - rr["da"] * rip_scale)
            if rr["a"] <= 0.0 or rr["r"] > max_r:
                continue
            pygame.draw.circle(vis_surf, (*palette.alert_color, int(rr["a"])), (cx_off, cy_off), int(rr["r"]), width=int(rr["w"]))
            ext = max(ext, rr["r"] + rr["w"] + 2.0)
            alive_rip.append(rr)
        self._ripples = alive_rip

        e = int(math.ceil(ext))
        return pygame.Rect(cx_off - e, cy_off - e, 2 * e + 1, 2 * e + 1).clip(vis_surf.get_rect())

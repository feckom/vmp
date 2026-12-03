"""app module of VMP (split from vmp.py)."""

from __future__ import annotations

import argparse
import pygame
import sys
import time
from typing import List, Optional, Tuple

from src.audio import AudioEngine
from src.background import BackgroundManager
from src.beat import BeatTracker
from src.config import AUDIO, BG_DIR, MUSIC_DIR, SCAN_EXTS, UI, VIS
from src.library import Library
from src.logs import log, setup_logging
from src.paths import ICON_PATH, resolve_user_dir
from src.settings import load_settings, save_settings
from src.ui import UiRenderer
from src.visualizer import Visualizer


# ========== CLI & MAIN APPLICATION ==========
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Visual Music Player")
    ap.add_argument("--music-dir", default=MUSIC_DIR)
    ap.add_argument("--backgrounds", default=BG_DIR)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--shuffle", action="store_true", help="Enable randomized order after the first track")
    ap.add_argument("--repeat-all", action="store_true", help="Repeat the whole list")
    ap.add_argument("--no-fft", action="store_true")
    ap.add_argument("--viz-lowcpu", action="store_true", help="Lower FPS, points, and effects for low CPU usage")
    ap.add_argument("--ext", default=",".join(SCAN_EXTS))
    ap.add_argument("--ignore", default="")
    ap.add_argument("--no-tags", action="store_true")
    ap.add_argument("--cache-cap", type=int, default=4, help="Max decoded tracks kept in memory (current, next, previous)")
    return ap.parse_args(argv)

def _apply_lowcpu_settings() -> None:
    VIS.low_cpu = True
    VIS.fps_target = 30
    VIS.fft_every_n_frames = 2
    VIS.ferro_grid = 76
    VIS.ferro_droplets = 11
    VIS.n_bands = 32

def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    setup_logging(args.debug)
    if args.viz_lowcpu:
        _apply_lowcpu_settings()
        log.info("Low-CPU visualization mode enabled (30 FPS, 76px ferro grid, 32 bands).")

    base = resolve_user_dir(args.music_dir)
    if not base.exists():
        print(f"MUSIC_DIR not found: {base}")
        sys.exit(1)

    ext_tuple = tuple(e if e.startswith(".") else f".{e}" for e in args.ext.split(",") if e.strip())
    ignore_dirs = [d.strip() for d in args.ignore.split(",") if d.strip()]
    lib = Library(ext_tuple, ignore_dirs, args.no_tags)
    lib.scan(base)
    if not lib.tracks:
        print("No supported audio files found.")
        sys.exit(1)

    settings = load_settings()
    shuffle_init = True if args.shuffle else bool(settings["shuffle"])
    repeat_init = "all" if args.repeat_all else str(settings["repeat_mode"])

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    # Must precede pygame.init(), otherwise the mixer is already opened with defaults and these args are ignored
    pygame.mixer.pre_init(frequency=AUDIO.target_sr, size=-16, channels=2, buffer=1024)
    pygame.init()
    pygame.display.set_caption("VMP — Visualized Music Player")
    if ICON_PATH.exists():
        try:
            pygame.display.set_icon(pygame.image.load(str(ICON_PATH)))
        except Exception as e:
            log.debug("Icon load failed: %s", e)

    flags_win = pygame.RESIZABLE | pygame.DOUBLEBUF

    def set_mode_safe(size: Tuple[int, int], flags: int) -> pygame.Surface:
        for vsync in (1, 0):
            try:
                return pygame.display.set_mode(size, flags, vsync=vsync)
            except Exception:
                pass
        return pygame.display.set_mode(size, flags)

    screen = set_mode_safe((1280, 720), flags_win)
    if not pygame.mixer.get_init():
        pygame.mixer.init(frequency=AUDIO.target_sr, channels=2, size=-16, buffer=1024)

    vis_surf = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    bg = BackgroundManager(
        str(resolve_user_dir(args.backgrounds)) if args.backgrounds else "",
        enabled=bool(settings["bg_enabled"]),
        dynamic_colors=bool(settings["colors_from_background"]),
    )
    bg.choose(screen.get_size())
    bg.active_palette = bg.target_palette

    audio = AudioEngine(
        lib.tracks,
        shuffle=shuffle_init,
        repeat_mode=repeat_init,
        no_fft=args.no_fft,
        cache_cap=args.cache_cap,
        volume=float(settings["volume"]),  # type: ignore[arg-type]
        muted=bool(settings["muted"]),
        start_track=str(settings["last_track"]),
    )
    beat = BeatTracker()
    viz = Visualizer()
    ui = UiRenderer()
    ui.mode_idx = int(settings["view_mode"]) % len(ui.MODES)  # type: ignore[arg-type]
    audio.start()
    viz.set_track_context(audio.current_track, audio.peek_next_track())

    def persist_settings() -> None:
        save_settings(
            {
                "volume": round(audio.last_unmuted_volume if audio.muted else audio.volume, 3),
                "muted": audio.muted,
                "view_mode": ui.mode_idx,
                "shuffle": audio.shuffle,
                "repeat_mode": audio.repeat_mode,
                "bg_enabled": bg.enabled,
                "colors_from_background": bg.dynamic_colors,
                "last_track": audio.current_track.path.name,
            }
        )

    fullscreen = False
    prev_win_size = (1280, 720)
    toast_msg, toast_until, last_vol_t, last_nav_t = "", 0.0, 0.0, 0.0
    bg_switch_pending = False
    resize_pending, last_resize_t = False, 0.0
    settings_dirty, settings_save_at = False, 0.0

    def schedule_persist(delay: float = 0.5) -> None:
        """Debounced save of vmp.json (rapid key presses / track skips coalesce into one write)."""
        nonlocal settings_dirty, settings_save_at
        settings_dirty, settings_save_at = True, time.time() + delay

    def show_toast(msg: str) -> None:
        nonlocal toast_msg, toast_until
        toast_msg, toast_until = msg, time.time() + UI.toast_sec

    def toggle_fullscreen() -> None:
        nonlocal screen, fullscreen, prev_win_size, vis_surf, resize_pending
        if fullscreen:
            screen = set_mode_safe(prev_win_size, flags_win)
            fullscreen = False
        else:
            prev_win_size = screen.get_size()
            # Native SDL2 desktop fullscreen: automatically fits the current monitor at (0,0) without mode flicker
            try:
                screen = set_mode_safe((0, 0), pygame.FULLSCREEN | pygame.DOUBLEBUF)
            except Exception:
                try:
                    sizes = pygame.display.get_desktop_sizes()
                    dw, dh = sizes[0] if sizes else (1920, 1080)
                except Exception:
                    info = pygame.display.Info()
                    dw, dh = max(640, int(info.current_w)), max(480, int(info.current_h))
                screen = set_mode_safe((dw, dh), pygame.FULLSCREEN)
            fullscreen = True
        new_size = screen.get_size()
        vis_surf = pygame.Surface(new_size, pygame.SRCALPHA)
        bg.rescale(new_size)
        resize_pending = False
        # Drain stale VIDEORESIZE events generated by the mode switch itself
        pygame.event.clear(pygame.VIDEORESIZE)

    clock = pygame.time.Clock()
    frame_idx = 0
    last_frame_t = time.monotonic()
    vis_dirty: Optional[pygame.Rect] = None  # None -> clear the whole vis_surf
    running = True

    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
                break
            if ev.type == pygame.VIDEORESIZE:
                # Debounced: surfaces + background are rebuilt once the drag settles (see below)
                resize_pending, last_resize_t = True, time.time()
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                    break
                elif pygame.K_1 <= ev.key <= pygame.K_4:
                    ui.mode_idx = ev.key - pygame.K_1
                    schedule_persist()
                elif ev.key == pygame.K_v:
                    ui.mode_idx = (ui.mode_idx + 1) % len(ui.MODES)
                    schedule_persist()
                elif ev.key == pygame.K_h:
                    ui.help_visible = not ui.help_visible
                elif ev.key in (pygame.K_f, pygame.K_F11) or (ev.key == pygame.K_RETURN and (ev.mod & pygame.KMOD_ALT)):
                    toggle_fullscreen()
                elif ev.key == pygame.K_b:
                    bg.toggle(screen.get_size())
                    schedule_persist()
                elif ev.key == pygame.K_c:
                    dyn = bg.toggle_dynamic_colors()
                    show_toast(f"Background Colors {'ON' if dyn else 'OFF (Default)'}")
                    schedule_persist()
                elif ev.key == pygame.K_LEFTBRACKET:
                    bg.step(-1, screen.get_size())
                elif ev.key == pygame.K_RIGHTBRACKET:
                    bg.step(+1, screen.get_size())
                elif ev.key == pygame.K_SPACE:
                    if audio.toggle_pause():
                        beat.reset_envelope()
                elif ev.key in (pygame.K_n, pygame.K_p):
                    nowk = time.time()
                    if nowk - last_nav_t < UI.next_cooldown_sec:
                        continue
                    last_nav_t = nowk
                    msg = audio.step_track(+1 if ev.key == pygame.K_n else -1)
                    if msg:
                        show_toast(msg)
                    else:
                        viz.on_track_switched(manual=True, cur_track=audio.current_track, next_track=audio.peek_next_track())
                        bg_switch_pending = True
                        schedule_persist()
                elif ev.key == pygame.K_s:
                    show_toast(f"Shuffle {'ON' if audio.toggle_shuffle() else 'OFF'}")
                    viz.set_track_context(audio.current_track, audio.peek_next_track())
                    schedule_persist()
                elif ev.key == pygame.K_r:
                    show_toast(audio.cycle_repeat())
                    viz.set_track_context(audio.current_track, audio.peek_next_track())
                    schedule_persist()
                elif ev.key == pygame.K_RIGHT:
                    was_paused = audio.paused
                    audio.seek_relative(+5.0)
                    if was_paused:
                        beat.reset_envelope()
                elif ev.key == pygame.K_LEFT:
                    was_paused = audio.paused
                    audio.seek_relative(-5.0)
                    if was_paused:
                        beat.reset_envelope()
                elif ev.key == pygame.K_m:
                    audio.toggle_mute()
                    last_vol_t = time.time()
                    schedule_persist()
                elif ev.key == pygame.K_UP:
                    audio.set_volume(audio.volume + 0.05)
                    last_vol_t = time.time()
                    schedule_persist()
                elif ev.key == pygame.K_DOWN:
                    audio.set_volume(audio.volume - 0.05)
                    last_vol_t = time.time()
                    schedule_persist()
            elif ev.type == pygame.MOUSEWHEEL:
                audio.set_volume(audio.volume + ev.y * 0.03)
                last_vol_t = time.time()
                schedule_persist()

        if settings_dirty and time.time() >= settings_save_at:
            persist_settings()
            settings_dirty = False

        if resize_pending and (time.time() - last_resize_t) > 0.15:
            bg.rescale(screen.get_size())
            resize_pending = False

        cur_size = screen.get_size()
        if not resize_pending and vis_surf.get_size() != cur_size:
            vis_surf = pygame.Surface(cur_size, pygame.SRCALPHA)
            bg.rescale(cur_size)

        pos_now = audio.get_pos()
        dur_now = audio.current_track.duration_sec or 0.0
        if not audio.paused and dur_now > 0.0 and (dur_now - pos_now) < 30.0:
            audio.prefetch_next()

        if bg_switch_pending and pygame.mixer.music.get_busy():
            bg.choose(screen.get_size())
            bg_switch_pending = False

        if (frame_idx % max(1, VIS.fft_every_n_frames)) == 0:
            audio.request_fft(pos_now)

        bands, bass_e, voice_e, guitar_e = audio.read_fft()
        beat_hit = beat.update(time.monotonic(), bass_e, voice_e, audio.paused, guitar_e)
        now_frame = time.monotonic()
        frame_dt = max(1.0 / 240.0, min(0.1, now_frame - last_frame_t))
        last_frame_t = now_frame
        cur_fps = clock.get_fps() or float(VIS.fps_target)
        palette = bg.update_palette(min(1.0 / 24.0, frame_dt))

        bg.draw(screen, allow_rescale=not resize_pending)
        # Clear / composite only the region the visualizer actually touched (last frame's rect covers stale pixels)
        vis_surf.fill((0, 0, 0, 0), vis_dirty)
        vis_rect = viz.draw(vis_surf, pos_now, dur_now, bands, beat, beat_hit, cur_fps, palette, frame_dt=frame_dt)
        screen.blit(vis_surf, vis_rect.topleft, area=vis_rect)
        vis_dirty = vis_rect

        ui.draw(
            screen, audio, beat, viz, pos_now, dur_now, cur_fps,
            last_vol_t, toast_msg, toast_until,
            text_color=palette.accent_color,
            dynamic_colors=bg.dynamic_colors,
        )

        switched, end_msg = audio.check_track_ended(pos_now)
        if switched:
            viz.on_track_switched(manual=False, cur_track=audio.current_track, next_track=audio.peek_next_track())
            bg_switch_pending = True
            schedule_persist()
        elif end_msg:
            show_toast(end_msg)

        pygame.display.flip()
        frame_idx += 1
        clock.tick(VIS.fps_target)

    persist_settings()
    audio.shutdown()
    pygame.quit()

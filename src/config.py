"""config module of VMP (split from vmp.py)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


# ========== CONFIGURATION ==========
@dataclass
class AudioCfg:
    target_sr: int = 44100
    bass_low_hz: int = 28
    bass_high_hz: int = 105
    analysis_lag_sec: float = 0.030
    attack: float = 0.45
    rel_fast: float = 0.12
    rel_slow: float = 0.04
    beat_min_gap: float = 0.11
    voice_low_hz: int = 220
    voice_high_hz: int = 3800
    voice_attack: float = 0.60
    voice_rel_fast: float = 0.10
    voice_rel_slow: float = 0.05
    voice_peak_decay: float = 0.995
    guitar_low_hz: int = 900
    guitar_high_hz: int = 4600
    guitar_attack: float = 0.50
    guitar_rel_fast: float = 0.12
    guitar_rel_slow: float = 0.05
    guitar_peak_decay: float = 0.996

@dataclass
class VisualCfg:
    fps_target: int = 60
    fft_size: int = 2048
    bass_fft: int = 1024
    n_bands: int = 64
    fft_every_n_frames: int = 1

    progress_width: int = 12
    bar_thickness: int = 6
    bar_max_len_frac: float = 0.22
    ring_radius_frac: float = 0.18

    # Colorway: Neo-Amber on Charcoal
    bar_color: Tuple[int, int, int] = (212, 114, 22)
    white: Tuple[int, int, int] = (238, 238, 235)
    red: Tuple[int, int, int] = (255, 64, 48)
    yellow: Tuple[int, int, int] = (245, 208, 66)
    bg_color: Tuple[int, int, int] = (11, 15, 20)
    voice_base_color: Tuple[int, int, int] = (168, 170, 176)
    voice_alpha_min: int = 36
    voice_alpha_max: int = 210

    title_font_size: int = 24
    time_font_size: int = 18
    bottom_text_margin_px: int = 42
    bottom_text_margin_frac: float = 0.06

    ferro_grid: int = 112
    ferro_droplets: int = 16
    ferro_box_scale: float = 2.18

    low_cpu: bool = False

@dataclass
class UiCfg:
    next_cooldown_sec: float = 0.35
    volume_popup_sec: float = 0.9
    toast_sec: float = 1.4

AUDIO = AudioCfg()

VIS = VisualCfg()

UI = UiCfg()

MUSIC_DIR = "music"

BG_DIR = "backgrounds"

SCAN_EXTS = (".mp3", ".wav", ".flac", ".ogg", ".m4a")

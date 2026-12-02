"""beat module of VMP (split from vmp.py)."""

from __future__ import annotations

import math

import numpy as np
from collections import deque

from src.config import AUDIO, VIS


# ========== UNIFIED BEAT & BPM TRACKER ==========
class BeatTracker:
    """Single-stage bass/voice/guitar envelope follower, percussion-gated beat detector, and dt-based BPM estimator."""

    BASS_PEAK_FLOOR = 10.0
    VOICE_PEAK_FLOOR = 1.8
    GUITAR_PEAK_FLOOR = 6.0

    def __init__(self):
        self.bass_env = 0.0
        self.voice_env = 0.0
        self.guitar_env = 0.0
        self.bass_raw = 0.0
        self.voice_raw = 0.0
        self.guitar_raw = 0.0
        self.bass_ratio = 0.0
        self.has_bass_drums = False
        self.flash = 0.0
        self.bpm = 0.0
        self.confidence = 0.0
        self._bass_peak = self.BASS_PEAK_FLOOR
        self._voice_peak = self.VOICE_PEAK_FLOOR
        self._guitar_peak = self.GUITAR_PEAK_FLOOR
        self._hist_len = max(8, int(0.7 * VIS.fps_target))
        self._hist = np.zeros(self._hist_len, dtype=np.float32)
        self._hist_idx = 0
        self._hist_filled = 0
        self._ema = 0.0
        self._mad_ema = 0.0
        self._beat_times: deque[float] = deque(maxlen=12)
        self._last_beat_t = 0.0
        self._last_update_t = 0.0

    def reset_envelope(self) -> None:
        self.bass_env = 0.0
        self.voice_env = 0.0
        self.guitar_env = 0.0
        self.bass_raw = 0.0
        self.voice_raw = 0.0
        self.guitar_raw = 0.0
        self.bass_ratio = 0.0
        self.has_bass_drums = False
        self._bass_peak = self.BASS_PEAK_FLOOR
        self._voice_peak = self.VOICE_PEAK_FLOOR
        self._guitar_peak = self.GUITAR_PEAK_FLOOR
        self._hist.fill(0.0)
        self._hist_idx = 0
        self._hist_filled = 0
        self._ema = 0.0
        self._mad_ema = 0.0

    def update(self, t: float, bass_energy: float, voice_energy: float, paused: bool, guitar_energy: float = 0.0) -> bool:
        """Update envelopes and BPM. Returns True ONLY on real bass/drum beats (not spoken word/vocals)."""
        dt = 0.0 if self._last_update_t <= 0.0 else max(0.0, min(0.5, t - self._last_update_t))
        self._last_update_t = t
        if paused:
            return False

        self.bass_raw = float(bass_energy)
        self.voice_raw = float(voice_energy)
        self.guitar_raw = float(guitar_energy)

        # Floor prevents quiet spoken intros from auto-gaining tiny low-end leakage into bass_env=1.0
        self._bass_peak = max(self._bass_peak * 0.995, bass_energy, self.BASS_PEAK_FLOOR)
        bass_norm = bass_energy / (self._bass_peak + 1e-9)
        rate_b = AUDIO.attack if bass_norm > self.bass_env else (AUDIO.rel_slow if bass_norm < 0.1 else AUDIO.rel_fast)
        self.bass_env = float(np.clip(self.bass_env + rate_b * (bass_norm - self.bass_env), 0.0, 1.0))

        self._voice_peak = max(self._voice_peak * AUDIO.voice_peak_decay, voice_energy, self.VOICE_PEAK_FLOOR)
        voice_norm = voice_energy / (self._voice_peak + 1e-9)
        rate_v = (
            AUDIO.voice_attack
            if voice_norm > self.voice_env
            else (AUDIO.voice_rel_slow if voice_norm < 0.1 else AUDIO.voice_rel_fast)
        )
        self.voice_env = float(np.clip(self.voice_env + rate_v * (voice_norm - self.voice_env), 0.0, 1.0))

        self._guitar_peak = max(self._guitar_peak * AUDIO.guitar_peak_decay, guitar_energy, self.GUITAR_PEAK_FLOOR)
        guitar_norm = guitar_energy / (self._guitar_peak + 1e-9)
        rate_g = (
            AUDIO.guitar_attack
            if guitar_norm > self.guitar_env
            else (AUDIO.guitar_rel_slow if guitar_norm < 0.1 else AUDIO.guitar_rel_fast)
        )
        self.guitar_env = float(np.clip(self.guitar_env + rate_g * (guitar_norm - self.guitar_env), 0.0, 1.0))

        # True bass/drum presence vs vocal/speech-only passage (28-105 Hz vs 220-3800 Hz)
        raw_ratio = bass_energy / (bass_energy + voice_energy + 1e-6)
        self.bass_ratio = 0.70 * self.bass_ratio + 0.30 * raw_ratio
        self.has_bass_drums = (bass_energy >= 8.0) and (self.bass_ratio >= 0.48)

        self._hist[self._hist_idx] = self.bass_env
        self._hist_idx = (self._hist_idx + 1) % self._hist_len
        self._hist_filled = min(self._hist_filled + 1, self._hist_len)
        if self._hist_filled > 4:
            view = self._hist[: self._hist_filled]
            self._ema = 0.92 * self._ema + 0.08 * self.bass_env
            mad = float(np.median(np.abs(view - np.median(view))))
            self._mad_ema = 0.90 * self._mad_ema + 0.10 * mad
            thresh = self._ema + (1.5 if self._hist_filled < 30 else 1.2) * (self._mad_ema * 1.4826 + 1e-6)
        else:
            thresh = 0.8

        beat = False
        if self.has_bass_drums and self.bass_env > thresh and self.bass_env >= 0.18 and (t - self._last_beat_t) >= AUDIO.beat_min_gap:
            beat = True
            self.flash = 1.0
            self._last_beat_t = t
            self._beat_times.append(t)
            self._recompute_bpm()
        else:
            self.flash = max(0.0, self.flash * (0.85 ** max(0.25, dt * 60.0)))

        if self._last_beat_t > 0.0 and dt > 0.0 and (t - self._last_beat_t) > 2.5:
            rate = max(0.05, 1.0 - 0.4 * (1.0 - self.confidence * 0.5))
            self.bpm *= rate ** dt
            self.confidence *= 0.95 ** (dt * 10.0)
            if self.bpm < 1.0:
                self.bpm = 0.0
                self.confidence = 0.0

        return beat

    def next_beat_eta(self, t: float) -> float:
        """Predicted seconds until the next bass beat, from the stable tempo (inf when no reliable tempo)."""
        if self.bpm <= 1.0 or self._last_beat_t <= 0.0 or self.confidence < 0.3:
            return float("inf")
        since = t - self._last_beat_t
        if since > 2.5:
            return float("inf")
        period = 60.0 / self.bpm
        k = math.floor(since / period) + 1
        return self._last_beat_t + k * period - t

    def _recompute_bpm(self) -> None:
        if len(self._beat_times) < 3:
            return
        intervals = np.diff(np.asarray(self._beat_times, dtype=np.float32))
        valid = intervals[(intervals >= 60.0 / 220.0) & (intervals <= 60.0 / 55.0)]
        if len(valid) < 2:
            return
        if len(valid) >= 3:
            q75, q25 = np.percentile(valid, [75, 25])
            iqr = q75 - q25
            if iqr > 0:
                mask = (valid >= q25 - 1.5 * iqr) & (valid <= q75 + 1.5 * iqr)
                if np.any(mask):
                    valid = valid[mask]
        tail = valid[-4:]
        period = float(np.average(tail, weights=np.exp(np.linspace(0.0, 1.0, len(tail)))))
        bpm_inst = float(np.clip(60.0 / max(period, 1e-6), 55.0, 220.0))
        tail3 = valid[-3:]
        consistency = float(np.clip(1.0 - float(np.std(tail3)) / max(1e-6, float(np.mean(tail3))), 0.1, 1.0))
        alpha = 0.3 + 0.3 * consistency
        self.bpm = bpm_inst if self.bpm == 0.0 else (1.0 - alpha) * self.bpm + alpha * bpm_inst
        self.confidence = float(min(1.0, consistency * len(self._beat_times) / 8.0))

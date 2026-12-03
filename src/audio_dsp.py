"""audio_dsp module of VMP (split from vmp.py)."""

from __future__ import annotations

import miniaudio
import numpy as np
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.config import AUDIO
from src.logs import log


_hann_cache: Dict[int, np.ndarray] = {}

def load_track_samples(path: Path) -> Tuple[np.ndarray, int, float]:
    """Decode audio to mono int16 via native miniaudio (MP3/WAV/FLAC/OGG); optional ffmpeg fallback for M4A.

    Samples stay int16 (2 B/sample, no full-track float temp copy); fill_fft_window scales only the FFT window.
    """
    try:
        dec = miniaudio.decode_file(
            str(path),
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=AUDIO.target_sr,
        )
        raw = np.frombuffer(dec.samples, dtype=np.int16)
        if raw.size > 0:
            return raw, dec.sample_rate, raw.size / float(dec.sample_rate)
    except Exception as e:
        log.debug("miniaudio decode failed for %s: %s", path.name, e)

    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(path),
            "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(AUDIO.target_sr), "-",
        ]
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            out, _ = p.communicate(timeout=120)
            if p.returncode == 0 and out:
                raw = np.frombuffer(out, dtype=np.int16)
                return raw, AUDIO.target_sr, raw.size / float(AUDIO.target_sr)
        except Exception as e:
            log.debug("ffmpeg fallback decode failed for %s: %s", path.name, e)
    return np.zeros(0, dtype=np.int16), AUDIO.target_sr, 0.0

def _hann(size: int) -> np.ndarray:
    h = _hann_cache.get(size)
    if h is None:
        h = np.hanning(size).astype(np.float32)
        _hann_cache[size] = h
    return h

def fill_fft_window(
    samples: Optional[np.ndarray], sr: int, pos_sec: float, out_window: np.ndarray
) -> np.ndarray:
    """Slice one FFT window into a preallocated float32 buffer without copying the full track."""
    size = out_window.shape[0]
    if samples is None or samples.size == 0:
        out_window.fill(0.0)
        return out_window
    idx = int(pos_sec * sr)
    start = max(0, idx - size)
    end = min(samples.size, start + size)
    sl = end - start
    if sl >= size:
        out_window[:] = samples[end - size : end]
    elif sl > 0:
        out_window[:sl] = samples[start:end]
        out_window[sl:] = 0.0
    else:
        out_window.fill(0.0)
        return out_window
    if samples.dtype == np.int16:
        out_window *= 1.0 / 32768.0
    return out_window

def smooth_mask(freqs: np.ndarray, low: float, high: float, roll: float = 0.15) -> np.ndarray:
    m = np.zeros_like(freqs, dtype=np.float32)
    m[(freqs >= low) & (freqs <= high)] = 1.0
    r = max(1.0, roll * (high - low))
    left = (freqs >= low - r) & (freqs < low)
    right = (freqs > high) & (freqs <= high + r)
    if left.any():
        m[left] = 0.5 * (1.0 - np.cos(np.pi * (freqs[left] - (low - r)) / r))
    if right.any():
        m[right] = 0.5 * (1.0 - np.cos(np.pi * (1.0 - (freqs[right] - high) / r)))
    return m

class BandMapper:
    def __init__(self, n_time: int, sr: int, n_bands: int):
        self.n_bands = n_bands
        edges = np.geomspace(40.0, 16000.0, n_bands + 1)
        freqs = np.fft.rfftfreq(n_time, 1.0 / sr)
        idxs = []
        for i in range(n_bands):
            mask = np.where((freqs >= edges[i]) & (freqs < edges[i + 1]))[0]
            if mask.size == 0:
                mask = np.array([int(np.argmin(np.abs(freqs - 0.5 * (edges[i] + edges[i + 1]))))], dtype=np.intp)
            idxs.append(mask)
        self._cat_idx = np.concatenate(idxs) if idxs else np.array([], dtype=np.intp)
        lengths = np.array([len(ix) for ix in idxs], dtype=np.intp)
        self._reduce_starts = np.zeros(len(idxs), dtype=np.intp)
        if len(idxs) > 1:
            self._reduce_starts[1:] = np.cumsum(lengths[:-1])
        self._inv_counts = (1.0 / np.maximum(1, lengths)).astype(np.float32)
        self.band_weights = np.linspace(1.15, 0.85, n_bands).astype(np.float32)
        # Slowly decaying loudness reference: quiet passages/silence are no longer auto-gained to a full spectrum
        self._peak = 0.0
        self.peak_decay = 0.997  # per FFT call (~60/s -> half-life ~4 s)
        self.peak_floor_frac = 0.30

    def reset_peak(self) -> None:
        self._peak = 0.0

    def map(self, spectrum_abs: np.ndarray) -> np.ndarray:
        if self._cat_idx.size == 0:
            return np.zeros(self.n_bands, np.float32)
        vals = spectrum_abs[self._cat_idx].astype(np.float32, copy=False)
        band_rms = np.sqrt(np.add.reduceat(vals * vals, self._reduce_starts) * self._inv_counts)
        vmax = float(band_rms.max())
        self._peak = max(vmax, self._peak * self.peak_decay)
        norm = max(vmax, self.peak_floor_frac * self._peak)
        if norm > 0.0:
            band_rms *= 1.0 / norm
        return np.clip(band_rms * self.band_weights, 0.0, 1.0)

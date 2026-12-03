"""audio module of VMP (split from vmp.py)."""

from __future__ import annotations

import itertools
import math
import numpy as np
import os
import pygame
import queue
import random
import threading
import time
from pathlib import Path
from typing import List, Optional, Set, Tuple

from src.audio_dsp import BandMapper, _hann, fill_fft_window, load_track_samples, smooth_mask
from src.config import AUDIO, VIS
from src.library import AnalysisCache, Track, _norm_key
from src.logs import log


class AudioEngine:
    """Manages pygame.mixer.music playback, playlist order, background decoding, and FFT worker."""

    PRIO_NOW = 0
    PRIO_PREFETCH = 5

    def __init__(
        self,
        tracks: List[Track],
        shuffle: bool,
        repeat_mode: str,
        no_fft: bool,
        cache_cap: int,
        volume: float = 0.85,
        muted: bool = False,
        start_track: str = "",
    ):
        self.tracks = tracks
        self.shuffle = shuffle
        self.repeat_all = repeat_mode == "all"
        self.repeat_one = repeat_mode == "one"
        self.no_fft = no_fft

        n = len(tracks)
        start_id = 0
        if start_track:
            # Exact file-name match first; then a whole-path-component suffix match (never 'My song.mp3' for 'song.mp3')
            st_low = start_track.replace("\\", "/").lower()
            match = next((i for i, trk in enumerate(tracks) if trk.path.name.lower() == st_low), None)
            if match is None:
                match = next(
                    (i for i, trk in enumerate(tracks) if trk.path.as_posix().lower().endswith("/" + st_low.lstrip("/"))),
                    None,
                )
            if match is not None:
                start_id = match

        if shuffle and n > 1:
            tail = [i for i in range(n) if i != start_id]
            random.shuffle(tail)
            self.order = [start_id] + tail
            self.index = 0
        else:
            self.order = list(range(n))
            self.index = start_id
        self.end_of_queue = False
        self.play_failed = False
        self._fail_streak = 0
        self._nav_dir = 1

        self.last_unmuted_volume = float(np.clip(volume, 0.05, 1.0)) if volume > 0.0 else 0.85
        self.muted = bool(muted)
        self.volume = 0.0 if self.muted else float(np.clip(volume, 0.0, 1.0))
        self.paused = False

        self._play_start_mono = time.monotonic()
        self._paused_accum = 0.0
        self._pause_started: Optional[float] = None
        self._seek_offset = 0.0

        self._state_lock = threading.Lock()
        self._fft_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._fft_event = threading.Event()
        self._fft_req_pos = 0.0
        self._fft_bands = np.zeros(VIS.n_bands, np.float32)
        self._fft_bass = 0.0
        self._fft_voice = 0.0
        self._fft_guitar = 0.0

        self._an_cache = AnalysisCache(capacity=cache_cap)
        self._load_q: "queue.PriorityQueue[Tuple[int, int, Path]]" = queue.PriorityQueue()
        self._inflight_lock = threading.Lock()
        self._inflight: Set[str] = set()
        self._load_seq = itertools.count()

        self._band_mapper = BandMapper(VIS.fft_size, AUDIO.target_sr, VIS.n_bands)
        self._hann_full = _hann(VIS.fft_size)
        freqs_full = np.fft.rfftfreq(VIS.fft_size, 1.0 / AUDIO.target_sr)
        bass_m = smooth_mask(freqs_full, AUDIO.bass_low_hz, AUDIO.bass_high_hz, 0.15)
        voice_m = smooth_mask(freqs_full, AUDIO.voice_low_hz, AUDIO.voice_high_hz, 0.15)
        guitar_m = smooth_mask(freqs_full, AUDIO.guitar_low_hz, AUDIO.guitar_high_hz, 0.15)
        self._bass_idx = np.where(bass_m > 0.05)[0]
        self._bass_w = bass_m[self._bass_idx].astype(np.float32)
        self._voice_idx = np.where(voice_m > 0.05)[0]
        self._voice_w = voice_m[self._voice_idx].astype(np.float32)
        self._guitar_idx = np.where(guitar_m > 0.05)[0]
        self._guitar_w = guitar_m[self._guitar_idx].astype(np.float32)

        self._threads: List[threading.Thread] = []

    @property
    def current_track(self) -> Track:
        return self.tracks[self.order[self.index]]

    @property
    def repeat_mode(self) -> str:
        return "one" if self.repeat_one else ("all" if self.repeat_all else "off")

    def start(self) -> None:
        self.play_index(self.index)
        fft_t = threading.Thread(target=self._fft_worker, daemon=True)
        fft_t.start()
        self._threads.append(fft_t)
        for _ in range(max(2, min(4, (os.cpu_count() or 4) // 2))):
            lt = threading.Thread(target=self._loader_worker, daemon=True)
            lt.start()
            self._threads.append(lt)

    def shutdown(self) -> None:
        self._stop_event.set()
        self._fft_event.set()
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=0.5)

    def _enqueue_load(self, prio: int, path: Path) -> None:
        key = _norm_key(path)
        if self._an_cache.contains(key):
            return
        with self._inflight_lock:
            if key in self._inflight:
                return
            self._inflight.add(key)
        self._load_q.put((prio, next(self._load_seq), path))

    def _loader_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                _, _, path = self._load_q.get(timeout=0.2)
            except queue.Empty:
                continue
            key = _norm_key(path)
            try:
                if not self._stop_event.is_set() and not self._an_cache.contains(key):
                    samples, sr, dur = load_track_samples(path)
                    self._an_cache.put(key, samples, sr, dur)
                    with self._state_lock:
                        trk = self.current_track
                        if path == trk.path and trk.duration_sec <= 0.1 and dur > 0.1:
                            trk.duration_sec = float(dur)
            except Exception as e:
                log.debug("Loader error for %s: %s", path.name, e)
            finally:
                with self._inflight_lock:
                    self._inflight.discard(key)
                self._load_q.task_done()

    def _fft_worker(self) -> None:
        win_full = np.zeros(VIS.fft_size, dtype=np.float32)
        last_path: Optional[Path] = None
        while not self._stop_event.is_set():
            self._fft_event.wait(timeout=0.12)
            self._fft_event.clear()
            if self._stop_event.is_set():
                break
            with self._state_lock:
                if self.paused:
                    continue
                trk = self.current_track
            with self._fft_lock:
                pos = self._fft_req_pos

            try:
                if self.no_fft:
                    with self._fft_lock:
                        self._fft_bands.fill(0.0)
                        self._fft_bass = 0.0
                        self._fft_voice = 0.0
                        self._fft_guitar = 0.0
                    continue

                key = _norm_key(trk.path)
                cached = self._an_cache.get(key)
                if cached is None:
                    self._enqueue_load(self.PRIO_NOW, trk.path)
                    self._set_idle_fft()
                    continue

                samples, sr, dur = cached
                if trk.path != last_path:
                    self._band_mapper.reset_peak()
                    last_path = trk.path
                if dur > 0.1 and (trk.duration_sec <= 0.1 or abs(trk.duration_sec - dur) > 0.5):
                    with self._state_lock:
                        trk.duration_sec = float(dur)
                if samples.size == 0:
                    self._set_idle_fft()
                    continue

                pos_an = max(0.0, pos - AUDIO.analysis_lag_sec)
                fill_fft_window(samples, sr, pos_an, win_full)
                sp_full_abs = np.abs(np.fft.rfft(win_full * self._hann_full)).astype(np.float32, copy=False)
                bands = self._band_mapper.map(sp_full_abs)

                bb = sp_full_abs[self._bass_idx] * self._bass_w
                bass_energy = float(np.sqrt(np.mean(bb * bb))) if bb.size else 0.0

                vb = sp_full_abs[self._voice_idx] * self._voice_w
                voice_energy = float(np.sqrt(np.mean(vb * vb))) if vb.size else 0.0

                gb = sp_full_abs[self._guitar_idx] * self._guitar_w
                guitar_energy = float(np.sqrt(np.mean(gb * gb))) if gb.size else 0.0

                with self._fft_lock:
                    self._fft_bands[:] = bands
                    self._fft_bass = bass_energy
                    self._fft_voice = voice_energy
                    self._fft_guitar = guitar_energy
            except Exception as e:
                log.debug("FFT worker error: %s", e)
                self._set_idle_fft()

    def _set_idle_fft(self) -> None:
        base_v = 0.12 + 0.06 * math.sin(time.time() * 2.0)
        with self._fft_lock:
            self._fft_bands.fill(base_v)
            self._fft_bass = base_v
            self._fft_voice = base_v
            self._fft_guitar = base_v

    def request_fft(self, pos_sec: float) -> None:
        if not self.paused:
            with self._fft_lock:
                self._fft_req_pos = pos_sec
            self._fft_event.set()

    def read_fft(self) -> Tuple[np.ndarray, float, float, float]:
        with self._fft_lock:
            return self._fft_bands.copy(), float(self._fft_bass), float(self._fft_voice), float(self._fft_guitar)

    def _reset_clock(self, start_sec: float, seek_offset: float) -> None:
        self._play_start_mono = time.monotonic() - start_sec
        self._paused_accum = 0.0
        self._pause_started = None
        self._seek_offset = seek_offset

    def get_pos(self) -> float:
        if self.paused:
            ref = self._pause_started if self._pause_started is not None else time.monotonic()
            return max(0.0, ref - self._play_start_mono - self._paused_accum)
        pos_ms = pygame.mixer.music.get_pos()
        if pos_ms is not None and pos_ms >= 0:
            return max(0.0, self._seek_offset + pos_ms / 1000.0)
        return max(0.0, time.monotonic() - self._play_start_mono - self._paused_accum)

    def play_index(self, target_idx: int) -> None:
        with self._state_lock:
            self.index = target_idx % len(self.order)
            self.paused = False
            trk = self.current_track
        self.end_of_queue = False
        try:
            pygame.mixer.music.stop()
            pygame.mixer.music.load(str(trk.path))
            pygame.mixer.music.play()
            pygame.mixer.music.set_volume(self.volume)
            self.play_failed = False
        except Exception as e:
            # e.g. .m4a/AAC (unsupported by SDL_mixer) or a corrupted file -> skipped by check_track_ended()
            log.warning("Playback failed for %s: %s", trk.path.name, e)
            self.play_failed = True
        self._reset_clock(0.0, seek_offset=0.0)
        self._enqueue_load(self.PRIO_NOW, trk.path)
        self.prefetch_next()

    def prefetch_next(self) -> None:
        if (self.index + 1 < len(self.order)) or self.repeat_all:
            nxt = self.tracks[self.order[(self.index + 1) % len(self.order)]]
            self._enqueue_load(self.PRIO_PREFETCH, nxt.path)

    def seek_relative(self, delta_sec: float) -> None:
        trk = self.current_track
        cur = self.get_pos()
        dur = trk.duration_sec or max(0.0, cur + 1.0)
        new_pos = max(0.0, min(max(0.0, dur - 0.1), cur + delta_sec))
        with self._state_lock:
            self.paused = False
        try:
            pygame.mixer.music.play(start=new_pos)
            pygame.mixer.music.set_volume(self.volume)
            self._reset_clock(new_pos, seek_offset=new_pos)
        except Exception:
            try:
                pygame.mixer.music.play()
                pygame.mixer.music.set_pos(new_pos)
                pygame.mixer.music.set_volume(self.volume)
                self._reset_clock(new_pos, seek_offset=new_pos)
            except Exception as e:
                log.debug("Seek unsupported for %s: %s", trk.path.name, e)
                pygame.mixer.music.play()
                pygame.mixer.music.set_volume(self.volume)
                self._reset_clock(0.0, seek_offset=0.0)

    def toggle_pause(self) -> bool:
        if self.paused:
            pygame.mixer.music.unpause()
            with self._state_lock:
                self.paused = False
            if self._pause_started is not None:
                self._paused_accum += time.monotonic() - self._pause_started
                self._pause_started = None
            pos_ms = pygame.mixer.music.get_pos()
            if pos_ms is not None and pos_ms >= 0:
                self._reset_clock(self._seek_offset + pos_ms / 1000.0, seek_offset=self._seek_offset)
        else:
            pygame.mixer.music.pause()
            with self._state_lock:
                self.paused = True
            self._pause_started = time.monotonic()
        return self.paused

    def set_volume(self, new_vol: float) -> None:
        self.volume = float(np.clip(new_vol, 0.0, 1.0))
        self.muted = self.volume <= 0.0
        pygame.mixer.music.set_volume(self.volume)

    def toggle_mute(self) -> None:
        if self.muted:
            self.set_volume(self.last_unmuted_volume)
        else:
            self.last_unmuted_volume = self.volume
            self.set_volume(0.0)

    def toggle_shuffle(self) -> bool:
        self.shuffle = not self.shuffle
        cur_id = self.order[self.index]
        if self.shuffle:
            remaining = [i for i in range(len(self.tracks)) if i != cur_id]
            random.shuffle(remaining)
            new_order, new_index = [cur_id] + remaining, 0
        else:
            new_order, new_index = list(range(len(self.tracks))), cur_id
        # Swap order+index atomically so worker threads never see a mismatched pair
        with self._state_lock:
            self.order, self.index = new_order, new_index
        return self.shuffle

    def cycle_repeat(self) -> str:
        if not self.repeat_all and not self.repeat_one:
            self.repeat_all, self.repeat_one = True, False
            return "Repeat ALL"
        if self.repeat_all and not self.repeat_one:
            self.repeat_all, self.repeat_one = False, True
            return "Repeat ONE"
        self.repeat_all, self.repeat_one = False, False
        return "Repeat OFF"

    def step_track(self, direction: int) -> Optional[str]:
        """Step +1 (next) or -1 (prev). Returns toast message if end of queue is hit."""
        self._nav_dir = -1 if direction < 0 else 1
        self._fail_streak = 0
        if self.end_of_queue:
            self.play_index(len(self.order) - 1 if direction < 0 else 0)
            return None
        if direction > 0:
            if (self.index + 1 < len(self.order)) or self.repeat_all:
                self.play_index((self.index + 1) % len(self.order))
                return None
            self.end_of_queue = True
            pygame.mixer.music.stop()
            return "End of queue"
        self.play_index((self.index - 1) % len(self.order))
        return None

    def peek_next_track(self) -> Optional[Track]:
        """Return the upcoming track according to current shuffle/repeat settings, or None at end of queue."""
        if not self.order:
            return None
        if self.repeat_one:
            return self.current_track
        if (self.index + 1) < len(self.order):
            return self.tracks[self.order[self.index + 1]]
        if self.repeat_all:
            return self.tracks[self.order[0]]
        return None

    def check_track_ended(self, pos_now: float) -> Tuple[bool, Optional[str]]:
        """Returns (switched_track, toast_msg)."""
        if self.paused or self.end_of_queue:
            return False, None
        if self.play_failed or (self.current_track.duration_sec <= 0.0 and pos_now > 1.5 and not pygame.mixer.music.get_busy()):
            return self._skip_unplayable()
        dur = self.current_track.duration_sec
        if dur <= 0.0:
            return False, None
        if pos_now < (dur - 0.05) or pygame.mixer.music.get_busy():
            return False, None
        self._nav_dir = 1
        self._fail_streak = 0
        if self.repeat_one:
            self.play_index(self.index)
            return True, None
        if (self.index + 1) < len(self.order):
            self.play_index(self.index + 1)
            return True, None
        if self.repeat_all:
            self.play_index(0)
            return True, None
        self.end_of_queue = True
        pygame.mixer.music.stop()
        return False, "End of queue"

    def _skip_unplayable(self) -> Tuple[bool, Optional[str]]:
        """Skip a track that cannot be played (unsupported format / corrupted / zero length) in the last nav direction."""
        name = self.current_track.path.name
        self.play_failed = False
        self._fail_streak += 1
        n = len(self.order)
        if self._fail_streak >= n:
            self.end_of_queue = True
            pygame.mixer.music.stop()
            return False, "No playable tracks"
        if self._nav_dir < 0:
            nxt = (self.index - 1) % n
        elif (self.index + 1) < n or self.repeat_all or self.repeat_one:
            nxt = (self.index + 1) % n
        else:
            self.end_of_queue = True
            pygame.mixer.music.stop()
            return False, f"Skipped: {name}"
        log.info("Skipping unplayable track: %s", name)
        self.play_index(nxt)
        return True, None

"""ferrofluid module of VMP (split from vmp.py)."""

from __future__ import annotations

import math
import numpy as np
import pygame
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from src.config import VIS
from src.palette import ThemePalette


class FerrofluidSim:
    """Metaball ferrofluid simulation with bass-driven liquid shaping, rare fission, Rosensweig spikes, and track-transition morphs."""

    SHAPES = ("dipole", "trefoil", "quad", "star5", "flower6", "heart", "crown")
    TRANSITION_SHAPES = (
        # Expressive faces & smileys (9)
        "smiley",
        "happy_face",
        "wink_face",
        "love_face",
        "cool_face",
        "angry_face",
        "sad_face",
        "surprised_face",
        "sleepy_face",
        # Personal characters & creatures (12)
        "flubber",
        "robot",
        "alien",
        "monster_cute",
        "monster_angry",
        "skull",
        "devil",
        "ghost",
        "cat",
        "owl",
        "cyclops",
        "octopus",
        # Pure emotion (1)
        "heart",
    )

    # Universal multilingual (EN/SK/CZ ASCII-normalized) theme keywords for any music library
    TITLE_SHAPE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
        "heart": (
            "love", "heart", "kiss", "romance", "romantic", "darling", "honey", "sweetheart",
            "passion", "stay", "forgive", "forever", "soul", "belong", "laska", "lask",
            "srdce", "srdc", "bozk", "polibek", "milovat", "miluju", "lubim",
        ),
        "love_face": (
            "love", "crush", "kiss", "baby", "darling", "sweetheart", "adore", "desire",
            "romantic", "lovely", "falling", "zamilov", "miluju", "lubim", "bozk", "laska",
        ),
        "smiley": (
            "smile", "happy", "joy", "good", "nice", "sunny", "bright", "day", "morning",
            "friend", "friends", "life", "alive", "free", "usmev", "radost", "stast", "slnk", "slunc",
        ),
        "happy_face": (
            "laugh", "party", "celebrate", "dance", "fun", "cheer", "euphoria", "paradise",
            "glory", "victory", "wonderful", "smiech", "smich", "zabava", "tanec", "vesel", "skvel",
        ),
        "wink_face": (
            "flirt", "tease", "wink", "playful", "cheeky", "game", "trick", "secret", "sexy",
            "naughty", "kiss", "honey", "sugar", "hrav", "tajom", "tajem", "siba",
        ),
        "cool_face": (
            "cool", "boss", "king", "queen", "superstar", "star", "gold", "swagger", "style",
            "neon", "city", "street", "drive", "fast", "turbo", "supreme", "power", "rock",
            "bass", "beat", "club", "dj", "remix", "hiphop", "rap", "kral", "frajer", "styl",
        ),
        "angry_face": (
            "angry", "mad", "fury", "rage", "hate", "fight", "war", "rebel", "scream",
            "shout", "broken", "betray", "liar", "fuck", "shit", "enemy", "hnev", "vztek",
            "zlob", "nenavist", "boj", "vojna", "valka",
        ),
        "sad_face": (
            "sad", "cry", "tears", "tear", "alone", "lonely", "miss", "sorry", "goodbye",
            "farewell", "down", "hurt", "pain", "heartbreak", "blue", "rain", "cold", "winter",
            "smut", "plac", "slza", "slzy", "samota", "bolest", "dazd", "dest", "chybas", "chybis",
        ),
        "surprised_face": (
            "wow", "shock", "surprise", "wonder", "magic", "crazy", "wild", "insane", "mind",
            "boom", "bang", "thunder", "lightning", "flash", "prekvap", "sok", "kuzlo", "kouzlo", "blaz",
        ),
        "sleepy_face": (
            "sleep", "dream", "dreams", "lullaby", "calm", "quiet", "peace", "chill", "slow",
            "soft", "rest", "tired", "moon", "evening", "sunset", "cloudy", "spanok", "spanek",
            "sen", "sny", "klid", "pokoj", "ticho", "vecer", "mesiac", "mesic",
        ),
        "flubber": (
            "flubber", "slime", "liquid", "bounce", "groove", "funk", "disco", "jump", "shake",
            "vibe", "ready", "tomorrow", "music", "song", "melody", "rytmus", "hudba", "skok",
        ),
        "robot": (
            "robot", "android", "cyborg", "cyber", "machine", "mech", "chrome", "steel", "iron",
            "metal", "electric", "electronic", "tech", "digital", "synth", "matrix", "glitch",
            "system", "chip", "techno", "dnb", "dubstep", "stroj", "zelezo", "ocel", "elektro", "kyber",
        ),
        "alien": (
            "alien", "ufo", "space", "cosmos", "cosmic", "galaxy", "nebula", "planet", "mars",
            "astro", "scifi", "future", "hallucination", "psychedelic", "warp", "star", "orbit",
            "vesmir", "galaxie", "planeta", "mimozemstan", "hviezd", "hvezd",
        ),
        "monster_cute": (
            "cute", "sweet", "candy", "fairy", "rainbow", "circus", "tender", "gentle", "delicate",
            "angel", "butterfly", "mily", "nezny", "sladk", "rozpravka", "pohadka", "anjel", "andel",
        ),
        "monster_angry": (
            "beast", "monster", "psycho", "madness", "chaos", "destruction", "destroy", "crush",
            "roar", "savage", "brutal", "aggressive", "nightmare", "terror", "horror",
            "bestie", "netvor", "priser", "zurivost", "chaos", "nocni",
        ),
        "skull": (
            "skull", "death", "dead", "die", "dying", "kill", "killer", "murder", "grave",
            "bone", "bones", "skeleton", "weapon", "blood", "doom", "reaper", "zombie",
            "smrt", "lebka", "kosti", "krev", "krv", "hrob", "zbran",
        ),
        "devil": (
            "devil", "demon", "hell", "satan", "lucifer", "evil", "sin", "wicked", "inferno",
            "flame", "fire", "burn", "curse", "religion", "cert", "diabol", "dabel", "peklo",
            "ohen", "hriech", "hrich", "nabozenstvi", "nabozenstvo", "plamen",
        ),
        "ghost": (
            "ghost", "spirit", "phantom", "shadow", "shade", "mist", "fog", "haze", "fade",
            "hollow", "echo", "whisper", "haunt", "memory", "away", "past", "never",
            "duch", "tien", "stin", "mlha", "hmla", "prizrak", "spomienk", "vzpomink",
        ),
        "cat": (
            "cat", "kitty", "kitten", "meow", "purr", "feline", "tiger", "lion", "panther",
            "leopard", "puma", "lynx", "dog", "wolf", "animal", "wild", "macka", "kocka",
            "kocour", "kocur", "tygr", "lev", "panter", "pes", "vlk",
        ),
        "owl": (
            "owl", "night", "midnight", "nocturne", "insomnia", "insomniak", "dusk", "twilight",
            "raven", "crow", "eagle", "hawk", "bird", "sky", "fly", "wings",
            "sova", "noc", "nocn", "polnoc", "pulnoc", "havran", "vrana", "vtak", "ptak",
        ),
        "cyclops": (
            "eye", "eyes", "vision", "gaze", "watch", "stare", "blind", "sight", "mirror",
            "look", "iris", "cyclops", "illusion", "oko", "oci", "pohlad", "pohled", "zrak", "zrkadlo", "zrcadlo",
        ),
        "octopus": (
            "ocean", "sea", "deep", "underwater", "kraken", "octopus", "wave", "tide", "abyss",
            "water", "river", "lake", "drown", "swim", "heavy", "earth",
            "more", "voda", "vlna", "rieka", "reka", "hlubina", "hlbina", "chobotnica",
        ),
    }

    MOOD_SHAPE_PREFS: Dict[str, Tuple[str, ...]] = {
        "sleepy": ("sleepy_face", "sad_face", "ghost", "owl", "heart", "monster_cute", "love_face"),
        "curious": ("flubber", "cat", "alien", "octopus", "robot", "cyclops", "surprised_face", "wink_face"),
        "playful": ("smiley", "happy_face", "wink_face", "cool_face", "flubber", "love_face", "monster_cute", "heart"),
        "wild": ("angry_face", "monster_angry", "skull", "devil", "cool_face", "robot", "surprised_face"),
    }

    def __init__(self, grid_size: int = 112, n_blobs: int = 16, seed: int = 1337):
        self.grid = max(48, int(grid_size))
        self.n_blobs = max(8, int(n_blobs))
        self._rng = np.random.default_rng(seed)

        # Normalized [-1, 1] grid coordinates
        lin = np.linspace(-1.0, 1.0, self.grid, dtype=np.float32)
        self._gx, self._gy = np.meshgrid(lin, lin)
        self._ga = np.arctan2(self._gy, self._gx).astype(np.float32)
        self._field = np.zeros((self.grid, self.grid), dtype=np.float32)
        self._gx_grad = np.zeros((self.grid, self.grid), dtype=np.float32)
        self._gy_grad = np.zeros((self.grid, self.grid), dtype=np.float32)
        self._rgba = np.zeros((self.grid, self.grid, 4), dtype=np.uint8)

        # Precomputed directional lights (key studio specular + secondary rim light)
        l1 = np.array([-0.52, -0.64, 0.56], dtype=np.float32)
        l1 /= np.linalg.norm(l1)
        h1 = l1 + np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self._h1 = h1 / np.linalg.norm(h1)
        self._l1 = l1
        l2 = np.array([0.66, 0.54, 0.52], dtype=np.float32)
        self._l2 = l2 / np.linalg.norm(l2)

        # Blob hierarchy: 0=core, 1..5=peninsula lobes, 6..10=connected bridge necks, 11..N-1=rare fission droplets
        self._n_lobes = min(5, max(2, (self.n_blobs - 2) // 3))
        self._n_bridges = self._n_lobes
        self._drop_start = 1 + self._n_lobes + self._n_bridges
        self._base_r = np.zeros(self.n_blobs, dtype=np.float32)
        self._base_r[0] = 0.215
        for i in range(1, 1 + self._n_lobes):
            self._base_r[i] = float(self._rng.uniform(0.100, 0.124))
        for i in range(1 + self._n_lobes, self._drop_start):
            self._base_r[i] = float(self._rng.uniform(0.098, 0.112))
        for i in range(self._drop_start, self.n_blobs):
            self._base_r[i] = float(self._rng.uniform(0.064, 0.086))

        self._pos = np.zeros((self.n_blobs, 2), dtype=np.float32)
        self._vel = np.zeros((self.n_blobs, 2), dtype=np.float32)
        self._excite = np.zeros(self.n_blobs, dtype=np.float32)
        self._peninsula = np.zeros(self._n_lobes, dtype=np.float32)
        self._peninsula_bend = np.zeros(self._n_lobes, dtype=np.float32)
        self._home_ang = np.linspace(0.0, 2.0 * np.pi, self.n_blobs, endpoint=False).astype(np.float32)
        self._orbit_dir = np.where(np.arange(self.n_blobs) % 2 == 0, 1.0, -1.0).astype(np.float32)
        self._band_map = np.linspace(2, max(3, VIS.n_bands - 6), self.n_blobs).astype(np.int32)

        self._spike_phase = 0.0
        self._spike_power = 0.0
        self._swirl_phase = 0.0
        self._prev_bands: Optional[np.ndarray] = None
        self._prev_bass = 0.0
        self._energy_slow = 0.0
        self._bass_slow = 25.0
        self._voice_slow = 8.0
        self._guitar_slow = 5.0
        self._vocal_hold = 0.0
        self._guitar_hold = 0.0
        self._peninsula_cd = 0.0
        self._fission_cd = 2.0
        self._last_split_src = ""

        # Bass-driven liquid sculpting + elastic squash-and-stretch dancing state
        self._shape_cur = "star5"
        self._shape_prev = "trefoil"
        self._shape_blend = 1.0
        self._shape_amp = 0.0
        self._shape_angle = 0.0
        self._shape_beats = 0
        self._shape_next_beats = 5
        self._shape_timer = 0.0

        self._stretch = 0.0
        self._stretch_vel = 0.0
        self._stretch_ang = 0.0
        self._stretch_dir = 1.0
        self._dance_phase = 0.0
        self._bass_streak = 0
        self._last_strong_beat_t = -10.0

        # Biological rhythm: mood, exertion fatigue, asymmetric breath, curious pseudopod
        self.mood = 0.20
        self.mood_label = "sleepy"
        self._fatigue = 0.0
        self._breath_phase = 0.0
        self._breath_val = 0.5
        self._pseudo_idx = -1
        self._pseudo_t = 0.0
        self._pseudo_dur = 2.0
        self._pseudo_ang = 0.0
        self._pseudo_reach = 0.0
        self._pseudo_cd = 1.8

        # Track-transition & quiet-moment smooth morphing (sphere <-> character / geometric shape <-> sphere)
        self._morph_bag: List[str] = []
        self._morph_active = False
        self._morph_is_quiet = False
        self._morph_name = ""
        self._morph_t = 0.0
        self._morph_dur = 5.0
        self._morph_gather = 0.0
        self._morph_u = 0.0
        self._morph_blink = 0.0
        self._morph_sway = 0.0
        self._quiet_time = 0.0
        self._quiet_morph_cd = 5.0
        self._track_shapes: List[str] = []
        self._next_track_shapes: List[str] = []

        # Surprise-bass breakout (leap/lunge OUTSIDE the ring) - disabled: Flubber stays inside the ring
        self.BREAKOUT_ENABLED = False
        self._antic = 0.0  # beat anticipation wind-up (0..1)
        self._low_bass_calm_t = 0.0
        self._breakout_cd = 3.5
        self._breakout_mode = ""  # "", "leap", or "lunge"
        self._breakout_t = 0.0
        self._breakout_dur = 1.4
        self._breakout_ang = 0.0
        self._breakout_dist = 0.0
        self._breakout_lobe = 1
        self._lunge_u = 0.0
        self.leap_offset: Tuple[float, float] = (0.0, 0.0)
        self.render_span = 1.0

        self.detached_count = 0
        self.status_label = "sleepy | calm"
        self.reset()

    @property
    def morph_active(self) -> bool:
        return self._morph_active

    @property
    def morph_is_quiet(self) -> bool:
        return self._morph_active and self._morph_is_quiet

    @classmethod
    def resolve_title_shapes(cls, text: str) -> List[str]:
        """Universally map any track title/artist (EN/SK/CZ) to ranked matching 3D shapes."""
        if not text:
            return []
        norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
        tokens = re.findall(r"[a-z0-9]+", norm)
        if not tokens:
            return []
        token_set = set(tokens)
        scored: List[Tuple[int, str]] = []
        for shape, kws in cls.TITLE_SHAPE_KEYWORDS.items():
            score = 0
            for kw in kws:
                if kw in token_set:
                    score += 3 if len(kw) >= 6 else 2
                elif len(kw) >= 4 and any(tok.startswith(kw) for tok in tokens):
                    score += 1
            if score > 0:
                scored.append((score, shape))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [sh for _, sh in scored[:5]]

    def set_track_themes(self, current_text: str, next_text: str = "") -> None:
        self._track_shapes = self.resolve_title_shapes(current_text)
        self._next_track_shapes = self.resolve_title_shapes(next_text)

    TRACK_CHANGE_SHAPES = ("octopus", "robot")

    def _pick_morph_shape(self, quiet: bool = False, use_next_theme: bool = False) -> str:
        # Track change (N/P, auto-advance, pre-end bridge): only octopus / robot, chosen at random
        if not quiet:
            return str(self._rng.choice(self.TRACK_CHANGE_SHAPES))
        pool: List[str] = self._next_track_shapes if (use_next_theme and self._next_track_shapes) else self._track_shapes
        if pool:
            use_theme_prob = 0.70 if quiet else 0.88
            if float(self._rng.random()) < use_theme_prob:
                cands = [s for s in pool if s != self._morph_name] or pool
                # Strongly favor top-ranked match on track switch, rotate more freely on quiet moments
                if (not quiet) and len(cands) > 1 and float(self._rng.random()) < 0.65:
                    return cands[0]
                return str(self._rng.choice(cands))
        else:
            # Universal mood-aware fallback when the title has no thematic keyword match
            mood_pool = list(self.MOOD_SHAPE_PREFS.get(self.mood_label, ()))
            if mood_pool and float(self._rng.random()) < 0.60:
                cands = [s for s in mood_pool if s != self._morph_name] or mood_pool
                return str(self._rng.choice(cands))

        # Full 27-shape bag shuffle for maximum variety without immediate repeats
        if not self._morph_bag:
            bag = list(self.TRANSITION_SHAPES)
            self._rng.shuffle(bag)
            if len(bag) > 1 and bag[-1] == self._morph_name:
                bag[0], bag[-1] = bag[-1], bag[0]
            self._morph_bag = bag
        return self._morph_bag.pop()

    def start_transition_morph(
        self,
        duration: float = 5.0,
        shape: Optional[str] = None,
        quiet: bool = False,
        use_next_theme: bool = False,
    ) -> str:
        """Start (or seamlessly retarget) a smooth liquid morph: sphere -> shape/character -> sphere."""
        if shape and shape in self.TRANSITION_SHAPES:
            chosen = shape
        else:
            chosen = self._pick_morph_shape(quiet=quiet, use_next_theme=use_next_theme)

        was_active = self._morph_active
        self._morph_name = chosen
        self._morph_dur = max(2.2, float(duration))
        self._morph_active = True
        self._morph_is_quiet = bool(quiet)
        if was_active and self._morph_gather > 0.65:
            # Already gathered into a sphere/shape -> retarget smoothly from sphere phase
            self._morph_t = 0.13 * self._morph_dur
        else:
            self._morph_t = 0.0
        self._pseudo_idx = -1
        self._excite *= 0.25
        self._peninsula *= 0.25
        self._bass_streak = 0
        self._quiet_time = 0.0
        if not quiet:
            self._quiet_morph_cd = max(self._quiet_morph_cd, self._morph_dur + 3.5)
        return chosen

    def reset(self, keep_morph: bool = False) -> None:
        self._pos.fill(0.0)
        self._vel.fill(0.0)
        self._excite.fill(0.0)
        self._peninsula.fill(0.0)
        self._peninsula_bend.fill(0.0)
        for i in range(1, self.n_blobs):
            r0 = 0.06 if i <= self._n_lobes else 0.03
            self._pos[i, 0] = math.cos(float(self._home_ang[i])) * r0
            self._pos[i, 1] = math.sin(float(self._home_ang[i])) * r0
        self._spike_power = 0.0
        self._prev_bands = None
        self._prev_bass = 0.0
        self._energy_slow = 0.0
        self._bass_slow = 25.0
        self._voice_slow = 8.0
        self._guitar_slow = 5.0
        self._vocal_hold = 0.0
        self._guitar_hold = 0.0
        self._peninsula_cd = 0.0
        self._fission_cd = 2.0
        self._last_split_src = ""
        self._shape_cur = str(self._rng.choice(self.SHAPES))
        self._shape_prev = self._shape_cur
        self._shape_blend = 1.0
        self._shape_amp = 0.0
        self._shape_angle = 0.0
        self._shape_beats = 0
        self._shape_next_beats = int(self._rng.integers(4, 8))
        self._shape_timer = 0.0
        self._stretch = 0.0
        self._stretch_vel = 0.0
        self._stretch_ang = 0.0
        self._stretch_dir = 1.0
        self._dance_phase = 0.0
        self._bass_streak = 0
        self._last_strong_beat_t = -10.0
        self.mood = 0.20
        self.mood_label = "sleepy"
        self._fatigue = 0.0
        self._breath_phase = 0.0
        self._breath_val = 0.5
        self._pseudo_idx = -1
        self._pseudo_t = 0.0
        self._pseudo_cd = float(self._rng.uniform(1.2, 2.6))
        self._quiet_time = 0.0
        self._quiet_morph_cd = 5.0
        self._low_bass_calm_t = 0.0
        self._breakout_cd = 3.5
        self._breakout_mode = ""
        self._breakout_t = 0.0
        self._breakout_dur = 1.4
        self._breakout_ang = 0.0
        self._breakout_dist = 0.0
        self._breakout_lobe = 1
        self._lunge_u = 0.0
        self.leap_offset = (0.0, 0.0)
        self.render_span = 1.0
        if not keep_morph:
            self._morph_active = False
            self._morph_is_quiet = False
            self._morph_t = 0.0
            self._morph_gather = 0.0
            self._morph_u = 0.0
            self._morph_blink = 0.0
            self._morph_sway = 0.0
        self.detached_count = 0
        if self._morph_active:
            prefix = "quiet" if self._morph_is_quiet else "transition"
            self.status_label = f"{self.mood_label} | {prefix}:{self._morph_name}"
        else:
            self.status_label = "sleepy | calm"

    @staticmethod
    def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
        h = np.maximum(k - np.abs(a - b), 0.0) * (1.0 / max(1e-5, k))
        return np.minimum(a, b) - h * h * k * 0.25

    @staticmethod
    def _sd_ellipse(x: np.ndarray, y: np.ndarray, rx: float, ry: float) -> np.ndarray:
        k0 = np.hypot(x / rx, y / ry)
        k1 = np.hypot(x / (rx * rx), y / (ry * ry)) + 1e-6
        return k0 * (k0 - 1.0) / k1

    @staticmethod
    def _sd_box(x: np.ndarray, y: np.ndarray, bx: float, by: float, r: float = 0.0) -> np.ndarray:
        qx = np.abs(x) - bx
        qy = np.abs(y) - by
        return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r

    @staticmethod
    def _sd_segment(x: np.ndarray, y: np.ndarray, ax: float, ay: float, bx: float, by: float, r: float = 0.0) -> np.ndarray:
        pax = x - ax
        pay = y - ay
        bax = bx - ax
        bay = by - ay
        h = np.clip((pax * bax + pay * bay) / max(1e-6, bax * bax + bay * bay), 0.0, 1.0)
        return np.hypot(pax - bax * h, pay - bay * h) - r

    @staticmethod
    def _sd_eq_tri(x: np.ndarray, y: np.ndarray, r: float) -> np.ndarray:
        # Pointing upward (-y in screen coordinates)
        k = 1.7320508
        px = np.abs(x) - r
        py = (-y) + r / k
        cond = (px + k * py) > 0.0
        px2 = np.where(cond, (px - k * py) * 0.5, px)
        py2 = np.where(cond, (-k * px - py) * 0.5, py)
        px2 = px2 - np.clip(px2, -2.0 * r, 0.0)
        return -np.hypot(px2, py2) * np.sign(py2)

    @staticmethod
    def _sd_hex(x: np.ndarray, y: np.ndarray, r: float) -> np.ndarray:
        kx, ky, kz = -0.8660254, 0.5, 0.57735027
        px = np.abs(x)
        py = np.abs(y)
        dot = 2.0 * np.minimum(kx * px + ky * py, 0.0)
        px = px - dot * kx
        py = py - dot * ky
        px = px - np.clip(px, -kz * r, kz * r)
        py = py - r
        return np.hypot(px, py) * np.sign(py)

    @staticmethod
    def _sd_heart_at(x: np.ndarray, y: np.ndarray, cx: float, cy: float, scale: float = 1.0) -> np.ndarray:
        lx = (x - cx) / max(1e-4, scale)
        ly = (y - cy) / max(1e-4, scale)
        px = np.abs(lx) * 1.05
        py = (0.48 - ly) * 1.00
        cond = (px + py) > 1.0
        d1 = np.hypot(px - 0.25, py - 0.75) - 0.3535534
        tc = 0.5 * np.maximum(px + py, 0.0)
        d2 = np.minimum(np.hypot(px, py - 1.0), np.hypot(px - tc, py - tc)) * np.sign(px - py)
        return (np.where(cond, d1, d2) / 1.04) * scale

    @classmethod
    def _eval_transition_sdf(cls, name: str, x: np.ndarray, y: np.ndarray, blink: float) -> np.ndarray:
        """Evaluate vectorized 2D signed distance field (<0 inside, 0 boundary) for a track-transition shape."""
        smin = cls._smin
        if name == "flubber":
            # Compact liquid Flubber blob (no arms/tuft) kept fully inside the ring radius, with blinking eyes
            d = cls._sd_ellipse(x, y, 0.40, 0.37)
            ry_e = max(0.008, 0.072 * (1.0 - 0.90 * blink))
            eyes = np.minimum(cls._sd_ellipse(x + 0.13, y - 0.04, 0.068, ry_e), cls._sd_ellipse(x - 0.13, y - 0.04, 0.068, ry_e))
            return np.maximum(d, -2.8 * eyes)

        if name == "cat":
            # Cat silhouette with pointed ears and blinking eyes
            head = cls._sd_ellipse(x, y - 0.08, 0.47, 0.39)
            ear_l = cls._sd_eq_tri(x + 0.27, y + 0.34, 0.175) - 0.03
            ear_r = cls._sd_eq_tri(x - 0.27, y + 0.34, 0.175) - 0.03
            d = smin(head, np.minimum(ear_l, ear_r), 0.08)
            ry_e = max(0.008, 0.074 * (1.0 - 0.90 * blink))
            eyes = np.minimum(cls._sd_ellipse(x + 0.165, y - 0.04, 0.068, ry_e), cls._sd_ellipse(x - 0.165, y - 0.04, 0.068, ry_e))
            return np.maximum(d, -2.8 * eyes)

        if name == "ghost":
            # Friendly wavy ghost with blinking eyes
            top = np.hypot(x, y + 0.14) - 0.39
            wave = 0.075 * np.cos(x * 13.5)
            skirt = cls._sd_box(x, y - (0.14 + wave * 0.5), 0.39, 0.28 + wave * 0.5, 0.04)
            d = smin(top, skirt, 0.08)
            ry_e = max(0.008, 0.076 * (1.0 - 0.90 * blink))
            eyes = np.minimum(cls._sd_ellipse(x + 0.14, y + 0.11, 0.068, ry_e), cls._sd_ellipse(x - 0.14, y + 0.11, 0.068, ry_e))
            return np.maximum(d, -2.8 * eyes)

        if name == "skull":
            # Stylized cyberpunk skull with eye sockets and nose cavity
            cranium = cls._sd_ellipse(x, y + 0.13, 0.46, 0.38)
            jaw = cls._sd_box(x, y - 0.28, 0.24, 0.17, 0.07)
            d = smin(cranium, jaw, 0.09)
            eye_l = np.hypot(x + 0.17, y + 0.05) - 0.098
            eye_r = np.hypot(x - 0.17, y + 0.05) - 0.098
            nose = cls._sd_eq_tri(x, y - 0.16, 0.065) - 0.01
            cavities = np.minimum(np.minimum(eye_l, eye_r), nose)
            return np.maximum(d, -2.6 * cavities)

        if name == "monster_cute":
            # Gentle/sweet monster with rounded stubby horns, big soft blinking eyes & tiny smile
            body = cls._sd_ellipse(x, y - 0.08, 0.46, 0.40)
            horn_l = cls._sd_segment(x, y, -0.22, -0.34, -0.34, -0.52, 0.085)
            horn_r = cls._sd_segment(x, y, 0.22, -0.34, 0.34, -0.52, 0.085)
            ear_l = np.hypot(x + 0.46, y - 0.02) - 0.12
            ear_r = np.hypot(x - 0.46, y - 0.02) - 0.12
            d = smin(smin(body, np.minimum(horn_l, horn_r), 0.09), np.minimum(ear_l, ear_r), 0.09)
            ry_e = max(0.008, 0.092 * (1.0 - 0.90 * blink))
            eyes = np.minimum(cls._sd_ellipse(x + 0.165, y + 0.05, 0.080, ry_e), cls._sd_ellipse(x - 0.165, y + 0.05, 0.080, ry_e))
            # Soft smiling mouth arc below eyes
            smile_arc = np.abs(np.hypot(x, y - 0.08) - 0.15) - 0.024
            smile = np.maximum(smile_arc, 0.15 - y)
            return np.maximum(d, -2.8 * np.minimum(eyes, smile))

        if name == "monster_angry":
            # Fierce monster with sharp curved horns, slanted angry eyes (\ /) and jagged grimace
            head = cls._sd_ellipse(x, y - 0.07, 0.47, 0.37)
            jaw = cls._sd_box(x, y - 0.24, 0.36, 0.16, 0.08)
            h_l = cls._sd_segment(x, y, -0.28, -0.26, -0.52, -0.54, 0.085)
            h_r = cls._sd_segment(x, y, 0.28, -0.26, 0.52, -0.54, 0.085)
            d = smin(smin(head, jaw, 0.09), np.minimum(h_l, h_r), 0.07)
            # Slanted furrowed eyes (\ /)
            ca, sa = 0.883, 0.469  # ~28 deg
            el_x = (x + 0.18) * ca + (y + 0.04) * sa
            el_y = -(x + 0.18) * sa + (y + 0.04) * ca
            er_x = (x - 0.18) * ca - (y + 0.04) * sa
            er_y = (x - 0.18) * sa + (y + 0.04) * ca
            ry_e = max(0.010, 0.052 * (1.0 - 0.80 * blink))
            eyes = np.minimum(cls._sd_ellipse(el_x, el_y, 0.118, ry_e), cls._sd_ellipse(er_x, er_y, 0.118, ry_e))
            # Fierce jagged mouth cavity
            jagged = 0.028 * np.cos(x * 38.0)
            mouth = cls._sd_box(x, y - 0.23 - jagged * 0.4, 0.22, 0.065 + jagged * 0.5, 0.015)
            return np.maximum(d, -2.8 * np.minimum(eyes, mouth))

        if name == "alien":
            # Classic teardrop grey alien head with large tilted almond eyes
            top = cls._sd_ellipse(x, y + 0.16, 0.43, 0.35)
            chin = cls._sd_ellipse(x, y - 0.25, 0.19, 0.24)
            d = smin(top, chin, 0.19)
            ca, sa = 0.839, 0.545  # ~33 deg inward tilt
            el_x = (x + 0.18) * ca + (y + 0.02) * sa
            el_y = -(x + 0.18) * sa + (y + 0.02) * ca
            er_x = (x - 0.18) * ca - (y + 0.02) * sa
            er_y = (x - 0.18) * sa + (y + 0.02) * ca
            ry_e = max(0.010, 0.072 * (1.0 - 0.86 * blink))
            eyes = np.minimum(cls._sd_ellipse(el_x, el_y, 0.145, ry_e), cls._sd_ellipse(er_x, er_y, 0.145, ry_e))
            return np.maximum(d, -2.7 * eyes)

        if name == "cyclops":
            # Playful one-eyed monster with twin antennae and one giant blinking eye
            body = cls._sd_ellipse(x, y - 0.08, 0.44, 0.42)
            ant_l = cls._sd_segment(x, y, -0.15, -0.34, -0.26, -0.54, 0.048)
            ant_r = cls._sd_segment(x, y, 0.15, -0.34, 0.26, -0.54, 0.048)
            tip_l = np.hypot(x + 0.27, y + 0.55) - 0.075
            tip_r = np.hypot(x - 0.27, y + 0.55) - 0.075
            d = smin(body, np.minimum(np.minimum(ant_l, ant_r), np.minimum(tip_l, tip_r)), 0.08)
            ry_e = max(0.012, 0.155 * (1.0 - 0.90 * blink))
            eye = cls._sd_ellipse(x, y + 0.03, 0.165, ry_e)
            return np.maximum(d, -2.6 * eye)

        if name == "devil":
            # Impish devil head with curved horns, pointed chin and fierce eyes
            head = cls._sd_ellipse(x, y + 0.02, 0.41, 0.36)
            chin = cls._sd_eq_tri(x, -(y - 0.30), 0.18) - 0.03
            h_l1 = cls._sd_segment(x, y, -0.24, -0.26, -0.44, -0.46, 0.078)
            h_l2 = cls._sd_segment(x, y, -0.44, -0.46, -0.36, -0.60, 0.058)
            h_r1 = cls._sd_segment(x, y, 0.24, -0.26, 0.44, -0.46, 0.078)
            h_r2 = cls._sd_segment(x, y, 0.44, -0.46, 0.36, -0.60, 0.058)
            horns = smin(np.minimum(h_l1, h_l2), np.minimum(h_r1, h_r2), 0.04)
            d = smin(smin(head, chin, 0.10), horns, 0.07)
            ca, sa = 0.906, 0.423
            el_x = (x + 0.15) * ca + (y + 0.02) * sa
            el_y = -(x + 0.15) * sa + (y + 0.02) * ca
            er_x = (x - 0.15) * ca - (y + 0.02) * sa
            er_y = (x - 0.15) * sa + (y + 0.02) * ca
            ry_e = max(0.009, 0.056 * (1.0 - 0.85 * blink))
            eyes = np.minimum(cls._sd_ellipse(el_x, el_y, 0.105, ry_e), cls._sd_ellipse(er_x, er_y, 0.105, ry_e))
            return np.maximum(d, -2.8 * eyes)

        if name == "owl":
            # Cute owl with ear tufts, big round blinking eyes & central beak
            body = cls._sd_ellipse(x, y - 0.06, 0.44, 0.44)
            tuft_l = cls._sd_eq_tri(x + 0.28, y + 0.36, 0.16) - 0.025
            tuft_r = cls._sd_eq_tri(x - 0.28, y + 0.36, 0.16) - 0.025
            d = smin(body, np.minimum(tuft_l, tuft_r), 0.07)
            ry_e = max(0.010, 0.105 * (1.0 - 0.90 * blink))
            eyes = np.minimum(cls._sd_ellipse(x + 0.175, y + 0.08, 0.105, ry_e), cls._sd_ellipse(x - 0.175, y + 0.08, 0.105, ry_e))
            beak = cls._sd_eq_tri(x, -(y - 0.15), 0.078) - 0.01
            return np.maximum(d, -2.7 * np.minimum(eyes, beak))

        if name == "octopus":
            # Playful mini octopus with dome head, blinking eyes & 4 curling tentacles
            head = cls._sd_ellipse(x, y + 0.18, 0.38, 0.32)
            t1 = cls._sd_segment(x, y, -0.24, 0.06, -0.46, 0.46, 0.088)
            t2 = cls._sd_segment(x, y, -0.09, 0.10, -0.17, 0.52, 0.088)
            t3 = cls._sd_segment(x, y, 0.09, 0.10, 0.17, 0.52, 0.088)
            t4 = cls._sd_segment(x, y, 0.24, 0.06, 0.46, 0.46, 0.088)
            d = smin(head, np.minimum(np.minimum(t1, t2), np.minimum(t3, t4)), 0.09)
            ry_e = max(0.008, 0.068 * (1.0 - 0.90 * blink))
            eyes = np.minimum(cls._sd_ellipse(x + 0.135, y + 0.18, 0.066, ry_e), cls._sd_ellipse(x - 0.135, y + 0.18, 0.066, ry_e))
            return np.maximum(d, -2.8 * eyes)

        if name == "robot":
            # Retro square-headed robot with antenna, side ears, blinking visor eyes & mouth slot
            head = cls._sd_box(x, y - 0.06, 0.38, 0.32, 0.08)
            ear_l = cls._sd_box(x + 0.46, y - 0.06, 0.05, 0.13, 0.03)
            ear_r = cls._sd_box(x - 0.46, y - 0.06, 0.05, 0.13, 0.03)
            stem = cls._sd_segment(x, y, 0.0, -0.32, 0.0, -0.50, 0.036)
            bulb = np.hypot(x, y + 0.53) - 0.072
            d = smin(smin(head, np.minimum(ear_l, ear_r), 0.04), smin(stem, bulb, 0.04), 0.04)
            ry_e = max(0.010, 0.068 * (1.0 - 0.88 * blink))
            eyes = np.minimum(cls._sd_box(x + 0.155, y + 0.01, 0.072, ry_e, 0.018), cls._sd_box(x - 0.155, y + 0.01, 0.072, ry_e, 0.018))
            mouth = cls._sd_box(x, y - 0.21, 0.17, 0.035, 0.012)
            return np.maximum(d, -2.8 * np.minimum(eyes, mouth))

        if name == "heart":
            # Exact smooth 3D heart SDF (point downward, twin lobes upward)
            return cls._sd_heart_at(x, y, 0.0, 0.0, 1.0) - 0.015

        if name == "smiley":
            # Classic warm happy smiley face with blinking eyes and smooth curved smile
            face = np.hypot(x, y) - 0.51
            ry_e = max(0.008, 0.080 * (1.0 - 0.90 * blink))
            eyes = np.minimum(cls._sd_ellipse(x + 0.18, y + 0.14, 0.070, ry_e), cls._sd_ellipse(x - 0.18, y + 0.14, 0.070, ry_e))
            m1 = cls._sd_segment(x, y, -0.24, 0.11, -0.10, 0.24, 0.036)
            m2 = cls._sd_segment(x, y, -0.10, 0.24, 0.10, 0.24, 0.036)
            m3 = cls._sd_segment(x, y, 0.10, 0.24, 0.24, 0.11, 0.036)
            mouth = np.minimum(m1, np.minimum(m2, m3))
            return np.maximum(face, -2.8 * np.minimum(eyes, mouth))

        if name == "happy_face":
            # Joyful beaming face (^ D ^) with happy squinting arc eyes & wide open laugh
            face = np.hypot(x, y) - 0.51
            el = np.minimum(cls._sd_segment(x, y, -0.27, -0.10, -0.18, -0.20, 0.032), cls._sd_segment(x, y, -0.18, -0.20, -0.09, -0.10, 0.032))
            er = np.minimum(cls._sd_segment(x, y, 0.09, -0.10, 0.18, -0.20, 0.032), cls._sd_segment(x, y, 0.18, -0.20, 0.27, -0.10, 0.032))
            eyes = np.minimum(el, er)
            # Wide open D-shaped laughing mouth
            mouth = np.maximum(np.hypot(x, y - 0.06) - 0.245, 0.085 - y)
            return np.maximum(face, -2.8 * np.minimum(eyes, mouth))

        if name == "wink_face":
            # Playful winking face (; )) with one open eye, one happy wink arc & cheeky smile
            face = np.hypot(x, y) - 0.51
            ry_e = max(0.008, 0.080 * (1.0 - 0.85 * blink))
            eye_l = cls._sd_ellipse(x + 0.185, y + 0.13, 0.072, ry_e)
            eye_r = np.minimum(cls._sd_segment(x, y, 0.09, -0.12, 0.19, -0.19, 0.032), cls._sd_segment(x, y, 0.19, -0.19, 0.28, -0.11, 0.032))
            m1 = cls._sd_segment(x, y, -0.21, 0.14, -0.04, 0.24, 0.035)
            m2 = cls._sd_segment(x, y, -0.04, 0.24, 0.14, 0.20, 0.035)
            m3 = cls._sd_segment(x, y, 0.14, 0.20, 0.26, 0.08, 0.035)
            mouth = np.minimum(m1, np.minimum(m2, m3))
            return np.maximum(face, -2.8 * np.minimum(np.minimum(eye_l, eye_r), mouth))

        if name == "love_face":
            # Adoring heart-eyes face with sweet smile
            face = np.hypot(x, y) - 0.51
            scl_e = max(0.18, 0.27 * (1.0 - 0.18 * blink))
            hl = cls._sd_heart_at(x, y, -0.195, -0.11, scl_e)
            hr = cls._sd_heart_at(x, y, 0.195, -0.11, scl_e)
            m1 = cls._sd_segment(x, y, -0.19, 0.16, 0.0, 0.25, 0.034)
            m2 = cls._sd_segment(x, y, 0.0, 0.25, 0.19, 0.16, 0.034)
            return np.maximum(face, -2.8 * np.minimum(np.minimum(hl, hr), np.minimum(m1, m2)))

        if name == "cool_face":
            # Confident cool face wearing chunky sunglasses & asymmetric smirk
            face = np.hypot(x, y) - 0.51
            g_l = cls._sd_box(x + 0.19, y + 0.10, 0.135, 0.088, 0.032)
            g_r = cls._sd_box(x - 0.19, y + 0.10, 0.135, 0.088, 0.032)
            bridge = cls._sd_box(x, y + 0.13, 0.08, 0.028, 0.01)
            glasses = np.minimum(bridge, np.minimum(g_l, g_r))
            m1 = cls._sd_segment(x, y, -0.16, 0.20, 0.04, 0.22, 0.034)
            m2 = cls._sd_segment(x, y, 0.04, 0.22, 0.22, 0.12, 0.034)
            return np.maximum(face, -2.8 * np.minimum(glasses, np.minimum(m1, m2)))

        if name == "angry_face":
            # Expressive angry face with fierce furrowed eyes (\ /) & tense frown
            face = np.hypot(x, y) - 0.51
            ca, sa = 0.875, 0.485  # ~29 deg angry slant
            el_x = (x + 0.18) * ca + (y + 0.11) * sa
            el_y = -(x + 0.18) * sa + (y + 0.11) * ca
            er_x = (x - 0.18) * ca - (y + 0.11) * sa
            er_y = (x - 0.18) * sa + (y + 0.11) * ca
            ry_e = max(0.010, 0.056 * (1.0 - 0.80 * blink))
            eyes = np.minimum(cls._sd_ellipse(el_x, el_y, 0.118, ry_e), cls._sd_ellipse(er_x, er_y, 0.118, ry_e))
            m1 = cls._sd_segment(x, y, -0.22, 0.24, -0.08, 0.14, 0.036)
            m2 = cls._sd_segment(x, y, -0.08, 0.14, 0.08, 0.14, 0.036)
            m3 = cls._sd_segment(x, y, 0.08, 0.14, 0.22, 0.24, 0.036)
            frown = np.minimum(m1, np.minimum(m2, m3))
            return np.maximum(face, -2.8 * np.minimum(eyes, frown))

        if name == "sad_face":
            # Melancholic tender sad face with drooping eyes (/ \) & downward frown
            face = np.hypot(x, y) - 0.51
            ca, sa = 0.927, -0.375  # ~-22 deg sad droop
            el_x = (x + 0.185) * ca + (y + 0.11) * sa
            el_y = -(x + 0.185) * sa + (y + 0.11) * ca
            er_x = (x - 0.185) * ca - (y + 0.11) * sa
            er_y = (x - 0.185) * sa + (y + 0.11) * ca
            ry_e = max(0.010, 0.068 * (1.0 - 0.85 * blink))
            eyes = np.minimum(cls._sd_ellipse(el_x, el_y, 0.095, ry_e), cls._sd_ellipse(er_x, er_y, 0.095, ry_e))
            m1 = cls._sd_segment(x, y, -0.20, 0.26, -0.07, 0.17, 0.033)
            m2 = cls._sd_segment(x, y, -0.07, 0.17, 0.07, 0.17, 0.033)
            m3 = cls._sd_segment(x, y, 0.07, 0.17, 0.20, 0.26, 0.033)
            frown = np.minimum(m1, np.minimum(m2, m3))
            return np.maximum(face, -2.8 * np.minimum(eyes, frown))

        if name == "surprised_face":
            # Wide-eyed amazed face (O o O) with round O mouth
            face = np.hypot(x, y) - 0.51
            ry_e = max(0.010, 0.096 * (1.0 - 0.90 * blink))
            eyes = np.minimum(cls._sd_ellipse(x + 0.185, y + 0.14, 0.088, ry_e), cls._sd_ellipse(x - 0.185, y + 0.14, 0.088, ry_e))
            mouth = cls._sd_ellipse(x, y - 0.18, 0.105, 0.138)
            return np.maximum(face, -2.7 * np.minimum(eyes, mouth))

        # sleepy_face: calm closed curved eyes & tiny relaxed yawn/sigh mouth
        face = np.hypot(x, y) - 0.51
        el = np.minimum(cls._sd_segment(x, y, -0.27, -0.12, -0.18, -0.05, 0.030), cls._sd_segment(x, y, -0.18, -0.05, -0.09, -0.12, 0.030))
        er = np.minimum(cls._sd_segment(x, y, 0.09, -0.12, 0.18, -0.05, 0.030), cls._sd_segment(x, y, 0.18, -0.05, 0.27, -0.12, 0.030))
        mouth = cls._sd_ellipse(x, y - 0.18, 0.078, 0.062)
        return np.maximum(face, -2.8 * np.minimum(np.minimum(el, er), mouth))

    @staticmethod
    def _eval_shape(name: str, ga_rot: np.ndarray, ga_raw: np.ndarray, t: float) -> np.ndarray:
        if name == "dipole":
            return np.cos(2.0 * ga_rot)
        if name == "trefoil":
            return np.cos(3.0 * ga_rot)
        if name == "quad":
            return np.cos(4.0 * ga_rot)
        if name == "star5":
            return 2.0 * (np.abs(np.cos(2.5 * ga_rot)) ** 2.0) - 1.0
        if name == "flower6":
            return np.cos(6.0 * ga_rot)
        if name == "heart":
            # Keep heart upright with a subtle gentle sway
            ga_h = ga_raw - 0.14 * math.sin(t * 1.1)
            s_up = -np.sin(ga_h)
            c_abs = np.abs(np.cos(ga_h))
            return (
                1.25 * np.maximum(0.0, s_up) * np.sqrt(c_abs + 0.02)
                - 0.65 * (np.maximum(0.0, s_up) ** 4)
                + 0.55 * (np.maximum(0.0, -s_up) ** 2.5)
                - 0.15
            )
        return 0.60 * np.cos(3.0 * ga_rot) + 0.40 * np.sin(5.0 * ga_rot + 0.6)

    def step(
        self,
        dt: float,
        t: float,
        bands: np.ndarray,
        bass_env: float,
        voice_env: float,
        flash: float,
        bpm: float,
        beat_triggered: bool,
        bpm_conf: float = 1.0,
        bass_drum_active: bool = True,
        guitar_env: float = 0.0,
        bass_raw: float = 0.0,
        voice_raw: float = 0.0,
        guitar_raw: float = 0.0,
        beat_eta: float = float("inf"),
    ) -> None:
        dt = min(0.04, max(0.004, dt))
        n = self.n_blobs
        n_lobe_end = 1 + self._n_lobes
        drop_start = self._drop_start
        n_bands = max(1, bands.shape[0])
        high_energy = float(np.mean(bands[n_bands // 2 :])) if n_bands >= 8 else voice_env

        # Unified smooth tempo factor (same 60..180 BPM smoothstep curve as beam rotation speed)
        x_t = float(np.clip((bpm - 60.0) / 120.0, 0.0, 1.0)) if bpm > 1.0 else 0.15
        tempo_s = x_t * x_t * (3.0 - 2.0 * x_t)
        tempo_mul = 0.55 + 1.15 * tempo_s

        # --- Biological Mood (slow musical memory) & Post-Peak Recovery Fatigue ---
        music_act = float(np.clip(0.55 * bass_env + 0.30 * voice_env + 0.22 * guitar_env + 0.28 * tempo_s, 0.0, 1.0))
        mood_rate = 0.24 if music_act > self.mood else 0.12
        self.mood = float(np.clip(self.mood + (music_act - self.mood) * min(1.0, dt * mood_rate), 0.0, 1.0))
        if self.mood < 0.25:
            self.mood_label = "sleepy"
        elif self.mood < 0.52:
            self.mood_label = "curious"
        elif self.mood < 0.75:
            self.mood_label = "playful"
        else:
            self.mood_label = "wild"

        if music_act > 0.65:
            self._fatigue = min(1.0, self._fatigue + dt * 0.10)
        else:
            self._fatigue = max(0.0, self._fatigue - dt * 0.14)

        # --- Asymmetric Biological Breathing (shorter inhale, micro-hold, relaxed slower exhale) ---
        breath_hz = 0.22 + 0.36 * tempo_s + 0.20 * self.mood + 0.16 * self._fatigue
        self._breath_phase = (self._breath_phase + dt * breath_hz) % 1.0
        u_b = self._breath_phase
        if u_b < 0.34:
            self._breath_val = math.sin(0.5 * math.pi * (u_b / 0.34)) ** 1.35
        elif u_b < 0.44:
            self._breath_val = 1.0 - 0.04 * ((u_b - 0.34) / 0.10)
        else:
            self._breath_val = 0.96 * 0.5 * (1.0 + math.cos(math.pi * (u_b - 0.44) / 0.56))

        mood_liv = 0.65 + 0.70 * self.mood
        self._swirl_phase = (self._swirl_phase + dt * (0.65 + 1.45 * bass_env + 0.35 * voice_env + 0.35 * guitar_env) * tempo_mul * mood_liv) % (2.0 * math.pi)
        self._dance_phase = (self._dance_phase + dt * (1.5 + 2.3 * bass_env + 0.65 * voice_env + 0.55 * guitar_env) * tempo_mul * mood_liv) % (2.0 * math.pi)
        self._spike_phase = (self._spike_phase + dt * (1.1 + 2.7 * bass_env) * tempo_mul) % (2.0 * math.pi)
        target_spike = float(np.clip((0.72 * bass_env + 0.58 * flash - 0.14) * (0.75 + 0.40 * self.mood), 0.0, 1.0)) if bass_drum_active else 0.0
        self._spike_power += (target_spike - self._spike_power) * min(1.0, dt * (14.0 if target_spike > self._spike_power else 5.0))

        # --- Curious Asymmetric Pseudopod ("zvedavá panôžka" reaching out as a connected peninsula) ---
        self._pseudo_cd = max(0.0, self._pseudo_cd - dt)
        if self._pseudo_idx >= 0:
            self._pseudo_t += dt
            if self._pseudo_t >= self._pseudo_dur or self.detached_count >= 2:
                self._pseudo_idx = -1
                self._pseudo_cd = float(self._rng.uniform(1.0, 2.5) * (1.50 - 0.70 * tempo_s) * (1.25 - 0.45 * self.mood))
        elif self._pseudo_cd <= 0.0 and self.detached_count == 0:
            self._pseudo_idx = int(self._rng.integers(1, n_lobe_end))
            self._pseudo_t = 0.0
            self._pseudo_dur = float(self._rng.uniform(1.4, 2.6) * (1.45 - 0.60 * tempo_s))
            peak_b = int(np.argmax(bands)) if bands.size > 0 else 0
            base_ang = (2.0 * math.pi * peak_b / n_bands) if float(bands.max()) > 0.25 else float(self._rng.uniform(0.0, 2.0 * np.pi))
            self._pseudo_ang = (base_ang + float(self._rng.uniform(-0.7, 0.7))) % (2.0 * math.pi)
            # Keep pseudopod reach bounded so its bridge neck guarantees continuous attachment
            self._pseudo_reach = float(self._rng.uniform(0.28, 0.36) * (0.85 + 0.22 * max(self.mood, voice_env, guitar_env)))

        # --- Bass-driven liquid sculpting (morphs smoothly into magnetic shapes on bass) ---
        self._shape_angle = (self._shape_angle + dt * (0.35 + 0.90 * bass_env + 0.25 * voice_env) * tempo_mul) % (2.0 * math.pi)
        target_amp = float(np.clip((0.50 * (bass_env ** 0.85) + 0.25 * flash - 0.05) * (0.80 + 0.35 * self.mood), 0.0, 0.58)) if bass_drum_active else 0.0
        self._shape_amp += (target_amp - self._shape_amp) * min(1.0, dt * (14.0 if target_amp > self._shape_amp else 4.2))
        if self._shape_blend < 1.0:
            self._shape_blend = min(1.0, self._shape_blend + dt * (1.3 + 0.7 * tempo_s))
        self._shape_timer += dt
        if beat_triggered and bass_drum_active:
            self._shape_beats += 1
        if bass_drum_active and ((self._shape_beats >= self._shape_next_beats) or (self._shape_timer >= 5.5 and bass_env > 0.25)):
            self._shape_prev = self._shape_cur
            cands = [s for s in self.SHAPES if s != self._shape_cur]
            self._shape_cur = str(self._rng.choice(cands))
            self._shape_blend = 0.0
            self._shape_beats = 0
            self._shape_next_beats = int(self._rng.integers(4, 7))
            self._shape_timer = 0.0

        # --- Elastic squash-and-stretch spring (scales with tempo, mood & biological breath) ---
        self._stretch_ang = (self._stretch_ang + dt * (0.50 + 1.10 * bass_env + 0.30 * voice_env) * tempo_mul) % (2.0 * math.pi)
        breath_stretch = (0.04 + 0.06 * self._fatigue) * (self._breath_val - 0.5)
        # Beat anticipation: start an in-ring wind-up squash shortly before the predicted beat, release on the real onset
        if beat_triggered:
            self._antic = 0.0
        elif bass_drum_active and 0.0 <= beat_eta < 0.22 and bpm > 1.0:
            u_a = 1.0 - beat_eta / 0.22
            self._antic = u_a * u_a * (3.0 - 2.0 * u_a)
        else:
            self._antic = max(0.0, self._antic - dt * 8.0)
        groove_drive = (0.14 * bass_env + 0.09 * voice_env + 0.08 * guitar_env) * mood_liv * math.sin(self._dance_phase) + breath_stretch - 0.16 * self._antic
        k_st = 34.0 + 18.0 * tempo_s
        acc_stretch = -k_st * (self._stretch - groove_drive) - 4.6 * self._stretch_vel
        self._stretch_vel = float(np.clip(self._stretch_vel + acc_stretch * dt, -9.0, 9.0))
        self._stretch = float(np.clip(self._stretch + self._stretch_vel * dt, -0.44, 0.44))

        # --- Track slow adaptive energy baselines for rare peak fission (strong bass / strong vocal / strong guitar) ---
        low_slice = bands[: max(4, n_bands // 6)]
        low_energy = float(np.mean(low_slice))
        cur_bass_energy = 0.70 * bass_env + 0.30 * low_energy
        if self._prev_bands is None or self._prev_bands.shape != low_slice.shape:
            self._prev_bands = low_slice.copy()
            self._prev_bass = bass_env
            self._energy_slow = cur_bass_energy
            self._bass_slow = max(22.0, bass_raw)
            self._voice_slow = max(7.0, voice_raw)
            self._guitar_slow = max(4.5, guitar_raw)
            low_flux = 0.0
            bass_jump = 0.0
            energy_surge = 0.0
        else:
            low_flux = float(np.mean(np.maximum(0.0, low_slice - self._prev_bands)))
            bass_jump = max(0.0, bass_env - self._prev_bass)
            energy_surge = max(0.0, cur_bass_energy - self._energy_slow)
            self._prev_bands[:] = 0.65 * self._prev_bands + 0.35 * low_slice
            self._prev_bass = 0.70 * self._prev_bass + 0.30 * bass_env
            self._energy_slow += (cur_bass_energy - self._energy_slow) * min(1.0, dt * 1.2)
            # Slow ~3.5s baselines so only true musical surges stand out above background loudness
            base_alpha = min(1.0, dt * 0.30)
            self._bass_slow = max(18.0, self._bass_slow + (bass_raw - self._bass_slow) * base_alpha)
            self._voice_slow = max(6.0, self._voice_slow + (voice_raw - self._voice_slow) * base_alpha)
            self._guitar_slow = max(4.0, self._guitar_slow + (guitar_raw - self._guitar_slow) * base_alpha)

        # Track sustained strong vocal (chorus/belt vs short speech syllables) and strong guitar riffs/solos
        if voice_env >= 0.78 and voice_raw >= 16.5 and voice_raw >= self._voice_slow * 1.42:
            self._vocal_hold = min(2.0, self._vocal_hold + dt)
        else:
            self._vocal_hold = max(0.0, self._vocal_hold - dt * 2.5)

        if guitar_env >= 0.80 and guitar_raw >= 13.0 and guitar_raw >= self._guitar_slow * 1.38:
            self._guitar_hold = min(2.0, self._guitar_hold + dt)
        else:
            self._guitar_hold = max(0.0, self._guitar_hold - dt * 2.2)

        self._fission_cd = max(0.0, self._fission_cd - dt)
        self._peninsula_cd = max(0.0, self._peninsula_cd - dt)
        if (not bass_drum_active) or (t - self._last_strong_beat_t) > 0.85:
            self._bass_streak = 0

        # Real bass/drum beat -> expressive dancing lunge + connected peninsula stretch (NO detachment!)
        if beat_triggered and bass_drum_active:
            kick_ang = float(self._rng.uniform(0.0, 2.0 * np.pi))
            core_kick = 0.50 + 0.80 * bass_env
            self._vel[0, 0] += math.cos(kick_ang) * core_kick
            self._vel[0, 1] += math.sin(kick_ang) * core_kick

            self._stretch_dir = -self._stretch_dir
            self._stretch_vel += self._stretch_dir * (3.0 + 4.2 * bass_env)
            if bass_env > 0.35:
                self._stretch_ang = (kick_ang + float(self._rng.uniform(-0.4, 0.4))) % (2.0 * math.pi)

            # Stretch 1..2 lobes outward into connected peninsulas
            n_pen = 2 if bass_env > 0.60 else 1
            for li in self._rng.choice(self._n_lobes, size=min(n_pen, self._n_lobes), replace=False):
                self._peninsula[li] = min(1.0, max(float(self._peninsula[li]), 0.45 + 0.50 * bass_env))
                self._peninsula_bend[li] = float(self._rng.uniform(-0.055, 0.055))

            if bass_env >= 0.68 and bass_raw >= 68.0:
                if (t - self._last_strong_beat_t) <= 0.78:
                    self._bass_streak += 1
                else:
                    self._bass_streak = 1
                self._last_strong_beat_t = t

        # Vocals & guitar also sculpt expressive connected peninsulas instead of detaching droplets
        if self._peninsula_cd <= 0.0 and (voice_env > 0.46 or guitar_env > 0.48):
            drive = max(voice_env, guitar_env)
            li = int(self._rng.integers(0, self._n_lobes))
            self._peninsula[li] = min(1.0, max(float(self._peninsula[li]), 0.40 + 0.52 * drive))
            self._peninsula_bend[li] = float(self._rng.uniform(-0.055, 0.055))
            self._peninsula_cd = float(self._rng.uniform(0.32, 0.72) * (1.25 - 0.45 * drive))

        # --- Rare, high-impact fission ONLY on:
        #   1) truly heavy bass drop / intense bass streak (NOT every regular beat), OR
        #   2) strong sustained singing / chorus belt (NEVER quiet spoken word), OR
        #   3) strong electric guitar riff / solo peak
        strong_bass = (
            bass_drum_active
            and beat_triggered
            and bass_env >= 0.78
            and bass_raw >= 84.0
            and (
                (bass_raw >= self._bass_slow * 1.65 and bass_jump >= 0.14)
                or (self._bass_streak >= 4 and bass_raw >= 120.0 and bass_raw >= self._bass_slow * 1.30)
            )
        )
        strong_vocal = (
            voice_env >= 0.80
            and voice_raw >= 17.5
            and voice_raw >= self._voice_slow * 1.46
            and self._vocal_hold >= 0.18
        )
        strong_guitar = (
            guitar_env >= 0.82
            and guitar_raw >= 13.6
            and (
                (guitar_raw >= self._guitar_slow * 1.48 and self._guitar_hold >= 0.16)
                or (guitar_raw >= 16.2 and self._guitar_hold >= 0.45)
            )
        )
        # --- Surprise-bass breakout after a calm/quiet passage: leap outside ring OR stretch a huge lunge past it! ---
        self._breakout_cd = max(0.0, self._breakout_cd - dt)
        if (not bass_drum_active) or bass_env < 0.24 or bass_raw < 24.0:
            self._low_bass_calm_t = min(12.0, self._low_bass_calm_t + dt)
        elif bass_env > 0.44 and bass_drum_active:
            self._low_bass_calm_t = max(0.0, self._low_bass_calm_t - dt * 1.35)

        can_breakout = (
            self.BREAKOUT_ENABLED
            and (self._breakout_cd <= 0.0)
            and (not self._breakout_mode)
            and (not self._morph_active or self._morph_is_quiet)
            and (self._low_bass_calm_t >= 2.0)
            and beat_triggered
            and bass_drum_active
            and (bass_env >= 0.58)
            and (bass_raw >= 52.0)
            and ((bass_raw >= self._bass_slow * 1.42) or (bass_jump >= 0.18))
        )
        if can_breakout:
            # Startle right out of any quiet-moment daydream morph!
            if self._morph_active and self._morph_is_quiet:
                self._morph_active = False
                self._morph_is_quiet = False
                self._morph_gather = 0.0
                self._morph_u = 0.0
                self._morph_t = 0.0
            self._breakout_mode = "leap" if float(self._rng.random()) < 0.50 else "lunge"
            self._breakout_t = 0.0
            # Pick direction across left/top/right 270 deg (avoid bottom 90 deg UI text zone)
            self._breakout_ang = float(self._rng.uniform(0.75 * math.pi, 2.25 * math.pi)) % (2.0 * math.pi)
            if self._breakout_mode == "leap":
                self._breakout_dur = float(self._rng.uniform(1.15, 1.55))
                self._breakout_dist = float(self._rng.uniform(1.05, 1.42))
                self._stretch_ang = self._breakout_ang
                self._stretch_vel += 5.8
            else:
                self._breakout_dur = float(self._rng.uniform(1.25, 1.68))
                self._breakout_dist = float(self._rng.uniform(1.26, 1.48))
                self._breakout_lobe = int(self._rng.integers(1, n_lobe_end))
                self._stretch_ang = self._breakout_ang
                self._stretch_vel += 4.2
            self._low_bass_calm_t = 0.0
            self._breakout_cd = float(self._rng.uniform(6.5, 11.5))
            self._pseudo_idx = -1

        # Advance active breakout animation (leap or lunge)
        self._lunge_u = 0.0
        if self._breakout_mode:
            self._breakout_t += dt
            if self._breakout_t >= self._breakout_dur or (self._morph_active and not self._morph_is_quiet):
                self._breakout_mode = ""
                self._breakout_t = 0.0
                self._lunge_u = 0.0
                self.leap_offset = (0.0, 0.0)
                self.render_span = 1.0
            else:
                ub = self._breakout_t / max(0.1, self._breakout_dur)
                if self._breakout_mode == "leap":
                    # Fast rocket leap out of the ring, brief hang, elastic snapback with tiny landing bounce
                    if ub < 0.30:
                        out_u = math.sin(0.5 * math.pi * (ub / 0.30)) ** 0.72
                    elif ub < 0.80:
                        out_u = math.cos(0.5 * math.pi * ((ub - 0.30) / 0.50)) ** 1.25
                    else:
                        out_u = -0.14 * math.sin(math.pi * (ub - 0.80) / 0.20)
                    r_off = self._breakout_dist * out_u
                    self.leap_offset = (math.cos(self._breakout_ang) * r_off, math.sin(self._breakout_ang) * r_off)
                    self.render_span = 1.0
                    self._stretch_ang = self._breakout_ang
                    if ub < 0.32:
                        self._stretch = min(0.44, max(self._stretch, 0.36 * out_u))
                elif self._breakout_mode == "lunge":
                    # Dramatic connected lunge reaching far outside the glowing ring without clipping
                    ext_u = math.sin(math.pi * (ub ** 0.78)) ** 1.05
                    self._lunge_u = ext_u
                    self.leap_offset = (0.0, 0.0)
                    self.render_span = 1.0 + 0.72 * ext_u
                    self._stretch_ang = self._breakout_ang
                    self._stretch = min(0.44, max(self._stretch, 0.34 * ext_u))
        else:
            self.leap_offset = (0.0, 0.0)
            self.render_span = 1.0

        split_src = "bass" if strong_bass else ("vocal" if strong_vocal else ("guitar" if strong_guitar else ""))
        do_fission = (not self._morph_active) and (not self._breakout_mode) and (self._fission_cd <= 0.0) and (self.detached_count == 0) and bool(split_src)

        if do_fission:
            # Long cooldown + reset streak/holds so detachment stays rare and dramatic
            self._fission_cd = float(self._rng.uniform(6.8, 11.2) * (1.06 - 0.18 * self.mood))
            self._bass_streak = 0
            self._vocal_hold = 0.0
            self._guitar_hold = 0.0
            self._last_split_src = split_src
            burst = float(np.clip(max(bass_env, voice_env, guitar_env, energy_surge * 2.2), 0.70, 1.0))

            # Stretch lobes into strong connected peninsulas (they stay attached!) and launch only 2..3 (max 4) droplets
            self._stretch_vel += self._stretch_dir * 3.2
            for li in self._rng.choice(self._n_lobes, size=min(2, self._n_lobes), replace=False):
                self._peninsula[li] = 1.0
                self._peninsula_bend[li] = float(self._rng.uniform(-0.05, 0.05))

            droplet_ids = np.arange(drop_start, n)
            n_launch = min(len(droplet_ids), int(2 + round(1.5 * burst)))
            for idx in self._rng.choice(droplet_ids, size=n_launch, replace=False):
                ang = float(self._home_ang[idx] + self._swirl_phase + self._rng.uniform(-0.55, 0.55))
                spd = float(self._rng.uniform(2.35, 3.35) * (0.78 + 0.30 * burst))
                swirl_v = float(self._orbit_dir[idx] * self._rng.uniform(0.35, 0.80))
                ca, sa = math.cos(ang), math.sin(ang)
                self._vel[idx, 0] += ca * spd - sa * swirl_v
                self._vel[idx, 1] += sa * spd + ca * swirl_v
                self._excite[idx] = min(1.0, max(float(self._excite[idx]), 0.88 + 0.12 * burst))

        band_vals = bands[np.clip(self._band_map, 0, n_bands - 1)]

        # Smooth elastic decay for fission droplets and connected peninsulas
        split_drive = max(bass_env, voice_env, guitar_env)
        decay_rate = 2.35 - 0.55 * split_drive
        self._excite *= math.exp(-decay_rate * dt)
        pen_decay = 1.85 - 0.45 * split_drive
        self._peninsula *= math.exp(-pen_decay * dt)

        # --- Forces on all blobs (vectorized) ---
        forces = np.zeros_like(self._pos)

        # 1) Playful dancing core: figure-8 groove sway (leans into out-of-ring lunge when active)
        sway = 0.075 * bass_env + 0.045 * voice_env + 0.035 * guitar_env
        dance_x = sway * math.sin(self._dance_phase)
        dance_y = 0.75 * sway * math.sin(self._dance_phase * 2.0 + 0.7)
        if self._lunge_u > 0.01:
            dance_x += math.cos(self._breakout_ang) * (0.24 * self._lunge_u)
            dance_y += math.sin(self._breakout_ang) * (0.24 * self._lunge_u)
        forces[0, 0] = 18.0 * (dance_x - self._pos[0, 0])
        forces[0, 1] = 18.0 * (dance_y - self._pos[0, 1])

        # Primary lobes reach out into organic CONNECTED peninsulas around core (never detaching!)
        lobe_ang = self._home_ang[1:n_lobe_end] + self._swirl_phase * 0.65 + 0.42 * np.sin(t * 1.9 + self._home_ang[1:n_lobe_end])
        lobe_target_r = np.clip(
            0.06 + 0.11 * bass_env + 0.06 * voice_env + 0.06 * guitar_env + 0.22 * self._peninsula + 0.05 * band_vals[1:n_lobe_end],
            0.05,
            0.42,
        )
        lobe_tx = self._pos[0, 0] + np.cos(lobe_ang) * lobe_target_r
        lobe_ty = self._pos[0, 1] + np.sin(lobe_ang) * lobe_target_r

        # Apply curious asymmetric pseudopod reach (dedicated bridge neck guarantees unbroken attachment)
        if 1 <= self._pseudo_idx < n_lobe_end and self._lunge_u <= 0.01:
            u_p = min(1.0, self._pseudo_t / max(0.05, self._pseudo_dur))
            reach_curve = math.sin(math.pi * u_p) ** 1.15
            sniff_wiggle = 0.24 * math.sin(u_p * math.pi * 3.0) * reach_curve
            p_ang = self._pseudo_ang + sniff_wiggle
            p_r = min(0.44, 0.08 + self._pseudo_reach * reach_curve)
            li_tip = self._pseudo_idx - 1
            lobe_tx[li_tip] = self._pos[0, 0] + math.cos(p_ang) * p_r
            lobe_ty[li_tip] = self._pos[0, 1] + math.sin(p_ang) * p_r

        # Apply out-of-ring surprise-bass lunge: stretch 1 selected lobe far past the ring with 2 bridge joints!
        lunge_li = -1
        if self._lunge_u > 0.01 and 1 <= self._breakout_lobe < n_lobe_end:
            lunge_li = self._breakout_lobe - 1
            ub = self._breakout_t / max(0.1, self._breakout_dur)
            wiggle = 0.11 * math.sin(ub * math.pi * 3.0) * self._lunge_u
            la = self._breakout_ang + wiggle
            l_r = 0.20 + (self._breakout_dist - 0.20) * self._lunge_u
            lobe_tx[lunge_li] = self._pos[0, 0] + math.cos(la) * l_r
            lobe_ty[lunge_li] = self._pos[0, 1] + math.sin(la) * l_r

        lobe_k = np.full(self._n_lobes, 20.0, dtype=np.float32)
        if lunge_li >= 0:
            lobe_k[lunge_li] = 52.0
        forces[1:n_lobe_end, 0] += lobe_k * (lobe_tx - self._pos[1:n_lobe_end, 0])
        forces[1:n_lobe_end, 1] += lobe_k * (lobe_ty - self._pos[1:n_lobe_end, 1])

        # Dedicated bridge/neck blobs (n_lobe_end .. drop_start-1): sit smoothly at ~52% between core and each lobe
        # (during an out-of-ring lunge, bridge sits at 36% and drop_start helper sits at 68% for a seamless long arm!)
        lobe_vec = self._pos[1:n_lobe_end] - self._pos[0]
        lobe_dist = np.hypot(lobe_vec[:, 0], lobe_vec[:, 1]) + 1e-5
        perp_x = -lobe_vec[:, 1] / lobe_dist
        perp_y = lobe_vec[:, 0] / lobe_dist
        bend_w = self._peninsula_bend * np.clip((lobe_dist - 0.14) * 3.0, 0.0, 1.0)
        bridge_frac = np.full(self._n_lobes, 0.52, dtype=np.float32)
        if lunge_li >= 0:
            bridge_frac[lunge_li] = 0.30
            bend_w[lunge_li] = 0.04 * math.sin(self._breakout_t * 6.0) * self._lunge_u
        bridge_tx = self._pos[0, 0] + bridge_frac * lobe_vec[:, 0] + perp_x * bend_w
        bridge_ty = self._pos[0, 1] + bridge_frac * lobe_vec[:, 1] + perp_y * bend_w
        forces[n_lobe_end:drop_start, 0] += 85.0 * (bridge_tx - self._pos[n_lobe_end:drop_start, 0])
        forces[n_lobe_end:drop_start, 1] += 85.0 * (bridge_ty - self._pos[n_lobe_end:drop_start, 1])

        # Rare fission droplets (drop_start .. N-1): hide inside core normally, snap back elastically after split
        drop_pos = self._pos[drop_start:] - self._pos[0]
        drop_exc = self._excite[drop_start:]
        pull_k = 30.0 - 23.0 * drop_exc
        forces[drop_start:] -= pull_k[:, np.newaxis] * drop_pos

        # Borrow 2 droplets temporarily as mid-joints (54% & 78%) during an out-of-ring lunge so it stays 100% seamless!
        if lunge_li >= 0 and drop_start + 1 < n:
            j2_x = self._pos[0, 0] + 0.54 * lobe_vec[lunge_li, 0] - perp_x[lunge_li] * bend_w[lunge_li] * 0.5
            j2_y = self._pos[0, 1] + 0.54 * lobe_vec[lunge_li, 1] - perp_y[lunge_li] * bend_w[lunge_li] * 0.5
            j3_x = self._pos[0, 0] + 0.78 * lobe_vec[lunge_li, 0] + perp_x[lunge_li] * bend_w[lunge_li] * 0.4
            j3_y = self._pos[0, 1] + 0.78 * lobe_vec[lunge_li, 1] + perp_y[lunge_li] * bend_w[lunge_li] * 0.4
            forces[drop_start, 0] = 135.0 * (j2_x - self._pos[drop_start, 0])
            forces[drop_start, 1] = 135.0 * (j2_y - self._pos[drop_start, 1])
            forces[drop_start + 1, 0] = 135.0 * (j3_x - self._pos[drop_start + 1, 0])
            forces[drop_start + 1, 1] = 135.0 * (j3_y - self._pos[drop_start + 1, 1])

        # Magnetic orbital swirl & tremor ONLY while droplets are actively detached
        dist_d = np.hypot(drop_pos[:, 0], drop_pos[:, 1]) + 1e-4
        tang_x = -drop_pos[:, 1] / dist_d * self._orbit_dir[drop_start:]
        tang_y = drop_pos[:, 0] / dist_d * self._orbit_dir[drop_start:]
        swirl_f = (1.1 + 1.5 * max(bass_env, guitar_env)) * drop_exc
        forces[drop_start:, 0] += tang_x * swirl_f
        forces[drop_start:, 1] += tang_y * swirl_f

        shimmer = (0.16 * voice_env + 0.30 * high_energy) * drop_exc
        forces[drop_start:] += self._rng.normal(0.0, 1.0, size=(n - drop_start, 2)).astype(np.float32) * shimmer[:, np.newaxis] * 1.4

        # 2) Pairwise magnetic dipole repulsion ONLY between actively excited fission droplets
        if n > drop_start:
            d_pos = self._pos[drop_start:]
            diff_d = d_pos[:, np.newaxis, :] - d_pos[np.newaxis, :, :]
            dist2_d = diff_d[:, :, 0] ** 2 + diff_d[:, :, 1] ** 2 + 0.008
            dist_dd = np.sqrt(dist2_d)
            np.fill_diagonal(dist_dd, 1.0)
            pair_exc = np.maximum(drop_exc[:, np.newaxis], drop_exc[np.newaxis, :])
            rep_mask = (dist_dd < 0.42) & (pair_exc > 0.16)
            rep_mag = np.where(rep_mask, (0.42 - dist_dd) * 7.5 * pair_exc / dist_dd, 0.0)
            forces[drop_start:] += np.sum(diff_d * rep_mag[:, :, np.newaxis], axis=1)

        # 3) Elastic viscous damping & integration
        damp = np.full(n, 4.4, dtype=np.float32)
        damp[0] = 3.8
        damp[n_lobe_end:drop_start] = 9.0  # bridge necks track tightly without lag or overshoot
        damp[drop_start:] = 2.8 - 0.9 * drop_exc
        if lunge_li >= 0 and drop_start + 1 < n:
            damp[1 + lunge_li] = 7.2
            damp[n_lobe_end + lunge_li] = 11.5
            damp[drop_start] = 12.5
            damp[drop_start + 1] = 12.5
        self._vel += (forces - damp[:, np.newaxis] * self._vel) * dt
        v_cap = 8.0 if lunge_li >= 0 else 4.2
        self._vel = np.clip(self._vel, -v_cap, v_cap)
        self._pos += self._vel * dt

        # Hard tether on lobes relative to core so peninsulas NEVER snap off accidentally
        rel_lobe = self._pos[1:n_lobe_end] - self._pos[0]
        rel_d = np.hypot(rel_lobe[:, 0], rel_lobe[:, 1])
        lobe_max_rel = np.full(self._n_lobes, 0.42, dtype=np.float32)
        if lunge_li >= 0:
            lobe_max_rel[lunge_li] = 0.42 + (self._breakout_dist - 0.42) * self._lunge_u
        over_l = rel_d > lobe_max_rel
        if np.any(over_l):
            scl = lobe_max_rel[over_l] / np.maximum(rel_d[over_l], 1e-5)
            self._pos[1:n_lobe_end][over_l] = self._pos[0] + rel_lobe[over_l] * scl[:, np.newaxis]
            self._vel[1:n_lobe_end][over_l] *= 0.5

        # Keep all 3 bridge joints locked along the lunge arm so rapid out-of-ring stretches NEVER lag or break!
        if lunge_li >= 0 and drop_start + 1 < n:
            lv = self._pos[1 + lunge_li] - self._pos[0]
            ld = max(1e-5, float(math.hypot(float(lv[0]), float(lv[1]))))
            px_l, py_l = -float(lv[1]) / ld, float(lv[0]) / ld
            bw = 0.045 * math.sin(self._breakout_t * 6.0) * self._lunge_u
            for j_idx, frac, bmul in (
                (n_lobe_end + lunge_li, 0.28, 0.7),
                (drop_start, 0.54, -0.6),
                (drop_start + 1, 0.78, 0.5),
            ):
                self._pos[j_idx, 0] = self._pos[0, 0] + float(lv[0]) * frac + px_l * bw * bmul
                self._pos[j_idx, 1] = self._pos[0, 1] + float(lv[1]) * frac + py_l * bw * bmul
                self._vel[j_idx] = 0.0

        # 4) Soft circular magnetic glass-chamber boundary (expands cleanly with render_span during out-of-ring lunge)
        r_from_c = np.hypot(self._pos[:, 0], self._pos[:, 1])
        span = self.render_span
        max_r = np.full(n, 0.78 * span, dtype=np.float32)
        max_r[0] = 0.22 + 0.14 * self._lunge_u
        max_r[1:n_lobe_end] = 0.62
        max_r[n_lobe_end:drop_start] = 0.48
        if lunge_li >= 0:
            max_r[1 + lunge_li] = 0.90 * span
            max_r[n_lobe_end + lunge_li] = 0.85 * span
            if drop_start + 1 < n:
                max_r[drop_start] = 0.88 * span
                max_r[drop_start + 1] = 0.89 * span
        over = r_from_c > max_r
        if np.any(over):
            nx = self._pos[over, 0] / np.maximum(r_from_c[over], 1e-5)
            ny = self._pos[over, 1] / np.maximum(r_from_c[over], 1e-5)
            self._pos[over, 0] = nx * max_r[over]
            self._pos[over, 1] = ny * max_r[over]
            vn = self._vel[over, 0] * nx + self._vel[over, 1] * ny
            push_in = np.maximum(0.0, vn) * 1.45
            self._vel[over, 0] -= nx * push_in
            self._vel[over, 1] -= ny * push_in

        # --- Quiet-moment ("hluché miesto") quick surprise transformation into creatures/shapes ---
        self._quiet_morph_cd = max(0.0, self._quiet_morph_cd - dt)
        if not self._morph_active and not self._breakout_mode:
            is_quiet_frame = (
                (bass_env < 0.25)
                and (voice_env < 0.30)
                and (guitar_env < 0.30)
                and (not beat_triggered)
                and (self.detached_count == 0)
            )
            if is_quiet_frame:
                self._quiet_time += dt
                if self._quiet_time >= 1.15 and self._quiet_morph_cd <= 0.0:
                    q_dur = float(self._rng.uniform(2.5, 3.3))
                    self.start_transition_morph(duration=q_dur, quiet=True)
                    self._quiet_morph_cd = float(self._rng.uniform(7.5, 13.0))
            else:
                self._quiet_time = max(0.0, self._quiet_time - dt * 2.5)
        elif self._morph_is_quiet:
            # If a sudden drop / loud chorus hits during a quiet-moment morph, dissolve back smoothly without lagging!
            sudden_drop = (
                (beat_triggered and bass_drum_active and bass_env > 0.62)
                or (guitar_env > 0.78)
                or (voice_env > 0.80)
            )
            if sudden_drop and (self._morph_t / max(0.1, self._morph_dur)) < 0.69:
                self._morph_t = 0.70 * self._morph_dur

        # --- Advance smooth transition/quiet morph (liquid -> sphere -> shape -> sphere -> liquid) ---
        if self._morph_active:
            self._morph_t += dt
            if self._morph_t >= self._morph_dur:
                self._morph_active = False
                self._morph_is_quiet = False
                self._morph_t = 0.0
                self._morph_gather = 0.0
                self._morph_u = 0.0
                self._morph_blink = 0.0
                self._morph_sway = 0.0
            else:
                def _ss(v: float) -> float:
                    v = max(0.0, min(1.0, v))
                    return v * v * (3.0 - 2.0 * v)

                ua = self._morph_t / max(0.1, self._morph_dur)
                if ua < 0.13:
                    self._morph_gather = _ss(ua / 0.13)
                    self._morph_u = 0.0
                elif ua < 0.35:
                    self._morph_gather = 1.0
                    self._morph_u = _ss((ua - 0.13) / 0.22)
                elif ua < 0.69:
                    self._morph_gather = 1.0
                    self._morph_u = 1.0
                elif ua < 0.89:
                    self._morph_gather = 1.0
                    self._morph_u = 1.0 - _ss((ua - 0.69) / 0.20)
                else:
                    self._morph_gather = 1.0 - _ss((ua - 0.89) / 0.11)
                    self._morph_u = 0.0

                # Natural double-blink window during character pose
                blink_v = 0.0
                for b_center, b_half in ((0.47, 0.028), (0.60, 0.022)):
                    if abs(ua - b_center) < b_half:
                        bu = (ua - (b_center - b_half)) / (2.0 * b_half)
                        blink_v = max(blink_v, math.sin(math.pi * bu) ** 2)
                self._morph_blink = blink_v
                self._morph_sway = 0.105 * math.sin(self._morph_t * 2.4) * self._morph_u

                # Pull metaballs gently toward center so release back to fluid is seamless
                self._pos *= max(0.0, 1.0 - dt * 4.5 * self._morph_gather)
                self._vel *= max(0.0, 1.0 - dt * 6.0 * self._morph_gather)
                self._pseudo_idx = -1

        # Track detached droplet count (ONLY dedicated fission droplets, ignoring borrowed lunge joints)
        d_drops = np.hypot(self._pos[drop_start:, 0] - self._pos[0, 0], self._pos[drop_start:, 1] - self._pos[0, 1])
        if lunge_li >= 0 and d_drops.size >= 2:
            d_drops[0] = 0.0
            d_drops[1] = 0.0
        self.detached_count = 0 if self._morph_active else int(np.sum(d_drops > 0.34))
        max_pen = float(self._peninsula.max()) if self._peninsula.size else 0.0
        if self._morph_active:
            prefix = "quiet" if self._morph_is_quiet else "transition"
            action_lbl = f"{prefix}:{self._morph_name}"
        elif self._breakout_mode:
            action_lbl = f"{self._breakout_mode}!"
        elif self.detached_count >= 1:
            src_tag = f":{self._last_split_src}" if self._last_split_src else ""
            action_lbl = f"split{src_tag} ({self.detached_count})"
        elif self._pseudo_idx >= 0:
            action_lbl = "reaching"
        elif max_pen > 0.45:
            action_lbl = "peninsula"
        elif self._shape_amp > 0.16:
            action_lbl = f"morph:{self._shape_cur}"
        elif self._fatigue > 0.30 and bass_env < 0.20:
            action_lbl = "breathing"
        elif bass_env > 0.22:
            action_lbl = "pulsing"
        else:
            action_lbl = "calm"
        self.status_label = f"{self.mood_label} | {action_lbl}"

    def render_surface(self, t: float, bass_env: float, voice_env: float, flash: float, palette: ThemePalette) -> pygame.Surface:
        """Evaluate metaball field + bass-driven polar shaping + Rosensweig spikes + glossy liquid-obsidian shading."""
        field = self._field
        field.fill(0.0)
        if self.render_span > 1.001:
            gx = self._gx * self.render_span
            gy = self._gy * self.render_span
        else:
            gx, gy = self._gx, self._gy

        # Dynamic radii with organic asymmetric biological breathing & recovery fatigue
        breath_amp = 0.065 + 0.095 * self._fatigue + 0.04 * self.mood
        breath_scale = 1.0 + breath_amp * (self._breath_val - 0.45)
        n_lobe_end = 1 + self._n_lobes
        drop_start = self._drop_start
        radii = self._base_r.copy()
        radii[0] *= breath_scale * (1.0 + 0.28 * bass_env + 0.10 * flash)
        radii[1:n_lobe_end] *= breath_scale * (1.0 + 0.14 * bass_env + 0.08 * voice_env + 0.10 * self._peninsula)
        radii[n_lobe_end:drop_start] *= breath_scale * (0.94 + 0.12 * self._peninsula)
        radii[drop_start:] *= 0.85 + 0.32 * self._excite[drop_start:]
        if self._lunge_u > 0.02 and 1 <= self._breakout_lobe < n_lobe_end:
            li_b = self._breakout_lobe - 1
            # Reinforce lunge tip + all 3 bridge joints so the extended out-of-ring arm stays thick & 100% unbroken
            radii[1 + li_b] = max(radii[1 + li_b], 0.155 + 0.035 * self._lunge_u)
            radii[n_lobe_end + li_b] = max(radii[n_lobe_end + li_b], 0.165 + 0.045 * self._lunge_u)
            if drop_start + 1 < self.n_blobs:
                radii[drop_start] = max(radii[drop_start], 0.150 + 0.040 * self._lunge_u)
                radii[drop_start + 1] = max(radii[drop_start + 1], 0.140 + 0.035 * self._lunge_u)
        r2 = radii * radii

        px = self._pos[:, 0]
        py = self._pos[:, 1]

        # Core blob (k = 0) with volume-preserving elastic squash-and-stretch + bass polar sculpting
        dx0 = gx - px[0]
        dy0 = gy - py[0]
        d2_0 = dx0 * dx0 + dy0 * dy0 + 0.0022

        if self._morph_gather < 0.995:
            if abs(self._stretch) > 0.008:
                ca_s = math.cos(self._stretch_ang)
                sa_s = math.sin(self._stretch_ang)
                inv_sx = math.exp(-self._stretch)
                inv_sy = math.exp(self._stretch)
                u0 = (dx0 * ca_s + dy0 * sa_s) * inv_sx
                v0 = (-dx0 * sa_s + dy0 * ca_s) * inv_sy
                d2_0 = u0 * u0 + v0 * v0 + 0.0022
            else:
                u0, v0 = dx0, dy0

            if self._shape_amp > 0.01:
                ga_core = np.arctan2(v0, u0)
                ga_rot = ga_core - self._shape_angle
                prof_cur = self._eval_shape(self._shape_cur, ga_rot, ga_core, t)
                if self._shape_blend < 0.999 and self._shape_prev != self._shape_cur:
                    u = self._shape_blend
                    u = u * u * (3.0 - 2.0 * u)
                    prof_prev = self._eval_shape(self._shape_prev, ga_rot, ga_core, t)
                    prof = (1.0 - u) * prof_prev + u * prof_cur
                else:
                    prof = prof_cur
                r0_shaped = radii[0] * np.clip(1.0 + self._shape_amp * prof, 0.48, 1.72)
                field += (r0_shaped * r0_shaped) / d2_0
            else:
                field += r2[0] / d2_0

            for k in range(1, self.n_blobs):
                dx = gx - px[k]
                dy = gy - py[k]
                field += r2[k] / (dx * dx + dy * dy + 0.0022)

            # Rosensweig magnetic spikes along the outer perimeter on bass kicks (balanced with active shape)
            if self._spike_power > 0.02:
                ga = self._ga
                sp1 = np.maximum(0.0, np.cos(10.0 * ga + self._spike_phase)) ** 3
                sp2 = np.maximum(0.0, np.cos(15.0 * ga - self._spike_phase * 1.4 + 0.8)) ** 3
                rim_band = np.exp(-((field - 1.08) * 2.2) ** 2)
                field += (0.38 * self._spike_power) * (0.65 * sp1 + 0.35 * sp2) * rim_band

        # Smooth liquid SDF morph blend: metaballs <-> sphere <-> character/geometric shape
        if self._morph_gather > 0.001:
            ca_m = math.cos(self._morph_sway)
            sa_m = math.sin(self._morph_sway)
            b_scl = 1.0 / (1.0 + 0.03 * (self._breath_val - 0.45) + 0.04 * bass_env)
            xm = (gx * ca_m + gy * sa_m) * b_scl
            ym = (-gx * sa_m + gy * ca_m) * b_scl
            d_ball = np.hypot(xm, ym) - 0.44
            u_m = self._morph_u
            if u_m > 0.002 and self._morph_name:
                d_shape = self._eval_transition_sdf(self._morph_name, xm, ym, self._morph_blink)
                ripple = 0.016 * np.sin(5.0 * self._ga + t * 4.5) * math.sin(math.pi * u_m)
                d_cur = (1.0 - u_m) * d_ball + u_m * d_shape + ripple
            else:
                d_cur = d_ball
            sdf_field = 1.12 * np.exp(-3.6 * np.clip(d_cur, -0.45, 1.35))
            gw = self._morph_gather
            if gw >= 0.995:
                field[:] = sdf_field
            else:
                field[:] = (1.0 - gw) * field + gw * sdf_field

        # Razor-sharp anti-aliased liquid boundary around iso-surface T = 1.12
        iso_t = 1.12
        edge = 0.09
        a_lin = np.clip((field - (iso_t - edge)) * (1.0 / (2.0 * edge)), 0.0, 1.0)
        alpha = a_lin * a_lin * (3.0 - 2.0 * a_lin)

        # Bounded smooth dome heightfield h in [0, 1] -> prevents center singularity ("eyeball") artifacts!
        # Steep at the liquid meniscus (field ~ iso_t), smoothly flat at the apex of every droplet (field >> iso_t).
        h_dome = 1.0 - np.exp(-1.55 * np.maximum(0.0, field - (iso_t - 0.12)))

        grad_x = self._gx_grad
        grad_y = self._gy_grad
        grad_x[:, 1:-1] = h_dome[:, 2:] - h_dome[:, :-2]
        grad_x[:, 0] = grad_x[:, 1]
        grad_x[:, -1] = grad_x[:, -2]
        grad_y[1:-1, :] = h_dome[2:, :] - h_dome[:-2, :]
        grad_y[0, :] = grad_y[1, :]
        grad_y[-1, :] = grad_y[-2, :]

        # Scale horizontal gradient to match grid spacing for crisp spherical 3D dome curvature
        scale_g = 3.2
        nx = -grad_x * scale_g
        ny = -grad_y * scale_g
        nz_val = 0.36
        inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + (nz_val * nz_val + 1e-6))
        nx *= inv_len
        ny *= inv_len
        nz = nz_val * inv_len

        # Glossy liquid-amber/palette ferrofluid lighting: rich body color matching vmp.png + 3D shading + crisp specular & Fresnel rim
        ndotl1 = np.maximum(0.0, nx * self._l1[0] + ny * self._l1[1] + nz * self._l1[2])
        ndoth1 = np.maximum(0.0, nx * self._h1[0] + ny * self._h1[1] + nz * self._h1[2])
        ndotl2 = np.maximum(0.0, nx * self._l2[0] + ny * self._l2[1] + nz * self._l2[2])

        spec1 = (ndoth1 ** 34) * (1.15 + 0.25 * flash)
        sheen = (ndotl1 ** 4) * 0.14
        fresnel = ((1.0 - np.clip(nz, 0.0, 1.0)) ** 2.0) * (0.78 + 0.35 * bass_env + 0.22 * flash)
        rim_accent = fresnel * (0.25 + 0.75 * ndotl2)

        br, bg_c, bb = palette.bar_color
        ar, ag, ab = palette.accent_color

        # Experiment: flubber as a glossy black liquid (blended in/out with the morph envelope)
        if self._morph_active and self._morph_name == "flubber" and self._morph_u > 0.0:
            k_bk = float(self._morph_u) * float(self._morph_gather)
            br = br * (1.0 - k_bk) + 14.0 * k_bk
            bg_c = bg_c * (1.0 - k_bk) + 14.0 * k_bk
            bb = bb * (1.0 - k_bk) + 18.0 * k_bk
            ar = ar * (1.0 - k_bk) + 70.0 * k_bk
            ag = ag * (1.0 - k_bk) + 76.0 * k_bk
            ab = ab * (1.0 - k_bk) + 92.0 * k_bk

        # Subtle inner bioluminescent nucleus deep inside core (pulses with biological breath & mood)
        nucleus = np.exp(-d2_0 * 24.0) * (0.08 + 0.14 * self._breath_val + 0.12 * self.mood + 0.10 * flash)
        body_shade = 0.78 + 0.22 * ndotl1
        w_bar = body_shade + 0.35 * fresnel + 0.25 * nucleus
        w_acc = 0.42 * rim_accent + 0.22 * nucleus

        out_r = br * w_bar + ar * w_acc + 210.0 * sheen + 250.0 * spec1
        out_g = bg_c * w_bar + ag * w_acc + 218.0 * sheen + 252.0 * spec1
        out_b = bb * w_bar + ab * w_acc + 235.0 * sheen + 255.0 * spec1

        rgba = self._rgba
        rgba[:, :, 0] = np.clip(out_r, 0.0, 255.0).astype(np.uint8)
        rgba[:, :, 1] = np.clip(out_g, 0.0, 255.0).astype(np.uint8)
        rgba[:, :, 2] = np.clip(out_b, 0.0, 255.0).astype(np.uint8)
        rgba[:, :, 3] = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)

        return pygame.image.frombuffer(memoryview(rgba), (self.grid, self.grid), "RGBA")

# Visualized Music Player (VMP)

A Python music player (`pygame` + `numpy` + `miniaudio`) with a live 3D ferrofluid simulation that behaves like a biological organism, reacting exclusively to music, frequencies and tempo.

## Screenshots

Main window (default view 1 — track title and time):

![VMP main window](docs/screenshots/main-window.jpg)

> A screenshot of the scientific/debug view (`3`, HUD + FPS/BPM) is not in the repository yet — the HUD did not appear in automated captures (see *Known limitations*).

## Key features

1. **Native audio decoding (`miniaudio`):** Fast decoding of `.mp3`, `.wav`, `.flac`, `.ogg` without an external `ffmpeg` (for `.m4a` analysis, a silent `ffmpeg` fallback is available; playback of `.m4a` is not supported by `pygame`, so unplayable or corrupt tracks are skipped automatically).
2. **Live ferrofluid organism (`FerrofluidSim`):**
   - 112×112 metaball simulation with 16 particles and glossy 3D obsidian shading, specular highlights, a Fresnel rim, Rosensweig spikes and a subtle inner bioluminescent core.
   - **Bass-driven shaping:** smooth morphing between 7 magnetic shapes (`dipole`, `trefoil`, `quad`, `star5`, `flower6`, `heart`, `crown`).
   - **Elastic dynamics and continuous peninsulas:** volume-preserving squash-and-stretch, core dancing, and 5 lobes with dedicated connecting necks that stretch into peninsulas during regular music without unwanted detachment. Jumps outside the ring (`leap!` / `lunge!`) are disabled (`BREAKOUT_ENABLED = False`); Flubber stays inside the ring.
   - **Rare selective splitting:** 2–4 droplets separate only rarely (with a long cooldown) on truly strong bass drops, powerful singing (chorus) or loud electric guitar — never during quiet spoken word or calm passages.
   - **Morph on track change (~5 s):** ~2.5 s before the end of a track, on automatic transitions and on `N`/`P`, the ferrofluid contracts into a droplet and randomly morphs into an octopus (`octopus`) or a robot (`robot`).
   - **Personal morphing in quiet passages (~2.5–3.3 s) + title-based theme:** during quiet passages the ferrofluid contracts into a droplet and morphs into one of **22** personal 3D shapes without geometry — 9 expressive faces/smileys (`smiley`, `happy_face`, `wink_face`, `love_face`, `cool_face`, `angry_face`, `sad_face`, `surprised_face`, `sleepy_face`), 12 characters (`flubber`, `robot`, `alien`, `monster_cute`, `monster_angry`, `skull`, `devil`, `ghost`, `cat`, `owl`, `cyclops`, `octopus`) and `heart` (universal EN/SK/CZ selection by title/artist, with a mood fallback; characters and faces blink) — then it flows back. On a sudden drop, the quiet-passage shape smoothly releases into dancing.
   - **Biological rhythm (60–180 BPM):** a slow mood cycle (`sleepy` → `curious` → `playful` → `wild`), tempo-synchronized asymmetric breathing with a deeper exhale after demanding passages, and curious continuous tendrils that reach out toward the dominant frequency.
3. **Music-reactive vocal satellites and voice ring:** when voice is detected (`220–3800 Hz`), an inner voice ring lights up and satellites drift off the edge of the ring. Their count follows the intensity of singing/chorus, their orbital speed is live (60–180 BPM + energy + a Kepler effect), with a beat-driven breathing of their orbit, light trails, and a cascading return when the voice fades.
4. **Rotating spectral rays:** a 64-band, 2048-point FFT ring with rotation speed following BPM, peak indicators, a progress arc and shockwaves on beats.
5. **`vmp.json` configuration and dynamic colors:**
   - All settings (`volume`, `muted`, `view_mode`, `shuffle`, `repeat_mode`, `bg_enabled`, `colors_from_background`, `last_track`) are saved in `vmp.json`.
   - With `"colors_from_background": true`, colors adapt automatically to the current background; with `false`, the original default colors are used (*Neo-Amber on Charcoal*).
6. **Fullscreen and unified UI:** Native DPI-aware desktop fullscreen (`F`, `F11`, `Alt+Enter`), 4 bottom-center display modes (`1..4` / `V`) including a debug mode (`FPS`, `BPM`, mood and ferrofluid state), and a `--viz-lowcpu` mode.

## Configuration (`vmp.json`)

The file `vmp.json` is created and updated automatically next to `vmp.py` / `vmp.exe`:

```json
{
  "volume": 0.85,
  "muted": false,
  "view_mode": 0,
  "shuffle": false,
  "repeat_mode": "off",
  "bg_enabled": true,
  "colors_from_background": true,
  "last_track": ""
}
```

## Controls

| Key | Action |
| --- | --- |
| `Space` | Pause / Resume |
| `N` / `P` | Next / Previous track |
| `←` / `→` | Seek `-5 s` / `+5 s` |
| `↑` / `↓` / mouse wheel | Volume |
| `M` | Mute / Unmute |
| `S` | Shuffle |
| `R` | Repeat (`OFF` / `ALL` / `ONE`) |
| `F` / `F11` / `Alt+Enter` | Fullscreen |
| `B` | Enable / disable backgrounds |
| `[` / `]` | Previous / next background |
| `C` | Colors from background (`ON` / `OFF (Default)`) |
| `V` / `1..4` | Switch UI view |
| `H` | Help |
| `Esc` / `Q` | Quit |

## Running and building the EXE

- **Run from source:** `.venv\Scripts\python.exe vmp.py` (optional flags: `--music-dir`, `--backgrounds`, `--viz-lowcpu`, `--shuffle`, `--repeat-all`, `--debug`).
- **Build a standalone `dist\vmp.exe`:** run `build.bat` (it prepares `.venv` automatically, checks the packages and bundles `vmp.ttf` and `vmp.png`).
- **Change history:** see `CHANGELOG.md`.

## Installation

Requirements: Windows, Python 3.11.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install pygame numpy mutagen miniaudio
```

Put tracks into the `music/` folder and backgrounds into `backgrounds/` (both next to `vmp.py`; they are not in the repository because they are listed in `.gitignore`).

## Technologies

- Python 3.11, `pygame` (window, graphics, playback), `numpy` (FFT and DSP), `miniaudio` (audio decoding), `mutagen` (metadata)
- Ferrofluid: custom metaball simulation and shading in NumPy/pygame, no GPU shaders
- Packaging: PyInstaller (`build.bat`)

## Known limitations

- **`.m4a` / AAC:** `pygame.mixer.music` cannot play it; such tracks are skipped automatically. Analyzing `.m4a` requires the optional `ffmpeg`.
- **Windows only:** fullscreen and DPI settings are designed for Windows (`SetProcessDPIAware`).
- **No automated tests:** the repository does not have unit tests yet; verification is done with `build.bat` and a headless import (`SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`).
- **Performance:** the ferrofluid render target is below ~10 ms per frame; on slower machines `--viz-lowcpu` helps.
- **Debug-mode screenshot** is not in the repository (the HUD did not appear in automated captures).

## License

No license has been chosen yet — the repository does not contain a `LICENSE` file. Without a license, the author retains all rights to the work.

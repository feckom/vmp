# VMP (Visualized Music Player) — Pravidlá a kontext projektu

## Komunikácia a pracovný postup
- Odpovedaj **po slovensky**, stručne a vecne.
- Pri väčších zmenách aktualizuj aj `CHANGELOG.md` (prípadne `README.md`).
- **Git (automaticky bez upozorňovania):**
  - Projekt je verzionovaný v lokálnom Git repozitári (`C:\Projects\Vmp\.git`).
  - **Pred každou zmenou kódu** skontroluj `git status` — ak sú v pracovnom adresári necommitnuté zmeny, najprv ich commitni ako zálohu/checkpoint pred úpravou.
  - **Po každej dokončenej a overenej zmene** automaticky commitni upravené súbory s jasnou commit správou.
- Nenechávaj v koreňovom priečinku `C:\Projects\Vmp` dočasné testovacie skripty ani obrázky.
- Prostredie: Windows, PowerShell 5.1 (používaj `;` namiesto `&&`), Python 3.11 vo virtuálnom prostredí `.venv\Scripts\python.exe`.

## Kľúčové súbory projektu
- `vmp.py` — hlavná aplikácia (modulárne triedy: `AudioEngine`, `BeatTracker`, `FerrofluidSim`, `Visualizer`, `BackgroundManager`, `UiRenderer`, `main()`).
- `vmp.json` — používateľská konfigurácia ukladaná vedľa `vmp.py` / `vmp.exe` (`volume`, `muted`, `view_mode`, `shuffle`, `repeat_mode`, `bg_enabled`, `colors_from_background`, `last_track`).
- `build.bat` — zostavenie samostatného `dist\vmp.exe` cez PyInstaller (pribaľuje `vmp.ttf`, `vmp.png`, `--collect-all pygame`, `--collect-all miniaudio`; podporuje `--no-pause`).
- `CHANGELOG.md` a `README.md` — história zmien a dokumentácia.

## Architektonické pravidlá (zachovať)
- **Audio bez `pydub` / externého `ffmpeg`:** dekódovanie ide natívne cez `miniaudio` (`.mp3`, `.wav`, `.flac`, `.ogg`; len `.m4a` má voliteľný tichý fallback cez `ffmpeg` pre analýzu). Prehrávanie ide cez `pygame.mixer.music`, ktorý `.m4a`/AAC neprehrá — nehrateľné či poškodené skladby sa automaticky preskočia.
- **Cesty:** `vmp.json`, `music/`, `backgrounds/` a `logs/` sa hľadajú vedľa `vmp.py` / `vmp.exe` (`paths.BASE_DIR`, `resolve_user_dir`), relatívna cesta v pracovnom adresári má prednosť, ak existuje.
- **Farby a `vmp.json`:**
  - `"colors_from_background": true` — dynamická HSV paleta z aktuálneho pozadia s plynulým prelínaním (`blend_palette`).
  - `"colors_from_background": false` — pôvodná štandardná paleta projektu (*Neo-Amber on Charcoal*: `bar_color=(212, 114, 22)`, `yellow=(245, 208, 66)`, `red=(255, 64, 48)`, `voice_base_color=(168, 170, 176)`).
  - Kláves `C` režim prepína za behu a ukladá do `vmp.json`.
- **Fullscreen:** natívny SDL2 desktop fullscreen (`pygame.FULLSCREEN | pygame.DOUBLEBUF`) + `SetProcessDPIAware()`, prepínaný `F`, `F11`, `Alt+Enter`, s čistením starých `VIDEORESIZE` udalostí.
- **UI:** zjednotený spodný centrovaný stĺpec (`bottom_text_margin_px = 42`, `bottom_text_margin_frac = 0.06`), 4 režimy zobrazenia (`1..4` / `V`), bez LRC textov, Sepia filtra a morfovania písmen.

## Pravidlá pre Ferrofluid & biologické správanie
- **Čisto hudobná a tempová reaktivita (60–180 BPM):** všetko správanie (otáčanie kruhu, dýchanie, nálada, panôžky, tvarovanie) reaguje výlučne na hudbu a tempo — **žiadna interakcia s kurzorom myši**.
- **Zriedkavé štiepenie a spojité polostrovy:**
  - Pásma (2048-bodové FFT): basy `28–105 Hz`, vokály `220–3800 Hz`, gitara/presence `900–4600 Hz`.
  - Pri bežnej hudbe, hovorenom slove a pokojných pasážach si ferrofluid drží súdržný tvar a vyťahuje sa do **spojitých polostrovov** (5 lalokov `1..5` + 5 dedikovaných spojovacích krčkov `6..10` bez oddeľovania).
  - Štiepenie 2–4 vyhradených kvapôčok (`11..15`) a ich elastický návrat sa spúšťa **len zriedkavo** (cooldown ~6,8–11,2 s + reset série) pri výrazných hudobných vrcholoch nad pomalým lokálnym priemerom: naozaj výrazné basy/drop, silný dlhší spev (refrén, nikdy tiché hovorené slovo) alebo silná elektrická gitara.
- **Satelity len pri hlase:** obiehajúce satelity sa rodia len pri detekcii vokálov (`voice_env > 0.24`), s dynamickým cieľovým počtom (0–20), živou rýchlosťou (60–180 BPM + energia + Keplerov efekt), beatovým nadýchnutím a svetelnými chvostíkmi.
- **Morfovanie pri zmene skladby (~5 s):** ~2,5 s pred koncom skladby, pri automatickom prechode aj pri `N`/`P` sa ferrofluid stiahne do guličky, premorfuje sa **náhodne na chobotnicu (`octopus`) alebo robota (`robot`)** (`TRACK_CHANGE_SHAPES`) a rozleje sa späť.
- **Osobné morfovanie v hluchých miestach (~2,5–3,3 s) + univerzálne tematické mapovanie názvov:** v hluchých miestach (`quiet`, s plynulým uvoľnením pri náhlom drope) sa ferrofluid stiahne do guličky, premorfuje do jedného z **22** osobných 2D-SDF tvarov **bez chladnej geometrie** (9 expresívnych tvárí/smajlíkov `smiley`, `happy_face`, `wink_face`, `love_face`, `cool_face`, `angry_face`, `sad_face`, `surprised_face`, `sleepy_face` + 12 postavičiek `flubber`, `robot`, `alien`, `monster_cute`, `monster_angry`, `skull`, `devil`, `ghost`, `cat`, `owl`, `cyclops`, `octopus` + `heart`) vybraného univerzálnym EN/SK/CZ slovníkom z `title + artist + filename` (bez hardcodovania konkrétnych skladieb, s náladovým fallbackom a *bag shuffle*) a rozleje sa späť.
- **Organický pohyb a 3D vzhľad:**
  - 112×112 metaball mriežka + ohraničené kupolovité výškové pole `h_dome` (bez „očných“ artefaktov v stredoch kvapiek) + jemné vnútorné bioluminiscentné jadro.
  - 7 magnetických tvarov pri basoch (`dipole`, `trefoil`, `quad`, `star5`, `flower6`, `heart`, `crown`) + objem zachovávajúci *squash-and-stretch*.
  - Biologické vrstvy: pomalá nálada (`sleepy` → `curious` → `playful` → `wild`), asymetrické dýchanie s únavou/vydýchaním po náročných pasážach (`_fatigue`), spojité dvojčlánkové zvedavé panôžky (`reaching`) bez oddeľovania kvapiek. Výskoky/natiahnutia mimo kruh (`leap!` / `lunge!`) sú **vypnuté** (`FerrofluidSim.BREAKOUT_ENABLED = False`, Flubber zostáva v kruhu); kód ostáva a dá sa zapnúť jedným flagom.

## Testovanie
- Headless overenie cez `.venv\Scripts\python.exe` s `SDL_VIDEODRIVER=dummy` a `SDL_AUDIODRIVER=dummy`.
- Cieľový výkon renderu `FerrofluidSim` je pod ~10 ms/snímku (aktuálne ~2,5 ms/snímku).

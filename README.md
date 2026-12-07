# Visualized Music Player (VMP)

Hudobný prehrávač v Pythone (`pygame` + `numpy` + `miniaudio`) so živou 3D ferrofluid simuláciou, ktorá sa správa ako biologický organizmus reagujúci výlučne na hudbu, frekvencie a tempo.

## Screenshoty

Hlavné okno (predvolený režim 1 — názov skladby a čas):

![Hlavné okno VMP](docs/screenshots/main-window.png)

> Screenshot scientific/debug režimu (`3`, HUD + FPS/BPM) zatiaľ nie je v repozitári — pri automatickom zachytení sa HUD nezobrazil (pozri *Známe obmedzenia*).

## Hlavné funkcie

1. **Natívne dekódovanie zvuku (`miniaudio`):** Rýchle dekódovanie `.mp3`, `.wav`, `.flac`, `.ogg` bez potreby externého `ffmpeg` (pre analýzu `.m4a` je k dispozícii tichý fallback cez `ffmpeg`; samotné prehrávanie `.m4a` `pygame` nepodporuje, takže nehrateľné alebo poškodené skladby sa automaticky preskočia).
2. **Živý Ferrofluid organizmus (`FerrofluidSim`):**
   - 112×112 metaball simulácia s 16 časticami a lesklým 3D obsidian shadingom, zrkadlovými odleskami, Fresnelovým okrajom, Rosensweigovými ostňami a jemným vnútorným bioluminiscentným jadrom.
   - **Tvarovanie pri basoch:** plynulý prechod medzi 7 magnetickými tvarmi (`dipole`, `trefoil`, `quad`, `star5`, `flower6`, `heart`, `crown`).
   - **Elastická dynamika a spojité polostrovy:** objem zachovávajúce naťahovanie a splošťovanie (*squash-and-stretch*), tanec jadra a 5 lalokov s vlastnými spojovacími krčkami, ktoré sa pri bežnej hudbe plynulo vyťahujú do polostrovov bez nechceného oddeľovania. Výskoky mimo kruh (`leap!` / `lunge!`) sú vypnuté (`BREAKOUT_ENABLED = False`), Flubber zostáva v kruhu.
   - **Zriedkavé selektívne štiepenie:** oddelenie 2–4 guličiek nastáva iba zriedkavo (s dlhým cooldownom) pri naozaj výrazných basových dropoch, silnom speve (refrén) alebo silnej elektrickej gitare — nikdy pri tichom hovorenom slove či pokojných pasážach.
   - **Morfovanie pri zmene skladby (~5 s):** ~2,5 s pred koncom skladby, pri automatickom prechode aj pri `N`/`P` sa ferrofluid stiahne do guličky a premení sa náhodne na chobotnicu (`octopus`) alebo robota (`robot`).
   - **Osobné morfovanie v hluchých miestach (~2,5–3,3 s) + téma podľa názvu:** počas hluchých pasáží sa ferrofluid stiahne do guličky, premorfuje do jedného z **22** osobných 3D tvarov bez geometrie — 9 expresívnych tvárí/smajlíkov (`smiley`, `happy_face`, `wink_face`, `love_face`, `cool_face`, `angry_face`, `sad_face`, `surprised_face`, `sleepy_face`), 12 postavičiek (`flubber`, `robot`, `alien`, `monster_cute`, `monster_angry`, `skull`, `devil`, `ghost`, `cat`, `owl`, `cyclops`, `octopus`) a `heart` (univerzálny EN/SK/CZ výber podľa názvu/interpreta + náladový fallback; postavičky a tváre žmurkajú) — a potom sa rozleje späť (pri náhlom drope sa hlucho-miestny tvar plynulo uvoľní do tanca).
   - **Biologický rytmus (60–180 BPM):** pomalá nálada (`sleepy` → `curious` → `playful` → `wild`), tempo-synchronizované asymetrické dýchanie s hlbším vydýchaním po náročných pasážach a zvedavé spojité panôžky naťahujúce sa za dominantnou frekvenciou.
3. **Hudobne-reaktívne vokálne satelity a hlasový prstenec:** Pri detekcii hlasu (`220–3800 Hz`) sa rozsvieti vnútorný hlasový kruh a z okraja prstenca vyplávajú satelity s dynamickým počtom podľa intenzity spevu/refrénu, živou obežnou rýchlosťou (60–180 BPM + energia + Keplerov efekt), beatovým nadýchnutím dráhy, svetelnými chvostíkmi a kaskádovým návratom pri utíchnutí hlasu.
4. **Rotujúce spektrálne lúče:** 64-pásmový 2048-bodový FFT kruh s plynulou rýchlosťou rotácie podľa BPM, peak indikátormi, progress oblúkom a rázovými vlnami pri beatoch.
5. **Konfigurácia `vmp.json` a dynamické farby:**
   - Všetky nastavenia (`volume`, `muted`, `view_mode`, `shuffle`, `repeat_mode`, `bg_enabled`, `colors_from_background`, `last_track`) sa ukladajú do `vmp.json`.
   - Pri `"colors_from_background": true` sa farby automaticky prispôsobujú aktuálnemu pozadiu; pri `false` sa používajú pôvodné štandardné farby (*Neo-Amber on Charcoal*).
6. **Fullscreen a zjednotené UI:** Natívny DPI-aware desktop fullscreen (`F`, `F11`, `Alt+Enter`), 4 režimy spodného centrovaného zobrazenia (`1..4` / `V`) vrátane debug režimu (`FPS`, `BPM`, nálada a stav ferrofluidu) a režim `--viz-lowcpu`.

## Konfigurácia (`vmp.json`)

Súbor `vmp.json` sa automaticky vytvorí a aktualizuje vedľa `vmp.py` / `vmp.exe`:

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

## Ovládanie

| Kláves | Akcia |
| --- | --- |
| `Space` | Pauza / Pokračovať |
| `N` / `P` | Ďalšia / Predošlá skladba |
| `←` / `→` | Posun `-5 s` / `+5 s` |
| `↑` / `↓` / koliesko | Hlasitosť |
| `M` | Stlmiť / Zapnúť zvuk |
| `S` | Shuffle |
| `R` | Repeat (`OFF` / `ALL` / `ONE`) |
| `F` / `F11` / `Alt+Enter` | Fullscreen |
| `B` | Zapnúť / vypnúť pozadia |
| `[` / `]` | Predošlé / ďalšie pozadie |
| `C` | Farby z pozadia (`ON` / `OFF (Default)`) |
| `V` / `1..4` | Prepínanie zobrazenia UI |
| `H` | Nápoveda |
| `Esc` / `Q` | Ukončiť |

## Spustenie a zostavenie EXE

- **Spustenie zo zdrojového kódu:** `.venv\Scripts\python.exe vmp.py` (voliteľné prepínače: `--music-dir`, `--backgrounds`, `--viz-lowcpu`, `--shuffle`, `--repeat-all`, `--debug`).
- **Zostavenie samostatného `dist\vmp.exe`:** spusti `build.bat` (automaticky pripraví `.venv`, overí balíky a pribalí `vmp.ttf` a `vmp.png`).
- **História zmien:** pozri `CHANGELOG.md`.

## Inštalácia

Požiadavky: Windows, Python 3.11.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install pygame numpy mutagen miniaudio
```

Skladby vkladaj do priečinka `music/` a pozadia do `backgrounds/` (oba sú vedľa `vmp.py`; v repozitári nie sú, pretože sú v `.gitignore`).

## Technológie

- Python 3.11, `pygame` (okno, grafika, prehrávanie), `numpy` (FFT a DSP), `miniaudio` (dekódovanie zvuku), `mutagen` (metadáta)
- Ferrofluid: vlastná metaball simulácia a shading v NumPy/pygame, bez GPU shaderov
- Balenie: PyInstaller (`build.bat`)

## Známe obmedzenia

- **`.m4a` / AAC:** `pygame.mixer.music` ho neprehrá; takéto skladby sa automaticky preskočia. Analýza `.m4a` potrebuje voliteľný `ffmpeg`.
- **Iba Windows:** fullscreen a DPI nastavenia sú navrhnuté pre Windows (`SetProcessDPIAware`).
- **Bez automatizovaných testov:** repozitár zatiaľ nemá unit testy; overenie prebieha `build.bat` a headless importom (`SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`).
- **Výkon:** cieľ renderu ferrofluidu je pod ~10 ms na snímku; na slabších zariadeniach pomôže `--viz-lowcpu`.
- **Screenshot debug režimu** nie je v repozitári (HUD sa pri automatickom zachytení nezobrazil).

## Licencia

Licencia zatiaľ nie je určená — repozitár neobsahuje súbor `LICENSE`. Bez licencie si práva k dielu vyhradzuje autor.

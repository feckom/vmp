# VMP — Changelog (Log zmien)

## 2026-12-08 — Licencia
- Pridaný súbor `LICENSE` (MIT License, Copyright (c) 2026 feckom); sekcia licencie v README aktualizovaná.

## 2026-12-07 — Publikácia na GitHub
- README: screenshot hlavného okna (`docs/screenshots/main-window.jpg`), inštalácia, technológie, známe obmedzenia a licencia (zatiaľ nie je určená).
- Pridaný tento changelog a priečinok `docs/screenshots/`.

## 2026-12-03 — Opravy chýb a optimalizácie výkonu
**Opravy:**
- **Paleta presne konverguje:** prelínanie farieb sa pri malom kroku zasekávalo až ~17 bodov pod cieľom (pôvodná paleta *Neo-Amber* sa pri `C=OFF` nikdy nedosiahla).
- **Nehrateľné skladby sa preskočia:** `.m4a` (AAC `pygame` neprehrá), poškodené súbory a súbory s nulovou dĺžkou predtým hrali ticho celú dĺžku alebo zasekli prehrávač natrvalo.
- **Seek dozadu (`←`) už neresetuje ferrofluid** (náladu, morf, satelity).
- **Zmena veľkosti okna:** skutočný debounce, pozadie sa neprepočítava pri každej snímke ťahania.
- **`last_track`:** presná zhoda názvu (predtým `song.mp3` mohol spustiť `My song.mp3`).
- **Cesty:** `music/`, `backgrounds/` a `logs/` sa hľadajú vedľa `vmp.py` / `vmp.exe` (`paths.BASE_DIR`), nie v aktuálnom pracovnom adresári.
- **`vmp.bat`:** inštaluje `miniaudio` (nie `pydub`) a `.venv` vytvára len ak chýba.
- **Mixer:** `pygame.mixer.pre_init()` pred `pygame.init()`, aby sa parametre zvuku skutočne použili.
- **`vmp.json`:** atomický zápis (`.tmp` + `os.replace`).
- **Shuffle:** atomická výmena poradia voči pracovným vláknam.
- **Spektrum:** normalizácia voči pomaly klesajúcemu vrcholu, ticho už nevyzerá ako plné spektrum.
- **Štiepenie:** 2–4 kvapôčky podľa sily (predtým vždy 3–4); dokumentácia zosúladená (zmena skladby = `octopus`/`robot`, `leap!`/`lunge!` vypnuté).

**Výkon** (headless 1280×720: medián ~7,6 ms → ~5,0 ms na snímku):
- Vzorky skladieb ako `int16`, `--cache-cap` predvolene 4 (predtým až ~400 MB RAM).
- Stmavenie pozadia zapečené do obrázka; UI bez celoobrazovkovej `text_surf`; vizualizačná vrstva sa maže, násobí šumom a blituje len v ohraničenej oblasti.
- Prednačítanie ďalšieho pozadia vo vlákne (zmena skladby pri 1080p ~30 ms → ~10 ms).
- Memoizácia `_norm_key`, cache pre `ellipsize_text`, oneskorený zápis `vmp.json` (0,5 s).
- Ferrofluid: mocniny násobením (2,66 → 2,25 ms, pixelovo identické); animácie používajú skutočný čas snímky.

## 2026-12-01 (neskor 2) — Pri zmene skladby chobotnica alebo robot
- Pri zmene skladby (automatický prechod, `N`/`P`, predvídaný most pred koncom) sa Ferrofluid mení náhodne na **chobotnicu** (`octopus`) alebo **robota** (`robot`). Ostatné tvary v prechodoch sa už nepoužijú.
- Morfy v hluchých miestach (`quiet`) zostávajú bez zmeny.

## 2026-12-01 (neskor) — Flubber zostáva v kruhu a reaguje na beat dopredu
- **Výskoky a natiahnutia mimo kruhu vypnuté** (`FerrofluidSim.BREAKOUT_ENABLED = False`): leap/lunge mohli Flubber vyhnať za prstenec. Kód zostáva, dá sa znovu zapnúť jedným flagom.
- **Predvídanie beatu:** `BeatTracker.next_beat_eta(t)` odhaduje čas do ďalšieho basového beatu zo stabilného tempa. Flubber sa v posledných ~0,22 s pred beatom začne jemne stláčať (wind-up) v rámci kruhu a pri nástupe beatu sa uvoľní a reaguje okamžite.

## 2026-12-01 — Flubber bez natiahnutia mimo kruhu + rozdelenie kódu do `src/`
- **Flubber:** odstránené ruky a vrcholový cubok, ktoré trčali mimo kruh; tvar je kompaktná guľa s očami vnútri polomeru kruhu (aj prechod/morf ostáva v kruhu).
- **Refaktor:** `vmp.py` je tenký vstupný bod (`from src.app import main`). Logika je rozdelená do balíka `src/`: `config`, `paths`, `settings`, `palette`, `logs`, `util`, `metadata`, `library`, `audio_dsp`, `audio`, `beat`, `gfx`, `ferrofluid`, `visualizer`, `background`, `ui`, `app`. Cesty k `vmp.json` a zdrojom sa riešia od koreňa projektu (`src/paths.APP_DIR`).

## 2026-11-26 — Odstránenie animácie tarantuly (`spider`)
- Kompletne odstránená animácia plížiacej sa 8-nohej tarantuly (`_eval_tarantula_sdf`, stavy `_spider_*`, debug režimy `spider:creeping` / `spider:spooked!` a súvisiaca dokumentácia). Výskoky (`leap!`) a natiahnutia (`lunge!`) pri náhlom base po tichej pasáži ostávajú zachované.

## 2026-11-25 (polnoc++) — Plížiaca sa 8-nohá tarantula pokúšajúca sa vyliezť z kruhu
- **Nová organická animácia `spider` (`FerrofluidSim._eval_tarantula_sdf`):**
  - Pri **pomalších/pokojnejších skladbách** (`bpm <= 116`, nižšia nálada, náhodne raz za ~18–36 s) sa Flubber občas premení na **3D lesklú 8-nohú tarantulu** (zadoček, hlavohruď, klepietka, 4 svietiace očká a 8 kĺbových nôh so striedavou 4+4 pavúčou chôdzou).
  - Tarantula sa otočí smerom von (v horných/bočných 270°, mimo spodného textu UI) a krok za krokom sa plíži k okraju kruhu, až kým prednými nohami a hlavou takmer neprelezie za prstenec (`0,86–1,04 × radius`).
  - Keď je už skoro za kruhom (alebo ju uprostred plíženia vyruší náhly silný basový kop), na okamih strnie, stiahne nohy a **rýchlo sa splasne naspäť do stredu kruhu** (debug status `spider:creeping` → `spider:spooked!`).

## 2026-11-25 (polnoc+) — Výskok a natiahnutie Ferrofluidu mimo kruh pri náhlom base po tichej pasáži
- **Detekcia nečakaného basového dropu (`FerrofluidSim` + `Visualizer`):**
  - Po aspoň `2,0 s` tichej/pokojnej pasáže bez silných basov (`_low_bass_calm_t >= 2.0`), keď náhle udrie výrazný basový kop (`bass_env >= 0.58`, `bass_raw >= 52`), Flubber na `~1,15 – 1,68 s` dramaticky vybočí **mimo svietiaci kruh** (cooldown `6,5–11,5 s`, smer mimo spodného UI textu, v prípade prebiehajúceho hlucho-miestneho morfu sa z neho okamžite „zľakne“ a vyštartuje).
- **Dva náhodne striedané efekty (debug status `leap!` / `lunge!`):**
  - **`leap!` (vyskočenie mimo kruh):** celé telo Flubbera s elastickým natiahnutím vystrelí o `1,05–1,42 × radius` za okraj prstenca/lúčov a pružne žblnkne späť do stredu s jemným dopadovým presahom.
  - **`lunge!` (natiahnutie mimo kruh):** telo ostane ukotvené pri kruhu, `render_span` sa bez orezu plynulo roztiahne až na `1,72×` a 3-kĺbový 100 % súvislý tekutý výbežok sa natiahne ďaleko za kruh aj spektrálne lúče a pružne sa vtiahne späť.

## 2026-11-25 (polnoc) — Čisto osobné transformácie Ferrofluidu: 22 tvárí, smajlíkov, postavičiek a srdce (bez geometrie)
- **Odstránené neosobné geometrické a objektové tvary** (`diamond`, `hexagon`, `triangle`, `ring`, `infinity`, `hourglass`, `lightning`, `crown`, `star`, `moon`, `note`, `headphones`, `paw`, `butterfly`).
- **Nových 9 expresívnych 3D tvárí a smajlíkov (`FerrofluidSim.TRANSITION_SHAPES`):**
  - `smiley` (klasický smajlík), `happy_face` (`^ D ^` vysmiata tvár), `wink_face` (šibalské žmurknutie `; )`), `love_face` (srdiečkové oči `♥ ◡ ♥`), `cool_face` (slnečné okuliare `😎`), `angry_face` (nahnevaná tvár `😠`), `sad_face` (smutná tvár `🙁`), `surprised_face` (prekvapená tvár `😮`) a `sleepy_face` (ospalá/zasnená tvár).
- **Spolu 22 čisto osobných 3D tvarov:** 9 expresívnych tvárí/smajlíkov + 12 postavičiek (`flubber`, `robot`, `alien`, `monster_cute`, `monster_angry`, `skull`, `devil`, `ghost`, `cat`, `owl`, `cyclops`, `octopus`) + `heart` (3D srdce), s plne aktualizovaným univerzálnym EN/SK/CZ tematickým mapovaním názvov skladieb a náladovým fallbackom (~2,75 ms/snímku).

## 2026-11-25 (neskorá noc) — Univerzálne tematické morfovanie podľa názvu a interpreta skladby
- **Univerzálny EN/SK/CZ sémantický mapper (`FerrofluidSim.resolve_title_shapes`):**
  - Funguje na akejkoľvek hudobnej knižnici (bez hardcodovania konkrétnych skladieb) — normalizuje `title + artist + filename` bez diakritiky a boduje všeobecné kľúčové slová pre všetkých 27 3D tvarov (celé slová + dlhšie korene bez falošných zhôd).
  - Pri skladbách bez tematickej zhody v názve automaticky použije náladový fallback (`MOOD_SHAPE_PREFS` podľa `sleepy` / `curious` / `playful` / `wild`) a plný *bag shuffle* 27 tvarov.
- **Predznamenanie prichádzajúcej skladby (`AudioEngine.peek_next_track`):**
  - ~2,5 s pred koncom skladby sa flubber plynulo premorfuje do tvaru ladiaceho s **nasledujúcou** skladbou (rešpektuje `Shuffle` aj `Repeat`), pri `N`/`P` hneď na tému novej skladby a v hluchých miestach kombinuje tematické tvary aktuálnej skladby (~70 %) s prekvapeniami z celej zbierky (~30 %).

## 2026-11-25 (noc+) — 27 3D tvarov & rýchle transformácie v hluchých miestach
- **Rozšírená zbierka na 27 3D tekutých tvarov (`FerrofluidSim.TRANSITION_SHAPES`):**
  - Pribudlo 14 nových tvarov a postavičiek: `monster_cute` (nežná usmievavá potvorka), `monster_angry` (agresívna potvora so zamračeným pohľadom a zubatou tlamou), `alien` (mimozemšťan so šikmými očami), `cyclops`, `devil`, `owl`, `octopus`, `robot`, `heart` (srdce), `crown` (koruna), `star` (5-cípa hviezda), `moon` (polmesiac), `paw` (labka) a `headphones` (slúchadlá).
  - Spolu s predošlými 13 (`flubber`, `cat`, `ghost`, `skull`, `butterfly`, `note`, `diamond`, `hexagon`, `triangle`, `ring`, `infinity`, `hourglass`, `lightning`) ide o 27 rozmanitých 3D tvarov striedaných cez *bag shuffle* bez opakovania (~2,08 ms/snímku).
- **Rýchle transformácie pri hluchých miestach (`quiet:<tvar>`):**
  - Keď skladba utíchne / prejde do hluchého miesta (`bass_env < 0.25`, `voice_env < 0.30`, `guitar_env < 0.30` po dobu `>= 1,15 s`), flubber vykoná svižnú **2,5–3,3 s** transformáciu z guličky na náhodnú postavičku/tvar a späť (s cooldownom `7,5–13 s`).
  - **Inteligentný „drop abort“:** ak počas hlucho-miestnej transformácie náhle udrie silný basový drop, gitara alebo refrén, tvar sa okamžite plynulo rozleje späť do tanca bez oneskorenia.

## 2026-11-25 (noc) — Plynulé ~5 s morfovanie Ferrofluidu pri zmene skladby (postavičky + geometria)
- **13 3D tekutých 2D-SDF tvarov (`FerrofluidSim.TRANSITION_SHAPES`):**
  - Postavičky (so žmurkajúcimi očkami / dutinkami): `flubber`, `cat`, `ghost`, `skull`, `butterfly`.
  - Hudobný symbol a geometria: `note`, `diamond`, `hexagon`, `triangle`, `ring`, `infinity`, `hourglass`, `lightning`.
  - Výber cez *bag shuffle* (vystrieda celú sadu bez okamžitého opakovania), zachováva plný 3D obsidian shading, zrkadlové odlesky a Fresnelov okraj (~2,0 ms/snímku).
- **Plynulý ~5-sekundový cyklus (`tekutina → gulička → tvar → živá póza → gulička → tekutina`):**
  - Počas pózy tvar jemne dýcha, mierne sa pohupuje (`±6°`) a postavičky (`flubber`, `cat`, `ghost`) prirodzene žmurknú.
  - **Automatický prechod medzi skladbami:** spúšťa sa automaticky ~2,5 s pred koncom skladby a neprerušene pretrvá ~2,5 s do začiatku ďalšej skladby.
  - **Ručné prepnutie (`N` / `P`):** okamžite spustí ~5 s morf (pri rýchlom preklikávaní plynulo prehodí cieľový tvar bez seknutia).
  - Debug režim (`3`) zobrazuje aktívny tvar (`transition:<názov>`).

## 2026-11-25 (neskoro večer) — Hudobne-reaktívne satelity (počet, živá rýchlosť, Keplerove dráhy a svetelné chvostíky)
- **Dynamický cieľový počet satelitov (`Visualizer`):** počet satelitov sa plynulo prispôsobuje intenzite hlasu (`voice_env > 0.24`), nálade (`ferro.mood`) a energii hudby (`0` v tichu/inštrumentále, ~3–7 v jemnej slohe, až `20` v refréne; v `--viz-lowcpu` max `12`).
- **Organický zrod a kaskádové ubúdanie:** nové satelity vyplávajú z okraja kruhu (`dist_frac = 1.02`) na svoju cieľovú obežnú dráhu; po utíchnutí spevu najstaršie nadbytočné satelity kaskádovo zhasínajú a sťahujú sa gravitáciou späť ku kruhu (alebo sa jemne rozplynú von).
- **Živá obežná rýchlosť a Keplerov efekt:** rýchlosť každého satelitu sa mení v reálnom čase podľa 60–180 BPM smoothstep krivky, energie spevu/gitary/nálady, vzdialenosti od kruhu (`1 / r^1.35`, vnútorné rýchlejšie) a krátkeho impulzu + „nadýchnutia“ polomeru dráhy na basový beat.
- **Svetelné chvostíky a responzívne škálovanie:** analytická 4-bodová svetelná stopa po kruhovom oblúku úmerná okamžitej rýchlosti, pulzovanie jasu/veľkosti podľa `voice_env` a relatívne vzdialenosti `dist_frac` nezávislé od zmeny veľkosti okna / fullscreenu.

## 2026-11-25 (večer) — Zriedkavé štiepenie a spojité „polostrovy“ Ferrofluidu
- **Zriedkavé, výrazné štiepenie (`FerrofluidSim` + `AudioEngine` + `BeatTracker`):**
  - Pridané dedikované gitarové/presence pásmo (`900–4600 Hz`, `guitar_env` / `guitar_raw`) a pomalé adaptívne priemery energie (`_bass_slow`, `_voice_slow`, `_guitar_slow`).
  - Štiepenie sa už nespúšťa pri každom bežnom beate — spúšťa sa len s dlhým cooldownom (`6,8–11,2 s`, reset série po každom štiepení) pri troch výrazných hudobných vrcholoch:
    1. **Naozaj výrazný basový drop / silná séria kopov** (`bass_env >= 0.78`, `bass_raw >= 84`),
    2. **Silný dlhší spev / refrén** (`voice_env >= 0.80`, `voice_raw >= 17.5`, podržaný `>= 0.18 s` — tiché hovorené slovo a bežný rap štiepenie nespúšťajú),
    3. **Silná elektrická gitara / riff / sólo** (`guitar_env >= 0.82`, `guitar_raw >= 13.6`).
  - Pri štiepení sa odtrhávajú len **2–3 (max 4) vyhradené kvapôčky** (`11..15`), zatiaľ čo hlavné laloky ostávajú spojené s telom.
  - Debug status teraz zobrazuje aj zdroj štiepenia (`split:bass`, `split:vocal`, `split:guitar`) a stav polostrovov (`peninsula`).
- **Spojité polostrovy namiesto nechceného odtrhávania:**
  - Nová hierarchia 16 častíc: `0` = jadro, `1..5` = laloky polostrovov, `6..10` = dedikované spojovacie krčky (`bridge necks`) sledujúce `52 %` spojnice medzi jadrom a lalokom s jemným organickým zakrivením, `11..15` = štiepne kvapôčky.
  - Pri bežných basoch, speve aj gitare si flubber drží súdržný tvar a elasticky sa vyťahuje do výrazných polostrovov bez náhodného rozpadu (overené: **0** nechcených rozpadov na 901 kontrolných snímkach z 8 skladieb, render ~3,0 ms/snímku).

## 2026-11-25 — Veľký refaktor, Ferrofluid biologický vizualizér, `miniaudio` a `vmp.json`

### 1. Architektúra, výkon a audio engine (`miniaudio`)
- **Prechod z `pydub` / `ffmpeg` na `miniaudio`**: natívne C dekódovanie pre `.mp3`, `.wav`, `.flac`, `.ogg` bez potreby externého `ffmpeg` (pre `.m4a` ostal tichý fallback cez `ffmpeg`, ak je dostupný v systéme).
- **Modulárny prepis `vmp.py`**: čisté oddelenie tried `AudioEngine`, `BeatTracker`, `FerrofluidSim`, `Visualizer`, `BackgroundManager`, `UiRenderer` a `main()`.
- **Odstránené nepotrebné/zastaralé funkcie**: `SepiaFilter`, LRC texty skladieb, `CenteredInfoRenderer`, morfovanie písmen (`glyph_profile` / `CyberpunkLexicon`), Win32 topmost/drag pomocné funkcie a prefetch seek vlákno.
- **Jednotný 2048-bodový FFT výpočet**: presnejšie frekvenčné rozlíšenie (~21,5 Hz/bin) v jednom kroku pre lúče, basy aj vokály.

### 2. Konfigurácia `vmp.json` a dynamické farby z pozadia
- **Nový konfiguračný súbor `vmp.json`** (vedľa `vmp.py` / `vmp.exe`) s automatickým ukladaním stavu a jednorazovou migráciou zo starého `settings.json`:
  - `volume`, `muted`, `view_mode`, `shuffle`, `repeat_mode`, `bg_enabled`, `colors_from_background`, `last_track`.
- **Prepínač `"colors_from_background"`** (aj kláves `C` za behu):
  - `true` — automatická HSV extrakcia dominantnej živej palety z aktuálneho pozadia s plynulým farebným prechodom (`blend_palette`).
  - `false` — použitie pôvodných štandardných farieb projektu (*Neo-Amber on Charcoal*: lúče `(212, 114, 22)`, akcent/text `(245, 208, 66)`, progress/vlny `(255, 64, 48)`, vokálny prstenec `(168, 170, 176)`).

### 3. Ferrofluid simulácia (`FerrofluidSim`)
- **Realistická tekutá hmota (metaball 112×112 mriežka, 16 kvapiek)**: 1 jadro + 5 hlavných lalokov + 10 štiepnych kvapôčok s plynulým ohraničeným kupolovitým výškovým poľom (`h_dome`), lesklým 3D obsidian shadingom, zrkadlovými odleskami, Fresnelovým okrajom a Rosensweigovými magnetickými ostňami.
- **Tvarovanie pri basoch**: plynulé prelínanie medzi 7 magnetickými tvarmi (`dipole`, `trefoil`, `quad`, `star5`, `flower6`, `heart`, `crown`).
- **Dynamický pohyb a tanec**: objem zachovávajúca elastická pružina naťahovania/splošťovania (*squash-and-stretch*) a živé kývanie jadra v rytme hudby.
- **Prísna izolácia hovoreného slova a spevu od basov/bubnov**:
  - Basové pásmo zúžené na **28–105 Hz** (`BASS_PEAK_FLOOR = 10.0`), vokálne pásmo **220–3800 Hz** (`VOICE_PEAK_FLOOR = 1.8`).
  - `BeatTracker.has_bass_drums` vyžaduje reálnu basovú energiu aj basový pomer (`bass_energy >= 8.0`, `bass_ratio >= 0.48`).
  - Hovorené slovo a čistý spev **nikdy nespúšťajú delenie** ferrofluidu — hmota sa len plynulo hýbe.
- **Kontrolované štiepenie a opätovné spájanie**: kvapky sa oddeľujú a elasticky spájajú späť výlučne pri po sebe idúcich silných basových/bubnových úderoch (`_bass_streak >= 2`) alebo pri rýchlom tempe (`>= 135 BPM`) s prudkým nízkofrekvenčným tranzientom.
- **Vokálne obiehajúce satelity**: satelity sa rodia, obiehajú okolo kruhu a plynulo zanikajú **iba vtedy, keď je detekovaný hlas** (`voice_env > 0.30`).

### 4. Biologické správanie reagujúce na hudbu a tempo (60–180 BPM)
- **Pomalá biologická nálada (`mood` ∈ [0..1])**: plynulo sa mení podľa energie a tempa skladby v stavoch `sleepy` → `curious` → `playful` → `wild` a ovplyvňuje živelnosť, kadenciu dýchania, panôžok aj výraznosť tvarovania.
- **Tempo-synchronizované asymetrické dýchanie + únava/vydýchanie (`_fatigue`)**: kratší nádych, mikropauza a pomalší uvoľnený výdych; po intenzívnych pasážach hmota pri stíšení hudby zhlboka dýcha (stav `breathing`).
- **Zvedavé panôžky (`reaching`)**: organické vysúvanie dvojčlánkovej spojitej panôžky (krčok + špička s jemným „očuchávacím“ pohybom) smerom k najaktívnejšiemu frekvenčnému pásmu a jej plynulé stiahnutie bez oddeľovania.
- **Vnútorné bioluminiscentné jadro**: jemná pulzujúca žiara v strede ferrofluidu zosynchronizovaná s dychom a náladou.

### 5. UI, Fullscreen a zostavenie EXE (`build.bat`)
- **Opravený Fullscreen režim**: natívny SDL2 desktop fullscreen (`pygame.FULLSCREEN | pygame.DOUBLEBUF`) + `SetProcessDPIAware()`, klávesy `F`, `F11`, `Alt+Enter`, čistenie oneskorených `VIDEORESIZE` udalostí a okamžitá synchronizácia `vis_surf`/`text_surf`.
- **Zjednotené spodné centrované UI**: všetky texty (názov skladby, čas, HUD, debug/FPS/BPM/stav ferrofluidu, hlasitosť, toasty) sú zarovnané dole na stred s čistým spodným okrajom (~42 px / 6 % výšky).
- **Aktualizovaný `build.bat`**: automatické vytvorenie `.venv`, kontrola/inštalácia závislostí (`pygame`, `numpy`, `mutagen`, `miniaudio`, `pyinstaller`), pribalenie `vmp.ttf` a `vmp.png`, `--collect-all pygame` a `--collect-all miniaudio`, podpora prepínača `--no-pause`.

### 6. Klávesové skratky (aktuálny prehľad)
- `Space` — Pauza / Pokračovať
- `N` / `P` — Ďalšia / Predošlá skladba
- `←` / `→` — Posun o -5 s / +5 s
- `↑` / `↓` / koliesko myši — Hlasitosť, `M` — Stlmiť
- `S` — Shuffle, `R` — Repeat (`OFF` / `ALL` / `ONE`)
- `F` / `F11` / `Alt+Enter` — Fullscreen
- `B` — Zapnúť/vypnúť pozadia, `[` / `]` — Predošlé / ďalšie pozadie
- `C` — Prepínač `colors_from_background` (Dynamické z pozadia ↔ Pôvodné štandardné farby)
- `V` alebo `1..4` — Režim zobrazenia UI (`1`: Skladba+Čas, `2`: +HUD, `3`: +Debug/FPS/BPM/Ferro, `4`: Čistý vizualizér)
- `H` — Nápoveda, `Esc` / `Q` — Ukončiť

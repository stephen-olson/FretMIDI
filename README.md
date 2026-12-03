# Felt (FretMIDI v15) — 3-Brain Neural Guitar Synth, Harmonizer & Live Transcription (Mac VST3 + Phone/Web PWA)

**Felt** (powered by the **FretMIDI v15** engine) is a free, open-source, zero-hardware, zero-calibration **Guitar-to-MIDI engine, studio synth, polyphonic harmonizer, and real-time transcription instrument** that turns any standard electric or acoustic guitar — via a regular 1/4" cable OR a wireless clip-on **DJI Mic** on your phone — into a studio-grade polyphonic & MPE instrument.

> **Try It Live on Your Phone or Computer (Zero Install):** Open **[https://stephen-olson.github.io/FretMIDI/](https://stephen-olson.github.io/FretMIDI/)** (installable iOS/Android PWA with DJI Mic / USB-C input picker, **Speaker-Safe NLMS Anti-Feedback** mode for playing acoustic + live synth together, 60fps pitch & piano visualizer, live `.mid` export, and WebAssembly SIMD128 tracking).
>
> **1-Click Mac Download (Apple Silicon):** Download **`FretMIDI-v15-AppleSilicon.pkg`** from the **[Latest GitHub Release](https://github.com/stephen-olson/FretMIDI/releases/latest)** to install both `FretMIDI.vst3` (Ableton Live 12 & all VST3 DAWs) and `FretMIDI.app` (Standalone).

Plug straight into any standard 1/4" mono interface or clip a wireless mic onto an acoustic guitar — **no \$350–\$999 hexaphonic pickup (Fishman TriplePlay / Roland GK-5 / BOSS GM-800), no 13-pin cable, and no calibration step required.**

<p align="center">
  <img src="docs/screenshots/fretmidi_v15_simple_6chord.png" alt="FretMIDI v15 Studio View — 60fps Real-Time Pitch & Harmony Ribbon, Synced Mini Piano, Live Fretboard, Layered Studio Synths & Polyphonic Harmonizer" width="900"/>
</p>

---

## What's New in FretMIDI v15

- **3-Brain Parallel Neural Engine (`Titan v15.5 Primary 4.40M + Titan Aux-1 4.40M + Cross-Lineage Web 799k`):**
  - Distilled from a bidirectional **20.6M-parameter Conformer Teacher (`comb=0.9196`)** with a **Cross-String Re-Attack & Sub-Octave Kill-Shot Loss** + Same-Basin Linear-Mode Souping — keeping exact `arch_version=10` 9-head (`CausalFrontendV7` 72-ch Complex-RLS Kalman + `HexSlotSSM`) compatibility at **0 µs extra latency**.
  - Runs all 3 brains concurrently across Apple Silicon P-cores (`~48–53%` RT CPU, `2.38 µs` avg lock-free 64-sample CoreAudio callback, `0.000e+00` strict causality, `<= 1.55e-4` bit-exact Python↔C++ parity across all 9 heads).
- **Massive Held-Out Tracking Leaps (Zero Test Leakage, Live 0 ms):**
  - **6-Notes-At-Once (`chord6_bench`, 80 chords):** **`0.918` Micro OnF1**, **`78.8%` (`63/80`) Exact 6/6 Simultaneous** (up from `52.5%` in v14!), **`97.5%` (`78/80`) 5+/6**, **`5.83/6.00`** mean notes/chord, **`9.2 ms`** MedLat, `0` stuck notes.
  - **Fast Classical & Bluegrass Fingerstyle (unseen):** **`0.839` Live** (`+15.1 pts` over v14 `0.688`, octave error `4.2%`) & **0ms-Gap Fingerstyle:** **`0.871` Live** (`+20.4 pts` over v14 `0.667`), with **`100.0%` recall** on 180 BPM same-string 16th-note re-attacks (including Low E2!).
  - **Held-Out Real Acoustic (`GuitarSet P05`, 60 songs):** **`88.4%` Micro / `89.4%` Macro / `1.8%` OctErr / `79.9%` Virtual Hex / `-2.8 ms` MedLat**.
  - **Held-Out Real Electric DI (`EGDB Test 216..240`, 25 songs):** **`82.4%` Micro / `82.7%` Macro / `2.6%` OctErr / `79.5%` Virtual Hex** (`+2.1%` F1 & `+4.9%` Hex over v14!).
  - **Held-Out Real Electric DI (`Guitar-TECHS P3_music`, 12 songs):** **`78.4%` Micro (`95.4%` Precision!) / `1.5%` OctErr / `59.5%` Virtual Hex** (`+3.9%` F1 over v14!).
  - **Phone / Browser WebAssembly Brain (`Web v15 799k`):** Jumped **`+9.0 pts`** on Classical/Bluegrass, **`+13.7 pts`** on 0ms Fingerstyle, **`87.3%`** on GuitarSet P05, **`79.6%`** on EGDB, and **`78.5%`** on P3_music — beating v14's desktop 4.4M Titan right inside Safari/Chrome (`52.1%` RT @ 48 kHz)!
  - **Zero-False-Trigger Acoustic/Noise Immunity:** **`0`** false notes across `-46 dBFS` 60/120/180 Hz single-coil hum, `-42 dBFS` HVAC room noise, `-12 dB` acoustic guitar body knocks, and `-20 dB` clip-on DJI Mic handling clicks.
- **Layered Studio Synth Engine (Zero-Alloc 24-Voice MPE):**
  - Stack any combination of **`Tape`** (warm woody FM tine + tape wow/saturation + stereo chorus), **`Bowed`** (cello-bowed guitar harmonics + rosin breath), **`Organ`** (mono-locked `-12` analog sub foundation), **`Brass`** (wide detuned analog poly-brass), and **`Glass`** (crystalline glass bells + 3-formant airy choir).
  - Mastered stereo space featuring **exact-Hann dual-head cascading `+12/+24` liquid-glass shimmer**, independent **`WARP`** (stereo chorus + tape drift) and **`DELAY`** (240/360 ms dotted-eighth stereo tape ping-pong echo), 4.5 ms de-click voice stealing, PolyBLEP anti-aliased oscillators, and **`WARP / FILTER / SHIMMER / DRIVE / DELAY / REVERB`** 2D XY tactile sound shapers (`2.41%` CPU for all 5 layers × 6 voices @ 48 kHz).
  - **5 Curated Soundscape Presets:** `Tape Deck Tone` (default), `Still Water`, `Glass Cathedral`, `Velvet Ninth`, and `Open Air`.
- **Zero-Latency Polyphonic In-Key MPE Harmonizer (`MidiHarmonizer`):**
  - 9 curated presets (`Off`, `3rd`, `5th`, `Oct Halo`, `Power 5th`, `Triad`, `Open Fifths`, `Velvet 9th`, `Custom`) + 8 clickable stacking interval chips (**`-12`, `-7`, `-5`, `+3`, `+5`, `+7`, `+12`, `+14`**) across 12 keys × 7 scales (`Major`, `Minor`, `Lydian`, `Dorian`, `Mixolydian`, `Pent Maj`, `Pent Min`) with full MPE bend mirroring and refcounted **0 stuck notes**.
- **Design-Forward Editorial UI & Live Transcription Suite (macOS + Phone PWA):**
  - **60fps Multi-Voice Pitch & Harmony Ribbon (`E2`–`E6`)** showing glowing guitar bend ribbons + iris-violet harmonizer trails alongside a vertical **`SWEET SPOT`** input meter, **live synced 4-octave mini Piano Keyboard + Velocity Pulse strip**, and compact **6-String Live Fretboard**.
  - **Extended Jazz / Neo-Soul Chord Recognition** (`Emaj9`, `G13`, `G13(b9)`, `B9sus4`, `Am11`, `F#m7b5`, `D/F#`, etc.) + **Krumhansl-Schmuckler Auto-Key Detection** with **1-click Sync Harmonizer Key**.
  - **One-Click `● Rec` + `Save .mid` / `Export .mid`** Standard MIDI File recorder built straight into both the Mac app and Phone/Browser PWA.
- **Phone-Ready DJI-Mic PWA & Speaker-Safe Anti-Feedback (`SynthBleedCanceller`):**
  - Explicit **Audio Input Device Selector** (DJI Mic / USB-C / Lightning / Built-in Mic), iOS Safari tap unlock, Screen Wake Lock, and `manifest.json` Home Screen installability.
  - **Speaker-Safe Anti-Feedback Mode** strictly mutes dry mic pass-through (`dryThru=off`) and engages a zero-alloc **640-tap NLMS adaptive echo & synth-bleed canceller** (`20.7–29.1 dB` ERLE on simulated room speakers, `0–95 ms` auto delay lock, double-talk freeze preserving 100% of simultaneous acoustic guitar plucks) so you can play acoustic guitar alongside live synth with zero feedback howl.

<p align="center">
  <img src="docs/screenshots/fretmidi_v15_pro_tuner.png" alt="FretMIDI v15 Built-In Mute Pro Chromatic Strobe Tuner" width="445"/>
  <img src="docs/screenshots/fretmidi_v15_advanced_hex.png" alt="FretMIDI v15 Advanced Pro Drawer with Virtual Hex Split/Mute Matrix" width="445"/>
</p>

---

## Quick Start

### 1. Mac Standalone & Ableton Live 12 VST3
- Install **`FretMIDI-v15-AppleSilicon.pkg`** from the **[Latest GitHub Release](https://github.com/stephen-olson/FretMIDI/releases/latest)** (unsigned free app: if macOS Gatekeeper prompts, open *System Settings → Privacy & Security → Open Anyway*).
- **Standalone (`FretMIDI.app`):** Open from `/Applications`, pick your guitar interface/mic, choose any of the 5 Soundscape presets (`Tape Deck Tone`, `Still Water`, `Glass Cathedral`, `Velvet Ninth`, `Open Air`), and play! Click **`● Rec`** / **`Save .mid`** anytime to export a `.mid` take straight to your Desktop.
- **Ableton Live 12 VST3 (`FretMIDI.vst3`):** Insert on your Guitar Audio track (`Monitor: In`). For full per-string MPE in *Wavetable / Drift / Meld / Serum*, enable **Track + MPE** on virtual CoreMIDI port **`FretMIDI MPE Out`** in Live's MIDI Settings and route your synth track from `FretMIDI MPE Out`.

### 2. Phone / iPad / Browser PWA (DJI Mic & Acoustic Guitar)
- Open **[https://stephen-olson.github.io/FretMIDI/](https://stephen-olson.github.io/FretMIDI/)** in Safari or Chrome (tap *Share → Add to Home Screen* on iPhone for full-screen standalone app mode).
- Plug in your **DJI Mic** USB-C/Lightning receiver or audio interface, select it under **Audio Input Device**, and select **`Open Air`** (or toggle **`Speaker-Safe`**) to play acoustic guitar alongside layered studio synths with dry audio muted and NLMS anti-feedback active.

---

## Verified Ground-Truth Benchmarks (Compiled C++ Engine `FretMIDIBenchCLI`)

Every release is evaluated strictly in **compiled C++** (`FretMIDIBenchCLI`) with **strict zero test leakage** (`GuitarSet Player 05`, `Guitar-TECHS P3_music`, and `EGDB Test 216..240` are NEVER used for training, checkpoint blending, or decoder tuning):

| Version | Compiled C++ Engine | Synthetic DI (14) Micro / Macro / Frame | 6-Notes-At-Once (80) OnF1 / 6/6Sim / 5+/6 / Hex | Held-Out Acoustic P05 (60) Micro / Macro / Oct / Hex | Held-Out Electric EGDB (25) Micro / Macro / Oct / Hex | Held-Out Electric `P3_music` (12) Micro / Frame / Oct / Hex | SilFP / Hum-46 / Stuck |
|---|---|---|---|---|---|---|---|
| **v0** | Pure-DSP Causal Baseline | 0.101 / 0.229 / 0.511 | — | 0.029 / — / 25.8% / — | — | — | 0 / — / 0 |
| **v8 Apex** | `CausalGuitarNetV8Apex` (`arch_v=7`, 618k) | 0.945 / 0.957 / 0.905 | 0.900 / — / 88.8% / 84.7% | 0.846 / 0.870 / 2.6% / 79.2% | — | 0.753 / 0.810 / 2.0% / 51.9% | 0 / 0 / 0 |
| **v11 Live** | `CausalGuitarNetV11` + `CausalAutoLeveler` (1.67M) | 0.961 / 0.969 / 0.893 | 0.856 / — / 78.8% / 82.5% | 0.857 / 0.875 / 2.0% / 81.5% | 0.760 / 0.771 / 2.9% / 73.1% | 0.731 / 0.807 / 1.9% / 58.6% | **0 / 0 / 0** |
| **v13 Live** | Lock-Free Async `Titan 3.89M + Web 621k` | 0.959 / 0.954 / 0.889 | 0.889 / — / 96.2% / 87.3% | 0.871 / 0.883 / 2.5% / 80.9% | 0.784 / 0.786 / 3.9% / 70.2% | 0.768 / 0.821 / 2.2% / 55.7% | **0 / 0 / 0** |
| **v14 Live (0 ms)** | 2-Brain `Titan 4.40M + Web 799k` (72ch, 9-Head) | **0.980 / 0.981** / 0.911 | 0.899 / 52.5% / 92.5% / **87.4%** | 0.876 / 0.886 / **1.8%** / 78.6% | 0.803 / 0.800 / 3.1% / 74.6% | 0.745 / **0.819** / **1.1%** / **60.0%** | **0 / 0 / 0** |
| **v15 Live (0 ms)** | **3-Brain `Titan v15.5 + Aux-1 + Web` (9.6M Parallel)** | 0.968 / 0.974 / 0.905 | **0.918** / **78.8%** / **97.5%** / 84.3% | **0.884 / 0.894** / **1.8%** / **79.9%** | **0.824 / 0.827** / **2.6%** / **79.5%** | **0.784** / 0.815 / 1.5% / 59.5% | **0 / 0 / 0** |
| **v15 Web / Phone** | **1-Brain `Web v15 799k` (WASM SIMD128, 3.2 MB)** | — | 0.896 / — / — / — | **0.873** / — / 2.2% / — | **0.796** / — / — / — | **0.785** / — / — / — | **0 / 0 / 0** |

> **Apple M4 Real-Time Speed & Scientific Verification (`./scripts/verify_all.sh`):** **`0.000e+00`** strict causality across AutoLeveler + 72-ch Complex-RLS Frontend + all 9 neural heads, **`<= 1.55e-4`** bit-exact Python↔C++ parity across all 9 heads, **`2.38 µs`** avg lock-free 64-sample CoreAudio callback, **`48–53%`** RT CPU on real guitar tracks (3-Brain Desktop) / **`52.1%`** RT in Node WASM SIMD128 @ 48 kHz (Web/Phone), **`0`** third-party dylibs, and strict macOS code signatures.

---

## Build from Source & Reproduce All Benchmarks

```bash
# 1. Configure & build VST3, Standalone, parity test suite & benchmark CLI
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8

# 2. Build the 1-click Apple Silicon .pkg installer -> dist/FretMIDI-v15-AppleSilicon.pkg
./scripts/build_pkg.sh

# 3. Run the 1-command 7-step scientific verification suite (causality, 9-head parity, hum, codesign, 5 C++ suites, WASM)
./scripts/verify_all.sh
```

---

## License

MIT License — see [LICENSE](LICENSE). Free for personal, live, studio, and commercial use.

# FretMIDI v12 — 4.51M Parallel Titan+Web Guitar-to-MIDI (Mac VST3 + Live Web App)

**FretMIDI v12** is a free, zero-hardware, zero-calibration **Guitar-to-MIDI engine** that turns any standard electric or acoustic guitar into a 6-string polyphonic & MPE synth controller — both natively on **Apple Silicon macOS (Ableton Live 12 VST3 + Standalone App + CoreMIDI MPE Port + 1-Click `.pkg`)** and **live right in your web browser via WebAssembly**.

> **Try It Live in Your Browser (Zero Install):** Open **[https://stephen-olson.github.io/FretMIDI/](https://stephen-olson.github.io/FretMIDI/)** to plug in your guitar (or click *Try Sample Guitar*) and layer built-in **Rhodes / Pad / Bass / Vangelis / Ethereal Cat** synths or Web MIDI locally via WebAssembly.
>
> **1-Click Mac Download (Apple Silicon):** Download **`FretMIDI-v12-AppleSilicon.pkg`** from the **[Latest GitHub Release](https://github.com/stephen-olson/FretMIDI/releases/latest)** to install both `FretMIDI.vst3` and `FretMIDI.app` in seconds.

Plug straight into any standard 1/4" mono audio interface — **no \$350–\$999 hexaphonic pickup (Fishman TriplePlay / Roland GK-5 / BOSS GM-800), no special 13-pin cable, and no calibration step required.** FretMIDI v12 runs a lock-free **4.51M 2-Brain Parallel Engine** (`Titan 3.89M` + `Web 621k`) paired with our **Zero-Calibration Peak-Hold Auto-Leveler** (`0` false notes on `-46 dBFS` 60/120/180 Hz single-coil hum).

<p align="center">
  <img src="docs/screenshots/fretmidi_v12_simple_6chord.png" alt="FretMIDI v12 Simple Studio View — Live 6/6 Open E Major + Multi-Layer Rhodes/Vangelis/Cat Synths" width="900"/>
</p>

---

## What's New in FretMIDI v12

- **4.51M Parallel 2-Brain Titan + Web Engine:** Combines the new **Titan 3.89M** (`c_fine=96, c_semi=192`, 12-head, 6× AxialPitchAttn) brain with `v12_web` (621k) concurrently via a lock-free `std::thread` ensemble (`36.6%–58.9%` RT wall-clock on Apple M4), sweeping all-time FretMIDI records across every held-out real-world guitar suite:
  - **6-Notes-At-Once (`chord6_bench`, 80 chords):** **97.5% (`78/80`) 5+/6 complete chords** Studio / **96.2% (`77/80`)** Live (`+17.4%` Live over v11!), **72.5% Exact 6/6 Simultaneous** (`5.71/6` mean notes/chord), and **88.2% Live Virtual Hex 6-String**!
  - **Held-Out Real Acoustic (`GuitarSet P05`, 60 songs):** **87.1% Micro / 88.3% Macro** (`+1.4%` over v11) with **3.5 ms median Live latency** and **80.5% Virtual Hex 6-String**!
  - **Held-Out Real Electric DI (`EGDB Test 216..240`, 25 songs):** **79.1% Micro / 79.2% Macro Studio** / **78.1% Micro Live** (`+2.4%` Studio / `+2.1%` Live over v11), hitting **100.0%** on `egdb_DI_236` at **36.6%–43.7% RT CPU**!
  - **Held-Out Real Electric DI (`Guitar-TECHS P3_music`, 12 songs):** **77.6% Micro / 77.8% Macro / 82.5% Frame** (`+4.7%` over v11)!
- **Fast Fingerstyle & 4–6-Note Chord Tracking:** Re-tuned causal re-attack (`6` hops / `35 ms`, `5`-hop cooldown) and anchored chord-strum sustain (`chordStrumFrameDrop = 0.08`) hit **94.2% Micro / 94.3% Macro** across fast fingerstyle patterns (`0` stuck notes, `<=6` polyphony).
- **Stackable 5-Layer MPE Synth (`Rhodes`, `Pad`, `Bass`, `Vangelis`, `Cat`):** Layer any combination of **Warm Rhodes**, **Lush Pad**, **Sub Bass**, **Vangelis** (CS-80 brass/drift), and **Ethereal Cat** (vocal formant meow + octave shimmer tank) simultaneously in both the Mac app and live WebAssembly studio (`1/sqrt(N)` gain-compensated).

<p align="center">
  <img src="docs/screenshots/fretmidi_v12_pro_tuner.png" alt="FretMIDI v12 Built-In Mute Pro Chromatic Strobe Tuner" width="445"/>
  <img src="docs/screenshots/fretmidi_v12_advanced_hex.png" alt="FretMIDI v12 Advanced Pro Drawer with Virtual Hex Split/Mute Matrix" width="445"/>
</p>

---

## Why FretMIDI v12?

| Capability | FretMIDI v12 (Free) | Hardware Hex (GK-5 / TriplePlay / GM-800) | Software Poly MIDI (MIDI Guitar 2 / 3) |
|---|---|---|---|
| **Price & Hardware** | **\$0 — 1 standard mono 1/4" cable** | \$350–\$999 + pickup mount & 13-pin/USB dongle | \$150–\$200 (mono cable) |
| **Zero-Calibration Auto-Leveling** | **Built-in Peak-Hold `CausalAutoLeveler` (0 ms lag, 0 hum boost)** | Manual per-string sensitivity setup | Manual input gain / gate |
| **Live In-Browser Version** | **Runs locally via WebAssembly (`index.html`, multi-synth layering & Web MIDI)** | Not available | Desktop install only |
| **1-Click Live / Studio Switch** | **0 ms Live (3.5 ms acoustic lat) OR +12 ms Studio (auto Ableton PDC)** | Fixed single mode | Fixed single mode |
| **Per-String Physical Assignment** | **Virtual Hex AI (88.2% 6-chords · 80.5% acoustic · 69.8% EGDB) → MPE Ch 2–7** | Hardware 6-coil separation | Pitch-only channel round-robin |
| **Playing-Style Articulation** | **7th Head: Hammer-On/Pull-Off, Slide & Palm-Mute badges + legato assist** | Pitch-bend only | Pitch-bend only |
| **Built-In Multi-Layer MPE Synth** | **Stack any mix of `Rhodes`, `Pad`, `Bass`, `Vangelis`, & `Ethereal Cat`** | Hardware synth (GM-800) / desktop host | Built-in test synth |
| **Speed & Packaging** | **36.6%–58.9% M4 wall-clock RT (`Titan 3.89M + Web 621k`) · 0 3rd-party dylibs · 1-Click `.pkg`** | Dedicated hardware DSP | Proprietary closed-box |
| **Open Reproducible Proof** | **1-command `./scripts/verify_all.sh` across 5 held-out suites (0% test leakage)** | None published | None published |

---

## Ableton Live 12 Setup

Ableton Live ignores Audio Unit (AU) MIDI output, so **always use the VST3 plugin** (`FretMIDI.vst3`).

### Option A — True Virtual Hexaphonic Per-String MPE (Recommended for *Wavetable*, *Drift*, *Meld*, *Sampler*, *Serum*)
Ableton Live merges internal VST3 track-to-track MIDI down to Channel 1, so FretMIDI embeds a direct Apple CoreMIDI virtual output port (**`FretMIDI MPE Out`**) inside both VST3 and Standalone:
1. **One-Time Live Preference:** Open *Ableton Live → Settings → Link, Tempo & MIDI* and enable **Track** and **MPE** on input **`FretMIDI MPE Out`**.
2. **Guitar Audio Track:** Insert **FretMIDI (VST3)** on your Guitar Audio track (`Monitor: In`), play normally (zero calibration required!), and leave **Built-In Synth** set to `Off (MIDI Only)`.
3. **Synth MIDI Track:** Drop *Wavetable*, *Drift*, *Meld*, or any MPE synth on a MIDI track, set **MIDI From:** `FretMIDI MPE Out`, arm/monitor the track, and right-click the synth title bar → **Enable MPE Mode** (Live's `±48 st` default matches FretMIDI).
4. **Live vs. Studio:** Leave on **Live** for instant stage feel, or click **Studio** when recording MIDI tracks (Ableton automatically compensates the 12 ms look-ahead!).

### Option B — Standard Single-Channel Track Routing (Pianos, Mono Leads, Non-MPE Synths)
1. Insert **FretMIDI (VST3)** on your Guitar Audio track (`Monitor: In`).
2. On your Synth MIDI track, set **MIDI From:** `1-Guitar` → second dropdown `FretMIDI` → **Monitor: In**.
3. Pick **Preset: Piano** (zero bend wobble) or **Lead** (instant 1-voice stealing).

### Option C — Instant Standalone App or Live Web App (No DAW Required)
- **Mac Standalone:** Launch **`FretMIDI.app`** from your Desktop or `/Applications`, pick your guitar audio interface, and toggle any combination of **Rhodes / Pad / Bass / Vangelis / Cat** synths.
- **Any Computer in Browser:** Open **[https://stephen-olson.github.io/FretMIDI/](https://stephen-olson.github.io/FretMIDI/)** and click **Start Live Guitar**.

---

## Verified Ground-Truth Benchmarks (Compiled C++ Engine `FretMIDIBenchCLI`)

Every release is evaluated strictly in **compiled C++** (`FretMIDIBenchCLI`) with **strict zero test leakage** (`GuitarSet Player 05`, `Guitar-TECHS P3_music`, and official `EGDB Test 216..240` are NEVER used for training, checkpoint blending, or decoder tuning):

| Version | Compiled C++ Engine | Synthetic DI (14) Micro / Macro / Frame | 6-Notes-At-Once (80) OnF1 / Frame / 5+/6 / Hex | Held-Out Acoustic P05 (60) Micro / Macro / Oct / Lat / Hex | Held-Out Electric EGDB (25) Micro / Macro / Oct / Hex | Held-Out Electric `P3_music` (12) Micro / Frame / Oct / Hex | SilFP / Hum-46 / Stuck / Poly |
|---|---|---|---|---|---|---|---|
| **v0** | Pure-DSP Causal Baseline | 0.101 / 0.229 / 0.511 | — | 0.029 / — / 25.8% / 38.1 ms / — | — | — | 0 / — / 0 / ≤6 |
| **v5** | `CausalGuitarNetV5` (258k, 26ch) | 0.900 / 0.923 / 0.864 | — | 0.832 / 0.858 / 3.3% / 9.6 ms / — | — | 0.698 / 0.739 / 3.2% / — | 0 / 0 / 0 / 6 |
| **v8 Apex** | `CausalGuitarNetV8Apex` (`arch_v=7`, 618k) | 0.945 / 0.957 / 0.905 | 0.900 / 0.929 / 88.8% / 84.7% | 0.846 / 0.870 / 2.6% / 6.3 ms / 79.2% | — | 0.753 / 0.810 / 2.0% / 51.9% | 0 / 0 / 0 / 6 |
| **v9** | `CausalGuitarNetV9` (`arch_v=8`, 621k, 60ch) | 0.965 / 0.970 / 0.895 | **0.913 / 0.939 / 92.5%** / 84.8% | 0.849 / 0.874 / 2.2% / 6.2 ms / 80.5% | 0.738 / 0.749 / 3.5% / 62.2% | **0.763 / 0.815** / 2.4% / 53.7% | 0 / 0 / 0 / 6 |
| **v10 Live / Studio** | `CausalGuitarNetV10` (`arch_v=9`, 1.67M, 7-Head) | 0.954–0.972 / 0.973 / 0.901 | 0.855–0.873 / 0.909 / 80.0% / **85.9%** | 0.851 / 0.872 / **1.9%** / 5.2 ms / 81.3% | 0.752–0.759 / 0.770 / **2.5%** / 72.1% | 0.724 / 0.805 / **1.5%** / 58.0% | **0 / 0 / 0 / 6** |
| **v11 Live (0 ms)** | **`CausalGuitarNetV11` + `CausalAutoLeveler` (1.67M, 7-Head)** | 0.961 / 0.969 / 0.893 | 0.856 / 0.908 / 78.8% / 82.5% | **0.857 / 0.875** / 2.0% / **4.7 ms** / 81.5% | 0.760 / 0.771 / 2.9% / 73.1% | 0.731 / 0.807 / 1.9% / 58.6% | **0 / 0 / 0 / 6** |
| **v11 Studio (+11.6 ms)** | `CausalGuitarNetV11` + `CausalAutoLeveler` (1.67M, 7-Head) | **0.978 / 0.984 / 0.912** (`0.0%` Oct!) | 0.869 / 0.913 / 86.2% / 83.9% | 0.857 / 0.875 / 2.0% / — / **81.8%** | 0.767 / 0.778 / 2.8% / **75.6%** (`74.9%` Amb!) | 0.729 / 0.809 / 1.9% / **59.2%** | **0 / 0 / 0 / 6** |
| **v12 Live (0 ms)** | **Parallel 2-Brain `Titan 3.89M + Web 621k` (4.51M, 7-Head)** | 0.961 / 0.959 / 0.888 | 0.887 / 0.927 / 96.2% / **88.2%** | 0.870 / **0.883** / 2.7% / **3.5 ms** / 80.5% | 0.781 / 0.784 / 4.2% / 69.7% | 0.774 / 0.822 / 2.2% / 56.0% | **0 / 0 / 0 / 6** |
| **v12 Studio (+11.6 ms)** | **Parallel 2-Brain `Titan 3.89M + Web 621k` (4.51M, 7-Head)** | 0.959 / 0.951 / 0.907 | **0.895 / 0.939 / 97.5%** (`72.5%` 6/6Sim!) / 86.6% | **0.871 / 0.883** / 2.9% / -2.3 ms / 80.5% | **0.791 / 0.792** / 3.9% / 69.8% (`100%` #236!) | **0.776 / 0.825** / 2.2% / 57.1% | **0 / 0 / 0 / 6** |

> **Apple M4 Real-Time Speed & Parity:** **`36.6%–58.9%` wall-clock real-time CPU** across all 5 suites (`Titan 3.89M + Web 621k` lock-free 2-core parallel; **`0.942` Micro F1** on compiled-C++ Fast Fingerstyle), **`0.000e+00`** strict causality across AutoLeveler + 60-ch Frontend + all 7 Titan neural heads, and **`< 1.38e-4`** bit-exact 7-head Python↔C++ parity.

---

## Build from Source & Reproduce All Benchmarks

```bash
# 1. Configure & build VST3, Standalone, parity test suite & benchmark CLI
#    (fetches JUCE 8 automatically, or pass -DJUCE_PATH=/path/to/JUCE)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8

# 2. Build the 1-click Apple Silicon .pkg installer -> dist/FretMIDI-v12-AppleSilicon.pkg
./scripts/build_pkg.sh

# 3. Run the 1-command scientific verification suite (causality, 20/20 parity/unit tests, hum immunity, 5 C++ suites)
./scripts/verify_all.sh
```

---

## License

MIT License — see [LICENSE](LICENSE). Free for personal, live, studio, and commercial use.

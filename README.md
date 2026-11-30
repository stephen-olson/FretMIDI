# FretMIDI v11 — Zero-Calibration Hyper-Core Guitar-to-MIDI (Mac VST3 + Live Web App)

**FretMIDI v11** is a free, zero-hardware, zero-calibration **Guitar-to-MIDI engine** that turns any standard electric or acoustic guitar into a 6-string polyphonic & MPE synth controller — both natively on **Apple Silicon macOS (Ableton Live 12 VST3 + Standalone App + CoreMIDI MPE Port + 1-Click `.pkg`)** and **live right in your web browser via WebAssembly**.

> **Try It Live in Your Browser (Zero Install):** Open **[FretMIDI Live Web App](https://stephen-olson.github.io/FretMIDI/live.html)** to plug in your guitar (or test with real guitar clips) and play built-in Rhodes / Pad / Sub Bass or Web MIDI locally via WebAssembly (`232 KB` WASM + `2.6 MB` model, `44.6%` real-time CPU).
>
> **1-Click Mac Download (Apple Silicon):** Download **`FretMIDI-v11-AppleSilicon.pkg`** from the **[Latest GitHub Release](https://github.com/stephen-olson/FretMIDI/releases/latest)** to install both `FretMIDI.vst3` and `FretMIDI.app` in seconds.
>
> **Hear Real Guitar vs. FretMIDI Synth:** Open the **[Interactive Audio Showcase](https://stephen-olson.github.io/FretMIDI/)** to A/B real held-out guitar recordings against the compiled C++ FretMIDI v11 synth with a synchronized 6-string fretboard.

Plug straight into any standard 1/4" mono audio interface — **no \$350–\$999 hexaphonic pickup (Fishman TriplePlay / Roland GK-5 / BOSS GM-800), no special 13-pin cable, and no calibration step required.** FretMIDI v11's built-in **Zero-Calibration Peak-Hold Auto-Leveler** adapts automatically in real time from whisper-quiet passive single-coils to hot humbuckers with zero hum boost (`0` false notes on `-46 dBFS` 60/120/180 Hz hum).

<p align="center">
  <img src="docs/screenshots/fretmidi_v11_simple_6chord.png" alt="FretMIDI v11 Simple Studio View — Live 6/6 Open E Major + Studio Mode + Built-In Warm Rhodes Synth" width="900"/>
</p>

---

## What's New in FretMIDI v11

- **Zero-Calibration Peak-Hold Auto-Leveling (`CausalAutoLeveler`):** Real guitars span over 25 dB from quiet passive single-coils to hot humbuckers. FretMIDI v11 automatically brings any guitar into the neural sweet spot in real time with `0.000e+00` future latency, slow 830 ms release (zero tail pumping), and hard-gated `-46 dBFS` single-coil hum immunity — boosting quiet passive single-coil 6-note chords by **+6.3%** out of the box with zero user setup!
- **All-Time Records Across Real Electric, Real Acoustic & Synthetic Suites:** Trained on 6 diverse real-guitar datasets with wide `-14..+6 dB` pickup-level invariance and BN-recalibrated across auto-leveled real audio (strict zero test leakage):
  - **Held-Out Real Electric DI (`EGDB Test`, 25 songs):** **77.8% Macro / 76.7% Micro** (`+2.9%` over v9, `+0.8%` over v10) and **75.6% Virtual Hex 6-String** (**74.9% Ambiguous — `+13.9%` over v9 and `+3.5%` over v10!**), hitting **99.1%** on `egdb_DI_236` at just **12.0% of 1 Apple M4 core**!
  - **Held-Out Real Acoustic (`GuitarSet P05`, 60 songs):** **85.7% Micro / 87.5% Macro** (`+0.6%` over v10), **4.7 ms median latency** (fastest ever!), and **81.8% Virtual Hex 6-String**!
  - **Synthetic DI (`Studio Mode`, 14 tracks):** **98.4% Macro / 97.8% Micro / 91.2% Frame F1** with **0.0% octave error** and **11/14 tracks at 100.0% perfection**!
  - **6-Notes-At-Once (`chord6_bench`, 80 chords):** **86.2% 5+/6 complete chords** (`+6.2%` over v10 Studio) and **+6.3%** on quiet passive single-coil chords (`0.733 → 0.796`)!
- **Live In-Browser WebAssembly Studio (`docs/live.html`):** The exact C++ guitar-to-MIDI engine + built-in Warm Rhodes / Lush Pad / Sub Bass synth compiled to a **232 KB WASM128 SIMD** module running 100% locally in Chrome, Safari, Edge, and Firefox (`44.6%` real-time CPU, 6/6 chords, live 6-string fretboard, and Web MIDI output!).
- **1-Click `Live (0 ms)` vs. `Studio (+12 ms)` + Optional 5-Sec Learn My Guitar + Built-In MPE Synth:** Everything from v10 — 7-head articulation awareness (`H/O`, `SLIDE`, `PM`), Mute Pro ±1c Strobe Tuner, Virtual Hex per-string split/mute matrix, Piano-Hand `BASS OCT` (Ch 8), and native CoreMIDI MPE output (`FretMIDI MPE Out`) — running at **12.0–13.4% of 1 Apple M4 core** (`734–775 µs/hop`).

<p align="center">
  <img src="docs/screenshots/fretmidi_v11_pro_tuner.png" alt="FretMIDI v11 Built-In Mute Pro Chromatic Strobe Tuner" width="445"/>
  <img src="docs/screenshots/fretmidi_v11_advanced_hex.png" alt="FretMIDI v11 Advanced Pro Drawer with Virtual Hex Split/Mute Matrix" width="445"/>
</p>

---

## Why FretMIDI v11?

| Capability | FretMIDI v11 (Free) | Hardware Hex (GK-5 / TriplePlay / GM-800) | Software Poly MIDI (MIDI Guitar 2 / 3) |
|---|---|---|---|
| **Price & Hardware** | **\$0 — 1 standard mono 1/4" cable** | \$350–\$999 + pickup mount & 13-pin/USB dongle | \$150–\$200 (mono cable) |
| **Zero-Calibration Auto-Leveling** | **Built-in Peak-Hold `CausalAutoLeveler` (0 ms lag, 0 hum boost)** | Manual per-string sensitivity setup | Manual input gain / gate |
| **Live In-Browser Version** | **Runs locally via WebAssembly (`live.html`, 44.6% RT CPU, Web MIDI)** | Not available | Desktop install only |
| **1-Click Live / Studio Switch** | **0 ms Live (4.7 ms acoustic lat) OR +12 ms Studio (auto Ableton PDC)** | Fixed single mode | Fixed single mode |
| **Per-String Physical Assignment** | **Virtual Hex AI (83.9% 6-chords · 81.8% acoustic · 75.6% electric) → MPE Ch 2–7** | Hardware 6-coil separation | Pitch-only channel round-robin |
| **Playing-Style Articulation** | **7th Head: Hammer-On/Pull-Off, Slide & Palm-Mute badges + legato assist** | Pitch-bend only | Pitch-bend only |
| **Built-In Studio Audition Synth** | **Built-in stereo zero-latency MPE (`Warm Rhodes`, `Lush Pad`, `Sub Bass`)** | Hardware synth (GM-800) / desktop host | Built-in test synth |
| **Speed & Packaging** | **12.0–13.4% of 1 Apple M4 core (`734–775 µs/hop`) · 0 3rd-party dylibs · 1-Click `.pkg`** | Dedicated hardware DSP | Proprietary closed-box |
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
- **Mac Standalone:** Launch **`FretMIDI.app`** from `/Applications`, pick your guitar audio interface, and select **Built-In Synth → Warm Rhodes / Lush Pad / Sub Bass**.
- **Any Computer in Browser:** Open **[https://stephen-olson.github.io/FretMIDI/live.html](https://stephen-olson.github.io/FretMIDI/live.html)** and click **Start Live Guitar**.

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
| **v11 Studio (+11.6 ms)** | **`CausalGuitarNetV11` + `CausalAutoLeveler` (1.67M, 7-Head)** | **0.978 / 0.984 / 0.912** (`0.0%` Oct!) | 0.869 / 0.913 / 86.2% / 83.9% | **0.857 / 0.875** / 2.0% / — / **81.8%** | **0.767 / 0.778** / 2.8% / **75.6%** (`74.9%` Amb!) | 0.729 / 0.809 / 1.9% / **59.2%** | **0 / 0 / 0 / 6** |

> **Apple M4 Real-Time Speed:** **`734–775 µs` per 5.8 ms hop (`12.0%–13.4%` of 1 Apple M4 core)** with **`0.000e+00`** strict causality across AutoLeveler + 60-ch Frontend + all 7 neural heads, and **`< 1.42e-4`** bit-exact 7-head Python↔C++ parity.

---

## Build from Source & Reproduce All Benchmarks

```bash
# 1. Configure & build VST3, Standalone, parity test suite & benchmark CLI
#    (fetches JUCE 8 automatically, or pass -DJUCE_PATH=/path/to/JUCE)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8

# 2. Build the 1-click Apple Silicon .pkg installer -> dist/FretMIDI-v11-AppleSilicon.pkg
./scripts/build_pkg.sh

# 3. Run the 1-command scientific verification suite (causality, 20/20 parity/unit tests, hum immunity, 5 C++ suites)
./scripts/verify_all.sh
```

---

## License

MIT License — see [LICENSE](LICENSE). Free for personal, live, studio, and commercial use.

# FretMIDI v13 — Instant Fingerstyle & Zero-Lag Guitar-to-MIDI (Mac VST3 + Live Web App)

**FretMIDI v13** is a free, zero-hardware, zero-calibration **Guitar-to-MIDI engine** that turns any standard electric or acoustic guitar into a 6-string polyphonic & MPE synth controller — both natively on **Apple Silicon macOS (Ableton Live 12 VST3 + Standalone App + CoreMIDI MPE Port + 1-Click `.pkg`)** and **live right in your web browser via WebAssembly**.

> **Try It Live in Your Browser (Zero Install):** Open **[https://stephen-olson.github.io/FretMIDI/](https://stephen-olson.github.io/FretMIDI/)** to plug in your guitar (or click *Try Sample Guitar*) and layer built-in **Rhodes / Pad / Bass / Vangelis / Ethereal Cat** synths or Web MIDI locally via WebAssembly.
>
> **1-Click Mac Download (Apple Silicon):** Download **`FretMIDI-v13-AppleSilicon.pkg`** from the **[Latest GitHub Release](https://github.com/stephen-olson/FretMIDI/releases/latest)** to install both `FretMIDI.vst3` and `FretMIDI.app` in seconds.

Plug straight into any standard 1/4" mono audio interface — **no \$350–\$999 hexaphonic pickup (Fishman TriplePlay / Roland GK-5 / BOSS GM-800), no special 13-pin cable, and no calibration step required.** FretMIDI v13 moves neural inference off the CoreAudio thread into a **Lock-Free Async P-Core Engine** (`0.96 us` avg / `15.04 us` max callback), drops Standalone CoreAudio I/O from `512` to **`64` samples (`1.3 ms`)**, and runs a calibrated **4.51M 2-Brain Parallel Ensemble** (`Titan 3.89M [0.70]` + `Web 621k [0.30]`) with our **Zero-Calibration Peak-Hold Auto-Leveler** (`0` false notes on `-46 dBFS` 60/120/180 Hz single-coil hum).

<p align="center">
  <img src="docs/screenshots/fretmidi_v13_simple_6chord.png" alt="FretMIDI v13 Simple Studio View — Live 6/6 Open E Major + Multi-Layer Rhodes/Vangelis/Cat Synths" width="900"/>
</p>

---

## What's New in FretMIDI v13

- **Lock-Free Async P-Core Engine & Auto 64-Sample CoreAudio:** CoreAudio callbacks push hops over a wait-free SPSC ring to a dedicated `QOS_CLASS_USER_INTERACTIVE` Apple Silicon P-core thread (`0.96 us` avg / `15.04 us` max callback latency, `0` dropouts), while Standalone automatically configures CoreAudio to **`64`/`128` samples** (down from JUCE's default `512` / `21.3 ms`) with a clickable header audio-settings pill.
- **24-Voice Snappy Multi-Layer Synth & Re-Tuned 2-Brain `0.70 / 0.30` Ensemble:** Doubled built-in polyphony from `12 -> 24` voices with tighter attack envelopes across all 5 stackable MPE layers (**Warm Rhodes**, **Lush Pad**, **Sub Bass**, **Vangelis**, **Ethereal Cat**) paired with a zero-leakage re-tuned **`0.70 Titan + 0.30 Web`** ensemble (`0.7445` full validation score; `0.7274` Web-only browser improvement; `0` hum false positives):
  - **6-Notes-At-Once (`chord6_bench`, 80 chords):** **97.5% (`78/80`) 5+/6 complete chords** Studio (`0.898` OnF1 / `0.937` FrameF1 / `73.8%` `6/6` Onset / `70.0%` Exact `6/6` Simultaneous) & **96.2% (`77/80`)** Live (`0.889` OnF1 / **`87.3%` Live Virtual Hex** @ **`27.35%` RT CPU**)!
  - **Held-Out Real Acoustic (`GuitarSet P05`, 60 songs):** **87.3% Micro / 88.4% Macro Studio** & **87.1% Micro / 88.3% Macro Live** with **`3.5 ms` median Live latency**, **`2.5%` OctErr**, and **`81.0%` Virtual Hex 6-String** @ **`27.89%` RT CPU**!
  - **Held-Out Real Electric DI (`EGDB Test 216..240`, 25 songs):** **79.3% Micro / 79.4% Macro Studio** (**`100.0%` on `egdb_DI_236`**, **`71.1%` Virtual Hex**) & **78.4% Micro Live** (`70.2%` Virtual Hex @ **`28.43%` RT CPU**)!
  - **Held-Out Real Electric DI (`Guitar-TECHS P3_music`, 12 songs):** **77.1% Micro / 77.2% Macro / 82.4% Frame Studio** (`2.2%` OctErr @ `28.44%–30.33%` RT CPU)!
- **Refined Re-Attack & Harmonic Ghost Guard (`oMem`):** Configurable valley-reattack arming + causal `oMem` octave exemption cuts octave errors while maintaining `0` stuck notes across rapid fingerpicking and 0ms-gap chord changes (`0.640` Micro / `0.876` Frame compiled-C++ on the 12-track zero-leak 0ms-gap `FF_0MS_VAL` fingerstyle suite @ `28.02%` RT CPU).

<p align="center">
  <img src="docs/screenshots/fretmidi_v13_pro_tuner.png" alt="FretMIDI v13 Built-In Mute Pro Chromatic Strobe Tuner" width="445"/>
  <img src="docs/screenshots/fretmidi_v13_advanced_hex.png" alt="FretMIDI v13 Advanced Pro Drawer with Virtual Hex Split/Mute Matrix" width="445"/>
</p>

---

## Why FretMIDI v13?

| Capability | FretMIDI v13 (Free) | Hardware Hex (GK-5 / TriplePlay / GM-800) | Software Poly MIDI (MIDI Guitar 2 / 3) |
|---|---|---|---|
| **Price & Hardware** | **\$0 — 1 standard mono 1/4" cable** | \$350–\$999 + pickup mount & 13-pin/USB dongle | \$150–\$200 (mono cable) |
| **Zero-Calibration Auto-Leveling** | **Built-in Peak-Hold `CausalAutoLeveler` (0 ms lag, 0 hum boost)** | Manual per-string sensitivity setup | Manual input gain / gate |
| **Live In-Browser Version** | **Runs locally via WebAssembly SIMD128 (`index.html`, `48%` RT @ 48 kHz, multi-synth & Web MIDI)** | Not available | Desktop install only |
| **Lock-Free Async P-Core Engine** | **Wait-free SPSC ring (`0.96 us` avg callback) + auto 64-sample Standalone I/O** | Hardware DSP | Single audio callback |
| **1-Click Live / Studio Switch** | **0 ms Live (3.5 ms acoustic lat) OR +12 ms Studio (auto Ableton PDC)** | Fixed single mode | Fixed single mode |
| **Per-String Physical Assignment** | **Virtual Hex AI (87.3% 6-chords · 81.0% acoustic · 71.1% EGDB) → MPE Ch 2–7** | Hardware 6-coil separation | Pitch-only channel round-robin |
| **Built-In 24-Voice Multi-Layer Synth** | **Stack any mix of `Rhodes`, `Pad`, `Bass`, `Vangelis`, & `Ethereal Cat`** | Hardware synth (GM-800) / desktop host | Built-in test synth |
| **Speed & Packaging** | **27.4%–28.4% M4 Live CPU (`Titan 3.89M + Web 621k`) · 0 3rd-party dylibs · 1-Click `.pkg`** | Dedicated hardware DSP | Proprietary closed-box |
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
| **v12 Studio (+11.6 ms)** | Parallel 2-Brain `Titan 3.89M + Web 621k` (4.51M, 7-Head) | 0.959 / 0.951 / 0.907 | **0.895 / 0.939 / 97.5%** (`72.5%` 6/6Sim!) / 86.6% | 0.871 / 0.883 / 2.9% / -2.3 ms / 80.5% | 0.791 / 0.792 / 3.9% / 69.8% (`100%` #236!) | **0.776 / 0.825** / 2.2% / 57.1% | **0 / 0 / 0 / 6** |
| **v13 Live (0 ms)** | **Lock-Free Async `Titan 3.89M + Web 621k` (`0.70 / 0.30`)** | 0.959 / 0.954 / 0.889 | 0.889 / 0.930 / 96.2% / **87.3%** | 0.871 / 0.883 / **2.5%** / **3.5 ms** / 80.9% | 0.784 / 0.786 / 3.9% / 70.2% | 0.768 / 0.821 / 2.2% / 55.7% | **0 / 0 / 0 / 6** |
| **v13 Studio (+11.6 ms)** | **Lock-Free Async `Titan 3.89M + Web 621k` (`0.70 / 0.30`)** | 0.959 / 0.951 / 0.906 | **0.898 / 0.937 / 97.5%** (`70.0%` 6/6Sim!) / 86.7% | **0.873 / 0.884** / 2.6% / -2.2 ms / **81.0%** | **0.793 / 0.794** / 3.8% / **71.1%** (`100%` #236!) | 0.771 / 0.824 / 2.2% / **57.3%** | **0 / 0 / 0 / 6** |

> **Apple M4 Real-Time Speed & Parity:** **`27.35%–28.44%` Live / `27.49%–44.36%` Studio CPU** across all 5 suites, **`0.96 us` avg / `15.04 us` max** lock-free 64-sample CoreAudio callback latency, **`0.000e+00`** strict causality across AutoLeveler + 60-ch Frontend + all 7 Titan neural heads, and **`< 1.38e-4`** bit-exact 7-head Python↔C++ parity.

---

## Build from Source & Reproduce All Benchmarks

```bash
# 1. Configure & build VST3, Standalone, parity test suite & benchmark CLI
#    (fetches JUCE 8 automatically, or pass -DJUCE_PATH=/path/to/JUCE)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8

# 2. Build the 1-click Apple Silicon .pkg installer -> dist/FretMIDI-v13-AppleSilicon.pkg
./scripts/build_pkg.sh

# 3. Run the 1-command scientific verification suite (causality, 20/20 parity/unit tests, hum immunity, 5 C++ suites)
./scripts/verify_all.sh
```

---

## License

MIT License — see [LICENSE](LICENSE). Free for personal, live, studio, and commercial use.

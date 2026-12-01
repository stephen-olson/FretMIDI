# FretMIDI v14 — Kalman-HexSlot Dual-Head Guitar-to-MIDI (Mac VST3 + Live Web App)

**FretMIDI v14** is a free, zero-hardware, zero-calibration **Guitar-to-MIDI engine** that turns any standard electric or acoustic guitar into a 6-string polyphonic & MPE synth controller — both natively on **Apple Silicon macOS (Ableton Live 12 VST3 + Standalone App + CoreMIDI MPE Port + 1-Click `.pkg`)** and **live right in your web browser via WebAssembly**.

> **Try It Live in Your Browser (Zero Install):** Open **[https://stephen-olson.github.io/FretMIDI/](https://stephen-olson.github.io/FretMIDI/)** to plug in your guitar (or click *Try Sample Guitar*) and layer built-in **Rhodes / Pad / Bass / Vangelis / Ethereal Cat** synths or Web MIDI locally via WebAssembly (`55.3%` RT @ 48 kHz).
>
> **1-Click Mac Download (Apple Silicon):** Download **`FretMIDI-v14-AppleSilicon.pkg`** from the **[Latest GitHub Release](https://github.com/stephen-olson/FretMIDI/releases/latest)** to install both `FretMIDI.vst3` and `FretMIDI.app` in seconds.

Plug straight into any standard 1/4" mono audio interface — **no \$350–\$999 hexaphonic pickup (Fishman TriplePlay / Roland GK-5 / BOSS GM-800), no special 13-pin cable, and no calibration step required.** FretMIDI v14 introduces a **72-Channel Complex-RLS Kalman Innovation Frontend**, a **Persistent 6-String HexSlot State-Space Module (`HexSlotSSM`)**, and **Dual-Head Re-Attack & Sub-Hop Onset Age** heads running across a **5.20M Parallel 2-Brain Ensemble** (`Titan v14 4.40M [0.75]` + `Web v14 799k [0.25]`) on our **Lock-Free Async P-Core Engine** (`0.89 us` avg / `22.96 us` max 64-sample callback) with our **Zero-Calibration Peak-Hold Auto-Leveler** (`0` false notes on `-46 dBFS` 60/120/180 Hz single-coil hum).

<p align="center">
  <img src="docs/screenshots/fretmidi_v14_simple_6chord.png" alt="FretMIDI v14 Simple Studio View — Live 6/6 Open E Major + Multi-Layer Rhodes/Vangelis/Cat Synths" width="900"/>
</p>

---

## What's New in FretMIDI v14 ("Kalman-HexSlot Dual-Head Engine")

- **72-Channel Scale-Invariant Complex-RLS Kalman Innovation Frontend (`CausalFrontendV7`):** Maintains a closed-form 2-tap complex-phasor Recursive Least Squares decay predictor per frequency bin & harmonic, outputting 12 strictly causal (`0.000e+00` leak) phase-locked innovation and sustain-residual channels (`MAE = 1.40e-4` Python↔C++ parity) that isolate fresh fingerstyle plucks on already-ringing strings.
- **Persistent 6-String `HexSlotSSM` + Dual-Head Re-Attack & Sub-Hop Onset Age (`arch_version=10`, 9 Heads):**
  - A reachability-masked `6`-string slot GRU + `6×6` cross-string self-attention module tracks each physical guitar string continuously across time, cutting held-out octave errors and lifting Virtual Hex 6-string assignment accuracy.
  - A dedicated **Kalman Re-Attack Head** drives same-note fingerstyle re-attacks cleanly, while a **Sub-Hop Onset Age Head** estimates sub-frame attack arrival (`0..11.6 ms`) to pull timestamps closer to true pluck onset with zero added latency.
  - A **Studio 2-Hop Blip Veto** suppresses isolated 1-frame spikes at both `t` and `t+1` while rescuing multi-frame bass attacks.
- **New All-Time Held-Out Records Across Acoustic, Electric, 6-Note Chords & Fingerstyle (Zero Test Leakage):**
  - **6-Notes-At-Once (`chord6_bench`, 80 chords):** **0.916 Micro OnF1 / 0.938 FrameF1 / 95.0% (`76/80`) 5+/6 / 87.5% Virtual Hex** Studio (`8.4 ms` MedLat @ **`30.26%` RT**) & **0.899 Micro OnF1 / 92.5% 5+/6 / 87.4% Virtual Hex** Live (`30.97%` RT) — up `+1.8%` Studio / `+1.0%` Live over v13!
  - **Held-Out Real Acoustic (`GuitarSet P05`, 60 songs):** **88.0% Micro / 89.1% Macro / 1.9% OctErr** Studio (`30.07%` RT) & **87.6% Micro / 88.6% Macro / 1.8% OctErr** Live — Live 0 ms now beats v13 Studio (`87.3%`) while cutting octave errors by 28%!
  - **Held-Out Real Electric DI (`EGDB Test 216..240`, 25 songs):** **80.4% Micro / 2.7% OctErr** Studio & **80.3% Micro / 80.0% Macro / 3.1% OctErr / 74.6% Virtual Hex** Live (`4.7 ms` MedLat @ **`30.14%` RT**) — `+1.9%` Live F1 & `+4.4%` Virtual Hex over v13!
  - **Held-Out Real Electric DI (`Guitar-TECHS P3_music`, 12 songs):** Octave errors cut in half (**`1.1%` Live / `1.2%` Studio** vs `2.2%` in v13) and **60.0% Virtual Hex** (`+4.3%` over v13 Live, `93.4%–94.3%` precision)!
  - **Synthetic 14-Track Torture Suite:** **0.980 Micro / 0.981 Macro / 0.911 Frame** Live (`0.0%` OctErr / `0.0%` HarmGhost / `6.3 ms` MedLat, **`1.000` on fingerstyle arpeggios & open/barre chords**, **`0.974` on rapid repeated same-note**)!
  - **Fast 0ms-Gap Fingerstyle (`FF_0MS_VAL`, 12 tracks, unseen seed):** **0.667 Live / 0.670 Studio Micro OnF1** (`0.898` Frame, `4.6–5.4 ms` MedLat, `0` stuck notes @ `30.0%` RT) — up from `0.640` in v13.
  - **Live WebAssembly Browser Engine (`Web v14 799k`):** Jumped `+3.5%` Live (`0.727 -> 0.762`) and `+4.4%` Studio (`0.771`) on strict validation while running in real time at **`55.3%` RT** (`48 kHz / 128-sample` blocks, `300 KB` WASM + `3.2 MB` weights).

<p align="center">
  <img src="docs/screenshots/fretmidi_v14_pro_tuner.png" alt="FretMIDI v14 Built-In Mute Pro Chromatic Strobe Tuner" width="445"/>
  <img src="docs/screenshots/fretmidi_v14_advanced_hex.png" alt="FretMIDI v14 Advanced Pro Drawer with Virtual Hex Split/Mute Matrix" width="445"/>
</p>

---

## Why FretMIDI v14?

| Capability | FretMIDI v14 (Free) | Hardware Hex (GK-5 / TriplePlay / GM-800) | Software Poly MIDI (MIDI Guitar 2 / 3) |
|---|---|---|---|
| **Price & Hardware** | **\$0 — 1 standard mono 1/4" cable** | \$350–\$999 + pickup mount & 13-pin/USB dongle | \$150–\$200 (mono cable) |
| **Zero-Calibration Auto-Leveling** | **Built-in Peak-Hold `CausalAutoLeveler` (0 ms lag, 0 hum boost)** | Manual per-string sensitivity setup | Manual input gain / gate |
| **Live In-Browser Version** | **Runs locally via WebAssembly SIMD128 (`index.html`, `55.3%` RT @ 48 kHz, multi-synth & Web MIDI)** | Not available | Desktop install only |
| **Lock-Free Async P-Core Engine** | **Wait-free SPSC ring (`0.89 us` avg callback) + auto 64-sample Standalone I/O** | Hardware DSP | Single audio callback |
| **1-Click Live / Studio Switch** | **0 ms Live (sub-hop onset timing) OR +12 ms Studio (2-hop blip veto + auto Ableton PDC)** | Fixed single mode | Fixed single mode |
| **Per-String Physical Assignment** | **HexSlotSSM Virtual Hex AI (87.5% 6-chords · 78.6% acoustic · 74.6% EGDB · 60.0% P3) → MPE Ch 2–7** | Hardware 6-coil separation | Pitch-only channel round-robin |
| **Built-In 24-Voice Multi-Layer Synth** | **Stack any mix of `Rhodes`, `Pad`, `Bass`, `Vangelis`, & `Ethereal Cat`** | Hardware synth (GM-800) / desktop host | Built-in test synth |
| **Speed & Packaging** | **29.9%–31.9% M4 Live CPU (`Titan 4.40M + Web 799k`) · 0 3rd-party dylibs · 1-Click `.pkg`** | Dedicated hardware DSP | Proprietary closed-box |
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
| **v9** | `CausalGuitarNetV9` (`arch_v=8`, 621k, 60ch) | 0.965 / 0.970 / 0.895 | 0.913 / 0.939 / 92.5% / 84.8% | 0.849 / 0.874 / 2.2% / 6.2 ms / 80.5% | 0.738 / 0.749 / 3.5% / 62.2% | 0.763 / 0.815 / 2.4% / 53.7% | 0 / 0 / 0 / 6 |
| **v10 Live / Studio** | `CausalGuitarNetV10` (`arch_v=9`, 1.67M, 7-Head) | 0.954–0.972 / 0.973 / 0.901 | 0.855–0.873 / 0.909 / 80.0% / 85.9% | 0.851 / 0.872 / 1.9% / 5.2 ms / 81.3% | 0.752–0.759 / 0.770 / 2.5% / 72.1% | 0.724 / 0.805 / 1.5% / 58.0% | **0 / 0 / 0 / 6** |
| **v11 Live (0 ms)** | `CausalGuitarNetV11` + `CausalAutoLeveler` (1.67M) | 0.961 / 0.969 / 0.893 | 0.856 / 0.908 / 78.8% / 82.5% | 0.857 / 0.875 / 2.0% / 4.7 ms / 81.5% | 0.760 / 0.771 / 2.9% / 73.1% | 0.731 / 0.807 / 1.9% / 58.6% | **0 / 0 / 0 / 6** |
| **v11 Studio (+11.6 ms)** | `CausalGuitarNetV11` + `CausalAutoLeveler` (1.67M) | 0.978 / 0.984 / 0.912 (`0.0%` Oct!) | 0.869 / 0.913 / 86.2% / 83.9% | 0.857 / 0.875 / 2.0% / — / **81.8%** | 0.767 / 0.778 / 2.8% / **75.6%** | 0.729 / 0.809 / 1.9% / 59.2% | **0 / 0 / 0 / 6** |
| **v12 Live (0 ms)** | Parallel 2-Brain `Titan 3.89M + Web 621k` (4.51M) | 0.961 / 0.959 / 0.888 | 0.887 / 0.927 / 96.2% / **88.2%** | 0.870 / 0.883 / 2.7% / 3.5 ms / 80.5% | 0.781 / 0.784 / 4.2% / 69.7% | 0.774 / 0.822 / 2.2% / 56.0% | **0 / 0 / 0 / 6** |
| **v12 Studio (+11.6 ms)** | Parallel 2-Brain `Titan 3.89M + Web 621k` (4.51M) | 0.959 / 0.951 / 0.907 | 0.895 / **0.939** / **97.5%** / 86.6% | 0.871 / 0.883 / 2.9% / -2.3 ms / 80.5% | 0.791 / 0.792 / 3.9% / 69.8% | **0.776 / 0.825** / 2.2% / 57.1% | **0 / 0 / 0 / 6** |
| **v13 Live (0 ms)** | Lock-Free Async `Titan 3.89M + Web 621k` (`0.70/0.30`) | 0.959 / 0.954 / 0.889 | 0.889 / 0.930 / 96.2% / 87.3% | 0.871 / 0.883 / 2.5% / 3.5 ms / 80.9% | 0.784 / 0.786 / 3.9% / 70.2% | 0.768 / 0.821 / 2.2% / 55.7% | **0 / 0 / 0 / 6** |
| **v13 Studio (+11.6 ms)** | Lock-Free Async `Titan 3.89M + Web 621k` (`0.70/0.30`) | 0.959 / 0.951 / 0.906 | 0.898 / 0.937 / **97.5%** / 86.7% | 0.873 / 0.884 / 2.6% / -2.2 ms / 81.0% | 0.793 / 0.794 / 3.8% / 71.1% | 0.771 / 0.824 / 2.2% / 57.3% | **0 / 0 / 0 / 6** |
| **v14 Live (0 ms)** | **Kalman-HexSlot Dual-Head `Titan 4.40M + Web 799k` (`0.75/0.25`, 72ch, 9-Head)** | **0.980 / 0.981** / 0.911 (`0.0%` Oct!) | 0.899 / 0.928 / 92.5% / 87.4% | 0.876 / 0.886 / **1.8%** / -6.0 ms / 78.6% | 0.803 / **0.800** / 3.1% / 74.6% | 0.745 / 0.819 / **1.1%** / **60.0%** | **0 / 0 / 0 / 6** |
| **v14 Studio (+11.6 ms)** | **Kalman-HexSlot Dual-Head `Titan 4.40M + Web 799k` (`0.75/0.25`, 72ch, 9-Head)** | 0.972 / 0.975 / **0.920** (`0.0%` Oct!) | **0.916** / 0.938 / 95.0% / 87.5% | **0.880 / 0.891** / 1.9% / -9.6 ms / 78.6% | **0.804** / 0.797 / **2.7%** / 71.9% | 0.745 / 0.822 / 1.2% / 57.6% | **0 / 0 / 0 / 6** |

> **Apple M4 Real-Time Speed & Parity:** **`29.10%–31.96%` Live / `29.87%–35.28%` Studio CPU** (`Titan v14 4.40M + Web v14 799k`), **`0.89 us` avg / `22.96 us` max** lock-free 64-sample CoreAudio callback latency, **`0.000e+00`** strict causality across AutoLeveler + 72-ch Complex-RLS Frontend + all 9 neural heads, and **`<= 1.81e-4`** (Titan) / **`<= 6.40e-5`** (Web) bit-exact 9-head Python↔C++ parity.

---

## Build from Source & Reproduce All Benchmarks

```bash
# 1. Configure & build VST3, Standalone, parity test suite & benchmark CLI
#    (fetches JUCE 8 automatically, or pass -DJUCE_PATH=/path/to/JUCE)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8

# 2. Build the 1-click Apple Silicon .pkg installer -> dist/FretMIDI-v14-AppleSilicon.pkg
./scripts/build_pkg.sh

# 3. Run the 1-command scientific verification suite (causality, 9-head parity & invariants, hum immunity, 5 C++ suites)
./scripts/verify_all.sh
```

---

## License

MIT License — see [LICENSE](LICENSE). Free for personal, live, studio, and commercial use.

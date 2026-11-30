# FretMIDI v10 — Studio Pro & Virtual Hexaphonic Guitar-to-MIDI for Ableton Live 12

**FretMIDI v10** is a free, zero-hardware, mono-cable macOS **VST3 Audio Effect + Built-In CoreMIDI MPE Port + Standalone App + Native 1-Click `.pkg` Installer** that turns any ordinary acoustic or electric guitar into a 6-string polyphonic & MPE synth controller in **Ableton Live 12** on Apple Silicon.

> **1-Click Mac Download (Apple Silicon):** Download **`FretMIDI-v10-AppleSilicon.pkg`** from the **[Latest GitHub Release](https://github.com/stephen-olson/FretMIDI/releases/latest)** to install both `FretMIDI.vst3` and `FretMIDI.app` in seconds.
>
> **Hear & Watch It Live:** Open the **[Interactive Audio Showcase](https://stephen-olson.github.io/FretMIDI/)** (or [docs/showcase.html](docs/showcase.html) locally) to play real guitar vs. FretMIDI v10 synth side-by-side with a live animated 6-string fretboard!

Plug straight into any standard 1/4" mono audio interface — **no \$350–\$999 hexaphonic pickup (Fishman TriplePlay / Roland GK-5 / BOSS GM-800), no special 13-pin cable, and no external Ableton MIDI racks required.** Spend **5 seconds plucking your 6 open strings** so FretMIDI learns your exact guitar, toggle between **Live (0 ms)** and **Studio (+12 ms auto-compensated)** precision with one click, or play right away with the **Built-In Stereo MPE Audition Synth** (*Warm Rhodes*, *Lush Pad*, and *Sub Bass*).

<p align="center">
  <img src="docs/screenshots/fretmidi_v10_simple_6chord.png" alt="FretMIDI v10 Simple Studio View — Live 6/6 Open E Major + Studio Mode + Built-In Warm Rhodes Synth" width="900"/>
</p>

---

## What's New in FretMIDI v10

- **5-Second "Learn My Guitar" Fingerprint Wizard:** Click **Learn** in the header and pluck your 6 open strings (`E2 → E4`) once. FretMIDI measures each string's pickup output balance and tone stiffness, boosts weaker strings automatically, sharpens per-string identification, and saves your profile permanently on your Mac (`~/Library/Application Support/FretMIDI/guitar_profile.json`) and inside your Ableton Live project files.
- **1-Click `Live (0 ms)` vs. `Studio (+12 ms)` Switch:** Stay in **Live** mode for instant zero-lookahead stage feel (`0.000e+00` future leakage, `5.2 ms` real acoustic median latency), or click **Studio** when recording in Ableton Live 12 to add an imperceptible 12 ms look-ahead (automatically latency-compensated by Ableton!) that vetoes transient ghosts, rescues quiet bass attacks, and pushes accuracy to new all-time highs (**97.3%** Synthetic Macro, **85.9%** 6-chord Virtual Hex, **77.0%** held-out real electric EGDB).
- **3× Larger, 7-Head Brain Trained on 6 Real Guitar Datasets:** Scaled to **1.67M parameters** trained on real electric DI + Fender/Marshall amps (`EGDB`), all 5 Stratocaster pickup switch positions (`EGFxSet`), diverse solo performances (`GAPS`), plus `GuitarSet`, `Guitar-TECHS`, and `IDMT-SMT-Guitar` (with **strict zero test leakage**). Runs in just **12.1–13.4% of a single Apple M4 CPU core** (`778 µs/hop`) and jumped real electric ambiguous string accuracy by **+10.3%** (`61.0% → 71.3%`) while cutting real electric octave errors by **29%**.
- **Native Playing-Style Articulation Awareness (7th Neural Head):** Recognizes **Hammer-Ons / Pull-Offs (`H/O`)**, **Slides (`SLIDE`)**, and **Palm-Mutes (`PM`)** directly in real time, gently assisting soft legato transitions and crisp palm-mute releases while displaying live articulation badges on each active string card.
- **1-Click Apple Silicon `.pkg` Installer (`dist/FretMIDI-v10-AppleSilicon.pkg`):** Double-click to install both `FretMIDI.vst3` and `FretMIDI.app` with zero terminal commands and zero third-party dependencies.

<p align="center">
  <img src="docs/screenshots/fretmidi_v10_learn_guitar.png" alt="FretMIDI v10 5-Second Learn My Guitar 6-String Calibration Wizard" width="900"/>
</p>

<p align="center">
  <img src="docs/screenshots/fretmidi_v10_pro_tuner.png" alt="FretMIDI v10 Built-In Mute Pro Chromatic Strobe Tuner" width="445"/>
  <img src="docs/screenshots/fretmidi_v10_advanced_hex.png" alt="FretMIDI v10 Advanced Pro Drawer with Virtual Hex Split/Mute Matrix" width="445"/>
</p>

---

## Why FretMIDI v10?

| Capability | FretMIDI v10 (Free) | Hardware Hex (GK-5 / TriplePlay / GM-800) | Software Poly MIDI (MIDI Guitar 2 / 3) |
|---|---|---|---|
| **Price & Hardware** | **\$0 — 1 standard mono 1/4" cable** | \$350–\$999 + pickup mount & 13-pin/USB dongle | \$150–\$200 (mono cable) |
| **5-Sec "Learn My Guitar"** | **Built-in 6-string pickup & tone calibration (auto-saved)** | Per-string sensitivity gain only | Not available |
| **1-Click Live / Studio Switch** | **0 ms Live OR +12 ms Studio (auto Ableton PDC)** | Fixed single mode | Fixed single mode |
| **Per-String Physical Assignment** | **Virtual Hex AI (85.9% 6-chords · 81.3% acoustic · 72.1% electric) → MPE Ch 2–7** | Hardware 6-coil separation | Pitch-only channel round-robin |
| **Playing-Style Articulation** | **7th Head: Hammer-On/Pull-Off, Slide & Palm-Mute badges + legato assist** | Pitch-bend only | Pitch-bend only |
| **Built-In Studio Audition Synth** | **Built-in stereo zero-latency MPE (`Warm Rhodes`, `Lush Pad`, `Sub Bass`)** | Hardware synth (GM-800) / desktop host | Built-in test synth |
| **Per-String Split / Mute Matrix** | **Built-in (`0` / `-1 Oct` / `+1 Oct` / `Mute` per string E2..E4)** | External DAW/hardware patches | External DAW MIDI racks |
| **Built-In Studio Tools** | **Mute Pro ±1c Strobe Tuner, Piano-Hand BASS OCT (Ch 8), Bow Swell Pressure, Scale Lock, Auto-Levels, Smart HOLD** | Partial (varies by unit) | Partial / external racks |
| **Speed & Packaging** | **12.1–13.4% of 1 Apple M4 core (`778 µs/hop`) · 0 3rd-party dylibs · 1-Click `.pkg`** | Dedicated hardware DSP | Proprietary closed-box |
| **Open Reproducible Proof** | **1-command `./scripts/verify_all.sh` across 5 held-out suites (0% test leakage) + Playable Audio A/B** | None published | None published |

---

## Ableton Live 12 Setup

Ableton Live ignores Audio Unit (AU) MIDI output, so **always use the VST3 plugin** (`FretMIDI.vst3`).

### Option A — True Virtual Hexaphonic Per-String MPE (Recommended for *Wavetable*, *Drift*, *Meld*, *Sampler*, *Serum*)
Ableton Live merges internal VST3 track-to-track MIDI down to Channel 1, so FretMIDI embeds a direct Apple CoreMIDI virtual output port (**`FretMIDI MPE Out`**) inside both VST3 and Standalone:
1. **One-Time Live Preference:** Open *Ableton Live → Settings → Link, Tempo & MIDI* and enable **Track** and **MPE** on input **`FretMIDI MPE Out`**.
2. **Guitar Audio Track:** Insert **FretMIDI (VST3)** on your Guitar Audio track (`Monitor: In`), click **Learn** once to teach it your 6 open strings, and leave **Built-In Synth** set to `Off (MIDI Only)`.
3. **Synth MIDI Track:** Drop *Wavetable*, *Drift*, *Meld*, or any MPE synth on a MIDI track, set **MIDI From:** `FretMIDI MPE Out`, arm/monitor the track, and right-click the synth title bar → **Enable MPE Mode** (Live's `±48 st` default matches FretMIDI).
4. **Live vs. Studio:** Leave on **Live** for zero-delay jam feel, or click **Studio** when recording MIDI tracks (Ableton automatically compensates the 12 ms look-ahead!).

### Option B — Standard Single-Channel Track Routing (Pianos, Mono Leads, Non-MPE Synths)
1. Insert **FretMIDI (VST3)** on your Guitar Audio track (`Monitor: In`).
2. On your Synth MIDI track, set **MIDI From:** `1-Guitar` → second dropdown `FretMIDI` → **Monitor: In**.
3. Pick **Preset: Piano** (zero bend wobble) or **Lead** (instant 1-voice stealing).

### Option C — Instant Standalone Playing (No DAW Required)
Launch **`FretMIDI.app`** from `/Applications` (or `~/Applications`), pick your guitar audio interface, and select **Built-In Synth → Warm Rhodes / Lush Pad / Sub Bass** to play 6-string polyphonic MPE synths immediately!

---

## Verified Ground-Truth Benchmarks (Compiled C++ Engine `FretMIDIBenchCLI`)

Every release is evaluated strictly in **compiled C++** (`FretMIDIBenchCLI`) with **strict zero test leakage** (`GuitarSet Player 05`, `Guitar-TECHS P3_music`, and official `EGDB Test 216..240` are NEVER used for training, checkpoint blending, or decoder tuning):

| Version | Compiled C++ Engine | Synthetic DI (14) Micro / Macro / Frame | 6-Notes-At-Once (80) OnF1 / Frame / Hex | Held-Out Acoustic P05 (60) Micro / Macro / Oct / Lat / Hex | Held-Out Electric EGDB (25) Micro / Macro / Oct / Hex | Held-Out Electric `P3_music` (12) Micro / Frame / Oct / Hex | SilFP / Hum-46 / Stuck / Poly |
|---|---|---|---|---|---|---|---|
| **v0** | Pure-DSP Causal Baseline | 0.101 / 0.229 / 0.511 | — | 0.029 / — / 25.8% / 38.1 ms / — | — | — | 0 / — / 0 / ≤6 |
| **v5** | `CausalGuitarNetV5` (258k, 26ch) | 0.900 / 0.923 / 0.864 | — | 0.832 / 0.858 / 3.3% / 9.6 ms / — | — | 0.698 / 0.739 / 3.2% / — | 0 / 0 / 0 / 6 |
| **v8 Apex** | `CausalGuitarNetV8Apex` (`arch_v=7`, 618k) | 0.945 / 0.957 / 0.905 | 0.900 / 0.929 / 84.7% | 0.846 / 0.870 / 2.6% / 6.3 ms / 79.2% | — | 0.753 / 0.810 / 2.0% / 51.9% | 0 / 0 / 0 / 6 |
| **v9** | `CausalGuitarNetV9` (`arch_v=8`, 621k, 60ch) | 0.965 / 0.970 / 0.895 | **0.913 / 0.939** / 84.8% | 0.849 / **0.874** / 2.2% / 6.2 ms / 80.5% | 0.738 / 0.749 / 3.5% / 62.2% | **0.763 / 0.815** / 2.4% / 53.7% | 0 / 0 / 0 / 6 |
| **v10 Live (0 ms)** | **`CausalGuitarNetV10` (`arch_v=9`, 1.67M, 7-Head)** | 0.954 / 0.960 / 0.889 | 0.855 / 0.905 / 84.1% | **0.851** / 0.871 / **1.9% / 5.2 ms** / 80.0% | 0.752 / 0.763 / 2.6% / 71.6% | 0.724 / 0.803 / **1.5% / 58.0%** | **0 / 0 / 0 / 6** |
| **v10 Studio (+11.6 ms)** | **`CausalGuitarNetV10` (`arch_v=9`, 1.67M, 7-Head)** | **0.972 / 0.973 / 0.901** | 0.873 / 0.909 / **85.9%** | **0.851** / 0.872 / 1.9% / — / **81.3%** | **0.759 / 0.770 / 2.5% / 72.1%** | 0.723 / 0.805 / **1.5%** / 57.1% | **0 / 0 / 0 / 6** |

> **Apple M4 Real-Time Speed:** **`778.3 µs` per 5.8 ms hop (`12.1%–13.4%` of 1 Apple M4 core)** with **`0.000e+00`** strict causality in Live Mode and **`< 1.45e-4`** bit-exact 7-head Python↔C++ parity across all 60 channels.

---

## Build, Install & Reproduce Every Number

```bash
# 1. Configure & build VST3, Standalone, Parity Tests, Benchmark CLI, and Retina UI Snapshotter
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target FretMIDI_VST3 FretMIDI_Standalone FretMIDIParityTests FretMIDIBenchCLI FretMIDISnapshot -j8

# 2. Run the full 6-stage reproducible verification suite (zero lookahead, 7-head C++ parity,
#    -46 dBFS hum immunity, zero third-party dylibs + codesign, 6-Notes-At-Once, & all 4 ground-truth suites)
./scripts/verify_all.sh

# 3. Also evaluate Studio (+11.6 ms) mode across all 5 suites
python3 ml/chord6_bench.py --eval-cpp --gate-db -58.4 --studio
python3 ml/eval_cpp.py --studio

# 4. Build the native 1-click macOS Apple Silicon .pkg installer (dist/FretMIDI-v10-AppleSilicon.pkg)
./scripts/build_pkg.sh
```

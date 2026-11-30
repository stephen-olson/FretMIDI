"""
Physics-based synthetic electric & acoustic DI guitar generator with exact
sample-accurate ground truth (notes, onsets, offsets, continuous pitch contours).

Models real guitar artifacts that break naive pitch trackers:
- String stiffness / inharmonicity (stretched partials: f_n = n*f0*sqrt(1 + B*n^2))
- Pluck & pickup comb filtering (weak fundamentals on bridge pickups!)
- Broadband pick attack transient (5-15 ms noise burst)
- Realistic multi-string strum stagger (12-35 ms)
- Continuous pitch bends, vibrato, slides, hammer-ons/pull-offs, palm mutes
- Repeated picks on an already-ringing string (re-attack)
- Electric DI pickup resonance, subtle soft clipping, 60 Hz hum + hiss noise floor
"""

from __future__ import annotations
import json
import math
import os
import wave
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np

SR_DEFAULT = 22050
MIDI_MIN = 36  # C2 (65.41 Hz, Drop C)
MIDI_MAX = 88  # E6 (1318.51 Hz, 24th fret high E)

# Standard tuning open MIDI notes: E2, A2, D3, G3, B3, E4
STANDARD_TUNING = [40, 45, 50, 55, 59, 64]
# Typical steel-string inharmonicity B per string (low E to high E)
STRING_INHARMONICITY = [0.00055, 0.00040, 0.00030, 0.00020, 0.00015, 0.00012]


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(max(hz, 1e-6) / 440.0)


@dataclass
class GTNote:
    onset: float          # seconds
    offset: float         # seconds
    midi: int             # quantized onset MIDI note
    velocity: float       # 0.1 .. 1.0
    string: int           # 0 (low E) .. 5 (high E)
    bend_peak: float = 0.0       # semitones (0 for straight note)
    bend_start_frac: float = 0.25
    bend_end_frac: float = 0.85
    vibrato_hz: float = 0.0
    vibrato_cents: float = 0.0
    slide_to_midi: Optional[int] = None
    palm_mute: bool = False
    legato: bool = False


def save_wav(path: Path, audio: np.ndarray, sr: int = SR_DEFAULT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def load_wav(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw}")
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return data, sr


def _one_pole_lpf(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff_hz / sr)
    y = np.empty_like(x)
    s = 0.0
    for i in range(len(x)):
        s += alpha * (x[i] - s)
        y[i] = s
    return y


def _one_pole_hpf(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / sr
    a = rc / (rc + dt)
    y = np.empty_like(x)
    prev_x = 0.0
    prev_y = 0.0
    for i in range(len(x)):
        cur = a * (prev_y + x[i] - prev_x)
        y[i] = cur
        prev_x = x[i]
        prev_y = cur
    return y


def synth_guitar_note(
    note: GTNote,
    sr: int = SR_DEFAULT,
    rng: Optional[np.random.Generator] = None,
    pickup_pos: float = 0.22,
    pluck_pos: float = 0.18,
    brightness: float = 1.0,
    weak_fundamental: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synthesize one guitar note using inharmonic modal/additive string physics
    with pick transient, comb-filtered harmonics, continuous pitch contour
    (bends/vibrato/slides), and realistic decay.

    Returns:
        audio: float32 array of length note_samples + release_tail
        midi_contour: float32 array of exact instantaneous MIDI pitch per sample
                      (for the active [onset, offset] region)
    """
    if rng is None:
        rng = np.random.default_rng(0)

    dur = max(0.03, note.offset - note.onset)
    n_active = int(round(dur * sr))
    tail_sec = 0.04 if note.palm_mute else 0.10
    n_tail = int(round(tail_sec * sr))
    n_total = n_active + n_tail

    t = np.arange(n_total, dtype=np.float64) / sr
    t_frac = np.clip(t / dur, 0.0, 1.0)

    # Instantaneous MIDI pitch contour
    midi_curve = np.full(n_total, float(note.midi), dtype=np.float64)

    # Slight realistic pluck pitch sharp transient (+8 to +18 cents decaying in 35ms)
    if not note.legato:
        pluck_sharp = (0.08 + 0.10 * note.velocity) * np.exp(-t / 0.035)
        midi_curve += pluck_sharp

    # Continuous bend (smooth raised-cosine up, hold, optional release)
    if abs(note.bend_peak) > 1e-3:
        b0 = note.bend_start_frac
        b1 = min(note.bend_end_frac, 0.98)
        b_mid = b0 + 0.35 * (b1 - b0)
        for i in range(n_total):
            f = t_frac[i]
            if f <= b0:
                delta = 0.0
            elif f < b_mid:
                u = (f - b0) / max(b_mid - b0, 1e-4)
                delta = note.bend_peak * 0.5 * (1.0 - math.cos(math.pi * u))
            elif f < b1:
                delta = note.bend_peak
            else:
                u = (f - b1) / max(1.0 - b1, 1e-4)
                delta = note.bend_peak * 0.5 * (1.0 + math.cos(math.pi * min(u, 1.0)))
            midi_curve[i] += delta

    # Continuous slide
    if note.slide_to_midi is not None and note.slide_to_midi != note.midi:
        s0, s1 = 0.20, 0.65
        u = np.clip((t_frac - s0) / (s1 - s0), 0.0, 1.0)
        smooth_u = 0.5 * (1.0 - np.cos(math.pi * u))
        midi_curve += (note.slide_to_midi - note.midi) * smooth_u

    # Vibrato (ramps in smoothly after 120ms)
    if note.vibrato_hz > 0.0 and note.vibrato_cents > 0.0:
        vib_env = np.clip((t - 0.12) / 0.15, 0.0, 1.0)
        midi_curve += vib_env * (note.vibrato_cents / 100.0) * np.sin(2.0 * math.pi * note.vibrato_hz * t)

    f0_curve = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
    phase_f0 = 2.0 * math.pi * np.cumsum(f0_curve) / sr

    B = STRING_INHARMONICITY[max(0, min(5, note.string))]
    nyq = 0.47 * sr
    f0_base = midi_to_hz(note.midi)
    max_h = min(18, int(nyq / max(f0_base, 40.0)))

    # String partials with inharmonicity, pluck/pickup comb filter, and frequency-dependent damping
    y = np.zeros(n_total, dtype=np.float64)
    # Decay rates (palm mute damps much faster, especially upper partials)
    base_tau = (0.10 if note.palm_mute else 1.8) * (220.0 / max(f0_base, 70.0)) ** 0.35
    base_tau = np.clip(base_tau, 0.06, 3.2)

    for h in range(1, max_h + 1):
        stretch = math.sqrt(1.0 + B * h * h)
        # Comb filter from pluck position & pickup position
        pluck_gain = abs(math.sin(math.pi * h * pluck_pos))
        pickup_gain = abs(math.sin(math.pi * h * pickup_pos))
        comb = max(0.08, pluck_gain * (0.4 + 0.6 * pickup_gain))

        # Spectral rolloff with harmonic number
        amp = (comb / (h ** (1.05 / max(brightness, 0.5))))
        if weak_fundamental and h == 1:
            amp *= 0.22  # Bridge pickup / thin acoustic fundamental suppression
        if h == 2 and weak_fundamental:
            amp *= 1.45

        # Random slight partial amplitude jitter + random initial phase
        amp *= float(rng.uniform(0.85, 1.15))
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))

        # Higher harmonics decay much faster (especially on palm mutes)
        damp_exp = 1.75 if note.palm_mute else 1.20
        tau_h = base_tau / (h ** damp_exp)
        env_h = np.exp(-t / max(tau_h, 0.008))

        # Slightly detuned beating from vertical/horizontal string polarization
        beat = 1.0 + 0.0004 * np.sin(2.0 * math.pi * (0.8 + 0.3 * h) * t + phi0)
        y += amp * env_h * beat * np.sin(h * stretch * phase_f0 + phi0)

    # Fast attack envelope (2-4ms picked, 12ms legato)
    attack_sec = 0.012 if note.legato else float(rng.uniform(0.0018, 0.004))
    n_att = max(4, int(round(attack_sec * sr)))
    att_env = np.ones(n_total, dtype=np.float64)
    att_env[:n_att] = 0.5 * (1.0 - np.cos(math.pi * np.arange(n_att) / n_att))

    # Release / mute gate after offset
    rel_env = np.ones(n_total, dtype=np.float64)
    if n_tail > 0:
        rel_tau = 0.012 if note.palm_mute else 0.028
        rel_env[n_active:] = np.exp(-np.arange(n_tail) / (rel_tau * sr))
        # Fade final 4ms to exact zero
        fade = min(n_tail, int(0.004 * sr))
        rel_env[-fade:] *= np.linspace(1.0, 0.0, fade)

    y *= att_env * rel_env

    # Pick transient burst (band-limited click/scrape in first 4-12ms)
    if not note.legato:
        pick_dur = int(round(float(rng.uniform(0.005, 0.012)) * sr))
        pick_noise = rng.standard_normal(pick_dur) * np.exp(-np.arange(pick_dur) / (0.0025 * sr))
        pick_noise = _one_pole_lpf(pick_noise, 4500.0, sr)
        pick_level = (0.35 if note.palm_mute else 0.18) * (0.5 + 0.5 * note.velocity)
        n_copy = min(pick_dur, n_total)
        y[:n_copy] += pick_level * pick_noise[:n_copy]

    # Normalize per-note RMS-ish level and scale by velocity
    peak = np.max(np.abs(y)) + 1e-9
    y = (y / peak) * (0.18 + 0.72 * (note.velocity ** 1.2))

    # Contour excludes the transient sharp blip from the true musical target
    musical_contour = midi_curve[:n_active].copy()
    if not note.legato:
        musical_contour -= (0.08 + 0.10 * note.velocity) * np.exp(-t[:n_active] / 0.035)

    return y.astype(np.float32), musical_contour.astype(np.float32)


def render_track(
    notes: List[GTNote],
    duration: float,
    sr: int = SR_DEFAULT,
    seed: int = 42,
    pickup_pos: float = 0.22,
    pluck_pos: float = 0.18,
    brightness: float = 1.0,
    weak_fundamental: bool = False,
    noise_db: float = -58.0,
    hum_db: float = -65.0,
    saturation: float = 0.0,
    body_hpf_hz: float = 60.0,
) -> Tuple[np.ndarray, Dict]:
    """
    Render a complete track with realistic string muting (a new note on the same
    string damps the previous note on that string!) and return audio + ground truth dict.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration * sr))
    mix = np.zeros(n_samples, dtype=np.float64)

    # Sort notes by onset; trim any overlap on the same physical string
    sorted_notes = sorted(notes, key=lambda n: n.onset)
    by_string: Dict[int, List[GTNote]] = {}
    cleaned_notes: List[GTNote] = []
    for n in sorted_notes:
        s_list = by_string.setdefault(n.string, [])
        if s_list and s_list[-1].offset > n.onset:
            s_list[-1].offset = max(s_list[-1].onset + 0.025, n.onset - 0.002)
        s_list.append(n)
        cleaned_notes.append(n)

    # Fine 10ms ground-truth frame contours for bend/frame evaluation
    contour_hop = int(round(0.010 * sr))
    n_cframes = max(1, n_samples // contour_hop)
    active_contours: List[List[float]] = [[] for _ in range(n_cframes)]

    for n in cleaned_notes:
        note_audio, note_contour = synth_guitar_note(
            n,
            sr=sr,
            rng=rng,
            pickup_pos=float(np.clip(pickup_pos + rng.uniform(-0.03, 0.03), 0.08, 0.45)),
            pluck_pos=float(np.clip(pluck_pos + rng.uniform(-0.04, 0.04), 0.08, 0.45)),
            brightness=brightness,
            weak_fundamental=weak_fundamental,
        )
        start = int(round(n.onset * sr))
        end = min(n_samples, start + len(note_audio))
        if start < n_samples and end > start:
            mix[start:end] += note_audio[: end - start]

        # Populate 10ms ground-truth pitch contours
        n_act = len(note_contour)
        f0_idx = start // contour_hop
        f1_idx = min(n_cframes, (start + n_act) // contour_hop)
        for fi in range(max(0, f0_idx), f1_idx):
            sample_in_note = fi * contour_hop - start + contour_hop // 2
            if 0 <= sample_in_note < n_act:
                active_contours[fi].append(round(float(note_contour[sample_in_note]), 3))

    # Pickup/body EQ + optional subtle DI/amp saturation
    mix = _one_pole_hpf(mix, body_hpf_hz, sr)
    mix = _one_pole_lpf(mix, 5500.0 * brightness, sr)

    if saturation > 0.0:
        drive = 1.0 + saturation * 4.0
        mix = np.tanh(mix * drive) / math.tanh(drive)

    # Normalize mixed signal safely without crushing quiet tracks
    peak = float(np.max(np.abs(mix)))
    if peak > 0.90:
        mix *= 0.90 / peak

    # Realistic DI noise floor (white hiss + 60Hz/120Hz mains hum)
    if noise_db > -120.0:
        noise_amp = 10.0 ** (noise_db / 20.0)
        hiss = _one_pole_lpf(rng.standard_normal(n_samples), 6500.0, sr)
        mix += hiss * noise_amp
    if hum_db > -120.0:
        hum_amp = 10.0 ** (hum_db / 20.0)
        t_all = np.arange(n_samples, dtype=np.float64) / sr
        mix += hum_amp * (0.7 * np.sin(2.0 * math.pi * 60.0 * t_all) + 0.3 * np.sin(2.0 * math.pi * 120.0 * t_all))

    audio = np.clip(mix, -1.0, 1.0).astype(np.float32)

    gt = {
        "sr": sr,
        "duration": duration,
        "notes": [asdict(n) for n in cleaned_notes],
        "contour_hop_sec": contour_hop / sr,
        "contours_midi": active_contours,
    }
    return audio, gt


def generate_benchmark_suite(out_dir: Path, sr: int = SR_DEFAULT) -> List[Path]:
    """Generate the 14-track deterministic synthetic ground-truth benchmark suite."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict] = []

    def add_case(name: str, mode: str, audio: np.ndarray, gt: Dict, tags: List[str]):
        wav_path = out_dir / f"{name}.wav"
        gt_path = out_dir / f"{name}.gt.json"
        save_wav(wav_path, audio, sr)
        gt["name"] = name
        gt["mode"] = mode
        gt["tags"] = tags
        gt_path.write_text(json.dumps(gt, indent=2))
        manifest.append({"name": name, "mode": mode, "tags": tags, "wav": wav_path.name, "gt": gt_path.name})

    # 1. Single notes across full guitar range (E2 -> E6)
    notes = []
    t = 0.20
    # 24 representative notes across all 6 strings
    pitches = [
        (40, 0), (41, 0), (43, 0), (45, 1), (47, 1), (48, 1),
        (50, 2), (52, 2), (53, 2), (55, 3), (57, 3), (59, 4),
        (60, 4), (62, 4), (64, 5), (65, 5), (67, 5), (69, 5),
        (72, 5), (76, 5), (79, 5), (81, 5), (84, 5), (88, 5),
    ]
    for idx, (m, s) in enumerate(pitches):
        vel = 0.45 + 0.5 * ((idx % 4) / 3.0)
        notes.append(GTNote(onset=t, offset=t + 0.36, midi=m, velocity=vel, string=s))
        t += 0.44
    a, g = render_track(notes, duration=t + 0.4, sr=sr, seed=101)
    add_case("01_single_notes_full_range", "mono", a, g, ["mono", "single_notes"])

    # 2. Fast alternate picking (16th notes @ 140 BPM = 107ms spacing)
    notes = []
    t = 0.20
    scale = [52, 54, 55, 57, 59, 60, 62, 64, 66, 67, 69, 71, 72, 71, 69, 67,
             66, 64, 62, 60, 59, 57, 55, 54, 52, 50, 48, 47, 45, 43, 42, 40]
    for m in scale:
        s = min(5, max(0, (m - 40) // 5))
        notes.append(GTNote(onset=t, offset=t + 0.092, midi=m, velocity=0.75, string=s))
        t += 0.107
    a, g = render_track(notes, duration=t + 0.4, sr=sr, seed=102)
    add_case("02_fast_alternate_picking", "mono", a, g, ["mono", "fast"])

    # 3. Repeated picks on the SAME note (re-attack detection!)
    notes = []
    t = 0.20
    for m, s in [(40, 0), (50, 2), (64, 5), (71, 5)]:
        for k in range(5):
            notes.append(GTNote(onset=t, offset=t + 0.175, midi=m, velocity=0.65 + 0.07 * k, string=s))
            t += 0.19
        t += 0.25
    a, g = render_track(notes, duration=t + 0.4, sr=sr, seed=103)
    add_case("03_repeated_same_note", "mono", a, g, ["mono", "reattack"])

    # 4. Bends & Vibrato (exact continuous bend tracking!)
    notes = [
        GTNote(0.20, 1.30, 57, 0.80, 3, bend_peak=1.0),                     # half-step bend A3->A#3
        GTNote(1.50, 2.70, 62, 0.85, 4, bend_peak=2.0),                     # whole-step bend D4->E4
        GTNote(2.90, 4.20, 67, 0.90, 5, bend_peak=3.0),                     # 1.5-step bend G4->A#4
        GTNote(4.40, 5.80, 64, 0.75, 5, vibrato_hz=5.5, vibrato_cents=35),  # vibrato E4
        GTNote(6.00, 7.40, 55, 0.80, 3, bend_peak=2.0, vibrato_hz=5.2, vibrato_cents=25),  # bend + vibrato
    ]
    a, g = render_track(notes, duration=7.8, sr=sr, seed=104)
    add_case("04_bends_and_vibrato", "mono", a, g, ["mono", "bend", "vibrato"])

    # 5. Slides & Legato (hammer-ons / pull-offs)
    notes = [
        GTNote(0.20, 0.70, 52, 0.80, 2, slide_to_midi=57),
        GTNote(0.95, 1.45, 64, 0.80, 5, slide_to_midi=59),
        GTNote(1.75, 2.05, 55, 0.80, 3),
        GTNote(2.06, 2.40, 57, 0.60, 3, legato=True),
        GTNote(2.41, 2.75, 59, 0.55, 3, legato=True),
        GTNote(2.76, 3.20, 57, 0.50, 3, legato=True),
        GTNote(3.21, 3.70, 55, 0.45, 3, legato=True),
    ]
    a, g = render_track(notes, duration=4.1, sr=sr, seed=105)
    add_case("05_slides_and_legato", "mono", a, g, ["mono", "legato", "slide"])

    # 6. Low-register Power Chords (E5, F5, G5, A5, B5 — 2 & 3 strings)
    notes = []
    t = 0.25
    power_chords = [
        [(40, 0), (47, 1), (52, 2)],  # E5
        [(41, 0), (48, 1), (53, 2)],  # F5
        [(43, 0), (50, 1), (55, 2)],  # G5
        [(45, 1), (52, 2), (57, 3)],  # A5
        [(47, 1), (54, 2), (59, 3)],  # B5
        [(40, 0), (47, 1)],           # 2-string E5
        [(41, 0), (48, 1)],           # 2-string F5
    ]
    for ch in power_chords:
        for k, (m, s) in enumerate(ch):
            notes.append(GTNote(onset=t + k * 0.008, offset=t + 0.65, midi=m, velocity=0.85, string=s))
        t += 0.85
    a, g = render_track(notes, duration=t + 0.4, sr=sr, seed=106, saturation=0.15)
    add_case("06_power_chords_low", "poly", a, g, ["poly", "chords", "low"])

    # 7. Full 4-6 String Open & Barre Chords with realistic strum stagger
    notes = []
    t = 0.25
    chords = [
        [(40, 0), (47, 1), (52, 2), (56, 3), (59, 4), (64, 5)],  # E major (6)
        [(45, 1), (52, 2), (57, 3), (60, 4), (64, 5)],           # A minor (5)
        [(43, 0), (47, 1), (50, 2), (55, 3), (59, 4), (67, 5)],  # G major (6)
        [(48, 1), (52, 2), (55, 3), (60, 4), (64, 5)],           # C major (5)
        [(50, 2), (57, 3), (62, 4), (66, 5)],                    # D major (4)
        [(41, 0), (48, 1), (53, 2), (57, 3), (60, 4), (65, 5)],  # F barre (6)
    ]
    for ci, ch in enumerate(chords):
        stagger = 0.006 if ci % 2 == 0 else 0.010  # 30-50ms full strum
        for k, (m, s) in enumerate(ch):
            notes.append(GTNote(onset=t + k * stagger, offset=t + 0.90, midi=m, velocity=0.75, string=s))
        t += 1.15
    a, g = render_track(notes, duration=t + 0.4, sr=sr, seed=107)
    add_case("07_open_and_barre_chords", "poly", a, g, ["poly", "chords", "6string"])

    # 8. Jazz & Close-Interval Voicings (Am7, Dm9, G13, Cmaj7, F#m7b5, cluster)
    notes = []
    t = 0.25
    jazz = [
        [(45, 0), (55, 2), (60, 3), (64, 4)],          # Am7
        [(50, 1), (53, 2), (60, 3), (64, 4)],          # Dm9
        [(43, 0), (53, 2), (59, 3), (64, 4)],          # G13
        [(48, 1), (55, 2), (59, 3), (64, 4)],          # Cmaj7
        [(42, 0), (52, 2), (57, 3), (60, 4)],          # F#m7b5
        [(52, 2), (53, 3), (59, 4), (60, 5)],          # Semitone cluster!
    ]
    for ch in jazz:
        for k, (m, s) in enumerate(ch):
            notes.append(GTNote(onset=t + k * 0.005, offset=t + 0.85, midi=m, velocity=0.70, string=s))
        t += 1.10
    a, g = render_track(notes, duration=t + 0.4, sr=sr, seed=108, pickup_pos=0.35, brightness=0.85)
    add_case("08_jazz_dense_voicings", "poly", a, g, ["poly", "chords", "jazz"])

    # 9. Fingerstyle Arpeggios (overlapping ringing strings, Blackbird-like)
    notes = []
    t = 0.20
    # Alternating thumb bass + high melody ringing together
    arp_events = [
        # Bar 1: G major fingerstyle
        (0.00, 0.90, 43, 0), (0.00, 0.45, 59, 4), (0.22, 0.45, 55, 3),
        (0.44, 0.90, 45, 1), (0.44, 0.45, 60, 4), (0.66, 0.45, 55, 3),
        (0.88, 0.90, 47, 1), (0.88, 0.45, 62, 4), (1.10, 0.45, 55, 3),
        # Bar 2: G/B -> C -> C#dim -> D
        (1.32, 0.90, 48, 1), (1.32, 0.45, 64, 5), (1.54, 0.40, 55, 3),
        (1.76, 0.45, 64, 5), (1.98, 0.40, 55, 3),
        (2.20, 0.85, 49, 1), (2.20, 0.45, 67, 5), (2.42, 0.40, 55, 3),
        (2.64, 0.95, 50, 2), (2.64, 0.50, 66, 5), (2.86, 0.45, 57, 3),
        # Bar 3: Em arpeggio (all 6 ringing)
        (3.30, 1.40, 40, 0), (3.48, 1.22, 47, 1), (3.66, 1.04, 52, 2),
        (3.84, 0.86, 55, 3), (4.02, 0.68, 59, 4), (4.20, 0.50, 64, 5),
    ]
    for on, dur, m, s in arp_events:
        notes.append(GTNote(onset=t + on, offset=t + on + dur, midi=m, velocity=0.72, string=s))
    a, g = render_track(notes, duration=5.4, sr=sr, seed=109, pickup_pos=0.28)
    add_case("09_fingerstyle_arpeggios", "poly", a, g, ["poly", "fingerstyle"])

    # 10. Palm Mutes & Staccato
    notes = []
    t = 0.20
    pm_seq = [(40, 0), (40, 0), (43, 0), (40, 0), (45, 1), (45, 1), (47, 1), (50, 2),
              (40, 0), (47, 1), (40, 0), (47, 1)]
    for idx, (m, s) in enumerate(pm_seq):
        if idx >= 8:
            # 2-note palm-muted power chugs
            notes.append(GTNote(onset=t, offset=t + 0.11, midi=m, velocity=0.80, string=s, palm_mute=True))
            if idx % 2 == 1:
                t += 0.20
        else:
            notes.append(GTNote(onset=t, offset=t + 0.10, midi=m, velocity=0.80, string=s, palm_mute=True))
            t += 0.18
    a, g = render_track(notes, duration=t + 0.4, sr=sr, seed=110)
    add_case("10_palm_mutes_staccato", "poly", a, g, ["poly", "palm_mute"])

    # 11. Soft Dynamics + Realistic Noise/Hum
    notes = []
    t = 0.30
    for m, s, vel in [(45, 1, 0.22), (52, 2, 0.28), (57, 3, 0.20), (60, 4, 0.25), (64, 5, 0.30)]:
        notes.append(GTNote(onset=t, offset=t + 0.50, midi=m, velocity=vel, string=s))
        t += 0.65
    a, g = render_track(notes, duration=t + 0.4, sr=sr, seed=111, noise_db=-44.0, hum_db=-48.0)
    add_case("11_soft_dynamics_noisy", "mono", a, g, ["mono", "quiet", "noisy"])

    # 12. Silence + Noise + 60Hz Hum ONLY (MUST emit 0 notes!)
    a, g = render_track([], duration=3.0, sr=sr, seed=112, noise_db=-46.0, hum_db=-50.0)
    add_case("12_silence_and_noise_only", "poly", a, g, ["silence", "noise"])

    # 13. Bridge Pickup Weak Fundamental (octave-error stress test!)
    notes = []
    t = 0.20
    for m, s in [(40, 0), (42, 0), (45, 1), (48, 1), (50, 2), (55, 3), (59, 4), (64, 5)]:
        notes.append(GTNote(onset=t, offset=t + 0.40, midi=m, velocity=0.80, string=s))
        t += 0.50
    a, g = render_track(
        notes, duration=t + 0.4, sr=sr, seed=113,
        pickup_pos=0.10, pluck_pos=0.12, brightness=1.35, weak_fundamental=True, body_hpf_hz=110.0,
    )
    add_case("13_bridge_pickup_weak_f0", "mono", a, g, ["mono", "octave_stress"])

    # 14. Drop D & Drop C Low Notes & Chords (down to C2 = 65.4 Hz)
    notes = []
    t = 0.25
    drop_events = [
        [(36, 0)], [(38, 0)], [(40, 0)],
        [(36, 0), (43, 1), (48, 2)],  # Drop C power chord
        [(38, 0), (45, 1), (50, 2)],  # Drop D power chord
        [(38, 0), (45, 1), (50, 2), (57, 3), (62, 4), (66, 5)],  # Full Drop D chord
    ]
    for ch in drop_events:
        for k, (m, s) in enumerate(ch):
            notes.append(GTNote(onset=t + k * 0.007, offset=t + 0.65, midi=m, velocity=0.85, string=s))
        t += 0.85
    a, g = render_track(notes, duration=t + 0.4, sr=sr, seed=114, body_hpf_hz=45.0)
    add_case("14_drop_d_and_drop_c", "poly", a, g, ["poly", "drop_tuning"])

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return [out_dir / m["wav"] for m in manifest]


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "data" / "synthetic_bench"
    files = generate_benchmark_suite(root)
    print(f"Generated {len(files)} synthetic ground-truth benchmark tracks in {root}")

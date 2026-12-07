"""
FretMIDI v12 Realism Augmentation & Uneven 3..6-Note Chord Synthesizer (Zero Test Leakage).

Specifically engineered to fix two real-world failure modes:
  1. Dropped inner strings in 3..6-note chords ("play 4 notes, only 2 show") — synthesizes
     realistic multi-string strums with -12..0 dB per-string loudness imbalance, 0..48 ms
     human strum stagger, up/down strums, and real Strat/Les Paul/Acoustic single-note samples.
  2. Laptop / Room Microphone Acoustics — realistic short room impulse responses (25..160 ms
     early reflections + diffuse decay), laptop-mic 100..220 Hz low-cut & presence tilt, and
     low-level ambient room noise so both website mic users and direct-cable players get rock-solid
     4/4 chord tracking.
"""
from __future__ import annotations
import math
from typing import Dict, List, Tuple
import numpy as np

from frontend import SR, MIDI_MIN, MIDI_MAX

OPEN_MIDI = [40, 45, 50, 55, 59, 64]

# Common real guitar 3..6-string chord shapes as fret offsets relative to root fret (None = muted string)
# Covers major, minor, 7th, maj7, min7, sus2, sus4, add9, power+oct, jazz shell voicings!
GUITAR_VOICINGS = [
    # 4-note voicings (most common everyday guitar playing!)
    [0, 2, 2, 1, None, None],   # E-shape lower 4
    [None, 0, 2, 2, 1, None],   # Am middle 4
    [None, 0, 2, 2, 2, None],   # A middle 4
    [None, None, 0, 2, 3, 2],   # D-shape top 4
    [None, None, 0, 2, 3, 1],   # Dm-shape top 4
    [None, None, 0, 2, 1, 2],   # D7 top 4
    [None, 3, 2, 0, 1, None],   # C-shape middle 4
    [3, None, 0, 0, 0, 3],      # G-shape split 4
    [0, None, 2, 1, 0, None],   # Jazz E-root 4-note shell
    [None, 0, None, 2, 1, 0],   # Jazz A-root 4-note shell
    [0, 2, 0, 1, None, None],   # E7 lower 4
    [None, 2, 0, 0, 3, None],   # G/B 4-note
    [None, 0, 2, 0, 1, None],   # Am7 4-note
    [None, 0, 2, 1, 2, None],   # Amaj7 4-note
    [0, 2, 2, 0, None, None],   # Em lower 4
    [None, None, 2, 2, 1, 0],   # Am top 4
    [None, None, 2, 1, 0, 0],   # E top 4
    [None, 3, 2, 0, 0, None],   # Cmaj7 4-note
    # 5-note voicings
    [None, 0, 2, 2, 1, 0],      # Am 5-str
    [None, 0, 2, 2, 2, 0],      # A 5-str
    [None, 3, 2, 0, 1, 0],      # C 5-str
    [None, 0, 2, 0, 1, 0],      # Am7 5-str
    [None, 0, 2, 1, 2, 0],      # Amaj7 5-str
    [0, 2, 2, 1, 0, None],      # E lower 5
    # 6-note voicings
    [0, 2, 2, 1, 0, 0],         # E barre 6-str
    [0, 2, 2, 0, 0, 0],         # Em barre 6-str
    [3, 2, 0, 0, 0, 3],         # G open 6-str
    [3, 2, 0, 0, 3, 3],         # G5/D 6-str
    [0, 2, 0, 1, 0, 0],         # E7 barre 6-str
    [0, 2, 0, 0, 0, 0],         # Em7 barre 6-str
    # 3-note triads & power+octaves
    [0, 2, 2, None, None, None],
    [None, 0, 2, 2, None, None],
    [None, None, 0, 2, 3, None],
    [None, None, None, 2, 3, 2],
    [None, None, None, 0, 1, 0],
]


def _fft_causal_convolve(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Exact strictly-causal linear convolution using pure NumPy rfft."""
    n = len(x)
    m = len(ir)
    nfft = 1 << int(math.ceil(math.log2(max(2, n + m - 1))))
    y = np.fft.irfft(np.fft.rfft(x, n=nfft) * np.fft.rfft(ir, n=nfft), n=nfft)
    return y[:n].astype(np.float32)


def _causal_1pole_lp(x: np.ndarray, fc: float) -> np.ndarray:
    """Fast strictly-causal 1-pole low-pass filter (via 64-tap truncated exponential IR in pure NumPy)."""
    a = float(math.exp(-2.0 * math.pi * fc / float(SR)))
    k = np.arange(96, dtype=np.float32)
    h = (1.0 - a) * (a ** k)
    return _fft_causal_convolve(x, h)


def _causal_1pole_hp(x: np.ndarray, fc: float) -> np.ndarray:
    """Fast strictly-causal 1-pole high-pass filter (x - LP(x), 0 ms phase shift on transients!)."""
    return (x - _causal_1pole_lp(x, fc)).astype(np.float32)


def apply_room_mic_aug(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate playing acoustic or electric guitar near a laptop / phone / room microphone:
      - Short realistic room IR (early desk/wall reflections + 35..150 ms diffuse RT60)
      - Laptop mic EQ (100..220 Hz low-cut + subtle 2..5 kHz presence tilt or dark roll-off)
      - Mild room floor noise (-60..-47 dBFS)
    Zero future shift: IR starts with direct dry impulse at sample 0 (strictly causal!).
    """
    x = audio.astype(np.float32, copy=True)
    n = len(x)

    # 1. Strictly-causal short room impulse response (direct sound at t=0!)
    if rng.random() < 0.85:
        rt60 = float(rng.uniform(0.045, 0.165))
        ir_len = max(128, int(min(0.18, rt60 * 1.4) * SR))
        t_ir = np.arange(ir_len, dtype=np.float32) / float(SR)
        decay = np.exp(-6.9078 * t_ir / rt60).astype(np.float32)
        ir = rng.standard_normal(ir_len).astype(np.float32) * decay * float(rng.uniform(0.06, 0.24))
        for _ in range(int(rng.integers(2, 6))):
            d_samp = int(rng.uniform(0.002, 0.018) * SR)
            if d_samp < ir_len:
                ir[d_samp] += float(rng.uniform(-0.32, 0.32))
        ir[0] = 1.0
        ir[1:] = _causal_1pole_lp(ir[1:], float(rng.uniform(3500.0, 7500.0)))
        y = _fft_causal_convolve(x, ir)
        r_in = float(np.sqrt(np.mean(x * x) + 1e-10))
        r_out = float(np.sqrt(np.mean(y * y) + 1e-10))
        x = y * (r_in / r_out)

    # 2. Laptop / condenser mic EQ tilt (HPF 90..220 Hz, optional gentle LPF 4.2..8.5 kHz)
    if rng.random() < 0.80:
        x = _causal_1pole_hp(x, float(rng.uniform(90.0, 220.0)))
    if rng.random() < 0.45:
        x = _causal_1pole_lp(x, float(rng.uniform(4200.0, 8500.0)))

    # 3. Mild ambient laptop-room noise floor (-60..-47 dBFS)
    if rng.random() < 0.65:
        n_amp = 10.0 ** (float(rng.uniform(-60.0, -47.0)) / 20.0)
        x = x + rng.standard_normal(n).astype(np.float32) * n_amp

    peak = float(np.max(np.abs(x)))
    if peak > 0.98:
        x = x * (0.98 / peak)
    return x.astype(np.float32)


def _mix_bank_note(
    bank,
    out: np.ndarray,
    notes: List[Dict],
    rng: np.random.Generator,
    m: int,
    s_idx: int,
    t0: float,
    t_end: float,
    gain_db: float,
    chunk_samples: int,
    flesh_lpf_hz: float = 0.0,
) -> bool:
    """Mix one real physical single-note DI recording from `bank` into `out` and append GT note."""
    pool = bank.by_midi_str.get((m, s_idx)) or bank.by_midi.get(m)
    if not pool:
        return False
    clip_raw = pool[int(rng.integers(0, len(pool)))]
    clip = np.asarray(clip_raw[0] if isinstance(clip_raw, tuple) else clip_raw, dtype=np.float32)
    if len(clip) < 512:
        return False
    rms_c = float(np.sqrt(np.mean(clip[: min(len(clip), int(0.25 * SR))] ** 2) + 1e-10))
    if rms_c < 1e-5:
        return False
    gain = (0.095 / rms_c) * (10.0 ** (float(gain_db) / 20.0))

    s0 = int(round(t0 * SR))
    s1 = min(chunk_samples, int(round(t_end * SR)))
    avail = min(s1 - s0, len(clip))
    if avail < int(0.055 * SR):
        return False

    seg = clip[:avail].copy() * gain
    if flesh_lpf_hz > 0.0:
        att_n = min(avail, int(0.045 * SR))
        seg[:att_n] = _causal_1pole_lp(seg[:att_n], flesh_lpf_hz)

    fade = min(int(0.012 * SR), avail // 3)
    if fade > 4:
        seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    out[s0 : s0 + avail] += seg

    vel = float(np.clip(0.90 + 0.048 * float(gain_db), 0.28, 0.96))
    notes.append({
        "onset": float(t0),
        "offset": float((s0 + avail) / float(SR)),
        "midi": int(m),
        "string": int(s_idx),
        "canonical_string": int(s_idx),
        "velocity": vel,
        "canonical_vel": vel,
        "valid_hex": (int(s_idx) >= 0),
        "valid_vel": True,
        "artic_cls": 0,
    })
    return True


def sample_uneven_chord_chunk(
    bank,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
) -> Tuple[np.ndarray, List[Dict], None]:
    """
    Synthesize realistic 3..6-note guitar chord progressions from real single-note DI recordings
    with EXPLICIT per-string loudness imbalance (-11..0 dB across strings in the same chord!)
    and realistic strum stagger (0..45 ms) so the network learns to NEVER drop softer 2nd/3rd/4th
    strings in a 4-note or 6-note chord!
    """
    out = np.zeros(chunk_samples, dtype=np.float32)
    notes: List[Dict] = []

    max_ch = max(2, int(round(chunk_sec / 0.42)) + 1)
    n_chords = int(rng.integers(1, min(6, max_ch)))
    t_cur = float(rng.uniform(0.03, min(0.18, chunk_sec * 0.16)))
    gap_base = max(0.32, (chunk_sec - t_cur - 0.08) / max(1, n_chords))

    for _ci in range(n_chords):
        if t_cur >= chunk_sec - 0.18:
            break
        shape = GUITAR_VOICINGS[int(rng.integers(0, len(GUITAR_VOICINGS)))]
        base_fret = int(rng.integers(0, 11))
        str_notes = []
        for s_idx, rel_f in enumerate(shape):
            if rel_f is None:
                continue
            m = OPEN_MIDI[s_idx] + base_fret + rel_f
            if MIDI_MIN <= m <= MIDI_MAX:
                str_notes.append((s_idx, m))
        if len(str_notes) < 3:
            continue

        strum_type = rng.random()
        if strum_type < 0.30:
            delays = rng.uniform(0.0, 0.006, size=len(str_notes))
        elif strum_type < 0.72:
            step_s = float(rng.uniform(0.004, 0.013))
            delays = np.arange(len(str_notes), dtype=np.float32) * step_s + rng.uniform(0.0, 0.003, size=len(str_notes))
        else:
            step_s = float(rng.uniform(0.004, 0.012))
            delays = np.arange(len(str_notes) - 1, -1, -1, dtype=np.float32) * step_s + rng.uniform(0.0, 0.003, size=len(str_notes))

        dur_hi = max(0.28, min(1.35, gap_base * 0.96))
        dur_lo = min(0.22, dur_hi - 0.04)
        dur_chord = float(rng.uniform(dur_lo, dur_hi))
        t_end_chord = min(chunk_sec - 0.02, t_cur + dur_chord)

        gains_db = rng.uniform(-11.0, 0.0, size=len(str_notes))
        gains_db[int(rng.integers(0, len(str_notes)))] = 0.0

        for (s_idx, m), d_sec, g_db in zip(str_notes, delays, gains_db):
            t0 = t_cur + float(d_sec)
            if t0 < t_end_chord - 0.06:
                _mix_bank_note(bank, out, notes, rng, m, s_idx, t0, t_end_chord, float(g_db), chunk_samples)

        t_cur += float(rng.uniform(gap_base * 0.78, gap_base * 1.15))

    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = out * (0.95 / peak)
    return out.astype(np.float32), notes, None


_FF_SHAPES: List[List[Tuple[int, int]]] = [
    [(40, 0), (47, 1), (52, 2), (55, 3), (59, 4), (64, 5)],  # Em
    [(40, 0), (47, 1), (52, 2), (56, 3), (59, 4), (64, 5)],  # E
    [(43, 0), (47, 1), (50, 2), (55, 3), (59, 4), (67, 5)],  # G
    [(45, 1), (52, 2), (57, 3), (60, 4), (64, 5)],           # Am
    [(48, 1), (52, 2), (55, 3), (60, 4), (64, 5)],           # C
    [(50, 2), (57, 3), (62, 4), (66, 5)],                    # D
    [(50, 2), (57, 3), (60, 4), (65, 5)],                    # Dm7
    [(41, 0), (48, 1), (53, 2), (57, 3), (60, 4), (65, 5)],  # F barre
    [(43, 0), (50, 1), (55, 2), (59, 3), (62, 4), (67, 5)],  # G barre
    [(45, 0), (52, 1), (57, 2), (61, 3), (64, 4), (69, 5)],  # A barre
    [(40, 0), (47, 1), (50, 2), (57, 3), (59, 4), (67, 5)],  # Em7/11
    [(45, 1), (52, 2), (55, 3), (60, 4), (67, 5)],           # Am7
]


def _numpy_soft_lpf(x: np.ndarray, alpha: float) -> np.ndarray:
    """Fast pure-NumPy causal exponential damping/warmth filter (flesh-pad pluck!)."""
    if len(x) < 4 or alpha >= 0.99:
        return x
    # Exact causal EMA via small block vectorized approximation or IIR loop over short note (<1.5s)
    # Use vectorized 3-tap binomial smooth repeated k times for speed + zero scipy!
    out = x.copy()
    n_passes = 2 if alpha < 0.45 else 1
    for _ in range(n_passes):
        p = np.pad(out, (2, 0), mode="edge")
        out = (0.20 * p[:-2] + 0.35 * p[1:-1] + 0.45 * p[2:]).astype(np.float32)
    return out


def sample_fast_fingerstyle_chunk(
    chord6_bank,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
    force_style: Optional[str] = None,
) -> Tuple[np.ndarray, List[Dict], None]:
    """
    v13 True 0ms-Gap Per-String Damped Fast Fingerstyle Generator (Pure NumPy):
      - 6 independent physical string buffers (`str_buf[0..5]`) so other strings let-ring
        continuously while re-plucking the SAME string damps over 3-7 ms right before attack
        and truncates previous same-string note's ground-truth offset cleanly at `t_on` (0ms gap).
      - Covers 4 real fingerstyle challenges:
        (1) travis: alternating thumb bass + syncopated soft treble (65-145 ms gaps)
        (2) arpeggio: rolling classical P-i-m-a across chord changes (65-115 ms per pluck)
        (3) tremolo_pedal: rapid same-string/same-pitch re-plucks (65-125 ms intervals!)
        (4) pinch_groove: thumb bass + 2-3-note staggered pinches with -13..-2 dB treble!
    """
    from train import augment_guitar_audio

    style = force_style or str(rng.choice(
        [
            "travis", "arpeggio", "tremolo_pedal", "pinch_groove",
            "bluegrass_roll", "classical_counterpoint", "fast_crosspick_run",
        ],
        p=[0.18, 0.14, 0.12, 0.10, 0.18, 0.16, 0.12],
    ))
    str_buf = np.zeros((6, chunk_samples), dtype=np.float32)
    active_on_str: List[Optional[Dict]] = [None] * 6
    notes: List[Dict] = []

    def _pluck(t_on: float, midi: int, s: int, gain_db: float, flesh_soft: bool = False):
        if t_on < 0.01 or t_on >= chunk_sec - 0.075:
            return
        i_on = int(round(t_on * SR))
        if i_on >= chunk_samples - 256:
            return

        # 0ms-gap per-string physical damping: truncate active note on SAME string s cleanly!
        prev_nt = active_on_str[s]
        if prev_nt is not None and float(prev_nt["offset"]) > t_on:
            prev_nt["offset"] = float(t_on)
            damp_samp = int(rng.integers(66, 155))  # 3-7 ms finger-touch damping right before re-pluck
            d0 = max(0, i_on - damp_samp)
            if i_on > d0:
                fade = (0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, i_on - d0, dtype=np.float32)))).astype(np.float32)
                str_buf[s, d0:i_on] *= fade
            str_buf[s, i_on:] = 0.0

        clip, cs = chord6_bank.get_note_for_string(midi, s, rng)
        if clip is None or len(clip) < int(0.08 * SR):
            return
        seg = clip[: min(len(clip), int(rng.uniform(0.45, 1.35) * SR))].astype(np.float32).copy()
        if flesh_soft:
            seg = _numpy_soft_lpf(seg, 0.42)
        gain_lin = 10.0 ** (gain_db / 20.0)
        seg *= gain_lin

        max_copy = min(len(seg), chunk_samples - i_on)
        if max_copy <= 64:
            return
        fade_tail = min(96, max_copy // 4)
        seg_slice = seg[:max_copy].copy()
        if fade_tail > 4:
            seg_slice[-fade_tail:] *= np.linspace(1.0, 0.0, fade_tail, dtype=np.float32)
        str_buf[s, i_on : i_on + max_copy] += seg_slice

        t_off = min(chunk_sec, t_on + float(max_copy) / float(SR))
        vel = float(np.clip(0.30 + 0.58 * (gain_lin / 1.12), 0.16, 0.96))
        nt = {
            "onset": float(t_on),
            "offset": float(t_off),
            "midi": int(midi),
            "velocity": vel,
            "string": int(s),
            "canonical_string": int(cs),
            "canonical_vel": None,
            "articulation": "NO",
        }
        notes.append(nt)
        active_on_str[s] = nt

    t = float(rng.uniform(0.05, 0.12))
    shape_idx = int(rng.integers(0, len(_FF_SHAPES)))
    cur_shape = _FF_SHAPES[shape_idx]

    if style == "travis":
        step = float(rng.uniform(0.072, 0.135))
        bass_notes = [ns for ns in cur_shape if ns[1] <= 2]
        treb_notes = [ns for ns in cur_shape if ns[1] >= 2]
        beat = 0
        while t < chunk_sec - 0.10:
            if beat > 0 and beat % int(rng.integers(10, 17)) == 0:
                cur_shape = _FF_SHAPES[int(rng.integers(0, len(_FF_SHAPES)))]
                bass_notes = [ns for ns in cur_shape if ns[1] <= 2]
                treb_notes = [ns for ns in cur_shape if ns[1] >= 2]
            if beat % 2 == 0:
                bm, bs = bass_notes[(beat // 2) % len(bass_notes)]
                _pluck(t, bm, bs, float(rng.uniform(-3.0, 1.5)), flesh_soft=False)
                if rng.random() < 0.42:
                    tm, ts = treb_notes[int(rng.integers(0, len(treb_notes)))]
                    if ts != bs:
                        _pluck(t + float(rng.uniform(0.0, 0.008)), tm, ts, float(rng.uniform(-12.5, -2.5)), flesh_soft=True)
            else:
                tm, ts = treb_notes[beat % len(treb_notes)]
                _pluck(t, tm, ts, float(rng.uniform(-13.0, -2.0)), flesh_soft=(rng.random() < 0.70))
            t += step * float(rng.uniform(0.92, 1.08))
            beat += 1

    elif style == "arpeggio":
        step = float(rng.uniform(0.068, 0.112))
        chord_idx = shape_idx
        while t < chunk_sec - 0.10:
            voicing = _FF_SHAPES[chord_idx % len(_FF_SHAPES)]
            order = voicing + list(reversed(voicing[1:-1])) if len(voicing) >= 4 else voicing
            for idx_n, (m, s) in enumerate(order):
                if t >= chunk_sec - 0.09:
                    break
                is_treble = (s >= 3)
                gdb = float(rng.uniform(-12.5, -2.0)) if is_treble else float(rng.uniform(-3.5, 1.5))
                _pluck(t, m, s, gdb, flesh_soft=(is_treble and rng.random() < 0.65))
                t += step * float(rng.uniform(0.93, 1.07))
            chord_idx += 1

    elif style == "tremolo_pedal":
        # Intense same-string rapid re-plucking & classical tremolo (65-125 ms intervals!)
        step = float(rng.uniform(0.065, 0.115))
        bass_pair = [ns for ns in cur_shape if ns[1] <= 2][:2]
        treb_note = cur_shape[-1]
        count = 0
        while t < chunk_sec - 0.10:
            if count > 0 and count % 16 == 0:
                cur_shape = _FF_SHAPES[int(rng.integers(0, len(_FF_SHAPES)))]
                bass_pair = [ns for ns in cur_shape if ns[1] <= 2][:2]
                treb_note = cur_shape[-1]
            if count % 4 == 0:
                bm, bs = bass_pair[(count // 4) % len(bass_pair)]
                _pluck(t, bm, bs, float(rng.uniform(-2.5, 1.5)), flesh_soft=False)
            else:
                tm, ts = treb_note
                _pluck(t, tm, ts, float(rng.uniform(-11.5, -2.0)), flesh_soft=(rng.random() < 0.60))
            t += step * float(rng.uniform(0.94, 1.06))
            count += 1

    elif style == "bluegrass_roll":
        # Fast bluegrass Scruggs/Carter crosspicking rolls, alternating boom-chick bass,
        # open-string drones, and rapid G/C/D/A/E runs (50-84 ms = 12-20 notes/sec!)
        bg_keys = [
            # G major bluegrass (open G, C, D7 voicings + G-run pentatonic/major scale)
            (
                [[(43, 0), (47, 1), (50, 2), (55, 3), (59, 4), (67, 5)],
                 [(48, 1), (52, 2), (55, 3), (60, 4), (64, 5)],
                 [(50, 2), (57, 3), (62, 4), (66, 5), (60, 4)]],
                [(43, 0), (45, 0), (47, 1), (48, 1), (50, 2), (52, 2), (54, 2), (55, 3),
                 (57, 3), (59, 4), (60, 4), (62, 4), (64, 5), (66, 5), (67, 5)],
            ),
            # C major bluegrass / Carter family
            (
                [[(48, 1), (52, 2), (55, 3), (60, 4), (64, 5)],
                 [(41, 0), (48, 1), (53, 2), (57, 3), (60, 4), (65, 5)],
                 [(43, 0), (47, 1), (50, 2), (55, 3), (59, 4), (65, 5)]],
                [(43, 0), (45, 1), (47, 1), (48, 1), (50, 2), (52, 2), (53, 2), (55, 3),
                 (57, 3), (59, 4), (60, 4), (62, 4), (64, 5), (65, 5), (67, 5)],
            ),
            # D major / A major bluegrass crosspicking
            (
                [[(50, 2), (57, 3), (62, 4), (66, 5), (45, 1)],
                 [(43, 0), (47, 1), (50, 2), (55, 3), (59, 4), (62, 4)],
                 [(45, 1), (52, 2), (57, 3), (61, 3), (64, 5)]],
                [(45, 1), (47, 1), (49, 1), (50, 2), (52, 2), (54, 2), (55, 3), (57, 3),
                 (59, 4), (61, 4), (62, 4), (64, 5), (66, 5), (67, 5), (69, 5)],
            ),
        ]
        chords_k, scale_k = bg_keys[int(rng.integers(0, len(bg_keys)))]
        step = float(rng.uniform(0.050, 0.084))  # 12..20 notes/sec blazing bluegrass!
        roll_patterns = [
            [0, 1, 2, 0, 1, 2, 0, 2],  # Forward roll (T-I-M-T-I-M-T-M)
            [2, 1, 0, 2, 1, 0, 1, 2],  # Backward roll (M-I-T-M-I-T-I-M)
            [0, 1, 2, 1, 0, 2, 1, 0],  # Forward-reverse / Carter crosspick
            [0, 2, 1, 2, 0, 1, 2, 1],  # Alternating thumb roll
        ]
        pat = roll_patterns[int(rng.integers(0, len(roll_patterns)))]
        beat = 0
        c_idx = 0
        bg_dir = 1
        bg_cur = 0
        while t < chunk_sec - 0.08:
            if beat > 0 and beat % 16 == 0:
                c_idx = (c_idx + 1) % len(chords_k)
                if rng.random() < 0.45:
                    pat = roll_patterns[int(rng.integers(0, len(roll_patterns)))]
            ch = chords_k[c_idx]
            bass_c = [ns for ns in ch if ns[1] <= 2] or ch[:2]
            treb_c = [ns for ns in ch if ns[1] >= 2] or ch[-3:]
            # Every 3rd bar inject a rapid 8-note bluegrass scalar G-run / flatpick lick!
            if (beat % 24) >= 16 and len(scale_k) >= 8:
                run_off = (beat % 24) - 16
                if run_off == 0:
                    base_i = int(rng.integers(0, max(1, len(scale_k) - 8)))
                    bg_dir = 1 if rng.random() < 0.5 else -1
                    bg_cur = base_i if bg_dir > 0 else min(len(scale_k) - 1, base_i + 7)
                else:
                    bg_cur = int(np.clip(bg_cur + bg_dir, 0, len(scale_k) - 1))
                sm, ss = scale_k[bg_cur]
                _pluck(t, sm, ss, float(rng.uniform(-5.5, 1.5)), flesh_soft=False)
                # Occasional simultaneous open-string drone or double-stop
                if run_off == 0 and rng.random() < 0.5:
                    bm, bs = bass_c[0]
                    if bs != ss:
                        _pluck(t + float(rng.uniform(0.0, 0.005)), bm, bs, float(rng.uniform(-4.0, 1.0)), flesh_soft=False)
            else:
                slot = pat[beat % len(pat)]
                if beat % 4 == 0:
                    bm, bs = bass_c[(beat // 4) % len(bass_c)]
                    _pluck(t, bm, bs, float(rng.uniform(-2.5, 1.8)), flesh_soft=False)
                    if rng.random() < 0.35:
                        tm, ts = treb_c[slot % len(treb_c)]
                        if ts != bs:
                            _pluck(t + float(rng.uniform(0.0, 0.006)), tm, ts, float(rng.uniform(-9.5, -1.0)), flesh_soft=False)
                else:
                    tm, ts = treb_c[slot % len(treb_c)]
                    _pluck(t, tm, ts, float(rng.uniform(-9.5, 0.5)), flesh_soft=(rng.random() < 0.25))
            t += step * float(rng.uniform(0.93, 1.07))
            beat += 1

    elif style == "classical_counterpoint":
        # Classical nylon/fingerstyle Bach/Sor/Tarrega:
        # Independent sustaining thumb bass (strings 0-2) + fast upper arpeggio/scale counterpoint
        # + occasional Recuerdos-style p-a-m-i rapid tremolo (52-88 ms, soft flesh/nail attacks!)
        step = float(rng.uniform(0.054, 0.092))
        cl_scales = [
            # Am / C harmonic & natural minor classical positions
            [(40, 0), (45, 1), (47, 1), (48, 1), (50, 2), (52, 2), (53, 2), (55, 3),
             (56, 3), (57, 3), (59, 4), (60, 4), (62, 4), (64, 5), (65, 5), (67, 5), (69, 5), (71, 5), (72, 5)],
            # Em / G classical positions
            [(40, 0), (42, 0), (43, 0), (45, 1), (47, 1), (48, 1), (50, 2), (52, 2),
             (54, 2), (55, 3), (57, 3), (59, 4), (60, 4), (62, 4), (64, 5), (66, 5), (67, 5), (71, 5)],
            # Dm / F classical positions
            [(41, 0), (45, 1), (46, 1), (48, 1), (50, 2), (52, 2), (53, 2), (55, 3),
             (57, 3), (58, 3), (60, 4), (61, 4), (62, 4), (64, 5), (65, 5), (67, 5), (69, 5)],
        ]
        sc = cl_scales[int(rng.integers(0, len(cl_scales)))]
        bass_pool = [ns for ns in sc if ns[1] <= 2]
        treb_pool = [ns for ns in sc if ns[1] >= 2]
        use_tremolo = (rng.random() < 0.35)
        b_idx = int(rng.integers(0, len(bass_pool)))
        m_idx = int(rng.integers(max(0, len(treb_pool) // 2 - 2), len(treb_pool)))
        beat = 0
        while t < chunk_sec - 0.08:
            if use_tremolo:
                # Classic p-a-m-i 4-step cycle: 1 thumb bass + 3 rapid same-string melody tremolos
                if beat % 4 == 0:
                    if beat > 0 and beat % 8 == 0:
                        b_idx = int(np.clip(b_idx + int(rng.choice([-2, -1, 1, 2])), 0, len(bass_pool) - 1))
                    if beat > 0 and beat % 4 == 0 and rng.random() < 0.65:
                        m_idx = int(np.clip(m_idx + int(rng.choice([-2, -1, 0, 1, 2])), 0, len(treb_pool) - 1))
                    bm, bs = bass_pool[b_idx]
                    _pluck(t, bm, bs, float(rng.uniform(-4.5, 1.0)), flesh_soft=True)
                else:
                    tm, ts = treb_pool[m_idx]
                    _pluck(t, tm, ts, float(rng.uniform(-12.5, -2.5)), flesh_soft=True)
            else:
                # 2-voice Bach-style counterpoint: steady quarter/half bass + rapid 16th treble + inner chord tone
                if beat % 4 == 0:
                    b_idx = int(np.clip(b_idx + int(rng.choice([-2, -1, 1, 2])), 0, len(bass_pool) - 1))
                    bm, bs = bass_pool[b_idx]
                    _pluck(t, bm, bs, float(rng.uniform(-3.5, 1.2)), flesh_soft=(rng.random() < 0.6))
                    tm, ts = treb_pool[m_idx]
                    if ts != bs:
                        _pluck(t + float(rng.uniform(0.0, 0.006)), tm, ts, float(rng.uniform(-12.0, -2.0)), flesh_soft=True)
                else:
                    m_idx = int(np.clip(m_idx + int(rng.choice([-2, -1, 1, 2])), 0, len(treb_pool) - 1))
                    tm, ts = treb_pool[m_idx]
                    _pluck(t, tm, ts, float(rng.uniform(-13.5, -2.0)), flesh_soft=True)
            t += step * float(rng.uniform(0.93, 1.07))
            beat += 1

    elif style == "fast_crosspick_run":
        # Ultra-fast alternating-string scalar runs (classical picado & bluegrass flatpicking,
        # 48-74 ms per note!) across 2-3 octaves with occasional ringing open pedal string
        step = float(rng.uniform(0.048, 0.074))
        root_off = int(rng.integers(0, 7))
        intervals = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.55 else [0, 2, 3, 5, 7, 8, 10]
        run_notes = []
        for oct_i in range(3):
            for iv in intervals:
                m = 40 + root_off + 12 * oct_i + iv
                if MIDI_MIN <= m <= MIDI_MAX:
                    # Pick natural guitar string for pitch m
                    cand_s = [s for s in range(6) if 0 <= (m - OPEN_MIDI[s]) <= 15]
                    if cand_s:
                        s_pick = cand_s[min(len(cand_s) - 1, max(0, len(cand_s) // 2))]
                        run_notes.append((m, s_pick))
        idx_r = int(rng.integers(0, max(1, len(run_notes) // 2)))
        direction = 1 if rng.random() < 0.6 else -1
        pedal_note = (OPEN_MIDI[int(rng.integers(0, 3))], int(rng.integers(0, 3)))
        pedal_note = (OPEN_MIDI[pedal_note[1]], pedal_note[1])
        beat = 0
        while t < chunk_sec - 0.08 and run_notes:
            m, s = run_notes[idx_r]
            _pluck(t, m, s, float(rng.uniform(-8.5, 1.0)), flesh_soft=(rng.random() < 0.45))
            if beat % 8 == 0 and rng.random() < 0.45 and pedal_note[1] != s:
                _pluck(t + float(rng.uniform(0.0, 0.005)), pedal_note[0], pedal_note[1], float(rng.uniform(-4.0, 0.5)), flesh_soft=True)
            if rng.random() < 0.14 or idx_r <= 0 or idx_r >= len(run_notes) - 1:
                direction = 1 if idx_r <= 0 else (-1 if idx_r >= len(run_notes) - 1 else -direction)
            idx_r = int(np.clip(idx_r + direction * int(rng.choice([1, 1, 1, 2])), 0, len(run_notes) - 1))
            t += step * float(rng.uniform(0.93, 1.07))
            beat += 1

    else:  # pinch_groove
        step = float(rng.uniform(0.090, 0.148))
        count = 0
        while t < chunk_sec - 0.10:
            if count > 0 and count % 8 == 0:
                cur_shape = _FF_SHAPES[int(rng.integers(0, len(_FF_SHAPES)))]
            bm, bs = cur_shape[0]
            _pluck(t, bm, bs, float(rng.uniform(-2.5, 1.5)), flesh_soft=False)
            if count % 2 == 0 and len(cur_shape) >= 3:
                k_pinch = min(len(cur_shape) - 1, int(rng.integers(2, 4)))
                for pj in range(k_pinch):
                    pm, ps = cur_shape[-(pj + 1)]
                    if ps != bs:
                        _pluck(t + float(rng.uniform(0.0, 0.008)), pm, ps, float(rng.uniform(-12.0, -2.5)), flesh_soft=True)
            t += step * float(rng.uniform(0.92, 1.08))
            count += 1

    audio = np.sum(str_buf, axis=0).astype(np.float32)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.88:
        audio *= 0.88 / peak
    # Realistic mix of warm fingerstyle DI + acoustic-colored pickup response (pure causal aug)
    if rng.random() < 0.72:
        audio = augment_guitar_audio(audio, rng, is_electric_di=bool(rng.random() < 0.65), v6_physics=True)
    return audio, notes, None


def build_ff_0ms_val_suite(
    chord6_bank,
    n_tracks: int = 12,
    chunk_sec: float = 4.5,
    seed: int = 131313,
) -> List[Tuple[str, List[Dict], float, np.ndarray]]:
    """Deterministic zero-leak 0ms-gap fingerstyle validation suite (never touches P05/P3/EGDB test/chord6)."""
    rng = np.random.default_rng(seed)
    styles = ["travis", "arpeggio", "tremolo_pedal", "pinch_groove"]
    chunk_samples = int(round(chunk_sec * SR))
    out = []
    for k in range(n_tracks):
        st = styles[k % len(styles)]
        aud, notes, _ = sample_fast_fingerstyle_chunk(chord6_bank, rng, chunk_samples, chunk_sec, force_style=st)
        if k % 3 == 2:
            aud = apply_room_mic_aug(aud, rng)
        out.append((f"ff0ms_{st}_{k:02d}", notes, chunk_sec, aud))
    return out


def build_cb_fast_val_suite(
    chord6_bank,
    n_tracks: int = 12,
    chunk_sec: float = 4.5,
    seed: int = 141414,
) -> List[Tuple[str, List[Dict], float, np.ndarray]]:
    """Deterministic zero-leak fast Classical & Bluegrass fingerstyle validation suite (48-92 ms plucks)."""
    rng = np.random.default_rng(seed)
    styles = ["bluegrass_roll", "classical_counterpoint", "fast_crosspick_run"]
    chunk_samples = int(round(chunk_sec * SR))
    out = []
    for k in range(n_tracks):
        st = styles[k % len(styles)]
        aud, notes, _ = sample_fast_fingerstyle_chunk(chord6_bank, rng, chunk_samples, chunk_sec, force_style=st)
        if k % 2 == 1:
            aud = apply_room_mic_aug(aud, rng)
        out.append((f"cb_fast_{st}_{k:02d}", notes, chunk_sec, aud))
    return out


def _legacy_sample_fast_fingerstyle_chunk(
    bank,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
) -> Tuple[np.ndarray, List[Dict], None]:
    """
    Synthesize realistic fast fingerstyle / Travis-picking / arpeggio guitar phrases:
      - Sustained ringing bass thumb notes (strings 0..2, 0.45..1.10s) overlapping rapid
        55..135 ms treble finger-plucks (strings 2..5)
      - Simultaneous bass+treble pinches (including +12 octave and +19 12th intervals!)
      - Rapid repeated plucks on the same string/pitch (60..130 ms apart)
      - Soft flesh-pad attack roll-off (2.0..4.5 kHz causal LPF on first 45 ms) + realistic
        -10..-1 dB finger dynamics under an already-ringing chord bass!
    """
    out = np.zeros(chunk_samples, dtype=np.float32)
    notes: List[Dict] = []

    step_sec = float(rng.uniform(0.058, 0.130))  # 7.7 .. 17.2 notes/sec fast fingerpicking!
    n_sections = 2 if chunk_sec >= 2.2 else 1
    sec_split = chunk_sec / float(n_sections)

    for sec_i in range(n_sections):
        t_block_start = sec_i * sec_split + (0.04 if sec_i == 0 else 0.0)
        t_block_end = min(chunk_sec - 0.04, (sec_i + 1) * sec_split - 0.02)
        if t_block_end - t_block_start < 0.35:
            continue

        # Pick a full 4..6 string chord shape so both bass + upper treble strings exist
        shape = GUITAR_VOICINGS[int(rng.integers(0, len(GUITAR_VOICINGS)))]
        base_fret = int(rng.integers(0, 9))
        str_notes: List[Tuple[int, int]] = []
        for s_idx, rel_f in enumerate(shape):
            if rel_f is None:
                continue
            m = OPEN_MIDI[s_idx] + base_fret + rel_f
            if MIDI_MIN <= m <= MIDI_MAX:
                str_notes.append((s_idx, m))
        if len(str_notes) < 3:
            continue

        bass_list = str_notes[: max(1, min(2, len(str_notes) // 2))]
        high_list = str_notes[max(1, len(str_notes) - 3) :]

        # Track last offset per pitch so rapid same-pitch re-plucks don't overlap identically in GT
        last_pitch_end: Dict[int, float] = {}
        t = t_block_start + float(rng.uniform(0.0, 0.03))
        idx_step = 0
        high_seq = [high_list[k % len(high_list)] for k in range(max(4, len(high_list) * 2))]
        if rng.random() < 0.45:
            # Repeated-note pattern (e.g., pedal-tone / classical tremolo: [b, m, h, h, b, h, m, h])
            high_seq = [high_list[0], high_list[-1], high_list[-1], high_list[min(1, len(high_list) - 1)]]

        while t < t_block_end - 0.08:
            is_thumb = (idx_step % 2 == 0)
            is_pinch = (idx_step % 4 == 0) or (idx_step == 0)

            if is_thumb:
                bs, bm = bass_list[(idx_step // 2) % len(bass_list)]
                b_hi = max(0.10, min(1.05, t_block_end - t))
                b_lo = min(0.42, b_hi * 0.75)
                b_dur = float(rng.uniform(b_lo, b_hi))
                b_end = min(t_block_end, t + b_dur)
                if b_end - t >= 0.07:
                    g_db = float(rng.uniform(-3.0, 0.5))
                    # Avoid identical overlap if same bass pitch restarts
                    if last_pitch_end.get(bm, -1.0) > t:
                        b_t0 = last_pitch_end[bm] + 0.005
                    else:
                        b_t0 = t
                    if b_end - b_t0 >= 0.065:
                        _mix_bank_note(bank, out, notes, rng, bm, bs, b_t0, b_end, g_db, chunk_samples,
                                       flesh_lpf_hz=float(rng.uniform(2200.0, 4600.0)) if rng.random() < 0.6 else 0.0)
                        last_pitch_end[bm] = b_end

            if is_pinch or not is_thumb:
                hs, hm = high_seq[idx_step % len(high_seq)]
                # Occasional +12/+19 pinch test with bass
                if is_pinch and is_thumb and hm == bm and len(high_list) > 1:
                    hs, hm = high_list[-1]
                # Rapid repeated same-pitch notes shorten previous note cleanly (55..110 ms duration!)
                next_t = t + step_sec
                h_hi = max(0.08, min(0.45, step_sec * 2.2))
                h_lo = min(step_sec * 0.72, h_hi * 0.75)
                h_dur = float(rng.uniform(h_lo, h_hi))
                if next_t < t_block_end - 0.06 and high_seq[(idx_step + 1) % len(high_seq)][1] == hm:
                    h_dur = min(h_dur, step_sec * 0.85)
                h_end = min(t_block_end, t + max(0.060, h_dur))
                h_t0 = t + (float(rng.uniform(0.0, 0.004)) if is_pinch else 0.0)
                if last_pitch_end.get(hm, -1.0) > h_t0:
                    h_t0 = last_pitch_end[hm] + 0.004
                if h_end - h_t0 >= 0.058:
                    g_db = float(rng.uniform(-9.5, -1.0))
                    lpf = float(rng.uniform(2000.0, 4400.0)) if rng.random() < 0.65 else 0.0
                    _mix_bank_note(bank, out, notes, rng, hm, hs, h_t0, h_end, g_db, chunk_samples, flesh_lpf_hz=lpf)
                    last_pitch_end[hm] = h_end

            idx_step += 1
            t += step_sec * float(rng.uniform(0.92, 1.08))

    # Merge strictly non-overlapping onset order by time
    notes.sort(key=lambda n: (n["onset"], n["midi"]))
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = out * (0.95 / peak)
    return out.astype(np.float32), notes, None

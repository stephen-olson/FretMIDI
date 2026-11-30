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
        "velocity": vel,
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


def sample_fast_fingerstyle_chunk(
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

"""
Felt v17 — Targeted Zero-Leakage Real-DI Hard Synthesis (`ml/aug_v17_pro.py`).

Directly targets the 4 empirically measured held-out accuracy gaps from the v16 forensic audit
using ONLY strictly zero-leakage training sources (RealDISingleNoteBank from GT P1/P2 + IDMT train
+ EGFxSet) and physical synthesis — ZERO test tracks ever touched:

  1. `sample_real_drop_c_chunk`: Real DI low-E notes pitch-shifted -4..-1 semitones into true
     MIDI 36..39 (Drop C / C# / Drop D / Eb) + thick-string +10..18ct 35ms pluck pitch-drop riffs
     and power chords (fixes MIDI 36/37 recall!).
  2. `sample_octave_dyad_and_slide_chunk`: Simultaneous real-DI octave dyads `[p, p+12]` +
     1- and 2-fret legato octave slides (fixes upper-octave suppression & legato slides!).
  3. `sample_staccato_palm_mute_chunk`: Rapid 45-95 ms staccato & palm-muted electric DI riffs
     with repeated same-pitch reattacks (fixes the 31.8% short-note FN + 16.3% missed-reattack gap!).
  4. `sample_electric_barre_chunk`: 5- and 6-string electric DI barre chords with authentic
     amp/overdrive intermod + rhythmic strum reattacks (fixes GuitarSet COMP recall & -12 ghosts!).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from frontend import SR, MIDI_MIN, MIDI_MAX
import train as base_train


def _to_f32_clip(c) -> np.ndarray:
    if isinstance(c, np.ndarray):
        return (c.astype(np.float32) / 32768.0) if c.dtype == np.int16 else c.astype(np.float32)
    if isinstance(c, dict):
        return c["audio"].astype(np.float32) if "audio" in c else (c["pcm16"].astype(np.float32) / 32768.0)
    return np.asarray(c, dtype=np.float32)


def _pick_bank_clip(bank, midi_note: int, rng: np.random.Generator, prefer_str: Optional[int] = None):
    """Fetch a real DI clip from RealDISingleNoteBank (exact string or pitch-shifted for Drop C 36..39)."""
    if bank is not None:
        by_ms = getattr(bank, "by_midi_str", None)
        by_m = getattr(bank, "by_midi", None)
        if by_ms and prefer_str is not None:
            clips = by_ms.get((int(midi_note), int(prefer_str)))
            if clips:
                return _to_f32_clip(clips[int(rng.integers(0, len(clips)))]), int(prefer_str)
        if by_m:
            clips = by_m.get(int(midi_note))
            if clips:
                return _to_f32_clip(clips[int(rng.integers(0, len(clips)))]), (prefer_str if prefer_str is not None else -1)
            for delta in (1, -1, 2, -2, 3, -3, 4, -4):
                src_m = int(midi_note) + delta
                clips = (by_ms.get((src_m, int(prefer_str))) if (by_ms and prefer_str is not None) else None) or by_m.get(src_m)
                if clips:
                    aud = _to_f32_clip(clips[int(rng.integers(0, len(clips)))])
                    rate = 2.0 ** (-delta / 12.0)
                    out_len = max(256, int(round(len(aud) / rate)))
                    shifted = base_train.resample_pitch_shift(aud, out_len, rate)
                    return shifted.astype(np.float32), (prefer_str if prefer_str is not None else -1)
    aud = _synth_thick_low_string(midi_note, 1.2, rng, float(rng.uniform(0.55, 0.95)))
    return aud.astype(np.float32), (prefer_str if prefer_str is not None else -1)


def _place_clip(
    buf: np.ndarray,
    clip: np.ndarray,
    t_on: float,
    dur: float,
    gain: float,
    palm_mute: bool = False,
) -> None:
    i0 = int(round(t_on * SR))
    n_dur = int(round(dur * SR))
    if i0 >= len(buf) or n_dur <= 16:
        return
    n_copy = min(len(clip), len(buf) - i0, n_dur + int(0.020 * SR))
    if n_copy <= 8:
        return
    seg = clip[:n_copy].copy()
    # Crisp physical mute release envelope at dur
    if palm_mute:
        # Exponential palm-mute damping starting right after pick transient
        t_arr = np.arange(n_copy, dtype=np.float32) / float(SR)
        tau = max(0.022, dur * 0.65)
        seg *= np.exp(-t_arr / tau).astype(np.float32)
    rel_len = min(int(0.018 * SR), max(16, n_copy // 4))
    rel_start = max(0, min(n_dur, n_copy) - rel_len // 2)
    if rel_start < n_copy:
        fade_n = n_copy - rel_start
        seg[rel_start:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    # Normalize clip RMS gently before scaling by gain
    rms = float(np.sqrt(np.mean(seg[: min(n_copy, int(0.12 * SR))] ** 2) + 1e-10))
    if rms > 1e-4:
        seg *= (gain / max(rms, 0.04))
    buf[i0 : i0 + n_copy] += seg


def _synth_thick_low_string(midi_note: int, dur: float, rng: np.random.Generator, velocity: float) -> np.ndarray:
    """Thick-gauge Drop C / Drop D plucked string with authentic +10..+18ct 35ms initial tension sharpness."""
    n = int(round((dur + 0.04) * SR))
    t = np.arange(n, dtype=np.float32) / float(SR)
    f0 = 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))
    sharp_st = float(rng.uniform(0.08, 0.18))  # +8..+18 cents realistic attack pitch drop!
    f_inst = f0 * (2.0 ** ((sharp_st * np.exp(-t / 0.035)) / 12.0))
    phase = 2.0 * math.pi * np.cumsum(f_inst) / float(SR)
    y = np.zeros(n, dtype=np.float32)
    # Rich electric DI low-string harmonic spectrum (weak fundamental on bridge pickup sometimes!)
    weak_f0 = rng.random() < 0.35
    for h in range(1, 11):
        if f0 * h >= 0.44 * SR:
            break
        amp = (0.45 if (h == 1 and weak_f0) else 1.0) / (h ** float(rng.uniform(0.65, 1.05)))
        tau = max(0.08, dur * (1.8 / (1.0 + 0.45 * h)))
        y += (amp * np.exp(-t / tau) * np.sin(h * phase + float(rng.uniform(0, 6.28)))).astype(np.float32)
    # Attack transient click
    att_n = min(n, int(0.008 * SR))
    y[:att_n] *= np.linspace(0.0, 1.0, att_n, dtype=np.float32)
    y[:att_n] += rng.standard_normal(att_n).astype(np.float32) * 0.12 * np.linspace(1.0, 0.0, att_n, dtype=np.float32)
    rel_n = min(n, int(0.025 * SR))
    y[-rel_n:] *= np.linspace(1.0, 0.0, rel_n, dtype=np.float32)
    y *= velocity / (float(np.max(np.abs(y))) + 1e-6) * 0.55
    return y


def sample_real_drop_c_chunk(
    chord6_bank,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
) -> Tuple[np.ndarray, List[Dict], Optional[List[Tuple[float, float]]]]:
    """Real pitch-shifted DI + thick-gauge Drop C/C#/Drop D/Eb riffs & power chords (MIDI 36..39!)."""
    buf = np.zeros(chunk_samples, dtype=np.float32)
    notes: List[Dict] = []

    low_roots = [36, 36, 37, 38, 38, 39]  # heavy coverage on C2 (36) and D2 (38)
    t_cur = float(rng.uniform(0.04, 0.18))
    while t_cur < chunk_sec - 0.16:
        root = int(rng.choice(low_roots))
        mode = int(rng.integers(0, 3))
        if mode == 0:
            # Single low bass riff note (Drop C/D)
            dur = float(rng.uniform(0.14, 0.52))
            dur = min(dur, chunk_sec - t_cur - 0.02)
            vel = float(rng.uniform(0.55, 0.95))
            pm = bool(rng.random() < 0.35)
            if rng.random() < 0.65:
                clip, _ = _pick_bank_clip(chord6_bank, root, rng, prefer_str=0)
                _place_clip(buf, clip, t_cur, dur, gain=0.14 * vel, palm_mute=pm)
            else:
                pm = False
                clip = _synth_thick_low_string(root, dur, rng, vel)
                _place_clip(buf, clip, t_cur, dur, gain=0.14 * vel, palm_mute=False)
            notes.append({
                "onset": t_cur, "offset": t_cur + dur, "midi": root,
                "velocity": vel, "canonical_vel": vel,
                "string": 0, "canonical_string": 0,
                "artic_cls": 3 if pm else 0, "valid_hex": True, "valid_vel": True,
            })
            t_cur += dur + float(rng.uniform(0.01, 0.10))
        elif mode == 1:
            # Drop C / Drop D 3-note power chord (root, root+7, root+12)
            dur = float(rng.uniform(0.28, 0.72))
            dur = min(dur, chunk_sec - t_cur - 0.02)
            vel = float(rng.uniform(0.60, 0.95))
            voicing = [(root, 0), (root + 7, 1), (root + 12, 2)]
            if rng.random() < 0.40:
                voicing.append((root + 16 if rng.random() < 0.5 else root + 15, 3))
            stagger = float(rng.uniform(0.0, 0.009))
            for k, (m, st) in enumerate(voicing):
                tm = t_cur + k * stagger
                if tm >= chunk_sec - 0.08:
                    continue
                dm = min(dur, chunk_sec - tm - 0.02)
                pm = bool(rng.random() < 0.25)
                if k == 0 and rng.random() < 0.45:
                    clip = _synth_thick_low_string(m, dm, rng, vel)
                else:
                    clip, _ = _pick_bank_clip(chord6_bank, m, rng, prefer_str=st)
                _place_clip(buf, clip, tm, dm, gain=(0.13 if k == 0 else 0.10) * vel, palm_mute=pm)
                notes.append({
                    "onset": tm, "offset": tm + dm, "midi": m,
                    "velocity": vel, "canonical_vel": vel,
                    "string": st, "canonical_string": st,
                    "artic_cls": 3 if pm else 0, "valid_hex": True, "valid_vel": True,
                })
            t_cur += dur + float(rng.uniform(0.02, 0.14))
        else:
            # Fast Drop C chug-to-high-note pedal riff (tests rapid repeated MIDI 36 reattacks!)
            step = float(rng.uniform(0.11, 0.18))
            n_hits = int(rng.integers(3, 7))
            for h in range(n_hits):
                if t_cur >= chunk_sec - 0.12:
                    break
                m = root if (h % 2 == 0 or rng.random() < 0.5) else int(root + rng.choice([2, 3, 5, 7, 10, 12]))
                st = 0 if m <= 44 else 1
                dur = min(step * float(rng.uniform(0.60, 0.92)), chunk_sec - t_cur - 0.02)
                vel = float(rng.uniform(0.55, 0.95))
                pm = bool(m == root and rng.random() < 0.55)
                clip, _ = _pick_bank_clip(chord6_bank, m, rng, prefer_str=st)
                _place_clip(buf, clip, t_cur, dur, gain=0.13 * vel, palm_mute=pm)
                notes.append({
                    "onset": t_cur, "offset": t_cur + dur, "midi": m,
                    "velocity": vel, "canonical_vel": vel,
                    "string": st, "canonical_string": st,
                    "artic_cls": 3 if pm else 0, "valid_hex": True, "valid_vel": True,
                })
                t_cur += step

    buf = base_train.augment_guitar_audio(buf, rng, is_electric_di=True, v6_physics=True, preserve_timbre_prob=0.50)
    return buf.astype(np.float32), notes, None


def sample_octave_dyad_and_slide_chunk(
    chord6_bank,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
) -> Tuple[np.ndarray, List[Dict], Optional[List[Tuple[float, float]]]]:
    """Simultaneous real-DI octave dyads [p, p+12] + 1-2 fret legato octave slides."""
    buf = np.zeros(chunk_samples, dtype=np.float32)
    notes: List[Dict] = []

    t_cur = float(rng.uniform(0.05, 0.18))
    cur_p = int(rng.integers(45, 67))
    while t_cur < chunk_sec - 0.22:
        step_semi = int(rng.choice([-3, -2, -1, 1, 2, 3, 5, -5]))
        cur_p = int(np.clip(cur_p + step_semi, 43, 70))
        dur = float(rng.uniform(0.16, 0.48))
        dur = min(dur, chunk_sec - t_cur - 0.02)
        vel = float(rng.uniform(0.55, 0.92))

        # Assign physical strings separated by 2 strings (classic octave grip: A/G, D/B, E/D)
        st_lo = 1 if cur_p < 55 else 2
        st_hi = min(5, st_lo + 2)
        c_lo, _ = _pick_bank_clip(chord6_bank, cur_p, rng, prefer_str=st_lo)
        c_hi, _ = _pick_bank_clip(chord6_bank, cur_p + 12, rng, prefer_str=st_hi)

        # Balance upper octave so sometimes upper is louder (just like real jazz octaves!)
        bal = float(rng.uniform(0.75, 1.35))
        stagger = float(rng.uniform(0.0, 0.008))
        _place_clip(buf, c_lo, t_cur, dur, gain=0.11 * vel)
        _place_clip(buf, c_hi, t_cur + stagger, max(0.05, dur - stagger), gain=0.11 * vel * bal)

        v_hi = min(1.0, vel * bal)
        notes.append({
            "onset": t_cur, "offset": t_cur + dur, "midi": cur_p,
            "velocity": vel, "canonical_vel": vel,
            "string": st_lo, "canonical_string": st_lo,
            "artic_cls": 0, "valid_hex": True, "valid_vel": True,
        })
        notes.append({
            "onset": t_cur + stagger, "offset": t_cur + dur, "midi": cur_p + 12,
            "velocity": v_hi, "canonical_vel": v_hi,
            "string": st_hi, "canonical_string": st_hi,
            "artic_cls": 0, "valid_hex": True, "valid_vel": True,
        })

        # 35% chance of immediate 1- or 2-fret legato octave slide right after!
        if rng.random() < 0.35 and (t_cur + dur + 0.16) < chunk_sec:
            sl_dir = int(rng.choice([-2, -1, 1, 2]))
            next_p = int(np.clip(cur_p + sl_dir, 43, 70))
            if next_p != cur_p:
                t_sl = t_cur + dur * 0.94
                dur2 = min(float(rng.uniform(0.14, 0.35)), chunk_sec - t_sl - 0.02)
                c_lo2, _ = _pick_bank_clip(chord6_bank, next_p, rng, prefer_str=st_lo)
                c_hi2, _ = _pick_bank_clip(chord6_bank, next_p + 12, rng, prefer_str=st_hi)
                # Softer legato attack (skip first 15ms of pick transient!)
                skip = min(int(0.014 * SR), max(0, len(c_lo2) - 512))
                c_lo2 = c_lo2[skip:].copy(); c_hi2 = c_hi2[skip:].copy()
                ramp = min(int(0.012 * SR), len(c_lo2), len(c_hi2))
                c_lo2[:ramp] *= np.linspace(0.2, 1.0, ramp, dtype=np.float32)
                c_hi2[:ramp] *= np.linspace(0.2, 1.0, ramp, dtype=np.float32)
                _place_clip(buf, c_lo2, t_sl, dur2, gain=0.095 * vel)
                _place_clip(buf, c_hi2, t_sl, dur2, gain=0.095 * vel * bal)
                v_sl_lo = vel * 0.85
                v_sl_hi = min(1.0, vel * 0.85 * bal)
                notes.append({
                    "onset": t_sl, "offset": t_sl + dur2, "midi": next_p,
                    "velocity": v_sl_lo, "canonical_vel": v_sl_lo,
                    "string": st_lo, "canonical_string": st_lo,
                    "artic": 2, "artic_cls": 2, "valid_hex": True, "valid_vel": True,
                })
                notes.append({
                    "onset": t_sl, "offset": t_sl + dur2, "midi": next_p + 12,
                    "velocity": v_sl_hi, "canonical_vel": v_sl_hi,
                    "string": st_hi, "canonical_string": st_hi,
                    "artic": 2, "artic_cls": 2, "valid_hex": True, "valid_vel": True,
                })
                cur_p = next_p
                t_cur = t_sl + dur2 + float(rng.uniform(0.01, 0.08))
                continue
        t_cur += dur + float(rng.uniform(0.005, 0.09))

    buf = base_train.augment_guitar_audio(buf, rng, is_electric_di=True, v6_physics=True, preserve_timbre_prob=0.40)
    return buf.astype(np.float32), notes, None


def sample_staccato_palm_mute_chunk(
    chord6_bank,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
) -> Tuple[np.ndarray, List[Dict], Optional[List[Tuple[float, float]]]]:
    """Short 45-95 ms staccato & palm-muted electric DI lines + fast repeated same-note reattacks."""
    buf = np.zeros(chunk_samples, dtype=np.float32)
    notes: List[Dict] = []

    scale = [0, 2, 3, 5, 7, 8, 10, 12] if rng.random() < 0.5 else [0, 2, 4, 5, 7, 9, 11, 12]
    root = int(rng.integers(40, 62))
    t_cur = float(rng.uniform(0.04, 0.14))
    prev_m = root
    while t_cur < chunk_sec - 0.10:
        # 40% repeated same-pitch reattack (directly trains Kalman reattack head!), 60% fast scale/riff
        if rng.random() < 0.40:
            m = prev_m
        else:
            m = int(np.clip(root + int(rng.choice(scale)) + 12 * int(rng.choice([0, 0, 1])), 40, 82))
        prev_m = m
        # 75% ultra-short staccato 28-95ms (covers the 23.6% <80ms & 15.2% <50ms P3_music notes!), 25% medium 100-180ms
        dur = float(rng.uniform(0.028, 0.095)) if rng.random() < 0.75 else float(rng.uniform(0.10, 0.18))
        dur = min(dur, chunk_sec - t_cur - 0.015)
        vel = float(rng.uniform(0.35, 0.92))  # include softer ghost/staccato velocities!
        palm_m = bool(rng.random() < 0.65)
        # Pick a physically valid string for m so RealDISingleNoteBank returns exact string timbre + hex GT!
        valid_strs = [si for si, open_m in enumerate((40, 45, 50, 55, 59, 64)) if 0 <= (m - open_m) <= 18]
        pref_s = int(rng.choice(valid_strs)) if valid_strs else None
        clip, st = _pick_bank_clip(chord6_bank, m, rng, prefer_str=pref_s)
        _place_clip(buf, clip, t_cur, dur, gain=0.13 * vel, palm_mute=palm_m)
        notes.append({
            "onset": t_cur, "offset": t_cur + dur, "midi": m,
            "velocity": vel, "canonical_vel": vel,
            "string": st, "canonical_string": st,
            "artic_cls": 3 if palm_m else 0, "valid_hex": (st >= 0), "valid_vel": True,
        })
        # Tight inter-onset gap: 0..45 ms (fast funk/rock/fusion picking)
        t_cur += dur + float(rng.uniform(0.005, 0.055))

    buf = base_train.augment_guitar_audio(buf, rng, is_electric_di=True, v6_physics=True, preserve_timbre_prob=0.45)
    return buf.astype(np.float32), notes, None


def sample_electric_barre_chunk(
    chord6_bank,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
) -> Tuple[np.ndarray, List[Dict], Optional[List[Tuple[float, float]]]]:
    """5- and 6-string electric DI & acoustic rhythmic comping barre chords (kills -12 sub-oct ghosts!)."""
    buf = np.zeros(chunk_samples, dtype=np.float32)
    notes: List[Dict] = []

    # 5-string A-shape & 6-string E-shape major/minor/7th barre chord templates (exact guitar strings!)
    templates = [
        # (string_idx, semi_offset)
        [(1, 0), (2, 7), (3, 12), (4, 16), (5, 19)],          # 5-str A-shape maj (exact egdb_DI_234 family!)
        [(1, 0), (2, 7), (3, 12), (4, 15), (5, 19)],          # 5-str Am-shape min
        [(1, 0), (2, 7), (3, 10), (4, 16), (5, 19)],          # 5-str A7-shape dom7
        [(0, 0), (1, 7), (2, 12), (3, 16), (4, 19), (5, 24)], # 6-str E-shape maj
        [(0, 0), (1, 7), (2, 12), (3, 15), (4, 19), (5, 24)], # 6-str Em-shape min
        [(0, 0), (1, 7), (2, 10), (3, 16), (4, 19), (5, 24)], # 6-str E7-shape dom7
    ]
    t_cur = float(rng.uniform(0.04, 0.14))
    while t_cur < chunk_sec - 0.22:
        tmpl = templates[int(rng.integers(0, len(templates)))]
        is_5str = (tmpl[0][0] == 1)
        base_m = int(rng.integers(45, 57)) if is_5str else int(rng.integers(40, 52))
        n_strums = int(rng.integers(2, 5))  # repeated rhythmic comping strums on same chord!
        step = float(rng.uniform(0.18, 0.36))
        for k_s in range(n_strums):
            if t_cur >= chunk_sec - 0.14:
                break
            dur = min(step * float(rng.uniform(0.75, 0.96)), chunk_sec - t_cur - 0.02)
            vel = float(rng.uniform(0.45, 0.92))
            stagger = float(rng.uniform(0.004, 0.015))
            upstrum = (k_s % 2 == 1 and rng.random() < 0.6)
            ordered = list(reversed(tmpl)) if upstrum else tmpl
            for idx_str, (st, off) in enumerate(ordered):
                m = base_m + off
                if m < MIDI_MIN or m > MIDI_MAX:
                    continue
                tm = t_cur + idx_str * stagger
                if tm >= chunk_sec - 0.06:
                    continue
                dm = min(dur, chunk_sec - tm - 0.02)
                # Realistic uneven inner-string velocity in strums!
                sv = vel * float(rng.uniform(0.65, 1.10))
                sv_cl = min(1.0, sv)
                pm = bool(rng.random() < 0.18)
                clip, _ = _pick_bank_clip(chord6_bank, m, rng, prefer_str=st)
                _place_clip(buf, clip, tm, dm, gain=0.085 * sv, palm_mute=pm)
                notes.append({
                    "onset": tm, "offset": tm + dm, "midi": m,
                    "velocity": sv_cl, "canonical_vel": sv_cl,
                    "string": st, "canonical_string": st,
                    "artic_cls": 3 if pm else 0, "valid_hex": True, "valid_vel": True,
                })
            t_cur += step

    buf = base_train.augment_guitar_audio(buf, rng, is_electric_di=True, v6_physics=True, preserve_timbre_prob=0.40)
    return buf.astype(np.float32), notes, None

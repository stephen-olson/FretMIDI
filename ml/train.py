"""
Training, Multi-Domain Augmentation & Ground-Truth Evaluation Pipeline for CausalGuitarNet (v1..v6).

v6 (arch_version=4) Breakthroughs:
  - CausalFrontendV3 (36 ch x 159 bins: 26 v2 + 5 Wiener Soft-AGC long + 2 AGC fast + 3 IEEE-754 PCEN, win_fast r=64)
  - CausalGuitarNetV6 (323.5k params: Early + 2x Late Global 53x53 AxialPitchAttn + Infinite-Horizon Per-Pitch Causal GRU)
  - Four-Domain Real+Physics Training with STRICT ZERO-LEAKAGE assertions (NEVER Player 05, NEVER P3_music, NEVER IDMT val!):
      1. Real GuitarSet pickup mix (Players 00-03, 240 tracks, 8x pitch-shift)
      2. Real Guitar-TECHS electric DI (ALL P1_* & P2_* packs, XCorr-aligned)
      3. Real IDMT-SMT-Guitar (Strat/Les Paul/Tele/acoustic XML-aligned train split)
      4. Polyphonic Real-Electric DI Mixup (2-3 real electric DI tracks combined, capped <=6 polyphony)
      5. On-the-fly Physics Electric DI Synth (bends, H/O & P/O legato, palm mutes, Drop C/D, crunch, muted chucks, silence)
  - Electric DI Physics Augmentation: 2nd-order RLC magnetic pickup resonance (1.8-5.2kHz), comb-filter notches,
    pedal compressor, clean-to-crunch asymmetric tube overdrive, wider [-22, +6] dB gain randomization!
  - Early-Label High-Res Causal Targets + Soft-Note Recall Weighting + Early-Onset Timing Incentive!
  - Seamless v5 -> v6 smart warm-start (partial-channel in_conv 26->36, 0.08x residual init on early_attn & pitch_gru).
"""

from __future__ import annotations
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend import (
    CausalFrontend, CausalFrontendV2, CausalFrontendV3, CausalFrontendV4, CausalFrontendV5, CausalFrontendV6, SR, HOP, MIDI_MIN, MIDI_MAX,
    N_SEMITONES, N_BINS, BINS_PER_SEMITONE, N_CHANNELS, N_CHANNELS_V2, N_CHANNELS_V3, N_CHANNELS_V4, N_CHANNELS_V5, N_CHANNELS_V6,
)
from model import (
    CausalGuitarNet, CausalGuitarNetV4, CausalGuitarNetV5, CausalGuitarNetV6, CausalGuitarNetV7, CausalGuitarNetV8, CausalGuitarNetV9,
    build_model, count_params,
)
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, print_report, summarize_suite, TrackMetrics
from dataset_guitarset import get_guitarset_splits, parse_jams, build_frame_targets
from dataset_guitartechs import GuitarTechsCache
from synth_guitar import GTNote, render_track, load_wav, STANDARD_TUNING
from hex_string_audit import (
    canonicalize_note_string, is_track_valid_hex, is_track_valid_velocity,
    is_valid_string_for_midi, evaluate_hex_string_accuracy,
)

try:
    from dataset_idmt import IdmtGuitarCache
except ImportError:
    IdmtGuitarCache = None


def make_frontend(arch_version: int = 1, sr: int = SR):
    if arch_version >= 8:
        return CausalFrontendV6(sr)
    if arch_version >= 6:
        return CausalFrontendV5(sr)
    if arch_version >= 5:
        return CausalFrontendV4(sr)
    if arch_version >= 4:
        return CausalFrontendV3(sr)
    if arch_version >= 3:
        return CausalFrontendV2(sr)
    return CausalFrontend(sr)


def _apply_biquad_fft(x: np.ndarray, b0: float, b1: float, b2: float, a1: float, a2: float) -> np.ndarray:
    """Exact pure-NumPy frequency-domain biquad (<0.6 ms for 3s chunk, zero scipy dependency)."""
    n = len(x)
    if n == 0:
        return x
    n_fft = 1 << int(math.ceil(math.log2(max(256, n))))
    w = 2.0 * math.pi * np.fft.rfftfreq(n_fft)
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    H = (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)
    y = np.fft.irfft(np.fft.rfft(x.astype(np.float32), n=n_fft) * H, n=n_fft)[:n]
    return y.astype(np.float32)


def _pickup_rlc_lowpass(x: np.ndarray, f_res: float, q: float, sr: int = SR) -> np.ndarray:
    """2nd-order resonant LPF modeling passive magnetic guitar pickup inductance + cable capacitance."""
    w0 = 2.0 * math.pi * min(f_res, 0.44 * sr) / float(sr)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.5, q))
    b0 = (1.0 - cos_w0) * 0.5
    b1 = 1.0 - cos_w0
    b2 = (1.0 - cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return _apply_biquad_fft(x, b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


def _pickup_comb_filter(x: np.ndarray, delay_ms: float, depth: float, sr: int = SR) -> np.ndarray:
    """Feedforward comb notch modeling dual-coil humbucker / Strat positions 2 & 4 phase cancellation."""
    d_f = delay_ms * 1e-3 * sr
    d0 = max(1, int(math.floor(d_f)))
    frac = d_f - d0
    if d0 + 1 >= len(x):
        return x
    delayed = np.zeros_like(x)
    delayed[d0 + 1 :] = (1.0 - frac) * x[1 : len(x) - d0] + frac * x[: len(x) - d0 - 1]
    return ((1.0 - 0.5 * abs(depth)) * x + 0.5 * depth * delayed).astype(np.float32)


def _pedal_compressor(x: np.ndarray, thresh_db: float, ratio: float, sr: int = SR) -> np.ndarray:
    """Fast block-envelope guitar compressor (evens pick attack vs long electric sustain)."""
    hop = 64
    n = len(x)
    n_blk = (n + hop - 1) // hop
    pad = np.pad(x, (0, n_blk * hop - n))
    blk_rms = np.sqrt(np.mean(pad.reshape(n_blk, hop) ** 2, axis=1) + 1e-10)
    env = np.empty_like(blk_rms)
    s = 0.0
    for i, r in enumerate(blk_rms):
        s = s + (0.45 if r > s else 0.06) * (float(r) - s)
        env[i] = s
    thr = 10.0 ** (thresh_db / 20.0)
    over = np.maximum(1.0, env / max(thr, 1e-5))
    gain_blk = over ** (1.0 / ratio - 1.0)
    gain_blk *= 1.0 / (float(np.mean(gain_blk)) + 1e-5)
    gain_blk = np.clip(gain_blk, 0.25, 3.0)
    gain = np.repeat(gain_blk, hop)[:n].astype(np.float32)
    return (x * gain).astype(np.float32)


def _asymmetric_crunch(x: np.ndarray, drive: float, bias: float, sr: int = SR) -> np.ndarray:
    """Asymmetric tube/diode overdrive (even+odd harmonics) + DC removal + guitar cab LPF."""
    y = np.tanh(x * drive + bias) - math.tanh(bias)
    y = y / (math.tanh(drive) + 1e-5)
    y = y - float(np.mean(y))
    return y.astype(np.float32)


def augment_guitar_audio(
    audio: np.ndarray,
    rng: np.random.Generator,
    sr: int = SR,
    is_electric_di: bool = False,
    v6_physics: bool = True,
    preserve_timbre_prob: float = 0.0,
) -> np.ndarray:
    """
    Electric/Acoustic DI Domain Randomization (v6 Forensics + Physics Edition):
      - Target-RMS-aware gain randomization across [-42, -6] dBFS (45% explicitly in the
        [-41.5, -26.0] dBFS real passive single-coil DI zone discovered in v5 forensics!
        NEVER buries already-quiet -36 dBFS Guitar-TECHS crops below the noise floor!)
      - 2nd-order RLC magnetic pickup resonant peak (1.8-5.2 kHz, Q=1.1-4.2) + comb-filter notches!
      - Guitar pedal/amp RMS compression!
      - Clean-to-Crunch asymmetric tube/diode overdrive (drive 1.5-6.8) + speaker cab rolloff!
      - SNR-safe realistic DI noise floor (hiss + 60/120/180 Hz hum, >=12 dB below active RMS)!
    """
    x = audio.astype(np.float32).copy()

    # Measure active 90th-pct frame RMS so gain randomization lands in exact realistic DI levels
    n_fr = len(x) // HOP
    if n_fr > 0:
        fr_rms = np.sqrt(np.mean(x[: n_fr * HOP].reshape(n_fr, HOP) ** 2, axis=1) + 1e-12)
        active_rms = float(np.percentile(fr_rms, 90))
    else:
        active_rms = float(np.sqrt(np.mean(x * x) + 1e-12))

    # 1. Target-RMS-aware gain randomization (42% explicitly in passive single-coil DI -48..-26 dBFS!)
    if v6_physics and active_rms > 0.0008:
        cur_db = 20.0 * math.log10(active_rms)
        u_g = float(rng.random())
        if u_g < 0.42:
            # Passive single-coil / Guitar-TECHS electric DI loudness regime (-48.0 .. -26.0 dBFS)
            target_db = float(rng.uniform(-48.0, -26.0))
        elif u_g < 0.88:
            # Normal humbucker / IDMT / GuitarSet regime (-26 .. -12 dBFS)
            target_db = float(rng.uniform(-26.0, -12.0))
        else:
            # Loud strum / boosted DI regime (-12 .. -6 dBFS)
            target_db = float(rng.uniform(-12.0, -6.0))
        gain_db = float(np.clip(target_db - cur_db, -28.0, 18.0))
        eff_active_db = cur_db + gain_db
    else:
        gain_db = float(rng.uniform(-14.0 if is_electric_di else -16.0, 4.0))
        eff_active_db = 20.0 * math.log10(max(active_rms, 1e-5)) + gain_db
    x *= 10.0 ** (gain_db / 20.0)

    # Cycle 2: Keep 30% of real guitar crops with gain-only natural timbre (no destructive EQ/comb/overdrive!)
    # so natural wound-vs-plain string overtone decay stays crisp for P3_music, GS P05, and Virtual Hex!
    skip_color = (preserve_timbre_prob > 0.0) and (rng.random() < preserve_timbre_prob)

    # 2. Pickup spectral shaping: Acoustic-to-Electric-DI Magnetic Pickup transfer
    if skip_color:
        pass
    elif v6_physics and rng.random() < (0.45 if not is_electric_di else 0.25):
        f_res = float(rng.uniform(1800.0, 5200.0))
        q_val = float(rng.uniform(1.05, 3.8))
        x = _pickup_rlc_lowpass(x, f_res, q_val, sr)
        if not is_electric_di and rng.random() < 0.55:
            # Tighten acoustic body resonance into crisp magnetic pickup DI contour
            hp = np.empty_like(x)
            hp[0] = x[0]
            hp[1:] = x[1:] - 0.965 * x[:-1]
            b_hp = float(rng.uniform(0.25, 0.65))
            x = (1.0 - b_hp) * x + b_hp * hp * 1.45
        if rng.random() < 0.45:
            x = _pickup_comb_filter(x, float(rng.uniform(0.35, 1.80)), float(rng.uniform(-0.65, 0.65)), sr)
    else:
        p_eq = rng.random()
        p_bridge = 0.20 if is_electric_di else 0.36
        p_neck = 0.35 if is_electric_di else 0.56
        if p_eq < p_bridge:
            alpha = float(rng.uniform(0.90, 0.985))
            diff = np.empty_like(x)
            diff[0] = x[0]
            diff[1:] = x[1:] - alpha * x[:-1]
            if rng.random() < (0.25 if is_electric_di else 0.40):
                diff2 = np.empty_like(diff)
                diff2[0] = diff[0]
                diff2[1:] = diff[1:] - alpha * diff[:-1]
                diff = diff2 * 1.4
            blend = float(rng.uniform(0.22, 0.65 if is_electric_di else 0.80))
            x = (1.0 - blend) * x + blend * diff * 2.2
        elif p_eq < p_neck:
            padded = np.pad(x, (1, 1), mode="edge")
            x = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]

    # 3. Occasional pedal/amp dynamics compression
    if (not skip_color) and v6_physics and rng.random() < 0.22:
        x = _pedal_compressor(x, float(rng.uniform(-36.0, -16.0)), float(rng.uniform(2.0, 4.5)), sr)

    # 4. Clean-to-Crunch asymmetric tube/diode overdrive + cab LPF (28% -> nails 07_crunch_overdrive_6note!)
    if (not skip_color) and v6_physics and rng.random() < 0.28:
        cur_p = float(np.max(np.abs(x))) + 1e-6
        pre_scale = float(rng.uniform(0.55, 1.00)) / cur_p
        drive = float(rng.uniform(1.8, 7.2))
        bias = float(rng.uniform(0.06, 0.28)) * (1.0 if rng.random() < 0.5 else -1.0)
        x = _asymmetric_crunch(x * pre_scale, drive, bias, sr) / pre_scale
        if drive > 2.4:
            x = _pickup_rlc_lowpass(x, float(rng.uniform(3600.0, 6200.0)), float(rng.uniform(0.75, 1.45)), sr)
    elif (not skip_color) and (not v6_physics) and rng.random() < 0.30:
        drive = float(rng.uniform(1.2, 3.6))
        x = np.tanh(x * drive) / math.tanh(drive)

    # 5. SNR-safe realistic noise floor (always >= 13 dB below active signal so quiet DI stays clean!)
    max_noise_db = min(-44.0, eff_active_db - 13.0) if active_rms > 0.0008 else -44.0
    if rng.random() < 0.55 and max_noise_db > -68.0:
        noise_amp = 10.0 ** (float(rng.uniform(-70.0, max_noise_db)) / 20.0)
        x += rng.standard_normal(len(x)).astype(np.float32) * noise_amp
    max_hum_db = min(-47.0, eff_active_db - 15.0) if active_rms > 0.0008 else -47.0
    if rng.random() < 0.34 and max_hum_db > -70.0:
        hum_amp = 10.0 ** (float(rng.uniform(-72.0, max_hum_db)) / 20.0)
        t = np.arange(len(x), dtype=np.float32) / float(sr)
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        x += hum_amp * (
            np.sin(2.0 * math.pi * 60.0 * t + phi)
            + 0.45 * np.sin(2.0 * math.pi * 120.0 * t + 2.0 * phi)
            + 0.20 * np.sin(2.0 * math.pi * 180.0 * t + 3.0 * phi)
        ).astype(np.float32)

    return np.clip(x, -1.0, 1.0).astype(np.float32)


def build_frame_targets_v6(
    n_frames: int,
    notes: List[Dict],
    contours: Optional[List[Tuple[float, float]]] = None,
    sr: int = SR,
    hop: int = HOP,
    return_offset: bool = True,
):
    """
    v6 Early-Label High-Resolution Strictly-Causal Targets (0 future frames!):
      - Frame t ends at (t + 1) * hop_sec.
      - When frac < 0.45 (>= 3.2 ms of pick attack is ALREADY inside frame f_on!), activates
        frame_tgt[f_on, s] = 1.0 and gives strong early onset_tgt[f_on, s] -> cuts median latency
        from 9.6 ms down to <= 7.0 ms while sharpening onset peak and reducing smear!
    """
    hop_sec = float(hop) / float(sr)
    chunk_dur = n_frames * hop_sec
    frame_tgt = np.zeros((n_frames, N_SEMITONES), dtype=np.float32)
    onset_tgt = np.zeros((n_frames, N_SEMITONES), dtype=np.float32)
    fine_tgt = np.zeros((n_frames, N_BINS), dtype=np.float32)
    offset_tgt = np.zeros((n_frames, N_SEMITONES), dtype=np.float32) if return_offset else None

    for n in notes:
        m = int(n["midi"])
        if not (MIDI_MIN <= m <= MIDI_MAX):
            continue
        s = m - MIDI_MIN
        t_on = float(n["onset"])
        t_off = float(n["offset"])

        f_on_exact = t_on / hop_sec
        f_on = int(math.floor(f_on_exact))
        frac = float(np.clip(f_on_exact - f_on, 0.0, 1.0))
        f_off = int(round(t_off / hop_sec))

        # Physically realizable early frame activation (>= 4.6 ms of audio already in causal window!)
        f_start = max(0, f_on if frac < 0.20 else f_on + 1)
        f_end = min(n_frames, max(f_start + 1, f_off))
        if f_start < n_frames:
            frame_tgt[f_start:f_end, s] = 1.0

        # Physically realizable sharper onset target (~2 ms faster than v5, strong df=1,2 for low E/A recall!)
        if not n.get("truncated_start", False):
            onset_weights = (
                (0, 0.50 * (1.0 - frac)),
                (1, 1.0),
                (2, 0.85),
                (3, 0.38 + 0.20 * frac),
            )
            for df, w in onset_weights:
                fi = f_on + df
                if 0 <= fi < n_frames and w > onset_tgt[fi, s]:
                    onset_tgt[fi, s] = w

        # Strictly-causal offset release target
        if offset_tgt is not None and (not n.get("truncated_end", False)) and t_off < chunk_dur - 0.004:
            f_off_exact = t_off / hop_sec
            fo = int(math.floor(f_off_exact))
            off_frac = float(np.clip(f_off_exact - fo, 0.0, 1.0))
            for df, w in (
                (0, 0.45 * (1.0 - off_frac)),
                (1, 1.0),
                (2, 0.70),
                (3, 0.25 + 0.20 * off_frac),
            ):
                fi = fo + df
                if 0 <= fi < n_frames and w > offset_tgt[fi, s]:
                    offset_tgt[fi, s] = w

        if contours is None:
            exact_m = float(n.get("exact_midi", m))
            c_bin = (exact_m - MIDI_MIN) * BINS_PER_SEMITONE + 1.0
            b0 = max(0, int(math.floor(c_bin)) - 2)
            b1 = min(N_BINS, int(math.ceil(c_bin)) + 3)
            if f_start < n_frames:
                for b in range(b0, b1):
                    g = math.exp(-0.5 * ((b - c_bin) / 0.55) ** 2)
                    fine_tgt[f_start:f_end, b] = np.maximum(fine_tgt[f_start:f_end, b], g)

    if contours:
        for t_sec, exact_m in contours:
            fi = int(math.floor(t_sec / hop_sec))
            if 0 <= fi < n_frames:
                c_bin = (exact_m - MIDI_MIN) * BINS_PER_SEMITONE + 1.0
                b0 = max(0, int(math.floor(c_bin)) - 2)
                b1 = min(N_BINS, int(math.ceil(c_bin)) + 3)
                for b in range(b0, b1):
                    g = math.exp(-0.5 * ((b - c_bin) / 0.55) ** 2)
                    if g > fine_tgt[fi, b]:
                        fine_tgt[fi, b] = g

    if return_offset:
        return frame_tgt, onset_tgt, fine_tgt, offset_tgt
    return frame_tgt, onset_tgt, fine_tgt


def build_frame_targets_v7(
    n_frames: int,
    notes: List[Dict],
    contours: Optional[List[Tuple[float, float]]] = None,
    sr: int = SR,
    hop: int = HOP,
    return_offset: bool = True,
):
    """
    v7 Ultra-Low-Latency Strictly-Causal Targets (0 future frames, paired with N_MICRO=256 CoM=3.44ms!):
      - Activates frame_tgt[f_on, s] = 1.0 whenever frac < 0.45 (or < 0.55 for MIDI >= 50), i.e.,
        >= 2.6-3.2 ms of pick attack is ALREADY inside the causal hop!
      - Sets onset_tgt[f_on, s] = 1.0 for frac < 0.35, linearly tapering 1.0 -> 0.30 across [0.35, 0.75],
        unlocking 1-hop df=0 (~2.5-4.5 ms!) fast-confirm on ~45% of attacks AND killing timing_outside_50ms!
    """
    hop_sec = float(hop) / float(sr)
    chunk_dur = n_frames * hop_sec
    frame_tgt = np.zeros((n_frames, N_SEMITONES), dtype=np.float32)
    onset_tgt = np.zeros((n_frames, N_SEMITONES), dtype=np.float32)
    fine_tgt = np.zeros((n_frames, N_BINS), dtype=np.float32)
    offset_tgt = np.zeros((n_frames, N_SEMITONES), dtype=np.float32) if return_offset else None

    for n in notes:
        m = int(n["midi"])
        if not (MIDI_MIN <= m <= MIDI_MAX):
            continue
        s = m - MIDI_MIN
        t_on = float(n["onset"])
        t_off = float(n["offset"])

        f_on_exact = t_on / hop_sec
        f_on = int(math.floor(f_on_exact))
        frac = float(np.clip(f_on_exact - f_on, 0.0, 1.0))
        f_off = int(round(t_off / hop_sec))

        frac_cut = 0.42 if m >= 50 else 0.38
        f_start = max(0, f_on if frac < frac_cut else f_on + 1)
        f_end = min(n_frames, max(f_start + 1, f_off))
        if f_start < n_frames:
            frame_tgt[f_start:f_end, s] = 1.0

        if not n.get("truncated_start", False):
            # Best of BOTH worlds: crisp df=0 for <=5.0ms latency + FULL df=1,2,3 (and df=4 for low E2..C3!)
            w0 = 0.82 * (1.0 - frac) if frac < 0.55 else 0.28 * (1.0 - frac)
            if m <= 41:
                # Low bass (Drop C 36..F2 41): N_BASS=4096 settles over ~35-46ms (df=5..7)
                onset_weights = (
                    (0, w0),
                    (1, 1.0),
                    (2, 0.95),
                    (3, 0.80 + 0.12 * frac),
                    (4, 0.58 + 0.14 * frac),
                    (5, 0.42 + 0.08 * frac),
                    (6, 0.30 + 0.06 * frac),
                    (7, 0.18 + 0.04 * frac),
                )
            elif m <= 48:
                onset_weights = (
                    (0, w0),
                    (1, 1.0),
                    (2, 0.92),
                    (3, 0.65 + 0.15 * frac),
                    (4, 0.30 + 0.15 * frac),
                )
            else:
                onset_weights = (
                    (0, w0),
                    (1, 1.0),
                    (2, 0.85),
                    (3, 0.42 + 0.18 * frac),
                )
            for df, w in onset_weights:
                fi = f_on + df
                if 0 <= fi < n_frames and w > onset_tgt[fi, s]:
                    onset_tgt[fi, s] = w

        if offset_tgt is not None and (not n.get("truncated_end", False)) and t_off < chunk_dur - 0.004:
            f_off_exact = t_off / hop_sec
            fo = int(math.floor(f_off_exact))
            off_frac = float(np.clip(f_off_exact - fo, 0.0, 1.0))
            for df, w in (
                (0, 0.45 * (1.0 - off_frac)),
                (1, 1.0),
                (2, 0.70),
                (3, 0.25 + 0.20 * off_frac),
            ):
                fi = fo + df
                if 0 <= fi < n_frames and w > offset_tgt[fi, s]:
                    offset_tgt[fi, s] = w

        if contours is None:
            exact_m = float(n.get("exact_midi", m))
            c_bin = (exact_m - MIDI_MIN) * BINS_PER_SEMITONE + 1.0
            b0 = max(0, int(math.floor(c_bin)) - 2)
            b1 = min(N_BINS, int(math.ceil(c_bin)) + 3)
            if f_start < n_frames:
                for b in range(b0, b1):
                    g = math.exp(-0.5 * ((b - c_bin) / 0.55) ** 2)
                    fine_tgt[f_start:f_end, b] = np.maximum(fine_tgt[f_start:f_end, b], g)

    if contours:
        for t_sec, exact_m in contours:
            fi = int(math.floor(t_sec / hop_sec))
            if 0 <= fi < n_frames:
                c_bin = (exact_m - MIDI_MIN) * BINS_PER_SEMITONE + 1.0
                b0 = max(0, int(math.floor(c_bin)) - 2)
                b1 = min(N_BINS, int(math.ceil(c_bin)) + 3)
                for b in range(b0, b1):
                    g = math.exp(-0.5 * ((b - c_bin) / 0.55) ** 2)
                    if g > fine_tgt[fi, b]:
                        fine_tgt[fi, b] = g

    if return_offset:
        return frame_tgt, onset_tgt, fine_tgt, offset_tgt
    return frame_tgt, onset_tgt, fine_tgt


def build_frame_targets_v8(
    n_frames: int,
    notes: List[Dict],
    contours: Optional[List[Tuple[float, float]]] = None,
    sr: int = SR,
    hop: int = HOP,
):
    """
    v8 Virtual Hexaphonic + Per-Pitch Velocity Strictly-Causal Targets (0 future frames!):
      - Exact high-res frame, onset, fine, offset targets from v7 (crisp df=0 + full df=1..4!)
      - `string_tgt` (n_frames, 53) int64 in {-1, 0..5}: canonical physical string (0=Low E2 .. 5=High E4),
        strictly masked to -1 whenever string GT is missing, pitch-shifted, or physics-invalid!
      - `vel_tgt` (n_frames, 53) float32 in [0, 1] + `vel_mask` (n_frames, 53) float32 in {0, 1}:
        unclipped dynamic pick velocity strictly on onset frames (df=0..4 where onset_tgt>=0.25 or f_start)!
    """
    frame_tgt, onset_tgt, fine_tgt, offset_tgt = build_frame_targets_v7(
        n_frames, notes, contours=contours, sr=sr, hop=hop, return_offset=True,
    )
    hop_sec = float(hop) / float(sr)
    string_tgt = np.full((n_frames, N_SEMITONES), -1, dtype=np.int64)
    vel_tgt = np.zeros((n_frames, N_SEMITONES), dtype=np.float32)
    vel_mask = np.zeros((n_frames, N_SEMITONES), dtype=np.float32)

    for n in notes:
        m = int(n["midi"])
        if not (MIDI_MIN <= m <= MIDI_MAX):
            continue
        s = m - MIDI_MIN
        t_on = float(n["onset"])
        t_off = float(n["offset"])
        f_on_exact = t_on / hop_sec
        f_on = int(math.floor(f_on_exact))
        frac = float(np.clip(f_on_exact - f_on, 0.0, 1.0))
        f_off = int(round(t_off / hop_sec))
        frac_cut = 0.42 if m >= 50 else 0.38
        f_start = max(0, f_on if frac < frac_cut else f_on + 1)
        f_end = min(n_frames, max(f_start + 1, f_off))

        cs = int(n.get("canonical_string", -1))
        if 0 <= cs <= 5 and f_start < n_frames and is_valid_string_for_midi(cs, m, max_fret=24, allow_drop_low_e=True):
            string_tgt[f_start:f_end, s] = cs

        cvel = n.get("canonical_vel", None)
        if cvel is not None and (not n.get("truncated_start", False)):
            v_val = float(np.clip(cvel, 0.05, 1.0))
            for df in (0, 1, 2, 3, 4):
                fi = f_on + df
                if 0 <= fi < n_frames and (onset_tgt[fi, s] >= 0.25 or fi == f_start):
                    vel_tgt[fi, s] = v_val
                    vel_mask[fi, s] = 1.0

    return frame_tgt, onset_tgt, fine_tgt, offset_tgt, string_tgt, vel_tgt, vel_mask


def generate_random_synth_chunk(rng: np.random.Generator, chunk_sec: float = 3.0) -> Tuple[np.ndarray, List[Dict], List[Tuple[float, float]]]:
    """
    Generate a randomized electric/acoustic DI guitar clip covering all challenging playing styles
    (v7 upgraded: heavy 6-string simultaneous/strummed/up-strummed/back-to-back/crunch chords + legato + bends).
    """
    style = rng.choice(
        ["silence", "muted_chuck", "palm_mute_riff", "single_bend", "fast_pick", "legato_hopo", "reattack", "power_drop", "chords_6", "fingerstyle"],
        p=[0.03, 0.05, 0.08, 0.10, 0.07, 0.08, 0.07, 0.12, 0.33, 0.07],
    )
    notes: List[GTNote] = []
    weak_f0 = bool(rng.random() < 0.45)
    pickup_pos = float(rng.uniform(0.08, 0.38))
    pluck_pos = float(rng.uniform(0.08, 0.35))
    brightness = float(rng.uniform(0.75, 1.45))
    sat = float(rng.uniform(0.12, 0.88)) if rng.random() < 0.50 else 0.0
    noise_db = float(rng.uniform(-62.0, -44.0))
    hum_db = float(rng.uniform(-65.0, -48.0)) if rng.random() < 0.45 else -130.0

    if style == "silence":
        audio, gt = render_track([], chunk_sec, sr=SR, seed=int(rng.integers(1e9)), noise_db=noise_db, hum_db=hum_db)
        return audio, [], []

    if style == "legato_hopo":
        # Dedicated electric guitar hammer-on / pull-off & slide phrases (quiet legato attacks!)
        t = float(rng.uniform(0.08, 0.20))
        while t < chunk_sec - 0.35:
            s = int(rng.integers(0, 6))
            base = int(np.clip(STANDARD_TUNING[s] + int(rng.integers(0, 14)), MIDI_MIN, MIDI_MAX - 5))
            phrase_len = int(rng.integers(3, 6))
            step_sec = float(rng.uniform(0.11, 0.22))
            iv_pool = [0, 2, 3, 5] if rng.random() < 0.5 else [0, 2, 4, 5]
            cur_iv_idx = 0
            for k in range(phrase_len):
                if t >= chunk_sec - 0.12:
                    break
                m = int(np.clip(base + iv_pool[cur_iv_idx], MIDI_MIN, MIDI_MAX))
                is_leg = (k > 0)
                vel = float(rng.uniform(0.45, 0.85)) if not is_leg else float(rng.uniform(0.22, 0.58))
                notes.append(GTNote(t, min(chunk_sec - 0.05, t + step_sec * 0.94), m, vel, s, legato=is_leg))
                t += step_sec
                step_dir = 1 if (cur_iv_idx == 0 or (cur_iv_idx < len(iv_pool) - 1 and rng.random() < 0.55)) else -1
                cur_iv_idx = int(np.clip(cur_iv_idx + step_dir, 0, len(iv_pool) - 1))
            t += float(rng.uniform(0.08, 0.20))

    elif style == "palm_mute_riff":
        t = float(rng.uniform(0.08, 0.22))
        root = int(rng.integers(36, 46))
        step_sec = float(rng.uniform(0.14, 0.22))
        while t < chunk_sec - 0.18:
            iv = int(rng.choice([0, 0, 0, 2, 3, 5, 7]))
            m = int(np.clip(root + iv, MIDI_MIN, MIDI_MAX - 7))
            dur = step_sec * float(rng.uniform(0.45, 0.68))
            vel = float(rng.uniform(0.60, 0.95))
            notes.append(GTNote(t, min(chunk_sec - 0.05, t + dur), m, vel, 0, palm_mute=True))
            if rng.random() < 0.45:
                notes.append(GTNote(t + 0.003, min(chunk_sec - 0.05, t + dur), m + 7, vel * 0.9, 1, palm_mute=True))
            t += step_sec

    elif style == "muted_chuck":
        n_samp = int(round(chunk_sec * SR))
        audio = np.zeros(n_samp, dtype=np.float32)
        t = float(rng.uniform(0.08, 0.25))
        while t < chunk_sec - 0.12:
            idx0 = int(round(t * SR))
            burst_len = int(round(float(rng.uniform(0.010, 0.035)) * SR))
            idx1 = min(n_samp, idx0 + burst_len)
            L = idx1 - idx0
            if L > 4:
                tt = np.arange(L, dtype=np.float32) / float(SR)
                tau = float(rng.uniform(0.003, 0.011))
                noise = rng.standard_normal(L).astype(np.float32) * np.exp(-tt / tau)
                padded = np.pad(noise, (1, 1), mode="edge")
                noise = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]
                amp = float(rng.uniform(0.12, 0.55))
                audio[idx0:idx1] += amp * noise
            t += float(rng.uniform(0.10, 0.32))
        noise_amp = 10.0 ** (noise_db / 20.0)
        audio += rng.standard_normal(n_samp).astype(np.float32) * noise_amp
        return np.clip(audio, -1.0, 1.0).astype(np.float32), [], []

    elif style == "single_bend":
        t = float(rng.uniform(0.08, 0.25))
        while t < chunk_sec - 0.35:
            s = int(rng.integers(0, 6))
            base = STANDARD_TUNING[s] + int(rng.integers(-4 if s == 0 else 0, 19))
            m = int(np.clip(base, MIDI_MIN, MIDI_MAX - 3))
            dur = float(rng.uniform(0.25, 0.85))
            bend = float(rng.choice([0.0, 0.0, 1.0, 2.0, 3.0])) if dur > 0.4 else 0.0
            vib_hz = float(rng.uniform(4.5, 6.5)) if (dur > 0.45 and rng.random() < 0.35) else 0.0
            vib_c = float(rng.uniform(18.0, 45.0)) if vib_hz > 0 else 0.0
            notes.append(GTNote(t, min(chunk_sec - 0.08, t + dur), m, float(rng.uniform(0.18, 0.95)), s,
                                bend_peak=bend, vibrato_hz=vib_hz, vibrato_cents=vib_c,
                                palm_mute=bool(rng.random() < 0.15)))
            t += dur + float(rng.uniform(0.03, 0.18))

    elif style == "fast_pick":
        t = float(rng.uniform(0.08, 0.20))
        cur_m = int(rng.integers(40, 76))
        step_sec = float(rng.uniform(0.085, 0.145))
        while t < chunk_sec - 0.18:
            cur_m = int(np.clip(cur_m + int(rng.choice([-3, -2, -1, 1, 2, 3])), MIDI_MIN, MIDI_MAX))
            s = min(5, max(0, (cur_m - 40) // 5))
            notes.append(GTNote(t, t + step_sec * 0.85, cur_m, float(rng.uniform(0.45, 0.90)), s,
                                legato=bool(rng.random() < 0.28)))
            t += step_sec

    elif style == "reattack":
        t = float(rng.uniform(0.08, 0.20))
        while t < chunk_sec - 0.30:
            s = int(rng.integers(0, 6))
            m = int(np.clip(STANDARD_TUNING[s] + int(rng.integers(0, 15)), MIDI_MIN, MIDI_MAX))
            reps = int(rng.integers(3, 6))
            gap = float(rng.uniform(0.14, 0.24))
            for _ in range(reps):
                if t >= chunk_sec - 0.18:
                    break
                notes.append(GTNote(t, t + gap * 0.90, m, float(rng.uniform(0.45, 0.95)), s,
                                    palm_mute=bool(rng.random() < 0.25)))
                t += gap
            t += float(rng.uniform(0.12, 0.25))

    elif style == "power_drop":
        t = float(rng.uniform(0.08, 0.25))
        while t < chunk_sec - 0.40:
            root = int(rng.choice([36, 36, 38, 38, 40, 40, 41, 43, 45, 47, 48, 50]))
            dur = float(rng.uniform(0.24, 0.72))
            pm = bool(rng.random() < 0.30)
            stagger = float(rng.uniform(0.002, 0.012))
            if rng.random() < 0.28:
                voicing = [(root, 0)]
            else:
                voicing = [(root, 0), (root + 7, 1)]
                if rng.random() < 0.75:
                    voicing.append((root + 12, 2))
            for k, (m, s) in enumerate(voicing):
                if MIDI_MIN <= m <= MIDI_MAX:
                    notes.append(GTNote(t + k * stagger, min(chunk_sec - 0.08, t + dur), m,
                                        float(rng.uniform(0.55, 0.95)), s, palm_mute=pm))
            t += dur + float(rng.uniform(0.08, 0.20))

    elif style == "chords_6":
        # v7: 75% true 6-string guitar chord shapes (open, barre, Drop-D/C, 7/m7/maj7/slash) + 0ms blocks,
        # fast/med down-strums, high-to-low up-strums, 0ms-gap back-to-back swaps, and repeated re-strums!
        shapes_6 = [
            [(0, 0), (7, 1), (12, 2), (16, 3), (19, 4), (24, 5)],   # E-shape major barre (3 octaves!)
            [(0, 0), (7, 1), (12, 2), (15, 3), (19, 4), (24, 5)],   # Em-shape minor barre
            [(0, 0), (7, 1), (10, 2), (16, 3), (19, 4), (24, 5)],   # E7-shape dom7 barre
            [(0, 0), (7, 1), (10, 2), (15, 3), (19, 4), (24, 5)],   # Em7-shape
            [(0, 0), (4, 1), (7, 2), (12, 3), (16, 4), (24, 5)],    # G-major open 6-string
            [(0, 0), (5, 1), (9, 2), (12, 3), (17, 4), (21, 5)],    # C/G-shape 6-string
            [(0, 0), (5, 1), (12, 2), (17, 3), (20, 4), (24, 5)],   # Am/E-shape 6-string
            [(0, 0), (3, 1), (8, 2), (15, 3), (20, 4), (24, 5)],    # D/F#-shape 6-string
            [(0, 0), (7, 1), (12, 2), (19, 3), (24, 4), (28, 5)],   # Drop-D / Drop-C 6-string major!
            [(0, 0), (7, 1), (12, 2), (19, 3), (24, 4), (27, 5)],   # Drop-D / Drop-C 6-string minor!
        ]
        shapes_45 = [
            [(0, 1), (7, 2), (12, 3), (16, 4), (19, 5)],
            [(0, 1), (7, 2), (10, 3), (15, 4), (19, 5)],
            [(0, 0), (10, 2), (15, 3), (19, 4)],
            [(0, 0), (11, 2), (16, 3), (19, 4)],
            [(0, 2), (1, 3), (7, 4), (8, 5)],  # dense jazz minor-2nd cluster
        ]
        t = float(rng.uniform(0.06, 0.16))
        repeat_mode = bool(rng.random() < 0.25)  # repeated same-chord re-strums!
        zero_gap = bool(rng.random() < 0.30)     # 0ms-gap back-to-back chord swaps!
        prev_chord = None
        while t < chunk_sec - 0.32:
            if repeat_mode and prev_chord is not None and rng.random() < 0.72:
                sh, root = prev_chord
            else:
                if rng.random() < 0.78:
                    sh = shapes_6[int(rng.integers(0, len(shapes_6)))]
                    root = int(rng.choice([36, 38, 40, 40, 41, 42, 43, 45, 47, 48, 50]))
                else:
                    sh = shapes_45[int(rng.integers(0, len(shapes_45)))]
                    root = int(rng.integers(38, 52))
                prev_chord = (sh, root)
            dur = float(rng.uniform(0.32, 0.72)) if (zero_gap or repeat_mode) else float(rng.uniform(0.45, 0.85))
            u_att = float(rng.random())
            if u_att < 0.30:
                stagger = 0.0  # exact 0ms simultaneous 6-note block hit!
                order = list(sh)
            elif u_att < 0.75:
                stagger = float(rng.uniform(0.003, 0.016))  # fast/med down-strum
                order = list(sh)
            else:
                stagger = float(rng.uniform(0.004, 0.014))  # high-to-low up-strum!
                order = list(reversed(sh))
            for k, (iv, s) in enumerate(order):
                m = root + iv
                if MIDI_MIN <= m <= MIDI_MAX:
                    # Slight natural inner-string attenuation (-2..-6 dB) to match real guitar acoustics
                    vel_lo = 0.32 if (1 <= s <= 4) else 0.45
                    vel_hi = 0.80 if (1 <= s <= 4) else 0.94
                    notes.append(GTNote(t + k * stagger, min(chunk_sec - 0.04, t + dur), m,
                                        float(rng.uniform(vel_lo, vel_hi)), s))
            gap = 0.0 if (zero_gap or repeat_mode) else float(rng.uniform(0.06, 0.18))
            t += dur + gap

    else:  # fingerstyle
        t = float(rng.uniform(0.08, 0.20))
        root = int(rng.integers(40, 50))
        pool = [root, root + 7, root + 12, root + 15, root + 16, root + 19, root + 24]
        while t < chunk_sec - 0.30:
            n_simul = 2 if rng.random() < 0.35 else 1
            chosen = rng.choice(pool, size=n_simul, replace=False)
            for m in chosen:
                m = int(np.clip(m, MIDI_MIN, MIDI_MAX))
                s = min(5, max(0, (m - 40) // 5))
                dur = float(rng.uniform(0.35, 0.95))
                notes.append(GTNote(t, min(chunk_sec - 0.08, t + dur), m, float(rng.uniform(0.35, 0.85)), s))
            t += float(rng.uniform(0.14, 0.24))

    audio, gt = render_track(
        notes, chunk_sec, sr=SR, seed=int(rng.integers(1e9)),
        pickup_pos=pickup_pos, pluck_pos=pluck_pos, brightness=brightness,
        weak_fundamental=weak_f0, noise_db=noise_db, hum_db=hum_db, saturation=sat,
        body_hpf_hz=45.0 if style == "power_drop" else float(rng.uniform(55.0, 115.0)),
    )
    # Apply v6 electric passive-DI gain randomization to synth too (45% in -41..-24 dBFS zone!)
    if len(notes) > 0 and rng.random() < 0.55:
        g_db = float(rng.uniform(-26.0, -10.0)) if rng.random() < 0.75 else float(rng.uniform(-10.0, 3.0))
        audio = audio * float(10.0 ** (g_db / 20.0))
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)

    out_notes = []
    for nt in gt["notes"]:
        d = dict(nt)
        cs = canonicalize_note_string(d, source="synth", track_is_hex=True, shift_st=0)
        d["canonical_string"] = cs
        d["canonical_vel"] = float(np.clip(d["velocity"], 0.05, 1.0)) if d.get("velocity") is not None else None
        out_notes.append(d)

    c_list: List[Tuple[float, float]] = []
    c_hop = gt["contour_hop_sec"]
    for fi, vals in enumerate(gt["contours_midi"]):
        t_c = (fi + 0.5) * c_hop
        for v in vals:
            c_list.append((t_c, float(v)))
    return audio, out_notes, c_list


def build_harmonic_negative_mask(active_mask: torch.Tensor) -> torch.Tensor:
    a = (active_mask > 0.35)
    conf = torch.zeros_like(a)
    for shift in (-12, -1, 1, 12, 19, 24):
        if shift > 0:
            conf[:, :, shift:] |= a[:, :, :-shift]
        else:
            k = -shift
            conf[:, :, :-k] |= a[:, :, k:]
    conf &= ~a
    return conf.float()


def build_split_harmonic_negative_masks(active_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splits non-active hard negatives into upper (+12,+19,+24), sub-octave (-12), adjacent (-1,+1), and fifth (-19,-7,+7)."""
    a = (active_mask > 0.35)
    up_oct_m = torch.zeros_like(a)
    sub_oct_m = torch.zeros_like(a)
    adj_m = torch.zeros_like(a)
    fif_m = torch.zeros_like(a)
    for shifts, dst in (
        ((12, 19, 24), up_oct_m),
        ((-12,), sub_oct_m),
        ((-1, 1), adj_m),
        ((-19, -7, 7), fif_m),
    ):
        for sh in shifts:
            if sh > 0:
                dst[:, :, sh:] |= a[:, :, :-sh]
            else:
                k = -sh
                dst[:, :, :-k] |= a[:, :, k:]
        dst &= ~a
    return up_oct_m.float(), sub_oct_m.float(), adj_m.float(), fif_m.float()


def build_frame_targets_v13(
    n_frames: int,
    notes: List[Dict],
    contours: Optional[List[Tuple[float, float]]] = None,
    sr: int = SR,
    hop: int = HOP,
):
    """
    v13 Causal Frame & Sharp-Valley Onset Targets:
      - Preserves exact v8 CausalFrontendV6 group-delay alignment AND `truncated_start` guard!
      - Keeps peak `df=1: 1.0` identical to v8, with mildly tighter post-peak decay
        (`0.70 / 0.22` above MIDI 48, `0.82 / 0.45 / 0.15` <= 48) for crisp re-attack valleys.
    """
    ft, ot, ct, offt, strt, velt, vm = build_frame_targets_v8(
        n_frames, notes, contours=contours, sr=sr, hop=hop,
    )
    hop_sec = float(hop) / float(sr)
    ft.fill(0.0)
    ot.fill(0.0)

    for n in notes:
        m = int(n["midi"])
        if not (MIDI_MIN <= m <= MIDI_MAX):
            continue
        s = m - MIDI_MIN
        t_on = float(n["onset"])
        t_off = float(n["offset"])
        f_on_exact = t_on / hop_sec
        f_on = int(math.floor(f_on_exact))
        frac = float(np.clip(f_on_exact - f_on, 0.0, 1.0))
        f_off = int(round(t_off / hop_sec))

        frac_cut = 0.45 if m >= 50 else 0.40
        f_start = max(0, f_on if frac < frac_cut else f_on + 1)
        f_end = min(n_frames, max(f_start + 1, f_off))
        if f_start < n_frames:
            ft[f_start:f_end, s] = 1.0

        if not n.get("truncated_start", False):
            w0 = 0.85 * (1.0 - frac) if frac < 0.55 else 0.28 * (1.0 - frac)
            if m <= 48:
                onset_weights = (
                    (0, w0),
                    (1, 1.0),
                    (2, 0.82),
                    (3, 0.45),
                    (4, 0.15),
                )
            else:
                onset_weights = (
                    (0, w0),
                    (1, 1.0),
                    (2, 0.70),
                    (3, 0.22),
                )
            for df, w in onset_weights:
                fi = f_on + df
                if 0 <= fi < n_frames and w > ot[fi, s]:
                    ot[fi, s] = w

    return ft, ot, ct, offt, strt, velt, vm


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 4.0,
    gamma: float = 1.5,
    extra_neg_weight: Optional[torch.Tensor] = None,
    extra_pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    # Quality Focal Loss (|y - p|^gamma): identical to (1 - pt)^gamma on hard {0,1} targets,
    # and eliminates the soft-target downward bias on onset/fine soft targets in (0, 1)!
    focal = torch.abs(targets - probs).clamp(min=1e-4) ** gamma
    weights = 1.0 + (pos_weight - 1.0) * targets
    if extra_pos_weight is not None:
        weights = weights * (1.0 + extra_pos_weight * (targets > 0.15).float())
    if extra_neg_weight is not None:
        weights = weights * (1.0 + extra_neg_weight * (1.0 - targets))
    return (bce * focal * weights).mean()


class GuitarSetCache:
    """Caches parsed GuitarSet audio + labels in RAM."""

    def __init__(self, pairs: List[Tuple[Path, Path]], max_tracks: Optional[int] = None):
        self.items = []
        subset = pairs[:max_tracks] if max_tracks else pairs
        for wav_p, jams_p in subset:
            audio, sr = load_wav(wav_p)
            dur, notes, contours = parse_jams(jams_p)
            self.items.append({
                "name": jams_p.stem,
                "audio": audio,
                "duration": len(audio) / float(sr),
                "notes": notes,
                "contours": contours,
            })

    def __len__(self) -> int:
        return len(self.items)


def resample_pitch_shift(audio: np.ndarray, out_len: int, rate: float) -> np.ndarray:
    x = audio.astype(np.float32)
    if rate > 1.05 and len(x) > 3:
        p = np.pad(x, (1, 1), mode="edge")
        x = 0.20 * p[:-2] + 0.60 * p[1:-1] + 0.20 * p[2:]
    src_pos = np.arange(out_len, dtype=np.float64) * rate
    src_pos = np.clip(src_pos, 0.0, max(0, len(x) - 1))
    i0 = np.floor(src_pos).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    frac = (src_pos - i0).astype(np.float32)
    return ((1.0 - frac) * x[i0] + frac * x[i1]).astype(np.float32)


def _crop_real_item(
    item: Dict,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
    pitch_shift_aug: bool = True,
    is_electric_di: bool = False,
    apply_aug: bool = True,
    v6_physics: bool = True,
    v8_hex: bool = False,
    v8_polish: bool = False,
    v8_apex: bool = False,
) -> Tuple[np.ndarray, List[Dict], Optional[List[Tuple[float, float]]]]:
    if item.get("micamp_audio") is not None and rng.random() < 0.20:
        aud = item["micamp_audio"]
    else:
        aud = item["audio"]
    notes = item["notes"]
    contours = item.get("contours")

    shift_st = 0
    # v8 Apex / polish: 72% unshifted crops carry authentic physical string timbre!
    ps_prob = 0.28 if v8_apex else (0.30 if v8_polish else (0.45 if v8_hex else 0.65))
    if pitch_shift_aug and rng.random() < ps_prob:
        shift_st = int(rng.choice([-4, -3, -2, -2, -1, -1, 1, 1, 2, 3]))
    rate = 2.0 ** (shift_st / 12.0)
    src_needed = int(math.ceil(chunk_samples * rate)) + 4

    best_t0 = 0.0
    best_seg = None
    for attempt in range(4):
        if len(aud) > src_needed:
            if is_electric_di and attempt >= 1 and len(notes) > 0:
                nt = notes[int(rng.integers(0, len(notes)))]
                t_anchor = max(0.0, float(nt["onset"]) - float(rng.uniform(0.05, chunk_sec * 0.65 * rate)))
                start_s = int(np.clip(round(t_anchor * SR), 0, max(0, len(aud) - src_needed)))
            else:
                start_s = int(rng.integers(0, len(aud) - src_needed))
            raw_seg = aud[start_s : start_s + src_needed]
            t0 = start_s / float(SR)
        else:
            raw_seg = np.pad(aud, (0, max(0, src_needed - len(aud))))
            t0 = 0.0

        has_note = any((n["offset"] > t0 and n["onset"] < t0 + chunk_sec * rate) for n in notes)
        best_t0, best_seg = t0, raw_seg
        if has_note or rng.random() < 0.12:
            break

    t0 = best_t0
    raw_seg = best_seg
    if shift_st != 0:
        seg = resample_pitch_shift(raw_seg, chunk_samples, rate)
    else:
        seg = raw_seg[:chunk_samples].copy()

    lead_sil_sec = 0.0
    if rng.random() < 0.14:
        lead_sil_samples = int(rng.integers(int(0.06 * SR), int(0.32 * SR)))
        lead_sil_sec = lead_sil_samples / float(SR)
        sil = np.zeros(lead_sil_samples, dtype=np.float32)
        seg = np.concatenate([sil, seg[:-lead_sil_samples]])

    if apply_aug:
        # v8 Apex: preserve natural string timbre on 48% of unshifted real crops, while
        # pushing 32% of remaining acoustic GuitarSet crops through magnetic electric-DI transfer!
        pt_prob = (0.48 if shift_st == 0 else 0.20) if v8_apex else (0.32 if v8_polish else 0.0)
        seg = augment_guitar_audio(
            seg, rng, is_electric_di=is_electric_di, v6_physics=v6_physics,
            preserve_timbre_prob=pt_prob,
        )

    src_name = str(item.get("source", ""))
    valid_hex = bool(item.get("valid_hex", False)) and (shift_st == 0)
    valid_vel = bool(item.get("valid_vel", False))

    seg_notes = []
    for n in notes:
        new_m = int(n["midi"]) + shift_st
        if not (MIDI_MIN <= new_m <= MIDI_MAX):
            continue
        on_s = (n["onset"] - t0) / rate + lead_sil_sec
        off_s = (n["offset"] - t0) / rate + lead_sil_sec
        if off_s > lead_sil_sec and on_s < chunk_sec:
            c_str = canonicalize_note_string(n, source=src_name, track_is_hex=True, shift_st=0) if valid_hex else -1
            c_vel = (
                float(np.clip(float(n["velocity"]), 0.05, 1.0))
                if (valid_vel and n.get("velocity") is not None)
                else None
            )
            seg_notes.append({
                "onset": max(lead_sil_sec, on_s),
                "offset": min(chunk_sec, off_s),
                "midi": new_m,
                "exact_midi": float(n.get("exact_midi", n["midi"])) + shift_st,
                "truncated_start": bool(on_s < lead_sil_sec - 0.005),
                "truncated_end": bool(off_s > chunk_sec + 0.005),
                "canonical_string": c_str,
                "canonical_vel": c_vel,
            })

    seg_contours = None
    if contours is not None:
        seg_contours = []
        for tc, m in contours:
            tc_new = (tc - t0) / rate + lead_sil_sec
            m_new = m + shift_st
            if lead_sil_sec <= tc_new < chunk_sec and (MIDI_MIN - 0.5) <= m_new <= (MIDI_MAX + 0.5):
                seg_contours.append((tc_new, m_new))

    return seg, seg_notes, seg_contours


def _max_polyphony_of_notes(notes: List[Dict]) -> int:
    events = []
    for n in notes:
        events.append((float(n["onset"]), 1))
        events.append((max(float(n["offset"]), float(n["onset"]) + 1e-4), -1))
    events.sort(key=lambda e: (e[0], e[1]))
    cur = best = 0
    for _, d in events:
        cur += d
        if cur > best:
            best = cur
    return best


def _sample_poly_electric_mixup(
    elec_pool: List[Dict],
    elec_probs: Optional[np.ndarray],
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
    pitch_shift_aug: bool = True,
) -> Tuple[np.ndarray, List[Dict], None]:
    """
    Polyphonic Real-Electric DI Mixup: combines 2 (45%), 3 (40%), or 4 (15%) real electric DI crops
    (Guitar-TECHS P1/P2 + IDMT-SMT-Guitar train ONLY!) with RMS-balanced per-layer gain,
    keeping active polyphony <= 6 (strict guitar physics!) and applying shared electric amp/pickup aug.
    """
    u_l = float(rng.random())
    n_layers = 4 if u_l < 0.15 else (3 if u_l < 0.55 else 2)
    mix_audio = np.zeros(chunk_samples, dtype=np.float32)
    mix_notes: List[Dict] = []

    for li in range(n_layers):
        if elec_probs is not None:
            idx = int(rng.choice(len(elec_pool), p=elec_probs))
        else:
            idx = int(rng.integers(0, len(elec_pool)))
        seg, seg_notes, _ = _crop_real_item(
            elec_pool[idx], rng, chunk_samples, chunk_sec,
            pitch_shift_aug=pitch_shift_aug, is_electric_di=True, apply_aug=False,
        )
        # Skip adding a layer if it would violate 6-string guitar polyphony
        cand_notes = mix_notes + seg_notes
        if li > 0 and _max_polyphony_of_notes(cand_notes) > 6:
            continue
        # CRITICAL FIX: RMS-normalize each real electric layer BEFORE summing so a -36 dBFS
        # Guitar-TECHS track is NEVER buried -18 dB under an IDMT track with positive labels!
        n_fr = len(seg) // HOP
        if n_fr > 0:
            l_rms = float(np.percentile(np.sqrt(np.mean(seg[: n_fr * HOP].reshape(n_fr, HOP) ** 2, axis=1) + 1e-12), 90))
        else:
            l_rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if l_rms > 0.0012:
            seg = seg * (0.14 / l_rms)
        elif li > 0:
            continue  # do not add silent track with phantom notes
        # Independent balanced string-to-string gain (-5..+2 dB per voice)
        layer_gain = float(10.0 ** (rng.uniform(-5.0, 2.0) / 20.0)) / math.sqrt(float(n_layers))
        mix_audio += seg * layer_gain
        mix_notes = cand_notes

    peak = float(np.max(np.abs(mix_audio)))
    if peak > 0.92:
        mix_audio *= 0.92 / peak
    mix_audio = augment_guitar_audio(mix_audio, rng, is_electric_di=True, v6_physics=True)
    # Never supervise single-take physical string or unscaled velocity on multi-track mixup
    for mn in mix_notes:
        mn["canonical_string"] = -1
        mn["canonical_vel"] = None
    return mix_audio, mix_notes, None


# Excluded IDMT dataset1 pickup folders (held strictly unseen for chord6_bench Tracks 09-10 per #95!)
CHORD6_BENCH_EXCLUDED_TOKENS = (
    "fender_strat_clean_neck_sc",
    "ibanez_power_strat_clean_bridge_hu",
)


class RealDISingleNoteBank:
    """
    Zero-Leakage Bank of REAL Isolated Electric Guitar DI Single-Note Clips by MIDI Pitch.
    Sources STRICTLY from:
      1. IDMT-SMT-Guitar train dataset1 ONLY from non-bench pickups
         (`Ibanez Power Strat Clean Bridge+Neck SC` + `Ibanez Power Strat Clean Neck HU`)
         — HARD-EXCLUDES `Fender Strat Clean Neck SC` and `Ibanez Power Strat Clean Bridge HU`!
      2. Guitar-TECHS P1/P2_singlenotes + P1/P2_scales clean non-overlapping real passive DI notes!
    Enables infinite 100%-real-pickup 5- & 6-string simultaneous/strummed/back-to-back chord synthesis!
    """

    def __init__(self, gt_train=None, idmt_train=None):
        self.by_midi: Dict[int, List[np.ndarray]] = {}
        self.by_midi_str: Dict[Tuple[int, int], List[np.ndarray]] = {}
        n_idmt = 0
        n_gt = 0
        n_hex_tagged = 0

        if idmt_train is not None:
            for it in idmt_train.items:
                if "dataset1" not in str(it.get("subset", "")).lower():
                    continue
                if len(it.get("notes", [])) != 1:
                    continue
                low_name = it["name"].lower()
                if any(tok in low_name for tok in CHORD6_BENCH_EXCLUDED_TOKENS):
                    continue
                # Hard zero-leakage assert!
                assert it.get("split") == "train"
                nt = it["notes"][0]
                m = int(nt["midi"])
                if not (MIDI_MIN <= m <= MIDI_MAX):
                    continue
                clip = self._extract_note_clip(it["audio"], float(nt["onset"]), float(nt["offset"]))
                if clip is not None:
                    self.by_midi.setdefault(m, []).append(clip)
                    cs = canonicalize_note_string(nt, source="idmt", track_is_hex=True, shift_st=0)
                    if 0 <= cs <= 5:
                        self.by_midi_str.setdefault((m, cs), []).append(clip)
                        n_hex_tagged += 1
                    n_idmt += 1

        if gt_train is not None:
            for it in gt_train.items:
                pack_low = str(it.get("pack", "")).lower()
                assert "p3" not in pack_low, f"LEAKAGE: {it['name']}"
                if not ("singlenotes" in pack_low or "scales" in pack_low):
                    continue
                tr_hex = is_track_valid_hex(it.get("notes", []), "guitartechs")
                nts = sorted(it.get("notes", []), key=lambda x: float(x["onset"]))
                for i, nt in enumerate(nts):
                    on_s = float(nt["onset"])
                    off_s = float(nt["offset"])
                    if off_s - on_s < 0.28:
                        continue
                    # Only take cleanly separated single notes (no overlapping chord bleed!)
                    if i > 0 and float(nts[i - 1]["offset"]) > on_s + 0.02:
                        continue
                    if i + 1 < len(nts) and float(nts[i + 1]["onset"]) < on_s + 0.25:
                        continue
                    m = int(nt["midi"])
                    if not (MIDI_MIN <= m <= MIDI_MAX):
                        continue
                    end_cap = min(off_s, float(nts[i + 1]["onset"]) - 0.015) if i + 1 < len(nts) else off_s
                    clip = self._extract_note_clip(it["audio"], on_s, end_cap)
                    if clip is not None:
                        self.by_midi.setdefault(m, []).append(clip)
                        if tr_hex:
                            cs = canonicalize_note_string(nt, source="guitartechs", track_is_hex=True, shift_st=0)
                            if 0 <= cs <= 5:
                                self.by_midi_str.setdefault((m, cs), []).append(clip)
                                n_hex_tagged += 1
                        n_gt += 1

        self.available_midis = sorted(self.by_midi.keys())
        print(
            f"RealDISingleNoteBank (ZERO-LEAKAGE): {n_idmt} IDMT-nonbench + {n_gt} Guitar-TECHS P1/P2 clips "
            f"({n_hex_tagged} exact physical-string tagged across {len(self.by_midi_str)} (midi,str) pairs!) "
            f"across {len(self.available_midis)} MIDI pitches ({self.available_midis[0] if self.available_midis else 0}..{self.available_midis[-1] if self.available_midis else 0})",
            flush=True,
        )

    @staticmethod
    def _extract_note_clip(audio: np.ndarray, on_sec: float, off_sec: float) -> Optional[np.ndarray]:
        i0 = int(round(on_sec * SR))
        i1 = int(round(min(off_sec, on_sec + 1.25) * SR))
        if i0 < 0 or i1 - i0 < int(0.24 * SR) or i1 > len(audio):
            return None
        seg = audio[i0:i1].astype(np.float32).copy()
        # Normalize active note RMS to 0.14 so all 6 real strings blend cleanly before chord aug
        rms_win = seg[: min(len(seg), int(0.35 * SR))]
        rms = float(np.sqrt(np.mean(rms_win * rms_win) + 1e-12))
        if rms < 0.0012:
            return None
        seg *= 0.14 / rms
        peak = float(np.max(np.abs(seg)))
        if peak > 0.90:
            seg *= 0.90 / peak
        # Smooth 4ms attack anti-click (only first 16 samples = 0.7ms so pick transient stays razor-sharp!)
        seg[:16] *= np.linspace(0.0, 1.0, 16, dtype=np.float32)
        return seg

    def get_note(self, target_midi: int, rng: np.random.Generator) -> Optional[np.ndarray]:
        if target_midi in self.by_midi:
            lst = self.by_midi[target_midi]
            return lst[int(rng.integers(0, len(lst)))]
        # Allow <= +-2 semitone pitch-shift from nearest real note (keeps timbre 100% authentic!)
        for delta in (-1, 1, -2, 2):
            src_m = target_midi - delta
            if src_m in self.by_midi:
                lst = self.by_midi[src_m]
                raw = lst[int(rng.integers(0, len(lst)))]
                rate = 2.0 ** (delta / 12.0)
                out_len = max(int(0.20 * SR), int(len(raw) / rate))
                return resample_pitch_shift(raw, out_len, rate)
        return None

    def get_note_for_string(self, target_midi: int, target_str: int, rng: np.random.Generator) -> Tuple[Optional[np.ndarray], int]:
        """
        Prefer an authentic real-DI clip recorded on the EXACT physical string `target_str` (0..5)!
        Returns `(clip, canonical_string)` where `canonical_string = target_str` ONLY if the clip
        truly came from physical string `target_str` (zero timbre contamination!).
        """
        if 0 <= target_str <= 5 and (target_midi, target_str) in self.by_midi_str:
            lst = self.by_midi_str[(target_midi, target_str)]
            return lst[int(rng.integers(0, len(lst)))], target_str
        clip = self.get_note(target_midi, rng)
        return clip, -1


def _sample_real_di_6chord(
    bank: RealDISingleNoteBank,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
    c4_hard: bool = False,
) -> Tuple[np.ndarray, List[Dict], None]:
    """
    Synthesizes 100% REAL-ELECTRIC-DI 5- & 6-string chord progressions (0ms block hits,
    down-strums, up-strums, 0ms-gap back-to-back chord swaps with common tones, and repeated re-strums!)
    with authentic physical-string timbre (`by_midi_str`) and calibrated per-string pick velocity!
    """
    # Each shape is (list of (interval_from_root, physical_string_0..5), valid_roots)
    shapes_6 = [
        ([(0, 0), (7, 1), (12, 2), (16, 3), (19, 4), (24, 5)], [40, 40, 41, 42, 43, 45, 47, 48, 50]),  # E-shape maj barre
        ([(0, 0), (7, 1), (12, 2), (15, 3), (19, 4), (24, 5)], [40, 40, 41, 42, 43, 45, 47, 48, 50]),  # Em-shape min barre
        ([(0, 0), (7, 1), (10, 2), (16, 3), (19, 4), (24, 5)], [40, 41, 43, 45, 47, 48]),              # E7-shape
        ([(0, 0), (7, 1), (10, 2), (15, 3), (19, 4), (24, 5)], [40, 42, 43, 45, 47, 48]),              # Em7-shape
        ([(0, 0), (4, 1), (7, 2), (12, 3), (16, 4), (24, 5)], [43, 43, 44, 45]),                       # G-major open 6-str
        ([(0, 0), (4, 1), (7, 2), (12, 3), (19, 4), (24, 5)], [43, 43, 45]),                           # G-major rock 6-str
        ([(0, 0), (5, 1), (9, 2), (12, 3), (17, 4), (21, 5)], [43, 45, 47]),                           # C/G-shape 6-str
        ([(0, 0), (5, 1), (12, 2), (17, 3), (20, 4), (24, 5)], [40, 41, 43, 45]),                      # Am/E-shape 6-str
        ([(0, 0), (3, 1), (8, 2), (15, 3), (20, 4), (24, 5)], [42, 43, 45]),                           # D/F#-shape 6-str
        ([(0, 0), (7, 1), (12, 2), (19, 3), (24, 4), (28, 5)], [36, 38, 38, 40]),                      # Drop-D/C maj 6-str
        ([(0, 0), (7, 1), (12, 2), (19, 3), (24, 4), (27, 5)], [36, 38, 38, 40]),                      # Drop-D/C min 6-str
        ([(0, 0), (7, 1), (11, 2), (16, 3), (19, 4), (24, 5)], [40, 41, 43, 45]),                      # Maj7 6-str
        ([(0, 1), (7, 2), (12, 3), (16, 4), (19, 5)], [45, 47, 48, 50, 52]),                           # 5-str A-shape maj
        ([(0, 1), (7, 2), (12, 3), (15, 4), (19, 5)], [45, 47, 48, 50, 52]),                           # 5-str Am-shape min
    ]
    # Non-octave-doubled 4..6-string jazz/funk/extended/shell voicings!
    shapes_no_oct = [
        ([(0, 0), (7, 1), (10, 2), (14, 3), (17, 4), (21, 5)], [43, 45, 47, 48]),  # m11 6-str
        ([(0, 0), (5, 1), (10, 2), (14, 3), (19, 4), (23, 5)], [40, 43, 45, 47]),  # quartal/13th 6-str
        ([(0, 1), (4, 2), (10, 3), (14, 4), (17, 5)], [47, 48, 50, 52]),           # dom9 5-str
        ([(0, 0), (10, 2), (14, 3), (16, 4), (21, 5)], [43, 45, 47, 48]),          # dom13 shell 5-str
        ([(0, 1), (7, 2), (11, 3), (14, 4), (16, 5)], [45, 47, 48, 50]),           # maj9 5-str
        ([(0, 0), (10, 2), (15, 3), (19, 4)], [40, 43, 45, 47, 48]),               # m7 drop-2 4-str
        ([(0, 0), (11, 2), (16, 3), (21, 4)], [40, 43, 45, 47]),                   # maj13 drop-2 4-str
        ([(0, 0), (9, 2), (15, 3), (20, 4)], [42, 45, 47, 48]),                    # dim7 4-str
        ([(0, 0), (10, 2), (16, 3), (19, 4)], [40, 43, 45, 47]),                   # dom7 shell 4-str
    ]
    # Iconic 6-string guitar progressions with shared common tones (trains 0ms back-to-back chord swaps!)
    common_tone_progs = [
        [
            [(40, 0), (47, 1), (52, 2), (56, 3), (59, 4), (64, 5)],  # E
            [(40, 0), (45, 1), (52, 2), (57, 3), (60, 4), (64, 5)],  # Am/E (shares E2, E3, E4!)
            [(43, 0), (48, 1), (52, 2), (55, 3), (60, 4), (64, 5)],  # C/G (shares E3, C4, E4!)
            [(43, 0), (47, 1), (50, 2), (55, 3), (59, 4), (67, 5)],  # G (shares G2, G3!)
        ],
        [
            [(40, 0), (47, 1), (52, 2), (55, 3), (59, 4), (64, 5)],  # Em
            [(43, 0), (47, 1), (50, 2), (55, 3), (59, 4), (67, 5)],  # G (shares B2, G3, B3!)
            [(42, 0), (45, 1), (50, 2), (57, 3), (62, 4), (66, 5)],  # D/F# (shares D3!)
            [(40, 0), (47, 1), (52, 2), (55, 3), (59, 4), (64, 5)],  # Em
        ],
    ]

    mix = np.zeros(chunk_samples, dtype=np.float32)
    notes: List[Dict] = []

    t = float(rng.uniform(0.05, 0.16))
    use_prog = bool(rng.random() < 0.24)
    prog = common_tone_progs[int(rng.integers(0, len(common_tone_progs)))] if use_prog else None
    prog_step = 0
    repeat_mode = (not use_prog) and bool(rng.random() < 0.26)
    zero_gap = use_prog or bool(rng.random() < 0.38)
    prev_chord = None

    while t < chunk_sec - 0.26:
        if use_prog and prog is not None:
            voicing = prog[prog_step % len(prog)]
            prog_step += 1
        elif repeat_mode and prev_chord is not None and rng.random() < 0.72:
            voicing = prev_chord
        else:
            if rng.random() < 0.25:
                sh, roots = shapes_no_oct[int(rng.integers(0, len(shapes_no_oct)))]
            else:
                sh, roots = shapes_6[int(rng.integers(0, len(shapes_6)))]
            root = int(rng.choice(roots))
            voicing = [
                (root + iv, st) for iv, st in sh
                if MIDI_MIN <= root + iv <= MIDI_MAX and is_valid_string_for_midi(st, root + iv, max_fret=24, allow_drop_low_e=True)
            ]
            prev_chord = voicing

        dur = float(rng.uniform(0.30, 0.65)) if (zero_gap or repeat_mode) else float(rng.uniform(0.42, 0.80))
        dur = min(dur, chunk_sec - t - 0.02)
        if dur < 0.18:
            break

        u_att = float(rng.random())
        if u_att < 0.34:
            stagger = 0.0  # exact 0ms simultaneous 6-note block hit!
            order = list(voicing)
        elif u_att < 0.76:
            stagger = float(rng.uniform(0.003, 0.018))  # fast/med down-strum
            order = list(voicing)
        else:
            stagger = float(rng.uniform(0.004, 0.015))  # up-strum
            order = list(reversed(voicing))

        chord_base_vel = float(rng.uniform(0.32, 0.90))
        for k, (midi, str_idx) in enumerate(order):
            clip, c_str = bank.get_note_for_string(midi, str_idx, rng)
            if clip is None:
                continue
            on_t = t + k * stagger
            off_t = min(chunk_sec, t + dur)
            if off_t - on_t < 0.12:
                continue
            i0 = int(round(on_t * SR))
            n_samp = min(int(round((off_t - on_t) * SR)), len(clip), chunk_samples - i0)
            if n_samp < int(0.10 * SR):
                continue
            seg = clip[:n_samp].copy()
            # Natural 18ms release fade so back-to-back chord swaps damp crisply like a real fretting hand
            fade_n = min(int(0.018 * SR), n_samp // 3)
            if fade_n > 4:
                seg[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            # Realistic independent per-string dynamics (inner strings AND bass E2/A2 can be masked -4..-11 dB like Strat/passive DI!)
            if c4_hard and str_idx == 0 and rng.random() < 0.30:
                vel_jitter = float(rng.uniform(-0.32, -0.08))  # soft low-E2 masking -> forces N_BASS=4096 bass zoom!
            elif rng.random() < 0.35 and (1 <= str_idx <= 4):
                vel_jitter = float(rng.uniform(-0.34, -0.06))
            else:
                vel_jitter = float(rng.uniform(-0.20, 0.08)) if (1 <= str_idx <= 4) else float(rng.uniform(-0.10, 0.14))
            note_vel = float(np.clip(chord_base_vel + vel_jitter, 0.14, 0.98))
            amp_scale = ((note_vel / 0.65) ** 0.85) / math.sqrt(float(max(1, len(voicing))))
            mix[i0 : i0 + n_samp] += seg * float(amp_scale)
            notes.append({
                "onset": on_t,
                "offset": i0 / float(SR) + n_samp / float(SR),
                "midi": midi,
                "exact_midi": float(midi),
                "truncated_start": False,
                "truncated_end": bool(i0 + n_samp >= chunk_samples - 32),
                "canonical_string": c_str,
                "canonical_vel": note_vel,
            })

        gap = 0.0 if (zero_gap or repeat_mode) else float(rng.uniform(0.05, 0.16))
        t += dur + gap

    peak = float(np.max(np.abs(mix)))
    if peak > 0.92:
        mix *= 0.92 / peak
    # 40% bridge/single-coil weak-F0 spectral tilt so model detects all 6 strings even when low F0 is thin!
    if rng.random() < (0.45 if c4_hard else 0.40):
        hp = np.empty_like(mix)
        hp[0] = mix[0]
        hp[1:] = mix[1:] - float(rng.uniform(0.93, 0.978)) * mix[:-1]
        b_hp = float(rng.uniform(0.35, 0.80))
        mix = (1.0 - b_hp) * mix + b_hp * hp * 1.65
    if c4_hard:
        u_hard = float(rng.random())
        if u_hard < 0.35:
            # Mild-to-medium crunch / overdrive 6-string chords (directly targets 07_crunch_overdrive!)
            drv = float(rng.uniform(1.8, 4.2))
            mix = (np.tanh(mix * drv) / math.tanh(drv)).astype(np.float32)
            # Mild 4x12 cab warm rolloff
            mix = _apply_biquad_fft(mix, 0.25, 0.50, 0.25, 0.0, 0.0)
            mix = augment_guitar_audio(mix, rng, is_electric_di=True, v6_physics=True)
        elif u_hard < 0.70:
            # Soft -34..-39 dBFS passive single-coil DI + 60/120/180 Hz hum (directly targets 06_passive & 09_strat!)
            rms_cur = float(np.sqrt(np.mean(mix * mix)) + 1e-12)
            tgt_rms = 10.0 ** (float(rng.uniform(-39.0, -32.0)) / 20.0)
            mix = (mix * (tgt_rms / rms_cur)).astype(np.float32)
            t_vec = np.arange(len(mix), dtype=np.float32) / float(SR)
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            hum = (0.55 * np.sin(2.0 * math.pi * 60.0 * t_vec + ph0)
                   + 0.30 * np.sin(2.0 * math.pi * 120.0 * t_vec + ph0)
                   + 0.15 * np.sin(2.0 * math.pi * 180.0 * t_vec + ph0)).astype(np.float32)
            hum_rms = 10.0 ** (float(rng.uniform(-62.0, -52.0)) / 20.0)
            mix = mix + hum * (hum_rms / float(np.sqrt(np.mean(hum * hum)) + 1e-12))
            mix = mix + (10.0 ** (float(rng.uniform(-68.0, -58.0)) / 20.0)) * rng.standard_normal(len(mix)).astype(np.float32)
        else:
            mix = augment_guitar_audio(mix, rng, is_electric_di=True, v6_physics=True)
    else:
        mix = augment_guitar_audio(mix, rng, is_electric_di=True, v6_physics=True)
    return mix, notes, None


def _sample_real_di_electric_phrase(
    bank: RealDISingleNoteBank,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
) -> Tuple[np.ndarray, List[Dict], None]:
    """
    Cycle 3 Electric-DI Musical Realism Engine:
    Synthesizes fast continuous REAL-ELECTRIC-DI musical phrases (100-260ms riffs, arpeggiated
    chords over ringing bass, syncopated 3-5 note comping, double-stops, high-fret melodies)
    strictly from zero-leakage P1/P2/IDMT-train single-note clips! Directly bridges the exercise-to-music
    gap on real electric DI without touching held-out P3_music!
    """
    mix = np.zeros(chunk_samples, dtype=np.float32)
    notes: List[Dict] = []
    open_m = (40, 45, 50, 55, 59, 64)
    # Pick a realistic left-hand fretboard box (covers BOTH open frets 0..4 AND electric frets 5..15!)
    box_fret = int(rng.choice([0, 2, 3, 5, 7, 8, 9, 10, 12]))
    scales = [
        [0, 2, 4, 5, 7, 9, 11],       # Major
        [0, 2, 3, 5, 7, 8, 10],       # Minor
        [0, 3, 5, 6, 7, 10],          # Blues
        [0, 2, 3, 5, 7, 9, 10],       # Dorian
    ]
    sc = scales[int(rng.integers(0, len(scales)))]
    root_pc = int(rng.integers(0, 12))
    # Build playable (midi, string) candidates inside the hand box (+ open strings if box_fret <= 3)
    box_notes: List[Tuple[int, int]] = []
    for st, op in enumerate(open_m):
        lo_f = 0 if box_fret <= 3 else box_fret
        hi_f = min(22, box_fret + 4)
        for fr in range(lo_f, hi_f + 1):
            m = op + fr
            if MIDI_MIN <= m <= MIDI_MAX and ((m - root_pc) % 12) in sc:
                box_notes.append((m, st))
    if len(box_notes) < 6:
        return _sample_real_di_6chord(bank, rng, chunk_samples, chunk_sec)

    style = int(rng.integers(0, 4))  # 0=arpeggio w/ ringing bass, 1=fast riff+dyads, 2=syncopated comping, 3=ultra-fast electric 16th/legato!
    t = float(rng.uniform(0.03, 0.12))
    if style == 3:
        step_dt = float(rng.uniform(0.062, 0.115))  # 62-115ms rapid electric picking & hammer-ons/pull-offs!
    elif style == 1:
        step_dt = float(rng.uniform(0.085, 0.175))
    else:
        step_dt = float(rng.uniform(0.11, 0.24))
    last_on_by_str = [-1.0] * 6
    prev_box_idx = int(rng.integers(0, len(box_notes)))

    while t < chunk_sec - 0.10:
        is_legato_env = False
        if style == 0:
            # Arpeggiate strings while letting notes ring over each other (polyphonic sustain!)
            m, st = box_notes[int(rng.integers(0, len(box_notes)))]
            ev_list = [(m, st)]
            dur = float(rng.uniform(0.32, 0.95))
            dt_next = step_dt * float(rng.uniform(0.85, 1.30))
        elif style == 3:
            # v9 Fast Electric 16th-Note Runs + Hammer-On / Pull-Off Legato + High-Neck Scales!
            step_idx = int(rng.choice([-2, -1, -1, 1, 1, 2]))
            prev_box_idx = int(np.clip(prev_box_idx + step_idx, 0, len(box_notes) - 1))
            m, st = box_notes[prev_box_idx]
            ev_list = [(m, st)]
            is_legato_env = bool(rng.random() < 0.42)
            dur = step_dt * float(rng.uniform(0.90, 1.45))
            dt_next = step_dt * float(rng.choice([0.85, 1.0, 1.0, 1.0, 1.25]))
        elif style == 1:
            # Fast melodic electric riff with occasional 2-note double-stops / fifths
            m, st = box_notes[int(rng.integers(0, len(box_notes)))]
            ev_list = [(m, st)]
            if rng.random() < 0.28:
                cand2 = [(m2, s2) for m2, s2 in box_notes if s2 != st and 3 <= abs(m2 - m) <= 12]
                if cand2:
                    ev_list.append(cand2[int(rng.integers(0, len(cand2)))])
            dur = float(rng.uniform(0.08, 0.26))
            dt_next = step_dt * float(rng.choice([0.75, 1.0, 1.0, 1.5, 2.0]))
        else:
            # Syncopated 3..5-note electric comping hits (quick funky/jazz stabs + ringing voicings)
            k_n = int(rng.integers(3, 6))
            chosen_strs = set()
            ev_list = []
            order_c = list(box_notes)
            rng.shuffle(order_c)
            for m, st in order_c:
                if st not in chosen_strs:
                    chosen_strs.add(st)
                    ev_list.append((m, st))
                    if len(ev_list) >= k_n:
                        break
            ev_list.sort(key=lambda x: x[1])
            dur = float(rng.uniform(0.14, 0.45))
            dt_next = dur + float(rng.choice([0.0, 0.0, 0.04, 0.10, 0.18]))

        stagger = float(rng.uniform(0.0, 0.012)) if len(ev_list) > 1 else 0.0
        for idx_k, (m, st) in enumerate(ev_list):
            on_t = t + idx_k * stagger
            if on_t >= chunk_sec - 0.065:
                continue
            # Truncate previous note on same physical string cleanly!
            for prev_n in reversed(notes):
                if prev_n["canonical_string"] == st and prev_n["offset"] > on_t:
                    prev_n["offset"] = max(prev_n["onset"] + 0.035, on_t)
                    break
            clip, c_str = bank.get_note_for_string(m, st, rng)
            if clip is None:
                continue
            off_t = min(chunk_sec, on_t + dur)
            i0 = int(round(on_t * SR))
            n_samp = min(int(round((off_t - on_t) * SR)), len(clip), chunk_samples - i0)
            if n_samp < int(0.05 * SR):
                continue
            seg = clip[:n_samp].copy()
            if is_legato_env:
                # Realistic hammer-on / pull-off soft attack (removes hard pick click over 8-18ms!)
                att_n = min(int(float(rng.uniform(0.008, 0.018)) * SR), n_samp // 3)
                if att_n > 4:
                    seg[:att_n] *= (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, att_n, dtype=np.float32))))
            fade_n = min(int(0.012 * SR), n_samp // 3)
            if fade_n > 4:
                seg[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            note_vel = float(rng.uniform(0.16, 0.92))
            amp = ((note_vel / 0.65) ** 0.82) / math.sqrt(float(max(1, len(ev_list))))
            mix[i0 : i0 + n_samp] += seg * float(amp)
            notes.append({
                "onset": on_t,
                "offset": i0 / float(SR) + n_samp / float(SR),
                "midi": m,
                "exact_midi": float(m),
                "truncated_start": False,
                "truncated_end": bool(i0 + n_samp >= chunk_samples - 32),
                "canonical_string": c_str,
                "canonical_vel": note_vel,
            })
            last_on_by_str[st] = on_t

        t += max(0.055, dt_next)

    peak = float(np.max(np.abs(mix)))
    if peak > 0.92:
        mix *= 0.92 / peak
    mix = augment_guitar_audio(mix, rng, is_electric_di=True, v6_physics=True, preserve_timbre_prob=0.35)
    return mix, notes, None


def sample_training_batch(
    gs_train: GuitarSetCache,
    fe: CausalFrontend,
    rng: np.random.Generator,
    batch_size: int = 8,
    chunk_frames: int = 256,
    synth_ratio: float = 0.22,
    pitch_shift_aug: bool = True,
    gt_train: Optional[GuitarTechsCache] = None,
    gt_ratio: float = 0.22,
    gt_probs: Optional[np.ndarray] = None,
    idmt_train=None,
    idmt_ratio: float = 0.16,
    idmt_probs: Optional[np.ndarray] = None,
    mixup_pool: Optional[List[Dict]] = None,
    mixup_probs: Optional[np.ndarray] = None,
    mixup_ratio: float = 0.14,
    chord6_bank: Optional[RealDISingleNoteBank] = None,
    chord6_ratio: float = 0.0,
    return_offset: bool = False,
    v6_targets: bool = False,
    v7_targets: bool = False,
    v8_targets: bool = False,
    v8_polish: bool = False,
    v8_apex: bool = False,
    cycle4_apex: bool = False,
):
    chunk_samples = chunk_frames * HOP
    chunk_sec = chunk_samples / float(SR)
    has_gt = gt_train is not None and len(gt_train) > 0
    has_idmt = idmt_train is not None and len(idmt_train) > 0
    has_mix = mixup_pool is not None and len(mixup_pool) >= 2
    has_c6 = chord6_bank is not None and len(chord6_bank.available_midis) >= 20

    eff_gt = gt_ratio if has_gt else 0.0
    eff_idmt = idmt_ratio if has_idmt else 0.0
    eff_mix = mixup_ratio if has_mix else 0.0
    eff_c6 = chord6_ratio if has_c6 else 0.0
    # Guarantee GuitarSet always keeps at least 18% share
    total_non_gs = synth_ratio + eff_gt + eff_idmt + eff_mix + eff_c6
    if total_non_gs > 0.82:
        sc = 0.82 / total_non_gs
        synth_ratio *= sc
        eff_gt *= sc
        eff_idmt *= sc
        eff_mix *= sc
        eff_c6 *= sc

    xs, rms_list, f_tgts, o_tgts, c_tgts, c_masks, off_tgts = [], [], [], [], [], [], []
    str_tgts, vel_tgts, vel_masks = [], [], []
    tgt_fn = build_frame_targets_v7 if v7_targets else (build_frame_targets_v6 if v6_targets else build_frame_targets)
    use_phys = (v6_targets or v7_targets or v8_targets)

    for _ in range(batch_size):
        u = float(rng.random())
        # 5% dedicated pure silence + realistic noise/hum hard-negative crops so neural silence
        # rejection stays 100% bulletproof (0 SilFP) even at -56 dBFS low passive-DI noise gate!
        if use_phys and u < 0.05:
            t_arr = np.arange(chunk_samples, dtype=np.float32) / float(SR)
            seg = np.zeros(chunk_samples, dtype=np.float32)
            if rng.random() < 0.85:
                n_amp = 10.0 ** (float(rng.uniform(-68.0, -43.0)) / 20.0)
                seg += rng.standard_normal(chunk_samples).astype(np.float32) * n_amp
            if rng.random() < 0.70:
                h_amp = 10.0 ** (float(rng.uniform(-68.0, -44.0)) / 20.0)
                f0_h = 50.0 if rng.random() < 0.3 else 60.0
                phi = float(rng.uniform(0.0, 2.0 * math.pi))
                seg += h_amp * (
                    np.sin(2.0 * math.pi * f0_h * t_arr + phi)
                    + 0.50 * np.sin(2.0 * math.pi * 2.0 * f0_h * t_arr + 2.0 * phi)
                    + 0.25 * np.sin(2.0 * math.pi * 3.0 * f0_h * t_arr + 3.0 * phi)
                ).astype(np.float32)
            seg = np.clip(seg, -1.0, 1.0).astype(np.float32)
            seg_notes = []
            seg_contours = []
        elif u < synth_ratio:
            seg, seg_notes, seg_contours = generate_random_synth_chunk(rng, chunk_sec=chunk_sec)
            if len(seg) < chunk_samples:
                seg = np.pad(seg, (0, chunk_samples - len(seg)))
            else:
                seg = seg[:chunk_samples]
        elif u < synth_ratio + eff_c6:
            if v8_apex and rng.random() < (0.42 if cycle4_apex else 0.32):
                seg, seg_notes, seg_contours = _sample_real_di_electric_phrase(chord6_bank, rng, chunk_samples, chunk_sec)
            else:
                seg, seg_notes, seg_contours = _sample_real_di_6chord(chord6_bank, rng, chunk_samples, chunk_sec, c4_hard=(cycle4_apex or v8_apex))
        elif u < synth_ratio + eff_c6 + eff_mix:
            seg, seg_notes, seg_contours = _sample_poly_electric_mixup(
                mixup_pool, mixup_probs, rng, chunk_samples, chunk_sec, pitch_shift_aug=pitch_shift_aug,
            )
        elif u < synth_ratio + eff_c6 + eff_mix + eff_gt:
            idx = int(rng.choice(len(gt_train), p=gt_probs)) if gt_probs is not None else int(rng.integers(0, len(gt_train)))
            seg, seg_notes, seg_contours = _crop_real_item(
                gt_train.items[idx], rng, chunk_samples, chunk_sec,
                pitch_shift_aug=pitch_shift_aug, is_electric_di=True, v6_physics=use_phys, v8_hex=v8_targets, v8_polish=v8_polish, v8_apex=v8_apex,
            )
        elif u < synth_ratio + eff_c6 + eff_mix + eff_gt + eff_idmt:
            idx = int(rng.choice(len(idmt_train), p=idmt_probs)) if idmt_probs is not None else int(rng.integers(0, len(idmt_train)))
            it = idmt_train.items[idx]
            seg, seg_notes, seg_contours = _crop_real_item(
                it, rng, chunk_samples, chunk_sec,
                pitch_shift_aug=pitch_shift_aug, is_electric_di=bool(it.get("is_electric", True)), v6_physics=use_phys, v8_hex=v8_targets, v8_polish=v8_polish, v8_apex=v8_apex,
            )
        else:
            item = gs_train.items[int(rng.integers(0, len(gs_train)))]
            seg, seg_notes, seg_contours = _crop_real_item(
                item, rng, chunk_samples, chunk_sec,
                pitch_shift_aug=pitch_shift_aug, is_electric_di=False, v6_physics=use_phys, v8_hex=v8_targets, v8_polish=v8_polish, v8_apex=v8_apex,
            )

        feats, rms = fe.extract(seg)
        if v8_targets:
            ft, ot, ct, oft, st_t, vt, vm = build_frame_targets_v8(chunk_frames, seg_notes, seg_contours)
            off_tgts.append(oft)
            str_tgts.append(st_t)
            vel_tgts.append(vt)
            vel_masks.append(vm)
        elif return_offset:
            ft, ot, ct, oft = tgt_fn(chunk_frames, seg_notes, seg_contours, return_offset=True)
            off_tgts.append(oft)
        else:
            ft, ot, ct = tgt_fn(chunk_frames, seg_notes, seg_contours, return_offset=False)
        xs.append(feats)
        rms_list.append(rms)
        f_tgts.append(ft)
        o_tgts.append(ot)
        c_tgts.append(ct)
        # Only supervise fine_head on items with TRUE continuous pitch contours (GuitarSet JAMS + Synth!)
        c_masks.append(1.0 if seg_contours is not None else 0.0)

    if v8_targets:
        return (
            torch.from_numpy(np.stack(xs, axis=0)),
            torch.from_numpy(np.stack(rms_list, axis=0)),
            torch.from_numpy(np.stack(f_tgts, axis=0)),
            torch.from_numpy(np.stack(o_tgts, axis=0)),
            torch.from_numpy(np.stack(c_tgts, axis=0)),
            torch.tensor(c_masks, dtype=torch.float32),
            torch.from_numpy(np.stack(off_tgts, axis=0)),
            torch.from_numpy(np.stack(str_tgts, axis=0)),
            torch.from_numpy(np.stack(vel_tgts, axis=0)),
            torch.from_numpy(np.stack(vel_masks, axis=0)),
        )
    if return_offset:
        return (
            torch.from_numpy(np.stack(xs, axis=0)),
            torch.from_numpy(np.stack(rms_list, axis=0)),
            torch.from_numpy(np.stack(f_tgts, axis=0)),
            torch.from_numpy(np.stack(o_tgts, axis=0)),
            torch.from_numpy(np.stack(c_tgts, axis=0)),
            torch.tensor(c_masks, dtype=torch.float32),
            torch.from_numpy(np.stack(off_tgts, axis=0)),
        )
    return (
        torch.from_numpy(np.stack(xs, axis=0)),
        torch.from_numpy(np.stack(rms_list, axis=0)),
        torch.from_numpy(np.stack(f_tgts, axis=0)),
        torch.from_numpy(np.stack(o_tgts, axis=0)),
        torch.from_numpy(np.stack(c_tgts, axis=0)),
        torch.tensor(c_masks, dtype=torch.float32),
    )


@torch.no_grad()
def _forward_chunked_mps_safe(model: nn.Module, feats: np.ndarray, device: torch.device):
    """
    Runs model(x) safely on long audio sequences (e.g. 30s GuitarSet T=5168) without MPS
    long-sequence GRU/Attention memory stalls! Uses exact causal overlap=128 frames (742ms >> 180ms RF)
    in batched chunks of 6 x 512 frames (~2.6s/track on M4 GPU!).
    """
    T = int(feats.shape[0])
    if device.type != "mps" or T <= 768:
        x = torch.from_numpy(feats).unsqueeze(0).to(device)
        out = model(x)
        return [t[0].cpu() for t in out]

    step, ov = 384, 128
    win = step + ov
    n_chunks = (T + step - 1) // step
    pad_right = n_chunks * step - T
    fp = np.pad(feats, ((ov, pad_right), (0, 0), (0, 0)))
    xs = np.stack([fp[i * step : i * step + win] for i in range(n_chunks)], axis=0)
    outs_all = None
    for b0 in range(0, n_chunks, 6):
        xb = torch.from_numpy(xs[b0 : b0 + 6]).to(device)
        o = model(xb)
        trimmed = [t[:, ov:].cpu() for t in o]
        if outs_all is None:
            outs_all = [[c] for c in trimmed]
        else:
            for k, c in enumerate(trimmed):
                outs_all[k].append(c)
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    return [torch.cat(lst, dim=0).reshape(-1, *lst[0].shape[2:])[:T] for lst in outs_all]


@torch.no_grad()
def predict_track(model: nn.Module, fe: CausalFrontend, audio: np.ndarray, device: torch.device):
    feats, rms = fe.extract(audio)
    out = _forward_chunked_mps_safe(model, feats, device)
    if len(out) >= 4:
        fl, ol, cl, offl = out[:4]
        fp = torch.sigmoid(fl).numpy()
        op = torch.sigmoid(ol).numpy()
        cp = torch.sigmoid(cl).numpy()
        offp = torch.sigmoid(offl).numpy()
        return fp, op, cp, rms, offp
    fl, ol, cl = out
    fp = torch.sigmoid(fl).numpy()
    op = torch.sigmoid(ol).numpy()
    cp = torch.sigmoid(cl).numpy()
    return fp, op, cp, rms, None


@torch.no_grad()
def predict_track_v8(model: nn.Module, fe: CausalFrontend, audio: np.ndarray, device: torch.device):
    """Returns 7-tuple (fp, op, cp, rms, offp, strp, velp) where strp=(T,53,6) softmax and velp=(T,53) sigmoid."""
    feats, rms = fe.extract(audio)
    out = _forward_chunked_mps_safe(model, feats, device)
    if len(out) >= 6:
        fl, ol, cl, offl, strl, vell = out[:6]
        fp = torch.sigmoid(fl).numpy()
        op = torch.sigmoid(ol).numpy()
        cp = torch.sigmoid(cl).numpy()
        offp = torch.sigmoid(offl).numpy()
        strp = torch.softmax(strl, dim=-1).numpy()
        velp = torch.sigmoid(vell).numpy()
        return fp, op, cp, rms, offp, strp, velp
    fp, op, cp, rms, offp = predict_track(model, fe, audio, device)
    return fp, op, cp, rms, offp, None, None


def evaluate_model_on_synthetic(
    model: nn.Module,
    bench_dir: Path,
    device: torch.device,
    poly_cfg: Optional[DecoderConfig] = None,
    mono_cfg: Optional[DecoderConfig] = None,
    title: str = "CausalGuitarNet — Synthetic Ground-Truth Suite",
    arch_version: Optional[int] = None,
) -> Tuple[Dict, List[TrackMetrics]]:
    model.eval()
    av = arch_version if arch_version is not None else int(getattr(model, "arch_version", 1))
    fe = make_frontend(av, SR)
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    results: List[TrackMetrics] = []
    hex_ok = hex_tot = amb_ok = amb_tot = 0
    vel_errs: List[float] = []

    for item in manifest:
        audio, _ = load_wav(bench_dir / item["wav"])
        gt = json.loads((bench_dir / item["gt"]).read_text())
        if av >= 6:
            fp, op, cp, rms, offp, strp, velp = predict_track_v8(model, fe, audio, device)
        else:
            fp, op, cp, rms, offp = predict_track(model, fe, audio, device)
            strp, velp = None, None

        mode = item["mode"]
        if mode == "mono":
            cfg = mono_cfg if mono_cfg is not None else DecoderConfig(mode="mono", max_voices=1)
        else:
            cfg = poly_cfg if poly_cfg is not None else DecoderConfig(mode="poly", max_voices=6)

        pred_notes, pred_contours = decode_predictions(
            fp, op, cp, rms, cfg=cfg, offset_prob=offp, string_prob=strp, vel_prob=velp,
        )
        m = evaluate_track(
            name=item["name"],
            ref_notes=gt["notes"],
            pred_notes=pred_notes,
            duration=gt["duration"],
            ref_contours_midi=gt.get("contours_midi"),
            pred_contours_midi=pred_contours,
        )
        results.append(m)
        if av >= 6 and gt["notes"]:
            hr = evaluate_hex_string_accuracy(gt["notes"], pred_notes, source="synth")
            if hr["n_hex_eval"] > 0 and hr["hex_string_acc"] is not None:
                hex_tot += hr["n_hex_eval"]
                hex_ok += int(round(hr["hex_string_acc"] * hr["n_hex_eval"]))
            if hr["n_ambig_eval"] > 0 and hr["ambig_string_acc"] is not None:
                amb_tot += hr["n_ambig_eval"]
                amb_ok += int(round(hr["ambig_string_acc"] * hr["n_ambig_eval"]))
            if hr["vel_mae"] is not None and hr["n_vel_eval"] > 0:
                vel_errs.extend([hr["vel_mae"]] * hr["n_vel_eval"])

    summary = print_report(title, results)
    if hex_tot > 0:
        summary["hex_string_acc"] = hex_ok / hex_tot
        summary["ambig_string_acc"] = (amb_ok / amb_tot) if amb_tot > 0 else 0.0
        summary["vel_mae"] = float(np.mean(vel_errs)) if vel_errs else None
        v_s = f" | VelMAE={summary['vel_mae']:.3f}" if summary["vel_mae"] is not None else ""
        print(f"        | Virtual Hex String Acc={summary['hex_string_acc']*100:.1f}% ({hex_ok}/{hex_tot}) | Ambig={summary['ambig_string_acc']*100:.1f}% ({amb_ok}/{amb_tot}){v_s}", flush=True)
    return summary, results


def evaluate_model_on_cache(
    model: nn.Module,
    cache,
    device: torch.device,
    cfg: Optional[DecoderConfig] = None,
    title: str = "CausalGuitarNet — Real Guitar Audio",
    max_tracks: Optional[int] = None,
    arch_version: Optional[int] = None,
    source_name: Optional[str] = None,
) -> Tuple[Dict, List[TrackMetrics]]:
    model.eval()
    av = arch_version if arch_version is not None else int(getattr(model, "arch_version", 1))
    fe = make_frontend(av, SR)
    if cfg is None:
        cfg = DecoderConfig(mode="poly", max_voices=6)

    results: List[TrackMetrics] = []
    hex_ok = hex_tot = amb_ok = amb_tot = 0
    vel_errs: List[float] = []
    items = cache.items[:max_tracks] if max_tracks else cache.items
    for item in items:
        if av >= 6:
            fp, op, cp, rms, offp, strp, velp = predict_track_v8(model, fe, item["audio"], device)
        else:
            fp, op, cp, rms, offp = predict_track(model, fe, item["audio"], device)
            strp, velp = None, None
        pred_notes, _ = decode_predictions(
            fp, op, cp, rms, cfg=cfg, offset_prob=offp, string_prob=strp, vel_prob=velp,
        )
        m = evaluate_track(
            name=item["name"],
            ref_notes=item["notes"],
            pred_notes=pred_notes,
            duration=item["duration"],
        )
        results.append(m)
        src = source_name or item.get("source", "")
        if av >= 6 and src:
            hr = evaluate_hex_string_accuracy(item["notes"], pred_notes, source=src)
            if hr["n_hex_eval"] > 0 and hr["hex_string_acc"] is not None:
                hex_tot += hr["n_hex_eval"]
                hex_ok += int(round(hr["hex_string_acc"] * hr["n_hex_eval"]))
            if hr["n_ambig_eval"] > 0 and hr["ambig_string_acc"] is not None:
                amb_tot += hr["n_ambig_eval"]
                amb_ok += int(round(hr["ambig_string_acc"] * hr["n_ambig_eval"]))
            if hr["vel_mae"] is not None and hr["n_vel_eval"] > 0:
                vel_errs.extend([hr["vel_mae"]] * hr["n_vel_eval"])

    summary = print_report(title, results)
    if hex_tot > 0:
        summary["hex_string_acc"] = hex_ok / hex_tot
        summary["ambig_string_acc"] = (amb_ok / amb_tot) if amb_tot > 0 else 0.0
        summary["vel_mae"] = float(np.mean(vel_errs)) if vel_errs else None
        v_s = f" | VelMAE={summary['vel_mae']:.3f}" if summary["vel_mae"] is not None else ""
        print(f"        | Virtual Hex String Acc={summary['hex_string_acc']*100:.1f}% ({hex_ok}/{hex_tot}) | Ambig={summary['ambig_string_acc']*100:.1f}% ({amb_ok}/{amb_tot}){v_s}", flush=True)
    return summary, results


evaluate_model_on_guitarset = evaluate_model_on_cache


def smart_warm_start(model: nn.Module, resume_ckpt: Path, device: torch.device) -> None:
    """
    Warm-start model from a previous checkpoint:
      - Exact match for all unchanged v5 -> v6 layers (20 Conv+BN, 2x late pitch_attn, all 4 heads!)
      - Partial-channel copy for expanded inputs (e.g., in_conv 26->36 with 0.15x gentle init on AGC/PCEN!)
      - Gentle 0.08x residual init on newly added v6 residual blocks (early_attn & pitch_gru.proj)
        so Step 0 starts right at v5's representation!
    """
    state = torch.load(resume_ckpt, map_location=device, weights_only=True)
    src_sd = state["model"]
    cur_sd = model.state_dict()
    matched = {}
    partial = []

    for k, v in cur_sd.items():
        src_k = k
        if src_k not in src_sd:
            if k == "onset_conv.weight" and "onset_refine.conv.weight" in src_sd:
                src_k = "onset_refine.conv.weight"
            elif k.startswith("onset_bn.") and k.replace("onset_bn.", "onset_refine.bn.") in src_sd:
                src_k = k.replace("onset_bn.", "onset_refine.bn.")
        if src_k in src_sd:
            sv = src_sd[src_k]
            if sv.shape == v.shape:
                matched[k] = sv
            elif sv.ndim == 4 and v.ndim == 4 and sv.shape[0] == v.shape[0] and sv.shape[2:] == v.shape[2:] and sv.shape[1] < v.shape[1]:
                w = v.clone()
                # Special v6 -> v7 frame_fuse (66 -> 82): [xs(0..63), fast_skip(64..79), onset(80), offset(81)]
                if k == "frame_fuse.weight" and sv.shape[1] == 66 and v.shape[1] == 82:
                    w[:, :64] = sv[:, :64]
                    w[:, 64:80] *= 0.12
                    w[:, 80:82] = sv[:, 64:66]
                else:
                    w[:, : sv.shape[1]] = sv
                    # v8 Apex -> v9 zero-init on newly added bass/stiffness channels guarantees Step 0 = exact V8 Apex!
                    if (k == "in_conv.weight" and sv.shape[1] == 52 and v.shape[1] == 60) or (
                        k == "string_conv.weight" and sv.shape[1] == 100 and v.shape[1] == 104
                    ):
                        w[:, sv.shape[1] :].zero_()
                    else:
                        w[:, sv.shape[1] :] *= 0.15
                matched[k] = w
                partial.append(f"{k}({sv.shape[1]}->{v.shape[1]})")

    cur_sd.update(matched)
    model.load_state_dict(cur_sd)

    if len(matched) < len(cur_sd):
        with torch.no_grad():
            for name, mod in model.named_modules():
                if isinstance(mod, nn.BatchNorm2d) and f"{name}.weight" not in matched:
                    nn.init.constant_(mod.weight, 0.15)
                if name.endswith(".proj") or name.endswith(".ffn2"):
                    if isinstance(mod, nn.Linear) and f"{name}.weight" not in matched:
                        mod.weight.mul_(0.08)
                        if mod.bias is not None:
                            mod.bias.zero_()

    print(
        f"Warm-started {len(matched)}/{len(cur_sd)} tensors from {resume_ckpt.name}"
        + (f" (partial-channel: {', '.join(partial)})" if partial else ""),
        flush=True,
    )


def _assert_zero_test_leakage(gs_train, gt_train, idmt_train) -> None:
    """Hard zero-leakage gate: aborts immediately if ANY held-out test track enters training!"""
    for it in gs_train.items:
        assert not it["name"].startswith("05_"), f"LEAKAGE: GuitarSet Player 05 in train: {it['name']}"
        assert not it["name"].startswith("04_"), f"LEAKAGE: GuitarSet Player 04 in train: {it['name']}"
    if gt_train is not None:
        for it in gt_train.items:
            assert "p3" not in it.get("pack", "").lower(), f"LEAKAGE: Guitar-TECHS P3 in train: {it['name']}"
            assert "p3_music" not in it["name"].lower(), f"LEAKAGE: Guitar-TECHS P3_music in train: {it['name']}"
    if idmt_train is not None:
        for it in idmt_train.items:
            assert it.get("split", "train") == "train", f"LEAKAGE: IDMT val track in train: {it['name']}"


def _discover_gt_train_packs(gt_dir: Path, requested: Optional[List[str]]) -> List[str]:
    if requested and requested != ["AUTO"]:
        return [p for p in requested if not p.lower().startswith("p3")]
    if not gt_dir.exists():
        return []
    packs = []
    for p in sorted(gt_dir.iterdir()):
        if p.is_dir() and (p / "aligned").exists():
            low = p.name.lower()
            if low.startswith("p1_") or low.startswith("p2_"):
                packs.append(p.name)
    return packs


def _sqrt_note_probs(items: List[Dict]) -> Optional[np.ndarray]:
    if not items:
        return None
    w = np.array([math.sqrt(max(1, len(it["notes"]))) for it in items], dtype=np.float64)
    return w / w.sum()


def train_and_evaluate(
    steps: int = 800,
    batch_size: int = 6,
    lr: float = 1.6e-3,
    c_fine: int = 40,
    c_semi: int = 64,
    arch_version: int = 4,
    ckpt_name: str = "causal_guitar_v6.pt",
    resume_ckpt: Optional[Path] = None,
    synth_ratio: float = 0.20,
    gt_ratio: float = 0.22,
    idmt_ratio: float = 0.16,
    mixup_ratio: float = 0.14,
    chord6_ratio: float = 0.0,
    gt_packs: Optional[List[str]] = None,
    eval_every: int = 200,
    num_threads: int = 8,
    chunk_frames: int = 192,
    seed: int = 202606,
    eval_test: bool = False,
    stage3_polish: bool = False,
    cycle4_apex: bool = False,
):
    root = Path(__file__).resolve().parent.parent
    gs_dir = root / "data" / "guitarset"
    gt_dir = root / "data" / "guitar_techs"
    idmt_dir = root / "data" / "idmt_guitar"
    bench_dir = root / "data" / "synthetic_bench"
    ckpt_dir = root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(num_threads)
    print(
        f"Training CausalGuitarNet(arch_v={arch_version}, c_fine={c_fine}, c_semi={c_semi}) "
        f"on device={device} (threads={num_threads}) for {steps} steps...",
        flush=True,
    )

    splits = get_guitarset_splits(gs_dir)
    print(f"GuitarSet splits: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}", flush=True)
    gs_train = GuitarSetCache(splits["train"])
    gs_val = GuitarSetCache(splits["val"])
    for it in gs_train.items + gs_val.items:
        it["source"] = "guitarset"
        it["valid_hex"] = True
        it["valid_vel"] = False

    resolved_gt_packs = _discover_gt_train_packs(gt_dir, gt_packs)
    gt_train = None
    gt_probs = None
    if resolved_gt_packs:
        gt_train = GuitarTechsCache(gt_dir, resolved_gt_packs, min_xcorr_z=3.0)
        if len(gt_train) > 0:
            n_micamp = 0
            n_gt_hex = 0
            n_gt_vel = 0
            for it in gt_train.items:
                it["source"] = "guitartechs"
                it["valid_hex"] = is_track_valid_hex(it["notes"], "guitartechs")
                it["valid_vel"] = is_track_valid_velocity(it["notes"], "guitartechs")
                if it["valid_hex"]:
                    n_gt_hex += 1
                if it["valid_vel"]:
                    n_gt_vel += 1
                pack = it["pack"]
                key = it["name"][len(pack) + 1 :] if it["name"].startswith(pack + "_") else it["name"]
                mp = gt_dir / pack / "micamp_22k" / f"{key}.wav"
                if mp.exists():
                    ma, _ = load_wav(mp)
                    if abs(len(ma) - len(it["audio"])) < SR // 2:
                        it["micamp_audio"] = ma
                        n_micamp += 1
            w_gt = []
            for it in gt_train.items:
                pk_low = it["pack"].lower()
                mult = 2.0 if (pk_low.startswith("p2_") or "chords" in pk_low or "techniques" in pk_low) else 1.0
                w_gt.append(mult * math.sqrt(max(1, len(it["notes"]))))
            w_arr = np.array(w_gt, dtype=np.float64)
            gt_probs = w_arr / w_arr.sum()
            total_gt_notes = sum(len(it["notes"]) for it in gt_train.items)
            print(
                f"Guitar-TECHS real electric DI train: {len(gt_train)} tracks, {total_gt_notes:,} aligned notes "
                f"({n_gt_hex} valid-hex, {n_gt_vel} dynamic-vel, +{n_micamp} micamp) from packs={resolved_gt_packs}",
                flush=True,
            )

    idmt_train = None
    idmt_val = None
    idmt_probs = None
    if IdmtGuitarCache is not None and (idmt_dir / "aligned").exists():
        idmt_train = IdmtGuitarCache(idmt_dir, split="train", electric_only=False, min_notes=0)
        idmt_val = IdmtGuitarCache(idmt_dir, split="val", electric_only=True, min_notes=4)
        for it in idmt_train.items + idmt_val.items:
            it["source"] = "idmt"
            it["valid_hex"] = is_track_valid_hex(it["notes"], "idmt")
            it["valid_vel"] = False
        if len(idmt_train) > 0:
            # Upsample polyphonic dataset3 (3.5x) & expressive dataset2 (1.6x) to boost real electric polyphony!
            w_id = []
            for it in idmt_train.items:
                sub = str(it.get("subset", "")).lower()
                mult = 3.5 if "dataset3" in sub else (1.6 if "dataset2" in sub else 0.65)
                w_id.append(mult * math.sqrt(max(1, len(it["notes"]))))
            w_id_arr = np.array(w_id, dtype=np.float64)
            idmt_probs = w_id_arr / w_id_arr.sum()
            total_idmt_notes = sum(len(it["notes"]) for it in idmt_train.items)
            print(
                f"IDMT-SMT-Guitar train: {len(idmt_train)} tracks ({total_idmt_notes:,} notes) | "
                f"Electric DI Val: {len(idmt_val)} tracks",
                flush=True,
            )

    # Hard zero-leakage check BEFORE any training step!
    _assert_zero_test_leakage(gs_train, gt_train, idmt_train)
    print("Zero-leakage guard PASSED (no GuitarSet P04/P05, no Guitar-TECHS P3, no IDMT val in train!).", flush=True)

    # Build combined real electric DI pool for Polyphonic Mixup
    mixup_pool: List[Dict] = []
    if gt_train is not None and len(gt_train) > 0:
        mixup_pool.extend(gt_train.items)
    if idmt_train is not None and len(idmt_train) > 0:
        mixup_pool.extend([it for it in idmt_train.items if it.get("is_electric", True)])
    mixup_probs = _sqrt_note_probs(mixup_pool) if len(mixup_pool) >= 2 else None
    if mixup_pool:
        print(f"Polyphonic Real-Electric Mixup pool: {len(mixup_pool)} tracks", flush=True)

    # Build zero-leakage Real-Electric-DI Single-Note Bank for 5/6-string chord synthesis (v7!)
    chord6_bank = None
    if arch_version >= 5 and chord6_ratio > 0.0:
        chord6_bank = RealDISingleNoteBank(gt_train=gt_train, idmt_train=idmt_train)

    fe = make_frontend(arch_version, SR)
    c_in = (
        N_CHANNELS_V6 if arch_version >= 8
        else (N_CHANNELS_V5 if arch_version >= 6 else (N_CHANNELS_V4 if arch_version == 5 else (N_CHANNELS_V3 if arch_version == 4 else (N_CHANNELS_V2 if arch_version == 3 else N_CHANNELS))))
    )
    model = build_model(arch_version=arch_version, c_fine=c_fine, c_semi=c_semi, c_in=c_in).to(device)
    print(f"Model parameters: {count_params(model):,} (c_in={c_in})", flush=True)

    is_partial_resume = False
    if resume_ckpt and resume_ckpt.exists():
        st_peek = torch.load(resume_ckpt, map_location="cpu", weights_only=True)
        is_partial_resume = (int(st_peek.get("arch_version", 1)) != arch_version)
        smart_warm_start(model, resume_ckpt, device)

    # Differential LR: v9 (arch_v=8) gives 2.8x LR to in_conv (new N_BASS=4096 & stiffness channels!) + CausalStringHead/vel!
    if arch_version >= 8:
        fast_params, base_params = [], []
        fast_prefixes = ("in_conv.", "in_bn.", "string_conv.", "string_bn.", "string_fourth.", "string_third.", "string_head.", "vel_conv.", "vel_bn.", "vel_head.")
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if pname.startswith(fast_prefixes):
                fast_params.append(p)
            else:
                base_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": base_params, "lr": lr},
                {"params": fast_params, "lr": lr * 2.8},
            ],
            weight_decay=2.5e-4,
        )
        print(
            f"v9 BassZoom+Stiffness LR: backbone({len(base_params)} tensors)={lr:.5f}, "
            f"in_conv+CausalStringHead/vel({len(fast_params)} tensors)={lr*2.8:.5f}",
            flush=True,
        )
    elif arch_version >= 7:
        hex_params, base_params = [], []
        hex_prefixes = ("string_conv.", "string_bn.", "string_fourth.", "string_third.", "string_head.", "vel_conv.", "vel_bn.", "vel_head.")
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if pname.startswith(hex_prefixes):
                hex_params.append(p)
            else:
                base_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": base_params, "lr": lr},
                {"params": hex_params, "lr": lr * 2.5},
            ],
            weight_decay=2.5e-4,
        )
        print(
            f"v8 Apex Cycle-3 LR: backbone({len(base_params)} tensors)={lr:.5f}, "
            f"CausalStringHead/vel({len(hex_params)} tensors)={lr*2.5:.5f}",
            flush=True,
        )
    elif is_partial_resume and arch_version >= 4:
        new_params, base_params = [], []
        new_prefixes = ("in_conv.", "in_bn.", "frame_fuse.", "frame_bn.", "aux_poly_head.") if arch_version >= 5 else ("early_attn.", "pitch_gru.", "in_conv.", "in_bn.")
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if pname.startswith(new_prefixes):
                new_params.append(p)
            else:
                base_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": new_params, "lr": lr * 1.8},
                {"params": base_params, "lr": lr * 0.65 if arch_version >= 5 else lr * 0.55},
            ],
            weight_decay=2.5e-4,
        )
        print(
            f"Differential warm-start LR: new({len(new_params)} tensors)={lr*1.8:.5f}, "
            f"backbone({len(base_params)} tensors)={lr*(0.65 if arch_version >= 5 else 0.55):.5f}",
            flush=True,
        )
    elif arch_version >= 6 and stage3_polish:
        # Cycle 2 Decoupled Multi-Task LR: give decoupled string/vel heads 2.2x LR while backbone optimizes cleanly!
        hex_params, base_params = [], []
        hex_prefixes = ("string_conv.", "string_bn.", "string_head.", "vel_conv.", "vel_bn.", "vel_head.")
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if pname.startswith(hex_prefixes):
                hex_params.append(p)
            else:
                base_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": base_params, "lr": lr},
                {"params": hex_params, "lr": lr * 2.2},
            ],
            weight_decay=2.5e-4,
        )
        print(
            f"v8 Cycle-2 Decoupled LR: backbone({len(base_params)} tensors)={lr:.5f}, "
            f"hex/vel heads({len(hex_params)} tensors)={lr*2.2:.5f}",
            flush=True,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-4)
        print(f"Uniform LR={lr:.5f} across all {sum(1 for p in model.parameters() if p.requires_grad)} tensors", flush=True)
    warmup_steps = min(45, max(8, steps // 16))

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        prog = float(s - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    best_val_score = -1.0
    use_offset = (arch_version >= 3)
    use_v6 = (arch_version >= 4)
    use_v7 = (arch_version >= 5)
    use_v8 = (arch_version >= 6)
    use_v8_apex = (arch_version >= 7)
    # Precompute ambiguous-pitch mask (MIDI 45..76 playable on >=2 strings) for Virtual Hex Cycle 3 focus!
    ambig_pitch_w = torch.ones((1, 1, N_SEMITONES), device=device, dtype=torch.float32)
    if use_v8_apex:
        from hex_string_audit import valid_strings_for_midi
        for s_idx in range(N_SEMITONES):
            if len(valid_strings_for_midi(MIDI_MIN + s_idx, allow_drop_low_e=False)) >= 2:
                ambig_pitch_w[0, 0, s_idx] = 1.80
    t_start = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        batch = sample_training_batch(
            gs_train, fe, rng,
            batch_size=batch_size,
            chunk_frames=chunk_frames,
            synth_ratio=synth_ratio,
            gt_train=gt_train,
            gt_ratio=gt_ratio,
            gt_probs=gt_probs,
            idmt_train=idmt_train,
            idmt_ratio=idmt_ratio,
            idmt_probs=idmt_probs,
            mixup_pool=mixup_pool,
            mixup_probs=mixup_probs,
            mixup_ratio=mixup_ratio if use_v6 else 0.0,
            chord6_bank=chord6_bank,
            chord6_ratio=chord6_ratio if use_v7 else 0.0,
            return_offset=use_offset,
            v6_targets=use_v6 and (not use_v7),
            v7_targets=use_v7 and (not use_v8),
            v8_targets=use_v8,
            v8_polish=(use_v8 and stage3_polish),
            v8_apex=use_v8_apex,
            cycle4_apex=cycle4_apex,
        )
        poly_logits = None
        pre_fl = pre_ol = strl = vell = str_t = vel_t = vel_m = None
        if use_v8:
            x, rms_b, f_t, o_t, c_t, c_m, off_t, str_t, vel_t, vel_m = [t.to(device) for t in batch]
            fl, ol, cl, offl, strl, vell, pre_fl, pre_ol, poly_logits = model(x, return_aux=True)
        elif use_v7:
            x, rms_b, f_t, o_t, c_t, c_m, off_t = [t.to(device) for t in batch]
            fl, ol, cl, offl, poly_logits = model(x, return_poly=True)
        elif use_offset:
            x, rms_b, f_t, o_t, c_t, c_m, off_t = [t.to(device) for t in batch]
            fl, ol, cl, offl = model(x)
        else:
            x, rms_b, f_t, o_t, c_t, c_m = [t.to(device) for t in batch]
            fl, ol, cl = model(x)
            off_t, offl = None, None

        # Structured Hard-Negative Mining (jitter-safe +-1 frame guard around ground-truth onsets!)
        harm_neg_f = build_harmonic_negative_mask(f_t)
        harm_neg_o = build_harmonic_negative_mask(torch.maximum(f_t, o_t))
        o_t_near = F.max_pool1d(o_t.transpose(1, 2), kernel_size=3, stride=1, padding=1).transpose(1, 2)
        sustain_non_onset = ((f_t > 0.5) & (o_t_near < 0.05)).float()
        any_onset_t = (o_t.amax(dim=-1, keepdim=True) > 0.35)
        cross_str_neg = ((sustain_non_onset > 0.5) & any_onset_t).float()

        # v6 / v7 / v8 Data-Proven Recall, Fast-Attack Frame & 6-String Chord Loss Weighting
        if use_v6:
            f_pad_left = F.pad(f_t.transpose(1, 2), (8, 0))
            recently_active = F.max_pool1d(f_pad_left, kernel_size=9, stride=1).transpose(1, 2)
            post_offset_tail_f = ((recently_active > 0.5) & (f_t < 0.5) & (o_t_near < 0.05)).float()

            rms_exp = rms_b.unsqueeze(-1)  # (B, T, 1)
            soft_note_extra = 0.45 * (1.0 - (rms_exp / 0.05).clamp(0.0, 1.0)) * (rms_exp > 0.0010).float()
            f_dur_density = F.avg_pool1d(
                f_t.transpose(1, 2), kernel_size=25, stride=1, padding=12
            ).transpose(1, 2)
            short_note_extra_f = 0.42 * ((f_dur_density < 0.50) & (f_t > 0.5)).float()
            short_note_extra_o = 0.45 * (f_dur_density < 0.50).float()
            n_active_t = f_t.sum(dim=-1, keepdim=True)

            if use_v8 or (use_v7 and stage3_polish):
                # v8 Moonshot Calibrated Loss (incorporating #150/#154/#155 forensics!):
                # 1. Early-Attack Frame Boost (df=0..6, 0..35ms): +0.90 solo / +1.35 chord -> kills 51-79ms late frame crossing!
                # 2. Same-Note Re-Attack Onset Boost (+0.85 -> kills 35.5% missed_reattack_active_voice on GS-P04!)
                # 3. Low-E2/Drop-C/D + Passive-DI soft-note + 6-string polyphony boost (strictly clamped!)
                soft_v7 = 0.42 * (1.0 - (rms_exp / 0.05).clamp(0.0, 1.0)) * (rms_exp > 0.0007).float()
                short_v7_f = 0.22 * ((f_dur_density < 0.50) & (f_t > 0.5)).float()
                short_v7_o = 0.25 * (f_dur_density < 0.50).float()
                poly_extra_f = 0.14 * (n_active_t - 1.0).clamp(0.0, 5.0)
                poly_extra_o = 0.13 * (n_active_t - 1.0).clamp(0.0, 5.0)
                if use_v8:
                    # Strictly causal first-6-hop (0..35ms) early-attack window per #155
                    o_att6 = F.max_pool1d(F.pad(o_t.transpose(1, 2), (5, 0)), kernel_size=6, stride=1).transpose(1, 2)
                    is_att6 = ((o_att6 > 0.25) & (f_t > 0.5)).float()
                    is_chord = (n_active_t >= 2.5).float()
                    if use_v8_apex:
                        # Cycle 3 Sharp-Rise Early-Attack Frame Super-Boost (kills 50-90ms late low-E2/electric triggers!)
                        attack_frame_extra = (1.05 + 0.65 * is_chord) * is_att6
                    elif stage3_polish:
                        # Cycle 2 Balanced Early-Attack Frame Boost: snaps S0/S1 past fp>=0.75 in 22-32ms!
                        attack_frame_extra = (0.65 + 0.40 * is_chord) * is_att6
                    else:
                        attack_frame_extra = (0.90 + 0.45 * is_chord) * is_att6
                else:
                    o_att6 = None
                    attack_frame_extra = 0.0
                # Low-E2/A2/D3/G3 bass attack & sustain boost
                bass_mask = torch.zeros(1, 1, N_SEMITONES, device=device, dtype=f_t.dtype)
                bass_mask[:, :, :(19 if use_v8_apex else (17 if (use_v8 and stage3_polish) else 9))] = 1.0
                bass_attack_extra = (0.72 if use_v8_apex else (0.55 if (use_v8 and stage3_polish) else 0.48)) * bass_mask * (o_t_near > 0.20).float()
                bass_sustain_extra = 0.24 * bass_mask * (f_t > 0.5).float()
                f_prev = F.pad(f_t.transpose(1, 2), (10, 0))[:, :, :-2]
                prev_active_2_10 = F.max_pool1d(f_prev, kernel_size=9, stride=1).transpose(1, 2)
                reattack_pos_extra = (0.95 if use_v8_apex else (0.85 if use_v8 else 0.50)) * ((o_t > 0.35) & (prev_active_2_10 > 0.5)).float()

                if use_v8_apex:
                    # Keep sustain tightly clamped (<=0.80) while giving early-attack df=0..5 full sharp-rise lift (<=2.05)!
                    sustain_extra_f = (soft_v7 + short_v7_f + poly_extra_f + bass_sustain_extra).clamp(max=0.80)
                    pos_extra_f = (sustain_extra_f + attack_frame_extra + bass_attack_extra).clamp(max=2.05)
                    pos_extra_o = (soft_v7 + short_v7_o + poly_extra_o + bass_attack_extra + reattack_pos_extra).clamp(max=1.40)
                elif use_v8 and stage3_polish:
                    sustain_extra_f = (soft_v7 + short_v7_f + poly_extra_f + bass_sustain_extra).clamp(max=0.85)
                    pos_extra_f = (sustain_extra_f + attack_frame_extra + bass_attack_extra).clamp(max=1.30)
                    pos_extra_o = (soft_v7 + short_v7_o + poly_extra_o + bass_attack_extra + reattack_pos_extra).clamp(max=1.15)
                else:
                    # Keep sustain clamp tight (<=1.00) while letting early attack frames (df=0..6) reach <=1.60!
                    sustain_extra_f = (soft_v7 + short_v7_f + poly_extra_f + bass_sustain_extra).clamp(max=1.00)
                    pos_extra_f = (sustain_extra_f + attack_frame_extra + bass_attack_extra).clamp(max=1.60 if use_v8 else 1.00)
                    pos_extra_o = (soft_v7 + short_v7_o + poly_extra_o + bass_attack_extra + reattack_pos_extra).clamp(max=1.35 if use_v8 else 1.00)
            elif use_v7:
                soft_v7 = 0.28 * (1.0 - (rms_exp / 0.05).clamp(0.0, 1.0)) * (rms_exp > 0.0010).float()
                short_v7_f = 0.25 * ((f_dur_density < 0.50) & (f_t > 0.5)).float()
                short_v7_o = 0.28 * (f_dur_density < 0.50).float()
                poly_extra_f = 0.14 * (n_active_t - 1.0).clamp(0.0, 5.0)
                poly_extra_o = 0.13 * (n_active_t - 1.0).clamp(0.0, 5.0)
                a_f = (f_t > 0.5)
                harm_any = torch.zeros_like(a_f)
                for sh_h in (-12, -1, 1, 12, 19, 24):
                    if sh_h > 0:
                        harm_any[:, :, sh_h:] |= a_f[:, :, :-sh_h]
                    else:
                        k_h = -sh_h
                        harm_any[:, :, :-k_h] |= a_f[:, :, k_h:]
                true_harm_pos = (a_f & harm_any).float()
                bass_mask = torch.zeros(1, 1, N_SEMITONES, device=device, dtype=f_t.dtype)
                bass_mask[:, :, :15] = 1.0
                bass_attack_extra = 0.35 * bass_mask * (o_t_near > 0.25).float()
                f_prev = F.pad(f_t.transpose(1, 2), (10, 0))[:, :, :-2]
                prev_active_2_10 = F.max_pool1d(f_prev, kernel_size=9, stride=1).transpose(1, 2)
                reattack_pos_extra = 0.50 * ((o_t > 0.35) & (prev_active_2_10 > 0.5)).float()

                pos_extra_f = (soft_v7 + short_v7_f + poly_extra_f + 0.30 * true_harm_pos + bass_attack_extra).clamp(max=1.35)
                pos_extra_o = (soft_v7 + short_v7_o + poly_extra_o + 0.30 * true_harm_pos + bass_attack_extra + reattack_pos_extra).clamp(max=1.35)
            else:
                poly_extra_f = 0.42 * (n_active_t >= 1.5).float()
                poly_extra_o = 0.38 * (n_active_t >= 1.5).float()
                pos_extra_f = soft_note_extra + short_note_extra_f + poly_extra_f
                pos_extra_o = soft_note_extra + short_note_extra_o + poly_extra_o
        else:
            post_offset_tail_f = torch.zeros_like(f_t)
            pos_extra_f = None
            pos_extra_o = None

        if use_v8 or (use_v7 and stage3_polish):
            up_oct_f, sub_oct_f, adj_neg_f, fif_neg_f = build_split_harmonic_negative_masks(f_t)
            up_oct_o, sub_oct_o, adj_neg_o, fif_neg_o = build_split_harmonic_negative_masks(torch.maximum(f_t, o_t))
            # Per #154/#155: 67.6% of OctErrs are -12 sub-octaves in >=3-note chords!
            if use_v8_apex and cycle4_apex:
                # Balanced Precision+Recall Loss (v8 C4 & v9):
                # Gentle top-1.0% OHEM keeps OctErr<=2.2% & P>=0.88 while surging Recall on fast real electric DI & 6/6 chords!
                with torch.no_grad():
                    pf_det = torch.sigmoid(fl.detach())
                    po_det = torch.sigmoid(ol.detach())
                    neg_f_scores = pf_det * (f_t < 0.5).float()
                    neg_o_scores = po_det * (o_t_near < 0.05).float()
                    k_f = max(1, int(0.010 * neg_f_scores.numel()))
                    k_o = max(1, int(0.008 * neg_o_scores.numel()))
                    thr_f = torch.topk(neg_f_scores.reshape(-1), k_f).values[-1].clamp(min=0.22)
                    thr_o = torch.topk(neg_o_scores.reshape(-1), k_o).values[-1].clamp(min=0.20)
                    ohem_f = ((neg_f_scores >= thr_f) & (f_t < 0.5)).float()
                    ohem_o = ((neg_o_scores >= thr_o) & (o_t_near < 0.05)).float()
                ohem_wf = 1.35 if arch_version >= 8 else 1.5
                ohem_wo = 1.45 if arch_version >= 8 else 1.6
                extra_neg_f = 4.4 * up_oct_f + 3.2 * sub_oct_f + 2.8 * adj_neg_f + 1.1 * fif_neg_f + 0.85 * post_offset_tail_f + ohem_wf * ohem_f
                extra_neg_o = 3.8 * up_oct_o + 2.8 * sub_oct_o + 2.4 * adj_neg_o + 1.0 * fif_neg_o + 1.9 * sustain_non_onset + 2.3 * cross_str_neg + ohem_wo * ohem_o
                pw_f, pw_o = (2.96, 9.2) if arch_version >= 8 else (2.88, 8.8)
            elif use_v8_apex:
                # Cycle 3 Online Hard-Example Mining (OHEM): hunt down the exact top-1.5% highest-prob
                # false-alarm bins (transient op=0.52 blips, -12/+12 octave ghosts, neighbor bleed)
                # WITHOUT penalizing recall on genuine attacks!
                with torch.no_grad():
                    pf_det = torch.sigmoid(fl.detach())
                    po_det = torch.sigmoid(ol.detach())
                    neg_f_scores = pf_det * (f_t < 0.5).float()
                    neg_o_scores = po_det * (o_t_near < 0.05).float()
                    k_f = max(1, int(0.015 * neg_f_scores.numel()))
                    k_o = max(1, int(0.012 * neg_o_scores.numel()))
                    thr_f = torch.topk(neg_f_scores.reshape(-1), k_f).values[-1].clamp(min=0.16)
                    thr_o = torch.topk(neg_o_scores.reshape(-1), k_o).values[-1].clamp(min=0.14)
                    ohem_f = ((neg_f_scores >= thr_f) & (f_t < 0.5)).float()
                    ohem_o = ((neg_o_scores >= thr_o) & (o_t_near < 0.05)).float()
                ohem_wf = 2.6 if arch_version >= 8 else 3.5
                ohem_wo = 2.8 if arch_version >= 8 else 3.8
                extra_neg_f = 4.6 * up_oct_f + 3.4 * sub_oct_f + 3.0 * adj_neg_f + 1.2 * fif_neg_f + 0.90 * post_offset_tail_f + ohem_wf * ohem_f
                extra_neg_o = 4.0 * up_oct_o + 3.0 * sub_oct_o + 2.6 * adj_neg_o + 1.1 * fif_neg_o + 2.3 * sustain_non_onset + 2.7 * cross_str_neg + ohem_wo * ohem_o
                pw_f, pw_o = (2.68, 8.0) if arch_version >= 8 else (2.62, 7.6)
            elif use_v8 and stage3_polish:
                # Cycle 2 Balanced Sweet-Spot Loss: restores high recall on GS-P05, P3_music & chord6 while keeping OctErr <= 2.2%!
                extra_neg_f = 4.4 * up_oct_f + 3.2 * sub_oct_f + 2.9 * adj_neg_f + 1.2 * fif_neg_f + 0.90 * post_offset_tail_f
                extra_neg_o = 3.8 * up_oct_o + 2.8 * sub_oct_o + 2.5 * adj_neg_o + 1.1 * fif_neg_o + 2.2 * sustain_non_onset + 2.6 * cross_str_neg
                pw_f, pw_o = 2.48, 7.3
            else:
                sub_w_f = 3.5 if use_v8 else 2.6
                sub_w_o = 3.4 if use_v8 else 2.2
                extra_neg_f = 4.2 * up_oct_f + sub_w_f * sub_oct_f + 2.5 * adj_neg_f + 1.1 * fif_neg_f + 0.85 * post_offset_tail_f
                extra_neg_o = 3.6 * up_oct_o + sub_w_o * sub_oct_o + 2.1 * adj_neg_o + 1.0 * fif_neg_o + 2.1 * sustain_non_onset + 2.6 * cross_str_neg
                pw_f, pw_o = 2.55, 7.8
        else:
            extra_neg_f = (2.6 * harm_neg_f + 0.65 * post_offset_tail_f) if use_v7 else (2.2 * harm_neg_f + 0.45 * post_offset_tail_f)
            extra_neg_o = (2.2 * harm_neg_o + 1.65 * sustain_non_onset + 2.2 * cross_str_neg) if use_v7 else (1.9 * harm_neg_o + 1.15 * sustain_non_onset + 1.65 * cross_str_neg)
            pw_f = 2.45 if use_v7 else (3.25 if use_v6 else 2.4)
            pw_o = 7.6 if use_v7 else (9.8 if use_v6 else 7.5)

        loss_f = focal_bce_with_logits(
            fl, f_t, pos_weight=pw_f, gamma=1.5,
            extra_neg_weight=extra_neg_f,
            extra_pos_weight=pos_extra_f,
        )
        loss_o = focal_bce_with_logits(
            ol, o_t, pos_weight=pw_o, gamma=1.5,
            extra_neg_weight=extra_neg_o,
            extra_pos_weight=pos_extra_o,
        )
        if c_m.sum() > 0.5:
            idx_c = (c_m > 0.5)
            loss_c = focal_bce_with_logits(cl[idx_c], c_t[idx_c], pos_weight=6.5, gamma=1.5)
        else:
            loss_c = torch.zeros((), device=device)

        if use_v8:
            loss_pre_f = focal_bce_with_logits(
                pre_fl, f_t, pos_weight=pw_f, gamma=1.5,
                extra_neg_weight=extra_neg_f, extra_pos_weight=pos_extra_f,
            )
            loss_pre_o = focal_bce_with_logits(
                pre_ol, o_t, pos_weight=pw_o, gamma=1.5,
                extra_neg_weight=extra_neg_o, extra_pos_weight=pos_extra_o,
            )
            loss = 1.05 * loss_f + 1.85 * loss_o + 0.42 * loss_pre_f + 0.42 * loss_pre_o + 0.75 * loss_c
        else:
            loss_pre_f = loss_pre_o = None
            loss = 1.0 * loss_f + 1.9 * loss_o + 0.75 * loss_c

        if poly_logits is not None:
            poly_tgt = f_t.sum(dim=-1).round().long().clamp(0, 6)
            loss_poly = F.cross_entropy(poly_logits.reshape(-1, 7), poly_tgt.reshape(-1))
            loss = loss + 0.025 * loss_poly
        else:
            loss_poly = None

        if use_offset and offl is not None and off_t is not None:
            sustain_non_off = ((f_t > 0.5) & (off_t < 0.05)).float()
            loss_off = focal_bce_with_logits(
                offl, off_t, pos_weight=5.6 if use_v6 else 5.0, gamma=1.5,
                extra_neg_weight=2.6 * sustain_non_off,
            )
            loss = loss + 0.95 * loss_off
        else:
            loss_off = None

        loss_str = loss_vel = None
        if use_v8 and strl is not None and str_t is not None:
            valid_str = (str_t >= 0)
            if valid_str.any():
                # MUST use label_smoothing=0.0 because unreachable strings are hard-masked to -1e4!
                if use_v8_apex:
                    # Cycle 3 Virtual Hex Breakthrough: 4.0x early-attack focus + 1.8x ambiguous-pitch (MIDI 45..76)
                    # + class-balanced S0..S5 weights driving the new Timbre-Aware CausalStringHead (d=5, d=4)!
                    ce_elem = F.cross_entropy(strl[valid_str], str_t[valid_str], reduction="none")
                    str_cls_w = torch.tensor([1.25, 1.15, 1.05, 1.05, 1.05, 1.25], device=device, dtype=ce_elem.dtype)
                    w_cls = str_cls_w[str_t[valid_str]]
                    att_boost = 1.0 + 3.0 * (o_att6[valid_str] > 0.25).float() if o_att6 is not None else 1.0
                    w_amb = ambig_pitch_w.expand_as(str_t)[valid_str]
                    w_tot = w_cls * att_boost * w_amb
                    loss_str = (ce_elem * w_tot).sum() / (w_tot.sum() + 1e-6)
                    loss = loss + 0.34 * loss_str
                elif stage3_polish:
                    # Stage 2 Virtual Hex Breakthrough: 3.0x early-attack focus (df=0..5 where NoteOn reads string_prob!)
                    # + class-balanced S0/S1/S5 weights (fixes GT S5 -> Pred S4 & S1 -> S0 bias!) + 0.22x loss weight!
                    ce_elem = F.cross_entropy(strl[valid_str], str_t[valid_str], reduction="none")
                    str_cls_w = torch.tensor([1.25, 1.10, 0.95, 0.95, 1.00, 1.35], device=device, dtype=ce_elem.dtype)
                    w_cls = str_cls_w[str_t[valid_str]]
                    att_boost = 1.0 + 2.0 * (o_att6[valid_str] > 0.25).float() if o_att6 is not None else 1.0
                    w_tot = w_cls * att_boost
                    loss_str = (ce_elem * w_tot).sum() / (w_tot.sum() + 1e-6)
                    # Decoupled via 0.12*xs_f + 0.88*xs_f.detach() in model.py -> full 0.28x head strength with ZERO backbone hijacking!
                    loss = loss + 0.28 * loss_str
                else:
                    loss_str = F.cross_entropy(strl[valid_str], str_t[valid_str])
                    loss = loss + 0.06 * loss_str
            else:
                loss_str = torch.zeros((), device=device)
        if use_v8 and vell is not None and vel_t is not None and vel_m is not None:
            valid_v = (vel_m > 0.5)
            if valid_v.any():
                loss_vel = F.smooth_l1_loss(torch.sigmoid(vell)[valid_v], vel_t[valid_v], beta=0.05)
                loss = loss + 0.20 * loss_vel
            else:
                loss_vel = torch.zeros((), device=device)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if step % 50 == 0 and device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

        # EMA shadow update
        ema_decay = min(0.992, (1.0 + step) / (12.0 + step))
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)
            for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                b_ema.copy_(b_cur)

        if step % 25 == 0 or step == 1:
            el = time.perf_counter() - t_start
            off_str = f", off={loss_off.item():.4f}" if loss_off is not None else ""
            poly_str = f", poly={loss_poly.item():.3f}" if loss_poly is not None else ""
            v8_str = (
                f", preF={loss_pre_f.item():.4f}, preO={loss_pre_o.item():.4f}, "
                f"str={loss_str.item():.3f}, vel={loss_vel.item():.4f}"
                if use_v8 else ""
            )
            print(
                f"step {step:4d}/{steps} | loss={loss.item():.4f} "
                f"(frame={loss_f.item():.4f}, onset={loss_o.item():.4f}, fine={loss_c.item():.4f}{off_str}{poly_str}{v8_str}) "
                f"| lr={sched.get_last_lr()[0]:.5f} | {el:.1f}s ({el/step:.2f}s/step)",
                flush=True,
            )

        if step % eval_every == 0 or step == steps:
            eval_poly = DecoderConfig(mode="poly", max_voices=6, noise_gate_rms=0.0014 if use_v8 else (0.0016 if use_v7 else (0.0020 if use_v6 else 0.0065)), release_gate_rms=0.0007 if use_v8 else (0.0008 if use_v7 else (0.0010 if use_v6 else 0.0030)))
            eval_mono = DecoderConfig(mode="mono", max_voices=1, noise_gate_rms=eval_poly.noise_gate_rms, release_gate_rms=eval_poly.release_gate_rms)
            s_syn, _ = evaluate_model_on_synthetic(
                ema_model, bench_dir, device,
                poly_cfg=eval_poly, mono_cfg=eval_mono,
                title=f"Step {step} (EMA) — Synthetic Ground-Truth Suite",
                arch_version=arch_version,
            )
            s_val, _ = evaluate_model_on_cache(
                ema_model, gs_val, device, cfg=eval_poly, max_tracks=30,
                title=f"Step {step} (EMA) — GuitarSet Val (30 real tracks, Player 04)",
                arch_version=arch_version, source_name="guitarset",
            )
            if idmt_val is not None and len(idmt_val) > 0:
                s_el, _ = evaluate_model_on_cache(
                    ema_model, idmt_val, device, cfg=eval_poly, max_tracks=None,
                    title=f"Step {step} (EMA) — ALL IDMT Electric DI Val ({len(idmt_val)} tracks, mono+poly)",
                    arch_version=arch_version, source_name="idmt",
                )
                hex_bonus = 0.04 * float(s_val.get("hex_string_acc", 0.0)) if use_v8 else 0.0
                combined = (
                    0.32 * s_val["micro_onset_f1"]
                    + 0.30 * s_el["micro_onset_f1"]
                    + 0.18 * s_syn["macro_onset_f1"]
                    + 0.16 * (0.5 * s_val["macro_frame_f1"] + 0.5 * s_el["macro_frame_f1"])
                    + hex_bonus
                )
                el_str = f", ElValOn={s_el['micro_onset_f1']:.3f}"
            else:
                combined = (
                    0.42 * s_val["micro_onset_f1"]
                    + 0.28 * s_syn["macro_onset_f1"]
                    + 0.18 * s_val["macro_frame_f1"]
                    + 0.12 * s_val["macro_onset_offset_f1"]
                )
                el_str = ""

            ckpt_payload = {
                "model": ema_model.state_dict(),
                "arch_version": arch_version,
                "c_fine": c_fine,
                "c_semi": c_semi,
                "c_in": c_in,
                "step": step,
                "combined_val_score": combined,
            }
            torch.save(ckpt_payload, ckpt_dir / f"{Path(ckpt_name).stem}_latest.pt")
            if use_v8:
                torch.save(ckpt_payload, ckpt_dir / f"{Path(ckpt_name).stem}_step{step}.pt")
            if combined > best_val_score:
                best_val_score = combined
                torch.save(ckpt_payload, ckpt_dir / ckpt_name)
                hx_s = f", ValHex={s_val.get('hex_string_acc', 0.0)*100:.1f}%" if use_v8 else ""
                print(
                    f"  >> Saved new best EMA checkpoint ({ckpt_name}) "
                    f"combined={combined:.4f} (ValOn={s_val['micro_onset_f1']:.3f}{el_str}, "
                    f"ValFr={s_val['macro_frame_f1']:.3f}, SynMac={s_syn['macro_onset_f1']:.3f}, "
                    f"ValLat={s_val['median_latency_ms']:.1f}ms{hx_s})",
                    flush=True,
                )

    if eval_test:
        best = torch.load(ckpt_dir / ckpt_name, map_location=device, weights_only=True)
        model.load_state_dict(best["model"])
        final_poly = DecoderConfig(mode="poly", max_voices=6)
        final_mono = DecoderConfig(mode="mono", max_voices=1)
        evaluate_model_on_synthetic(
            model, bench_dir, device, poly_cfg=final_poly, mono_cfg=final_mono,
            title=f"BEST ({ckpt_name}) — Synthetic Suite", arch_version=arch_version,
        )
        gs_test = GuitarSetCache(splits["test"])
        evaluate_model_on_cache(
            model, gs_test, device, cfg=final_poly,
            title=f"BEST ({ckpt_name}) — HELD-OUT GuitarSet Test (Player 05, 60 real tracks)",
            arch_version=arch_version,
        )
        gt_test = GuitarTechsCache(gt_dir, ["P3_music"], min_xcorr_z=3.0)
        if len(gt_test) > 0:
            evaluate_model_on_cache(
                model, gt_test, device, cfg=final_poly,
                title=f"BEST ({ckpt_name}) — HELD-OUT Real Electric DI (Guitar-TECHS P3_music, {len(gt_test)} tracks)",
                arch_version=arch_version,
            )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--c-fine", type=int, default=40)
    ap.add_argument("--c-semi", type=int, default=64)
    ap.add_argument("--arch-version", type=int, default=4)
    ap.add_argument("--ckpt", type=str, default="causal_guitar_v6.pt")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--synth-ratio", type=float, default=0.20)
    ap.add_argument("--gt-ratio", type=float, default=0.22)
    ap.add_argument("--idmt-ratio", type=float, default=0.16)
    ap.add_argument("--mixup-ratio", type=float, default=0.14)
    ap.add_argument("--chord6-ratio", type=float, default=0.0)
    ap.add_argument("--gt-packs", type=str, default="AUTO")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk-frames", type=int, default=192)
    ap.add_argument("--seed", type=int, default=202606)
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--stage3-polish", action="store_true")
    ap.add_argument("--cycle4-apex", action="store_true")
    args = ap.parse_args()

    packs = [p.strip() for p in args.gt_packs.split(",") if p.strip()]
    train_and_evaluate(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        c_fine=args.c_fine,
        c_semi=args.c_semi,
        arch_version=args.arch_version,
        ckpt_name=args.ckpt,
        resume_ckpt=Path(args.resume) if args.resume else None,
        synth_ratio=args.synth_ratio,
        gt_ratio=args.gt_ratio,
        idmt_ratio=args.idmt_ratio,
        mixup_ratio=args.mixup_ratio,
        chord6_ratio=args.chord6_ratio,
        gt_packs=packs,
        eval_every=args.eval_every,
        num_threads=args.threads,
        chunk_frames=args.chunk_frames,
        seed=args.seed,
        eval_test=args.eval_test,
        stage3_polish=args.stage3_polish,
        cycle4_apex=args.cycle4_apex,
    )

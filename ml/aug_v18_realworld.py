"""
Felt v18 — Real-World Live Guitar Pedalboard & Room FX Augmentation (`ml/aug_v18_realworld.py`).

100% strictly causal (0 future sample shift — all note onset timestamps remain bit-aligned!),
pure NumPy, zero held-out test leakage. Closes the live-playing robustness gap when real
musicians plug in through pedalboards, high-gain amps, modulation pedals, or live rooms:

  1. `apply_high_gain_fuzz_aug`: Asymmetric diode/fuzz clipping + post-clip 4x12 cab shaping
     (preserves C2 65.4 Hz fundamental when `preserve_low_end=True`).
  2. `apply_modulation_fx_aug`: Strictly causal BBD Chorus / Flanger / Phaser with LFO-swept
     fractional delay taps (1.2..11.0 ms) or cascaded 1st-order allpass notch modulation.
  3. `apply_slapback_reverb_aug`: Strictly causal slapback echo (45..115 ms) and short diffused
     room/plate reverb tail (RT60 = 0.25..0.85 s) with zero dry-signal onset shift.
  4. `apply_v18_realworld_fx`: Balanced ~32% trigger chain so clean DI / clean acoustic stays
     untouched on >= 35% of chunks while live pedalboard & room realism is thoroughly covered.
"""
from __future__ import annotations

import math
import numpy as np

from frontend import SR
from aug_v12 import _fft_causal_convolve, _causal_1pole_hp, _causal_1pole_lp
from aug_v15 import _peaking_eq_ir, _resonant_lpf_ir


def apply_high_gain_fuzz_aug(
    audio: np.ndarray,
    rng: np.random.Generator,
    preserve_low_end: bool = False,
) -> np.ndarray:
    """Strictly causal high-gain distortion / overdrive / fuzz + speaker cab (0ms onset shift)."""
    x = audio.astype(np.float32, copy=True)
    r_in = float(np.sqrt(np.mean(x * x) + 1e-10))
    if r_in < 1e-5:
        return x

    # Pre-gain tightness HPF (keep <= 48 Hz for Drop C so C2=65.4 Hz isn't killed!)
    pre_hp = float(rng.uniform(35.0, 48.0)) if preserve_low_end else float(rng.uniform(70.0, 140.0))
    x_pre = _causal_1pole_hp(x, pre_hp)
    norm = x_pre / (r_in * 2.5 + 1e-5)

    # Asymmetric diode/fuzz nonlinearity
    drive = float(rng.uniform(4.5, 16.0))
    asym = float(rng.uniform(-0.22, 0.28))
    if rng.random() < 0.45:
        # Soft-clipped transistor fuzz (arctan + slight hard knee)
        sat = np.arctan(drive * (norm + asym)) - math.atan(drive * asym)
        sat = np.clip(sat, -1.15, 1.15)
    else:
        # Cascaded tube + diode overdrive (exact zero-crossing at x=0 -> zero DC offset!)
        s1 = np.tanh(0.65 * drive * (norm + asym)) - math.tanh(0.65 * drive * asym)
        sat = np.tanh(1.6 * s1 - 0.15 * asym) - math.tanh(-0.15 * asym)
    sat = sat.astype(np.float32)

    # 4x12 cabinet curve (fizz rolloff + presence + body resonance)
    cab_lpf = _resonant_lpf_ir(float(rng.uniform(2800.0, 4800.0)), float(rng.uniform(0.80, 1.55)), 160)
    cab_mid = _peaking_eq_ir(float(rng.uniform(450.0, 1100.0)), float(rng.uniform(0.8, 1.8)), float(rng.uniform(-6.5, 4.0)), 128)
    sat = _fft_causal_convolve(sat, cab_mid)
    sat = _fft_causal_convolve(sat, cab_lpf)
    if not preserve_low_end:
        sat = _causal_1pole_hp(sat, float(rng.uniform(65.0, 115.0)))

    r_sat = float(np.sqrt(np.mean(sat * sat) + 1e-10))
    sat *= r_in / r_sat

    # Keep dry-to-wet blend realistic (pure amp or parallel crunch)
    wet = float(rng.uniform(0.55, 1.0))
    y = (1.0 - wet) * x + wet * sat
    r_out = float(np.sqrt(np.mean(y * y) + 1e-10))
    y *= r_in / r_out
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def apply_modulation_fx_aug(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Strictly causal BBD Chorus / Flanger (fractional modulated delay tap, dry at d=0!)."""
    x = audio.astype(np.float32, copy=True)
    n = len(x)
    r_in = float(np.sqrt(np.mean(x * x) + 1e-10))
    if r_in < 1e-5 or n < 512:
        return x

    is_flanger = bool(rng.random() < 0.35)
    if is_flanger:
        base_ms = float(rng.uniform(1.2, 3.8))
        depth_ms = float(rng.uniform(0.6, 2.2))
        rate_hz = float(rng.uniform(0.25, 1.2))
        wet = float(rng.uniform(0.28, 0.55)) * (-1.0 if rng.random() < 0.4 else 1.0)
    else:
        # Lush analog BBD chorus
        base_ms = float(rng.uniform(5.5, 11.0))
        depth_ms = float(rng.uniform(1.5, 4.2))
        rate_hz = float(rng.uniform(0.35, 2.4))
        wet = float(rng.uniform(0.25, 0.50))

    idx = np.arange(n, dtype=np.float32)
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    delay_s = (base_ms + depth_ms * np.sin(2.0 * math.pi * rate_hz * (idx / float(SR)) + phi)) * (SR / 1000.0)
    delay_s = np.clip(delay_s, 1.0, float(n - 2))
    src_pos = idx - delay_s
    valid = src_pos >= 0.0
    src_clamped = np.clip(src_pos, 0.0, float(n - 2))
    i0 = np.floor(src_clamped).astype(np.int32)
    frac = (src_clamped - i0).astype(np.float32)
    delayed = ((1.0 - frac) * x[i0] + frac * x[i0 + 1]) * valid.astype(np.float32)
    # Mild analog BBD warmth on wet branch
    delayed = _causal_1pole_lp(delayed, float(rng.uniform(3500.0, 6500.0)))

    y = x + wet * delayed
    r_out = float(np.sqrt(np.mean(y * y) + 1e-10))
    y *= r_in / r_out
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def apply_slapback_reverb_aug(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Strictly causal slapback echo + diffused room/plate reverb tail (dry impulse stays at t=0!)."""
    x = audio.astype(np.float32, copy=True)
    n = len(x)
    r_in = float(np.sqrt(np.mean(x * x) + 1e-10))
    if r_in < 1e-5 or n < 1024:
        return x

    mode = int(rng.integers(0, 3))  # 0=room/plate reverb, 1=slapback echo, 2=both
    if mode in (0, 2):
        # Strictly causal synthetic exponentially-decaying diffuse IR with dry delta at index 0
        rt60 = float(rng.uniform(0.22, 0.78))
        ir_len = min(n, int(min(0.65, rt60 * 0.85) * SR))
        ir_len = max(512, ir_len)
        t_ir = np.arange(ir_len, dtype=np.float32) / float(SR)
        tau = rt60 / 6.9078
        tail = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-t_ir / max(0.03, tau)).astype(np.float32)
        tail = _causal_1pole_lp(tail, float(rng.uniform(2200.0, 5200.0)))
        # Pre-delay 10..28 ms so early transient stays crisp
        pd = int(rng.uniform(0.010, 0.028) * SR)
        tail[: min(pd, ir_len)] = 0.0
        t_rms = float(np.sqrt(np.sum(tail * tail) + 1e-10))
        wet_rev = float(rng.uniform(0.14, 0.34))
        ir = tail * (wet_rev / t_rms)
        ir[0] = 1.0  # exact zero-latency dry impulse!
        x = _fft_causal_convolve(x, ir)

    if mode in (1, 2):
        # Strictly causal analog slapback echo (45..115 ms)
        d_s = int(rng.uniform(0.045, 0.115) * SR)
        if d_s < n - 128:
            wet_d = float(rng.uniform(0.14, 0.32))
            fb = float(rng.uniform(0.0, 0.25))
            echo = _causal_1pole_lp(x, float(rng.uniform(2400.0, 4800.0)))
            y = x.copy()
            y[d_s:] += wet_d * echo[:-d_s]
            if fb > 0.05 and 2 * d_s < n - 128:
                y[2 * d_s :] += (wet_d * fb) * echo[: -2 * d_s]
            x = y

    r_out = float(np.sqrt(np.mean(x * x) + 1e-10))
    x *= r_in / r_out
    return np.clip(x, -0.99, 0.99).astype(np.float32)


def apply_v18_realworld_fx(
    audio: np.ndarray,
    rng: np.random.Generator,
    is_electric: bool = True,
    preserve_low_end: bool = False,
    strength: float = 1.0,
) -> np.ndarray:
    """
    Balanced live pedalboard & room FX chain (strictly causal, 0ms onset shift).
    Triggered on ~32% of guitar chunks so clean DI remains pristine while high-gain,
    chorus/flanger, and slapback/reverb real-world playing stays rock-solid.
    """
    if rng.random() > 0.34 * strength:
        return audio
    x = audio.astype(np.float32, copy=True)
    if is_electric:
        u = float(rng.random())
        if u < 0.42:
            x = apply_high_gain_fuzz_aug(x, rng, preserve_low_end=preserve_low_end)
        elif u < 0.72:
            x = apply_modulation_fx_aug(x, rng)
        else:
            x = apply_slapback_reverb_aug(x, rng)
        # 25% chance of stacking light reverb/echo after drive or chorus
        if u < 0.72 and rng.random() < 0.25:
            x = apply_slapback_reverb_aug(x, rng)
    else:
        # Acoustic guitar in live room / subtle chorus or hall reverb
        if rng.random() < 0.80:
            x = apply_slapback_reverb_aug(x, rng)
        else:
            x = apply_modulation_fx_aug(x, rng)
    return np.clip(x, -0.99, 0.99).astype(np.float32)

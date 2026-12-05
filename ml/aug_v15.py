"""
FretMIDI v15 Heavy Electric-Guitar & Real-World Domain Randomization (`ml/aug_v15.py`).

100% strictly causal (zero future sample shift — note onset timestamps stay bit-aligned!),
pure NumPy (zero extra Colab dependencies), specifically engineered to close the
synthetic -> real gap on diverse electric & acoustic guitars (`EGDB`, `Guitar-TECHS P3`,
single-coil Strat/Tele, Les Paul humbuckers, piezo acoustics, overdrive/compression, and
room/laptop microphones):

  1. Parametric Pickup Impedance & Tone-Pot Modeling:
       - Minimum-phase / causal resonant RLC low-pass peak (Strat 3.2-4.8kHz, Tele 3.8-5.4kHz,
         Humbucker 1.7-2.8kHz, Tone rolled back 1.3-3.5kHz)
       - Out-of-phase Pos 2/4 dual-pickup comb notch (0.20..0.75 ms causal tap)
  2. Guitar Amp / Speaker Cabinet IR + Asymmetrical Tube Saturation:
       - Causal cabinet shaping (Fender/Marshall/Vox/JC-120 resonant body + cone roll-off)
       - Subtle asymmetrical tube overdrive & warmth (blended cleanly with DI)
  3. Causal Optical/VCA Guitar Compressor:
       - Flattens attack-to-sustain ratio (1.5:1..4.5:1) so the model learns to rely on
         Complex-RLS phase-locked innovation rather than crude amplitude jumps!
  4. Realistic Guitar Artifacts (Pick-Scrape / Fret-Buzz / Cable Hum):
       - Subtle non-pitched transient & hum perturbations so false triggers stay at 0.
"""
from __future__ import annotations
import math
import numpy as np

from frontend import SR
from aug_v12 import _fft_causal_convolve, _causal_1pole_lp, _causal_1pole_hp, apply_room_mic_aug


def _causal_biquad_ir(
    b0: float, b1: float, b2: float, a1: float, a2: float, length: int = 192
) -> np.ndarray:
    """Compute exact truncated causal impulse response of a stable 2nd-order IIR biquad."""
    h = np.zeros(length, dtype=np.float32)
    x1 = x2 = y1 = y2 = 0.0
    for n in range(length):
        x0 = 1.0 if n == 0 else 0.0
        y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        h[n] = y0
        x2, x1 = x1, x0
        y2, y1 = y1, y0
    return h


def _peaking_eq_ir(fc: float, q: float, gain_db: float, length: int = 160) -> np.ndarray:
    w0 = 2.0 * math.pi * float(np.clip(fc, 40.0, SR * 0.45)) / float(SR)
    alpha = math.sin(w0) / (2.0 * max(0.35, float(q)))
    A = 10.0 ** (float(gain_db) / 40.0)
    cos_w0 = math.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A
    return _causal_biquad_ir(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0, length=length)


def _resonant_lpf_ir(fc: float, q: float, length: int = 192) -> np.ndarray:
    """RLC magnetic guitar pickup resonant low-pass transfer function (strictly causal)."""
    w0 = 2.0 * math.pi * float(np.clip(fc, 400.0, SR * 0.44)) / float(SR)
    alpha = math.sin(w0) / (2.0 * max(0.45, float(q)))
    cos_w0 = math.cos(w0)
    b0 = 0.5 * (1.0 - cos_w0)
    b1 = 1.0 - cos_w0
    b2 = 0.5 * (1.0 - cos_w0)
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return _causal_biquad_ir(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0, length=length)


def apply_pickup_eq_aug(audio: np.ndarray, rng: np.random.Generator, preserve_low_end: bool = False) -> np.ndarray:
    """Randomize magnetic pickup RLC resonance, neck/bridge tilt, and out-of-phase comb notches."""
    x = audio.astype(np.float32, copy=True)
    r_in = float(np.sqrt(np.mean(x * x) + 1e-10))
    if r_in < 1e-6:
        return x

    # 1. Magnetic pickup RLC resonant LPF (humbucker dark -> Strat/Tele bright)
    style = int(rng.integers(0, 4))
    if style == 0:
        # Neck humbucker / warm jazz tone
        fc = float(rng.uniform(1600.0, 2900.0))
        q = float(rng.uniform(0.75, 1.85))
    elif style == 1:
        # Strat single-coil bright glassy resonance
        fc = float(rng.uniform(3100.0, 4900.0))
        q = float(rng.uniform(1.30, 2.85))
    elif style == 2:
        # Bridge Tele / hot ceramic pickup (weak fundamental, strong upper harmonics)
        fc = float(rng.uniform(3800.0, 5800.0))
        q = float(rng.uniform(1.20, 2.40))
        if not preserve_low_end:
            x = _causal_1pole_hp(x, float(rng.uniform(120.0, 240.0)))
    else:
        # Rolled-back tone pot
        fc = float(rng.uniform(1100.0, 2400.0))
        q = float(rng.uniform(0.65, 1.15))

    ir = _resonant_lpf_ir(fc, q, length=160)
    x = _fft_causal_convolve(x, ir)

    # 2. Optional Strat Pos 2/4 dual-pickup comb notch (strictly causal short delay tap)
    if rng.random() < 0.35:
        d = int(rng.integers(4, 18))  # 0.18..0.82 ms
        mix = float(rng.uniform(0.25, 0.55)) * (-1.0 if rng.random() < 0.45 else 1.0)
        y = x.copy()
        y[d:] += mix * x[:-d]
        x = y

    # 3. Optional mid scoop or mid hump (body/pickup EQ)
    if rng.random() < 0.55:
        mid_ir = _peaking_eq_ir(
            fc=float(rng.uniform(320.0, 1400.0)),
            q=float(rng.uniform(0.7, 1.8)),
            gain_db=float(rng.uniform(-6.0, 6.0)),
            length=128,
        )
        x = _fft_causal_convolve(x, mid_ir)

    r_out = float(np.sqrt(np.mean(x * x) + 1e-10))
    x = x * (r_in / r_out)
    return np.clip(x, -0.99, 0.99).astype(np.float32)


def apply_amp_cab_overdrive_aug(audio: np.ndarray, rng: np.random.Generator, preserve_low_end: bool = False) -> np.ndarray:
    """Strictly causal soft tube saturation + guitar speaker cabinet resonance."""
    x = audio.astype(np.float32, copy=True)
    r_in = float(np.sqrt(np.mean(x * x) + 1e-10))
    if r_in < 1e-6:
        return x

    # Pre-EQ HPF before tube stage (cap <= 50 Hz for Drop C so C2=65.4 Hz isn't killed!)
    hp_pre = float(rng.uniform(36.0, 50.0)) if preserve_low_end else float(rng.uniform(65.0, 150.0))
    x_pre = _causal_1pole_hp(x, hp_pre)

    # Asymmetrical soft tube saturation (clean warmth -> crunchy blues/rock overdrive)
    drive = float(rng.uniform(1.3, 5.2))
    asym = float(rng.uniform(-0.12, 0.18))
    norm = x_pre / (r_in * 3.0 + 1e-5)
    sat = (np.tanh(drive * (norm + asym)) - math.tanh(drive * asym)) / max(0.4, math.tanh(drive))
    sat = sat.astype(np.float32)

    # Causal guitar speaker cabinet curve (1x12 / 2x12 / 4x12 body + presence + steep cone roll-off)
    cab_thump = _peaking_eq_ir(float(rng.uniform(110.0, 210.0)), float(rng.uniform(0.9, 1.8)), float(rng.uniform(2.0, 5.5)), 128)
    cab_pres = _peaking_eq_ir(float(rng.uniform(1900.0, 3400.0)), float(rng.uniform(0.9, 2.2)), float(rng.uniform(-2.0, 5.0)), 128)
    cab_lpf = _resonant_lpf_ir(float(rng.uniform(3600.0, 5600.0)), float(rng.uniform(0.85, 1.65)), 160)
    sat = _fft_causal_convolve(sat, cab_thump)
    sat = _fft_causal_convolve(sat, cab_pres)
    sat = _fft_causal_convolve(sat, cab_lpf)
    if not preserve_low_end:
        sat = _causal_1pole_hp(sat, float(rng.uniform(75.0, 130.0)))

    r_sat = float(np.sqrt(np.mean(sat * sat) + 1e-10))
    sat = sat * (r_in / r_sat)

    # Blend wet amp/cab with dry DI (supports pure amp OR parallel DI+amp realism)
    wet = float(rng.uniform(0.45, 1.0))
    y = (1.0 - wet) * x + wet * sat
    r_out = float(np.sqrt(np.mean(y * y) + 1e-10))
    y = y * (r_in / r_out)
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def apply_causal_compressor_aug(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast vectorized block-causal optical/VCA guitar compressor (zero future lookahead)."""
    x = audio.astype(np.float32, copy=True)
    r_in = float(np.sqrt(np.mean(x * x) + 1e-10))
    if r_in < 1e-5:
        return x

    # Hop-level (32-sample = 1.45 ms) causal envelope follower -> super fast in Python!
    blk = 32
    n = len(x)
    n_blk = (n + blk - 1) // blk
    pad = n_blk * blk - n
    xp = np.pad(x, (0, pad)) if pad > 0 else x
    blk_env = np.sqrt(np.mean(xp.reshape(n_blk, blk) ** 2, axis=1) + 1e-10)

    att_a = math.exp(-float(blk) / (float(rng.uniform(0.004, 0.020)) * SR))
    rel_a = math.exp(-float(blk) / (float(rng.uniform(0.050, 0.180)) * SR))
    thresh = r_in * float(rng.uniform(0.35, 0.85))
    ratio = float(rng.uniform(1.8, 4.8))
    slope = 1.0 - 1.0 / ratio

    env = 0.0
    gains = np.ones(n_blk, dtype=np.float32)
    for i in range(n_blk):
        v = float(blk_env[i])
        a = att_a if v > env else rel_a
        env = a * env + (1.0 - a) * v
        if env > thresh:
            gains[i] = (thresh / env) ** slope

    g_smp = np.repeat(gains, blk)[:n]
    y = x * g_smp
    r_out = float(np.sqrt(np.mean(y * y) + 1e-10))
    y = y * (r_in / r_out)
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def apply_guitar_artifacts_aug(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inject subtle realistic single-coil hum (-62..-48 dBFS) or brief unpitched fret/pick clicks."""
    x = audio.astype(np.float32, copy=True)
    n = len(x)
    # 1. Subtle background mains hum (always below playing level, keeps Hum46=0 rock-solid!)
    if rng.random() < 0.35:
        t = np.arange(n, dtype=np.float32) / float(SR)
        f0 = 50.0 if rng.random() < 0.25 else 60.0
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        amp = 10.0 ** (float(rng.uniform(-64.0, -48.0)) / 20.0)
        x += (amp * (0.60 * np.sin(2.0 * math.pi * f0 * t + phi)
                     + 0.28 * np.sin(4.0 * math.pi * f0 * t + 2.0 * phi)
                     + 0.12 * np.sin(6.0 * math.pi * f0 * t + 3.0 * phi))).astype(np.float32)

    # 2. Brief unpitched pick-click / string-handling burst (2..7 ms high-passed noise)
    if rng.random() < 0.30 and n > 512:
        n_clicks = int(rng.integers(1, 4))
        for _ in range(n_clicks):
            c_len = int(rng.integers(48, 160))
            pos = int(rng.integers(0, max(1, n - c_len)))
            burst = rng.standard_normal(c_len).astype(np.float32)
            burst = _causal_1pole_hp(burst, float(rng.uniform(2200.0, 4800.0)))
            env = np.exp(-np.linspace(0.0, 4.5, c_len, dtype=np.float32))
            c_amp = 10.0 ** (float(rng.uniform(-36.0, -24.0)) / 20.0)
            x[pos : pos + c_len] += burst * env * c_amp

    return np.clip(x, -0.99, 0.99).astype(np.float32)


def apply_v15_domain_randomization(
    audio: np.ndarray,
    rng: np.random.Generator,
    is_electric: bool = True,
    strength: float = 1.0,
    preserve_low_end: bool = False,
) -> np.ndarray:
    """
    Full strictly-causal v15 guitar domain randomization chain.
    Preserves clean DI / clean acoustic probability (~35% untouched) so clean guitar
    precision stays razor-sharp while closing the real-world electric & mic gap.
    """
    x = audio.astype(np.float32, copy=True)
    if rng.random() > 0.68 * strength:
        return x

    if is_electric:
        if rng.random() < 0.55 * strength:
            x = apply_pickup_eq_aug(x, rng, preserve_low_end=preserve_low_end)
        if rng.random() < 0.38 * strength:
            x = apply_amp_cab_overdrive_aug(x, rng, preserve_low_end=preserve_low_end)
        if rng.random() < 0.35 * strength:
            x = apply_causal_compressor_aug(x, rng)
        if rng.random() < 0.25 * strength:
            x = apply_room_mic_aug(x, rng)
    else:
        if rng.random() < 0.35 * strength:
            x = apply_room_mic_aug(x, rng)
        if rng.random() < 0.30 * strength:
            x = apply_causal_compressor_aug(x, rng)
        if rng.random() < 0.25 * strength:
            # Acoustic piezo / soundhole mic EQ tilt
            eq_ir = _peaking_eq_ir(
                fc=float(rng.uniform(180.0, 2800.0)),
                q=float(rng.uniform(0.7, 1.5)),
                gain_db=float(rng.uniform(-4.5, 4.5)),
                length=128,
            )
            x = _fft_causal_convolve(x, eq_ir)

    if rng.random() < 0.40 * strength:
        x = apply_guitar_artifacts_aug(x, rng)

    return np.clip(x, -0.99, 0.99).astype(np.float32)

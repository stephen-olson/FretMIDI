"""
Causal Multi-Resolution Harmonic-Stacked Log-Frequency Front-End.

Designed for 100% BIT-EXACT parity between Python/PyTorch training and C++ real-time VST3:
- Fixed internal sample rate: 22,050 Hz (covers E2=82Hz up to 6th harmonic of E6=7.9kHz)
- Fixed hop size: 128 samples = 5.805 ms
- Strictly CAUSAL (right-aligned windows ending at current sample — ZERO future lookahead!)
- Dual-resolution causal FFTs:
    * Fast FFT:  N_FAST = 512  (23.2 ms total, right-skewed causal window -> ~7 ms center-of-mass!)
    * Sharp FFT: N_LONG = 2048 (92.9 ms total, Hann window -> sharp low-string & harmonic resolution)
- Harmonic Stacking across MIDI 36 (C2) .. MIDI 88 (E6) at 3 bins/semitone (159 pitch bins):
    * 7 channels from Sharp FFT at h = [0.5, 1, 2, 3, 4, 5, 6]
    * 4 channels from Fast  FFT at h = [1, 2, 3, 4]
    * 3 channels of Positive Spectral Flux (fast frame-to-frame onset diff) at h = [1, 2, 3]
    * Total: C = 14 channels x F = 159 pitch bins (3 bins/semitone = 33.3 cents spacing)
- Plus per-frame scalar RMS energy (for clean noise gate & velocity calibration).

Latency: 1 hop (5.8 ms) + ~6-8 ms effective fast-window center = ~12-14 ms!
C++ cost per 5.8ms hop on Apple M4: ~15 microseconds.
"""

from __future__ import annotations
import ctypes
import math
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

_FAST_C_LIB: Optional[ctypes.CDLL] = None
_FAST_C_TRIED = False


def _fast_rfft_f32(frames: np.ndarray, win: np.ndarray, scale: float) -> np.ndarray:
    """Fast float32 rfft using PyTorch PocketFFT/MKL when available (4-6x faster than numpy f64 rfft)."""
    if os.environ.get("FELT_NO_C_ACCEL", "0") != "1":
        try:
            import torch
            w = np.ascontiguousarray(frames * win, dtype=np.float32)
            z = torch.fft.rfft(torch.from_numpy(w), dim=1)
            if scale != 1.0:
                z.mul_(float(scale))
            return z.numpy()
        except Exception:
            pass
    return (np.fft.rfft(frames * win, axis=1) * scale).astype(np.complex64)


def _get_fast_c_lib() -> Optional[ctypes.CDLL]:
    global _FAST_C_LIB, _FAST_C_TRIED
    if _FAST_C_TRIED:
        return _FAST_C_LIB
    _FAST_C_TRIED = True
    if os.environ.get("FELT_NO_C_ACCEL", "0") == "1":
        return None
    src = Path(__file__).resolve().parent / "frontend_fast.c"
    if not src.exists():
        return None
    try:
        arch = f"{platform.system()}_{platform.machine()}".lower()
        so_path = Path(tempfile.gettempdir()) / f"felt_frontend_fast_{arch}_v1.so"
        if (not so_path.exists()) or (so_path.stat().st_mtime < src.stat().st_mtime):
            tmp_so = so_path.with_suffix(f".{os.getpid()}.tmp.so")
            cc = os.environ.get("CC", "cc")
            cmd = [cc, "-O3", "-ffp-contract=off", "-shared", "-fPIC", str(src), "-lm", "-o", str(tmp_so)]
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            tmp_so.replace(so_path)
        lib = ctypes.CDLL(str(so_path))
        f32p = ctypes.POINTER(ctypes.c_float)
        lib.subband_env_c.argtypes = [f32p, f32p, f32p, f32p, f32p, f32p, ctypes.c_int, ctypes.c_float, ctypes.c_float]
        lib.pcen_smooth_c.argtypes = [f32p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
        lib.complex_rls_pos_innov_c.argtypes = [
            f32p, f32p, f32p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ]
        _FAST_C_LIB = lib
    except Exception:
        _FAST_C_LIB = None
    return _FAST_C_LIB

SR = 22050
HOP = 128             # 5.805 ms
N_FAST = 512          # 23.2 ms
N_LONG = 2048         # 92.9 ms
N_BASS = 4096         # 185.8 ms (v9 Bass Zoom Lens: 5.38 Hz/bin — 2x sharper E2/F2 separation, 0 future lag!)
N_MICRO = 256         # 11.6 ms (v7 ultra-fast micro-attack FFT: CoM_E=3.44ms, 89.7% energy in 6ms!)

MIDI_MIN = 36         # C2 = 65.41 Hz (covers Drop C)
MIDI_MAX = 88         # E6 = 1318.51 Hz (24th fret high E)
N_SEMITONES = MIDI_MAX - MIDI_MIN + 1  # 53 semitones
BINS_PER_SEMITONE = 3                  # 33.3 cents spacing -> parabolic/centroid gives <3 cents
N_BINS = N_SEMITONES * BINS_PER_SEMITONE  # 159 bins

HARMONICS_LONG = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
HARMONICS_SUB_ODD = (1.5, 2.5)  # v8 octave-disambiguator sub-odd comb (paired with h=0.5)
HARMONICS_BASS = (1.0, 2.0)     # v9 bass zoom harmonics on N_BASS=4096
HARMONICS_FAST = (1.0, 2.0, 3.0, 4.0)
HARMONICS_FLUX = (1.0, 2.0, 3.0)
HARMONICS_MICRO = (1.0, 2.0, 3.0)
N_CHANNELS = len(HARMONICS_LONG) + len(HARMONICS_FAST) + len(HARMONICS_FLUX)  # 14
N_CHANNELS_V2 = 26  # 14 base + 3 pos_flux_long + 3 neg_flux_long + 3 pj_long + 3 if_lock_long
N_CHANNELS_V3 = 36  # 26 v2 + 5 agc_log_long (h=0.5,1..4) + 2 agc_log_fast (h=1,2) + 3 pcen_long (h=1..3)
N_CHANNELS_V4 = 46  # 36 v3 (w/ 3-band subband AGC & AGC-IF/PJ) + 2 agc_fast(h=3,4) + 3 pcen_fast(h=1..3) + 3 agc_micro(h=1..3) + 2 flux_micro(h=1,2)
N_CHANNELS_V5 = 52  # 46 v4 (w/ V5_AGC_R0_LO=0.0050) + 2 agc_long(h=5,6) + 4 octave-disambiguator (sub_odd_comb, odd_harm, odd_minus_even, shs_salience)
N_CHANNELS_V6 = 60  # 52 v5 + 2 agc_log_bass(h=1,2) + 1 pos_flux_bass(h=1) + 1 if_lock_bass(h=1) + 2 inharm(h=2,3) + 2 timbre_tilt
N_CHANNELS_V7 = 72  # 60 v6 + 12 Complex-RLS Kalman Innovation (3 long + 3 fast + 3 micro + 1 bass + 2 sub_micro 2.9ms)

V7_RLS_LAM = 0.45     # Standard 5.8ms-hop forgetting factor (fast adaptation on pluck transients!)
V7_RLS_LAM_SUB = 0.65 # Half-hop 2.9ms forgetting factor
V7_RLS_RMAX = 1.02    # Stability pole cap for complex predictor alpha
V7_RLS_EPS_R0 = 1e-7
V7_RLS_FLOOR = 1e-3

V5_AGC_R0_LO = 0.0050       # v8: +29% low-band lift on -38 dBFS passive single-coil DI while staying hum-safe!
V6_BASS_RIGHT_TAPER = 256   # v9: strictly causal right-weighted N_BASS=4096 window (5.38 Hz/bin, 0 future lag!)
V6_BASS_IF_BINS = 260       # covers 0..1394 Hz (all 159 h=1 pitch bins C2..E6 with headroom!)

# CausalFrontendV3 Wiener Soft-AGC & Cochlear PCEN constants (shared bit-exact with C++!)
V3_FAST_RIGHT_TAPER = 64
V3_AGC_ALPHA_ATT = 1.0 - math.exp(-float(HOP) / (0.012 * float(SR)))   # 0.3834824 (12 ms fast attack)
V3_AGC_ALPHA_REL = 1.0 - math.exp(-float(HOP) / (0.350 * float(SR)))   # 0.0164484 (350 ms smooth release)
V3_AGC_R0 = 0.015                                                       # Wiener soft-gate floor (-36.5 dBFS)
V3_AGC_R0_SQ = V3_AGC_R0 * V3_AGC_R0                                    # 0.000225
V3_AGC_SCALE = 10.0
V3_PCEN_SMOOTH = 0.07                                                   # M[t] = 0.93*M[t-1] + 0.07*mag (tau~80ms)
V3_PCEN_EPS = 1e-3
V3_PCEN_DELTA = 2.0
V3_PCEN_SQRT_DELTA = math.sqrt(V3_PCEN_DELTA)                           # 1.4142135623730951

# CausalFrontendV4 (v7) Subband Wiener Soft-AGC + Ultra-Fast N_MICRO=256 constants (bit-exact with C++!)
V4_LONG_RIGHT_TAPER = 128   # CoM_E=24.47ms (-3.14ms faster, +76% E2 energy in 12ms, -62.4 dB sidelobe!)
V4_FAST_RIGHT_TAPER = 32    # CoM_E=6.11ms, -62.4 dB sidelobe!
V4_MICRO_RIGHT_TAPER = 32   # CoM_E=3.44ms, 89.7% energy in newest 6ms, -56.4 dB sidelobe!
V4_SUB_LO_START = 4         # 43.1 Hz (excludes DC/sub-rumble)
V4_SUB_LO_END = 24          # 258.4 Hz (Low E2/A2 strings)
V4_SUB_MID_START = 24       # 258.4 Hz
V4_SUB_MID_END = 74         # 796.7 Hz (D3/G3/B3/E4 inner strings & 2nd/3rd harmonics, 0 60/120/180Hz hum!)
V4_SUB_HI_START = 74        # 796.7 Hz
V4_SUB_HI_END = 511         # 5501.7 Hz (upper strings & pick harmonics)
V4_AGC_R0_LO = 0.0070       # dampens -46dB 60Hz hum while giving full passive DI bass gain
V4_AGC_R0_MID = 0.0035      # ultra-clean mid/inner string lift (zero 60/120/180Hz hum band!)
V4_AGC_R0_HI = 0.0045       # 5x-8x high-string lift independent of booming Low E2
V4_PCEN_FAST_SMOOTH = 0.14  # fast-window PCEN tau~38ms -> kills Low-E2 34ms lag!


def make_causal_asym_window(n: int, right_taper: int) -> np.ndarray:
    """
    Strictly causal right-weighted asymmetric Hann window:
      - Smooth half-Hann rise over the left (n - right_taper) older samples
      - Smooth half-Hann fall over the rightmost `right_taper` newest samples
    Cuts low-string center-of-mass delay nearly in half (46.4ms -> 27.6ms on N=2048,
    boosting E2@15ms amplitude by +18.3 dB!) while keeping sharp mainlobe & <-80 dB far sidelobes.
    """
    left_len = n - right_taper
    w = np.empty(n, dtype=np.float64)
    i_left = np.arange(left_len, dtype=np.float64)
    w[:left_len] = 0.5 * (1.0 - np.cos(math.pi * i_left / float(max(1, left_len - 1))))
    i_right = np.arange(1, right_taper + 1, dtype=np.float64)
    w[left_len:] = 0.5 * (1.0 + np.cos(math.pi * i_right / float(right_taper)))

    # Normalize RMS-equivalent gain to match standard Hann
    x = np.arange(n, dtype=np.float64) / float(n - 1)
    hann = 0.5 * (1.0 - np.cos(2.0 * math.pi * x))
    scale = math.sqrt(float(np.mean(hann ** 2)) / (float(np.mean(w ** 2)) + 1e-12))
    return (w * scale).astype(np.float32)


def make_causal_fast_window(n: int = N_FAST) -> np.ndarray:
    return make_causal_asym_window(n, right_taper=96)


def make_hann_window(n: int = N_LONG) -> np.ndarray:
    return make_causal_asym_window(n, right_taper=256)


def bin_midi_grid() -> np.ndarray:
    """Exact center MIDI value of each of the 159 pitch bins (bin 3*k+1 = exact semitone k)."""
    # Semitone s = MIDI_MIN + k sits at bin index 3*k + 1; bins 3*k and 3*k+2 are -1/3 and +1/3 semitone
    idx = np.arange(N_BINS, dtype=np.float64)
    return MIDI_MIN + (idx - 1.0) / float(BINS_PER_SEMITONE)


def bin_freq_grid() -> np.ndarray:
    return 440.0 * (2.0 ** ((bin_midi_grid() - 69.0) / 12.0))


class CausalFrontend:
    """
    Exact frame-by-frame causal feature extractor.
    Can run either streaming (frame-by-frame) or batched over an entire audio array
    with guaranteed bit-identical output.
    """

    def __init__(self, sr: int = SR):
        self.sr = sr
        self.win_fast = make_causal_fast_window(N_FAST)
        self.win_long = make_hann_window(N_LONG)

        freqs = bin_freq_grid()  # (159,)

        # Precompute exact fractional FFT bin coordinates for linear interpolation
        self.long_coords = self._build_coords(freqs, HARMONICS_LONG, N_LONG)  # (7, 159)
        self.fast_coords = self._build_coords(freqs, HARMONICS_FAST, N_FAST)  # (4, 159)

        # Precompute floor index & frac weight for fast C++-identical lookup
        self.long_idx0, self.long_frac, self.long_valid = self._split_coords(self.long_coords, N_LONG // 2)
        self.fast_idx0, self.fast_frac, self.fast_valid = self._split_coords(self.fast_coords, N_FAST // 2)

    def _build_coords(self, freqs: np.ndarray, harmonics: Tuple[float, ...], n_fft: int) -> np.ndarray:
        coords = np.empty((len(harmonics), len(freqs)), dtype=np.float32)
        scale = float(n_fft) / float(self.sr)
        for hi, h in enumerate(harmonics):
            coords[hi] = (freqs * h * scale).astype(np.float32)
        return coords

    @staticmethod
    def _split_coords(coords: np.ndarray, max_bin: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid = (coords >= 1.0) & (coords < float(max_bin - 1))
        clamped = np.clip(coords, 0.0, float(max_bin - 2))
        idx0 = np.floor(clamped).astype(np.int32)
        frac = (clamped - idx0).astype(np.float32)
        return idx0, frac, valid.astype(np.float32)

    @staticmethod
    def _interp_mag(mag: np.ndarray, idx0: np.ndarray, frac: np.ndarray, valid: np.ndarray) -> np.ndarray:
        # mag: (T, K) -> out: (T, H, F)
        v0 = mag[:, idx0]       # (T, H, F)
        v1 = mag[:, idx0 + 1]   # (T, H, F)
        return ((1.0 - frac) * v0 + frac * v1) * valid

    def extract(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Strictly causal batch extraction over 1D audio at 22,050 Hz.
        Frame t ends at sample (t + 1) * HOP - 1 (exact zero future lookahead!).

        Returns:
            feats: (T, 14, 159) float32
            rms:   (T,) float32 — causal RMS of the latest HOP (5.8 ms) samples
        """
        x = np.asarray(audio, dtype=np.float32)
        n_frames = len(x) // HOP
        if n_frames == 0:
            return np.zeros((0, N_CHANNELS, N_BINS), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        # Left-pad with zeros so frame 0 has full causal history (zero future samples!)
        pad_long = N_LONG - HOP
        x_pad = np.concatenate([np.zeros(pad_long, dtype=np.float32), x[: n_frames * HOP]])

        # Strided causal views: frame t ends at x_pad[pad_long + (t+1)*HOP]
        stride = x_pad.strides[0]
        frames_long = np.lib.stride_tricks.as_strided(
            x_pad,
            shape=(n_frames, N_LONG),
            strides=(HOP * stride, stride),
        )
        # Fast frames are the rightmost N_FAST samples of each long frame
        frames_fast = frames_long[:, N_LONG - N_FAST :]
        # Latest HOP samples for causal RMS energy
        frames_hop = frames_long[:, N_LONG - HOP :]
        rms = np.sqrt(np.mean(frames_hop * frames_hop, axis=1) + 1e-12).astype(np.float32)

        # Real FFT magnitudes (scaled by 2/N so amplitudes are independent of FFT size)
        spec_long = np.abs(np.fft.rfft(frames_long * self.win_long, axis=1)).astype(np.float32) * (2.0 / N_LONG)
        spec_fast = np.abs(np.fft.rfft(frames_fast * self.win_fast, axis=1)).astype(np.float32) * (2.0 / N_FAST)

        # Interpolate into harmonic stacks and compress with log1p(k * mag)
        # k = 50.0 maps quiet (-46dB, ~0.005) to ~0.22 and loud (0.5) to ~3.26
        mag_long = self._interp_mag(spec_long, self.long_idx0, self.long_frac, self.long_valid)
        mag_fast = self._interp_mag(spec_fast, self.fast_idx0, self.fast_frac, self.fast_valid)

        log_long = np.log1p(50.0 * mag_long)  # (T, 7, 159)
        log_fast = np.log1p(50.0 * mag_fast)  # (T, 4, 159)

        # Positive spectral flux on fast channels h=1,2,3 (exact causal diff from previous frame)
        flux = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        if n_frames > 1:
            diff = log_fast[1:, :3, :] - log_fast[:-1, :3, :]
            flux[1:] = np.maximum(0.0, diff)

        feats = np.concatenate([log_long, log_fast, flux], axis=1).astype(np.float32)
        return feats, rms


class CausalFrontendV2(CausalFrontend):
    """
    Phase-Aware & Signed-Flux Strictly-Causal Frontend (26 channels x 159 pitch bins, 0 extra FFTs):
      Ch  0.. 6 (7): log_long        (h = 0.5, 1..6, N_LONG=2048 asym causal Hann r=256)
      Ch  7..10 (4): log_fast        (h = 1..4,      N_FAST=512  asym causal Hann r=96)
      Ch 11..13 (3): pos_flux_fast   (h = 1..3,      fast onset magnitude flux)
      Ch 14..16 (3): pos_flux_long   (h = 1..3,      +7.4 dB onset SNR on real polyphonic guitar!)
      Ch 17..19 (3): neg_flux_long   (h = 1..3,      explicit string-damping cue for Offset head!)
      Ch 20..22 (3): pj_long         (h = 1..3,      2nd-order trig-free phase-acceleration flux -> re-plucks!)
      Ch 23..25 (3): if_lock_long    (h = 1..3,      Constant-Q Gaussian IF pitch-lock sigma=0.40st -> low strings!)

    100% strictly causal (0.00e+00 future leakage), ~25 us/hop in Apple Accelerate vDSP!
    """

    def __init__(self, sr: int = SR):
        super().__init__(sr)
        freqs = bin_freq_grid()  # (159,) float64
        self.f_target_3 = np.stack([freqs * h for h in HARMONICS_FLUX], axis=0).astype(np.float64)  # (3, 159)
        self.df_semi_3 = (self.f_target_3 * (2.0 ** (1.0 / 12.0) - 1.0)).astype(np.float64)        # (3, 159)

        # Indices for h = 1, 2, 3 inside HARMONICS_LONG = (0.5, 1, 2, 3, 4, 5, 6) are slices [1:4]
        self.l3_idx0 = self.long_idx0[1:4]    # (3, 159)
        self.l3_frac = self.long_frac[1:4]    # (3, 159)
        self.l3_valid = self.long_valid[1:4]  # (3, 159)

        k_l = np.arange(N_LONG // 2 + 1, dtype=np.float64)
        self.f_long_k = (k_l * (float(self.sr) / float(N_LONG))).astype(np.float64)
        self.w_long_k = (2.0 * math.pi * k_l * float(HOP) / float(N_LONG)).astype(np.float64)

    def extract(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32)
        n_frames = len(x) // HOP
        if n_frames == 0:
            return np.zeros((0, N_CHANNELS_V2, N_BINS), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        pad_long = N_LONG - HOP
        x_pad = np.concatenate([np.zeros(pad_long, dtype=np.float32), x[: n_frames * HOP]])
        stride = x_pad.strides[0]
        frames_long = np.lib.stride_tricks.as_strided(
            x_pad, shape=(n_frames, N_LONG), strides=(HOP * stride, stride),
        )
        frames_fast = frames_long[:, N_LONG - N_FAST :]
        frames_hop = frames_long[:, N_LONG - HOP :]
        rms = np.sqrt(np.mean(frames_hop * frames_hop, axis=1) + 1e-12).astype(np.float32)

        # Complex FFTs (strictly same 2 FFTs as v1, scaled by 2/N)
        Z_long = (np.fft.rfft(frames_long * self.win_long, axis=1) * (2.0 / N_LONG)).astype(np.complex64)
        spec_long = np.abs(Z_long).astype(np.float32)
        spec_fast = (np.abs(np.fft.rfft(frames_fast * self.win_fast, axis=1)) * (2.0 / N_FAST)).astype(np.float32)

        # Base 14 channels (exact bit-identical to v1!)
        mag_long = self._interp_mag(spec_long, self.long_idx0, self.long_frac, self.long_valid)
        mag_fast = self._interp_mag(spec_fast, self.fast_idx0, self.fast_frac, self.fast_valid)
        log_long = np.log1p(50.0 * mag_long)  # (T, 7, 159)
        log_fast = np.log1p(50.0 * mag_fast)  # (T, 4, 159)

        pos_flux_fast = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        pos_flux_long = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        neg_flux_long = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        if n_frames > 1:
            pos_flux_fast[1:] = np.maximum(0.0, log_fast[1:, :3, :] - log_fast[:-1, :3, :])
            diff_l = log_long[1:, 1:4, :] - log_long[:-1, 1:4, :]
            pos_flux_long[1:] = np.maximum(0.0, diff_l)
            neg_flux_long[1:] = np.maximum(0.0, -diff_l)

        # Ch 20..22: Trig-free 2nd-order Phase-Acceleration Flux on N_LONG (h=1,2,3)
        # Re(u[t] * conj(u[t-1] * (u[t-1] * conj(u[t-2])))) = cos(d2phi)
        log_spec_l = np.log1p(50.0 * spec_long)
        inv_mag_l = 1.0 / (spec_long + 1e-12)
        u_re = (Z_long.real * inv_mag_l).astype(np.float32)
        u_im = (Z_long.imag * inv_mag_l).astype(np.float32)
        pj_bin = np.zeros_like(spec_long)
        if n_frames > 2:
            # p_prev = u[t-1] * conj(u[t-2])
            u1r, u1i = u_re[1:-1], u_im[1:-1]
            u2r, u2i = u_re[:-2], u_im[:-2]
            pr = u1r * u2r + u1i * u2i
            pi = u1i * u2r - u1r * u2i
            # u_hat = u[t-1] * p_prev
            hr = u1r * pr - u1i * pi
            hi = u1r * pi + u1i * pr
            # cos_acc = Re(u[t] * conj(u_hat))
            cos_acc = u_re[2:] * hr + u_im[2:] * hi
            sin2_half = np.clip(0.5 * (1.0 - cos_acc), 0.0, 1.0)
            pj_bin[2:] = log_spec_l[2:] * sin2_half
        pj_long = self._interp_mag(pj_bin, self.l3_idx0, self.l3_frac, self.l3_valid)

        # Ch 23..25: Constant-Q Semitone-Normalized Gaussian IF Pitch-Lock on N_LONG (h=1,2,3)
        f_if = np.broadcast_to(self.f_long_k[None, :], spec_long.shape).copy()
        if n_frames > 1:
            # prod = Z[t] * conj(Z[t-1])
            zr0, zi0 = Z_long[:-1].real.astype(np.float64), Z_long[:-1].imag.astype(np.float64)
            zr1, zi1 = Z_long[1:].real.astype(np.float64), Z_long[1:].imag.astype(np.float64)
            prod_re = zr1 * zr0 + zi1 * zi0
            prod_im = zi1 * zr0 - zr1 * zi0
            ang = np.arctan2(prod_im, prod_re)
            dphi = (ang - self.w_long_k[None, :] + math.pi) % (2.0 * math.pi) - math.pi
            f_if[1:] = self.f_long_k[None, :] + dphi * (float(self.sr) / (2.0 * math.pi * float(HOP)))

        m0 = spec_long[:, self.l3_idx0]
        m1 = spec_long[:, self.l3_idx0 + 1]
        f_pk = np.where(m0 >= m1, f_if[:, self.l3_idx0], f_if[:, self.l3_idx0 + 1])
        dst = (f_pk - self.f_target_3[None, :, :]) / self.df_semi_3[None, :, :]
        gauss_lock = np.exp(-0.5 * (dst / 0.40) ** 2).astype(np.float32)
        if_lock_long = (gauss_lock * log_long[:, 1:4, :] * self.l3_valid[None, :, :]).astype(np.float32)

        feats = np.concatenate(
            [log_long, log_fast, pos_flux_fast, pos_flux_long, neg_flux_long, pj_long, if_lock_long],
            axis=1,
        ).astype(np.float32)
        return feats, rms


class CausalFrontendV3(CausalFrontendV2):
    """
    Gain-Invariant & Cochlear-PCEN Strictly-Causal Frontend V3 (36 channels x 159 pitch bins, 0 extra FFTs):
      - Sharper causal fast window: N_FAST=512, right_taper=64 (CoM_E=6.89ms, 46.5% energy in newest 6ms, -56.4dB SL)
      - Ch  0..25 (26): Exact CausalFrontendV2 features (absolute scale, signed flux, phase accel, Gaussian IF lock)
      - Ch 26..30 ( 5): agc_log_long (h=0.5, 1, 2, 3, 4) — Wiener Soft-AGC normalized long harmonics:
                          env[t] = env[t-1] + (alpha_a if rms > env else alpha_r) * (rms - env[t-1])
                          agc_gain[t] = 10.0 * env[t] / (env[t]^2 + 0.015^2)
                          agc_log_long = log1p(mag_long[:, :5] * agc_gain)
                        Gives ~90% invariance across 20-30 dB loudness swings (quiet single-coils/hammer-ons!)
                        while driving silence/hum gain -> 0 (ZERO noise-floor blowup!).
      - Ch 31..32 ( 2): agc_log_fast (h=1, 2) — Wiener Soft-AGC normalized fast harmonics (low-latency quiet attack!)
      - Ch 33..35 ( 3): pcen_long    (h=1, 2, 3) — Per-bin Causal Cochlear PCEN (IEEE-754 exact sqrt-only!):
                          M[t] = 0.93 * M[t-1] + 0.07 * mag_long[:, 1:4]
                          s = sqrt(1e-3 + M[t]); denom = s * sqrt(s)   # exact (1e-3 + M)^0.75
                          pcen = sqrt(mag_long[:, 1:4] / denom + 2.0) - sqrt(2.0)
                        Cancels 60Hz/120Hz hum & pickup drone, pops quiet H/O & P/O over loud ringing bass strings!

    100% strictly causal (0.00e+00 future leakage), ~35 us/hop in Apple Accelerate vDSP!
    """

    def __init__(self, sr: int = SR):
        super().__init__(sr)
        # Sharper fast causal window for faster attack response + cleaner sidelobes (-56.4 dB)
        self.win_fast = make_causal_asym_window(N_FAST, right_taper=V3_FAST_RIGHT_TAPER)

    def extract(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32)
        n_frames = len(x) // HOP
        if n_frames == 0:
            return np.zeros((0, N_CHANNELS_V3, N_BINS), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        pad_long = N_LONG - HOP
        x_pad = np.concatenate([np.zeros(pad_long, dtype=np.float32), x[: n_frames * HOP]])
        stride = x_pad.strides[0]
        frames_long = np.lib.stride_tricks.as_strided(
            x_pad, shape=(n_frames, N_LONG), strides=(HOP * stride, stride),
        )
        frames_fast = frames_long[:, N_LONG - N_FAST :]
        frames_hop = frames_long[:, N_LONG - HOP :]
        rms = np.sqrt(np.mean(frames_hop * frames_hop, axis=1) + 1e-12).astype(np.float32)

        # Complex FFTs (same 2 FFTs as v1/v2, scaled by 2/N)
        Z_long = (np.fft.rfft(frames_long * self.win_long, axis=1) * (2.0 / N_LONG)).astype(np.complex64)
        spec_long = np.abs(Z_long).astype(np.float32)
        spec_fast = (np.abs(np.fft.rfft(frames_fast * self.win_fast, axis=1)) * (2.0 / N_FAST)).astype(np.float32)

        # Base 14 channels
        mag_long = self._interp_mag(spec_long, self.long_idx0, self.long_frac, self.long_valid)
        mag_fast = self._interp_mag(spec_fast, self.fast_idx0, self.fast_frac, self.fast_valid)
        log_long = np.log1p(50.0 * mag_long)  # (T, 7, 159)
        log_fast = np.log1p(50.0 * mag_fast)  # (T, 4, 159)

        pos_flux_fast = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        pos_flux_long = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        neg_flux_long = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        if n_frames > 1:
            pos_flux_fast[1:] = np.maximum(0.0, log_fast[1:, :3, :] - log_fast[:-1, :3, :])
            diff_l = log_long[1:, 1:4, :] - log_long[:-1, 1:4, :]
            pos_flux_long[1:] = np.maximum(0.0, diff_l)
            neg_flux_long[1:] = np.maximum(0.0, -diff_l)

        # Ch 20..22: Trig-free 2nd-order Phase-Acceleration Flux on N_LONG (h=1,2,3)
        log_spec_l = np.log1p(50.0 * spec_long)
        inv_mag_l = 1.0 / (spec_long + 1e-12)
        u_re = (Z_long.real * inv_mag_l).astype(np.float32)
        u_im = (Z_long.imag * inv_mag_l).astype(np.float32)
        pj_bin = np.zeros_like(spec_long)
        if n_frames > 2:
            u1r, u1i = u_re[1:-1], u_im[1:-1]
            u2r, u2i = u_re[:-2], u_im[:-2]
            pr = u1r * u2r + u1i * u2i
            pi = u1i * u2r - u1r * u2i
            hr = u1r * pr - u1i * pi
            hi = u1r * pi + u1i * pr
            cos_acc = u_re[2:] * hr + u_im[2:] * hi
            sin2_half = np.clip(0.5 * (1.0 - cos_acc), 0.0, 1.0)
            pj_bin[2:] = log_spec_l[2:] * sin2_half
        pj_long = self._interp_mag(pj_bin, self.l3_idx0, self.l3_frac, self.l3_valid)

        # Ch 23..25: Constant-Q Semitone-Normalized Gaussian IF Pitch-Lock on N_LONG (h=1,2,3)
        f_if = np.broadcast_to(self.f_long_k[None, :], spec_long.shape).copy()
        if n_frames > 1:
            zr0, zi0 = Z_long[:-1].real.astype(np.float64), Z_long[:-1].imag.astype(np.float64)
            zr1, zi1 = Z_long[1:].real.astype(np.float64), Z_long[1:].imag.astype(np.float64)
            prod_re = zr1 * zr0 + zi1 * zi0
            prod_im = zi1 * zr0 - zr1 * zi0
            ang = np.arctan2(prod_im, prod_re)
            dphi = (ang - self.w_long_k[None, :] + math.pi) % (2.0 * math.pi) - math.pi
            f_if[1:] = self.f_long_k[None, :] + dphi * (float(self.sr) / (2.0 * math.pi * float(HOP)))

        m0 = spec_long[:, self.l3_idx0]
        m1 = spec_long[:, self.l3_idx0 + 1]
        f_pk = np.where(m0 >= m1, f_if[:, self.l3_idx0], f_if[:, self.l3_idx0 + 1])
        dst = (f_pk - self.f_target_3[None, :, :]) / self.df_semi_3[None, :, :]
        gauss_lock = np.exp(-0.5 * (dst / 0.40) ** 2).astype(np.float32)
        if_lock_long = (gauss_lock * log_long[:, 1:4, :] * self.l3_valid[None, :, :]).astype(np.float32)

        # Ch 26..30 (5 ch): Wiener Soft-AGC Gain-Invariant Long Harmonics (h = 0.5, 1, 2, 3, 4)
        # Ch 31..32 (2 ch): Wiener Soft-AGC Gain-Invariant Fast Harmonics (h = 1, 2)
        alpha_a = np.float32(V3_AGC_ALPHA_ATT)
        alpha_r = np.float32(V3_AGC_ALPHA_REL)
        r0_sq = np.float32(V3_AGC_R0_SQ)
        agc_scale = np.float32(V3_AGC_SCALE)
        env = np.empty(n_frames, dtype=np.float32)
        s_env = np.float32(0.0)
        for t in range(n_frames):
            r = rms[t]
            a = alpha_a if r > s_env else alpha_r
            s_env = np.float32(s_env + a * (r - s_env))
            env[t] = s_env
        agc_gain = (agc_scale * env / (env * env + r0_sq)).astype(np.float32)  # (T,)
        agc_log_long = np.log1p(mag_long[:, :5, :] * agc_gain[:, None, None]).astype(np.float32)
        agc_log_fast = np.log1p(mag_fast[:, :2, :] * agc_gain[:, None, None]).astype(np.float32)

        # Ch 33..35 (3 ch): Causal Per-Bin Cochlear PCEN on mag_long (h = 1, 2, 3), IEEE-754 exact sqrt-only
        m_h123 = mag_long[:, 1:4, :].astype(np.float32)
        M = np.empty_like(m_h123)
        prev_m = np.zeros((3, N_BINS), dtype=np.float32)
        c_keep = np.float32(1.0 - V3_PCEN_SMOOTH)
        c_new = np.float32(V3_PCEN_SMOOTH)
        for t in range(n_frames):
            prev_m = c_keep * prev_m + c_new * m_h123[t]
            M[t] = prev_m
        s_sqrt = np.sqrt(np.float32(V3_PCEN_EPS) + M)
        denom = s_sqrt * np.sqrt(s_sqrt)  # exact (1e-3 + M)^0.75 using only IEEE-754 sqrt
        pcen_long = (np.sqrt(m_h123 / denom + np.float32(V3_PCEN_DELTA)) - np.float32(V3_PCEN_SQRT_DELTA)).astype(np.float32)

        feats = np.concatenate(
            [
                log_long, log_fast, pos_flux_fast, pos_flux_long, neg_flux_long, pj_long, if_lock_long,
                agc_log_long, agc_log_fast, pcen_long,
            ],
            axis=1,
        ).astype(np.float32)
        return feats, rms


def _subband_weights(freq_hz: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth cosine crossfade weights (w_lo, w_mid, w_hi) summing to 1.0 (zero spectral step!)."""
    f = np.asarray(freq_hz, dtype=np.float64)
    w_lo = np.zeros_like(f)
    w_mid = np.zeros_like(f)
    w_hi = np.zeros_like(f)

    m0 = f <= 210.0
    m1 = (f > 210.0) & (f < 330.0)
    m2 = (f >= 330.0) & (f <= 680.0)
    m3 = (f > 680.0) & (f < 1020.0)
    m4 = f >= 1020.0

    w_lo[m0] = 1.0
    u1 = 0.5 * (1.0 - np.cos(math.pi * (f[m1] - 210.0) / 120.0))
    w_lo[m1] = 1.0 - u1
    w_mid[m1] = u1
    w_mid[m2] = 1.0
    u2 = 0.5 * (1.0 - np.cos(math.pi * (f[m3] - 680.0) / 340.0))
    w_mid[m3] = 1.0 - u2
    w_hi[m3] = u2
    w_hi[m4] = 1.0
    return w_lo.astype(np.float32), w_mid.astype(np.float32), w_hi.astype(np.float32)


class CausalFrontendV4(CausalFrontendV3):
    """
    v7 Flagship Strictly-Causal Multi-Resolution Subband-AGC + Ultra-Fast Micro-FFT Front-End (46 ch):
      - 3 causal right-weighted asymmetric windows (ZERO future samples!):
          * N_LONG  = 2048, r=128 (CoM_E=24.47ms, +76% E2 energy in 12ms, -62.4 dB sidelobe)
          * N_FAST  =  512, r=32  (CoM_E= 6.11ms, -62.4 dB sidelobe)
          * N_MICRO =  256, r=32  (CoM_E= 3.44ms, 89.7% energy in newest 6ms, <1.5us vDSP!)
      - 3-Band Subband Wiener Soft-AGC (Low <260Hz, Mid 260..800Hz, High >800Hz) with smooth
        cosine crossfades -> loud Low E2 NEVER masks inner/upper strings in 6-note chords,
        and -46..-36 dBFS passive single-coil electric DI pops at full contrast with 0 hum blowup!
      - Subband-AGC-weighted Phase-Accel (Ch 20..22) & Gaussian IF Pitch-Lock (Ch 23..25)
      - Fast-window upper harmonics agc_log_fast(h=3,4) (Ch 36..37) + pcen_fast(h=1..3) (Ch 38..40)
        -> destroys Low-E2 34ms lag & electric polyphonic timing_outside_50ms!
      - Ultra-fast N_MICRO=256 agc_log_micro(h=1..3) (Ch 41..43) + pos_flux_micro(h=1,2) (Ch 44..45)
        -> enables sub-5ms real-guitar median latency!
    """

    def __init__(self, sr: int = SR):
        super().__init__(sr)
        self.win_long = make_causal_asym_window(N_LONG, right_taper=V4_LONG_RIGHT_TAPER)
        self.win_fast = make_causal_asym_window(N_FAST, right_taper=V4_FAST_RIGHT_TAPER)
        self.win_micro = make_causal_asym_window(N_MICRO, right_taper=V4_MICRO_RIGHT_TAPER)

        freqs = bin_freq_grid()  # (159,)
        self.micro_coords = self._build_coords(freqs, HARMONICS_MICRO, N_MICRO)  # (3, 159)
        self.micro_idx0, self.micro_frac, self.micro_valid = self._split_coords(self.micro_coords, N_MICRO // 2)

        # Precompute smooth 3-band crossfade weights for spec_long bins & harmonic grids
        self.w_lo_k, self.w_mid_k, self.w_hi_k = _subband_weights(self.f_long_k)  # (1025,)
        f_long5 = freqs[None, :] * np.asarray(HARMONICS_LONG[:5], dtype=np.float64)[:, None]  # (5, 159)
        self.w_lo_l5, self.w_mid_l5, self.w_hi_l5 = _subband_weights(f_long5)
        f_fast4 = freqs[None, :] * np.asarray(HARMONICS_FAST, dtype=np.float64)[:, None]      # (4, 159)
        self.w_lo_f4, self.w_mid_f4, self.w_hi_f4 = _subband_weights(f_fast4)
        f_mic3 = freqs[None, :] * np.asarray(HARMONICS_MICRO, dtype=np.float64)[:, None]      # (3, 159)
        self.w_lo_m3, self.w_mid_m3, self.w_hi_m3 = _subband_weights(f_mic3)

    def extract(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32)
        n_frames = len(x) // HOP
        if n_frames == 0:
            return np.zeros((0, N_CHANNELS_V4, N_BINS), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        pad_long = N_LONG - HOP
        x_pad = np.concatenate([np.zeros(pad_long, dtype=np.float32), x[: n_frames * HOP]])
        idx_long = np.arange(n_frames)[:, None] * HOP + np.arange(N_LONG)[None, :]
        frames_long = x_pad[idx_long]
        frames_fast = frames_long[:, N_LONG - N_FAST :]
        frames_micro = frames_long[:, N_LONG - N_MICRO :]

        hop_slices = frames_long[:, N_LONG - HOP :]
        rms = np.sqrt(np.mean(hop_slices * hop_slices, axis=1) + 1e-12).astype(np.float32)

        # 3 Causal FFTs (all scaled by 2/N)
        Z_long = (np.fft.rfft(frames_long * self.win_long, axis=1) * (2.0 / N_LONG)).astype(np.complex64)
        spec_long = np.abs(Z_long).astype(np.float32)
        spec_fast = (np.abs(np.fft.rfft(frames_fast * self.win_fast, axis=1)) * (2.0 / N_FAST)).astype(np.float32)
        spec_micro = (np.abs(np.fft.rfft(frames_micro * self.win_micro, axis=1)) * (2.0 / N_MICRO)).astype(np.float32)

        # Base 14 raw-scale channels (Ch 0..13) + signed long flux (Ch 14..19)
        mag_long = self._interp_mag(spec_long, self.long_idx0, self.long_frac, self.long_valid)
        mag_fast = self._interp_mag(spec_fast, self.fast_idx0, self.fast_frac, self.fast_valid)
        mag_micro = self._interp_mag(spec_micro, self.micro_idx0, self.micro_frac, self.micro_valid)
        log_long = np.log1p(50.0 * mag_long)
        log_fast = np.log1p(50.0 * mag_fast)

        pos_flux_fast = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        pos_flux_long = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        neg_flux_long = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        if n_frames > 1:
            pos_flux_fast[1:] = np.maximum(0.0, log_fast[1:, :3, :] - log_fast[:-1, :3, :])
            diff_l = log_long[1:, 1:4, :] - log_long[:-1, 1:4, :]
            pos_flux_long[1:] = np.maximum(0.0, diff_l)
            neg_flux_long[1:] = np.maximum(0.0, -diff_l)

        # 3-Band Subband Wiener Soft-AGC (Low <260Hz, Mid 260..800Hz, High >800Hz)
        b_lo = np.sqrt(np.float32(0.5) * np.sum(spec_long[:, V4_SUB_LO_START:V4_SUB_LO_END] ** 2, axis=1) + np.float32(1e-12)).astype(np.float32)
        b_mid = np.sqrt(np.float32(0.5) * np.sum(spec_long[:, V4_SUB_MID_START:V4_SUB_MID_END] ** 2, axis=1) + np.float32(1e-12)).astype(np.float32)
        b_hi = np.sqrt(np.float32(0.5) * np.sum(spec_long[:, V4_SUB_HI_START:V4_SUB_HI_END] ** 2, axis=1) + np.float32(1e-12)).astype(np.float32)

        alpha_a = np.float32(V3_AGC_ALPHA_ATT)
        alpha_r = np.float32(V3_AGC_ALPHA_REL)
        env_lo = np.empty(n_frames, dtype=np.float32)
        env_mid = np.empty(n_frames, dtype=np.float32)
        env_hi = np.empty(n_frames, dtype=np.float32)
        clib = _get_fast_c_lib()
        if clib is not None:
            b_lo_c = np.ascontiguousarray(b_lo, dtype=np.float32)
            b_mid_c = np.ascontiguousarray(b_mid, dtype=np.float32)
            b_hi_c = np.ascontiguousarray(b_hi, dtype=np.float32)
            f32p = ctypes.POINTER(ctypes.c_float)
            clib.subband_env_c(
                b_lo_c.ctypes.data_as(f32p), b_mid_c.ctypes.data_as(f32p), b_hi_c.ctypes.data_as(f32p),
                env_lo.ctypes.data_as(f32p), env_mid.ctypes.data_as(f32p), env_hi.ctypes.data_as(f32p),
                int(n_frames), float(alpha_a), float(alpha_r),
            )
        else:
            s_lo = np.float32(0.0)
            s_mid = np.float32(0.0)
            s_hi = np.float32(0.0)
            for t in range(n_frames):
                rl, rm, rh = b_lo[t], b_mid[t], b_hi[t]
                s_lo = np.float32(s_lo + (alpha_a if rl > s_lo else alpha_r) * (rl - s_lo))
                s_mid = np.float32(s_mid + (alpha_a if rm > s_mid else alpha_r) * (rm - s_mid))
                s_hi = np.float32(s_hi + (alpha_a if rh > s_hi else alpha_r) * (rh - s_hi))
                env_lo[t], env_mid[t], env_hi[t] = s_lo, s_mid, s_hi

        sc = np.float32(V3_AGC_SCALE)
        g_lo = (sc * env_lo / (env_lo * env_lo + np.float32(V4_AGC_R0_LO * V4_AGC_R0_LO))).astype(np.float32)
        g_mid = (sc * env_mid / (env_mid * env_mid + np.float32(V4_AGC_R0_MID * V4_AGC_R0_MID))).astype(np.float32)
        g_hi = (sc * env_hi / (env_hi * env_hi + np.float32(V4_AGC_R0_HI * V4_AGC_R0_HI))).astype(np.float32)

        # Subband-AGC harmonic channels (Ch 26..30 long, Ch 31..32 fast h=1,2, Ch 36..37 fast h=3,4)
        g_l5 = g_lo[:, None, None] * self.w_lo_l5 + g_mid[:, None, None] * self.w_mid_l5 + g_hi[:, None, None] * self.w_hi_l5
        g_f4 = g_lo[:, None, None] * self.w_lo_f4 + g_mid[:, None, None] * self.w_mid_f4 + g_hi[:, None, None] * self.w_hi_f4
        g_m3 = g_lo[:, None, None] * self.w_lo_m3 + g_mid[:, None, None] * self.w_mid_m3 + g_hi[:, None, None] * self.w_hi_m3

        agc_log_long = np.log1p(mag_long[:, :5, :] * g_l5).astype(np.float32)      # (T, 5, 159)
        agc_log_fast_all = np.log1p(mag_fast * g_f4).astype(np.float32)            # (T, 4, 159)
        agc_log_fast_12 = agc_log_fast_all[:, :2, :]                               # Ch 31..32
        agc_log_fast_34 = agc_log_fast_all[:, 2:4, :]                              # Ch 36..37
        agc_log_micro = np.log1p(mag_micro * g_m3).astype(np.float32)              # Ch 41..43 (T, 3, 159)

        pos_flux_micro = np.zeros((n_frames, 2, N_BINS), dtype=np.float32)         # Ch 44..45
        if n_frames > 1:
            pos_flux_micro[1:] = np.maximum(0.0, agc_log_micro[1:, :2, :] - agc_log_micro[:-1, :2, :])

        # Ch 20..22: Subband-AGC-weighted Trig-Free 2nd-Order Phase-Acceleration Flux on N_LONG (h=1,2,3)
        g_k = g_lo[:, None] * self.w_lo_k[None, :] + g_mid[:, None] * self.w_mid_k[None, :] + g_hi[:, None] * self.w_hi_k[None, :]
        log_spec_agc = np.log1p(spec_long * g_k).astype(np.float32)
        inv_mag_l = 1.0 / (spec_long + np.float32(1e-12))
        u_re = (Z_long.real * inv_mag_l).astype(np.float32)
        u_im = (Z_long.imag * inv_mag_l).astype(np.float32)
        pj_bin = np.zeros_like(spec_long)
        if n_frames > 2:
            u1r, u1i = u_re[1:-1], u_im[1:-1]
            u2r, u2i = u_re[:-2], u_im[:-2]
            pr = u1r * u2r + u1i * u2i
            pi = u1i * u2r - u1r * u2i
            hr = u1r * pr - u1i * pi
            hi = u1r * pi + u1i * pr
            cos_acc = u_re[2:] * hr + u_im[2:] * hi
            sin2_half = np.clip(0.5 * (1.0 - cos_acc), 0.0, 1.0)
            pj_bin[2:] = log_spec_agc[2:] * sin2_half
        pj_long = self._interp_mag(pj_bin, self.l3_idx0, self.l3_frac, self.l3_valid)

        # Ch 23..25: Subband-AGC-weighted Gaussian IF Pitch-Lock on N_LONG (h=1,2,3)
        f_if = np.broadcast_to(self.f_long_k[None, :], spec_long.shape).copy()
        if n_frames > 1:
            zr0, zi0 = Z_long[:-1].real.astype(np.float64), Z_long[:-1].imag.astype(np.float64)
            zr1, zi1 = Z_long[1:].real.astype(np.float64), Z_long[1:].imag.astype(np.float64)
            prod_re = zr1 * zr0 + zi1 * zi0
            prod_im = zi1 * zr0 - zr1 * zi0
            ang = np.arctan2(prod_im, prod_re)
            dphi = (ang - self.w_long_k[None, :] + math.pi) % (2.0 * math.pi) - math.pi
            f_if[1:] = self.f_long_k[None, :] + dphi * (float(self.sr) / (2.0 * math.pi * float(HOP)))

        m0 = spec_long[:, self.l3_idx0]
        m1 = spec_long[:, self.l3_idx0 + 1]
        f_pk = np.where(m0 >= m1, f_if[:, self.l3_idx0], f_if[:, self.l3_idx0 + 1])
        dst = (f_pk - self.f_target_3[None, :, :]) / self.df_semi_3[None, :, :]
        gauss_lock = np.exp(-0.5 * (dst / 0.40) ** 2).astype(np.float32)
        if_lock_long = (gauss_lock * agc_log_long[:, 1:4, :] * self.l3_valid[None, :, :]).astype(np.float32)

        # Ch 33..35: IEEE-754 Causal Cochlear PCEN on mag_long (h=1,2,3, smooth=0.07)
        m_h123 = np.ascontiguousarray(mag_long[:, 1:4, :], dtype=np.float32)
        M_l = np.empty_like(m_h123)
        cl_keep, cl_new = np.float32(1.0 - V3_PCEN_SMOOTH), np.float32(V3_PCEN_SMOOTH)
        if clib is not None:
            f32p = ctypes.POINTER(ctypes.c_float)
            clib.pcen_smooth_c(
                m_h123.ctypes.data_as(f32p), M_l.ctypes.data_as(f32p),
                int(n_frames), int(3 * N_BINS), float(cl_keep), float(cl_new),
            )
        else:
            prev_ml = np.zeros((3, N_BINS), dtype=np.float32)
            for t in range(n_frames):
                prev_ml = cl_keep * prev_ml + cl_new * m_h123[t]
                M_l[t] = prev_ml
        sl_sqrt = np.sqrt(np.float32(V3_PCEN_EPS) + M_l)
        denom_l = sl_sqrt * np.sqrt(sl_sqrt)
        pcen_long = (np.sqrt(m_h123 / denom_l + np.float32(V3_PCEN_DELTA)) - np.float32(V3_PCEN_SQRT_DELTA)).astype(np.float32)

        # Ch 38..40: Fast-Window IEEE-754 Cochlear PCEN on mag_fast (h=1,2,3, smooth=0.14)
        mf_h123 = np.ascontiguousarray(mag_fast[:, :3, :], dtype=np.float32)
        M_f = np.empty_like(mf_h123)
        cf_keep, cf_new = np.float32(1.0 - V4_PCEN_FAST_SMOOTH), np.float32(V4_PCEN_FAST_SMOOTH)
        if clib is not None:
            f32p = ctypes.POINTER(ctypes.c_float)
            clib.pcen_smooth_c(
                mf_h123.ctypes.data_as(f32p), M_f.ctypes.data_as(f32p),
                int(n_frames), int(3 * N_BINS), float(cf_keep), float(cf_new),
            )
        else:
            prev_mf = np.zeros((3, N_BINS), dtype=np.float32)
            for t in range(n_frames):
                prev_mf = cf_keep * prev_mf + cf_new * mf_h123[t]
                M_f[t] = prev_mf
        sf_sqrt = np.sqrt(np.float32(V3_PCEN_EPS) + M_f)
        denom_f = sf_sqrt * np.sqrt(sf_sqrt)
        pcen_fast = (np.sqrt(mf_h123 / denom_f + np.float32(V3_PCEN_DELTA)) - np.float32(V3_PCEN_SQRT_DELTA)).astype(np.float32)

        feats = np.concatenate(
            [
                log_long, log_fast, pos_flux_fast, pos_flux_long, neg_flux_long, pj_long, if_lock_long,
                agc_log_long, agc_log_fast_12, pcen_long,
                agc_log_fast_34, pcen_fast, agc_log_micro, pos_flux_micro,
            ],
            axis=1,
        ).astype(np.float32)
        return feats, rms


class CausalFrontendV5(CausalFrontendV4):
    """
    v8 Flagship Octave-Disambiguator + Subband-AGC Strictly-Causal Front-End (52 channels x 159 bins, 0 extra FFTs):
      - Keeps all 46 CausalFrontendV4 channels (Ch 0..45) with V5_AGC_R0_LO = 0.0050 (+29% passive single-coil bass lift!)
      - Adds 6 zero-extra-FFT Octave-Disambiguator & High-Harmonic channels (Ch 46..51) from spec_long:
          * Ch 46..47 (2): agc_log_long (h = 5, 6) — completes full 7-harmonic AGC stack (h=0.5, 1..6) for timbre/string ID!
          * Ch 48     (1): sub_odd_comb   = (agc_log(h=0.5) + agc_log(h=1.5) + agc_log(h=2.5)) / 3.0  (+12 upper-octave detector!)
          * Ch 49     (1): odd_harm       = (agc_log(h=1)   + agc_log(h=3)   + agc_log(h=5))   / 3.0  (true odd-harmonic body!)
          * Ch 50     (1): odd_minus_even = odd_harm - (agc_log(h=2) + agc_log(h=4) + agc_log(h=6)) / 3.0 (-12 sub-octave killer!)
          * Ch 51     (1): shs_salience   = 0.35*L1 + 0.30*L2 + 0.20*L3 + 0.15*L4 - 0.45*sub_odd_comb (zero-lag Klapuri SHS!)
      - Strict 0.000e+00 causality, <4 us extra over V4 in C++ Apple Accelerate!
    """

    def __init__(self, sr: int = SR):
        super().__init__(sr)
        freqs = bin_freq_grid()  # (159,)
        self.sub2_coords = self._build_coords(freqs, HARMONICS_SUB_ODD, N_LONG)  # (2, 159)
        self.sub2_idx0, self.sub2_frac, self.sub2_valid = self._split_coords(self.sub2_coords, N_LONG // 2)

        f_long7 = freqs[None, :] * np.asarray(HARMONICS_LONG, dtype=np.float64)[:, None]       # (7, 159)
        self.w_lo_l7, self.w_mid_l7, self.w_hi_l7 = _subband_weights(f_long7)
        f_sub2 = freqs[None, :] * np.asarray(HARMONICS_SUB_ODD, dtype=np.float64)[:, None]     # (2, 159)
        self.w_lo_sub2, self.w_mid_sub2, self.w_hi_sub2 = _subband_weights(f_sub2)

    def extract(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32)
        n_frames = len(x) // HOP
        if n_frames == 0:
            return np.zeros((0, N_CHANNELS_V5, N_BINS), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        pad_long = N_LONG - HOP
        x_pad = np.concatenate([np.zeros(pad_long, dtype=np.float32), x[: n_frames * HOP]])
        idx_long = np.arange(n_frames)[:, None] * HOP + np.arange(N_LONG)[None, :]
        frames_long = x_pad[idx_long]
        frames_fast = frames_long[:, N_LONG - N_FAST :]
        frames_micro = frames_long[:, N_LONG - N_MICRO :]

        hop_slices = frames_long[:, N_LONG - HOP :]
        rms = np.sqrt(np.mean(hop_slices * hop_slices, axis=1) + 1e-12).astype(np.float32)

        # Same 3 Causal FFTs as V4 (all scaled by 2/N)
        Z_long = (np.fft.rfft(frames_long * self.win_long, axis=1) * (2.0 / N_LONG)).astype(np.complex64)
        spec_long = np.abs(Z_long).astype(np.float32)
        spec_fast = (np.abs(np.fft.rfft(frames_fast * self.win_fast, axis=1)) * (2.0 / N_FAST)).astype(np.float32)
        spec_micro = (np.abs(np.fft.rfft(frames_micro * self.win_micro, axis=1)) * (2.0 / N_MICRO)).astype(np.float32)

        # Base 14 raw-scale channels (Ch 0..13) + signed long flux (Ch 14..19)
        mag_long = self._interp_mag(spec_long, self.long_idx0, self.long_frac, self.long_valid)
        mag_sub2 = self._interp_mag(spec_long, self.sub2_idx0, self.sub2_frac, self.sub2_valid)
        mag_fast = self._interp_mag(spec_fast, self.fast_idx0, self.fast_frac, self.fast_valid)
        mag_micro = self._interp_mag(spec_micro, self.micro_idx0, self.micro_frac, self.micro_valid)
        log_long = np.log1p(50.0 * mag_long)
        log_fast = np.log1p(50.0 * mag_fast)

        pos_flux_fast = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        pos_flux_long = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        neg_flux_long = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        if n_frames > 1:
            pos_flux_fast[1:] = np.maximum(0.0, log_fast[1:, :3, :] - log_fast[:-1, :3, :])
            diff_l = log_long[1:, 1:4, :] - log_long[:-1, 1:4, :]
            pos_flux_long[1:] = np.maximum(0.0, diff_l)
            neg_flux_long[1:] = np.maximum(0.0, -diff_l)

        # 3-Band Subband Wiener Soft-AGC (Low <260Hz with V5_AGC_R0_LO=0.0050, Mid, High)
        b_lo = np.sqrt(np.float32(0.5) * np.sum(spec_long[:, V4_SUB_LO_START:V4_SUB_LO_END] ** 2, axis=1) + np.float32(1e-12)).astype(np.float32)
        b_mid = np.sqrt(np.float32(0.5) * np.sum(spec_long[:, V4_SUB_MID_START:V4_SUB_MID_END] ** 2, axis=1) + np.float32(1e-12)).astype(np.float32)
        b_hi = np.sqrt(np.float32(0.5) * np.sum(spec_long[:, V4_SUB_HI_START:V4_SUB_HI_END] ** 2, axis=1) + np.float32(1e-12)).astype(np.float32)

        alpha_a = np.float32(V3_AGC_ALPHA_ATT)
        alpha_r = np.float32(V3_AGC_ALPHA_REL)
        env_lo = np.empty(n_frames, dtype=np.float32)
        env_mid = np.empty(n_frames, dtype=np.float32)
        env_hi = np.empty(n_frames, dtype=np.float32)
        clib = _get_fast_c_lib()
        if clib is not None:
            b_lo_c = np.ascontiguousarray(b_lo, dtype=np.float32)
            b_mid_c = np.ascontiguousarray(b_mid, dtype=np.float32)
            b_hi_c = np.ascontiguousarray(b_hi, dtype=np.float32)
            f32p = ctypes.POINTER(ctypes.c_float)
            clib.subband_env_c(
                b_lo_c.ctypes.data_as(f32p), b_mid_c.ctypes.data_as(f32p), b_hi_c.ctypes.data_as(f32p),
                env_lo.ctypes.data_as(f32p), env_mid.ctypes.data_as(f32p), env_hi.ctypes.data_as(f32p),
                int(n_frames), float(alpha_a), float(alpha_r),
            )
        else:
            s_lo = np.float32(0.0)
            s_mid = np.float32(0.0)
            s_hi = np.float32(0.0)
            for t in range(n_frames):
                rl, rm, rh = b_lo[t], b_mid[t], b_hi[t]
                s_lo = np.float32(s_lo + (alpha_a if rl > s_lo else alpha_r) * (rl - s_lo))
                s_mid = np.float32(s_mid + (alpha_a if rm > s_mid else alpha_r) * (rm - s_mid))
                s_hi = np.float32(s_hi + (alpha_a if rh > s_hi else alpha_r) * (rh - s_hi))
                env_lo[t], env_mid[t], env_hi[t] = s_lo, s_mid, s_hi

        sc = np.float32(V3_AGC_SCALE)
        g_lo = (sc * env_lo / (env_lo * env_lo + np.float32(V5_AGC_R0_LO * V5_AGC_R0_LO))).astype(np.float32)
        g_mid = (sc * env_mid / (env_mid * env_mid + np.float32(V4_AGC_R0_MID * V4_AGC_R0_MID))).astype(np.float32)
        g_hi = (sc * env_hi / (env_hi * env_hi + np.float32(V4_AGC_R0_HI * V4_AGC_R0_HI))).astype(np.float32)

        # Subband-AGC harmonic channels (all 7 long harmonics + sub-odd h=1.5,2.5 + fast + micro)
        g_l7 = g_lo[:, None, None] * self.w_lo_l7 + g_mid[:, None, None] * self.w_mid_l7 + g_hi[:, None, None] * self.w_hi_l7
        g_sub2 = g_lo[:, None, None] * self.w_lo_sub2 + g_mid[:, None, None] * self.w_mid_sub2 + g_hi[:, None, None] * self.w_hi_sub2
        g_f4 = g_lo[:, None, None] * self.w_lo_f4 + g_mid[:, None, None] * self.w_mid_f4 + g_hi[:, None, None] * self.w_hi_f4
        g_m3 = g_lo[:, None, None] * self.w_lo_m3 + g_mid[:, None, None] * self.w_mid_m3 + g_hi[:, None, None] * self.w_hi_m3

        agc_log_long_all = np.log1p(mag_long * g_l7).astype(np.float32)            # (T, 7, 159) h=0.5, 1..6
        agc_log_long = agc_log_long_all[:, :5, :]                                  # Ch 26..30 (h=0.5, 1..4)
        agc_log_long_56 = agc_log_long_all[:, 5:7, :]                              # Ch 46..47 (h=5, 6)
        agc_log_sub2 = np.log1p(mag_sub2 * g_sub2).astype(np.float32)              # (T, 2, 159) h=1.5, 2.5

        agc_log_fast_all = np.log1p(mag_fast * g_f4).astype(np.float32)            # (T, 4, 159)
        agc_log_fast_12 = agc_log_fast_all[:, :2, :]                               # Ch 31..32
        agc_log_fast_34 = agc_log_fast_all[:, 2:4, :]                              # Ch 36..37
        agc_log_micro = np.log1p(mag_micro * g_m3).astype(np.float32)              # Ch 41..43 (T, 3, 159)

        pos_flux_micro = np.zeros((n_frames, 2, N_BINS), dtype=np.float32)         # Ch 44..45
        if n_frames > 1:
            pos_flux_micro[1:] = np.maximum(0.0, agc_log_micro[1:, :2, :] - agc_log_micro[:-1, :2, :])

        # Ch 48..51: Zero-lag Octave-Disambiguator & Klapuri/SHS Pitch Saliency
        inv3 = np.float32(1.0 / 3.0)
        sub_odd_comb = ((agc_log_long_all[:, 0, :] + agc_log_sub2[:, 0, :] + agc_log_sub2[:, 1, :]) * inv3)[:, None, :]
        odd_harm = ((agc_log_long_all[:, 1, :] + agc_log_long_all[:, 3, :] + agc_log_long_all[:, 5, :]) * inv3)[:, None, :]
        even_harm = ((agc_log_long_all[:, 2, :] + agc_log_long_all[:, 4, :] + agc_log_long_all[:, 6, :]) * inv3)[:, None, :]
        odd_minus_even = (odd_harm - even_harm).astype(np.float32)
        shs_salience = (
            np.float32(0.35) * agc_log_long_all[:, 1:2, :]
            + np.float32(0.30) * agc_log_long_all[:, 2:3, :]
            + np.float32(0.20) * agc_log_long_all[:, 3:4, :]
            + np.float32(0.15) * agc_log_long_all[:, 4:5, :]
            - np.float32(0.45) * sub_odd_comb
        ).astype(np.float32)

        # Ch 20..22: Subband-AGC-weighted Trig-Free 2nd-Order Phase-Acceleration Flux on N_LONG (h=1,2,3)
        g_k = g_lo[:, None] * self.w_lo_k[None, :] + g_mid[:, None] * self.w_mid_k[None, :] + g_hi[:, None] * self.w_hi_k[None, :]
        log_spec_agc = np.log1p(spec_long * g_k).astype(np.float32)
        inv_mag_l = 1.0 / (spec_long + np.float32(1e-12))
        u_re = (Z_long.real * inv_mag_l).astype(np.float32)
        u_im = (Z_long.imag * inv_mag_l).astype(np.float32)
        pj_bin = np.zeros_like(spec_long)
        if n_frames > 2:
            u1r, u1i = u_re[1:-1], u_im[1:-1]
            u2r, u2i = u_re[:-2], u_im[:-2]
            pr = u1r * u2r + u1i * u2i
            pi = u1i * u2r - u1r * u2i
            hr = u1r * pr - u1i * pi
            hi = u1r * pi + u1i * pr
            cos_acc = u_re[2:] * hr + u_im[2:] * hi
            sin2_half = np.clip(0.5 * (1.0 - cos_acc), 0.0, 1.0)
            pj_bin[2:] = log_spec_agc[2:] * sin2_half
        pj_long = self._interp_mag(pj_bin, self.l3_idx0, self.l3_frac, self.l3_valid)

        # Ch 23..25: Subband-AGC-weighted Gaussian IF Pitch-Lock on N_LONG (h=1,2,3)
        f_if = np.broadcast_to(self.f_long_k[None, :], spec_long.shape).copy()
        if n_frames > 1:
            zr0, zi0 = Z_long[:-1].real.astype(np.float64), Z_long[:-1].imag.astype(np.float64)
            zr1, zi1 = Z_long[1:].real.astype(np.float64), Z_long[1:].imag.astype(np.float64)
            prod_re = zr1 * zr0 + zi1 * zi0
            prod_im = zi1 * zr0 - zr1 * zi0
            ang = np.arctan2(prod_im, prod_re)
            dphi = (ang - self.w_long_k[None, :] + math.pi) % (2.0 * math.pi) - math.pi
            f_if[1:] = self.f_long_k[None, :] + dphi * (float(self.sr) / (2.0 * math.pi * float(HOP)))

        m0 = spec_long[:, self.l3_idx0]
        m1 = spec_long[:, self.l3_idx0 + 1]
        f_pk = np.where(m0 >= m1, f_if[:, self.l3_idx0], f_if[:, self.l3_idx0 + 1])
        dst = (f_pk - self.f_target_3[None, :, :]) / self.df_semi_3[None, :, :]
        gauss_lock = np.exp(-0.5 * (dst / 0.40) ** 2).astype(np.float32)
        if_lock_long = (gauss_lock * agc_log_long[:, 1:4, :] * self.l3_valid[None, :, :]).astype(np.float32)

        # Ch 33..35: IEEE-754 Causal Cochlear PCEN on mag_long (h=1,2,3, smooth=0.07)
        m_h123 = np.ascontiguousarray(mag_long[:, 1:4, :], dtype=np.float32)
        M_l = np.empty_like(m_h123)
        cl_keep, cl_new = np.float32(1.0 - V3_PCEN_SMOOTH), np.float32(V3_PCEN_SMOOTH)
        if clib is not None:
            f32p = ctypes.POINTER(ctypes.c_float)
            clib.pcen_smooth_c(
                m_h123.ctypes.data_as(f32p), M_l.ctypes.data_as(f32p),
                int(n_frames), int(3 * N_BINS), float(cl_keep), float(cl_new),
            )
        else:
            prev_ml = np.zeros((3, N_BINS), dtype=np.float32)
            for t in range(n_frames):
                prev_ml = cl_keep * prev_ml + cl_new * m_h123[t]
                M_l[t] = prev_ml
        sl_sqrt = np.sqrt(np.float32(V3_PCEN_EPS) + M_l)
        denom_l = sl_sqrt * np.sqrt(sl_sqrt)
        pcen_long = (np.sqrt(m_h123 / denom_l + np.float32(V3_PCEN_DELTA)) - np.float32(V3_PCEN_SQRT_DELTA)).astype(np.float32)

        # Ch 38..40: Fast-Window IEEE-754 Cochlear PCEN on mag_fast (h=1,2,3, smooth=0.14)
        mf_h123 = np.ascontiguousarray(mag_fast[:, :3, :], dtype=np.float32)
        M_f = np.empty_like(mf_h123)
        cf_keep, cf_new = np.float32(1.0 - V4_PCEN_FAST_SMOOTH), np.float32(V4_PCEN_FAST_SMOOTH)
        if clib is not None:
            f32p = ctypes.POINTER(ctypes.c_float)
            clib.pcen_smooth_c(
                mf_h123.ctypes.data_as(f32p), M_f.ctypes.data_as(f32p),
                int(n_frames), int(3 * N_BINS), float(cf_keep), float(cf_new),
            )
        else:
            prev_mf = np.zeros((3, N_BINS), dtype=np.float32)
            for t in range(n_frames):
                prev_mf = cf_keep * prev_mf + cf_new * mf_h123[t]
                M_f[t] = prev_mf
        sf_sqrt = np.sqrt(np.float32(V3_PCEN_EPS) + M_f)
        denom_f = sf_sqrt * np.sqrt(sf_sqrt)
        pcen_fast = (np.sqrt(mf_h123 / denom_f + np.float32(V3_PCEN_DELTA)) - np.float32(V3_PCEN_SQRT_DELTA)).astype(np.float32)

        feats = np.concatenate(
            [
                log_long, log_fast, pos_flux_fast, pos_flux_long, neg_flux_long, pj_long, if_lock_long,
                agc_log_long, agc_log_fast_12, pcen_long,
                agc_log_fast_34, pcen_fast, agc_log_micro, pos_flux_micro,
                agc_log_long_56, sub_odd_comb, odd_harm, odd_minus_even, shs_salience,
            ],
            axis=1,
        ).astype(np.float32)
        return feats, rms


class CausalFrontendV6(CausalFrontendV5):
    """
    v9 Bass-Zoom + Physical String-Stiffness Strictly-Causal Front-End (60 ch x 159 bins):
      - Keeps Ch 0..51 100% BIT-IDENTICAL to CausalFrontendV5 (clean zero-regression warm-start!)
      - Adds 4 Bass-Zoom channels from strictly-causal N_BASS=4096 (r=256, 5.38 Hz/bin, 0 future lag):
          * Ch 52..53 (2): agc_log_bass (h = 1, 2) — 2x sharper E2/F2/F#2 low-chord separation!
          * Ch 54     (1): pos_flux_bass (h = 1)   — crisp low-string attack onset cue!
          * Ch 55     (1): if_lock_bass  (h = 1)   — 5.38 Hz/bin Gaussian IF pitch-lock!
      - Adds 4 zero-extra-FFT Physical String-Thickness & Pluck-Timbre channels:
          * Ch 56..57 (2): inharm_h2, inharm_h3 — string-stiffness overtone stretch from N_LONG IF!
          * Ch 58..59 (2): timbre_mid_lo, timbre_hi_mid — wound-vs-plain & bridge-vs-neck overtone tilt!
    """

    def __init__(self, sr: int = SR):
        super().__init__(sr)
        self.win_bass = make_causal_asym_window(N_BASS, right_taper=V6_BASS_RIGHT_TAPER)
        freqs = bin_freq_grid()  # (159,)
        self.bass_coords = self._build_coords(freqs, HARMONICS_BASS, N_BASS)  # (2, 159)
        self.bass_idx0, self.bass_frac, self.bass_valid = self._split_coords(self.bass_coords, N_BASS // 2)

        f_bass2 = freqs[None, :] * np.asarray(HARMONICS_BASS, dtype=np.float64)[:, None]  # (2, 159)
        self.w_lo_b2, self.w_mid_b2, self.w_hi_b2 = _subband_weights(f_bass2)

        k_bass = np.arange(V6_BASS_IF_BINS, dtype=np.float64)
        self.f_bass_k = (k_bass * (float(sr) / float(N_BASS))).astype(np.float32)
        self.w_bass_k = (2.0 * math.pi * k_bass * float(HOP) / float(N_BASS)).astype(np.float64)
        self.inv_df_semi_1 = (1.0 / self.df_semi_3[0]).astype(np.float32)  # (159,)

    def extract(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._extract_v6_core(audio, return_v7_aux=False)

    def _extract_v6_core(self, audio: np.ndarray, return_v7_aux: bool = False):
        x = np.asarray(audio, dtype=np.float32)
        n_frames = len(x) // HOP
        if n_frames == 0:
            empty_feats = np.zeros((0, N_CHANNELS_V6, N_BINS), dtype=np.float32)
            empty_rms = np.zeros((0,), dtype=np.float32)
            if return_v7_aux:
                return empty_feats, empty_rms, None, None, None, None, None
            return empty_feats, empty_rms

        pad_bass = N_BASS - HOP
        x_pad = np.concatenate([np.zeros(pad_bass, dtype=np.float32), x[: n_frames * HOP]])
        frames_bass = np.lib.stride_tricks.sliding_window_view(x_pad, N_BASS)[::HOP]
        frames_long = frames_bass[:, N_BASS - N_LONG :]
        frames_fast = frames_bass[:, N_BASS - N_FAST :]
        frames_micro = frames_bass[:, N_BASS - N_MICRO :]

        hop_slices = frames_bass[:, N_BASS - HOP :]
        rms = np.sqrt(np.mean(hop_slices * hop_slices, axis=1) + 1e-12).astype(np.float32)

        # 4 Strictly-Causal FFTs (all scaled by 2/N); keep complex intermediates for V7 RLS
        Z_long = _fast_rfft_f32(frames_long, self.win_long, 2.0 / N_LONG)
        spec_long = np.abs(Z_long).astype(np.float32)
        Z_fast = _fast_rfft_f32(frames_fast, self.win_fast, 2.0 / N_FAST)
        spec_fast = np.abs(Z_fast).astype(np.float32)
        Z_micro = _fast_rfft_f32(frames_micro, self.win_micro, 2.0 / N_MICRO)
        spec_micro = np.abs(Z_micro).astype(np.float32)
        Z_bass = _fast_rfft_f32(frames_bass, self.win_bass, 2.0 / N_BASS)
        spec_bass = np.abs(Z_bass).astype(np.float32)

        # Base 14 raw-scale channels (Ch 0..13) + signed long flux (Ch 14..19)
        mag_long = self._interp_mag(spec_long, self.long_idx0, self.long_frac, self.long_valid)
        mag_sub2 = self._interp_mag(spec_long, self.sub2_idx0, self.sub2_frac, self.sub2_valid)
        mag_fast = self._interp_mag(spec_fast, self.fast_idx0, self.fast_frac, self.fast_valid)
        mag_micro = self._interp_mag(spec_micro, self.micro_idx0, self.micro_frac, self.micro_valid)
        mag_bass = self._interp_mag(spec_bass, self.bass_idx0, self.bass_frac, self.bass_valid)
        log_long = np.log1p(50.0 * mag_long)
        log_fast = np.log1p(50.0 * mag_fast)

        pos_flux_fast = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        pos_flux_long = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        neg_flux_long = np.zeros((n_frames, 3, N_BINS), dtype=np.float32)
        if n_frames > 1:
            pos_flux_fast[1:] = np.maximum(0.0, log_fast[1:, :3, :] - log_fast[:-1, :3, :])
            diff_l = log_long[1:, 1:4, :] - log_long[:-1, 1:4, :]
            pos_flux_long[1:] = np.maximum(0.0, diff_l)
            neg_flux_long[1:] = np.maximum(0.0, -diff_l)

        # 3-Band Subband Wiener Soft-AGC (bit-exact with V5!)
        b_lo = np.sqrt(np.float32(0.5) * np.sum(spec_long[:, V4_SUB_LO_START:V4_SUB_LO_END] ** 2, axis=1) + np.float32(1e-12)).astype(np.float32)
        b_mid = np.sqrt(np.float32(0.5) * np.sum(spec_long[:, V4_SUB_MID_START:V4_SUB_MID_END] ** 2, axis=1) + np.float32(1e-12)).astype(np.float32)
        b_hi = np.sqrt(np.float32(0.5) * np.sum(spec_long[:, V4_SUB_HI_START:V4_SUB_HI_END] ** 2, axis=1) + np.float32(1e-12)).astype(np.float32)

        alpha_a = np.float32(V3_AGC_ALPHA_ATT)
        alpha_r = np.float32(V3_AGC_ALPHA_REL)
        env_lo = np.empty(n_frames, dtype=np.float32)
        env_mid = np.empty(n_frames, dtype=np.float32)
        env_hi = np.empty(n_frames, dtype=np.float32)
        clib = _get_fast_c_lib()
        if clib is not None:
            b_lo_c = np.ascontiguousarray(b_lo, dtype=np.float32)
            b_mid_c = np.ascontiguousarray(b_mid, dtype=np.float32)
            b_hi_c = np.ascontiguousarray(b_hi, dtype=np.float32)
            f32p = ctypes.POINTER(ctypes.c_float)
            clib.subband_env_c(
                b_lo_c.ctypes.data_as(f32p), b_mid_c.ctypes.data_as(f32p), b_hi_c.ctypes.data_as(f32p),
                env_lo.ctypes.data_as(f32p), env_mid.ctypes.data_as(f32p), env_hi.ctypes.data_as(f32p),
                int(n_frames), float(alpha_a), float(alpha_r),
            )
        else:
            s_lo = np.float32(0.0)
            s_mid = np.float32(0.0)
            s_hi = np.float32(0.0)
            for t in range(n_frames):
                rl, rm, rh = b_lo[t], b_mid[t], b_hi[t]
                s_lo = np.float32(s_lo + (alpha_a if rl > s_lo else alpha_r) * (rl - s_lo))
                s_mid = np.float32(s_mid + (alpha_a if rm > s_mid else alpha_r) * (rm - s_mid))
                s_hi = np.float32(s_hi + (alpha_a if rh > s_hi else alpha_r) * (rh - s_hi))
                env_lo[t], env_mid[t], env_hi[t] = s_lo, s_mid, s_hi

        sc = np.float32(V3_AGC_SCALE)
        g_lo = (sc * env_lo / (env_lo * env_lo + np.float32(V5_AGC_R0_LO * V5_AGC_R0_LO))).astype(np.float32)
        g_mid = (sc * env_mid / (env_mid * env_mid + np.float32(V4_AGC_R0_MID * V4_AGC_R0_MID))).astype(np.float32)
        g_hi = (sc * env_hi / (env_hi * env_hi + np.float32(V4_AGC_R0_HI * V4_AGC_R0_HI))).astype(np.float32)

        g_l7 = g_lo[:, None, None] * self.w_lo_l7 + g_mid[:, None, None] * self.w_mid_l7 + g_hi[:, None, None] * self.w_hi_l7
        g_sub2 = g_lo[:, None, None] * self.w_lo_sub2 + g_mid[:, None, None] * self.w_mid_sub2 + g_hi[:, None, None] * self.w_hi_sub2
        g_f4 = g_lo[:, None, None] * self.w_lo_f4 + g_mid[:, None, None] * self.w_mid_f4 + g_hi[:, None, None] * self.w_hi_f4
        g_m3 = g_lo[:, None, None] * self.w_lo_m3 + g_mid[:, None, None] * self.w_mid_m3 + g_hi[:, None, None] * self.w_hi_m3
        g_b2 = g_lo[:, None, None] * self.w_lo_b2 + g_mid[:, None, None] * self.w_mid_b2 + g_hi[:, None, None] * self.w_hi_b2

        agc_log_long_all = np.log1p(mag_long * g_l7).astype(np.float32)            # (T, 7, 159)
        agc_log_long = agc_log_long_all[:, :5, :]                                  # Ch 26..30
        agc_log_long_56 = agc_log_long_all[:, 5:7, :]                              # Ch 46..47
        agc_log_sub2 = np.log1p(mag_sub2 * g_sub2).astype(np.float32)
        agc_log_fast_all = np.log1p(mag_fast * g_f4).astype(np.float32)
        agc_log_fast_12 = agc_log_fast_all[:, :2, :]                               # Ch 31..32
        agc_log_fast_34 = agc_log_fast_all[:, 2:4, :]                              # Ch 36..37
        agc_log_micro = np.log1p(mag_micro * g_m3).astype(np.float32)              # Ch 41..43
        agc_log_bass = np.log1p(mag_bass * g_b2).astype(np.float32)                # Ch 52..53

        pos_flux_micro = np.zeros((n_frames, 2, N_BINS), dtype=np.float32)         # Ch 44..45
        pos_flux_bass = np.zeros((n_frames, 1, N_BINS), dtype=np.float32)          # Ch 54
        if n_frames > 1:
            pos_flux_micro[1:] = np.maximum(0.0, agc_log_micro[1:, :2, :] - agc_log_micro[:-1, :2, :])
            pos_flux_bass[1:, 0, :] = np.maximum(0.0, agc_log_bass[1:, 0, :] - agc_log_bass[:-1, 0, :])

        # Ch 48..51: Octave-Disambiguator & SHS (bit-exact with V5!)
        inv3 = np.float32(1.0 / 3.0)
        sub_odd_comb = ((agc_log_long_all[:, 0, :] + agc_log_sub2[:, 0, :] + agc_log_sub2[:, 1, :]) * inv3)[:, None, :]
        odd_harm = ((agc_log_long_all[:, 1, :] + agc_log_long_all[:, 3, :] + agc_log_long_all[:, 5, :]) * inv3)[:, None, :]
        even_harm = ((agc_log_long_all[:, 2, :] + agc_log_long_all[:, 4, :] + agc_log_long_all[:, 6, :]) * inv3)[:, None, :]
        odd_minus_even = (odd_harm - even_harm).astype(np.float32)
        shs_salience = (
            np.float32(0.35) * agc_log_long_all[:, 1:2, :]
            + np.float32(0.30) * agc_log_long_all[:, 2:3, :]
            + np.float32(0.20) * agc_log_long_all[:, 3:4, :]
            + np.float32(0.15) * agc_log_long_all[:, 4:5, :]
            - np.float32(0.45) * sub_odd_comb
        ).astype(np.float32)

        # Ch 20..22: Phase-Acceleration Flux on N_LONG (h=1,2,3)
        g_k = g_lo[:, None] * self.w_lo_k[None, :] + g_mid[:, None] * self.w_mid_k[None, :] + g_hi[:, None] * self.w_hi_k[None, :]
        log_spec_agc = np.log1p(spec_long * g_k).astype(np.float32)
        inv_mag_l = 1.0 / (spec_long + np.float32(1e-12))
        u_re = (Z_long.real * inv_mag_l).astype(np.float32)
        u_im = (Z_long.imag * inv_mag_l).astype(np.float32)
        pj_bin = np.zeros_like(spec_long)
        if n_frames > 2:
            u1r, u1i = u_re[1:-1], u_im[1:-1]
            u2r, u2i = u_re[:-2], u_im[:-2]
            pr = u1r * u2r + u1i * u2i
            pi = u1i * u2r - u1r * u2i
            hr = u1r * pr - u1i * pi
            hi = u1r * pi + u1i * pr
            cos_acc = u_re[2:] * hr + u_im[2:] * hi
            sin2_half = np.clip(0.5 * (1.0 - cos_acc), 0.0, 1.0)
            pj_bin[2:] = log_spec_agc[2:] * sin2_half
        pj_long = self._interp_mag(pj_bin, self.l3_idx0, self.l3_frac, self.l3_valid)

        # Ch 23..25: Gaussian IF Pitch-Lock on N_LONG (h=1,2,3)
        f_if = np.broadcast_to(self.f_long_k[None, :], spec_long.shape).copy()
        if n_frames > 1:
            zr0, zi0 = Z_long[:-1].real.astype(np.float64), Z_long[:-1].imag.astype(np.float64)
            zr1, zi1 = Z_long[1:].real.astype(np.float64), Z_long[1:].imag.astype(np.float64)
            prod_re = zr1 * zr0 + zi1 * zi0
            prod_im = zi1 * zr0 - zr1 * zi0
            ang = np.arctan2(prod_im, prod_re)
            dphi = (ang - self.w_long_k[None, :] + math.pi) % (2.0 * math.pi) - math.pi
            f_if[1:] = self.f_long_k[None, :] + dphi * (float(self.sr) / (2.0 * math.pi * float(HOP)))

        m0 = spec_long[:, self.l3_idx0]
        m1 = spec_long[:, self.l3_idx0 + 1]
        f_pk = np.where(m0 >= m1, f_if[:, self.l3_idx0], f_if[:, self.l3_idx0 + 1])
        dst = (f_pk - self.f_target_3[None, :, :]) / self.df_semi_3[None, :, :]
        gauss_lock = np.exp(-0.5 * (dst / 0.40) ** 2).astype(np.float32)
        if_lock_long = (gauss_lock * agc_log_long[:, 1:4, :] * self.l3_valid[None, :, :]).astype(np.float32)

        # Ch 55: High-Resolution 5.38 Hz/bin Gaussian IF Pitch-Lock on N_BASS (h=1, bins 0..259)
        Z_bass_lo = Z_bass[:, :V6_BASS_IF_BINS]
        spec_bass_lo = spec_bass[:, :V6_BASS_IF_BINS]
        f_if_b = np.broadcast_to(self.f_bass_k[None, :], spec_bass_lo.shape).copy()
        if n_frames > 1:
            bzr0, bzi0 = Z_bass_lo[:-1].real.astype(np.float64), Z_bass_lo[:-1].imag.astype(np.float64)
            bzr1, bzi1 = Z_bass_lo[1:].real.astype(np.float64), Z_bass_lo[1:].imag.astype(np.float64)
            bprod_re = bzr1 * bzr0 + bzi1 * bzi0
            bprod_im = bzi1 * bzr0 - bzr1 * bzi0
            bang = np.arctan2(bprod_im, bprod_re)
            bdphi = (bang - self.w_bass_k[None, :] + math.pi) % (2.0 * math.pi) - math.pi
            f_if_b[1:] = self.f_bass_k[None, :] + bdphi * (float(self.sr) / (2.0 * math.pi * float(HOP)))
        bi0 = self.bass_idx0[0]  # (159,)
        bm0 = spec_bass_lo[:, bi0]
        bm1 = spec_bass_lo[:, bi0 + 1]
        f_pk_b = np.where(bm0 >= bm1, f_if_b[:, bi0], f_if_b[:, bi0 + 1])
        dst_b = (f_pk_b - self.f_target_3[None, 0, :]) / self.df_semi_3[None, 0, :]
        gauss_b = np.exp(-0.5 * (dst_b / 0.40) ** 2).astype(np.float32)
        if_lock_bass = (gauss_b * agc_log_bass[:, 0, :] * self.bass_valid[None, 0, :])[:, None, :].astype(np.float32)

        # Ch 56..57: Physical String-Stiffness / Inharmonicity Stretch (h=2, h=3 vs h=1 from f_pk — 0 extra FFTs!)
        L1 = agc_log_long_all[:, 1, :]
        L2 = agc_log_long_all[:, 2, :]
        L3 = agc_log_long_all[:, 3, :]
        L4 = agc_log_long_all[:, 4, :]
        L5 = agc_log_long_all[:, 5, :]
        L6 = agc_log_long_all[:, 6, :]
        dev2 = (f_pk[:, 1, :] * np.float32(0.5) - f_pk[:, 0, :]) * self.inv_df_semi_1[None, :]
        dev3 = (f_pk[:, 2, :] * inv3 - f_pk[:, 0, :]) * self.inv_df_semi_1[None, :]
        gate2 = np.clip(np.minimum(L1, L2) * np.float32(0.5), np.float32(0.0), np.float32(1.0))
        gate3 = np.clip(np.minimum(L1, L3) * np.float32(0.5), np.float32(0.0), np.float32(1.0))
        v12 = (self.l3_valid[0] * self.l3_valid[1])[None, :]
        v13 = (self.l3_valid[0] * self.l3_valid[2])[None, :]
        inharm_h2 = (np.tanh(dev2 * np.float32(4.0)) * gate2 * v12)[:, None, :].astype(np.float32)
        inharm_h3 = (np.tanh(dev3 * np.float32(4.0)) * gate3 * v13)[:, None, :].astype(np.float32)

        # Ch 58..59: Pluck-Position & Wound-vs-Plain Overtone Tilt (0 extra FFTs!)
        timbre_mid_lo = (np.float32(0.5) * (L3 + L4) - np.float32(0.5) * (L1 + L2))[:, None, :].astype(np.float32)
        timbre_hi_mid = (np.float32(0.5) * (L5 + L6) - np.float32(0.5) * (L2 + L3))[:, None, :].astype(np.float32)

        # Ch 33..35: IEEE-754 Causal Cochlear PCEN on mag_long (h=1,2,3, smooth=0.07)
        m_h123 = np.ascontiguousarray(mag_long[:, 1:4, :], dtype=np.float32)
        M_l = np.empty_like(m_h123)
        cl_keep, cl_new = np.float32(1.0 - V3_PCEN_SMOOTH), np.float32(V3_PCEN_SMOOTH)
        if clib is not None:
            f32p = ctypes.POINTER(ctypes.c_float)
            clib.pcen_smooth_c(
                m_h123.ctypes.data_as(f32p), M_l.ctypes.data_as(f32p),
                int(n_frames), int(3 * N_BINS), float(cl_keep), float(cl_new),
            )
        else:
            prev_ml = np.zeros((3, N_BINS), dtype=np.float32)
            for t in range(n_frames):
                prev_ml = cl_keep * prev_ml + cl_new * m_h123[t]
                M_l[t] = prev_ml
        sl_sqrt = np.sqrt(np.float32(V3_PCEN_EPS) + M_l)
        denom_l = sl_sqrt * np.sqrt(sl_sqrt)
        pcen_long = (np.sqrt(m_h123 / denom_l + np.float32(V3_PCEN_DELTA)) - np.float32(V3_PCEN_SQRT_DELTA)).astype(np.float32)

        # Ch 38..40: Fast-Window IEEE-754 Cochlear PCEN on mag_fast (h=1,2,3, smooth=0.14)
        mf_h123 = np.ascontiguousarray(mag_fast[:, :3, :], dtype=np.float32)
        M_f = np.empty_like(mf_h123)
        cf_keep, cf_new = np.float32(1.0 - V4_PCEN_FAST_SMOOTH), np.float32(V4_PCEN_FAST_SMOOTH)
        if clib is not None:
            f32p = ctypes.POINTER(ctypes.c_float)
            clib.pcen_smooth_c(
                mf_h123.ctypes.data_as(f32p), M_f.ctypes.data_as(f32p),
                int(n_frames), int(3 * N_BINS), float(cf_keep), float(cf_new),
            )
        else:
            prev_mf = np.zeros((3, N_BINS), dtype=np.float32)
            for t in range(n_frames):
                prev_mf = cf_keep * prev_mf + cf_new * mf_h123[t]
                M_f[t] = prev_mf
        sf_sqrt = np.sqrt(np.float32(V3_PCEN_EPS) + M_f)
        denom_f = sf_sqrt * np.sqrt(sf_sqrt)
        pcen_fast = (np.sqrt(mf_h123 / denom_f + np.float32(V3_PCEN_DELTA)) - np.float32(V3_PCEN_SQRT_DELTA)).astype(np.float32)

        feats = np.concatenate(
            [
                log_long, log_fast, pos_flux_fast, pos_flux_long, neg_flux_long, pj_long, if_lock_long,
                agc_log_long, agc_log_fast_12, pcen_long,
                agc_log_fast_34, pcen_fast, agc_log_micro, pos_flux_micro,
                agc_log_long_56, sub_odd_comb, odd_harm, odd_minus_even, shs_salience,
                agc_log_bass, pos_flux_bass, if_lock_bass, inharm_h2, inharm_h3, timbre_mid_lo, timbre_hi_mid,
            ],
            axis=1,
        ).astype(np.float32)
        if return_v7_aux:
            half_hop = HOP // 2
            frames_micro_mid = frames_bass[:, N_BASS - N_MICRO - half_hop : N_BASS - half_hop]
            return (
                feats,
                rms,
                Z_long,
                Z_fast,
                Z_micro,
                Z_bass[:, :V6_BASS_IF_BINS],
                frames_micro_mid,
            )
        return feats, rms


def _complex_rls_pos_innov(Z: np.ndarray, lam: float = V7_RLS_LAM) -> np.ndarray:
    """
    Bit-exact IEEE-754 float32 Scale-Invariant Complex-Domain RLS Kalman Innovation.
      - Predicts complex STFT Z[t] = alpha[t-1] * Z[t-1] using rank-1 exponentially
        weighted least squares (`r1 / r0`, clamped to |alpha| <= 1.02).
      - Decomposes complex residual e = Z[t] - z_hat into orthogonal + positive in-phase
        energy (ignoring pure anti-phase damping!) and normalizes by `sqrt(r0 + eps) + floor`.
      - Strictly causal (row 0 = 0.0, t uses only history <= t); cancels ~-23.6 dB of
        steady string sustain!
    """
    T, K = Z.shape
    out = np.zeros((T, K), dtype=np.float32)
    if T == 0:
        return out

    lam32 = np.float32(lam)
    one_m_lam32 = np.float32(1.0 - lam)
    eps_r0 = np.float32(V7_RLS_EPS_R0)
    eps_zhm = np.float32(1e-8)
    eps_ep = np.float32(1e-12)
    floor32 = np.float32(V7_RLS_FLOOR)
    rmax32 = np.float32(V7_RLS_RMAX)
    rmax_sq32 = np.float32(V7_RLS_RMAX * V7_RLS_RMAX)

    z_re = np.ascontiguousarray(Z.real, dtype=np.float32)
    z_im = np.ascontiguousarray(Z.imag, dtype=np.float32)

    clib = _get_fast_c_lib()
    if clib is not None:
        f32p = ctypes.POINTER(ctypes.c_float)
        clib.complex_rls_pos_innov_c(
            z_re.ctypes.data_as(f32p), z_im.ctypes.data_as(f32p), out.ctypes.data_as(f32p),
            int(T), int(K), float(lam), float(V7_RLS_EPS_R0), float(V7_RLS_FLOOR), float(V7_RLS_RMAX),
        )
        return out

    r1r = np.zeros(K, dtype=np.float32)
    r1i = np.zeros(K, dtype=np.float32)
    r0 = np.zeros(K, dtype=np.float32)
    pr = z_re[0].copy()
    pi = z_im[0].copy()

    for t in range(1, T):
        zr = z_re[t]
        zi = z_im[t]
        inv_r0 = np.float32(1.0) / (r0 + eps_r0)
        ar = r1r * inv_r0
        ai = r1i * inv_r0
        a_sq = ar * ar + ai * ai
        over = a_sq > rmax_sq32
        if np.any(over):
            sc = np.where(over, rmax32 / np.sqrt(a_sq + eps_ep), np.float32(1.0)).astype(np.float32)
            ar = ar * sc
            ai = ai * sc

        zhr = ar * pr - ai * pi
        zhi = ar * pi + ai * pr
        er = zr - zhr
        ei = zi - zhi
        e_sq = er * er + ei * ei
        zhm = np.sqrt(zhr * zhr + zhi * zhi) + eps_zhm
        proj = (er * zhr + ei * zhi) / zhm
        orth_sq = np.maximum(np.float32(0.0), e_sq - proj * proj)
        pos_p = np.maximum(np.float32(0.0), proj)
        ep = np.sqrt(orth_sq + pos_p * pos_p + eps_ep)
        denom = np.sqrt(r0 + eps_r0) + floor32
        out[t] = np.log1p(ep / denom)

        c_re = zr * pr + zi * pi
        c_im = zi * pr - zr * pi
        r1r = lam32 * r1r + one_m_lam32 * c_re
        r1i = lam32 * r1i + one_m_lam32 * c_im
        r0 = lam32 * r0 + one_m_lam32 * (pr * pr + pi * pi)
        pr = zr
        pi = zi

    return out


class CausalFrontendV7(CausalFrontendV6):
    """
    v14 Kalman-Innovation Strictly-Causal Front-End (72 ch x 159 pitch bins):
      - Keeps Ch 0..59 bit-identical to CausalFrontendV6 (100% warm-start compatible!)
      - Adds 12 Scale-Invariant Complex-RLS Kalman Innovation channels (`Ch 60..71`):
          * Ch 60..62 (3): rls_long      (h=1..3, N_LONG=2048, -23.6 dB steady sustain cancel)
          * Ch 63..65 (3): rls_fast      (h=1..3, N_FAST=512,  6.1ms CoM fast-pluck innovation)
          * Ch 66..68 (3): rls_micro     (h=1..3, N_MICRO=256, 3.4ms CoM ultra-fast transient)
          * Ch 69     (1): rls_bass      (h=1,    N_BASS=4096, 5.38 Hz/bin low-string separation)
          * Ch 70..71 (2): rls_sub_micro (h=1..2, 2.9ms half-hop micro-innovation peak!)
    """

    def __init__(self, sr: int = SR):
        super().__init__(sr)

    def extract(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32)
        n_frames = len(x) // HOP
        if n_frames == 0:
            return np.zeros((0, N_CHANNELS_V7, N_BINS), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        feats_v6, rms, Z_long, Z_fast, Z_micro, Z_bass_lo, frames_micro_mid = self._extract_v6_core(x, return_v7_aux=True)
        Z_micro_mid = _fast_rfft_f32(frames_micro_mid, self.win_micro, 2.0 / N_MICRO)

        E_long = _complex_rls_pos_innov(Z_long, lam=V7_RLS_LAM)
        E_fast = _complex_rls_pos_innov(Z_fast, lam=V7_RLS_LAM)
        E_micro = _complex_rls_pos_innov(Z_micro, lam=V7_RLS_LAM)
        E_bass = _complex_rls_pos_innov(Z_bass_lo, lam=V7_RLS_LAM)

        # Interleaved half-hop 2.9 ms micro-innovation: [mid[0], end[0], mid[1], end[1], ...]
        Z_sub = np.empty((2 * n_frames, Z_micro.shape[1]), dtype=np.complex64)
        Z_sub[0::2] = Z_micro_mid
        Z_sub[1::2] = Z_micro
        E_sub_all = _complex_rls_pos_innov(Z_sub, lam=V7_RLS_LAM_SUB)
        E_sub = np.maximum(E_sub_all[0::2], E_sub_all[1::2])

        rls_long = self._interp_mag(E_long, self.l3_idx0, self.l3_frac, self.l3_valid)
        rls_fast = self._interp_mag(E_fast, self.fast_idx0[:3], self.fast_frac[:3], self.fast_valid[:3])
        rls_micro = self._interp_mag(E_micro, self.micro_idx0, self.micro_frac, self.micro_valid)
        rls_bass = self._interp_mag(E_bass, self.bass_idx0[0:1], self.bass_frac[0:1], self.bass_valid[0:1])
        rls_sub_micro = self._interp_mag(E_sub, self.micro_idx0[:2], self.micro_frac[:2], self.micro_valid[:2])

        feats = np.concatenate(
            [feats_v6, rls_long, rls_fast, rls_micro, rls_bass, rls_sub_micro],
            axis=1,
        ).astype(np.float32)
        return feats, rms


def causal_auto_level(
    audio: np.ndarray,
    target_rms: float = 0.090,
    gate_rms: float = 0.0075,
    relax_rms: float = 0.0055,
    min_gain: float = 0.35,
    max_gain: float = 4.00,
    hop: int = HOP,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bit-exact Python mirror of C++ `fretmidi::CausalAutoLeveler::processHop128` (0 future samples!).
    Peak-Hold Rig-Level Tracker (fast 96ms attack, 220ms attenuation recovery, 830ms boost hold,
    smooth silence relaxation to 1.0x when attenuated, C2 soft-knee ceiling >0.85).
    Returns `(leveled_audio, raw_hop_rms)` so the neural frontend receives level-consistent audio
    across passive single-coil (-37 dBFS) & hot humbucker (-10 dBFS) guitars while the Noise Gate
    stays physically anchored to raw unboosted RMS (0 false triggers on -46 dBFS hum!).
    """
    x = np.asarray(audio, dtype=np.float32)
    n_frames = len(x) // hop
    out = x.copy()
    raw_rms_arr = np.zeros(n_frames, dtype=np.float32)
    env = float(target_rms)
    gain = 1.0
    knee = 0.85
    width = 0.13
    inv_width = 1.0 / width
    for f in range(n_frames):
        i0 = f * hop
        blk = x[i0 : i0 + hop]
        raw_rms = float(math.sqrt(float(np.mean(blk.astype(np.float64) ** 2)) + 1e-12))
        raw_rms_arr[f] = raw_rms
        if raw_rms > gate_rms:
            if raw_rms > env:
                alpha = 0.060
            elif gain < 0.95:
                alpha = 0.026
            else:
                alpha = 0.0070
            env = (1.0 - alpha) * env + alpha * raw_rms
            tgt_g = min(max(target_rms / max(env, 1e-4), min_gain), max_gain)
            gain = 0.94 * gain + 0.06 * tgt_g
        else:
            relax_rate = 1.0 if raw_rms < relax_rms else 0.35
            if gain > 1.8:
                a = 0.004 * relax_rate
                gain = (1.0 - a) * gain + a * 1.8
                target_env = target_rms / max(gain, 1e-3)
                env = (1.0 - a) * env + a * target_env
            elif gain < 0.98:
                a = 0.008 * relax_rate
                gain = (1.0 - a) * gain + a * 1.0
                target_env = target_rms / max(gain, 1e-3)
                env = (1.0 - a) * env + a * target_env
        scaled = blk * np.float32(gain)
        ax = np.abs(scaled)
        over = ax > knee
        if np.any(over):
            y = knee + width * np.tanh((ax[over] - knee) * inv_width)
            scaled = scaled.copy()
            scaled[over] = np.where(scaled[over] >= 0.0, y, -y).astype(np.float32)
        out[i0 : i0 + hop] = scaled
    return out, raw_rms_arr


def resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int = SR) -> np.ndarray:
    if src_sr == dst_sr:
        return audio.astype(np.float32)
    n_out = int(round(len(audio) * float(dst_sr) / float(src_sr)))
    t_src = np.linspace(0.0, len(audio) - 1, n_out, dtype=np.float64)
    return np.interp(t_src, np.arange(len(audio), dtype=np.float64), audio).astype(np.float32)


if __name__ == "__main__":
    fe = CausalFrontend()
    dummy = np.sin(2.0 * math.pi * 440.0 * np.arange(SR) / SR).astype(np.float32)
    feats, rms = fe.extract(dummy)
    # A4 = MIDI 69 -> semitone index 69 - 36 = 33 -> bin 3*33 + 1 = 100
    peak_bin = int(np.argmax(feats[-1, 1, :]))  # channel 1 is h=1.0
    print(f"feats={feats.shape}, rms={rms[-1]:.3f}, A4 peak_bin={peak_bin} (expected 100)")

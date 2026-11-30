"""
v0 Pure-DSP Baseline Guitar-to-MIDI Tracker (Mono + Poly <= 6 voices).

Built as an honest, well-engineered classical DSP baseline to measure what pure
DSP achieves on exact ground truth before training our causal streaming neural model:
- Uses the exact same CausalFrontend (5.8 ms hop, zero future lookahead)
- Polyphonic estimation via Same-Frame Iterative Harmonic Comb Subtraction (Klapuri-style):
    1. Score every candidate pitch bin using weighted harmonic comb energy (h=1..6)
       minus subharmonic penalty (h=0.5).
    2. Pick strongest candidate pitch.
    3. Subtract its harmonic comb template from the spectrum IN THE SAME FRAME
       before picking the next note (up to 6 iterations).
- Produces (frame_prob, onset_prob, fine_prob) fed into the exact same <=6-voice MidiDecoder.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from frontend import (
    CausalFrontend, SR, HOP, MIDI_MIN, N_SEMITONES, BINS_PER_SEMITONE, N_BINS,
)
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, print_report, TrackMetrics
from synth_guitar import load_wav


# Harmonic semitone offsets (in 3-bin/semitone units) for h=1..6
HARM_OFFSETS_BINS = [0, 36, 57, 72, 84, 93]  # 0, +12, +19, +24, +28, +31 semitones
HARM_WEIGHTS = np.array([1.0, 0.90, 0.72, 0.52, 0.36, 0.25], dtype=np.float32)


def run_dsp_baseline_framewise(
    feats: np.ndarray,
    rms: np.ndarray,
    max_poly: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Causal iterative harmonic comb subtraction over CausalFrontend features.
    feats: (T, 14, 159)
      channels 0..6:  long log-mag at h = [0.5, 1, 2, 3, 4, 5, 6]
      channels 7..10: fast log-mag at h = [1, 2, 3, 4]
      channels 11..13: fast positive flux at h = [1, 2, 3]
    """
    T = feats.shape[0]
    frame_prob = np.zeros((T, N_SEMITONES), dtype=np.float32)
    onset_prob = np.zeros((T, N_SEMITONES), dtype=np.float32)
    fine_prob = np.zeros((T, N_BINS), dtype=np.float32)

    # Precompute comb weights
    w_long = HARM_WEIGHTS / float(np.sum(HARM_WEIGHTS))
    w_fast = np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float32)
    w_flux = np.array([0.45, 0.35, 0.20], dtype=np.float32)

    for t in range(T):
        if rms[t] < 0.003:
            continue

        # Work on a mutable copy of the h=1..6 log-magnitude spectrum so we can
        # subtract each detected note's partials within the same frame.
        long_h = feats[t, 1:7, :].copy()  # (6, 159)
        sub_h = feats[t, 0, :]            # (159,) h=0.5 subharmonic
        fast_h = feats[t, 7:11, :]        # (4, 159)
        flux_h = feats[t, 11:14, :]       # (3, 159)

        # Iterative harmonic subtraction (at most max_poly notes)
        residual_f1 = long_h[0].copy()  # base 159-bin spectrum at h=1

        for _ in range(max_poly):
            # Harmonic salience across all 159 fine bins
            sal_long = np.tensordot(w_long, long_h, axes=(0, 0))  # (159,)
            sal_fast = np.tensordot(w_fast, fast_h, axes=(0, 0))  # (159,)
            # Penalize candidates that have a strong subharmonic (octave-up protection!)
            sub_penalty = 0.55 * np.maximum(0.0, sub_h - 0.15)
            # Require at least some energy in h=1 OR (h=2 AND h=3) (weak-fundamental bridge pickup!)
            support = np.maximum(long_h[0], np.minimum(long_h[1], long_h[2]))
            salience = (0.65 * sal_long + 0.35 * sal_fast - sub_penalty) * (support > 0.18)

            best_bin = int(np.argmax(salience))
            best_sal = float(salience[best_bin])
            if best_sal < 0.35:
                break

            # Map salience smoothly to [0, 1] probability
            prob = float(np.clip((best_sal - 0.25) / 1.35, 0.0, 1.0))
            semi = int(np.clip((best_bin) // BINS_PER_SEMITONE, 0, N_SEMITONES - 1))

            # Populate fine contour neighborhood around detected peak
            for db in (-1, 0, 1):
                bb = best_bin + db
                if 0 <= bb < N_BINS:
                    local_ratio = float(salience[bb]) / (best_sal + 1e-6)
                    fine_prob[t, bb] = max(fine_prob[t, bb], float(np.clip(prob * local_ratio, 0.0, 1.0)))

            frame_prob[t, semi] = max(frame_prob[t, semi], prob)

            # Onset score from fast harmonic flux at this bin
            fl = float(np.dot(w_flux, flux_h[:, best_bin]))
            onset_p = float(np.clip((fl - 0.08) / 0.55, 0.0, 1.0))
            onset_prob[t, semi] = max(onset_prob[t, semi], onset_p)

            # Subtract this fundamental and its harmonics from long_h (all 6 channels)
            # so harmonics of this string CANNOT trigger ghost voices on the next iteration!
            base_amp = float(max(long_h[0, best_bin], long_h[1, best_bin]))
            for off_b in HARM_OFFSETS_BINS:
                target_b = best_bin + off_b
                if 0 <= target_b < N_BINS:
                    lo = max(0, target_b - 2)
                    hi = min(N_BINS, target_b + 3)
                    # Suppress fundamental + harmonic bins across channels
                    long_h[:, lo:hi] *= 0.12

    return frame_prob, onset_prob, fine_prob


def evaluate_dsp_on_synthetic(bench_dir: Path) -> Dict:
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    fe = CausalFrontend(SR)
    results: List[TrackMetrics] = []

    for item in manifest:
        audio, sr = load_wav(bench_dir / item["wav"])
        gt = json.loads((bench_dir / item["gt"]).read_text())
        feats, rms = fe.extract(audio)

        mode = item["mode"]
        max_p = 1 if mode == "mono" else 6
        fp, op, cp = run_dsp_baseline_framewise(feats, rms, max_poly=max_p)
        cfg = DecoderConfig(
            mode=mode,
            max_voices=max_p,
            onset_thresh=0.35,
            frame_on_thresh=0.32,
            frame_off_thresh=0.18,
            legato_frame_thresh=0.55,
        )
        pred_notes, pred_contours = decode_predictions(fp, op, cp, rms, cfg=cfg)
        m = evaluate_track(
            name=item["name"],
            ref_notes=gt["notes"],
            pred_notes=pred_notes,
            duration=gt["duration"],
            ref_contours_midi=gt.get("contours_midi"),
            pred_contours_midi=pred_contours,
        )
        results.append(m)

    return print_report("v0 Pure-DSP Baseline (Causal Harmonic Comb Subtraction) — Synthetic Suite", results)


if __name__ == "__main__":
    bench_dir = Path(__file__).resolve().parent.parent / "data" / "synthetic_bench"
    evaluate_dsp_on_synthetic(bench_dir)

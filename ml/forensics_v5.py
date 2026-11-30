"""
FretMIDI v5 Deep Error Forensics (STRICTLY VALIDATION / TRAIN-SIDE ONLY — ZERO TEST LEAKAGE!).

Hardcoded zero-leakage guard:
  - NEVER loads GuitarSet Player 05 or Guitar-TECHS P3_music!
  - Runs strictly on:
      * Guitar-TECHS P2_* validation/train-side electric DI packs (P2_chords, P2_techniques, P2_scales, ...)
      * GuitarSet Validation (Player 04, 60 tracks)
      * IDMT-SMT-Guitar Validation split (if prepared)
      * Synthetic DI benchmark (14 tracks, for controlled reference)

Measures & outputs actionable root-cause diagnostics for FretMIDI v6:
  1. Signal & Pickup Level Distribution (active RMS dBFS, noise floor, h1/(h2+h3) fundamental strength)
  2. Exact Missed-Note (FN) Root-Cause Taxonomy (noise gate vs octave sub vs timing vs re-attack vs
     low onset_prob vs low frame_prob vs decoder-blocked)
  3. Stratified Recall Breakdown (by RMS dB bucket, pitch register, polyphony, note duration,
     same-note re-attack, and per-pack / per-technique filename)
  4. Counterfactual Input-Gain Sweep (+0, +6, +12, +18 dB & RMS-matched to GuitarSet) — isolates
     amplitude/gain sensitivity from timbre/technique gaps!
  5. False Positive Taxonomy & Onset Latency Breakdown (fast 1-frame vs 2-frame vs legato trigger).
"""

from __future__ import annotations
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from frontend import CausalFrontendV2, SR, HOP, MIDI_MIN, MIDI_MAX, N_SEMITONES
from model import build_model
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, summarize_suite, _max_bipartite_matching, PredNote
from dataset_guitarset import get_guitarset_splits, parse_jams
from dataset_guitartechs import GuitarTechsCache
from train import GuitarSetCache, predict_track
from synth_guitar import load_wav

FORBIDDEN_TEST_TOKENS = ("P3_music", "p3_music", "05_")


def _assert_zero_leakage(name: str, pack: str = "") -> None:
    p_low = pack.lower()
    n_low = name.lower()
    if p_low == "p3_music" or "p3_music" in n_low:
        raise RuntimeError(
            f"ZERO-LEAKAGE VIOLATION: Refusing to run forensics on held-out Guitar-TECHS P3_music: name={name!r}, pack={pack!r}!"
        )
    if p_low != "synthetic_bench" and ("guitarset" in p_low or p_low == "") and name.startswith("05_"):
        raise RuntimeError(
            f"ZERO-LEAKAGE VIOLATION: Refusing to run forensics on held-out GuitarSet Player 05: name={name!r}, pack={pack!r}!"
        )


def _rms_to_db(rms_val: float) -> float:
    return 20.0 * math.log10(max(float(rms_val), 1e-7))


def _load_v5_model(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, CausalFrontendV2]:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch_v = int(state.get("arch_version", 3))
    c_fine = int(state.get("c_fine", 40))
    c_semi = int(state.get("c_semi", 64))
    model = build_model(arch_version=arch_v, c_fine=c_fine, c_semi=c_semi).to(device).eval()
    model.load_state_dict(state["model"])
    fe = CausalFrontendV2(SR)
    return model, fe


def _classify_technique_from_name(name: str) -> str:
    low = name.lower()
    for tag, keys in (
        ("hammer_pull_legato", ("hammer", "pull", "legato", "trill", "ho_", "po_", "_ho", "_po")),
        ("bend", ("bend", "bd")),
        ("slide", ("slide", "sl")),
        ("vibrato", ("vib",)),
        ("palm_mute", ("mute", "pm", "dead")),
        ("harmonic", ("harm", "nh", "ah")),
        ("tap", ("tap",)),
        ("chord_strum", ("chord", "strum", "arpeg")),
        ("scale_run", ("scale", "pent", "chrom", "major", "minor", "mode")),
        ("single_note", ("single", "note", "string")),
    ):
        if any(k in low for k in keys):
            return tag
    return "other"


def _predict_chunked_causal(
    model: torch.nn.Module,
    feats: np.ndarray,
    device: torch.device,
    chunk_frames: int = 2048,
    context_frames: int = 96,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact bit-identical causal chunked forward pass for CausalGuitarNetV5 (RF=63 frames < 96 overlap).
    Avoids multi-GB (T, 4, 53, 53) attention allocations on 500s Guitar-TECHS tracks -> ~20x faster!
    """
    T = feats.shape[0]
    if T <= chunk_frames:
        x_t = torch.from_numpy(feats).unsqueeze(0).to(device)
        with torch.no_grad():
            fl, ol, cl, offl = model(x_t)
        return (
            torch.sigmoid(fl[0]).cpu().numpy(),
            torch.sigmoid(ol[0]).cpu().numpy(),
            torch.sigmoid(cl[0]).cpu().numpy(),
            torch.sigmoid(offl[0]).cpu().numpy(),
        )

    fp = np.empty((T, N_SEMITONES), dtype=np.float32)
    op = np.empty((T, N_SEMITONES), dtype=np.float32)
    cp = np.empty((T, feats.shape[2]), dtype=np.float32)
    offp = np.empty((T, N_SEMITONES), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, T, chunk_frames):
            end = min(T, start + chunk_frames)
            ctx_start = max(0, start - context_frames)
            drop = start - ctx_start
            x_t = torch.from_numpy(feats[ctx_start:end]).unsqueeze(0).to(device)
            fl, ol, cl, offl = model(x_t)
            fp[start:end] = torch.sigmoid(fl[0, drop:]).cpu().numpy()
            op[start:end] = torch.sigmoid(ol[0, drop:]).cpu().numpy()
            cp[start:end] = torch.sigmoid(cl[0, drop:]).cpu().numpy()
            offp[start:end] = torch.sigmoid(offl[0, drop:]).cpu().numpy()

    return fp, op, cp, offp


def analyze_track_forensics(
    name: str,
    audio: np.ndarray,
    ref_notes: List[Dict],
    duration: float,
    model: torch.nn.Module,
    fe: CausalFrontendV2,
    device: torch.device,
    cfg: DecoderConfig,
    pack: str = "",
    gain_db: float = 0.0,
) -> Dict:
    _assert_zero_leakage(name, pack)

    if abs(gain_db) > 1e-6:
        scale = 10.0 ** (gain_db / 20.0)
        x_in = np.clip(audio * scale, -1.0, 1.0).astype(np.float32)
    else:
        x_in = audio

    feats, rms = fe.extract(x_in)
    fp, op, cp, offp = _predict_chunked_causal(model, feats, device)

    preds, _ = decode_predictions(fp, op, cp, rms, cfg=cfg, offset_prob=offp)
    metrics = evaluate_track(name, ref_notes, preds, duration)

    T = fp.shape[0]
    hop_sec = float(HOP) / float(SR)

    # Exact bipartite matching (50 ms tolerance) — mirrors evaluator.py
    onset_tol = 0.050
    adj: List[List[int]] = [[] for _ in range(len(ref_notes))]
    for i, r in enumerate(ref_notes):
        r_on = float(r["onset"])
        r_m = int(r["midi"])
        for j, p in enumerate(preds):
            if p.midi == r_m and abs(p.onset - r_on) <= onset_tol:
                adj[i].append(j)
    matched = _max_bipartite_matching(adj, len(preds))
    matched_ref = {i: j for i, j in matched}
    matched_pred = {j: i for i, j in matched}

    # Signal statistics: active vs silent frames
    active_frame_mask = np.zeros(T, dtype=bool)
    for r in ref_notes:
        f0 = max(0, int(float(r["onset"]) / hop_sec))
        f1 = min(T, int(math.ceil(float(r["offset"]) / hop_sec)))
        active_frame_mask[f0:f1] = True

    active_rms_db = [_rms_to_db(v) for v in rms[active_frame_mask]] if active_frame_mask.any() else []
    silent_rms_db = [_rms_to_db(v) for v in rms[~active_frame_mask]] if (~active_frame_mask).any() else []
    peak_db = _rms_to_db(float(np.max(np.abs(x_in)))) if len(x_in) else -120.0

    # Per-note analysis (both TP and FN)
    note_records: List[Dict] = []
    # Pre-index ref notes by midi for same-note reattack check
    last_offset_by_midi: Dict[int, float] = {}
    sorted_ref_idx = sorted(range(len(ref_notes)), key=lambda i: (float(ref_notes[i]["onset"]), int(ref_notes[i]["midi"])))

    for i in sorted_ref_idx:
        r = ref_notes[i]
        r_on = float(r["onset"])
        r_off = float(r["offset"])
        r_m = int(r["midi"])
        r_dur = max(0.001, r_off - r_on)
        s = r_m - MIDI_MIN
        if not (0 <= s < N_SEMITONES):
            continue

        # Window around onset: [-2 frames (-12ms), +8 frames (+46ms)]
        f_on = int(math.floor(r_on / hop_sec))
        w0 = max(0, f_on - 2)
        w1 = min(T, f_on + 9)
        if w0 >= w1:
            continue

        # Sustain window: [+1 frame, min(offset, onset + 150ms)]
        s0 = max(0, f_on + 1)
        s1 = min(T, max(s0 + 1, int(math.ceil(min(r_off, r_on + 0.150) / hop_sec))))

        max_rms = float(rms[w0:w1].max())
        max_rms_db = _rms_to_db(max_rms)
        max_op = float(op[w0:w1, s].max())
        max_fp = float(fp[w0:w1, s].max())
        mean_fp_sus = float(fp[s0:s1, s].mean()) if s0 < s1 else max_fp

        # Fundamental vs 2nd/3rd harmonic ratio from CausalFrontendV2 log_long (ch 1 = h1, ch 2 = h2, ch 3 = h3)
        c_bin = 3 * s + 1
        h1_val = float(feats[s0:s1, 1, c_bin].mean()) if s0 < s1 else 0.0
        h2_val = float(feats[s0:s1, 2, c_bin].mean()) if s0 < s1 else 0.0
        h3_val = float(feats[s0:s1, 3, c_bin].mean()) if s0 < s1 else 0.0
        f0_ratio = h1_val / (h1_val + 0.5 * (h2_val + h3_val) + 1e-6)

        # Max consecutive frame streak >= frame_on_thresh inside [w0, w1+3]
        w1_ext = min(T, f_on + 12)
        streak = 0
        best_streak = 0
        for t in range(w0, w1_ext):
            if fp[t, s] >= cfg.frame_on_thresh:
                streak += 1
                best_streak = max(best_streak, streak)
            else:
                streak = 0

        # Simultaneous polyphony at onset
        n_simul = sum(
            1 for other in ref_notes
            if float(other["onset"]) <= r_on + 0.035 and float(other["offset"]) >= r_on + 0.015
        )
        prev_off = last_offset_by_midi.get(r_m, -1e9)
        is_reattack = (r_on - prev_off) < 0.150
        last_offset_by_midi[r_m] = max(prev_off, r_off)

        hit = i in matched_ref
        fn_cause = "hit"
        latency_ms = None
        if hit:
            p = preds[matched_ref[i]]
            latency_ms = (p.onset - r_on) * 1000.0
        else:
            # Check if a predicted note of the same midi was ALREADY active across onset (missed re-attack)
            already_active = any(
                p.midi == r_m and p.onset < r_on - onset_tol and p.offset > r_on + 0.020
                for p in preds
            )
            # Check timing miss (same midi within 50..150ms)
            timing_miss = any(
                p.midi == r_m and onset_tol < abs(p.onset - r_on) <= 0.150
                for p in preds
            )
            # Check octave/harmonic/semitone substitution within 50ms
            oct_sub = any(
                abs(p.midi - r_m) == 12 and abs(p.onset - r_on) <= onset_tol
                for p in preds
            )
            adj_sub = any(
                abs(p.midi - r_m) == 1 and abs(p.onset - r_on) <= onset_tol
                for p in preds
            )

            if max_rms < cfg.noise_gate_rms:
                fn_cause = "1_noise_gate_blocked"
            elif already_active:
                fn_cause = "2_missed_reattack_active_voice"
            elif timing_miss:
                fn_cause = "3_timing_outside_50ms"
            elif oct_sub:
                fn_cause = "4_octave_substitution"
            elif adj_sub:
                fn_cause = "5_adjacent_semitone_sub"
            elif max_op < cfg.onset_thresh and max_fp >= cfg.frame_on_thresh:
                fn_cause = "6_low_onset_prob_frame_ok"
            elif max_op < cfg.onset_thresh and max_fp < cfg.frame_on_thresh:
                fn_cause = "7_both_onset_and_frame_low"
            elif max_op >= cfg.onset_thresh and best_streak < cfg.confirm_frames:
                fn_cause = "8_onset_ok_frame_unconfirmed"
            else:
                fn_cause = "9_decoder_suppressed_other"

        note_records.append({
            "pack": pack,
            "track": name,
            "tech": _classify_technique_from_name(name),
            "expr": str(r.get("expression", "")),
            "exci": str(r.get("excitation", "")),
            "midi": r_m,
            "dur": r_dur,
            "poly": n_simul,
            "is_reattack": is_reattack,
            "rms_db": max_rms_db,
            "max_op": max_op,
            "max_fp": max_fp,
            "mean_fp_sus": mean_fp_sus,
            "f0_ratio": f0_ratio,
            "hit": hit,
            "fn_cause": fn_cause,
            "latency_ms": latency_ms,
        })

    # False positive taxonomy
    fp_causes: Counter = Counter()
    for j, p in enumerate(preds):
        if j in matched_pred:
            continue
        active_refs = [
            r for r in ref_notes
            if (float(r["onset"]) - onset_tol) <= p.onset <= (float(r["offset"]) + 0.03)
        ]
        active_midis = [int(r["midi"]) for r in active_refs]
        if any(r_m == p.midi for r_m in active_midis):
            # Sustaining note got re-triggered or duplicate onset!
            other_onset = any(
                int(r["midi"]) != p.midi and abs(float(r["onset"]) - p.onset) <= 0.045
                for r in ref_notes
            )
            fp_causes["fp_reattack_cross_strum" if other_onset else "fp_reattack_solo_sustain"] += 1
        elif any(abs(p.midi - rm) == 12 for rm in active_midis):
            fp_causes["fp_octave_error"] += 1
        elif any((p.midi - rm) in (19, 24, 28) for rm in active_midis):
            fp_causes["fp_upper_harmonic_ghost"] += 1
        elif any(abs(p.midi - rm) == 1 for rm in active_midis):
            fp_causes["fp_adjacent_semitone"] += 1
        elif any(int(r["midi"]) == p.midi and onset_tol < abs(float(r["onset"]) - p.onset) <= 0.150 for r in ref_notes):
            fp_causes["fp_timing_outside_50ms"] += 1
        elif not active_refs:
            fp_causes["fp_in_silence_or_tail"] += 1
        else:
            fp_causes["fp_other_pitch"] += 1

    return {
        "metrics": metrics,
        "peak_db": peak_db,
        "active_rms_db": active_rms_db,
        "silent_rms_db": silent_rms_db,
        "note_records": note_records,
        "fp_causes": fp_causes,
    }


def _bucket_rms(db: float) -> str:
    if db < -44.0:
        return "<-44dB (below gate)"
    if db < -36.0:
        return "-44..-36dB (very soft)"
    if db < -28.0:
        return "-36..-28dB (soft)"
    if db < -20.0:
        return "-28..-20dB (medium)"
    return ">-20dB (loud)"


def _bucket_pitch(m: int) -> str:
    if m <= 49:
        return "Low E/A (36-49)"
    if m <= 59:
        return "Mid D/G (50-59)"
    if m <= 71:
        return "Upper B/e (60-71)"
    return "High frets (72-88)"


def _bucket_poly(p: int) -> str:
    if p <= 1:
        return "1 (solo)"
    if p == 2:
        return "2 (dyad)"
    if p <= 4:
        return "3-4 (chord)"
    return "5-6 (full strum)"


def _bucket_dur(d: float) -> str:
    if d < 0.06:
        return "<60ms"
    if d < 0.15:
        return "60-150ms"
    if d < 0.40:
        return "150-400ms"
    return ">400ms"


def summarize_forensics(suite_name: str, track_outputs: List[Dict]) -> Dict:
    metrics_list = [o["metrics"] for o in track_outputs]
    suite = summarize_suite(metrics_list)

    all_notes = [n for o in track_outputs for n in o["note_records"]]
    all_active_rms = [v for o in track_outputs for v in o["active_rms_db"]]
    all_silent_rms = [v for o in track_outputs for v in o["silent_rms_db"]]
    fp_causes: Counter = Counter()
    for o in track_outputs:
        fp_causes.update(o["fp_causes"])

    n_total = len(all_notes)
    missed = [n for n in all_notes if not n["hit"]]
    hits = [n for n in all_notes if n["hit"]]
    fn_counts = Counter(n["fn_cause"] for n in missed)

    print(f"\n{'#' * 92}")
    print(f"# FORENSICS REPORT: {suite_name} ({len(track_outputs)} tracks, {n_total} ref notes)")
    print(f"{'#' * 92}")
    print(
        f"Overall | Micro Onset F1={suite['micro_onset_f1']:.3f} "
        f"(P={suite['micro_onset_precision']:.3f}, R={suite['micro_onset_recall']:.3f}) | "
        f"Macro OnF1={suite['macro_onset_f1']:.3f} | Frame F1={suite['macro_frame_f1']:.3f} | "
        f"OctErr={suite['octave_error_rate']*100:.1f}% | MedLat={suite['median_latency_ms']:.1f}ms"
    )

    if all_active_rms:
        p10, p25, p50, p75, p90 = np.percentile(all_active_rms, [10, 25, 50, 75, 90])
        sil_p50 = float(np.median(all_silent_rms)) if all_silent_rms else -120.0
        f0_med = float(np.median([n["f0_ratio"] for n in all_notes])) if all_notes else 0.0
        print(
            f"Signal  | Active RMS dBFS: p10={p10:.1f} p25={p25:.1f} p50={p50:.1f} p75={p75:.1f} p90={p90:.1f} | "
            f"Silent p50={sil_p50:.1f} dBFS | Med f0/(f0+h23)={f0_med:.3f}"
        )

    print(f"\n--- MISSED NOTES (FN = {len(missed)} / {n_total} = {100.0*len(missed)/max(1,n_total):.1f}%) ROOT-CAUSE TAXONOMY ---")
    for cause in sorted(fn_counts.keys()):
        cnt = fn_counts[cause]
        sub = [n for n in missed if n["fn_cause"] == cause]
        med_op = float(np.median([n["max_op"] for n in sub]))
        med_fp = float(np.median([n["max_fp"] for n in sub]))
        med_db = float(np.median([n["rms_db"] for n in sub]))
        print(
            f"  {cause:<34s}: {cnt:5d} ({100.0*cnt/max(1,len(missed)):5.1f}% of FN) | "
            f"med_op={med_op:.2f}, med_fp={med_fp:.2f}, med_rms={med_db:5.1f} dBFS"
        )

    def _print_strat(title: str, key_fn, order: Optional[List[str]] = None):
        groups = defaultdict(list)
        for n in all_notes:
            groups[key_fn(n)].append(n)
        keys = order if order else sorted(groups.keys())
        print(f"\n--- RECALL BY {title} ---")
        for k in keys:
            arr = groups.get(k, [])
            if not arr:
                continue
            r = sum(1 for n in arr if n["hit"]) / len(arr)
            med_op = float(np.median([n["max_op"] for n in arr]))
            med_fp = float(np.median([n["max_fp"] for n in arr]))
            med_db = float(np.median([n["rms_db"] for n in arr]))
            print(
                f"  {str(k):<26s}: N={len(arr):5d} | Recall={r:.3f} | "
                f"med_op={med_op:.2f} med_fp={med_fp:.2f} med_rms={med_db:5.1f} dBFS"
            )

    _print_strat(
        "NOTE ONSET RMS (dBFS)",
        lambda n: _bucket_rms(n["rms_db"]),
        ["<-44dB (below gate)", "-44..-36dB (very soft)", "-36..-28dB (soft)", "-28..-20dB (medium)", ">-20dB (loud)"],
    )
    _print_strat(
        "PITCH REGISTER",
        lambda n: _bucket_pitch(n["midi"]),
        ["Low E/A (36-49)", "Mid D/G (50-59)", "Upper B/e (60-71)", "High frets (72-88)"],
    )
    _print_strat(
        "POLYPHONY AT ONSET",
        lambda n: _bucket_poly(n["poly"]),
        ["1 (solo)", "2 (dyad)", "3-4 (chord)", "5-6 (full strum)"],
    )
    _print_strat(
        "NOTE DURATION",
        lambda n: _bucket_dur(n["dur"]),
        ["<60ms", "60-150ms", "150-400ms", ">400ms"],
    )
    _print_strat("SAME-NOTE RE-ATTACK", lambda n: "reattack (<150ms)" if n["is_reattack"] else "fresh pitch")
    if len({n["pack"] for n in all_notes}) > 1:
        _print_strat("PACK", lambda n: n["pack"])
    if len({n["tech"] for n in all_notes}) > 1:
        _print_strat("TECHNIQUE / TAG", lambda n: n["tech"])
    if len({n["expr"] for n in all_notes if n.get("expr")}) > 1:
        _print_strat("GROUND-TRUTH EXPRESSION (IDMT)", lambda n: n["expr"] or "N/A")
    if len({n["exci"] for n in all_notes if n.get("exci")}) > 1:
        _print_strat("GROUND-TRUTH EXCITATION (IDMT)", lambda n: n["exci"] or "N/A")

    total_fp = sum(fp_causes.values())
    if total_fp > 0:
        print(f"\n--- FALSE POSITIVES (FP = {total_fp}) TAXONOMY ---")
        for cause, cnt in fp_causes.most_common():
            print(f"  {cause:<30s}: {cnt:5d} ({100.0*cnt/total_fp:5.1f}% of FP)")

    if hits:
        low_lats = [n["latency_ms"] for n in hits if n["midi"] <= 50 and n["latency_ms"] is not None]
        hi_lats = [n["latency_ms"] for n in hits if n["midi"] > 50 and n["latency_ms"] is not None]
        print(
            f"\nLatency | Low (<=50): med={np.median(low_lats) if low_lats else 0:.1f}ms (n={len(low_lats)}) | "
            f"High (>50): med={np.median(hi_lats) if hi_lats else 0:.1f}ms (n={len(hi_lats)})"
        )

    return {
        "suite_name": suite_name,
        "summary": suite,
        "n_ref": n_total,
        "n_missed": len(missed),
        "fn_causes": dict(fn_counts),
        "fp_causes": dict(fp_causes),
        "active_rms_p50_db": float(np.median(all_active_rms)) if all_active_rms else None,
        "active_rms_p10_db": float(np.percentile(all_active_rms, 10)) if all_active_rms else None,
    }


def run_gain_counterfactual(
    items: List[Dict],
    model: torch.nn.Module,
    fe: CausalFrontendV2,
    device: torch.device,
    cfg: DecoderConfig,
    gains_db: Tuple[float, ...] = (0.0, 6.0, 12.0, 18.0),
) -> List[Dict]:
    print(f"\n--- COUNTERFACTUAL INPUT-GAIN SWEEP (Electric DI Val, {len(items)} tracks) ---")
    rows = []
    for gdb in gains_db:
        ms = []
        for it in items:
            _assert_zero_leakage(it["name"], it.get("pack", ""))
            out = analyze_track_forensics(
                it["name"], it["audio"], it["notes"], it["duration"],
                model, fe, device, cfg, pack=it.get("pack", ""), gain_db=gdb,
            )
            ms.append(out["metrics"])
        s = summarize_suite(ms)
        rows.append({"gain_db": gdb, **s})
        print(
            f"  Gain {gdb:+5.1f} dB -> Micro F1={s['micro_onset_f1']:.3f} "
            f"(P={s['micro_onset_precision']:.3f}, R={s['micro_onset_recall']:.3f}) | "
            f"Macro OnF1={s['macro_onset_f1']:.3f} | Frame F1={s['macro_frame_f1']:.3f} | "
            f"OctErr={s['octave_error_rate']*100:.1f}% | MedLat={s['median_latency_ms']:.1f}ms"
        )
    return rows


def _slice_item(it: Dict, max_sec: float) -> Dict:
    if max_sec <= 0 or it["duration"] <= max_sec:
        return it
    n_samp = int(round(max_sec * SR))
    aud = it["audio"][:n_samp]
    dur = len(aud) / float(SR)
    notes = [n for n in it["notes"] if float(n["offset"]) <= dur - 0.08]
    return {**it, "audio": aud, "duration": dur, "notes": notes}


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="FretMIDI v5 Validation-Only Error Forensics")
    ap.add_argument("--ckpt", type=str, default=str(root / "checkpoints" / "causal_guitar_v5_final.pt"))
    ap.add_argument("--gt-packs", nargs="*", default=["P2_chords", "P2_techniques", "P2_scales"])
    ap.add_argument("--max-per-pack", type=int, default=6, help="Stratified tracks per Guitar-TECHS pack")
    ap.add_argument("--max-track-sec", type=float, default=90.0, help="Cap long exercise tracks to first N seconds")
    ap.add_argument("--gain-sweep-tracks", type=int, default=6, help="Stratified tracks for gain counterfactual sweep")
    ap.add_argument("--max-gs-val", type=int, default=20)
    ap.add_argument("--include-synth", action="store_true")
    ap.add_argument("--include-idmt-val", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", type=str, default=str(root / "data" / "forensics_v5_summary.json"))
    args = ap.parse_args()

    # Enforce strict zero-leakage on CLI args too
    for p in args.gt_packs:
        _assert_zero_leakage(p, p)

    device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    model, fe = _load_v5_model(Path(args.ckpt), device)
    poly_cfg = DecoderConfig(mode="poly", max_voices=6)
    mono_cfg = DecoderConfig(mode="mono", max_voices=1)

    report: Dict = {"checkpoint": str(args.ckpt), "suites": {}}

    # 1. Guitar-TECHS Validation/Train-Side Electric DI (P2_chords, P2_techniques, P2_scales — NEVER P3_music!)
    gt_dir = root / "data" / "guitar_techs"
    avail_packs = [p for p in args.gt_packs if (gt_dir / p / "aligned").exists()]
    if avail_packs:
        gt_items: List[Dict] = []
        sweep_items: List[Dict] = []
        for pk in avail_packs:
            pk_cache = GuitarTechsCache(gt_dir, [pk], min_xcorr_z=3.0)
            items = [_slice_item(it, args.max_track_sec) for it in pk_cache.items]
            if args.max_per_pack > 0 and len(items) > args.max_per_pack:
                idxs = np.linspace(0, len(items) - 1, args.max_per_pack, dtype=int)
                items = [items[i] for i in idxs]
            gt_items.extend(items)
            sweep_items.extend(items[: min(2, len(items))])

        if gt_items:
            print(f"[Forensics] Running v5 on {len(gt_items)} Guitar-TECHS P2_* electric DI tracks (cap={args.max_track_sec:.0f}s)...", flush=True)
            gt_outs = []
            for idx, it in enumerate(gt_items, 1):
                out = analyze_track_forensics(
                    it["name"], it["audio"], it["notes"], it["duration"],
                    model, fe, device, poly_cfg, pack=it["pack"],
                )
                gt_outs.append(out)
                m = out["metrics"]
                print(f"  [{idx:2d}/{len(gt_items)}] {it['name']:30s} ref={m.n_ref:3d} prd={m.n_pred:3d} R={m.onset_recall:.3f} P={m.onset_precision:.3f} F1={m.onset_f1:.3f}", flush=True)
            report["suites"]["guitartechs_p2_val"] = summarize_forensics(
                f"Guitar-TECHS Electric DI Val-Side ({', '.join(avail_packs)})", gt_outs
            )
            sweep_sub = sweep_items[: args.gain_sweep_tracks]
            report["guitartechs_gain_sweep"] = run_gain_counterfactual(
                sweep_sub, model, fe, device, poly_cfg, gains_db=(0.0, 6.0, 12.0, 18.0)
            )
    else:
        print(f"[INFO] No Guitar-TECHS P2_* packs found under {gt_dir} yet.")

    # 2. GuitarSet Validation (Player 04 ONLY — NEVER Player 05!)
    gs_dir = root / "data" / "guitarset"
    if (gs_dir / "annotations").exists() and (gs_dir / "audio_22k").exists():
        splits = get_guitarset_splits(gs_dir)
        val_pairs = splits["val"]
        if args.max_gs_val > 0 and len(val_pairs) > args.max_gs_val:
            idxs = np.linspace(0, len(val_pairs) - 1, args.max_gs_val, dtype=int)
            val_pairs = [val_pairs[i] for i in idxs]
        gs_val = GuitarSetCache(val_pairs)
        print(f"[Forensics] Running v5 on {len(gs_val)} GuitarSet Val (Player 04) tracks...", flush=True)
        gs_outs = []
        for idx, it in enumerate(gs_val.items, 1):
            gs_outs.append(
                analyze_track_forensics(
                    it["name"], it["audio"], it["notes"], it["duration"],
                    model, fe, device, poly_cfg, pack="guitarset_p04_val",
                )
            )
        report["suites"]["guitarset_p04_val"] = summarize_forensics(
            f"GuitarSet Validation (Player 04, {len(gs_outs)} tracks)", gs_outs
        )
    else:
        print(f"[INFO] GuitarSet not found under {gs_dir} yet.")

    # 3. IDMT-SMT-Guitar Validation split (100% real electric DI licks + pieces!)
    if args.include_idmt_val and (root / "data" / "idmt_guitar").exists():
        try:
            from dataset_idmt import IdmtGuitarCache
            idmt_val = IdmtGuitarCache(root / "data" / "idmt_guitar", split="val")
            if len(idmt_val) > 0:
                print(f"[Forensics] Running v5 on {len(idmt_val)} IDMT-SMT-Guitar Val electric tracks...", flush=True)
                idmt_outs = [
                    analyze_track_forensics(
                        it["name"], it["audio"], it["notes"], it["duration"],
                        model, fe, device, poly_cfg, pack=it.get("pack", "idmt_val"),
                    )
                    for it in idmt_val.items
                ]
                report["suites"]["idmt_val"] = summarize_forensics(
                    f"IDMT-SMT-Guitar Val ({len(idmt_outs)} tracks)", idmt_outs
                )
                report["idmt_val_gain_sweep"] = run_gain_counterfactual(
                    idmt_val.items, model, fe, device, poly_cfg, gains_db=(0.0, 6.0, 12.0, 18.0)
                )
        except Exception as e:
            print(f"[INFO] Skipping IDMT val forensics: {e}")

    # 4. Synthetic DI benchmark (controlled reference)
    bench_dir = root / "data" / "synthetic_bench"
    if args.include_synth and (bench_dir / "manifest.json").exists():
        manifest = json.loads((bench_dir / "manifest.json").read_text())
        syn_outs = []
        for item in manifest:
            audio, _ = load_wav(bench_dir / item["wav"])
            gt = json.loads((bench_dir / item["gt"]).read_text())
            cfg = mono_cfg if item["mode"] == "mono" else poly_cfg
            syn_outs.append(
                analyze_track_forensics(
                    item["name"], audio, gt["notes"], gt["duration"],
                    model, fe, device, cfg, pack="synthetic_bench",
                )
            )
        report["suites"]["synthetic_bench"] = summarize_forensics("Synthetic DI Bench (14 tracks)", syn_outs)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved forensics JSON summary -> {out_p}")


if __name__ == "__main__":
    main()

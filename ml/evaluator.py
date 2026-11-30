"""
Exact MIR Ground-Truth Evaluator for Guitar-to-MIDI (mir_eval-compatible).

NEVER uses proxy metrics like "Key Consistency". Computes exact:
- Note Onset Precision, Recall, F1 (50 ms tolerance, exact MIDI match)
- Note Onset+Offset F1 (onset <= 50 ms, offset <= max(50 ms, 20% ref dur))
- Frame Pitch Precision, Recall, F1 (10 ms grid)
- Octave Error Rate (% of unmatched predictions that are +/-12 st from an active GT note)
- Harmonic Ghost-Note Rate (% of unmatched predictions at 2nd/3rd/4th/5th harmonic of an active GT note)
- Silence False Triggers (count)
- Max Simultaneous Voices (hard limit <= 6)
- Stuck Notes (notes still open after audio ends / silence)
- Median & P95 Onset Latency (ms)
- Continuous Pitch Bend MAE (cents)
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
import numpy as np


@dataclass
class PredNote:
    onset: float           # seconds
    offset: float          # seconds
    midi: int              # MIDI note 0..127
    velocity: float = 0.8  # 0..1
    channel: int = 1       # 1 (standard) or 2..7 (MPE)
    stuck: bool = False    # True if never received a proper Note-Off


@dataclass
class TrackMetrics:
    name: str
    n_ref: int
    n_pred: int
    onset_tp: int
    onset_precision: float
    onset_recall: float
    onset_f1: float
    onset_offset_f1: float
    frame_precision: float
    frame_recall: float
    frame_f1: float
    octave_errors: int
    octave_error_rate: float
    harmonic_ghosts: int
    ghost_rate: float
    max_polyphony: int
    stuck_notes: int
    median_latency_ms: float
    p95_latency_ms: float
    bend_mae_cents: Optional[float] = None
    worst_errors: List[str] = field(default_factory=list)


def _max_bipartite_matching(adj: List[List[int]], n_right: int) -> List[Tuple[int, int]]:
    """Exact unweighted maximum bipartite matching (Kuhn's algorithm)."""
    match_r = [-1] * n_right

    def dfs(u: int, seen: List[bool]) -> bool:
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                if match_r[v] == -1 or dfs(match_r[v], seen):
                    match_r[v] = u
                    return True
        return False

    for u in range(len(adj)):
        seen = [False] * n_right
        dfs(u, seen)

    pairs = []
    for v, u in enumerate(match_r):
        if u != -1:
            pairs.append((u, v))
    return pairs


def _compute_max_polyphony(notes: List[PredNote]) -> int:
    events = []
    for n in notes:
        events.append((n.onset, 1))
        events.append((max(n.offset, n.onset + 1e-4), -1))
    # Process note-offs before simultaneous note-ons at the exact same timestamp
    events.sort(key=lambda e: (e[0], e[1]))
    cur = 0
    best = 0
    for _, d in events:
        cur += d
        if cur > best:
            best = cur
    return best


def evaluate_track(
    name: str,
    ref_notes: List[Dict],
    pred_notes: List[PredNote],
    duration: float,
    onset_tol: float = 0.050,
    ref_contours_midi: Optional[List[List[float]]] = None,
    pred_contours_midi: Optional[List[List[float]]] = None,
    contour_hop_sec: float = 0.010,
) -> TrackMetrics:
    n_ref = len(ref_notes)
    n_pred = len(pred_notes)

    # 1. Exact bipartite matching for Note Onset (exact MIDI pitch, |dt| <= onset_tol)
    adj_onset: List[List[int]] = [[] for _ in range(n_ref)]
    adj_on_off: List[List[int]] = [[] for _ in range(n_ref)]

    for i, r in enumerate(ref_notes):
        r_on = float(r["onset"])
        r_off = float(r["offset"])
        r_midi = int(r["midi"])
        r_dur = max(0.01, r_off - r_on)
        off_tol = max(0.050, 0.20 * r_dur)
        for j, p in enumerate(pred_notes):
            if p.midi == r_midi and abs(p.onset - r_on) <= onset_tol:
                adj_onset[i].append(j)
                if abs(p.offset - r_off) <= off_tol:
                    adj_on_off[i].append(j)

    matched_onset = _max_bipartite_matching(adj_onset, n_pred)
    matched_on_off = _max_bipartite_matching(adj_on_off, n_pred)

    tp_on = len(matched_onset)
    tp_on_off = len(matched_on_off)

    if n_ref == 0 and n_pred == 0:
        on_p = on_r = on_f1 = oo_f1 = 1.0
    elif n_ref == 0:
        on_p = on_r = on_f1 = oo_f1 = 0.0
    else:
        on_p = tp_on / n_pred if n_pred > 0 else 0.0
        on_r = tp_on / n_ref
        on_f1 = (2 * on_p * on_r / (on_p + on_r)) if (on_p + on_r) > 0 else 0.0
        oo_p = tp_on_off / n_pred if n_pred > 0 else 0.0
        oo_r = tp_on_off / n_ref
        oo_f1 = (2 * oo_p * oo_r / (oo_p + oo_r)) if (oo_p + oo_r) > 0 else 0.0

    # Latency on matched notes (pred - ref in ms)
    latencies_ms = [
        (pred_notes[j].onset - float(ref_notes[i]["onset"])) * 1000.0
        for i, j in matched_onset
    ]
    med_lat = float(np.median(latencies_ms)) if latencies_ms else 0.0
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    # 2. Diagnose unmatched predictions: Octave errors vs Harmonic Ghosts
    matched_pred_set = {j for _, j in matched_onset}
    matched_ref_set = {i for i, _ in matched_onset}
    # Semitone offsets for harmonics 2, 3, 4, 5: +12, +19, +24, +28
    harmonic_intervals = {12, 19, 24, 28}

    octave_errors = 0
    harmonic_ghosts = 0
    error_logs: List[str] = []

    for j, p in enumerate(pred_notes):
        if j in matched_pred_set:
            continue
        active_refs = [
            int(r["midi"])
            for r in ref_notes
            if (float(r["onset"]) - onset_tol) <= p.onset <= (float(r["offset"]) + 0.03)
        ]
        is_oct = any(abs(p.midi - rm) == 12 for rm in active_refs)
        is_harm = any((p.midi - rm) in harmonic_intervals for rm in active_refs)
        if is_oct:
            octave_errors += 1
            if len(error_logs) < 8:
                error_logs.append(f"OCTAVE t={p.onset:.3f}s pred={p.midi} active_ref={active_refs}")
        elif is_harm:
            harmonic_ghosts += 1
            if len(error_logs) < 8:
                error_logs.append(f"GHOST_HARM t={p.onset:.3f}s pred={p.midi} active_ref={active_refs}")
        else:
            if len(error_logs) < 8:
                error_logs.append(f"FP t={p.onset:.3f}s pred={p.midi} active_ref={active_refs}")

    for i, r in enumerate(ref_notes):
        if i not in matched_ref_set and len(error_logs) < 12:
            error_logs.append(f"MISS t={float(r['onset']):.3f}s ref={int(r['midi'])} dur={float(r['offset'])-float(r['onset']):.2f}s")

    oct_rate = octave_errors / max(n_pred, 1)
    ghost_rate = (octave_errors + harmonic_ghosts) / max(n_pred, 1)

    # 3. Frame-level pitch P/R/F1 on 10ms grid
    n_frames = max(1, int(math.ceil(duration / 0.010)))
    ref_grid = [set() for _ in range(n_frames)]
    pred_grid = [set() for _ in range(n_frames)]

    for r in ref_notes:
        f0 = max(0, int(float(r["onset"]) / 0.010))
        f1 = min(n_frames, int(math.ceil(float(r["offset"]) / 0.010)))
        m = int(r["midi"])
        for f in range(f0, f1):
            ref_grid[f].add(m)

    for p in pred_notes:
        f0 = max(0, int(p.onset / 0.010))
        f1 = min(n_frames, int(math.ceil(p.offset / 0.010)))
        for f in range(f0, f1):
            pred_grid[f].add(p.midi)

    f_tp = f_fp = f_fn = 0
    for f in range(n_frames):
        rs, ps = ref_grid[f], pred_grid[f]
        inter = len(rs & ps)
        f_tp += inter
        f_fp += len(ps) - inter
        f_fn += len(rs) - inter

    if f_tp == 0 and f_fp == 0 and f_fn == 0:
        fr_p = fr_r = fr_f1 = 1.0
    else:
        fr_p = f_tp / (f_tp + f_fp) if (f_tp + f_fp) > 0 else 0.0
        fr_r = f_tp / (f_tp + f_fn) if (f_tp + f_fn) > 0 else 0.0
        fr_f1 = (2 * fr_p * fr_r / (fr_p + fr_r)) if (fr_p + fr_r) > 0 else 0.0

    # 4. Continuous bend accuracy (cents MAE on frames where both ref & pred have active contours)
    bend_mae_cents: Optional[float] = None
    if ref_contours_midi is not None and pred_contours_midi is not None:
        errs = []
        n_c = min(len(ref_contours_midi), len(pred_contours_midi))
        for fi in range(n_c):
            rc = ref_contours_midi[fi]
            pc = pred_contours_midi[fi]
            if not rc or not pc:
                continue
            for rm in rc:
                closest = min(pc, key=lambda pm: abs(pm - rm))
                diff_cents = abs(closest - rm) * 100.0
                if diff_cents < 250.0:  # ignore completely wrong octave/missed frames
                    errs.append(diff_cents)
        if errs:
            bend_mae_cents = float(np.mean(errs))

    return TrackMetrics(
        name=name,
        n_ref=n_ref,
        n_pred=n_pred,
        onset_tp=tp_on,
        onset_precision=on_p,
        onset_recall=on_r,
        onset_f1=on_f1,
        onset_offset_f1=oo_f1,
        frame_precision=fr_p,
        frame_recall=fr_r,
        frame_f1=fr_f1,
        octave_errors=octave_errors,
        octave_error_rate=oct_rate,
        harmonic_ghosts=harmonic_ghosts,
        ghost_rate=ghost_rate,
        max_polyphony=_compute_max_polyphony(pred_notes),
        stuck_notes=sum(1 for p in pred_notes if p.stuck),
        median_latency_ms=med_lat,
        p95_latency_ms=p95_lat,
        bend_mae_cents=bend_mae_cents,
        worst_errors=error_logs,
    )


def summarize_suite(results: List[TrackMetrics]) -> Dict:
    non_silence = [r for r in results if r.n_ref > 0]
    silence = [r for r in results if r.n_ref == 0]

    total_tp = sum(r.onset_tp for r in non_silence)
    total_ref = sum(r.n_ref for r in non_silence)
    total_pred = sum(r.n_pred for r in non_silence)

    micro_p = total_tp / total_pred if total_pred > 0 else 0.0
    micro_r = total_tp / total_ref if total_ref > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    macro_on_f1 = float(np.mean([r.onset_f1 for r in non_silence])) if non_silence else 0.0
    macro_oo_f1 = float(np.mean([r.onset_offset_f1 for r in non_silence])) if non_silence else 0.0
    macro_fr_f1 = float(np.mean([r.frame_f1 for r in non_silence])) if non_silence else 0.0
    oct_rate = sum(r.octave_errors for r in non_silence) / max(total_pred, 1)
    ghost_rate = sum(r.octave_errors + r.harmonic_ghosts for r in non_silence) / max(total_pred, 1)
    silence_fp = sum(r.n_pred for r in silence)
    max_poly = max((r.max_polyphony for r in results), default=0)
    stuck_total = sum(r.stuck_notes for r in results)
    lats = [r.median_latency_ms for r in non_silence if r.onset_tp > 0]
    p95s = [r.p95_latency_ms for r in non_silence if r.onset_tp > 0]
    bends = [r.bend_mae_cents for r in non_silence if r.bend_mae_cents is not None]

    return {
        "micro_onset_precision": micro_p,
        "micro_onset_recall": micro_r,
        "micro_onset_f1": micro_f1,
        "macro_onset_f1": macro_on_f1,
        "macro_onset_offset_f1": macro_oo_f1,
        "macro_frame_f1": macro_fr_f1,
        "octave_error_rate": oct_rate,
        "harmonic_ghost_rate": ghost_rate,
        "silence_false_triggers": silence_fp,
        "max_polyphony": max_poly,
        "stuck_notes": stuck_total,
        "median_latency_ms": float(np.median(lats)) if lats else 0.0,
        "p95_latency_ms": float(np.max(p95s)) if p95s else 0.0,
        "bend_mae_cents": float(np.mean(bends)) if bends else None,
    }


def print_report(title: str, results: List[TrackMetrics]) -> Dict:
    summary = summarize_suite(results)
    print(f"\n{'='*92}")
    print(f" {title}")
    print(f"{'='*92}")
    print(
        f"{'Track':<28} {'Ref':>4} {'Prd':>4} {'OnF1':>6} {'OOF1':>6} {'FrF1':>6} "
        f"{'Oct':>4} {'Gho':>4} {'MaxP':>4} {'LatMs':>7} {'BendC':>6}"
    )
    print("-" * 92)
    for r in results:
        bc = f"{r.bend_mae_cents:5.1f}" if r.bend_mae_cents is not None else "    -"
        print(
            f"{r.name:<28} {r.n_ref:4d} {r.n_pred:4d} {r.onset_f1:6.3f} {r.onset_offset_f1:6.3f} "
            f"{r.frame_f1:6.3f} {r.octave_errors:4d} {r.harmonic_ghosts:4d} {r.max_polyphony:4d} "
            f"{r.median_latency_ms:7.1f} {bc:>6}"
        )
    print("-" * 92)
    print(
        f"SUMMARY | Micro Onset F1={summary['micro_onset_f1']:.3f} "
        f"(P={summary['micro_onset_precision']:.3f}, R={summary['micro_onset_recall']:.3f}) | "
        f"Macro OnF1={summary['macro_onset_f1']:.3f} | Frame F1={summary['macro_frame_f1']:.3f}"
    )
    print(
        f"        | OctErr={summary['octave_error_rate']*100:.1f}% | "
        f"HarmGhost={summary['harmonic_ghost_rate']*100:.1f}% | "
        f"SilenceFP={summary['silence_false_triggers']} | "
        f"MaxPoly={summary['max_polyphony']} (<=6) | Stuck={summary['stuck_notes']} | "
        f"MedLat={summary['median_latency_ms']:.1f}ms (P95={summary['p95_latency_ms']:.1f}ms)"
    )

    # Print worst failure diagnostics
    worst = sorted([r for r in results if r.worst_errors], key=lambda x: x.onset_f1)[:4]
    if worst:
        print("\nTop Failure Diagnostics:")
        for w in worst:
            print(f"  [{w.name}] OnF1={w.onset_f1:.3f}: " + "; ".join(w.worst_errors[:5]))
    print("=" * 92)
    return summary

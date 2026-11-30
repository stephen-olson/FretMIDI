"""
FretMIDI v6 Validation-Only Deep Error & 6-String Polyphony Forensics (ZERO TEST LEAKAGE!).

Hardcoded zero-leakage guard:
  - NEVER touches GuitarSet Player 05 or Guitar-TECHS P3_music!
  - Evaluates `checkpoints/causal_guitar_v6_final.pt` (`CausalFrontendV3` 36ch + `CausalGuitarNetV6` arch_v=4)
    strictly on:
      1. GuitarSet Validation (Player 04 — 30 comp + 10 solo = 40 tracks, heavy 4/5/6-string chords!)
      2. IDMT-SMT-Guitar Val (all 74 electric tracks, split into dataset3 polyphonic pieces vs dataset2 licks)
      3. Guitar-TECHS Val-Side (`P2_chords` + `P2_techniques`, passive real electric DI)

Pinpoints with instrumented exact decoder tracing:
  1. Exact polyphony recall curve: 1, 2, 3, 4, 5, AND 6 simultaneous notes!
  2. Chord-position recall (lowest bass vs inner strings vs highest treble) &
     harmonic-interval overlap recall (+12 octave, +19 twelfth, +24, adjacent semitone vs non-harmonic tone)!
  3. Exact decoder-line FN blame (harmonic_ghost, adjacent_suppression, max6_voice_stealing,
     reopen_cooldown, missed_reattack, frame_on_058, confirm_frames_2, low_onset_prob, model_blind)!
  4. Fast counterfactual decoder ablations on cached v6 probabilities (separates model vs decoder bottlenecks!).
"""

from __future__ import annotations
import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from frontend import CausalFrontendV3, SR, HOP, MIDI_MIN, MIDI_MAX, N_SEMITONES
from model import build_model
from decoder import DecoderConfig, decode_predictions, _refine_fine_pitch
from evaluator import evaluate_track, summarize_suite, _max_bipartite_matching, PredNote
from dataset_guitarset import get_guitarset_splits
from dataset_guitartechs import GuitarTechsCache
from dataset_idmt import IdmtGuitarCache
from train import GuitarSetCache


def _assert_zero_leakage(name: str, pack: str = "") -> None:
    p_low = pack.lower()
    n_low = name.lower()
    if p_low == "p3_music" or "p3_music" in n_low:
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: Refusing P3_music ({name!r}, {pack!r})")
    if p_low != "synthetic_bench" and ("guitarset" in p_low or p_low == "") and name.startswith("05_"):
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: Refusing GuitarSet Player 05 ({name!r}, {pack!r})")


def _rms_to_db(v: float) -> float:
    return 20.0 * math.log10(max(float(v), 1e-7))


def _load_v6(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, CausalFrontendV3]:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch_v = int(state.get("arch_version", 4))
    c_fine = int(state.get("c_fine", 40))
    c_semi = int(state.get("c_semi", 64))
    model = build_model(arch_version=arch_v, c_fine=c_fine, c_semi=c_semi).to(device).eval()
    model.load_state_dict(state["model"])
    return model, CausalFrontendV3(SR)


def _predict_v6(
    model: torch.nn.Module,
    feats: np.ndarray,
    device: torch.device,
    chunk_frames: int = 2048,
    context_frames: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs full-track inference for <=35s tracks (exact infinite-horizon GRU!), and 256-frame (1.5s)
    causal-overlap chunking for longer tracks so RAM stays bounded while GRU state warms cleanly.
    """
    T = feats.shape[0]
    if T <= 6000:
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


def decode_instrumented(
    frame_prob: np.ndarray,
    onset_prob: np.ndarray,
    fine_prob: np.ndarray,
    rms: np.ndarray,
    cfg: DecoderConfig,
    offset_prob: Optional[np.ndarray] = None,
) -> Tuple[List[PredNote], Dict[Tuple[int, int], List[str]]]:
    """
    Exact clone of `ml/decoder.py:decode_predictions` that also records per-(frame, semitone)
    decoder suppression events:
      - 'ghost_harm': killed by harmonic_ghost_margin (+12/+19)
      - 'adj_local_peak': killed by suppress_adjacent_onset local peak check
      - 'adj_same_frame': killed by suppress_adjacent_onset same-frame neighbor (<0.80)
      - 'voice_cap_steal_fail': killed at len(active)>=6 because score <= fp[weakest] + 0.16
      - 'reopen_cooldown': blocked by recently_closed (<7 frames)
    """
    preds, _ = decode_predictions(frame_prob, onset_prob, fine_prob, rms, cfg=cfg, offset_prob=offset_prob)

    # Lightweight shadow trace recording exact suppression reasons on candidate frames
    T = frame_prob.shape[0]
    max_v = 1 if cfg.mode == "mono" else min(6, cfg.max_voices)
    ring_len = max(1, cfg.low_onset_hold_frames, cfg.high_onset_hold_frames)
    onset_hist = np.zeros((ring_len, N_SEMITONES), dtype=np.float32)
    frame_streak = np.zeros(N_SEMITONES, dtype=np.int32)
    legato_streak = np.zeros(N_SEMITONES, dtype=np.int32)
    prev_onset = np.zeros(N_SEMITONES, dtype=np.float32)
    last_closed = np.full(N_SEMITONES, -1000, dtype=np.int32)
    low_end = int(np.clip(cfg.low_pitch_cutoff_midi - MIDI_MIN + 1, 0, N_SEMITONES))

    # Build quick lookup of active voices per frame from actual preds
    hop_sec = float(HOP) / float(SR)
    active_by_t: List[List[int]] = [[] for _ in range(T)]
    closed_at_t: Dict[int, List[int]] = defaultdict(list)
    for p in preds:
        s = p.midi - MIDI_MIN
        f0 = max(0, int(round(p.onset / hop_sec)) - 1)
        f1 = min(T, int(round(p.offset / hop_sec)) - 1)
        for tt in range(f0, f1):
            active_by_t[tt].append(s)
        if 0 <= f1 < T:
            closed_at_t[f1].append(s)

    blocks: Dict[Tuple[int, int], List[str]] = defaultdict(list)

    for t in range(T):
        fp = frame_prob[t]
        op = onset_prob[t]
        cur_rms = float(rms[t])
        for sc in closed_at_t.get(t, []):
            last_closed[sc] = t

        onset_hist[t % ring_len] = op
        o_mem = np.empty(N_SEMITONES, dtype=np.float32)
        if low_end > 0:
            idx_lo = [(t - k) % ring_len for k in range(cfg.low_onset_hold_frames)]
            o_mem[:low_end] = onset_hist[idx_lo, :low_end].max(axis=0)
        if low_end < N_SEMITONES:
            idx_hi = [(t - k) % ring_len for k in range(cfg.high_onset_hold_frames)]
            o_mem[low_end:] = onset_hist[idx_hi, low_end:].max(axis=0)

        active_semis = set(active_by_t[t])
        if cur_rms < cfg.noise_gate_rms:
            frame_streak[:] = 0
            legato_streak[:] = 0
            onset_hist[:] = 0.0
            continue

        cands = []
        for s in range(N_SEMITONES):
            if s in active_semis:
                frame_streak[s] = 0
                legato_streak[s] = 0
                continue
            f_val = float(fp[s])
            o_val = float(o_mem[s])
            frame_streak[s] = frame_streak[s] + 1 if f_val >= cfg.frame_on_thresh else 0
            legato_streak[s] = legato_streak[s] + 1 if f_val >= cfg.legato_frame_thresh else 0

            would_pick_core = o_val >= cfg.onset_thresh and (
                frame_streak[s] >= cfg.confirm_frames
                or (frame_streak[s] >= 1 and o_val >= cfg.fast_onset_thresh and f_val >= cfg.frame_on_thresh + 0.04)
                or (o_val >= 0.88 and f_val >= 0.82)
            )
            would_legato_core = legato_streak[s] >= cfg.legato_confirm_frames
            if not (would_pick_core or would_legato_core):
                continue

            is_local_peak = True
            if cfg.suppress_adjacent_onset:
                if s > 0 and (fp[s - 1] + 0.5 * o_mem[s - 1]) > (f_val + 0.5 * o_val) + 0.12:
                    is_local_peak = False
                if s < N_SEMITONES - 1 and (fp[s + 1] + 0.5 * o_mem[s + 1]) > (f_val + 0.5 * o_val) + 0.12:
                    is_local_peak = False
            if not is_local_peak:
                blocks[(t, s)].append("adj_local_peak")
                continue

            recently_closed = (t - int(last_closed[s])) < cfg.reopen_cooldown_frames
            if would_pick_core and recently_closed and float(op[s]) < cfg.reattack_thresh:
                blocks[(t, s)].append("reopen_cooldown")
                continue
            if (not would_pick_core) and recently_closed:
                blocks[(t, s)].append("reopen_cooldown")
                continue

            if would_pick_core:
                cands.append((0.55 * o_val + 0.45 * f_val, s, False, o_val))
            else:
                cands.append((f_val * 0.85, s, True, o_val))

        cands.sort(key=lambda x: x[0], reverse=True)
        active_or_picked = set(active_semis)
        picked_this_frame = set()
        cur_active_list = list(active_semis)

        for score, s, is_legato, o_val in cands:
            if cfg.suppress_adjacent_onset and ((s - 1) in picked_this_frame or (s + 1) in picked_this_frame):
                if score < 0.80:
                    blocks[(t, s)].append("adj_same_frame")
                    continue
            if cfg.harmonic_ghost_margin > 0.0:
                is_weak_ghost = False
                for harm_iv in (12, 19):
                    fund = s - harm_iv
                    if fund >= 0 and fund in active_or_picked:
                        fund_str = max(float(fp[fund]), float(op[fund]))
                        if score < fund_str - cfg.harmonic_ghost_margin and (is_legato or o_val < cfg.harmonic_ghost_op_cap):
                            is_weak_ghost = True
                            break
                if is_weak_ghost:
                    blocks[(t, s)].append("ghost_harm")
                    continue
            if len(cur_active_list) >= max_v:
                w_s = min(cur_active_list, key=lambda idx: float(fp[idx]))
                if score <= float(fp[w_s]) + 0.16:
                    blocks[(t, s)].append("voice_cap_steal_fail")
                    continue
                cur_active_list.remove(w_s)
            cur_active_list.append(s)
            picked_this_frame.add(s)
            active_or_picked.add(s)

        prev_onset = op.copy()

    return preds, blocks


def analyze_track_v6(
    name: str,
    audio: np.ndarray,
    ref_notes: List[Dict],
    duration: float,
    model: torch.nn.Module,
    fe: CausalFrontendV3,
    device: torch.device,
    cfg: DecoderConfig,
    pack: str = "",
) -> Dict:
    _assert_zero_leakage(name, pack)
    feats, rms = fe.extract(audio)
    fp, op, cp, offp = _predict_v6(model, feats, device)
    preds, blocks = decode_instrumented(fp, op, cp, rms, cfg=cfg, offset_prob=offp)
    metrics = evaluate_track(name, ref_notes, preds, duration)

    T = fp.shape[0]
    hop_sec = float(HOP) / float(SR)
    onset_tol = 0.050

    adj = [[] for _ in range(len(ref_notes))]
    for i, r in enumerate(ref_notes):
        r_on, r_m = float(r["onset"]), int(r["midi"])
        for j, p in enumerate(preds):
            if p.midi == r_m and abs(p.onset - r_on) <= onset_tol:
                adj[i].append(j)
    matched = _max_bipartite_matching(adj, len(preds))
    matched_ref = {i: j for i, j in matched}
    matched_pred = {j: i for i, j in matched}

    note_records = []
    for i, r in enumerate(ref_notes):
        r_on, r_off, r_m = float(r["onset"]), float(r["offset"]), int(r["midi"])
        r_dur = max(0.001, r_off - r_on)
        s = r_m - MIDI_MIN
        if not (0 <= s < N_SEMITONES):
            continue
        f_on = int(math.floor(r_on / hop_sec))
        w0, w1 = max(0, f_on - 2), min(T, f_on + 9)
        if w0 >= w1:
            continue

        max_rms = float(rms[w0:w1].max())
        max_op = float(op[w0:w1, s].max())
        max_fp = float(fp[w0:w1, s].max())

        # Max consecutive frame streak >= frame_on_thresh
        streak = best_streak = 0
        for tt in range(w0, min(T, f_on + 12)):
            if fp[tt, s] >= cfg.frame_on_thresh:
                streak += 1
                best_streak = max(best_streak, streak)
            else:
                streak = 0

        # Active simultaneous GT notes at onset (within +-45ms strum window or sustaining across onset)
        simul_notes = [
            int(o["midi"])
            for o in ref_notes
            if float(o["onset"]) <= r_on + 0.045 and float(o["offset"]) >= r_on + 0.015
        ]
        n_simul = min(6, max(1, len(set(simul_notes))))

        # Chord position (for >=3 note chords)
        uniq_sorted = sorted(set(simul_notes))
        if len(uniq_sorted) >= 3:
            pos_idx = uniq_sorted.index(r_m) if r_m in uniq_sorted else 0
            if pos_idx == 0:
                chord_pos = "1_lowest_bass"
            elif pos_idx == len(uniq_sorted) - 1:
                chord_pos = "3_highest_treble"
            else:
                chord_pos = "2_inner_string"
        else:
            chord_pos = "solo_or_dyad"

        # Harmonic overlap with lower simultaneous chord notes
        lower_notes = [m for m in uniq_sorted if m < r_m]
        if any(r_m - lm == 12 for lm in lower_notes):
            harm_rel = "1_plus12_octave_of_lower"
        elif any(r_m - lm == 19 for lm in lower_notes):
            harm_rel = "2_plus19_twelfth_of_lower"
        elif any(r_m - lm == 24 for lm in lower_notes):
            harm_rel = "3_plus24_2oct_of_lower"
        elif any(abs(r_m - lm) == 1 for lm in uniq_sorted if lm != r_m):
            harm_rel = "4_adjacent_semitone_in_chord"
        elif len(uniq_sorted) >= 2:
            harm_rel = "5_non_harmonic_chord_tone"
        else:
            harm_rel = "0_solo"

        hit = i in matched_ref
        fn_cause = "hit"
        if not hit:
            # Inspect exact recorded decoder blocks inside [w0, w1+2]
            blk_reasons = Counter()
            for tt in range(w0, min(T, f_on + 11)):
                for br in blocks.get((tt, s), []):
                    blk_reasons[br] += 1

            already_active = any(
                p.midi == r_m and p.onset < r_on - onset_tol and p.offset > r_on + 0.020
                for p in preds
            )
            timing_miss = any(
                p.midi == r_m and onset_tol < abs(p.onset - r_on) <= 0.150
                for p in preds
            )

            if max_rms < cfg.noise_gate_rms:
                fn_cause = "01_noise_gate_blocked"
            elif blk_reasons.get("ghost_harm", 0) > 0:
                fn_cause = "02_decoder_harmonic_ghost_killed"
            elif blk_reasons.get("voice_cap_steal_fail", 0) > 0:
                fn_cause = "03_decoder_max6_steal_blocked"
            elif blk_reasons.get("adj_local_peak", 0) > 0 or blk_reasons.get("adj_same_frame", 0) > 0:
                fn_cause = "04_decoder_adjacent_suppressed"
            elif blk_reasons.get("reopen_cooldown", 0) > 0:
                fn_cause = "05_decoder_reopen_cooldown"
            elif already_active:
                fn_cause = "06_missed_reattack_active_voice"
            elif timing_miss:
                fn_cause = "07_timing_outside_50ms"
            elif max_op >= cfg.onset_thresh and max_fp < cfg.frame_on_thresh:
                fn_cause = "08_onset_ok_frame_below_058"
            elif max_op >= cfg.onset_thresh and best_streak < cfg.confirm_frames:
                fn_cause = "09_onset_ok_only_1frame_confirm"
            elif max_op < cfg.onset_thresh and max_fp >= cfg.frame_on_thresh:
                fn_cause = "10_frame_ok_low_onset_prob"
            else:
                fn_cause = "11_model_blind_both_low"

        note_records.append({
            "pack": pack,
            "track": name,
            "midi": r_m,
            "dur": r_dur,
            "poly": n_simul,
            "chord_pos": chord_pos,
            "harm_rel": harm_rel,
            "rms_db": _rms_to_db(max_rms),
            "max_op": max_op,
            "max_fp": max_fp,
            "hit": hit,
            "fn_cause": fn_cause,
        })

    return {
        "name": name,
        "pack": pack,
        "duration": duration,
        "ref_notes": ref_notes,
        "fp": fp,
        "op": op,
        "cp": cp,
        "offp": offp,
        "rms": rms,
        "metrics": metrics,
        "note_records": note_records,
    }


def summarize_v6_suite(title: str, outs: List[Dict]) -> Dict:
    ms = [o["metrics"] for o in outs]
    s = summarize_suite(ms)
    notes = [n for o in outs for n in o["note_records"]]
    missed = [n for n in notes if not n["hit"]]
    fn_counts = Counter(n["fn_cause"] for n in missed)

    print(f"\n{'=' * 94}")
    print(f" V6 FORENSICS: {title} ({len(outs)} tracks, {len(notes)} ref notes)")
    print(f"{'=' * 94}")
    print(
        f"Overall | Micro OnF1={s['micro_onset_f1']:.3f} (P={s['micro_onset_precision']:.3f}, R={s['micro_onset_recall']:.3f}) | "
        f"Macro OnF1={s['macro_onset_f1']:.3f} | Frame F1={s['macro_frame_f1']:.3f} | "
        f"OctErr={s['octave_error_rate']*100:.1f}% | MedLat={s['median_latency_ms']:.1f}ms"
    )

    print(f"\n--- FN TAXONOMY (Missed={len(missed)} / {len(notes)} = {100.0*len(missed)/max(1,len(notes)):.1f}%) ---")
    for cause in sorted(fn_counts.keys()):
        cnt = fn_counts[cause]
        sub = [n for n in missed if n["fn_cause"] == cause]
        print(
            f"  {cause:<36s}: {cnt:4d} ({100.0*cnt/max(1,len(missed)):5.1f}%) | "
            f"med_op={np.median([n['max_op'] for n in sub]):.2f} med_fp={np.median([n['max_fp'] for n in sub]):.2f} "
            f"med_rms={np.median([n['rms_db'] for n in sub]):5.1f}dB"
        )

    def _strat(label: str, fn, order=None):
        g = defaultdict(list)
        for n in notes:
            g[fn(n)].append(n)
        keys = order if order else sorted(g.keys())
        print(f"\n--- RECALL BY {label} ---")
        for k in keys:
            arr = g.get(k, [])
            if not arr:
                continue
            r = sum(1 for n in arr if n["hit"]) / len(arr)
            # Top FN cause in this bucket
            miss_k = [n for n in arr if not n["hit"]]
            top_c = Counter(n["fn_cause"] for n in miss_k).most_common(2)
            top_s = ", ".join(f"{c[3:]}:{cnt}" for c, cnt in top_c) if top_c else "-"
            print(
                f"  {str(k):<28s}: N={len(arr):4d} | R={r:.3f} | "
                f"med_op={np.median([n['max_op'] for n in arr]):.2f} med_fp={np.median([n['max_fp'] for n in arr]):.2f} | topFN=[{top_s}]"
            )

    _strat("EXACT POLYPHONY (1..6)", lambda n: f"{n['poly']}_notes", [f"{k}_notes" for k in range(1, 7)])
    _strat(
        "CHORD POSITION (poly>=3)",
        lambda n: n["chord_pos"],
        ["1_lowest_bass", "2_inner_string", "3_highest_treble"],
    )
    _strat(
        "HARMONIC OVERLAP IN CHORD",
        lambda n: n["harm_rel"],
        [
            "1_plus12_octave_of_lower",
            "2_plus19_twelfth_of_lower",
            "3_plus24_2oct_of_lower",
            "4_adjacent_semitone_in_chord",
            "5_non_harmonic_chord_tone",
        ],
    )
    _strat(
        "NOTE DURATION",
        lambda n: "<60ms" if n["dur"] < 0.06 else ("60-150ms" if n["dur"] < 0.15 else ("150-400ms" if n["dur"] < 0.40 else ">400ms")),
        ["<60ms", "60-150ms", "150-400ms", ">400ms"],
    )
    _strat(
        "PITCH REGISTER",
        lambda n: "Low E/A(36-49)" if n["midi"] <= 49 else ("Mid D/G(50-59)" if n["midi"] <= 59 else ("Upper B/e(60-71)" if n["midi"] <= 71 else "High(72-88)")),
        ["Low E/A(36-49)", "Mid D/G(50-59)", "Upper B/e(60-71)", "High(72-88)"],
    )

    # Extra 5-6 note chord FN breakdown
    dense_miss = [n for n in missed if n["poly"] >= 5]
    if dense_miss:
        print(f"\n--- 5-6 NOTE DENSE CHORD FN BREAKDOWN (N_missed={len(dense_miss)}) ---")
        for c, cnt in Counter(n["fn_cause"] for n in dense_miss).most_common():
            print(f"  {c:<36s}: {cnt:4d} ({100.0*cnt/len(dense_miss):5.1f}%)")

    return {
        "suite": title,
        "summary": s,
        "n_ref": len(notes),
        "n_missed": len(missed),
        "fn_causes": dict(fn_counts),
        "recall_by_poly": {
            str(k): round(sum(1 for n in notes if n["poly"] == k and n["hit"]) / max(1, sum(1 for n in notes if n["poly"] == k)), 4)
            for k in range(1, 7)
            if any(n["poly"] == k for n in notes)
        },
        "recall_by_harm": {
            hr: round(sum(1 for n in notes if n["harm_rel"] == hr and n["hit"]) / max(1, sum(1 for n in notes if n["harm_rel"] == hr)), 4)
            for hr in ("1_plus12_octave_of_lower", "2_plus19_twelfth_of_lower", "5_non_harmonic_chord_tone")
            if any(n["harm_rel"] == hr for n in notes)
        },
        "recall_by_pos": {
            pos: round(sum(1 for n in notes if n["chord_pos"] == pos and n["hit"]) / max(1, sum(1 for n in notes if n["chord_pos"] == pos)), 4)
            for pos in ("1_lowest_bass", "2_inner_string", "3_highest_treble")
            if any(n["chord_pos"] == pos for n in notes)
        },
    }


def run_decoder_ablations(label: str, outs: List[Dict], base_cfg: DecoderConfig) -> List[Dict]:
    print(f"\n--- COUNTERFACTUAL DECODER ABLATIONS ON CACHED v6 PROBS ({label}) ---")
    variants = [
        ("0_v6_baseline", base_cfg),
        ("1_no_picked_harm_ghost", copy.deepcopy(base_cfg)),
        ("2_frame_on_048_off_038", copy.deepcopy(base_cfg)),
        ("3_onset_026_frame_048", copy.deepcopy(base_cfg)),
        ("4_fast_reattack_038", copy.deepcopy(base_cfg)),
        ("5_confirm_1frame_strong", copy.deepcopy(base_cfg)),
    ]
    variants[1][1].harmonic_ghost_op_cap = 0.0
    variants[2][1].frame_on_thresh = 0.48
    variants[2][1].frame_off_thresh = 0.38
    variants[3][1].onset_thresh = 0.26
    variants[3][1].frame_on_thresh = 0.48
    variants[3][1].frame_off_thresh = 0.38
    variants[4][1].reattack_thresh = 0.38
    variants[4][1].cross_str_reattack_boost = 0.02
    variants[5][1].fast_onset_thresh = 0.50

    rows = []
    for vname, cfg in variants:
        ms = []
        for o in outs:
            preds, _ = decode_predictions(o["fp"], o["op"], o["cp"], o["rms"], cfg=cfg, offset_prob=o["offp"])
            ms.append(evaluate_track(o["name"], o["ref_notes"], preds, o["duration"]))
        s = summarize_suite(ms)
        rows.append({"variant": vname, **s})
        print(
            f"  {vname:<26s} -> Micro F1={s['micro_onset_f1']:.3f} "
            f"(P={s['micro_onset_precision']:.3f}, R={s['micro_onset_recall']:.3f}) | "
            f"FrF1={s['macro_frame_f1']:.3f} | Oct={s['octave_error_rate']*100:.1f}% | Lat={s['median_latency_ms']:.1f}ms"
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
    ap = argparse.ArgumentParser(description="FretMIDI v6 Validation-Only Error & 6-String Polyphony Forensics")
    ap.add_argument("--ckpt", type=str, default=str(root / "checkpoints" / "causal_guitar_v6_final.pt"))
    ap.add_argument("--max-gs-comp", type=int, default=24)
    ap.add_argument("--max-gs-solo", type=int, default=8)
    ap.add_argument("--max-gt-per-pack", type=int, default=6)
    ap.add_argument("--max-gt-sec", type=float, default=60.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", type=str, default=str(root / "data" / "forensics_v6_summary.json"))
    args = ap.parse_args()

    device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    model, fe = _load_v6(Path(args.ckpt), device)
    poly_cfg = DecoderConfig(mode="poly", max_voices=6)

    report: Dict = {"checkpoint": str(args.ckpt), "suites": {}, "ablations": {}}

    # 1. GuitarSet Val Player 04 (heavily stratified on comp tracks for 4/5/6-string chords!)
    gs_splits = get_guitarset_splits(root / "guitarset" if (root / "guitarset").exists() else root / "data" / "guitarset")
    val_pairs = gs_splits["val"]
    comp_pairs = [(w, j) for w, j in val_pairs if "_comp" in j.stem][: args.max_gs_comp]
    solo_pairs = [(w, j) for w, j in val_pairs if "_solo" in j.stem][: args.max_gs_solo]
    gs_val = GuitarSetCache(comp_pairs + solo_pairs)
    print(f"[v6 Forensics] Running on {len(gs_val)} GuitarSet Val P04 tracks ({len(comp_pairs)} comp + {len(solo_pairs)} solo)...", flush=True)
    gs_outs = [
        analyze_track_v6(it["name"], it["audio"], it["notes"], it["duration"], model, fe, device, poly_cfg, pack="guitarset_p04_val")
        for it in gs_val.items
    ]
    report["suites"]["guitarset_p04_val"] = summarize_v6_suite("GuitarSet Val Player 04", gs_outs)
    report["ablations"]["guitarset_p04_val"] = run_decoder_ablations("GuitarSet Val P04", gs_outs, poly_cfg)

    # 2. IDMT-SMT-Guitar Val (ALL 74 tracks — separate dataset3 polyphonic vs dataset2 licks!)
    idmt_val = IdmtGuitarCache(root / "data" / "idmt_guitar", split="val")
    print(f"\n[v6 Forensics] Running on {len(idmt_val)} IDMT-SMT-Guitar Val electric tracks...", flush=True)
    idmt_outs = [
        analyze_track_v6(it["name"], it["audio"], it["notes"], it["duration"], model, fe, device, poly_cfg, pack=it["pack"])
        for it in idmt_val.items
    ]
    report["suites"]["idmt_val_all"] = summarize_v6_suite("IDMT Electric Val (All 74 tracks)", idmt_outs)
    idmt_d3 = [o for o in idmt_outs if o["pack"] == "idmt_dataset3"]
    if idmt_d3:
        report["suites"]["idmt_val_d3_poly"] = summarize_v6_suite("IDMT dataset3 Polyphonic Electric Pieces", idmt_d3)
    report["ablations"]["idmt_val_all"] = run_decoder_ablations("IDMT Val All", idmt_outs, poly_cfg)
    if idmt_d3:
        report["ablations"]["idmt_val_d3_poly"] = run_decoder_ablations("IDMT dataset3 Polyphonic", idmt_d3, poly_cfg)

    # 3. Guitar-TECHS Val-Side Electric DI (P2_chords + P2_techniques — NEVER P3_music!)
    gt_dir = root / "data" / "guitar_techs"
    gt_items: List[Dict] = []
    for pk in ("P2_chords", "P2_techniques"):
        c = GuitarTechsCache(gt_dir, [pk], min_xcorr_z=3.0)
        items = [_slice_item(it, args.max_gt_sec) for it in c.items]
        if len(items) > args.max_gt_per_pack:
            idxs = np.linspace(0, len(items) - 1, args.max_gt_per_pack, dtype=int)
            items = [items[i] for i in idxs]
        gt_items.extend(items)
    print(f"\n[v6 Forensics] Running on {len(gt_items)} Guitar-TECHS P2_chords + P2_techniques tracks...", flush=True)
    gt_outs = [
        analyze_track_v6(it["name"], it["audio"], it["notes"], it["duration"], model, fe, device, poly_cfg, pack=it["pack"])
        for it in gt_items
    ]
    report["suites"]["guitartechs_p2_val"] = summarize_v6_suite("Guitar-TECHS P2_chords + P2_techniques", gt_outs)
    report["ablations"]["guitartechs_p2_val"] = run_decoder_ablations("Guitar-TECHS P2_chords+tech", gt_outs, poly_cfg)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved v6 forensics summary -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

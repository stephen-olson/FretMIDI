"""
FretMIDI v7 Laser-Focused Validation-Only Forensics (`ml/forensics_v7.py`) — ZERO TEST LEAKAGE!

Hardcoded zero-leakage guard:
  - NEVER touches GuitarSet Player 05 or Guitar-TECHS P3_music!
  - Evaluates `checkpoints/causal_guitar_v7_final.pt` (`CausalFrontendV4` 46ch + `CausalGuitarNetV7` arch_v=5)
    strictly on:
      1. `chord6_bench` (ALL 10 tracks / 80 six-note chords / 480 notes): exact X-ray of ALL imperfect chords
         (track, string, MIDI, max_op, max_fp_50ms, max_fp_200ms, delta_fp, first_fp>=0.64 ms, exact blocker!)
      2. GuitarSet Val Player 04 (ALL 60 tracks): exact root cause of v7's +0.8% OctErr jump
         (-12 sub-octave vs +12 2nd-harmonic vs +19, style, comp vs solo, trigger path, note duration,
         counterfactual confirm_frames=2) + remaining FN breakdown & Frame-vs-Onset chasm!
      3. IDMT Electric Val (ALL 74 tracks + `dataset3` polyphonic) & Guitar-TECHS `P2_chords`/`P2_techniques`/`P2_scales`:
         exact quantification of the **Frame-vs-Onset chasm** (how many missed notes ALREADY show a clean
         causal `Δframe = post_fp - pre_fp` rise while `onset_prob < 0.38`!) + counterfactual `Δframe -> Onset` test!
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

from frontend import CausalFrontendV4, SR, HOP, MIDI_MIN, MIDI_MAX, N_SEMITONES
from model import build_model
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, summarize_suite, _max_bipartite_matching, PredNote
from dataset_guitarset import get_guitarset_splits
from dataset_guitartechs import GuitarTechsCache
from dataset_idmt import IdmtGuitarCache
from train import GuitarSetCache
from synth_guitar import load_wav
from chord6_bench import score_chord6_track


def _assert_zero_leakage(name: str, pack: str = "") -> None:
    p_low = pack.lower()
    n_low = name.lower()
    if p_low == "p3_music" or "p3_music" in n_low:
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: Refusing P3_music ({name!r}, {pack!r})")
    if p_low not in ("synthetic_bench", "chord6_bench") and ("guitarset" in p_low or p_low == "") and name.startswith("05_"):
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: Refusing GuitarSet Player 05 ({name!r}, {pack!r})")


def _rms_to_db(v: float) -> float:
    return 20.0 * math.log10(max(float(v), 1e-7))


def _load_v7(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, CausalFrontendV4]:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch_v = int(state.get("arch_version", 5))
    c_fine = int(state.get("c_fine", 40))
    c_semi = int(state.get("c_semi", 64))
    model = build_model(arch_version=arch_v, c_fine=c_fine, c_semi=c_semi).to(device).eval()
    model.load_state_dict(state["model"])
    return model, CausalFrontendV4(SR)


def _predict_v7(
    model: torch.nn.Module,
    feats: np.ndarray,
    device: torch.device,
    chunk_frames: int = 2048,
    context_frames: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _slice_item(it: Dict, max_sec: float) -> Dict:
    if max_sec <= 0 or it["duration"] <= max_sec:
        return it
    n_samp = int(round(max_sec * SR))
    aud = it["audio"][:n_samp]
    dur = len(aud) / float(SR)
    notes = [n for n in it["notes"] if float(n["offset"]) <= dur - 0.08]
    return {**it, "audio": aud, "duration": dur, "notes": notes}


def _match_onset(ref_notes: List[Dict], preds: List[PredNote], tol: float = 0.050):
    adj = [[] for _ in range(len(ref_notes))]
    for i, r in enumerate(ref_notes):
        r_on, r_m = float(r["onset"]), int(r["midi"])
        for j, p in enumerate(preds):
            if p.midi == r_m and abs(p.onset - r_on) <= tol:
                adj[i].append(j)
    matched = _max_bipartite_matching(adj, len(preds))
    return {i: j for i, j in matched}, {j: i for i, j in matched}


def _compute_delta_frame_boosted_onset(
    fp: np.ndarray,
    op: np.ndarray,
    lookback: int = 4,
    gain: float = 0.65,
    min_fp: float = 0.55,
) -> np.ndarray:
    """
    Strictly causal counterfactual test of Bi-Coupled `ΔFrame -> Onset`:
      delta_fp[t] = ReLU(fp[t] - min(fp[t-lookback : t]))
      op_eff[t]   = max(op[t], gain * delta_fp[t] * (fp[t] >= min_fp))
    """
    T, F = fp.shape
    dfp = np.zeros_like(fp)
    for t in range(1, T):
        t0 = max(0, t - lookback)
        prev_min = fp[t0:t].min(axis=0)
        dfp[t] = np.maximum(0.0, fp[t] - prev_min)
    boost = gain * dfp * (fp >= min_fp).astype(np.float32)
    return np.maximum(op, np.clip(boost, 0.0, 0.99)).astype(np.float32)


def analyze_track_v7(
    name: str,
    audio: np.ndarray,
    ref_notes: List[Dict],
    duration: float,
    model: torch.nn.Module,
    fe: CausalFrontendV4,
    device: torch.device,
    cfg: DecoderConfig,
    pack: str = "",
) -> Dict:
    _assert_zero_leakage(name, pack)
    feats, rms = fe.extract(audio)
    fp, op, cp, offp = _predict_v7(model, feats, device)
    preds, _ = decode_predictions(fp, op, cp, rms, cfg=cfg, offset_prob=offp)
    metrics = evaluate_track(name, ref_notes, preds, duration)
    matched_ref, matched_pred = _match_onset(ref_notes, preds, tol=0.050)

    T = fp.shape[0]
    hop_sec = float(HOP) / float(SR)
    onset_tol = 0.050

    # 1. Per-note Frame-vs-Onset Chasm analysis
    fn_records = []
    for i, r in enumerate(ref_notes):
        if i in matched_ref:
            continue
        r_on, r_off, r_m = float(r["onset"]), float(r["offset"]), int(r["midi"])
        s = r_m - MIDI_MIN
        if not (0 <= s < N_SEMITONES):
            continue
        f_on = int(math.floor(r_on / hop_sec))
        w0, w1 = max(0, f_on - 2), min(T, f_on + 9)       # [-12ms, +52ms]
        w_ext = min(T, f_on + 35)                          # up to +200ms
        pre0 = max(0, f_on - 6)
        pre1 = max(pre0 + 1, f_on)
        if w0 >= w1:
            continue

        pre_fp = float(fp[pre0:pre1, s].min()) if pre0 < pre1 else 0.0
        pre_fp_mean = float(fp[pre0:pre1, s].mean()) if pre0 < pre1 else 0.0
        max_op_50 = float(op[w0:w1, s].max())
        max_fp_50 = float(fp[w0:w1, s].max())
        max_fp_200 = float(fp[w0:w_ext, s].max()) if w0 < w_ext else max_fp_50
        max_op_200 = float(op[w0:w_ext, s].max()) if w0 < w_ext else max_op_50
        delta_fp_50 = max(0.0, max_fp_50 - pre_fp)
        delta_fp_200 = max(0.0, max_fp_200 - pre_fp)
        max_rms_db = _rms_to_db(float(rms[w0:w1].max()))

        # First frame where fp >= 0.64 (latency of frame head!)
        first_fp_ms = None
        for tt in range(max(0, f_on), w_ext):
            if fp[tt, s] >= cfg.frame_on_thresh:
                first_fp_ms = ((tt + 1) * hop_sec - r_on) * 1000.0
                break

        already_active = any(
            p.midi == r_m and p.onset < r_on - onset_tol and p.offset > r_on + 0.020
            for p in preds
        )
        late_match = [p for p in preds if p.midi == r_m and onset_tol < (p.onset - r_on) <= 0.250]
        early_match = [p for p in preds if p.midi == r_m and -0.150 <= (p.onset - r_on) < -onset_tol]
        oct_sub = any(abs(p.midi - r_m) == 12 and abs(p.onset - r_on) <= onset_tol for p in preds)

        # Clean frame rise while onset missed -> THE FRAME-VS-ONSET CHASM!
        frame_rose_clean_50 = (max_fp_50 >= cfg.frame_on_thresh and delta_fp_50 >= 0.35 and max_op_50 < cfg.onset_thresh)
        frame_rose_clean_200 = (max_fp_200 >= cfg.frame_on_thresh and delta_fp_200 >= 0.35 and max_op_50 < cfg.onset_thresh)
        frame_saw_it_any = (max_fp_200 >= cfg.frame_on_thresh)

        if already_active:
            cause = "1_missed_reattack_active_voice"
        elif late_match:
            cause = "2_late_timing_50_250ms"
        elif early_match:
            cause = "3_early_timing_lt_m50ms"
        elif frame_rose_clean_50:
            cause = "4_CHASM_frame_rose_50ms_onset_missed"
        elif frame_rose_clean_200:
            cause = "5_CHASM_frame_rose_late_onset_missed"
        elif max_op_50 >= cfg.onset_thresh and max_fp_50 < cfg.frame_on_thresh:
            cause = "6_onset_ok_frame_below_064"
        elif oct_sub:
            cause = "7_octave_substitution"
        elif max_fp_50 >= cfg.frame_on_thresh and max_op_50 < cfg.onset_thresh:
            cause = "8_frame_high_pre_high_low_op"
        elif max_fp_200 < 0.50:
            cause = "9_model_blind_frame_lt_050"
        else:
            cause = "10_other_decoder_or_borderline"

        fn_records.append({
            "pack": pack,
            "track": name,
            "midi": r_m,
            "string": r.get("string"),
            "chord_id": r.get("chord_id"),
            "chord_name": r.get("chord_name", ""),
            "expr": r.get("expression", ""),
            "dur": float(r_off - r_on),
            "rms_db": max_rms_db,
            "pre_fp": pre_fp,
            "pre_fp_mean": pre_fp_mean,
            "max_op_50": max_op_50,
            "max_fp_50": max_fp_50,
            "max_fp_200": max_fp_200,
            "max_op_200": max_op_200,
            "delta_fp_50": delta_fp_50,
            "delta_fp_200": delta_fp_200,
            "first_fp_ms": first_fp_ms,
            "frame_rose_50": frame_rose_clean_50,
            "frame_rose_200": frame_rose_clean_200,
            "frame_saw_any": frame_saw_it_any,
            "late_ms": ((late_match[0].onset - r_on) * 1000.0) if late_match else None,
            "cause": cause,
        })

    # 2. Detailed Octave Error FP Forensics (-12 sub-octave vs +12 2nd-harmonic vs +19/+24)
    oct_fp_records = []
    for j, p in enumerate(preds):
        if j in matched_pred:
            continue
        active_refs = [
            int(r["midi"])
            for r in ref_notes
            if (float(r["onset"]) - onset_tol) <= p.onset <= (float(r["offset"]) + 0.03)
        ]
        diffs = [p.midi - rm for rm in active_refs]
        oct_dir = None
        src_midi = None
        if 12 in diffs:
            oct_dir = "+12_upper_harmonic"
            src_midi = p.midi - 12
        elif -12 in diffs:
            oct_dir = "-12_sub_octave"
            src_midi = p.midi + 12
        if oct_dir is None:
            continue

        s = p.midi - MIDI_MIN
        f_on = int(np.clip(round(p.onset / hop_sec) - 1, 0, T - 1))
        f0 = max(0, f_on - 1)
        f1 = min(T, f_on + 3)
        op_at = float(op[f0:f1, s].max()) if (0 <= s < N_SEMITONES and f0 < f1) else 0.0
        fp_at = float(fp[f_on, s]) if 0 <= s < N_SEMITONES else 0.0
        fp_next = float(fp[min(T - 1, f_on + 1), s]) if 0 <= s < N_SEMITONES else 0.0
        # Would confirm_frames=2 have rejected this 1-frame blip?
        one_frame_blip = (fp_next < cfg.frame_on_thresh and op_at < 0.66)
        dur_ms = (p.offset - p.onset) * 1000.0
        style = name.split("_")[1].split("-")[0] if "_" in name and "-" in name else pack
        mode = "comp" if "_comp" in name else ("solo" if "_solo" in name else "other")

        oct_fp_records.append({
            "track": name,
            "style": style,
            "mode": mode,
            "dir": oct_dir,
            "pred_midi": p.midi,
            "src_midi": src_midi,
            "dur_ms": dur_ms,
            "op_at": op_at,
            "fp_at": fp_at,
            "fp_next": fp_next,
            "one_frame_blip": one_frame_blip,
            "n_active_refs": len(set(active_refs)),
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
        "preds": preds,
        "metrics": metrics,
        "fn_records": fn_records,
        "oct_fp_records": oct_fp_records,
    }


def summarize_suite_v7(title: str, outs: List[Dict], base_cfg: DecoderConfig) -> Dict:
    ms = [o["metrics"] for o in outs]
    s = summarize_suite(ms)
    fns = [r for o in outs for r in o["fn_records"]]
    octs = [r for o in outs for r in o["oct_fp_records"]]
    n_ref = sum(len(o["ref_notes"]) for o in outs)

    print(f"\n{'=' * 96}")
    print(f" V7 FORENSICS: {title} ({len(outs)} tracks, {n_ref} ref notes, {len(fns)} missed)")
    print(f"{'=' * 96}")
    print(
        f"Overall | Micro OnF1={s['micro_onset_f1']:.3f} (P={s['micro_onset_precision']:.3f}, R={s['micro_onset_recall']:.3f}) | "
        f"Macro OnF1={s['macro_onset_f1']:.3f} | Frame F1={s['macro_frame_f1']:.3f} | "
        f"OctErr={s['octave_error_rate']*100:.2f}% ({len(octs)} oct FPs) | MedLat={s['median_latency_ms']:.1f}ms"
    )

    # Frame-vs-Onset Chasm headline!
    n_chasm_50 = sum(1 for r in fns if r["frame_rose_50"])
    n_chasm_200 = sum(1 for r in fns if r["frame_rose_200"])
    n_frame_saw = sum(1 for r in fns if r["frame_saw_any"])
    n_late = sum(1 for r in fns if r["cause"] == "2_late_timing_50_250ms")
    print(
        f"CHASM   | Missed notes where Frame ALREADY rose cleanly (delta>=0.35, fp>=0.64, op<0.38): "
        f"{n_chasm_50}/{len(fns)} ({100.0*n_chasm_50/max(1,len(fns)):.1f}% in <=50ms), "
        f"{n_chasm_200}/{len(fns)} ({100.0*n_chasm_200/max(1,len(fns)):.1f}% in <=200ms) | "
        f"Any fp>=0.64 in <=200ms: {n_frame_saw}/{len(fns)} ({100.0*n_frame_saw/max(1,len(fns)):.1f}%)"
    )

    print("\n--- FN TAXONOMY ---")
    cc = Counter(r["cause"] for r in fns)
    for k in sorted(cc.keys()):
        cnt = cc[k]
        sub = [r for r in fns if r["cause"] == k]
        lat_s = ""
        lates = [r["late_ms"] for r in sub if r["late_ms"] is not None]
        if lates:
            lat_s = f" | med_late={np.median(lates):.1f}ms"
        print(
            f"  {k:<38s}: {cnt:4d} ({100.0*cnt/max(1,len(fns)):5.1f}%) | "
            f"op50={np.median([r['max_op_50'] for r in sub]):.2f} fp50={np.median([r['max_fp_50'] for r in sub]):.2f} "
            f"fp200={np.median([r['max_fp_200'] for r in sub]):.2f} dfp50={np.median([r['delta_fp_50'] for r in sub]):.2f}{lat_s}"
        )

    # Octave Error Deep Dive
    if octs:
        print(f"\n--- OCTAVE ERROR DEEP DIVE (N={len(octs)}, OctErr={s['octave_error_rate']*100:.2f}%) ---")
        by_dir = Counter(r["dir"] for r in octs)
        by_mode = Counter(r["mode"] for r in octs)
        by_style = Counter(r["style"] for r in octs)
        short_blips = sum(1 for r in octs if r["dur_ms"] < 60.0)
        one_fr = sum(1 for r in octs if r["one_frame_blip"])
        poly_ge3 = sum(1 for r in octs if r["n_active_refs"] >= 3)
        print(f"  Direction : {dict(by_dir)}")
        print(f"  Mode/Style: mode={dict(by_mode)} | top_styles={by_style.most_common(6)}")
        print(
            f"  Dynamics  : dur<60ms={short_blips}/{len(octs)} ({100.0*short_blips/len(octs):.1f}%) | "
            f"1-frame confirm_2 rejectable={one_fr}/{len(octs)} ({100.0*one_fr/len(octs):.1f}%) | "
            f"in chords(>=3)={poly_ge3}/{len(octs)} ({100.0*poly_ge3/len(octs):.1f}%) | "
            f"med_op={np.median([r['op_at'] for r in octs]):.2f} med_fp={np.median([r['fp_at'] for r in octs]):.2f}"
        )
        # Register of source pitch spawning octave error
        def _reg(m):
            if m <= 49: return "Low E/A(36-49)"
            if m <= 59: return "Mid D/G(50-59)"
            if m <= 71: return "Upper B/e(60-71)"
            return "High(72-88)"
        print("  By (dir, src_reg):", Counter((r["dir"][:3], _reg(r["src_midi"])) for r in octs).most_common(8))

    # Fast Counterfactual Ablations on Cached v7 Probs (confirm=2 + Bi-Coupled ΔFrame->Onset!)
    print("\n--- COUNTERFACTUAL ABLATIONS (Cached v7 Probs: confirm_frames=2 & ΔFrame -> Onset) ---")
    abls = []
    # 0. Baseline
    abls.append(("0_v7_baseline", base_cfg, None))
    # 1. confirm_frames=2 (tests if confirm=1 caused +0.8% OctErr!)
    c1 = copy.deepcopy(base_cfg)
    c1.confirm_frames = 2
    c1.fast_onset_thresh = 0.62
    abls.append(("1_confirm2_fast062", c1, None))
    # 2. confirm_frames=2 + fast=0.55
    c2 = copy.deepcopy(base_cfg)
    c2.confirm_frames = 2
    c2.fast_onset_thresh = 0.55
    abls.append(("2_confirm2_fast055", c2, None))
    # 3. Causal ΔFrame -> Onset boost (gain=0.65, min_fp=0.64)
    abls.append(("3_dFrame_g065_fp064", base_cfg, (4, 0.65, 0.64)))
    # 4. Causal ΔFrame -> Onset boost (gain=0.80, min_fp=0.68) + confirm=2
    abls.append(("4_dFrame_g080_confirm2", c1, (4, 0.80, 0.68)))

    abl_rows = []
    for aname, cfg_a, df_params in abls:
        ms_a = []
        for o in outs:
            op_in = _compute_delta_frame_boosted_onset(o["fp"], o["op"], *df_params) if df_params else o["op"]
            pr, _ = decode_predictions(o["fp"], op_in, o["cp"], o["rms"], cfg=cfg_a, offset_prob=o["offp"])
            ms_a.append(evaluate_track(o["name"], o["ref_notes"], pr, o["duration"]))
        sa = summarize_suite(ms_a)
        abl_rows.append({"variant": aname, **sa})
        print(
            f"  {aname:<24s} -> Micro F1={sa['micro_onset_f1']:.3f} "
            f"(P={sa['micro_onset_precision']:.3f}, R={sa['micro_onset_recall']:.3f}) | "
            f"FrF1={sa['macro_frame_f1']:.3f} | Oct={sa['octave_error_rate']*100:.2f}% | Lat={sa['median_latency_ms']:.1f}ms"
        )

    return {
        "title": title,
        "summary": s,
        "n_ref": n_ref,
        "n_missed": len(fns),
        "chasm_50_pct": round(100.0 * n_chasm_50 / max(1, len(fns)), 2),
        "chasm_200_pct": round(100.0 * n_chasm_200 / max(1, len(fns)), 2),
        "frame_saw_200_pct": round(100.0 * n_frame_saw / max(1, len(fns)), 2),
        "fn_causes": dict(cc),
        "oct_dirs": dict(Counter(r["dir"] for r in octs)),
        "oct_one_frame_blip_pct": round(100.0 * sum(1 for r in octs if r["one_frame_blip"]) / max(1, len(octs)), 2),
        "ablations": abl_rows,
    }


def run_chord6_xray(root: Path, model: torch.nn.Module, fe: CausalFrontendV4, device: torch.device, cfg: DecoderConfig) -> Dict:
    bench_dir = root / "data" / "chord6_bench"
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    outs = []
    imperfect_rows = []
    miss_by_track: Dict[str, Counter] = defaultdict(Counter)
    miss_by_str: List[Counter] = [Counter() for _ in range(6)]
    frame_saw_missed = 0
    total_missed_notes = 0
    str_names = ("S1(E2)", "S2(A2)", "S3(D3)", "S4(G3)", "S5(B3)", "S6(E4)")

    print(f"\n{'=' * 100}")
    print(" V7 X-RAY: `chord6_bench` (ALL 10 tracks / 80 six-note chords — Exact Imperfect Chord Forensics)")
    print(f"{'=' * 100}")

    for item in manifest:
        gt = json.loads((bench_dir / item["gt"]).read_text())
        aud, _ = load_wav(bench_dir / item["wav"])
        out = analyze_track_v7(item["name"], aud, gt["notes"], float(gt["duration"]), model, fe, device, cfg, pack="chord6_bench")
        outs.append(out)
        cs = score_chord6_track(gt, out["preds"])

        # Per-track summary + exact imperfect chords
        fn_by_chord = defaultdict(list)
        for r in out["fn_records"]:
            fn_by_chord[r["chord_id"]].append(r)
            miss_by_track[item["name"]][r["cause"]] += 1
            if r["string"] is not None and 0 <= int(r["string"]) < 6:
                miss_by_str[int(r["string"])][r["cause"]] += 1
            total_missed_notes += 1
            if r["frame_saw_any"]:
                frame_saw_missed += 1

        n_imp = cs["n_chords"] - cs["exact_6of6_simul"]
        print(
            f"  {item['name']:<33s} | OnF1={out['metrics'].onset_f1:.3f} FrF1={out['metrics'].frame_f1:.3f} | "
            f"6/6Sim={cs['exact_6of6_simul']}/{cs['n_chords']} (imperfect={n_imp}) | "
            f"Lat={out['metrics'].median_latency_ms:4.1f}ms | causes={dict(miss_by_track[item['name']])}"
        )
        # Show up to 3 concrete missed-note examples per imperfect track
        if fn_by_chord:
            ex = []
            for cid in sorted(fn_by_chord.keys())[:3]:
                for r in fn_by_chord[cid][:2]:
                    sname = str_names[int(r["string"])] if r["string"] is not None else "?"
                    f_ms = f"{r['first_fp_ms']:.0f}ms" if r["first_fp_ms"] is not None else "never"
                    ex.append(
                        f"c{cid}({r['chord_name']}) {sname}/m{r['midi']}: {r['cause'][2:]} "
                        f"[op50={r['max_op_50']:.2f},fp50={r['max_fp_50']:.2f},fp200={r['max_fp_200']:.2f},fp>=.64@{f_ms}]"
                    )
            print("     -> " + "; ".join(ex))
            imperfect_rows.append({"track": item["name"], "imperfect_chords": n_imp, "causes": dict(miss_by_track[item["name"]])})

    print(
        f"\nCHORD6 X-RAY SUMMARY | Missed chord notes={total_missed_notes}/480 | "
        f"Frame ALREADY saw (fp>=0.64 in <=200ms): {frame_saw_missed}/{total_missed_notes} "
        f"({100.0*frame_saw_missed/max(1,total_missed_notes):.1f}%)!"
    )
    for k in range(6):
        print(f"  {str_names[k]} misses ({sum(miss_by_str[k].values()):2d}): {dict(miss_by_str[k])}")

    # Test ΔFrame -> Onset counterfactual on chord6_bench too!
    for label, df_p in (("0_v7_baseline", None), ("1_dFrame_g065_fp064", (4, 0.65, 0.64)), ("2_dFrame_g085_fp058", (4, 0.85, 0.58))):
        tot6 = tot5 = totch = 0
        ms = []
        for item, o in zip(manifest, outs):
            gt = json.loads((bench_dir / item["gt"]).read_text())
            op_in = _compute_delta_frame_boosted_onset(o["fp"], o["op"], *df_p) if df_p else o["op"]
            pr, _ = decode_predictions(o["fp"], op_in, o["cp"], o["rms"], cfg=cfg, offset_prob=o["offp"])
            cs = score_chord6_track(gt, pr)
            tot6 += cs["exact_6of6_simul"]
            tot5 += cs["ge_5of6"]
            totch += cs["n_chords"]
            ms.append(evaluate_track(o["name"], o["ref_notes"], pr, o["duration"]))
        s = summarize_suite(ms)
        print(
            f"  [chord6 abl] {label:<22s} -> 6/6Sim={tot6}/{totch} ({100.0*tot6/max(1,totch):.1f}%) | "
            f"5+/6={100.0*tot5/max(1,totch):.1f}% | OnF1={s['micro_onset_f1']:.3f} (P={s['micro_onset_precision']:.3f}, R={s['micro_onset_recall']:.3f}) | Oct={s['octave_error_rate']*100:.1f}%"
        )

    return {
        "total_missed_notes": total_missed_notes,
        "frame_saw_missed": frame_saw_missed,
        "frame_saw_pct": round(100.0 * frame_saw_missed / max(1, total_missed_notes), 2),
        "by_string": {str_names[k]: dict(miss_by_str[k]) for k in range(6)},
        "by_track": imperfect_rows,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="FretMIDI v7 Validation-Only Forensics")
    ap.add_argument("--ckpt", type=str, default=str(root / "checkpoints" / "causal_guitar_v7_final.pt"))
    ap.add_argument("--max-gs-val", type=int, default=60)
    ap.add_argument("--max-gt-per-pack", type=int, default=5)
    ap.add_argument("--max-gt-sec", type=float, default=45.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-json", type=str, default=str(root / "data" / "forensics_v7_summary.json"))
    args = ap.parse_args()

    device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    model, fe = _load_v7(Path(args.ckpt), device)
    poly_cfg = DecoderConfig(mode="poly", max_voices=6)

    report: Dict = {"checkpoint": str(args.ckpt), "suites": {}}

    # 1. chord6_bench X-Ray (ALL 10 tracks / 80 chords — fast ~4s!)
    report["chord6_xray"] = run_chord6_xray(root, model, fe, device, poly_cfg)

    # 2. GuitarSet Val Player 04 (ALL 60 tracks — NEVER Player 05!)
    gs_splits = get_guitarset_splits(root / "data" / "guitarset")
    gs_val = GuitarSetCache(gs_splits["val"][: args.max_gs_val])
    print(f"\n[v7 Forensics] Running on {len(gs_val)} GuitarSet Val Player 04 tracks...", flush=True)
    gs_outs = [
        analyze_track_v7(it["name"], it["audio"], it["notes"], it["duration"], model, fe, device, poly_cfg, pack="guitarset_p04_val")
        for it in gs_val.items
    ]
    report["suites"]["guitarset_p04_val"] = summarize_suite_v7("GuitarSet Val Player 04 (ALL 60 tracks)", gs_outs, poly_cfg)

    # 3. IDMT Electric Val (ALL 74 tracks + dataset3 polyphonic!)
    idmt_val = IdmtGuitarCache(root / "data" / "idmt_guitar", split="val")
    print(f"\n[v7 Forensics] Running on {len(idmt_val)} IDMT Electric Val tracks...", flush=True)
    idmt_outs = [
        analyze_track_v7(it["name"], it["audio"], it["notes"], it["duration"], model, fe, device, poly_cfg, pack=it["pack"])
        for it in idmt_val.items
    ]
    report["suites"]["idmt_val_all"] = summarize_suite_v7("IDMT Electric Val (All 74 tracks)", idmt_outs, poly_cfg)
    idmt_d3 = [o for o in idmt_outs if o["pack"] == "idmt_dataset3"]
    if idmt_d3:
        report["suites"]["idmt_val_d3_poly"] = summarize_suite_v7("IDMT dataset3 Polyphonic Electric Pieces", idmt_d3, poly_cfg)

    # 4. Guitar-TECHS Val-Side (P2_chords + P2_techniques + P2_scales — NEVER P3_music!)
    gt_dir = root / "data" / "guitar_techs"
    gt_items: List[Dict] = []
    for pk in ("P2_chords", "P2_techniques", "P2_scales"):
        c = GuitarTechsCache(gt_dir, [pk], min_xcorr_z=3.0)
        items = [_slice_item(it, args.max_gt_sec) for it in c.items]
        if len(items) > args.max_gt_per_pack:
            idxs = np.linspace(0, len(items) - 1, args.max_gt_per_pack, dtype=int)
            items = [items[i] for i in idxs]
        gt_items.extend(items)
    print(f"\n[v7 Forensics] Running on {len(gt_items)} Guitar-TECHS P2_chords/techniques/scales tracks (cap={args.max_gt_sec:.0f}s)...", flush=True)
    gt_outs = [
        analyze_track_v7(it["name"], it["audio"], it["notes"], it["duration"], model, fe, device, poly_cfg, pack=it["pack"])
        for it in gt_items
    ]
    report["suites"]["guitartechs_p2_val"] = summarize_suite_v7("Guitar-TECHS P2_chords + P2_techniques + P2_scales", gt_outs, poly_cfg)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved v7 forensics summary -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

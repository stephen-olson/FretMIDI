"""
Strict Validation-Only Decoder v5 Hyperparameter Tuner for FretMIDI v6.

Tunes MidiStateMachine / DecoderConfig thresholds STRICTLY on VALIDATION splits:
  1. GuitarSet Validation (Player 04 — 60 real recordings)
  2. IDMT-SMT-Guitar Electric DI Validation (strictly split='val')
  3. Synthetic DI Stress Suite (14 deterministic tracks)

ZERO-LEAKAGE GUARANTEE: NEVER loads or touches GuitarSet Player 05 or Guitar-TECHS P3_music!
Caches raw model probabilities once so coordinate/grid optimization across 200+ configs takes ~15s.
"""

from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from frontend import SR, N_CHANNELS, N_CHANNELS_V2, N_CHANNELS_V3, N_CHANNELS_V4, N_CHANNELS_V5
from model import build_model
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, summarize_suite, print_report
from dataset_guitarset import get_guitarset_splits
from train import GuitarSetCache, make_frontend, predict_track, predict_track_v8
from synth_guitar import load_wav
from hex_string_audit import evaluate_hex_string_accuracy

try:
    from dataset_idmt import IdmtGuitarCache
except ImportError:
    IdmtGuitarCache = None


def tune_on_validation(
    ckpt_path: Path,
    n_gs_val: int = 60,
    n_idmt_val: int = 40,
    save_json: Optional[Path] = None,
) -> Tuple[DecoderConfig, DecoderConfig]:
    root = Path(__file__).resolve().parent.parent
    bench_dir = root / "data" / "synthetic_bench"
    gs_dir = root / "data" / "guitarset"
    idmt_dir = root / "data" / "idmt_guitar"

    device = torch.device("cpu")
    torch.set_num_threads(1)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch_version = int(state.get("arch_version", 1))
    c_fine = int(state["c_fine"])
    c_semi = int(state["c_semi"])
    c_in = int(
        state.get(
            "c_in",
            N_CHANNELS_V5 if arch_version >= 6 else (N_CHANNELS_V4 if arch_version == 5 else (N_CHANNELS_V3 if arch_version >= 4 else (N_CHANNELS_V2 if arch_version == 3 else N_CHANNELS))),
        )
    )

    model = build_model(arch_version=arch_version, c_fine=c_fine, c_semi=c_semi, c_in=c_in).eval()
    model.load_state_dict(state["model"])
    fe = make_frontend(arch_version, SR)
    use_v8 = (arch_version >= 6)
    print(f"Loaded {ckpt_path.name} (arch_v={arch_version}, c_in={c_in}) — caching VALIDATION probabilities...", flush=True)

    def _pred(aud):
        if use_v8:
            return predict_track_v8(model, fe, aud, device)
        fp, op, cp, rms, offp = predict_track(model, fe, aud, device)
        return fp, op, cp, rms, offp, None, None

    # 1. Cache Synthetic Suite + 10s -46 dBFS 60/120/180 Hz Hum Guard
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    syn_cache = []
    for item in manifest:
        audio, _ = load_wav(bench_dir / item["wav"])
        gt = json.loads((bench_dir / item["gt"]).read_text())
        syn_cache.append((item, gt, *_pred(audio)))

    t_hum = np.arange(10 * SR, dtype=np.float32) / float(SR)
    hum_46 = (10.0 ** (-46.0 / 20.0)) * (
        np.sin(2.0 * np.pi * 60.0 * t_hum)
        + 0.5 * np.sin(2.0 * np.pi * 120.0 * t_hum)
        + 0.25 * np.sin(2.0 * np.pi * 180.0 * t_hum)
    ).astype(np.float32)
    hum_pred = _pred(hum_46)

    # 2. Cache GuitarSet Val (Player 04 ONLY — hard zero-leakage assert!)
    splits = get_guitarset_splits(gs_dir)
    gs_val = GuitarSetCache(splits["val"], max_tracks=n_gs_val)
    for it in gs_val.items:
        assert it["name"].startswith("04_"), f"LEAKAGE GUARD: non-Player-04 in val: {it['name']}"
    gs_cache = []
    for item in gs_val.items:
        gs_cache.append((item, *_pred(item["audio"])))

    # 3. Cache IDMT Electric DI Val (strictly split='val' — NEVER Guitar-TECHS P3_music!)
    el_cache = []
    if IdmtGuitarCache is not None and (idmt_dir / "aligned").exists():
        idmt_val = IdmtGuitarCache(idmt_dir, split="val", electric_only=True, min_notes=4, max_tracks=n_idmt_val)
        for item in idmt_val.items:
            assert item.get("split") == "val"
            el_cache.append((item, *_pred(item["audio"])))
    print(f"Cached Val splits: Synthetic={len(syn_cache)}, GuitarSet P04={len(gs_cache)}, IDMT Electric Val={len(el_cache)}", flush=True)

    def eval_poly_cfg(cfg: DecoderConfig):
        gs_res = []
        for item, fp, op, cp, rms, offp, strp, velp in gs_cache:
            pred, _ = decode_predictions(fp, op, cp, rms, cfg=cfg, offset_prob=offp, string_prob=strp, vel_prob=velp)
            gs_res.append(evaluate_track(item["name"], item["notes"], pred, item["duration"]))
        s_gs = summarize_suite(gs_res)

        el_res = []
        for item, fp, op, cp, rms, offp, strp, velp in el_cache:
            pred, _ = decode_predictions(fp, op, cp, rms, cfg=cfg, offset_prob=offp, string_prob=strp, vel_prob=velp)
            el_res.append(evaluate_track(item["name"], item["notes"], pred, item["duration"]))
        s_el = summarize_suite(el_res) if el_res else None

        syn_poly_res = []
        for item, gt, fp, op, cp, rms, offp, strp, velp in syn_cache:
            if item["mode"] != "poly":
                continue
            pred, pc = decode_predictions(fp, op, cp, rms, cfg=cfg, offset_prob=offp, string_prob=strp, vel_prob=velp)
            syn_poly_res.append(evaluate_track(
                item["name"], gt["notes"], pred, gt["duration"],
                ref_contours_midi=gt.get("contours_midi"), pred_contours_midi=pc,
            ))
        s_syn = summarize_suite(syn_poly_res)

        hum_notes, _ = decode_predictions(
            hum_pred[0], hum_pred[1], hum_pred[2], hum_pred[3],
            cfg=cfg, offset_prob=hum_pred[4], string_prob=hum_pred[5], vel_prob=hum_pred[6],
        )
        sil_pen = 0.50 * (s_syn["silence_false_triggers"] + len(hum_notes))
        stuck_pen = 0.08 * (s_gs["stuck_notes"] + s_syn["stuck_notes"] + (s_el["stuck_notes"] if s_el else 0))
        # Balanced Validation P/R/Oct/Latency guards (NEVER artificial 0.85 GS-P04 precision floor!)
        prec_pen = 0.30 * max(0.0, 0.78 - s_gs["micro_onset_precision"]) + 0.30 * max(0.0, 0.74 - s_gs["micro_onset_recall"])
        if s_el is not None:
            prec_pen += 0.30 * max(0.0, 0.84 - s_el["micro_onset_precision"])
        oct_pen = 0.35 * max(0.0, s_gs["octave_error_rate"] - 0.032)
        lat_pen = 0.012 * max(0.0, s_gs["median_latency_ms"] - 4.5)

        if s_el is not None:
            score = (
                0.34 * s_gs["micro_onset_f1"]
                + 0.30 * s_el["micro_onset_f1"]
                + 0.18 * s_syn["macro_onset_f1"]
                + 0.12 * (0.5 * s_gs["macro_frame_f1"] + 0.5 * s_el["macro_frame_f1"])
                + 0.06 * s_gs["macro_onset_offset_f1"]
                - sil_pen - stuck_pen - prec_pen - oct_pen - lat_pen
            )
        else:
            score = (
                0.48 * s_gs["micro_onset_f1"]
                + 0.26 * s_syn["macro_onset_f1"]
                + 0.16 * s_gs["macro_frame_f1"]
                + 0.10 * s_gs["macro_onset_offset_f1"]
                - sil_pen - stuck_pen - prec_pen - oct_pen - lat_pen
            )
        return score, s_gs, s_el, s_syn

    # Stage 1: Coarse grid over core onset / frame thresholds
    best_poly_score = -1e9
    best_poly_cfg = DecoderConfig(mode="poly", max_voices=6)

    for on_th in (0.24, 0.30, 0.36, 0.42):
        for fr_on in (0.42, 0.48, 0.54):
            for fast_on in (0.52, 0.62, 0.72):
                cfg = DecoderConfig(
                    mode="poly", max_voices=6,
                    onset_thresh=on_th,
                    frame_on_thresh=fr_on,
                    fast_onset_thresh=fast_on,
                    reattack_thresh=min(0.75, round(on_th + 0.14, 2)),
                )
                score, sgs, sel, ssyn = eval_poly_cfg(cfg)
                if score > best_poly_score:
                    best_poly_score = score
                    best_poly_cfg = cfg
                    el_s = f" elF1={sel['micro_onset_f1']:.3f}(P={sel['micro_onset_precision']:.2f})" if sel else ""
                    print(
                        f"  [Poly S1] score={score:.4f} gsF1={sgs['micro_onset_f1']:.3f}(P={sgs['micro_onset_precision']:.2f},lat={sgs['median_latency_ms']:.1f}ms)"
                        f"{el_s} syn={ssyn['macro_onset_f1']:.3f} | on={on_th} frOn={fr_on} fast={fast_on}",
                        flush=True,
                    )

    # Stage 2: Coordinate refinement over release, offset, legato & H/O-P/O fast-path
    coord_grid = [
        ("onset_thresh", sorted({round(max(0.18, min(0.55, best_poly_cfg.onset_thresh + d)), 2) for d in (-0.04, -0.02, 0.0, 0.02, 0.04)})),
        ("frame_on_thresh", sorted({round(max(0.32, min(0.65, best_poly_cfg.frame_on_thresh + d)), 2) for d in (-0.04, -0.02, 0.0, 0.02, 0.04)})),
        ("fast_onset_thresh", [0.46, 0.52, 0.58, 0.64, 0.70]),
        ("confirm_frames", [1, 2]),
        ("frame_off_thresh", [0.24, 0.28, 0.32, 0.36]),
        ("offset_thresh", [0.56, 0.64, 0.72, 0.82]),
        ("off_hold_frames", [2, 3, 4]),
        ("reattack_thresh", [0.40, 0.46, 0.52, 0.58]),
        ("legato_frame_thresh", [0.78, 0.82, 0.86, 0.90]),
        ("legato_hopo_frame_thresh", [0.62, 0.68, 0.74, 1.10]),  # 1.10 tests disabling H/O-P/O fast-path!
        ("harmonic_ghost_margin", [0.22, 0.28, 0.34]),
    ]
    for param, vals in coord_grid:
        for val in vals:
            d = asdict(best_poly_cfg)
            d[param] = val
            cfg = DecoderConfig(**d)
            score, sgs, sel, ssyn = eval_poly_cfg(cfg)
            if score > best_poly_score + 1e-5:
                best_poly_score = score
                best_poly_cfg = cfg
                el_s = f" elF1={sel['micro_onset_f1']:.3f}(P={sel['micro_onset_precision']:.2f})" if sel else ""
                print(
                    f"  [Poly S2 {param}={val}] score={score:.4f} gsF1={sgs['micro_onset_f1']:.3f}(P={sgs['micro_onset_precision']:.2f},lat={sgs['median_latency_ms']:.1f}ms)"
                    f"{el_s} syn={ssyn['macro_onset_f1']:.3f}",
                    flush=True,
                )

    # Stage 3: Tune Mono config on Synthetic Mono tracks
    best_mono_score = -1e9
    best_mono_cfg = DecoderConfig(**{**asdict(best_poly_cfg), "mode": "mono", "max_voices": 1})
    for on_th in (0.24, 0.30, 0.36, 0.42):
        for fr_on in (0.40, 0.48, 0.54, 0.60):
            for fast_on in (0.48, 0.56, 0.64):
                d = asdict(best_poly_cfg)
                d.update(mode="mono", max_voices=1, onset_thresh=on_th, frame_on_thresh=fr_on, fast_onset_thresh=fast_on)
                cfg = DecoderConfig(**d)
                syn_mono_res = []
                for item, gt, fp, op, cp, rms, offp, strp, velp in syn_cache:
                    if item["mode"] != "mono":
                        continue
                    pred, pc = decode_predictions(fp, op, cp, rms, cfg=cfg, offset_prob=offp, string_prob=strp, vel_prob=velp)
                    syn_mono_res.append(evaluate_track(
                        item["name"], gt["notes"], pred, gt["duration"],
                        ref_contours_midi=gt.get("contours_midi"), pred_contours_midi=pc,
                    ))
                sm = summarize_suite(syn_mono_res)
                score = 0.70 * sm["macro_onset_f1"] + 0.30 * sm["macro_frame_f1"] - 0.05 * sm["stuck_notes"]
                if score > best_mono_score:
                    best_mono_score = score
                    best_mono_cfg = cfg

    print("\n=== BEST VALIDATION-TUNED DECODER v7 CONFIG ===")
    print("Poly:", best_poly_cfg)
    print("Mono:", best_mono_cfg)

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps({"poly": asdict(best_poly_cfg), "mono": asdict(best_mono_cfg)}, indent=2))
        print(f"Saved tuned DecoderConfig JSON -> {save_json}")

    # Final validation reports (ZERO test data!)
    syn_all = []
    for item, gt, fp, op, cp, rms, offp, strp, velp in syn_cache:
        cfg = best_mono_cfg if item["mode"] == "mono" else best_poly_cfg
        pred, pc = decode_predictions(fp, op, cp, rms, cfg=cfg, offset_prob=offp, string_prob=strp, vel_prob=velp)
        syn_all.append(evaluate_track(
            item["name"], gt["notes"], pred, gt["duration"],
            ref_contours_midi=gt.get("contours_midi"), pred_contours_midi=pc,
        ))
    print_report(f"TUNED {ckpt_path.name} — Synthetic Suite", syn_all)

    gs_all = []
    for item, fp, op, cp, rms, offp, strp, velp in gs_cache:
        pred, _ = decode_predictions(fp, op, cp, rms, cfg=best_poly_cfg, offset_prob=offp, string_prob=strp, vel_prob=velp)
        gs_all.append(evaluate_track(item["name"], item["notes"], pred, item["duration"]))
    print_report(f"TUNED {ckpt_path.name} — GuitarSet Val (Player 04, {len(gs_cache)} tracks)", gs_all)

    if el_cache:
        el_all = []
        for item, fp, op, cp, rms, offp, strp, velp in el_cache:
            pred, _ = decode_predictions(fp, op, cp, rms, cfg=best_poly_cfg, offset_prob=offp, string_prob=strp, vel_prob=velp)
            el_all.append(evaluate_track(item["name"], item["notes"], pred, item["duration"]))
        print_report(f"TUNED {ckpt_path.name} — IDMT Electric DI Val ({len(el_cache)} tracks)", el_all)

    return best_poly_cfg, best_mono_cfg


if __name__ == "__main__":
    import argparse
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(root / "checkpoints" / "causal_guitar_v6.pt"))
    ap.add_argument("--gs-val", type=int, default=60)
    ap.add_argument("--idmt-val", type=int, default=40)
    ap.add_argument("--save-json", type=str, default=str(root / "checkpoints" / "decoder_v5_tuned.json"))
    args = ap.parse_args()
    tune_on_validation(Path(args.ckpt), n_gs_val=args.gs_val, n_idmt_val=args.idmt_val, save_json=Path(args.save_json))

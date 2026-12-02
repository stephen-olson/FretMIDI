"""
FretMIDI v14 Strict Zero-Leakage Validation & Dual-Head Decoder Sweep (`ml/sweep_v14.py`).

Uses ONLY the strict validation suites (NEVER test sets `GS P05`, `GT P3`, `EGDB Test`,
`data/synthetic_bench`, or `data/chord6_bench`):
  - GS04 (30 tracks, 04_* only)
  - EGDB_VAL (20 tracks, 196..215 only)
  - IDMT_VAL (20 tracks, val split only)
  - FF_0MS_VAL (12 rapid fingerstyle 0ms-gap tracks, zero-leakage DI notes)
  - CH4_MIC (10 room-mic 4-chord tracks)
  - CH6 (10 6-string barre/open chord tracks)
  - HUM46 (10s -46 dBFS 60/120/180 Hz hum guard — must emit 0 notes!)

Modes:
  - `--web-only`: Phase 4A Gate comparing `v12_web_best` (`v13` config, `0.7274`) vs
    `v14_web_best` (Dual-Head Live 0ms & Studio +11.6ms).
  - Default (full Phase 4C): sweeps Titan/Web ensemble blend + Dual-Head DecoderConfig
    for Native Live/Studio and Standalone Web Live/Studio, saving
    `checkpoints/decoder_v14_tuned.json`.
"""

from __future__ import annotations
import argparse
import gc
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from frontend import CausalFrontendV7, SR
from model import build_model
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, summarize_suite
from dataset_guitarset import get_guitarset_splits
from dataset_idmt import IdmtGuitarCache
import train as base_train
import train_v10 as t10
import train_v11 as t11
from aug_v12 import (
    apply_room_mic_aug,
    build_ff_0ms_val_suite,
    sample_uneven_chord_chunk,
)

# Globals for fork-based multiprocessing pool (zero copy-on-write overhead)
_G_V14_T = None
_G_V14_W = None
_G_V14_PRE = None
_G_V12_T = None
_G_V12_W = None


def load_strict_val_tracks(fe: CausalFrontendV7) -> Dict[str, List[Tuple]]:
    splits = get_guitarset_splits(ROOT / "data/guitarset")
    gs_train = base_train.GuitarSetCache(splits["train"])
    gt_packs = base_train._discover_gt_train_packs(ROOT / "data/guitar_techs", ["AUTO"])
    gt_train = base_train.GuitarTechsCache(ROOT / "data/guitar_techs", gt_packs, min_xcorr_z=3.0)
    idmt_train = IdmtGuitarCache(ROOT / "data/idmt_guitar", split="train", electric_only=False, min_notes=0)
    base_train._assert_zero_test_leakage(gs_train, gt_train, idmt_train)

    chord6_bank = base_train.RealDISingleNoteBank(gt_train=gt_train, idmt_train=idmt_train)
    t10.augment_bank_with_egfxset(chord6_bank, ROOT / "data/egfxset")

    gs_val_c = base_train.GuitarSetCache(splits["val"])
    for it in gs_val_c.items:
        assert it["name"].startswith("04_") and not it["name"].startswith("05_"), f"LEAKAGE: {it['name']}"
    gs04 = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["audio"])) for it in gs_val_c.items[::2]]

    egdb_val = t10.EgdbCache(ROOT / "data/egdb", split="val")
    for it in egdb_val.items:
        nm = it["name"]
        assert not any(f"_{idx}" in nm for idx in range(216, 241)), f"LEAKAGE: {nm}"
    eg_list = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["pcm16"].astype(np.float32) / 32768.0)) for it in egdb_val.items]

    idmt_val_c = IdmtGuitarCache(ROOT / "data/idmt_guitar", split="val", electric_only=True, min_notes=4)
    id_list = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["audio"])) for it in idmt_val_c.items[::3][:20]]

    rng_v = np.random.default_rng(121212)
    ch4_mic = []
    for k in range(10):
        a, n, _ = sample_uneven_chord_chunk(chord6_bank, rng_v, int(4.5 * SR), 4.5)
        if k % 2 == 1:
            a = apply_room_mic_aug(a, rng_v)
        ch4_mic.append((f"ch4_mic_{k}", n, 4.5, *t11._extract_leveled(fe, a)))

    ch6 = []
    for k in range(10):
        a, n, _ = base_train._sample_real_di_6chord(chord6_bank, rng_v, int(4.0 * SR), 4.0, c4_hard=True)
        if k % 2 == 1:
            a = (a * (10.0 ** (-10.0 / 20.0))).astype(np.float32)
        ch6.append((f"ch6_{k}", n, 4.0, *t11._extract_leveled(fe, a)))

    ff_raw = build_ff_0ms_val_suite(chord6_bank, n_tracks=12, chunk_sec=4.5, seed=131313)
    ff_list = [(nm, nts, dur, *t11._extract_leveled(fe, aud)) for nm, nts, dur, aud in ff_raw]

    t_hum = np.arange(10 * SR, dtype=np.float32) / float(SR)
    hum_46 = (
        0.55 * np.sin(2.0 * np.pi * 60.0 * t_hum)
        + 0.30 * np.sin(2.0 * np.pi * 120.0 * t_hum)
        + 0.15 * np.sin(2.0 * np.pi * 180.0 * t_hum)
    ).astype(np.float32)
    hum_46 *= (10.0 ** (-46.0 / 20.0)) / float(np.sqrt(np.mean(hum_46 ** 2)) + 1e-12)
    hum_list = [("hum46", [], 10.0, *t11._extract_leveled(fe, hum_46))]

    return {
        "GS04": gs04,
        "EGDB_VAL": eg_list,
        "IDMT_VAL": id_list,
        "FF_0MS_VAL": ff_list,
        "CH4_MIC": ch4_mic,
        "CH6": ch6,
        "HUM46": hum_list,
    }


@torch.no_grad()
def _forward_chunked(model: torch.nn.Module, feats: np.ndarray, device: torch.device, c_in: int):
    x_in = feats[:, :c_in, :]
    T = int(x_in.shape[0])
    step, ov = 1024, 192
    if T <= step + ov:
        xb = torch.from_numpy(x_in).unsqueeze(0).to(device)
        o = model(xb)
        return [t[0].cpu() for t in o]

    win = step + ov
    n_chunks = max(1, (T + step - 1) // step)
    pad_right = n_chunks * step - T
    fp = np.pad(x_in, ((ov, pad_right), (0, 0), (0, 0)))
    outs_all = None
    for i in range(n_chunks):
        chunk = fp[i * step : i * step + win]
        xb = torch.from_numpy(chunk).unsqueeze(0).to(device)
        o = model(xb)
        trimmed = [t[0, ov:].cpu() for t in o]
        if outs_all is None:
            outs_all = [[c] for c in trimmed]
        else:
            for k, c in enumerate(trimmed):
                outs_all[k].append(c)
    return [torch.cat(lst, dim=0)[:T] for lst in outs_all]


@torch.no_grad()
def cache_model_outputs(ckpt_path: Path, val_suites: Dict[str, List[Tuple]], device: torch.device):
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch_v = int(st.get("arch_version", 9))
    c_fine = int(st["c_fine"])
    c_semi = int(st["c_semi"])
    c_in = int(st.get("c_in", 72 if arch_v == 10 else 60))
    model = build_model(arch_version=arch_v, c_fine=c_fine, c_semi=c_semi, c_in=c_in).to(device)
    model.load_state_dict(st["model"])
    model.eval()

    out: Dict[str, List[Tuple]] = {}
    for k, items in val_suites.items():
        lst = []
        for nm, nts, dur, feats, rms in items:
            o = _forward_chunked(model, feats, device, c_in=c_in)
            fl, ol, cl, offl, strl, vell = o[:6]
            artp = torch.softmax(o[6], dim=-1).numpy().astype(np.float16) if len(o) >= 7 else None
            reattp = torch.sigmoid(o[7]).numpy().astype(np.float16) if len(o) >= 9 else None
            agep = torch.sigmoid(o[8]).numpy().astype(np.float16) if len(o) >= 9 else None
            tensors = (
                torch.sigmoid(fl).numpy().astype(np.float16),
                torch.sigmoid(ol).numpy().astype(np.float16),
                torch.sigmoid(cl).numpy().astype(np.float16),
                torch.sigmoid(offl).numpy().astype(np.float16),
                torch.softmax(strl, dim=-1).numpy().astype(np.float16),
                torch.sigmoid(vell).numpy().astype(np.float16),
                artp,
                reattp,
                agep,
            )
            lst.append((nm, nts, dur, rms, tensors))
        out[k] = lst

    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    return {"arch": arch_v, "suites": out}


def _load_cache(cache_path: Path, ckpt_path: Path):
    if not cache_path.exists():
        return None
    try:
        with open(cache_path, "rb") as f:
            blob = pickle.load(f)
        if (
            blob.get("schema") == 142
            and blob.get("ckpt") == str(ckpt_path)
            and abs(blob.get("mtime", 0.0) - ckpt_path.stat().st_mtime) < 1e-3
        ):
            return blob["data"]
    except Exception:
        return None
    return None


def _save_cache(cache_path: Path, ckpt_path: Path, data):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with open(tmp_p, "wb") as f:
        pickle.dump({"schema": 142, "ckpt": str(ckpt_path), "mtime": ckpt_path.stat().st_mtime, "data": data}, f, protocol=4)
    os.replace(tmp_p, cache_path)
    sz_mb = cache_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Saved atomic cache -> {cache_path} ({sz_mb:.1f} MB)", flush=True)


def _blend_heads(tp: Tuple, wb_t: Optional[Tuple], w_a: float, w_b: float) -> Tuple:
    if wb_t is None or w_b <= 0.0:
        return tuple(np.asarray(x, dtype=np.float32) if x is not None else None for x in tp)
    out = []
    for xa_raw, yb_raw in zip(tp, wb_t):
        if xa_raw is None:
            out.append(None)
        elif yb_raw is None:
            out.append(np.asarray(xa_raw, dtype=np.float32))
        else:
            out.append(w_a * np.asarray(xa_raw, dtype=np.float32) + w_b * np.asarray(yb_raw, dtype=np.float32))
    return tuple(out)


def _preblend_suite(pri_blob, aux_blob, w_pri: float, w_aux: float):
    suites_p = pri_blob["suites"]
    suites_a = aux_blob["suites"] if aux_blob is not None else None
    out = {}
    for k, lst_p in suites_p.items():
        lst_a = suites_a[k] if suites_a is not None else [None] * len(lst_p)
        out[k] = [
            (nm, nts, dur, rms, _blend_heads(pp, lst_a[idx][4] if (aux_blob is not None and w_aux > 0.0) else None, w_pri, w_aux))
            for idx, (nm, nts, dur, rms, pp) in enumerate(lst_p)
        ]
    return {"suites": out}


def _decode_track_worker(task):
    k, idx, w_pri, w_aux, cfg, source = task
    if source == "pre":
        nm, nts, dur, rms, tens = _G_V14_PRE["suites"][k][idx]
        fp, op, cp, offp, strp, velp, artp, reattp, agep = tens
    elif source == "web14":
        nm, nts, dur, rms, tens = _G_V14_W["suites"][k][idx]
        fp, op, cp, offp, strp, velp, artp, reattp, agep = _blend_heads(tens, None, 1.0, 0.0)
    elif source == "ens14":
        nm, nts, dur, rms, tens_p = _G_V14_T["suites"][k][idx]
        tens_a = _G_V14_W["suites"][k][idx][4] if (_G_V14_W is not None and w_aux > 0.0) else None
        fp, op, cp, offp, strp, velp, artp, reattp, agep = _blend_heads(tens_p, tens_a, w_pri, w_aux)
    elif source == "web12":
        nm, nts, dur, rms, tens = _G_V12_W["suites"][k][idx]
        fp, op, cp, offp, strp, velp, artp, reattp, agep = _blend_heads(tens, None, 1.0, 0.0)
    else:
        nm, nts, dur, rms, tens_p = _G_V12_T["suites"][k][idx]
        tens_a = _G_V12_W["suites"][k][idx][4] if (_G_V12_W is not None and w_aux > 0.0) else None
        fp, op, cp, offp, strp, velp, artp, reattp, agep = _blend_heads(tens_p, tens_a, w_pri, w_aux)

    pr, _ = decode_predictions(
        fp, op, cp, rms, cfg=cfg,
        offset_prob=offp, string_prob=strp, vel_prob=velp, artic_prob=artp,
        reattack_prob=reattp, age_prob=agep,
    )
    return k, evaluate_track(nm, nts, pr, dur)


def _score_suites(stats: Dict) -> float:
    avg_lat = 0.5 * (
        abs(stats["GS04"]["median_latency_ms"]) + abs(stats["EGDB_VAL"]["median_latency_ms"])
    )
    return float(
        0.22 * stats["GS04"]["micro_onset_f1"]
        + 0.22 * stats["EGDB_VAL"]["micro_onset_f1"]
        + 0.14 * stats["IDMT_VAL"]["micro_onset_f1"]
        + 0.22 * stats["FF_0MS_VAL"]["micro_onset_f1"]
        + 0.10 * stats["CH4_MIC"]["micro_onset_f1"]
        + 0.10 * stats["CH6"]["micro_onset_f1"]
        - 0.0020 * avg_lat
        - 0.06 * stats["GS04"]["octave_error_rate"]
        - 0.06 * stats["EGDB_VAL"]["octave_error_rate"]
    )


def eval_suite(w_pri: float, w_aux: float, cfg: DecoderConfig, pool, source: str):
    if source == "pre":
        src_map = _G_V14_PRE["suites"]
        h_tup = src_map["HUM46"][0]
    elif source == "web14":
        src_map = _G_V14_W["suites"]
        h_tup = src_map["HUM46"][0]
    elif source == "ens14":
        src_map = _G_V14_T["suites"]
        h_tup = src_map["HUM46"][0]
    elif source == "web12":
        src_map = _G_V12_W["suites"]
        h_tup = src_map["HUM46"][0]
    else:
        src_map = _G_V12_T["suites"]
        h_tup = src_map["HUM46"][0]

    _, _, _, h_rms, hp = h_tup
    ha = None
    if source == "ens14" and _G_V14_W is not None and w_aux > 0.0:
        ha = _G_V14_W["suites"]["HUM46"][0][4]
    elif source == "ens12" and _G_V12_W is not None and w_aux > 0.0:
        ha = _G_V12_W["suites"]["HUM46"][0][4]
    h_fp, h_op, h_cp, h_offp, h_str, h_vel, h_art, h_reatt, h_age = _blend_heads(hp, ha, w_pri, w_aux)
    h_pr, _ = decode_predictions(
        h_fp, h_op, h_cp, h_rms, cfg=cfg,
        offset_prob=h_offp, string_prob=h_str, vel_prob=h_vel, artic_prob=h_art,
        reattack_prob=h_reatt, age_prob=h_age,
    )
    if len(h_pr) > 0:
        return -99.0, {"hum_fp": len(h_pr)}

    keys = ("GS04", "EGDB_VAL", "IDMT_VAL", "FF_0MS_VAL", "CH4_MIC", "CH6")
    tasks = [(k, idx, w_pri, w_aux, cfg, source) for k in keys for idx in range(len(src_map[k]))]
    by_k = {k: [] for k in keys}
    for k, met in pool.map(_decode_track_worker, tasks, chunksize=2):
        by_k[k].append(met)
    stats = {"hum_fp": 0}
    for k in keys:
        stats[k] = summarize_suite(by_k[k])
    return _score_suites(stats), stats


def fmt_stats(score: float, st: Dict) -> str:
    if st.get("hum_fp", 0) > 0:
        return f"score={score:.2f} HUM_FP={st['hum_fp']}"
    parts = [f"score={score:.4f}"]
    for k in ("GS04", "EGDB_VAL", "IDMT_VAL", "FF_0MS_VAL", "CH4_MIC", "CH6"):
        if k in st:
            s = st[k]
            parts.append(
                f"{k}={s['micro_onset_f1']:.3f}(P={s['micro_onset_precision']:.2f},R={s['micro_onset_recall']:.2f},"
                f"L={s['median_latency_ms']:+.1f}ms,O={100*s['octave_error_rate']:.1f}%)"
            )
    return " | ".join(parts)


def _cfg_key(c: DecoderConfig):
    d = asdict(c)
    return tuple((k, round(v, 6) if isinstance(v, float) else v) for k, v in sorted(d.items()))


def _sweep_dual(init_cfg: DecoderConfig, eval_fn, tag: str):
    seen = {}
    def _cached(cand: DecoderConfig):
        k = _cfg_key(cand)
        if k not in seen:
            seen[k] = eval_fn(cand)
        return seen[k]

    best_cfg = init_cfg
    best_sc, best_st = _cached(best_cfg)
    print(f"\n[{tag} INIT] {fmt_stats(best_sc, best_st)}", flush=True)

    coord = [
        ("reattack_prob_thresh", [0.38, 0.44, 0.48, 0.52, 0.56, 0.62, 0.68]),
        ("reattack_prob_cross_boost", [0.0, 0.06, 0.10, 0.14]),
        ("reattack_min_age_frames", [4, 5, 6, 7]),
        ("age_scale", [0.0, 0.25, 0.45, 0.65, 0.80, 0.95]),
        ("onset_thresh", [0.20, 0.22, 0.24, 0.26, 0.28]),
        ("frame_on_thresh", [0.62, 0.65, 0.67, 0.69]),
        ("fast_onset_thresh", [0.42, 0.48, 0.52, 0.56]),
        ("fast_frame_on_thresh", [0.58, 0.62, 1.10]),
        ("fast_joint_sum", [1.04, 1.08, 1.12, 1.16]),
        ("frame_off_thresh", [0.48, 0.50, 0.52]),
        ("off_hold_frames", [1, 2, 3]),
        ("reopen_cooldown_frames", [2, 3, 4, 5]),
        ("harmonic_ghost_margin", [0.38, 0.42, 0.46, 0.50]),
        ("harmonic_ghost_op_cap", [0.40, 0.48, 0.52, 0.60]),
        ("chord_strum_frame_drop", [0.04, 0.06, 0.08, 0.10]),
        ("chord_change_reattack_drop", [0.0, 0.02, 0.04, 0.08]),
    ]
    if init_cfg.studio_mode:
        coord.insert(4, ("studio_confirm_veto_fp", [0.24, 0.30, 0.34, 0.40]))

    for p_idx in range(2):
        improved = False
        print(f"--- {tag} Coordinate Pass {p_idx + 1}/2 ---", flush=True)
        for param, vals in coord:
            for val in vals:
                d = asdict(best_cfg)
                d[param] = val
                cand = DecoderConfig(**d)
                sc, st = _cached(cand)
                if sc > best_sc + 1e-5:
                    best_sc, best_st, best_cfg = sc, st, cand
                    improved = True
                    print(f"  [P{p_idx + 1} {param}={val}] {fmt_stats(sc, st)}", flush=True)
        if not improved:
            print(f"  {tag} converged after pass {p_idx + 1}.", flush=True)
            break
    print(f"[{tag} WINNER] {fmt_stats(best_sc, best_st)}", flush=True)
    return best_cfg, best_sc, best_st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--titan", type=str, default=str(ROOT / "checkpoints/causal_guitar_v14_titan_best.pt"))
    ap.add_argument("--web", type=str, default=str(ROOT / "checkpoints/causal_guitar_v14_web_best.pt"))
    ap.add_argument("--v12-titan", type=str, default=str(ROOT / "checkpoints/causal_guitar_v12_titan_final.pt"))
    ap.add_argument("--v12-web", type=str, default=str(ROOT / "checkpoints/causal_guitar_v12_web_best.pt"))
    ap.add_argument("--v13-json", type=str, default=str(ROOT / "checkpoints/decoder_v13_tuned.json"))
    ap.add_argument("--cache-dir", type=str, default="/tmp/fretmidi_v14_cache")
    ap.add_argument("--web-only", action="store_true", help="Phase 4A Gate: compare v12_web vs v14_web only")
    ap.add_argument("--out-json", type=str, default=str(ROOT / "checkpoints/decoder_v14_tuned.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    web14_p = Path(args.web).resolve()
    titan14_p = Path(args.titan).resolve()
    web12_p = Path(args.v12_web).resolve() if args.v12_web else None
    titan12_p = Path(args.v12_titan).resolve() if args.v12_titan else None
    cache_dir = Path(args.cache_dir)

    print(f"=== FretMIDI Strict Zero-Leakage Dual-Head Sweep on {device} ({'WEB GATE' if args.web_only else 'FULL ENSEMBLE + WEB'}) ===", flush=True)

    c_w14 = _load_cache(cache_dir / "v14_web.pkl", web14_p)
    c_t14 = None if args.web_only else _load_cache(cache_dir / "v14_titan.pkl", titan14_p)
    c_w12 = _load_cache(cache_dir / "v12_web.pkl", web12_p) if (web12_p is not None and web12_p.exists()) else None
    c_t12 = None if (args.web_only or titan12_p is None or not titan12_p.exists()) else _load_cache(cache_dir / "v12_titan.pkl", titan12_p)

    need_extract = (c_w14 is None) or ((not args.web_only) and c_t14 is None) or (web12_p is not None and web12_p.exists() and c_w12 is None)
    if need_extract:
        fe = CausalFrontendV7(SR)
        val_suites = load_strict_val_tracks(fe)
        for k, lst in val_suites.items():
            print(f"  {k}: {len(lst)} strict val tracks", flush=True)
        if c_w14 is None:
            c_w14 = cache_model_outputs(web14_p, val_suites, device)
            _save_cache(cache_dir / "v14_web.pkl", web14_p, c_w14)
        if (not args.web_only) and c_t14 is None:
            c_t14 = cache_model_outputs(titan14_p, val_suites, device)
            _save_cache(cache_dir / "v14_titan.pkl", titan14_p, c_t14)
        if web12_p is not None and web12_p.exists() and c_w12 is None:
            c_w12 = cache_model_outputs(web12_p, val_suites, device)
            _save_cache(cache_dir / "v12_web.pkl", web12_p, c_w12)
        if (not args.web_only) and titan12_p is not None and titan12_p.exists() and c_t12 is None:
            c_t12 = cache_model_outputs(titan12_p, val_suites, device)
            _save_cache(cache_dir / "v12_titan.pkl", titan12_p, c_t12)
        del val_suites, fe
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    torch.set_num_threads(1)
    global _G_V14_T, _G_V14_W, _G_V14_PRE, _G_V12_T, _G_V12_W
    _G_V14_W = c_w14
    _G_V14_T = c_t14
    _G_V12_W = c_w12
    _G_V12_T = c_t12

    v13_cfg = DecoderConfig()
    v13_json_p = Path(args.v13_json)
    if v13_json_p.exists():
        v13_blob = json.loads(v13_json_p.read_text())
        cfg_dict = v13_blob.get("config") or v13_blob.get("native_live", {}).get("config", {})
        valid_fields = {f for f in asdict(DecoderConfig()).keys()}
        v13_cfg = DecoderConfig(**{k: v for k, v in cfg_dict.items() if k in valid_fields})

    v14_init_d = asdict(v13_cfg)
    if "native_live" not in (json.loads(v13_json_p.read_text()) if v13_json_p.exists() else {}):
        v14_init_d.update(reattack_min_age_frames=6, reattack_prob_thresh=0.48, reattack_prob_cross_boost=0.06, age_scale=0.75)
    v14_init_d["studio_mode"] = False
    v14_live_init = DecoderConfig(**v14_init_d)

    n_workers = min(8, os.cpu_count() or 4)
    fork_ctx = mp.get_context("fork")

    with fork_ctx.Pool(processes=n_workers) as pool:
        if c_w12 is not None:
            s_w12, st_w12 = eval_suite(1.0, 0.0, v13_cfg, pool, source="web12")
            print(f"\n[BASELINE v12_web_best (v13 cfg)] {fmt_stats(s_w12, st_w12)}", flush=True)
        else:
            s_w12, st_w12 = 0.7274, {}

        w_live_cfg, w_live_sc, w_live_st = _sweep_dual(
            v14_live_init,
            lambda cfg: eval_suite(1.0, 0.0, cfg, pool, source="web14"),
            tag="WEB-v14 LIVE (0ms)",
        )
        w_stud_init = asdict(w_live_cfg)
        w_stud_init["studio_mode"] = True
        w_stud_cfg, w_stud_sc, w_stud_st = _sweep_dual(
            DecoderConfig(**w_stud_init),
            lambda cfg: eval_suite(1.0, 0.0, cfg, pool, source="web14"),
            tag="WEB-v14 STUDIO (+11.6ms)",
        )

        if args.web_only:
            delta = w_live_sc - s_w12
            print(
                f"\n=== PHASE 4A GATE SUMMARY ===\n"
                f"v12_web_best (v13 cfg): score={s_w12:.4f}\n"
                f"v14_web_best LIVE 0ms : score={w_live_sc:.4f} (delta={delta:+.4f}, Hum={w_live_st.get('hum_fp')}, "
                f"FF0ms={w_live_st['FF_0MS_VAL']['micro_onset_f1']:.3f}, GS04_Lat={w_live_st['GS04']['median_latency_ms']:+.1f}ms)\n"
                f"v14_web_best STUDIO   : score={w_stud_sc:.4f} (Hum={w_stud_st.get('hum_fp')}, "
                f"FF0ms={w_stud_st['FF_0MS_VAL']['micro_onset_f1']:.3f}, GS04_Lat={w_stud_st['GS04']['median_latency_ms']:+.1f}ms)",
                flush=True,
            )
            return

        if c_t12 is not None and c_w12 is not None:
            s_t12, st_t12 = eval_suite(0.75, 0.25, v13_cfg, pool, source="ens12")
            print(f"\n[BASELINE v13 ENSEMBLE 0.75/0.25] {fmt_stats(s_t12, st_t12)}", flush=True)

        # Stage 1: Ensemble blend search (Titan v14 / Web v14)
        best_w = (0.75, 0.25)
        best_ws = -1e9
        for wt, ww in [(0.75, 0.25), (0.70, 0.30), (0.65, 0.35), (0.80, 0.20), (0.60, 0.40), (1.00, 0.00)]:
            sc, st = eval_suite(wt, ww, v14_live_init, pool, source="ens14")
            print(f"  [Blend Titan={wt:.2f}/Web={ww:.2f}] {fmt_stats(sc, st)}", flush=True)
            if sc > best_ws:
                best_ws = sc
                best_w = (wt, ww)

    wt, ww = best_w
    print(f"Selected v14 Ensemble Weights: Titan={wt:.2f}, Web={ww:.2f}", flush=True)
    _G_V14_PRE = _preblend_suite(c_t14, c_w14, wt, ww)
    _G_V14_T = None
    _G_V12_T = None
    _G_V12_W = None
    gc.collect()

    with fork_ctx.Pool(processes=n_workers) as pool2:
        nat_live_cfg, nat_live_sc, nat_live_st = _sweep_dual(
            v14_live_init,
            lambda cfg: eval_suite(wt, ww, cfg, pool2, source="pre"),
            tag=f"NATIVE v14 ({wt:.2f}/{ww:.2f}) LIVE (0ms)",
        )
        nat_stud_init = asdict(nat_live_cfg)
        nat_stud_init["studio_mode"] = True
        nat_stud_cfg, nat_stud_sc, nat_stud_st = _sweep_dual(
            DecoderConfig(**nat_stud_init),
            lambda cfg: eval_suite(wt, ww, cfg, pool2, source="pre"),
            tag=f"NATIVE v14 ({wt:.2f}/{ww:.2f}) STUDIO (+11.6ms)",
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "weights": {"titan": wt, "web": ww},
        "native_live": {"score": nat_live_sc, "stats": nat_live_st, "config": asdict(nat_live_cfg)},
        "native_studio": {"score": nat_stud_sc, "stats": nat_stud_st, "config": asdict(nat_stud_cfg)},
        "web_live": {"score": w_live_sc, "stats": w_live_st, "config": asdict(w_live_cfg)},
        "web_studio": {"score": w_stud_sc, "stats": w_stud_st, "config": asdict(w_stud_cfg)},
    }
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved frozen v14 decoder configs -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

"""
FretMIDI v13 Strict Zero-Leakage Ensemble & Decoder Sweep.

LEAKAGE GUARD: Evaluates STRICTLY on VALIDATION splits ONLY:
  - GuitarSet Player 04 (`04_*`, 30 tracks — asserts ZERO Player 05)
  - EGDB Val (clips 196..215, 20 tracks — asserts ZERO Test 216..240)
  - IDMT Val (split='val' electric — asserts ZERO Guitar-TECHS P3_music)
  - FF_0MS_VAL (12 deterministic 0ms-gap fingerstyle tracks from strict train bank, seed=131313)
  - CH4_MIC (10 uneven 4..6-note room-mic tracks, seed=121212)
  - CH6 (10 heavy 6-chord probe tracks, seed=121212)
  - Hum46 (10s -46 dBFS 60/120/180 Hz single-coil hum: hard constraint Hum46 == 0!)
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
from typing import Dict
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from frontend import CausalFrontendV6, SR
from model import build_model
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, summarize_suite
from dataset_guitarset import get_guitarset_splits
from dataset_idmt import IdmtGuitarCache
import train as base_train
import train_v10 as t10
import train_v11 as t11
from aug_v12 import apply_room_mic_aug, build_ff_0ms_val_suite, sample_uneven_chord_chunk


@torch.no_grad()
def _forward_accurate_mps(model, feats: np.ndarray, device: torch.device, batch_size: int = 1):
    T = int(feats.shape[0])
    if T <= 2240:
        xb = torch.from_numpy(feats).unsqueeze(0).to(device)
        o = model(xb)
        out = [t[0].cpu() for t in o]
        return out

    step, ov = 2048, 192
    win = step + ov
    n_chunks = max(1, (T + step - 1) // step)
    pad_right = n_chunks * step - T
    fp = np.pad(feats, ((ov, pad_right), (0, 0), (0, 0)))
    xs = np.stack([fp[i * step : i * step + win] for i in range(n_chunks)], axis=0)
    outs_all = None
    for b0 in range(0, n_chunks, batch_size):
        chunk = xs[b0 : b0 + batch_size]
        real_b = chunk.shape[0]
        if real_b < batch_size:
            pad_b = np.zeros((batch_size - real_b, *chunk.shape[1:]), dtype=chunk.dtype)
            chunk = np.concatenate([chunk, pad_b], axis=0)
        xb = torch.from_numpy(chunk).to(device)
        o = model(xb)
        trimmed = [t[:real_b, ov:].cpu() for t in o]
        if outs_all is None:
            outs_all = [[c] for c in trimmed]
        else:
            for k, c in enumerate(trimmed):
                outs_all[k].append(c)
    if device.type == "mps":
        torch.mps.empty_cache()
    return [torch.cat(lst, dim=0).reshape(-1, *lst[0].shape[2:])[:T] for lst in outs_all]


def _forward_probs(model, arch_v: int, feats: np.ndarray, device: torch.device, keep_art: bool = True):
    out = _forward_accurate_mps(model, feats, device, batch_size=1)
    fp = torch.sigmoid(out[0]).numpy().astype(np.float16)
    op = torch.sigmoid(out[1]).numpy().astype(np.float16)
    cp = torch.sigmoid(out[2]).numpy().astype(np.float16)
    offp = torch.sigmoid(out[3]).numpy().astype(np.float16)
    strp = torch.softmax(out[4], dim=-1).numpy().astype(np.float16)
    velp = torch.sigmoid(out[5]).numpy().astype(np.float16)
    artp = torch.softmax(out[6], dim=-1).numpy().astype(np.float16) if (keep_art and arch_v >= 9 and len(out) >= 7) else None
    return fp, op, cp, offp, strp, velp, artp


def _blend_probs(p_pri, p_aux, w_pri: float, w_aux: float):
    if w_aux <= 0.0 or p_aux is None:
        return tuple(x.astype(np.float32) if x is not None else None for x in p_pri)
    fp_p, op_p, cp_p, off_p, str_p, vel_p, art_p = p_pri
    fp_a, op_a, cp_a, off_a, str_a, vel_a, _ = p_aux
    return (
        w_pri * fp_p.astype(np.float32) + w_aux * fp_a.astype(np.float32),
        w_pri * op_p.astype(np.float32) + w_aux * op_a.astype(np.float32),
        w_pri * cp_p.astype(np.float32) + w_aux * cp_a.astype(np.float32),
        w_pri * off_p.astype(np.float32) + w_aux * off_a.astype(np.float32),
        w_pri * str_p.astype(np.float32) + w_aux * str_a.astype(np.float32),
        w_pri * vel_p.astype(np.float32) + w_aux * vel_a.astype(np.float32),
        art_p.astype(np.float32) if art_p is not None else None,
    )


def load_strict_val_tracks(fe: CausalFrontendV6):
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
        assert it["name"].startswith("04_"), f"LEAKAGE GUARD: {it['name']}"
    gs_tracks = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["audio"])) for it in gs_val_c.items[::2]]

    egdb_val = t10.EgdbCache(ROOT / "data/egdb", split="val")
    eg_tracks = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["pcm16"].astype(np.float32) / 32768.0)) for it in egdb_val.items]

    idmt_val_c = IdmtGuitarCache(ROOT / "data/idmt_guitar", split="val", electric_only=True, min_notes=4)
    id_tracks = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["audio"])) for it in idmt_val_c.items[::3][:20]]

    rng_v = np.random.default_rng(121212)
    ch4_tracks = []
    for k in range(10):
        a, n, _ = sample_uneven_chord_chunk(chord6_bank, rng_v, int(4.5 * SR), 4.5)
        if k % 2 == 1:
            a = apply_room_mic_aug(a, rng_v)
        ch4_tracks.append((f"ch4_mic_{k}", n, 4.5, *t11._extract_leveled(fe, a)))

    ch6_tracks = []
    for k in range(10):
        a, n, _ = base_train._sample_real_di_6chord(chord6_bank, rng_v, int(4.0 * SR), 4.0, c4_hard=True)
        if k % 2 == 1:
            a = (a * (10.0 ** (-10.0 / 20.0))).astype(np.float32)
        ch6_tracks.append((f"ch6_{k}", n, 4.0, *t11._extract_leveled(fe, a)))

    ff_raw = build_ff_0ms_val_suite(chord6_bank, n_tracks=12, chunk_sec=4.5, seed=131313)
    ff_tracks = [(name, notes, dur, *t11._extract_leveled(fe, aud)) for name, notes, dur, aud in ff_raw]

    t_hum = np.arange(10 * SR, dtype=np.float32) / float(SR)
    hum_46 = (0.55 * np.sin(2.0 * np.pi * 60.0 * t_hum)
              + 0.30 * np.sin(2.0 * np.pi * 120.0 * t_hum)
              + 0.15 * np.sin(2.0 * np.pi * 180.0 * t_hum)).astype(np.float32)
    hum_46 *= (10.0 ** (-46.0 / 20.0)) / float(np.sqrt(np.mean(hum_46 ** 2)) + 1e-12)
    hum_track = [("hum46", [], 10.0, *t11._extract_leveled(fe, hum_46))]

    return {
        "GS04": gs_tracks,
        "EGDB_VAL": eg_tracks,
        "IDMT_VAL": id_tracks,
        "FF_0MS_VAL": ff_tracks,
        "CH4_MIC": ch4_tracks,
        "CH6": ch6_tracks,
        "HUM46": hum_track,
    }


def cache_model_outputs(ckpt_path: Path, val_suites: Dict, device: torch.device, keep_art: bool = True):
    st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    arch_v = int(st.get("arch_version", 9))
    m = build_model(arch_version=arch_v, c_fine=int(st["c_fine"]), c_semi=int(st["c_semi"])).to(device).eval()
    m.load_state_dict(st["model"])
    cached = {}
    for k, lst in val_suites.items():
        cached[k] = [(name, notes, dur, rms, _forward_probs(m, arch_v, feats, device, keep_art=keep_art)) for name, notes, dur, feats, rms in lst]
        print(f"    [cached {ckpt_path.name} / {k}: {len(lst)}]", flush=True)
    del m, st
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return cached


_G_PRI = None
_G_AUX = None
_G_V12T = None
_G_V12W = None
_G_PRE = None


def _decode_track_worker(task):
    k, idx, w_pri, w_aux, cfg, source = task
    if source == "pre":
        nm, nts, dur, rms, probs = _G_PRE[k][idx]
    elif source == "aux_only":
        nm, nts, dur, rms, pp = _G_AUX[k][idx]
        probs = _blend_probs(pp, None, 1.0, 0.0)
    elif source == "v12":
        nm, nts, dur, rms, pp = _G_V12T[k][idx]
        pa = _G_V12W[k][idx][4] if _G_V12W is not None else None
        probs = _blend_probs(pp, pa, w_pri, w_aux)
    else:
        nm, nts, dur, rms, pp = _G_PRI[k][idx]
        pa = _G_AUX[k][idx][4] if _G_AUX is not None else None
        probs = _blend_probs(pp, pa, w_pri, w_aux)
    fp, op, cp, offp, strp, velp, artp = probs
    pr, _ = decode_predictions(fp, op, cp, rms, cfg=cfg, offset_prob=offp, string_prob=strp, vel_prob=velp, artic_prob=artp)
    return k, evaluate_track(nm, nts, pr, dur)


def eval_blended(cached_pri, cached_aux, w_pri: float, w_aux: float, cfg: DecoderConfig, fast: bool = False, preblended=None, pool=None, source: str = "pri_aux"):
    def _get_list(k: str):
        if preblended is not None:
            return preblended[k]
        lst_p = cached_pri[k]
        lst_a = cached_aux[k] if cached_aux is not None else [None] * len(lst_p)
        return [
            (nm, nts, dur, rms, _blend_probs(pp, lst_a[idx][4] if (cached_aux is not None and lst_a[idx] is not None) else None, w_pri, w_aux))
            for idx, (nm, nts, dur, rms, pp) in enumerate(lst_p)
        ]

    for _nm, _nts, _dur, rms, probs in _get_list("HUM46"):
        fp, op, cp, offp, strp, velp, artp = probs
        h_pr, _ = decode_predictions(fp, op, cp, rms, cfg=cfg, offset_prob=offp, string_prob=strp, vel_prob=velp, artic_prob=artp)
        if len(h_pr) > 0:
            return -99.0, {"hum_fp": len(h_pr)}

    keys = ("FF_0MS_VAL", "GS04", "EGDB_VAL", "CH6") if fast else ("GS04", "EGDB_VAL", "IDMT_VAL", "FF_0MS_VAL", "CH4_MIC", "CH6")
    fast_strides = {"GS04": 4, "EGDB_VAL": 3, "FF_0MS_VAL": 1, "CH6": 2}
    stats = {"hum_fp": 0}
    if pool is not None and not fast:
        src_map = preblended if preblended is not None else cached_pri
        tasks = [
            (k, idx, w_pri, w_aux, cfg, source)
            for k in keys
            for idx in range(len(src_map[k]))
        ]
        by_k = {k: [] for k in keys}
        for k, met in pool.map(_decode_track_worker, tasks, chunksize=2):
            by_k[k].append(met)
        for k in keys:
            stats[k] = summarize_suite(by_k[k])
    else:
        for k in keys:
            items = _get_list(k)
            if fast:
                items = items[::fast_strides.get(k, 2)]
            ms = []
            for nm, nts, dur, rms, probs in items:
                fp, op, cp, offp, strp, velp, artp = probs
                pr, _ = decode_predictions(fp, op, cp, rms, cfg=cfg, offset_prob=offp, string_prob=strp, vel_prob=velp, artic_prob=artp)
                ms.append(evaluate_track(nm, nts, pr, dur))
            stats[k] = summarize_suite(ms)

    if fast:
        avg_lat = 0.5 * (stats["GS04"]["median_latency_ms"] + stats["EGDB_VAL"]["median_latency_ms"])
        score = (
            0.28 * stats["FF_0MS_VAL"]["micro_onset_f1"]
            + 0.28 * stats["GS04"]["micro_onset_f1"]
            + 0.24 * stats["EGDB_VAL"]["micro_onset_f1"]
            + 0.20 * stats["CH6"]["micro_onset_f1"]
            - 0.0020 * avg_lat
            - 0.06 * stats["GS04"]["octave_error_rate"]
            - 0.06 * stats["EGDB_VAL"]["octave_error_rate"]
        )
    else:
        avg_lat = 0.5 * (stats["GS04"]["median_latency_ms"] + stats["EGDB_VAL"]["median_latency_ms"])
        score = (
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
    return float(score), stats


def _preblend_suite(cached_pri, cached_aux, w_pri: float, w_aux: float):
    out = {}
    for k, lst_p in cached_pri.items():
        lst_a = cached_aux[k] if cached_aux is not None else [None] * len(lst_p)
        out[k] = [
            (nm, nts, dur, rms, _blend_probs(pp, lst_a[idx][4] if (cached_aux is not None and lst_a[idx] is not None) else None, w_pri, w_aux))
            for idx, (nm, nts, dur, rms, pp) in enumerate(lst_p)
        ]
    return out


def fmt_stats(score: float, st: Dict) -> str:
    if st.get("hum_fp", 0) > 0:
        return f"score={score:.2f} HUM_FP={st['hum_fp']}"
    parts = [f"score={score:.4f}"]
    for k in ("GS04", "EGDB_VAL", "IDMT_VAL", "FF_0MS_VAL", "CH4_MIC", "CH6"):
        if k in st:
            s = st[k]
            parts.append(f"{k}={s['micro_onset_f1']:.3f}(P={s['micro_onset_precision']:.2f},R={s['micro_onset_recall']:.2f},L={s['median_latency_ms']:.1f}ms,O={100*s['octave_error_rate']:.1f}%)")
    return " | ".join(parts)


def _cfg_key(c: DecoderConfig):
    d = asdict(c)
    return tuple((k, round(v, 6) if isinstance(v, float) else v) for k, v in sorted(d.items()))


def _load_model_cache(cache_path: Path, ckpt_path: Path):
    if not cache_path.exists():
        return None
    try:
        with open(cache_path, "rb") as f:
            blob = pickle.load(f)
        if (
            blob.get("ckpt") == str(ckpt_path)
            and abs(blob.get("mtime", 0.0) - ckpt_path.stat().st_mtime) < 1e-3
        ):
            return blob["data"]
    except Exception as exc:
        print(f"Cache read skipped ({cache_path.name}: {exc}); recomputing...", flush=True)
    return None


def _save_model_cache(cache_path: Path, ckpt_path: Path, data):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with open(tmp_p, "wb") as f:
        pickle.dump(
            {"ckpt": str(ckpt_path), "mtime": ckpt_path.stat().st_mtime, "data": data},
            f,
            protocol=4,
        )
    os.replace(tmp_p, cache_path)
    sz_mb = cache_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Saved atomic cache -> {cache_path} ({sz_mb:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--titan", type=str, default=str(ROOT / "checkpoints/causal_guitar_v12_titan_final.pt"))
    ap.add_argument("--web", type=str, default=str(ROOT / "checkpoints/causal_guitar_v12_web_best.pt"))
    ap.add_argument("--cache-dir", type=str, default="/tmp/fretmidi_v13_cache", help="Directory for atomic titan.pkl / web.pkl val caches")
    ap.add_argument("--cache-only", action="store_true", help="Compute and persist titan.pkl + web.pkl caches then exit")
    ap.add_argument("--out-json", type=str, default=str(ROOT / "checkpoints/decoder_v13_tuned.json"))
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    titan_p = Path(args.titan).resolve()
    web_p = Path(args.web).resolve()
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    titan_cache_p = (cache_dir / "titan.pkl") if cache_dir is not None else None
    web_cache_p = (cache_dir / "web.pkl") if cache_dir is not None else None

    print("=== FretMIDI v13 Strict Zero-Leakage Ensemble & Decoder Sweep (FULL ALL VAL) ===", flush=True)
    cached_pri = _load_model_cache(titan_cache_p, titan_p) if titan_cache_p is not None else None
    cached_aux = _load_model_cache(web_cache_p, web_p) if web_cache_p is not None else None
    if cached_pri is not None and cached_aux is not None:
        print(f"Loaded atomic val caches from {cache_dir} in <1s!", flush=True)
    else:
        fe = CausalFrontendV6(SR)
        val_suites = load_strict_val_tracks(fe)
        for k, lst in val_suites.items():
            print(f"  {k}: {len(lst)} strict val tracks", flush=True)
        print("Caching forward probabilities once (step=2048, ov=192, bs=1, float16)...", flush=True)
        if cached_pri is None:
            cached_pri = cache_model_outputs(titan_p, val_suites, device, keep_art=True)
            if titan_cache_p is not None:
                _save_model_cache(titan_cache_p, titan_p, cached_pri)
        if cached_aux is None:
            cached_aux = cache_model_outputs(web_p, val_suites, device, keep_art=False)
            if web_cache_p is not None:
                _save_model_cache(web_cache_p, web_p, cached_aux)
        del val_suites, fe
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    for k, lst in cached_pri.items():
        print(f"  {k}: {len(lst)} strict val tracks", flush=True)

    if args.cache_only:
        print("Cache-only mode complete; exiting cleanly.", flush=True)
        return

    v12_t_path = (ROOT / "checkpoints/causal_guitar_v12_titan_final.pt").resolve()
    v12_w_path = (ROOT / "checkpoints/causal_guitar_v12_web_best.pt").resolve()
    v12_legacy_cfg = DecoderConfig(reattack_arm_thresh=0.16, reattack_valley_delta=0.0, reattack_arm_ratio=0.0)
    v12_valley_cfg = DecoderConfig()

    if titan_p == v12_t_path and web_p == v12_w_path:
        cached_v12_t, cached_v12_w = cached_pri, cached_aux
    else:
        fe = CausalFrontendV6(SR)
        val_suites = load_strict_val_tracks(fe)
        cached_v12_t = cached_pri if titan_p == v12_t_path else cache_model_outputs(v12_t_path, val_suites, device, keep_art=True)
        cached_v12_w = cached_aux if web_p == v12_w_path else cache_model_outputs(v12_w_path, val_suites, device, keep_art=False)
        del val_suites, fe
        gc.collect()

    torch.set_num_threads(1)
    global _G_PRI, _G_AUX, _G_V12T, _G_V12W, _G_PRE
    _G_PRI, _G_AUX, _G_V12T, _G_V12W = cached_pri, cached_aux, cached_v12_t, cached_v12_w
    n_workers = min(8, os.cpu_count() or 4)
    fork_ctx = mp.get_context("fork")

    with fork_ctx.Pool(processes=n_workers) as pool1:
        t_b0 = time.time()
        s_v12_leg, st_v12_leg = eval_blended(cached_v12_t, cached_v12_w, 0.65, 0.35, v12_legacy_cfg, fast=False, pool=pool1, source="v12")
        t_eval = time.time() - t_b0
        s_v12_val, st_v12_val = eval_blended(cached_v12_t, cached_v12_w, 0.65, 0.35, v12_valley_cfg, fast=False, pool=pool1, source="v12")
        print(f"\n[BASELINE v12 LEGACY 0.65/0.35 ({t_eval:.2f}s/eval @ {n_workers}w)] {fmt_stats(s_v12_leg, st_v12_leg)}", flush=True)
        print(f"[BASELINE v12 VALLEY 0.65/0.35] {fmt_stats(s_v12_val, st_v12_val)}", flush=True)

        # Stage 1: Ensemble weight blend search under refined valley DecoderConfig on FULL ALL VAL
        best_w = (0.65, 0.35)
        best_ws = -1e9
        for w_pri, w_aux in [(0.65, 0.35), (0.70, 0.30), (0.60, 0.40), (0.75, 0.25), (0.55, 0.45)]:
            sc, st = eval_blended(cached_pri, cached_aux, w_pri, w_aux, v12_valley_cfg, fast=False, pool=pool1, source="pri_aux")
            print(f"  [Blend {w_pri:.2f}/{w_aux:.2f}] {fmt_stats(sc, st)}", flush=True)
            if sc > best_ws:
                best_ws = sc
                best_w = (w_pri, w_aux)
    w_pri, w_aux = best_w
    print(f"Selected Ensemble Weights: Titan={w_pri:.2f}, Web={w_aux:.2f}", flush=True)

    # Pre-blend winning ensemble probabilities once and drop unused primary cache before forking Stage 2 pool
    preblended = _preblend_suite(cached_pri, cached_aux, w_pri, w_aux)
    _G_PRE = preblended
    if cached_v12_t is cached_pri:
        _G_V12T = None
    _G_PRI = None
    del cached_pri, cached_v12_t
    gc.collect()

    seen = {}
    with fork_ctx.Pool(processes=n_workers) as pool2:
        def _eval_cached(cand: DecoderConfig):
            k = _cfg_key(cand)
            if k in seen:
                return seen[k]
            res = eval_blended(None, None, w_pri, w_aux, cand, fast=False, preblended=preblended, pool=pool2, source="pre")
            seen[k] = res
            return res

        # Start from the better of v12_legacy and v12_valley at the winning ensemble weights
        sc_leg_w, st_leg_w = _eval_cached(v12_legacy_cfg)
        sc_val_w, st_val_w = _eval_cached(v12_valley_cfg)
        if sc_val_w >= sc_leg_w:
            best_cfg, best_sc, best_st = v12_valley_cfg, sc_val_w, st_val_w
            init_tag = "VALLEY"
        else:
            best_cfg, best_sc, best_st = v12_legacy_cfg, sc_leg_w, st_leg_w
            init_tag = "LEGACY"
        print(f"\n[STAGE 2 INIT ({init_tag} @ {w_pri:.2f}/{w_aux:.2f})] {fmt_stats(best_sc, best_st)}", flush=True)

        # Focused 13-point fast-attack 1-hop latency trigger mini-grid on FULL ALL VAL
        fa_grid = [(1.10, 0.52, 1.12)] + [
            (ff, fo, fj)
            for ff in (0.56, 0.60, 0.64)
            for fo in (0.44, 0.52)
            for fj in (1.06, 1.12)
        ]
        best_fa_sc, best_fa_st, best_fa_cfg = best_sc, best_st, best_cfg
        for ff, fo, fj in fa_grid:
            d = asdict(best_cfg)
            d.update(fast_frame_on_thresh=ff, fast_onset_thresh=fo, fast_joint_sum=fj)
            cand = DecoderConfig(**d)
            sc, st = _eval_cached(cand)
            if sc > best_fa_sc + 1e-5:
                best_fa_sc, best_fa_st, best_fa_cfg = sc, st, cand
                print(f"  [FastAttack ff={ff},fo={fo},fj={fj}] {fmt_stats(sc, st)}", flush=True)
        best_cfg, best_sc, best_st = best_fa_cfg, best_fa_sc, best_fa_st

        coord = [
            ("fast_frame_on_thresh", [0.56, 0.60, 0.64, 1.10]),
            ("fast_onset_thresh", [0.44, 0.48, 0.52, 0.56]),
            ("fast_joint_sum", [1.04, 1.08, 1.12, 1.16]),
            ("reattack_thresh", [0.42, 0.44, 0.46, 0.48, 0.50]),
            ("reattack_valley_delta", [0.0, 0.08, 0.12, 0.16]),
            ("reattack_arm_thresh", [0.16, 0.20, 0.24, 0.28]),
            ("reattack_arm_ratio", [0.0, 0.50, 0.58, 0.65]),
            ("reattack_min_age_frames", [4, 5, 6]),
            ("cross_str_reattack_boost", [0.04, 0.08, 0.12, 0.16]),
            ("chord_change_reattack_drop", [0.02, 0.04, 0.06, 0.08]),
            ("reopen_cooldown_frames", [3, 4, 5]),
            ("harmonic_ghost_op_cap", [0.36, 0.44, 0.52]),
            ("harmonic_ghost_margin", [0.36, 0.42, 0.46]),
            ("octave_confirm_frames", [1, 2]),
            ("frame_on_thresh", [0.64, 0.66, 0.67, 0.69]),
            ("onset_thresh", [0.22, 0.24, 0.26]),
            ("frame_off_thresh", [0.48, 0.50, 0.52]),
            ("attack_hold_frames", [0, 1, 2]),
            ("soft_rise_frame_thresh", [0.66, 0.68, 0.70]),
            ("chord_strum_frame_drop", [0.06, 0.08, 0.10]),
        ]
        for p_idx in range(2):
            improved = False
            print(f"\n--- Coordinate Pass {p_idx + 1}/2 on FULL ALL VAL ---", flush=True)
            for param, vals in coord:
                for val in vals:
                    d = asdict(best_cfg)
                    d[param] = val
                    cand = DecoderConfig(**d)
                    sc, st = _eval_cached(cand)
                    if sc > best_sc + 1e-5:
                        best_sc, best_st, best_cfg = sc, st, cand
                        improved = True
                        print(f"  [P{p_idx + 1} {param}={val}] {fmt_stats(sc, st)}", flush=True)
            if not improved:
                print(f"Converged after pass {p_idx + 1}.", flush=True)
                break

        final_sc, final_st = best_sc, best_st
        print(f"\n=== FINAL v13 WINNER ({w_pri:.2f}/{w_aux:.2f}) ===", flush=True)
        print(f"[FINAL v13 ALL VAL] {fmt_stats(final_sc, final_st)}", flush=True)
        print("Winner DecoderConfig:", best_cfg, flush=True)

        # Stage 3: Verify Web-only (browser WASM model) under v12_legacy and winning v13 config (Hum46 == 0!)
        s_web_leg, st_web_leg = eval_blended(cached_aux, None, 1.0, 0.0, v12_legacy_cfg, fast=False, pool=pool2, source="aux_only")
        s_web_v13, st_web_v13 = eval_blended(cached_aux, None, 1.0, 0.0, best_cfg, fast=False, pool=pool2, source="aux_only")
        print(f"\n[WEB-ONLY v12 LEGACY] {fmt_stats(s_web_leg, st_web_leg)}", flush=True)
        print(f"[WEB-ONLY v13 CONFIG] {fmt_stats(s_web_v13, st_web_v13)}", flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "weights": {"titan": w_pri, "web": w_aux},
        "v12_legacy_score": s_v12_leg,
        "v12_valley_score": s_v12_val,
        "v13_final_score": final_sc,
        "v13_all_val_stats": final_st,
        "web_only_v12_legacy_score": s_web_leg,
        "web_only_v13_score": s_web_v13,
        "web_only_v13_stats": st_web_v13,
        "config": asdict(best_cfg),
    }, indent=2))
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

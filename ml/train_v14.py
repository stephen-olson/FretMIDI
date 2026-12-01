"""
FretMIDI v14 — "Kalman-CRF Hex-Slot Engine" Trainer (`ml/train_v14.py`).

Supports `--variant web` (~799k params) and `--variant titan` (~4.40M params):
  1. Function-Preserving Warm-Start from converged `v12_web_best` / `v12_titan_final`
     (in_conv[:, 60:72]=0, HexSlotSSM ReZero gamma=0 => step-0 max diff < 1e-4!).
  2. Dual-Input 72-ch CausalFrontendV7 (+12 Complex-RLS Kalman Innovation channels).
  3. Exact O(log T) Differentiable 6-State Latent-Alignment Lattice-CRF + Sub-Hop Onset-Age
     supervision coupled with v12's calibrated 7 heads and gentle L2 backbone anchoring.
  4. Strict zero test leakage: evaluates ONLY on Val splits (GS04, EGDB 196..215, IDMT Val,
     FF_0MS_VAL, CH4_MIC, CH6, HUM46 == 0).
"""
from __future__ import annotations
import argparse
import copy
import gc
import math
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from frontend import CausalFrontendV7, SR, HOP, MIDI_MIN, N_SEMITONES, causal_auto_level
from model import build_model, count_params
from crf_lattice import build_v14_reattack_and_age_targets
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, summarize_suite
from hex_string_audit import is_track_valid_hex, is_track_valid_velocity
from dataset_guitarset import get_guitarset_splits
from dataset_idmt import IdmtGuitarCache
import train as base_train
import train_v10 as t10
import train_v11 as t11
from aug_v12 import (
    apply_room_mic_aug,
    build_ff_0ms_val_suite,
    sample_fast_fingerstyle_chunk,
    sample_uneven_chord_chunk,
)


def warm_start_v14_from_v12(v14_model: nn.Module, v12_ckpt_path: Path) -> Dict[str, torch.Tensor]:
    """
    Exact function-preserving warm-start from v12 (60 ch) -> v14 (72 ch, arch_v=10).
    Returns a map of anchor tensors on CPU so the v12 subspace stays gently anchored!
    """
    st_old = torch.load(v12_ckpt_path, map_location="cpu", weights_only=True)
    sd_old = st_old["model"]
    arch_old = int(st_old.get("arch_version", 9))

    anchors: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        sd_new = v14_model.state_dict()
        for k, dst in sd_new.items():
            if k == "in_conv.weight":
                src = sd_old[k].to(dst.dtype)
                dst.zero_()
                dst[:, : src.shape[1]].copy_(src)
                anchors["in_conv_v12"] = src.clone()
                continue
            if k in sd_old and sd_old[k].shape == dst.shape:
                src = sd_old[k].to(dst.dtype)
                dst.copy_(src)
                if k.endswith(".weight") or k.endswith(".bias") or ".gru." in k or "rel_pos_bias" in k:
                    if not k.startswith("bn") and ".bn." not in k and "running_" not in k:
                        anchors[k] = src.clone()
        v14_model.load_state_dict(sd_new)

    # Assert exact step-0 function preservation on legacy heads!
    v12_ref = build_model(
        arch_version=arch_old, c_fine=int(st_old["c_fine"]), c_semi=int(st_old["c_semi"]),
    ).eval()
    v12_ref.load_state_dict(sd_old)
    v14_model.eval()
    torch.manual_seed(0)
    x72 = torch.randn(1, 24, 72, 159)
    with torch.no_grad():
        o12 = v12_ref(x72[:, :, :60, :])
        o14 = v14_model(x72)
    diff_f = (o12[0] - o14[0]).abs().max().item()
    diff_o = (o12[1] - o14[1]).abs().max().item()
    assert diff_f < 1e-4 and diff_o < 1e-4, f"Warm-start drift! frame={diff_f:.2e}, onset={diff_o:.2e}"
    print(f"Verified step-0 warm-start preservation from {v12_ckpt_path.name}: frame_diff={diff_f:.2e}, onset_diff={diff_o:.2e}", flush=True)
    return anchors


@torch.no_grad()
def _forward_accurate_v14(model: nn.Module, feats: np.ndarray, device: torch.device, batch_size: int = 2):
    T = int(feats.shape[0])
    if T <= 800:
        xb = torch.from_numpy(feats).unsqueeze(0).to(device)
        o = model(xb)
        if device.type == "mps":
            torch.mps.empty_cache()
        return [t[0].cpu() for t in o]
    step, ov = 384, 128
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


def sample_v14_batch(
    fe: CausalFrontendV7,
    rng: np.random.Generator,
    batch_size: int,
    chunk_frames: int,
    egdb_train, gaps_train, gs_train, gt_train, idmt_train, chord6_bank,
    gt_probs, idmt_probs, mixup_pool, mixup_probs,
):
    chunk_samples = chunk_frames * HOP
    chunk_sec = chunk_samples / float(SR)

    xs, rmss, fts, ots, cts, cms, offs, strs, vels, vms, arts = [], [], [], [], [], [], [], [], [], [], []
    reatts, reatms, agets, agems = [], [], [], []
    sources = [
        "fast_fingerstyle", "gaps", "uneven_chord", "chord6_real", "elec_phrase",
        "poly_mixup", "guitartechs", "egdb", "guitarset", "idmt", "silence",
    ]
    probs = [0.18, 0.10, 0.17, 0.12, 0.08, 0.08, 0.09, 0.09, 0.05, 0.01, 0.03]

    for _ in range(batch_size):
        pick = str(rng.choice(sources, p=probs))
        contours = None

        if pick == "silence":
            t_arr = np.arange(chunk_samples, dtype=np.float32) / float(SR)
            audio = np.zeros(chunk_samples, dtype=np.float32)
            if rng.random() < 0.85:
                audio += rng.standard_normal(chunk_samples).astype(np.float32) * (10.0 ** (float(rng.uniform(-68.0, -38.0)) / 20.0))
            if rng.random() < 0.80:
                h_amp = 10.0 ** (float(rng.uniform(-68.0, -35.0)) / 20.0)
                f0_h = 50.0 if rng.random() < 0.3 else 60.0
                phi = float(rng.uniform(0.0, 2.0 * math.pi))
                audio += h_amp * (
                    np.sin(2.0 * math.pi * f0_h * t_arr + phi)
                    + 0.50 * np.sin(4.0 * math.pi * f0_h * t_arr + 2.0 * phi)
                    + 0.25 * np.sin(6.0 * math.pi * f0_h * t_arr + 3.0 * phi)
                ).astype(np.float32)
            audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
            notes = []
            contours = []
        elif pick == "fast_fingerstyle":
            audio, notes, contours = sample_fast_fingerstyle_chunk(chord6_bank, rng, chunk_samples, chunk_sec)
        elif pick == "uneven_chord":
            audio, notes, contours = sample_uneven_chord_chunk(chord6_bank, rng, chunk_samples, chunk_sec)
        elif pick == "chord6_real":
            audio, notes, contours = base_train._sample_real_di_6chord(chord6_bank, rng, chunk_samples, chunk_sec, c4_hard=True)
        elif pick == "elec_phrase":
            if rng.random() < 0.60:
                audio, notes, contours = base_train._sample_real_di_electric_phrase(chord6_bank, rng, chunk_samples, chunk_sec)
            else:
                audio, notes = t10.synthesize_fast_electric_phrase(chord6_bank, rng, chunk_samples, chunk_sec)
        elif pick == "poly_mixup" and mixup_pool:
            audio, notes, contours = base_train._sample_poly_electric_mixup(mixup_pool, mixup_probs, rng, chunk_samples, chunk_sec, pitch_shift_aug=True)
        elif pick == "egdb" and egdb_train.items:
            it = egdb_train.items[int(rng.integers(0, len(egdb_train.items)))]
            audio, notes = t10.sample_compact_real_chunk(it, rng, chunk_samples, chunk_sec, is_electric_di=True, pitch_shift_aug=True)
        elif pick == "guitartechs" and gt_train.items:
            idx = int(rng.choice(len(gt_train.items), p=gt_probs))
            it = gt_train.items[idx]
            audio, notes, contours = base_train._crop_real_item(
                it, rng, chunk_samples, chunk_sec, pitch_shift_aug=True, is_electric_di=True,
                apply_aug=True, v6_physics=True, v8_apex=True,
            )
        elif pick == "guitarset" and gs_train.items:
            it = gs_train.items[int(rng.integers(0, len(gs_train.items)))]
            audio, notes, contours = base_train._crop_real_item(
                it, rng, chunk_samples, chunk_sec, pitch_shift_aug=True, is_electric_di=False,
                apply_aug=True, v6_physics=True, v8_apex=True,
            )
        elif pick == "gaps" and gaps_train.items:
            it = gaps_train.items[int(rng.integers(0, len(gaps_train.items)))]
            audio, notes = t10.sample_compact_real_chunk(it, rng, chunk_samples, chunk_sec, is_electric_di=False, pitch_shift_aug=True)
        else:
            idx = int(rng.choice(len(idmt_train.items), p=idmt_probs))
            it = idmt_train.items[idx]
            audio, notes, contours = base_train._crop_real_item(
                it, rng, chunk_samples, chunk_sec, pitch_shift_aug=True,
                is_electric_di=bool(it.get("is_electric", True)), apply_aug=True,
                v6_physics=True, v8_apex=True,
            )

        if pick != "silence" and rng.random() < 0.25:
            audio = apply_room_mic_aug(audio, rng)
        if pick != "silence" and rng.random() < 0.75:
            gain_db = float(rng.uniform(-15.0, 6.0))
            audio = np.clip(audio * (10.0 ** (gain_db / 20.0)), -0.99, 0.99).astype(np.float32)

        leveled, raw_rms = causal_auto_level(audio)
        feats, _ = fe.extract(leveled)
        T = feats.shape[0]
        raw_rms = np.pad(raw_rms, (0, T - len(raw_rms))) if len(raw_rms) < T else raw_rms[:T]

        ft, ot, ct, offt, strt, velt, vm = base_train.build_frame_targets_v8(
            T, notes, contours=contours, sr=SR, hop=HOP,
        )
        artt = t10.build_artic_target(notes, T)
        reatt_t, reatt_m, age_t, age_m = build_v14_reattack_and_age_targets(T, notes, sr=SR, hop=HOP)

        xs.append(feats); rmss.append(raw_rms)
        fts.append(ft); ots.append(ot); cts.append(ct); cms.append(1.0 if contours is not None else 0.0)
        offs.append(offt); strs.append(strt); vels.append(velt); vms.append(vm); arts.append(artt)
        reatts.append(reatt_t); reatms.append(reatt_m); agets.append(age_t); agems.append(age_m)

    return (
        torch.from_numpy(np.stack(xs, axis=0)),
        torch.from_numpy(np.stack(rmss, axis=0)),
        torch.from_numpy(np.stack(fts, axis=0)),
        torch.from_numpy(np.stack(ots, axis=0)),
        torch.from_numpy(np.stack(cts, axis=0)),
        torch.tensor(cms, dtype=torch.float32),
        torch.from_numpy(np.stack(offs, axis=0)),
        torch.from_numpy(np.stack(strs, axis=0)),
        torch.from_numpy(np.stack(vels, axis=0)),
        torch.from_numpy(np.stack(vms, axis=0)),
        torch.from_numpy(np.stack(arts, axis=0)),
        torch.from_numpy(np.stack(reatts, axis=0)),
        torch.from_numpy(np.stack(reatms, axis=0)),
        torch.from_numpy(np.stack(agets, axis=0)),
        torch.from_numpy(np.stack(agems, axis=0)),
    )


def eval_v14_val(
    model,
    device,
    gs_f,
    eg_f,
    id_f,
    ff_f,
    ch4_f,
    ch6_f,
    hum_f,
    eval_bs: int = 2,
    run_leg: bool = False,
):
    model.eval()
    v14_cfg = DecoderConfig(
        mode="poly",
        max_voices=6,
        reattack_min_age_frames=6,
        reattack_prob_thresh=0.48,
        age_scale=0.75,
    )
    leg_cfg = DecoderConfig(mode="poly", max_voices=6)

    def _eval_one(name, notes, dur, feats, rms):
        out = _forward_accurate_v14(model, feats, device, batch_size=eval_bs)
        fl, ol, cl, offl, strl, vell, artl, reatl, agel = out
        fp = torch.sigmoid(fl).numpy()
        op = torch.sigmoid(ol).numpy()
        cp = torch.sigmoid(cl).numpy()
        offp = torch.sigmoid(offl).numpy()
        strp = torch.softmax(strl, dim=-1).numpy()
        velp = torch.sigmoid(vell).numpy()
        artp = torch.softmax(artl, dim=-1).numpy()
        reatp = torch.sigmoid(reatl).numpy()
        agep = torch.sigmoid(agel).numpy()
        pr_v14, _ = decode_predictions(
            fp, op, cp, rms, cfg=v14_cfg,
            offset_prob=offp, string_prob=strp, vel_prob=velp, artic_prob=artp,
            reattack_prob=reatp, age_prob=agep,
        )
        mv = evaluate_track(name, notes, pr_v14, dur)
        if not run_leg:
            return mv, None
        pr_leg, _ = decode_predictions(
            fp, op, cp, rms, cfg=leg_cfg, offset_prob=offp, string_prob=strp, vel_prob=velp, artic_prob=artp,
        )
        return mv, evaluate_track(name, notes, pr_leg, dur)

    def _run_ds(ds):
        ms_v, ms_l = [], []
        for name, notes, dur, feats, rms in ds:
            mv, ml = _eval_one(name, notes, dur, feats, rms)
            ms_v.append(mv)
            if ml is not None:
                ms_l.append(ml)
        return summarize_suite(ms_v), (summarize_suite(ms_l) if run_leg else None)

    v_gs, l_gs = _run_ds(gs_f)
    v_eg, l_eg = _run_ds(eg_f)
    v_id, l_id = _run_ds(id_f)
    v_ff, l_ff = _run_ds(ff_f)
    v_c4, l_c4 = _run_ds(ch4_f)
    v_c6, l_c6 = _run_ds(ch6_f)

    _, _, _, h_feats, h_rms = hum_f
    h_out = _forward_accurate_v14(model, h_feats, device, batch_size=eval_bs)
    h_fp = torch.sigmoid(h_out[0]).numpy()
    h_op = torch.sigmoid(h_out[1]).numpy()
    h_cp = torch.sigmoid(h_out[2]).numpy()
    h_off = torch.sigmoid(h_out[3]).numpy()
    h_str = torch.softmax(h_out[4], dim=-1).numpy()
    h_vel = torch.sigmoid(h_out[5]).numpy()
    h_art = torch.softmax(h_out[6], dim=-1).numpy()
    h_pr_v14, _ = decode_predictions(
        h_fp, h_op, h_cp, h_rms, cfg=v14_cfg,
        offset_prob=h_off, string_prob=h_str, vel_prob=h_vel, artic_prob=h_art,
        reattack_prob=torch.sigmoid(h_out[7]).numpy(), age_prob=torch.sigmoid(h_out[8]).numpy(),
    )
    hum_v14 = len(h_pr_v14)
    if run_leg:
        h_pr_leg, _ = decode_predictions(
            h_fp, h_op, h_cp, h_rms, cfg=leg_cfg,
            offset_prob=h_off, string_prob=h_str, vel_prob=h_vel, artic_prob=h_art,
        )
        hum_leg = len(h_pr_leg)
    else:
        hum_leg = None

    def _score(gs, eg, idm, ff, c4, c6, hfp):
        return (
            0.20 * gs["micro_onset_f1"]
            + 0.20 * eg["micro_onset_f1"]
            + 0.14 * idm["micro_onset_f1"]
            + 0.22 * ff["micro_onset_f1"]
            + 0.12 * c4["micro_onset_f1"]
            + 0.12 * c6["micro_onset_f1"]
            - 0.10 * float(hfp)
        )

    comb_v14 = _score(v_gs, v_eg, v_id, v_ff, v_c4, v_c6, hum_v14)
    comb_leg = _score(l_gs, l_eg, l_id, l_ff, l_c4, l_c6, hum_leg) if run_leg else None
    return {
        "comb_v14": comb_v14, "comb_leg": comb_leg,
        "hum_v14": hum_v14, "hum_leg": hum_leg,
        "v14": (v_gs, v_eg, v_id, v_ff, v_c4, v_c6),
        "leg": (l_gs, l_eg, l_id, l_ff, l_c4, l_c6) if run_leg else None,
    }


def recalibrate_bn(ema_model, sd, q, device, n_batches=40, only_rls_bn: bool = False):
    if n_batches <= 0:
        return sd
    ema_model.load_state_dict(sd)
    ema_model.train()
    for m in ema_model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if only_rls_bn and (m is not ema_model.rls_bn):
                m.eval()
            else:
                m.reset_running_stats()
                m.momentum = None
    with torch.no_grad():
        for _ in range(n_batches):
            item_b = q.get()
            if isinstance(item_b, Exception):
                raise item_b
            ema_model(item_b[0].to(device))
    ema_model.eval()
    return {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["web", "titan"], required=True)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--chunk-frames", type=int, default=160)
    ap.add_argument("--lr-new", type=float, default=0.0)
    ap.add_argument("--lr-base", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=175)
    ap.add_argument("--seed", type=int, default=2026140)
    ap.add_argument("--bn-batches", type=int, default=40)
    ap.add_argument("--ckpt", type=str, default="")
    args = ap.parse_args()

    # M4 16GB unified-memory swap guard!
    assert args.batch_size <= 4, f"MPS swap guard violated: batch_size={args.batch_size} > 4"

    is_web = (args.variant == "web")
    cf, cs = (48, 80) if is_web else (96, 192)
    base_ckpt = ROOT / ("checkpoints/causal_guitar_v12_web_best.pt" if is_web else "checkpoints/causal_guitar_v12_titan_final.pt")
    out_ckpt = Path(args.ckpt) if args.ckpt else (ROOT / f"checkpoints/causal_guitar_v14_{args.variant}_best.pt")
    lr_new = args.lr_new if args.lr_new > 0 else (4.0e-4 if is_web else 3.2e-4)
    lr_base = args.lr_base if args.lr_base > 0 else (1.0e-4 if is_web else 0.8e-4)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    print(
        f"=== Training FretMIDI v14-{args.variant.upper()} ({cf}/{cs}, arch_v=10, 72ch) on {device} "
        f"for {args.steps} steps (B={args.batch_size}x{args.grad_accum}, lr_new={lr_new:.1e}, lr_base={lr_base:.1e}) ===",
        flush=True,
    )
    fe = CausalFrontendV7(SR)

    splits = get_guitarset_splits(ROOT / "data/guitarset")
    gs_train = base_train.GuitarSetCache(splits["train"])
    for it in gs_train.items:
        it["source"] = "guitarset"; it["valid_hex"] = True; it["valid_vel"] = False
    gt_packs = base_train._discover_gt_train_packs(ROOT / "data/guitar_techs", ["AUTO"])
    gt_train = base_train.GuitarTechsCache(ROOT / "data/guitar_techs", gt_packs, min_xcorr_z=3.0)
    for it in gt_train.items:
        it["source"] = "guitartechs"
        it["valid_hex"] = is_track_valid_hex(it["notes"], "guitartechs")
        it["valid_vel"] = is_track_valid_velocity(it["notes"], "guitartechs")
    idmt_train = IdmtGuitarCache(ROOT / "data/idmt_guitar", split="train", electric_only=False, min_notes=0)
    for it in idmt_train.items:
        it["source"] = "idmt"; it["valid_hex"] = is_track_valid_hex(it["notes"], "idmt"); it["valid_vel"] = False
    base_train._assert_zero_test_leakage(gs_train, gt_train, idmt_train)

    egdb_train = t10.EgdbCache(ROOT / "data/egdb", split="train")
    egdb_val = t10.EgdbCache(ROOT / "data/egdb", split="val")
    gaps_train = t10.GapsCache(ROOT / "data/gaps")
    chord6_bank = base_train.RealDISingleNoteBank(gt_train=gt_train, idmt_train=idmt_train)
    t10.augment_bank_with_egfxset(chord6_bank, ROOT / "data/egfxset")

    gt_probs = base_train._sqrt_note_probs(gt_train.items)
    idmt_probs = base_train._sqrt_note_probs(idmt_train.items)
    mixup_pool = [it for it in gt_train.items if len(it["notes"]) >= 2] + [
        it for it in idmt_train.items if it.get("is_electric", True) and len(it["notes"]) >= 2
    ]
    mixup_probs = base_train._sqrt_note_probs(mixup_pool)

    # Strict zero-leakage validation sets ONLY (skip expensive extraction if eval disabled)
    need_val = (args.eval_every <= args.steps)
    if need_val:
        gs_val_c = base_train.GuitarSetCache(splits["val"])
        for it in gs_val_c.items:
            assert it["name"].startswith("04_"), f"LEAKAGE GUARD: {it['name']}"
        gs_f = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["audio"])) for it in gs_val_c.items[::4]]
        eg_f = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["pcm16"].astype(np.float32) / 32768.0)) for it in egdb_val.items[::2]]
        idmt_val_c = IdmtGuitarCache(ROOT / "data/idmt_guitar", split="val", electric_only=True, min_notes=4)
        id_f = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["audio"])) for it in idmt_val_c.items[::4][:16]]

        rng_v = np.random.default_rng(121212)
        ch4_f = []
        for k in range(10):
            a, n, _ = sample_uneven_chord_chunk(chord6_bank, rng_v, int(4.5 * SR), 4.5)
            if k % 2 == 1:
                a = apply_room_mic_aug(a, rng_v)
            ch4_f.append((f"ch4_mic_{k}", n, 4.5, *t11._extract_leveled(fe, a)))
        ch6_f = []
        for k in range(10):
            a, n, _ = base_train._sample_real_di_6chord(chord6_bank, rng_v, int(4.0 * SR), 4.0, c4_hard=True)
            if k % 2 == 1:
                a = (a * (10.0 ** (-10.0 / 20.0))).astype(np.float32)
            ch6_f.append((f"ch6_{k}", n, 4.0, *t11._extract_leveled(fe, a)))
        ff_raw = build_ff_0ms_val_suite(chord6_bank, n_tracks=12, chunk_sec=4.5, seed=131313)
        ff_f = [(name, notes, dur, *t11._extract_leveled(fe, aud)) for name, notes, dur, aud in ff_raw]

        t_hum = np.arange(10 * SR, dtype=np.float32) / float(SR)
        hum_46 = (0.55 * np.sin(2.0 * np.pi * 60.0 * t_hum)
                  + 0.30 * np.sin(2.0 * np.pi * 120.0 * t_hum)
                  + 0.15 * np.sin(2.0 * np.pi * 180.0 * t_hum)).astype(np.float32)
        hum_46 *= (10.0 ** (-46.0 / 20.0)) / float(np.sqrt(np.mean(hum_46 ** 2)) + 1e-12)
        hum_f = ("hum46", [], 10.0, *t11._extract_leveled(fe, hum_46))
    else:
        gs_f = eg_f = id_f = ch4_f = ch6_f = ff_f = hum_f = None

    model = build_model(arch_version=10, c_fine=cf, c_semi=cs)
    anchors_cpu = warm_start_v14_from_v12(model, base_ckpt)
    model = model.to(device)
    anchors = {k: v.to(device) for k, v in anchors_cpu.items()}
    print(f"v14-{args.variant.upper()} ({count_params(model):,} params) warm-started on {device}!", flush=True)

    # Partition optimizer parameters cleanly (head, hex_slot, rezero_gamma, in_conv, backbone)
    p_head, p_slot, p_gamma, p_in_conv, p_base = [], [], [], [], []
    head_prefixes = ("rls_", "age_") + (("artic_",) if is_web else ())
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n == "hex_slot.rezero_gamma":
            p_gamma.append(p)
        elif n.startswith("hex_slot."):
            p_slot.append(p)
        elif n.startswith(head_prefixes):
            p_head.append(p)
        elif n == "in_conv.weight":
            p_in_conv.append(p)
        else:
            p_base.append(p)

    lr_s1_head = 5.0e-4 if is_web else 3.5e-4
    lr_s1_slot = 1.5e-4 if is_web else 1.2e-4
    opt = torch.optim.AdamW([
        {"params": p_head, "lr": lr_s1_head, "weight_decay": 1e-4},
        {"params": p_slot, "lr": lr_s1_slot, "weight_decay": 1e-4},
        {"params": p_gamma, "lr": lr_s1_slot, "weight_decay": 0.0},
        {"params": p_in_conv, "lr": 0.0, "weight_decay": 1e-4},
        {"params": p_base, "lr": 0.0, "weight_decay": 1e-4},
    ])

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    bass_mask = torch.zeros(1, 1, N_SEMITONES, device=device); bass_mask[:, :, :19] = 1.0
    low_e_mask = torch.zeros(1, 1, N_SEMITONES, device=device); low_e_mask[:, :, :9] = 1.0
    ambig_pitch_w = torch.ones(1, 1, N_SEMITONES, device=device)
    ambig_pitch_w[:, :, (45 - MIDI_MIN):(77 - MIDI_MIN)] = 1.8
    str_cls_w = torch.tensor([1.25, 1.15, 1.05, 1.05, 1.05, 1.25], device=device)
    art_cls_w = torch.tensor([1.0, 2.5, 2.5, 2.0], device=device)

    q: queue.Queue = queue.Queue(maxsize=6)
    stop_ev = threading.Event()

    def _worker(wid: int):
        fe_w = CausalFrontendV7(SR)
        rng_w = np.random.default_rng(args.seed + 1000 * wid + 77)
        try:
            while not stop_ev.is_set():
                b = sample_v14_batch(
                    fe_w, rng_w, args.batch_size, args.chunk_frames,
                    egdb_train, gaps_train, gs_train, gt_train, idmt_train, chord6_bank,
                    gt_probs, idmt_probs, mixup_pool, mixup_probs,
                )
                while not stop_ev.is_set():
                    try:
                        q.put(b, timeout=0.5); break
                    except queue.Full:
                        continue
        except Exception as e:
            q.put(e)

    for w in range(3):
        threading.Thread(target=_worker, args=(w,), daemon=True).start()

    eval_bs = 4 if is_web else 2
    best_comb = -999.0
    best_sd = None
    best_ev = None
    t_start = time.perf_counter()
    stage1_steps = min(120, args.steps) if args.steps <= 120 else min(120, args.steps // 5)
    w1 = min(30, max(1, stage1_steps // 3))
    lr_s2_new_hi = 5.0e-4 if is_web else 3.5e-4
    lr_s2_new_lo = 4.0e-5 if is_web else 3.0e-5
    lr_s2_base_hi = 1.0e-4 if is_web else 7.5e-5
    lr_s2_base_lo = 8.0e-6 if is_web else 6.0e-6
    ema_decay = 0.992
    win_re_pos_sum, win_re_pos_cnt = 0.0, 0
    win_re_neg_sum, win_re_neg_cnt = 0.0, 0

    for step in range(1, args.steps + 1):
        if step <= stage1_steps:
            sc1 = min(1.0, step / float(w1))
            opt.param_groups[0]["lr"] = lr_s1_head * sc1
            opt.param_groups[1]["lr"] = lr_s1_slot * sc1
            opt.param_groups[2]["lr"] = lr_s1_slot * sc1
            opt.param_groups[3]["lr"] = 0.0
            opt.param_groups[4]["lr"] = 0.0
        else:
            prog = (step - stage1_steps) / float(max(1, args.steps - stage1_steps))
            cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
            sc2 = min(1.0, (step - stage1_steps) / 30.0)
            lr_s2_new = lr_s2_new_lo + (lr_s2_new_hi - lr_s2_new_lo) * cos_f
            lr_s2_base = lr_s2_base_lo + (lr_s2_base_hi - lr_s2_base_lo) * cos_f
            opt.param_groups[0]["lr"] = lr_s2_new
            opt.param_groups[1]["lr"] = lr_s2_new
            opt.param_groups[2]["lr"] = lr_s2_new
            opt.param_groups[3]["lr"] = 0.5 * lr_s2_new * sc2
            opt.param_groups[4]["lr"] = lr_s2_base * sc2

        opt.zero_grad(set_to_none=True)
        tot_loss_v = tot_lreatt = tot_lf = tot_lage = 0.0
        for _acc in range(args.grad_accum):
            item_b = q.get()
            if isinstance(item_b, Exception):
                raise item_b
            xb, rmsb, ftb, otb, ctb, cmb, offb, strb, velb, vmb, artb, retb, retmb, agetb, agemb = [
                t.to(device) for t in item_b
            ]

            model.train()
            if step <= stage1_steps:
                for mod in model.modules():
                    if isinstance(mod, nn.BatchNorm2d) and mod is not model.rls_bn:
                        mod.eval()
            fl, ol, cl, offl, strl, vell, pre_fl, pre_ol, polyl, artl, reatl, agel = model(xb, return_aux=True)

            # 1. Exact v12 7-head losses (preserving head calibration cleanly)
            o_t_near = F.max_pool1d(otb.transpose(1, 2), kernel_size=3, stride=1, padding=1).transpose(1, 2)
            sustain_non_onset = ((ftb > 0.5) & (o_t_near < 0.05)).float()
            any_onset_t = (otb.amax(dim=-1, keepdim=True) > 0.35)
            cross_str_neg = ((sustain_non_onset > 0.5) & any_onset_t).float()

            f_pad_left = F.pad(ftb.transpose(1, 2), (8, 0))
            recently_active = F.max_pool1d(f_pad_left, kernel_size=9, stride=1).transpose(1, 2)
            post_offset_tail_f = ((recently_active > 0.5) & (ftb < 0.5) & (o_t_near < 0.05)).float()

            n_active_t = ftb.sum(dim=-1, keepdim=True)
            o_att2 = F.max_pool1d(F.pad(otb.transpose(1, 2), (1, 0)), kernel_size=2, stride=1).transpose(1, 2)
            o_att6 = F.max_pool1d(F.pad(otb.transpose(1, 2), (5, 0)), kernel_size=6, stride=1).transpose(1, 2)
            is_att2 = ((o_att2 > 0.25) & (ftb > 0.5)).float()
            is_att6 = ((o_att6 > 0.25) & (ftb > 0.5)).float()
            is_chord = (n_active_t >= 2.5).float()

            poly_extra_f = 0.22 * (n_active_t - 1.0).clamp(0.0, 5.0)
            poly_extra_o = 0.20 * (n_active_t - 1.0).clamp(0.0, 5.0)
            attack_frame_extra = (1.55 + 0.85 * is_chord) * is_att2 + (0.85 + 0.55 * is_chord) * is_att6
            bass_attack_extra = (0.70 * bass_mask + 0.45 * low_e_mask) * (o_t_near > 0.20).float()

            f_prev = F.pad(ftb.transpose(1, 2), (10, 0))[:, :, :-2]
            prev_active_2_10 = F.max_pool1d(f_prev, kernel_size=9, stride=1).transpose(1, 2)
            reattack_pos_extra = 0.65 * ((otb > 0.35) & (prev_active_2_10 > 0.5)).float()

            pos_extra_f = (poly_extra_f + attack_frame_extra + bass_attack_extra).clamp(max=2.80)
            pos_extra_o = (poly_extra_o + bass_attack_extra + reattack_pos_extra + 1.20 * is_att2 * is_chord).clamp(max=2.10)

            up_oct_f, sub_oct_f, adj_neg_f, fif_neg_f = base_train.build_split_harmonic_negative_masks(ftb)
            up_oct_o, sub_oct_o, adj_neg_o, fif_neg_o = base_train.build_split_harmonic_negative_masks(torch.maximum(ftb, otb))

            with torch.no_grad():
                pf_det = torch.sigmoid(fl.detach())
                po_det = torch.sigmoid(ol.detach())
                neg_f_scores = pf_det * (ftb < 0.5).float()
                neg_o_scores = po_det * (o_t_near < 0.05).float()
                thr_f = torch.topk(neg_f_scores.reshape(-1), max(1, int(0.010 * neg_f_scores.numel()))).values[-1].clamp(min=0.20)
                thr_o = torch.topk(neg_o_scores.reshape(-1), max(1, int(0.008 * neg_o_scores.numel()))).values[-1].clamp(min=0.18)
                ohem_f = ((neg_f_scores >= thr_f) & (ftb < 0.5)).float()
                ohem_o = ((neg_o_scores >= thr_o) & (o_t_near < 0.05)).float()

            extra_neg_f = 5.4 * up_oct_f + 4.0 * sub_oct_f + 2.9 * adj_neg_f + 1.15 * fif_neg_f + 0.88 * post_offset_tail_f + 1.45 * ohem_f
            extra_neg_o = 4.8 * up_oct_o + 3.6 * sub_oct_o + 2.5 * adj_neg_o + 1.05 * fif_neg_o + 2.0 * sustain_non_onset + 2.6 * cross_str_neg + 1.50 * ohem_o

            pw_f, pw_o = 3.00, 9.0
            loss_f = base_train.focal_bce_with_logits(fl, ftb, pos_weight=pw_f, gamma=1.5, extra_neg_weight=extra_neg_f, extra_pos_weight=pos_extra_f)
            loss_o = base_train.focal_bce_with_logits(ol, otb, pos_weight=pw_o, gamma=1.5, extra_neg_weight=extra_neg_o, extra_pos_weight=pos_extra_o)
            loss_pre_f = base_train.focal_bce_with_logits(pre_fl, ftb, pos_weight=pw_f, gamma=1.5, extra_neg_weight=extra_neg_f, extra_pos_weight=pos_extra_f)
            loss_pre_o = base_train.focal_bce_with_logits(pre_ol, otb, pos_weight=pw_o, gamma=1.5, extra_neg_weight=extra_neg_o, extra_pos_weight=pos_extra_o)
            loss_c = base_train.focal_bce_with_logits(cl[cmb > 0.5], ctb[cmb > 0.5], pos_weight=6.5, gamma=1.5) if cmb.sum() > 0.5 else torch.zeros((), device=device)
            sustain_non_off = ((ftb > 0.5) & (offb < 0.05)).float()
            loss_off = base_train.focal_bce_with_logits(offl, offb, pos_weight=5.6, gamma=1.5, extra_neg_weight=2.6 * sustain_non_off)
            loss_poly = F.cross_entropy(polyl.reshape(-1, 7), torch.clamp((ftb > 0.5).sum(dim=-1), 0, 6).long().reshape(-1))

            str_valid = (strb >= 0)
            if str_valid.any():
                ce_elem = F.cross_entropy(strl[str_valid], strb[str_valid], reduction="none")
                w_tot = str_cls_w[strb[str_valid]] * (1.0 + 3.0 * (o_att6[str_valid] > 0.25).float()) * ambig_pitch_w.expand_as(strb)[str_valid]
                loss_str = (ce_elem * w_tot).sum() / (w_tot.sum() + 1e-6)
            else:
                loss_str = torch.zeros((), device=device)

            vm_sum = vmb.sum()
            loss_vel = (F.smooth_l1_loss(torch.sigmoid(vell), velb, beta=0.05, reduction="none") * vmb).sum() / vm_sum if vm_sum > 0.5 else torch.zeros((), device=device)
            art_valid = (artb >= 0)
            loss_art = F.cross_entropy(artl[art_valid], artb[art_valid], weight=art_cls_w) if art_valid.any() else torch.zeros((), device=device)

            loss_v12 = (
                1.05 * loss_f + 1.85 * loss_o + 0.42 * loss_pre_f + 0.42 * loss_pre_o
                + 0.75 * loss_c + 0.95 * loss_off + 0.025 * loss_poly
                + 0.44 * loss_str + 0.22 * loss_vel + 0.14 * loss_art
            )

            # 2. Sustain-Conditioned v12-Scale Kalman Re-Attack Focal BCE (pos=8.0 vs hard sustain OHEM) + Sub-Hop Onset-Age Loss!
            bce_re = F.binary_cross_entropy_with_logits(reatl, retb, reduction="none")
            p_re = torch.sigmoid(reatl)
            pt_re = torch.where(retb > 0.5, p_re, 1.0 - p_re).clamp(1e-6, 1.0)
            is_pos_re = (retb > 0.5) & (retmb > 0.5)
            is_neg_re = (retb <= 0.5) & (retmb > 0.5)
            if is_neg_re.any():
                with torch.no_grad():
                    neg_scores_re = p_re.detach() * is_neg_re.float()
                    k_ohem_re = max(1, int(0.05 * float(is_neg_re.sum().item())))
                    thr_re = torch.topk(neg_scores_re.reshape(-1), k_ohem_re).values[-1].clamp(min=0.12)
                    ohem_re = ((neg_scores_re >= thr_re) & is_neg_re).float()
                    win_re_neg_sum += float(p_re[is_neg_re].mean().item())
                    win_re_neg_cnt += 1
            else:
                ohem_re = torch.zeros_like(retb)
            if is_pos_re.any():
                with torch.no_grad():
                    win_re_pos_sum += float(p_re[is_pos_re].mean().item())
                    win_re_pos_cnt += 1
            pos_w_re = torch.where(is_pos_re, reatl.new_full((), 8.0), 1.0 + 4.0 * cross_str_neg + 4.0 * ohem_re)
            loss_reatt = (bce_re * ((1.0 - pt_re) ** 1.5) * pos_w_re * retmb).sum() / retmb.sum().clamp(min=1.0)
            am_sum = agemb.sum()
            loss_age = (F.smooth_l1_loss(torch.sigmoid(agel), agetb, beta=0.08, reduction="none") * agemb).sum() / am_sum if am_sum > 0.5 else torch.zeros((), device=device)

            # Gentle L2 backbone preservation anchor against v12 weights
            loss_anchor = torch.zeros((), device=device)
            for k, p in model.named_parameters():
                if k == "in_conv.weight":
                    loss_anchor = loss_anchor + (p[:, :60] - anchors["in_conv_v12"]).pow(2).sum()
                elif k in anchors:
                    loss_anchor = loss_anchor + (p - anchors[k]).pow(2).sum()

            loss_res_damp = model.rls_head.weight[:3].pow(2).sum() + model.rls_head.bias[:3].pow(2).sum()
            damp_w = 0.15 if step <= stage1_steps else 0.02
            loss = (
                1.00 * loss_v12
                + 2.20 * loss_reatt
                + 0.35 * loss_age
                + 1.5e-4 * loss_anchor
                + damp_w * loss_res_damp
            ) / float(args.grad_accum)
            loss.backward()
            tot_loss_v += loss.item()
            tot_lreatt += loss_reatt.item() / float(args.grad_accum)
            tot_lf += loss_f.item() / float(args.grad_accum)
            tot_lage += loss_age.item() / float(args.grad_accum)

        nn.utils.clip_grad_norm_(model.parameters(), 2.5)
        opt.step()
        if step <= stage1_steps:
            with torch.no_grad():
                model.in_conv.weight[:, :60].copy_(anchors["in_conv_v12"])
        if step == stage1_steps:
            for p in p_base + p_in_conv:
                opt.state.pop(p, None)

        eff_decay = min(ema_decay, 1.0 - 1.0 / float(step + 10))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(eff_decay).add_(pm, alpha=1.0 - eff_decay)
            for be, bm in zip(ema_model.buffers(), model.buffers()):
                be.copy_(bm)

        if step % 25 == 0 and device.type == "mps":
            torch.mps.empty_cache()

        if step % 25 == 0 or step == 1 or step == 5:
            el = time.perf_counter() - t_start
            gam = float(ema_model.hex_slot.rezero_gamma.item())
            out_n = float(ema_model.hex_slot.out_proj.weight.norm().item())
            rls_h = float(ema_model.rls_head.weight[3].norm().item())
            rls_n = float(ema_model.in_conv.weight[:, 60:72].norm().item())
            re_p_pos = win_re_pos_sum / float(max(1, win_re_pos_cnt))
            re_p_neg = win_re_neg_sum / float(max(1, win_re_neg_cnt))
            print(
                f"step {step:4d}/{args.steps} | tot={tot_loss_v:.4f} (re={tot_lreatt:.4f} fr={tot_lf:.4f} age={tot_lage:.4f}) "
                f"| re_p+={re_p_pos:.3f} re_p-={re_p_neg:.3f} gamma={gam:+.4f} out_n={out_n:.3f} rls_h={rls_h:.3f} rls_n={rls_n:.3f} "
                f"| {el:.1f}s ({el/step:.2f}s/step)",
                flush=True,
            )
            win_re_pos_sum, win_re_pos_cnt = 0.0, 0
            win_re_neg_sum, win_re_neg_cnt = 0.0, 0

        if need_val and ((args.eval_every <= args.steps and step == args.steps) or (step % args.eval_every == 0)):
            if device.type == "mps":
                torch.mps.empty_cache()
            gc.collect()
            ev = eval_v14_val(ema_model, device, gs_f, eg_f, id_f, ff_f, ch4_f, ch6_f, hum_f, eval_bs=eval_bs, run_leg=False)
            c_gs, c_eg, c_id, c_ff, c_c4, c_c6 = ev["v14"]
            print(
                f"  [VAL step {step:4d} V14] comb={ev['comb_v14']:.4f} Hum={ev['hum_v14']} | "
                f"GS04={c_gs['micro_onset_f1']:.3f}(L={c_gs['median_latency_ms']:+.1f}ms) | "
                f"EGDB={c_eg['micro_onset_f1']:.3f} | IDMT={c_id['micro_onset_f1']:.3f} | "
                f"FF0ms={c_ff['micro_onset_f1']:.3f}(P={c_ff['micro_onset_precision']:.3f},R={c_ff['micro_onset_recall']:.3f},L={c_ff['median_latency_ms']:+.1f}ms) | "
                f"CH4={c_c4['micro_onset_f1']:.3f} | CH6={c_c6['micro_onset_f1']:.3f}",
                flush=True,
            )
            if ev["leg"] is not None:
                l_gs, l_eg, l_id, l_ff, l_c4, l_c6 = ev["leg"]
                print(
                    f"  [VAL step {step:4d} LEG] comb={ev['comb_leg']:.4f} Hum={ev['hum_leg']} | "
                    f"GS04={l_gs['micro_onset_f1']:.3f} | EGDB={l_eg['micro_onset_f1']:.3f} | IDMT={l_id['micro_onset_f1']:.3f} | "
                    f"FF0ms={l_ff['micro_onset_f1']:.3f} | CH4={l_c4['micro_onset_f1']:.3f} | CH6={l_c6['micro_onset_f1']:.3f}",
                    flush=True,
                )
            score_cur = max(ev["comb_v14"], -99.0)
            sd_cpu = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            if score_cur > best_comb:
                best_comb = score_cur
                best_sd = sd_cpu
                best_ev = ev
                torch.save({
                    "model": best_sd, "arch_version": 10, "c_fine": cf, "c_semi": cs, "c_in": 72,
                    "step": step, "val": ev,
                }, out_ckpt)
                print(f"    -> Saved new BEST {out_ckpt.name} (comb_v14={best_comb:.4f})", flush=True)

    last_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
    if not args.ckpt:
        last_ckpt = out_ckpt.with_name(f"causal_guitar_v14_{args.variant}_last.pt")
        torch.save({
            "model": last_sd, "arch_version": 10, "c_fine": cf, "c_semi": cs, "c_in": 72,
            "step": args.steps, "val": best_ev,
        }, last_ckpt)
        print(f"Saved last checkpoint -> {last_ckpt}", flush=True)

    # Exact cumulative BN recalibration on best EMA weights (zero test leakage!)
    if best_sd is not None and args.bn_batches > 0 and need_val:
        print(f"Running {args.bn_batches}-batch exact cumulative BN recalibration on best checkpoint...", flush=True)
        sd_bn = recalibrate_bn(ema_model, best_sd, q, device, n_batches=args.bn_batches)
        ema_model.load_state_dict(sd_bn)
        ev_bn = eval_v14_val(ema_model, device, gs_f, eg_f, id_f, ff_f, ch4_f, ch6_f, hum_f, eval_bs=eval_bs, run_leg=True)
        c_gs, c_eg, c_id, c_ff, c_c4, c_c6 = ev_bn["v14"]
        l_gs, l_eg, l_id, l_ff, l_c4, l_c6 = ev_bn["leg"]
        print(
            f"  [FINAL BN-RECAL V14] comb={ev_bn['comb_v14']:.4f} Hum={ev_bn['hum_v14']} | "
            f"GS04={c_gs['micro_onset_f1']:.3f}(L={c_gs['median_latency_ms']:+.1f}ms) | EGDB={c_eg['micro_onset_f1']:.3f} | IDMT={c_id['micro_onset_f1']:.3f} | "
            f"FF0ms={c_ff['micro_onset_f1']:.3f}(L={c_ff['median_latency_ms']:+.1f}ms) | CH4={c_c4['micro_onset_f1']:.3f} | CH6={c_c6['micro_onset_f1']:.3f}",
            flush=True,
        )
        print(
            f"  [FINAL BN-RECAL LEG] comb={ev_bn['comb_leg']:.4f} Hum={ev_bn['hum_leg']} | "
            f"GS04={l_gs['micro_onset_f1']:.3f} | EGDB={l_eg['micro_onset_f1']:.3f} | IDMT={l_id['micro_onset_f1']:.3f} | "
            f"FF0ms={l_ff['micro_onset_f1']:.3f} | CH4={l_c4['micro_onset_f1']:.3f} | CH6={l_c6['micro_onset_f1']:.3f}",
            flush=True,
        )
        final_sd = sd_bn if ev_bn["comb_v14"] >= best_comb - 0.002 else best_sd
        final_ev = ev_bn if ev_bn["comb_v14"] >= best_comb - 0.002 else best_ev
        torch.save({
            "model": final_sd, "arch_version": 10, "c_fine": cf, "c_semi": cs, "c_in": 72,
            "step": args.steps, "val": final_ev,
        }, out_ckpt)
        print(f"Final checkpoint saved -> {out_ckpt}", flush=True)
    elif best_sd is None:
        if args.bn_batches > 0:
            last_sd = recalibrate_bn(
                ema_model, last_sd, q, device, n_batches=args.bn_batches,
                only_rls_bn=(args.steps <= stage1_steps),
            )
        torch.save({
            "model": last_sd, "arch_version": 10, "c_fine": cf, "c_semi": cs, "c_in": 72,
            "step": args.steps, "val": None,
        }, out_ckpt)
        print(f"Saved checkpoint (no eval run) -> {out_ckpt}", flush=True)

    stop_ev.set()


if __name__ == "__main__":
    main()

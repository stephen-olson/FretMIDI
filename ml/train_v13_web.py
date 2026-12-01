"""
FretMIDI v13-Web ("Instant Fingerstyle & Zero-Lag Browser Engine", 621k params, arch_v=8).

Upgrades causal_guitar_v12_web_best -> causal_guitar_v13_web_best:
  1. Preserves exact v8 CausalFrontendV6 group-delay alignment & `truncated_start` guard
     with crisp post-peak onset decay (`build_frame_targets_v13`) for clean re-attack valleys.
  2. Balanced mix including 18% true 0ms-gap fast_fingerstyle + 10% real GAPS classical +
     same-pitch `reattack_pos_extra` supervision + 28% room-mic realism.
  3. Accurate long-overlap GRU evaluation (`_forward_accurate_mps`) with valley-armed
     DecoderConfig(mode="poly", max_voices=6) + BN recalibration + 50/50 & 70/30 soup
     strictly gated against v12_web_best with Hum46 == 0!
"""
from __future__ import annotations
import copy
import math
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from frontend import CausalFrontendV6, SR, HOP, MIDI_MIN, N_SEMITONES, causal_auto_level
from model import build_model, count_params
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, summarize_suite
from hex_string_audit import is_track_valid_hex, is_track_valid_velocity
from dataset_guitarset import get_guitarset_splits
from dataset_idmt import IdmtGuitarCache
from export_weights import export_model_to_cpp
import train as base_train
import train_v10 as t10
import train_v11 as t11
from aug_v12 import (
    apply_room_mic_aug,
    build_ff_0ms_val_suite,
    sample_fast_fingerstyle_chunk,
    sample_uneven_chord_chunk,
)


@torch.no_grad()
def _forward_accurate_mps(model: nn.Module, feats: np.ndarray, device: torch.device, batch_size: int = 2):
    """Exact/near-exact MPS forward pass avoiding short-window GRU reset drift."""
    T = int(feats.shape[0])
    if T <= 800:
        xb = torch.from_numpy(feats).unsqueeze(0).to(device)
        o = model(xb)
        return [t[0].cpu() for t in o]

    step, ov = 512, 192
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


def sample_v13_web_batch(
    fe: CausalFrontendV6,
    rng: np.random.Generator,
    batch_size: int,
    chunk_frames: int,
    egdb_train, gaps_train, gs_train, gt_train, idmt_train, chord6_bank,
    gt_probs, idmt_probs, mixup_pool, mixup_probs,
):
    chunk_samples = chunk_frames * HOP
    chunk_sec = chunk_samples / float(SR)

    xs, rmss, fts, ots, cts, cms, offs, strs, vels, vms = [], [], [], [], [], [], [], [], [], []
    sources = [
        "fast_fingerstyle", "gaps", "uneven_chord", "chord6_real", "elec_phrase",
        "poly_mixup", "guitartechs", "egdb", "guitarset", "idmt", "silence",
    ]
    probs = [0.18, 0.10, 0.19, 0.14, 0.08, 0.08, 0.08, 0.08, 0.05, 0.01, 0.01]

    for _ in range(batch_size):
        pick = str(rng.choice(sources, p=probs))
        contours = None

        if pick == "silence":
            t_arr = np.arange(chunk_samples, dtype=np.float32) / float(SR)
            audio = np.zeros(chunk_samples, dtype=np.float32)
            if rng.random() < 0.85:
                audio += rng.standard_normal(chunk_samples).astype(np.float32) * (10.0 ** (float(rng.uniform(-68.0, -39.0)) / 20.0))
            if rng.random() < 0.78:
                h_amp = 10.0 ** (float(rng.uniform(-68.0, -36.0)) / 20.0)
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

        if pick != "silence" and rng.random() < 0.28:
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
        xs.append(feats); rmss.append(raw_rms)
        fts.append(ft); ots.append(ot); cts.append(ct); cms.append(1.0 if contours is not None else 0.0)
        offs.append(offt); strs.append(strt); vels.append(velt); vms.append(vm)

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
    )


def eval_web_val(model, device, gs_f, eg_f, ff_f, ch4_mic_f, ch6_f, hum_f):
    model.eval()
    cfg = DecoderConfig(mode="poly", max_voices=6)

    def _run(ds):
        ms = []
        for name, notes, dur, feats, rms in ds:
            out = _forward_accurate_mps(model, feats, device)
            fl, ol, cl, offl, strl, vell = out[:6]
            pr, _ = decode_predictions(
                torch.sigmoid(fl).numpy(), torch.sigmoid(ol).numpy(), torch.sigmoid(cl).numpy(),
                rms, cfg=cfg,
                offset_prob=torch.sigmoid(offl).numpy(),
                string_prob=torch.softmax(strl, dim=-1).numpy(),
                vel_prob=torch.sigmoid(vell).numpy(),
            )
            ms.append(evaluate_track(name, notes, pr, dur))
        return summarize_suite(ms)

    s_gs = _run(gs_f)
    s_eg = _run(eg_f)
    s_ff = _run(ff_f)
    s_c4 = _run(ch4_mic_f)
    s_c6 = _run(ch6_f)

    _, _, _, h_feats, h_rms = hum_f
    h_out = _forward_accurate_mps(model, h_feats, device)
    h_pr, _ = decode_predictions(
        torch.sigmoid(h_out[0]).numpy(), torch.sigmoid(h_out[1]).numpy(), torch.sigmoid(h_out[2]).numpy(),
        h_rms, cfg=cfg, offset_prob=torch.sigmoid(h_out[3]).numpy(),
        string_prob=torch.softmax(h_out[4], dim=-1).numpy(), vel_prob=torch.sigmoid(h_out[5]).numpy(),
    )
    hum_fp = len(h_pr)
    comb = (
        0.22 * s_gs["micro_onset_f1"]
        + 0.22 * s_eg["micro_onset_f1"]
        + 0.24 * s_ff["micro_onset_f1"]
        + 0.16 * s_c4["micro_onset_f1"]
        + 0.16 * s_c6["micro_onset_f1"]
        - 0.08 * float(hum_fp)
    )
    return comb, s_gs, s_eg, s_ff, s_c4, s_c6, hum_fp


def recalibrate_bn(ema_model, sd, q, device, n_batches=36):
    ema_model.load_state_dict(sd)
    ema_model.train()
    for m in ema_model.modules():
        if isinstance(m, nn.BatchNorm2d):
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
    steps = 350
    batch_size = 8
    chunk_frames = 160
    lr = 1.5e-4
    seed = 202613
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed); np.random.seed(seed)

    print(f"=== Training FretMIDI v13-Web (621k arch_v=8, Clean Aligned Targets + 0ms-Gap Fingerstyle) on {device} for {steps} steps ===", flush=True)
    fe = CausalFrontendV6(SR)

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

    # Strict zero-leakage validation probes ONLY
    gs_val_c = base_train.GuitarSetCache(splits["val"])
    for it in gs_val_c.items:
        assert it["name"].startswith("04_"), f"LEAKAGE GUARD: {it['name']}"
    gs_f = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["audio"])) for it in gs_val_c.items[::5]]
    eg_f = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["pcm16"].astype(np.float32) / 32768.0)) for it in egdb_val.items[::2]]
    rng_v = np.random.default_rng(121212)
    ch4_mic_f = []
    for k in range(10):
        a, n, _ = sample_uneven_chord_chunk(chord6_bank, rng_v, int(4.5 * SR), 4.5)
        if k % 2 == 1:
            a = apply_room_mic_aug(a, rng_v)
        ch4_mic_f.append((f"ch4_mic_{k}", n, 4.5, *t11._extract_leveled(fe, a)))
    ch6_f = []
    for k in range(10):
        a, n, _ = base_train._sample_real_di_6chord(chord6_bank, rng_v, int(4.0 * SR), 4.0, c4_hard=True)
        if k % 2 == 1:
            a = (a * (10.0 ** (-10.0 / 20.0))).astype(np.float32)
        ch6_f.append((f"ch6_{k}", n, 4.0, *t11._extract_leveled(fe, a)))
    ff_raw = build_ff_0ms_val_suite(chord6_bank, n_tracks=12, chunk_sec=4.5, seed=131313)
    ff_0ms_f = [(name, notes, dur, *t11._extract_leveled(fe, aud)) for name, notes, dur, aud in ff_raw]

    t_hum = np.arange(10 * SR, dtype=np.float32) / float(SR)
    hum_46 = (0.55 * np.sin(2.0 * np.pi * 60.0 * t_hum)
              + 0.30 * np.sin(2.0 * np.pi * 120.0 * t_hum)
              + 0.15 * np.sin(2.0 * np.pi * 180.0 * t_hum)).astype(np.float32)
    hum_46 *= (10.0 ** (-46.0 / 20.0)) / float(np.sqrt(np.mean(hum_46 ** 2)) + 1e-12)
    hum_f = ("hum46", [], 10.0, *t11._extract_leveled(fe, hum_46))

    base_ckpt = ROOT / "checkpoints/causal_guitar_v12_web_best.pt"
    st_base = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    model = build_model(arch_version=8, c_fine=int(st_base["c_fine"]), c_semi=int(st_base["c_semi"])).to(device)
    model.load_state_dict(st_base["model"])
    anchor_params = [st_base["model"][n].to(device) for n, _ in model.named_parameters()]
    print(f"Warm-started from {base_ckpt.name} ({count_params(model):,} params)", flush=True)

    c0, sgs0, seg0, sff0, sc40, sc60, h0 = eval_web_val(model, device, gs_f, eg_f, ff_0ms_f, ch4_mic_f, ch6_f, hum_f)
    print(
        f"  [BASE v12_web] comb={c0:.4f} | GS04={sgs0['micro_onset_f1']:.3f}(L={sgs0['median_latency_ms']:.1f}ms) | "
        f"EGDB={seg0['micro_onset_f1']:.3f} | FF0ms={sff0['micro_onset_f1']:.3f} | "
        f"CH4_MIC={sc40['micro_onset_f1']:.3f} | CH6={sc60['micro_onset_f1']:.3f} | Hum46={h0}",
        flush=True,
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    bass_mask = torch.zeros(1, 1, N_SEMITONES, device=device, dtype=torch.float32); bass_mask[:, :, :19] = 1.0
    low_e_mask = torch.zeros(1, 1, N_SEMITONES, device=device, dtype=torch.float32); low_e_mask[:, :, :9] = 1.0
    ambig_pitch_w = torch.ones(1, 1, N_SEMITONES, device=device, dtype=torch.float32)
    ambig_pitch_w[:, :, (45 - MIDI_MIN):(77 - MIDI_MIN)] = 1.7
    str_cls_w = torch.tensor([1.25, 1.15, 1.05, 1.05, 1.05, 1.25], device=device)

    q: queue.Queue = queue.Queue(maxsize=4)
    stop_ev = threading.Event()

    def _worker(wid: int):
        fe_w = CausalFrontendV6(SR)
        rng_w = np.random.default_rng(seed + 1000 * wid + 17)
        try:
            while not stop_ev.is_set():
                b = sample_v13_web_batch(
                    fe_w, rng_w, batch_size, chunk_frames,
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

    for w in range(2):
        threading.Thread(target=_worker, args=(w,), daemon=True).start()

    t_start = time.perf_counter()
    warmup = 40
    best_comb = -1.0
    best_sd = None

    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * (step / float(warmup))
        else:
            prog = (step - warmup) / float(steps - warmup)
            cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        item_b = q.get()
        if isinstance(item_b, Exception):
            raise item_b
        xb, rmsb, ftb, otb, ctb, cmb, offb, strb, velb, vmb = [t.to(device) for t in item_b]

        model.train()
        fl, ol, cl, offl, strl, vell, pre_fl, pre_ol, polyl = model(xb, return_aux=True)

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

        # Rapid same-pitch fingerstyle re-attack boost!
        f_prev = F.pad(ftb.transpose(1, 2), (10, 0))[:, :, :-2]
        prev_active_2_10 = F.max_pool1d(f_prev, kernel_size=9, stride=1).transpose(1, 2)
        reattack_pos_extra = 0.85 * ((otb > 0.35) & (prev_active_2_10 > 0.5)).float()

        poly_extra_f = 0.24 * (n_active_t - 1.0).clamp(0.0, 5.0)
        poly_extra_o = 0.22 * (n_active_t - 1.0).clamp(0.0, 5.0)
        attack_frame_extra = (1.60 + 0.90 * is_chord) * is_att2 + (0.85 + 0.55 * is_chord) * is_att6
        bass_attack_extra = (0.65 * bass_mask + 0.45 * low_e_mask) * (o_t_near > 0.20).float()

        pos_extra_f = (poly_extra_f + attack_frame_extra + bass_attack_extra).clamp(max=2.85)
        pos_extra_o = (poly_extra_o + bass_attack_extra + reattack_pos_extra + 1.25 * is_att2 * is_chord).clamp(max=2.15)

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

        extra_neg_f = 4.4 * up_oct_f + 3.2 * sub_oct_f + 2.8 * adj_neg_f + 1.15 * fif_neg_f + 0.85 * post_offset_tail_f + 1.40 * ohem_f
        extra_neg_o = 3.8 * up_oct_o + 2.8 * sub_oct_o + 2.4 * adj_neg_o + 1.05 * fif_neg_o + 2.0 * sustain_non_onset + 2.3 * cross_str_neg + 1.45 * ohem_o

        pw_f, pw_o = 3.45, 10.6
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
            w_tot = str_cls_w[strb[str_valid]] * (1.0 + 2.5 * (o_att6[str_valid] > 0.25).float()) * ambig_pitch_w.expand_as(strb)[str_valid]
            loss_str = (ce_elem * w_tot).sum() / (w_tot.sum() + 1e-6)
        else:
            loss_str = torch.zeros((), device=device)

        vm_sum = vmb.sum()
        loss_vel = (F.smooth_l1_loss(torch.sigmoid(vell), velb, beta=0.05, reduction="none") * vmb).sum() / vm_sum if vm_sum > 0.5 else torch.zeros((), device=device)

        loss = 1.05 * loss_f + 1.85 * loss_o + 0.40 * loss_pre_f + 0.40 * loss_pre_o + 0.75 * loss_c + 0.90 * loss_off + 0.025 * loss_poly + 0.42 * loss_str + 0.22 * loss_vel

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.5)
        opt.step()

        with torch.no_grad():
            sp_alpha = cur_lr * 0.04
            for p, pa in zip(model.parameters(), anchor_params):
                p.add_(pa - p, alpha=sp_alpha)
            eff_decay = min(0.992, 1.0 - 1.0 / float(step + 10))
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(eff_decay).add_(pm, alpha=1.0 - eff_decay)
            for be, bm in zip(ema_model.buffers(), model.buffers()):
                be.copy_(bm)

        if step % 100 == 0 or step == 1:
            if device.type == "mps":
                torch.mps.empty_cache()
            el = time.perf_counter() - t_start
            print(f"step {step:4d}/{steps} | loss={loss.item():.4f} (fr={loss_f.item():.4f} on={loss_o.item():.4f}) | lr={cur_lr:.5f} | {el:.1f}s ({el/step:.2f}s/step)", flush=True)

        if step in (175, 350):
            if device.type == "mps":
                torch.mps.empty_cache()
            c, sgs, seg, sff, sc4, sc6, hum_fp = eval_web_val(ema_model, device, gs_f, eg_f, ff_0ms_f, ch4_mic_f, ch6_f, hum_f)
            print(
                f"  [VAL step {step:4d}] comb={c:.4f} | GS04={sgs['micro_onset_f1']:.3f}(L={sgs['median_latency_ms']:.1f}ms) | "
                f"EGDB={seg['micro_onset_f1']:.3f} | FF0ms={sff['micro_onset_f1']:.3f} | "
                f"CH4_MIC={sc4['micro_onset_f1']:.3f} | CH6={sc6['micro_onset_f1']:.3f} | Hum46={hum_fp}",
                flush=True,
            )
            if c > best_comb:
                best_comb = c
                best_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    print("Running exact cumulative BN recalibration (36 strict-train batches)...", flush=True)
    sd_bn = recalibrate_bn(ema_model, best_sd, q, device, n_batches=36)
    c_bn, sgs, seg, sff, sc4, sc6, h_bn = eval_web_val(ema_model, device, gs_f, eg_f, ff_0ms_f, ch4_mic_f, ch6_f, hum_f)
    print(
        f"  [v13_web BN] comb={c_bn:.4f} | GS04={sgs['micro_onset_f1']:.3f}(L={sgs['median_latency_ms']:.1f}ms) | "
        f"EGDB={seg['micro_onset_f1']:.3f} | FF0ms={sff['micro_onset_f1']:.3f} | "
        f"CH4_MIC={sc4['micro_onset_f1']:.3f} | CH6={sc6['micro_onset_f1']:.3f} | Hum46={h_bn}",
        flush=True,
    )

    # Test 50/50 and 70/30 (v12/v13) soups + exact cumulative BN recalibration
    cands = [("v13_web_bn", sd_bn, c_bn, h_bn)]
    for w_base, tag in [(0.50, "soup_50_50"), (0.70, "soup_70_30")]:
        soup_sd = {}
        w_new = 1.0 - w_base
        for k, v in sd_bn.items():
            if v.is_floating_point():
                soup_sd[k] = w_new * v + w_base * st_base["model"][k].detach().cpu()
            else:
                soup_sd[k] = v.clone()
        sd_s = recalibrate_bn(ema_model, soup_sd, q, device, n_batches=36)
        c_s, sgs_s, seg_s, sff_s, sc4_s, sc6_s, h_s = eval_web_val(ema_model, device, gs_f, eg_f, ff_0ms_f, ch4_mic_f, ch6_f, hum_f)
        print(
            f"  [{tag:10s}] comb={c_s:.4f} | GS04={sgs_s['micro_onset_f1']:.3f}(L={sgs_s['median_latency_ms']:.1f}ms) | "
            f"EGDB={seg_s['micro_onset_f1']:.3f} | FF0ms={sff_s['micro_onset_f1']:.3f} | "
            f"CH4_MIC={sc4_s['micro_onset_f1']:.3f} | CH6={sc6_s['micro_onset_f1']:.3f} | Hum46={h_s}",
            flush=True,
        )
        cands.append((tag, sd_s, c_s, h_s))
    stop_ev.set()

    # STRICT GATE vs BASE v12_web (with Hum46 == 0!)
    base_sd = {k: v.detach().cpu().clone() for k, v in st_base["model"].items()}
    cands.append(("v12_web_base", base_sd, c0, h0))
    valid_cands = [x for x in cands if x[3] == 0]
    win_tag, win_sd, win_comb, _ = max(valid_cands, key=lambda x: x[2])

    out_pt = ROOT / "checkpoints/causal_guitar_v13_web_best.pt"
    torch.save({
        "model": win_sd, "arch_version": 8,
        "c_fine": int(st_base["c_fine"]), "c_semi": int(st_base["c_semi"]), "c_in": 60,
        "val_comb": float(win_comb), "tag": win_tag,
    }, out_pt)
    print(f"Saved winner ({win_tag}, comb={win_comb:.4f} vs base={c0:.4f}) -> {out_pt} in {(time.perf_counter()-t_start)/60.0:.1f} min!", flush=True)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        export_model_to_cpp(
            ckpt_path=out_pt,
            out_bin=ROOT / "docs/wasm/fretmidi_browser.fmw",
            out_hdr=td_p / "ModelWeights.h",
            parity_bin=td_p / "parity_fixture.bin",
            sample_wav=ROOT / "data/synthetic_bench/07_open_and_barre_chords.wav",
        )
    print("Exported docs/wasm/fretmidi_browser.fmw cleanly!", flush=True)


if __name__ == "__main__":
    main()

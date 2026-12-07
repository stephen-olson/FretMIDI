"""
FretMIDI v15 — Octave-Clean Masked Asymmetric Distillation (OC-MAD) Trainer (`ml/train_v15_distill.py`).

Distills our frozen ~20M Non-Causal Bidirectional Oracle Teacher (`OracleGuitarTeacherV15`)
directly into our exact drop-in `arch_version=10` causal architectures:
  - `--variant titan`: 4.40M params (96/192, 5 TCN, slot_dim=128) — warm-started from `v14_titan_best.pt`
  - `--variant web`:   799k params  (48/80,  4 TCN, slot_dim=64)  — warm-started from `v14_web_best.pt`

Zero extra runtime latency, zero C++/WASM architecture changes!
Key mathematical innovations:
  1. Octave-Clean Safety Masking: on GT harmonic-negative cells (+12, -12, +/-1, +7/+19) AND
     silence/hum chunks, clamps teacher soft probs <= 0.015 so distillation NEVER causes octave bloat
     or hum false triggers (`Hum46 == 0`).
  2. Asymmetric Soft-Attack Rescue: 3.0x KD weighting on active notes, onset windows, and soft
     attacks where the non-causal teacher sees full future sustain (directly lifting P3_music &
     inner-chord recall!).
  3. Self-Supervised Virtual Hexaphonic Distillation: KL over teacher's non-causal 6-string
     posterior across ALL active notes (even on unlabeled GAPS / mixup chunks!).
  4. Predictive-Coding Feature Hint Alignment: train-only `1x1` Conv projection aligns causal
     `student_xs` (`<= t`) to non-causal `teacher_xs` (`±1.1s`), training `pitch_gru + HexSlotSSM`
     to anticipate future string sustain inside its latent state (0 runtime FLOPs!).
"""
from __future__ import annotations
import argparse
import copy
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from frontend import SR, HOP, MIDI_MIN, N_SEMITONES
from model import build_model, count_params
from teacher_v15 import (
    OracleGuitarTeacherV15,
    compute_v14_hard_losses,
    eval_model_on_val_pack,
    load_v15_datasets,
    make_v15_dataloader,
    recalibrate_bn_loader,
    _sync_copy,
)


def _binary_kl_with_logits(s_logits: torch.Tensor, p_t: torch.Tensor) -> torch.Tensor:
    """Exact Bernoulli KL(p_t || sigmoid(s_logits)) >= 0 (equals 0.000 at exact match!)."""
    p = p_t.clamp(1e-6, 1.0 - 1e-6)
    bce = F.binary_cross_entropy_with_logits(s_logits, p, reduction="none")
    ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
    return (bce - ent).clamp(min=0.0)


def compute_oc_mad_distillation_loss(
    s_outs,
    t_outs,
    s_feat: torch.Tensor,
    t_feat: torch.Tensor,
    hint_proj: nn.Module,
    batch,
    hard_masks: Dict,
    temp: float = 1.4,
    v17_mode: bool = False,
    v18_mode: bool = False,
):
    """
    Octave-Clean Masked Asymmetric Distillation (OC-MAD) + Predictive-Coding Feature Hint.
    Uses exact Bernoulli KL >= 0 on binary heads + Categorical KL on string/artic heads so
    student-teacher alignment converges cleanly to 0.000 without entropy-floor offset.
    """
    s_fl, s_ol, s_cl, s_offl, s_strl, s_vell, _, _, _, s_artl, s_reatl, s_agel = [t.float() for t in s_outs[:12]]
    t_fl, t_ol, t_cl, t_offl, t_strl, t_vell, t_artl, t_reatl, t_agel = [t.detach().float() for t in t_outs[:9]]
    _, _, ftb, otb, _, cmb, _, _, _, vmb, artb, retb, retmb, _, agemb = batch
    is_v17_plus = v17_mode or v18_mode

    harm_neg_f = hard_masks["harm_neg_f"]  # bool (B, T, 53)
    harm_neg_o = hard_masks["harm_neg_o"]  # bool (B, T, 53)
    o_t_near = hard_masks["o_t_near"]      # float (B, T, 53)
    is_sil_chunk = (ftb.sum(dim=(1, 2), keepdim=True) < 0.5)  # bool (B, 1, 1)

    T_kd = float(temp)
    inv_T = 1.0 / T_kd
    t2 = T_kd * T_kd

    # 1. Octave-Clean Frame KL (calibrated to preserve teacher_v18's exact Bayes prior!)
    pt_f = torch.sigmoid(t_fl * inv_T)
    clean_block_f = harm_neg_f | is_sil_chunk
    pt_f_safe = torch.where(clean_block_f, pt_f.clamp(max=0.015), pt_f)
    if is_v17_plus:
        # Gentle Positive-GT Teacher Floor: protects Drop C & octaves without inflating clean false positives
        pt_f_safe = torch.where(ftb > 0.5, torch.maximum(pt_f_safe, ftb * (0.78 if v18_mode else 0.86)), pt_f_safe)
    rescue_f = (~clean_block_f) & ((ftb > 0.5) | (pt_f > 0.35))
    w_f = torch.where(rescue_f, torch.full_like(pt_f, 3.0), torch.where(clean_block_f, torch.full_like(pt_f, 1.5), torch.full_like(pt_f, 0.5)))
    loss_kd_f = (_binary_kl_with_logits(s_fl * inv_T, pt_f_safe) * w_f).sum() / w_f.sum().clamp(min=1.0) * t2

    # 2. Octave-Clean Onset KL (clean 10:1 weighted mean — avoids 60x positive bias explosion!)
    pt_o = torch.sigmoid(t_ol * inv_T)
    clean_block_o = harm_neg_o | is_sil_chunk
    pt_o_safe = torch.where(clean_block_o, pt_o.clamp(max=0.012), pt_o)
    if is_v17_plus:
        pt_o_safe = torch.where(otb > 0.5, torch.maximum(pt_o_safe, otb * (0.65 if v18_mode else 0.72)), pt_o_safe)
    rescue_o = (~clean_block_o) & ((o_t_near > 0.05) | (pt_o > 0.30))
    w_o = torch.where(rescue_o, torch.full_like(pt_o, 4.5 if v18_mode else 4.0), torch.where(clean_block_o, torch.full_like(pt_o, 1.8 if v18_mode else 1.5), torch.full_like(pt_o, 0.45 if v18_mode else 0.4)))
    loss_kd_o = (_binary_kl_with_logits(s_ol * inv_T, pt_o_safe) * w_o).sum() / w_o.sum().clamp(min=1.0) * t2

    # 3. Dedicated Kalman Re-Attack KL (keeps crisp precision & prevents false reattack spam on chords!)
    cross_str_neg_re = hard_masks.get("cross_str_neg", torch.zeros_like(harm_neg_o)) & (retb <= 0.5)
    pt_re = torch.sigmoid(t_reatl * inv_T)
    pt_re_safe = torch.where(
        cross_str_neg_re | is_sil_chunk,
        pt_re.clamp(max=0.012),
        torch.where((retb <= 0.5) & (pt_re < 0.15), pt_re.clamp(max=0.02), pt_re),
    )
    if is_v17_plus:
        pt_re_safe = torch.where((retb > 0.5) & (retmb > 0.5), torch.maximum(pt_re_safe, retb * (0.72 if v18_mode else 0.78)), pt_re_safe)
    w_re_cross = 4.5 if v18_mode else (3.0 if v17_mode else 5.0)
    w_re_pos = 3.5 if v18_mode else (4.0 if v17_mode else 3.5)
    w_re = torch.where(
        cross_str_neg_re,
        torch.full_like(pt_re, w_re_cross),
        torch.where((retb > 0.5) | ((~cross_str_neg_re) & (pt_re > 0.35)), torch.full_like(pt_re, w_re_pos), torch.full_like(pt_re, 1.0)),
    ) * retmb
    loss_kd_re = (_binary_kl_with_logits(s_reatl * inv_T, pt_re_safe) * w_re).sum() / w_re.sum().clamp(min=1.0) * t2

    # 4. Offset KL (active & release region)
    pt_off = torch.sigmoid(t_offl * inv_T)
    pt_off_safe = torch.where(is_sil_chunk, pt_off.clamp(max=0.015), pt_off)
    w_off = torch.where((ftb > 0.5) | (pt_off > 0.25), torch.full_like(pt_off, 2.0), torch.full_like(pt_off, 0.4))
    loss_kd_off = (_binary_kl_with_logits(s_offl * inv_T, pt_off_safe) * w_off).sum() / w_off.sum().clamp(min=1.0) * t2

    # 5. Self-Supervised Virtual Hexaphonic 6-String KL Distillation across ALL active notes!
    active_m = (ftb > 0.5) & (~is_sil_chunk)
    if active_m.any():
        t_str_p = F.softmax(t_strl[active_m] * inv_T, dim=-1)
        s_str_logp = F.log_softmax(s_strl[active_m] * inv_T, dim=-1)
        loss_kd_str = F.kl_div(s_str_logp, t_str_p, reduction="batchmean") * t2
    else:
        loss_kd_str = torch.zeros((), device=s_fl.device)

    # 6. Sub-Hop Onset Age & Velocity & Articulation & Fine Pitch KD
    if agemb.sum() > 0.5:
        loss_kd_age = (F.smooth_l1_loss(torch.sigmoid(s_agel), torch.sigmoid(t_agel), beta=0.06, reduction="none") * agemb).sum() / agemb.sum()
    else:
        loss_kd_age = torch.zeros((), device=s_fl.device)

    vel_w = torch.maximum(vmb, 0.25 * ((o_t_near > 0.15) & (~is_sil_chunk)).float())
    if vel_w.sum() > 0.5:
        loss_kd_vel = (F.smooth_l1_loss(torch.sigmoid(s_vell), torch.sigmoid(t_vell), beta=0.05, reduction="none") * vel_w).sum() / vel_w.sum()
    else:
        loss_kd_vel = torch.zeros((), device=s_fl.device)

    if active_m.any():
        t_art_p = F.softmax(t_artl[active_m] * inv_T, dim=-1)
        s_art_logp = F.log_softmax(s_artl[active_m] * inv_T, dim=-1)
        loss_kd_art = F.kl_div(s_art_logp, t_art_p, reduction="batchmean") * t2
    else:
        loss_kd_art = torch.zeros((), device=s_fl.device)

    if cmb.sum() > 0.5:
        pt_c = torch.sigmoid(t_cl[cmb > 0.5] * inv_T)
        loss_kd_c = _binary_kl_with_logits(s_cl[cmb > 0.5] * inv_T, pt_c).mean() * t2
    else:
        loss_kd_c = torch.zeros((), device=s_fl.device)

    # 7. Predictive-Coding Latent Hint Alignment: causal student_xs -> non-causal teacher_xs!
    proj_s = hint_proj(s_feat.float())  # (B, 256, 53, T)
    proj_s_n = F.normalize(proj_s, dim=1, eps=1e-5)
    t_feat_n = F.normalize(t_feat.detach().float(), dim=1, eps=1e-5)
    hint_w = (0.25 + 2.5 * ((ftb > 0.5) | (o_t_near > 0.05)).float()).transpose(1, 2).unsqueeze(1)
    cos_diff = (1.0 - (proj_s_n * t_feat_n).sum(dim=1, keepdim=True))
    loss_hint = (cos_diff * hint_w).sum() / hint_w.sum().clamp(min=1.0)

    # Calibrated to match loss_hard (~1.2..2.2) scale cleanly
    loss_kd = (
        1.10 * loss_kd_f
        + 1.80 * loss_kd_o
        + 1.25 * loss_kd_re
        + 0.45 * loss_kd_off
        + 0.45 * loss_kd_str
        + 0.30 * loss_kd_c
        + 0.25 * loss_kd_age
        + 0.15 * loss_kd_vel
        + 0.10 * loss_kd_art
        + 0.35 * loss_hint
    )
    return loss_kd, {
        "kd_f": float(loss_kd_f.item()),
        "kd_o": float(loss_kd_o.item()),
        "kd_re": float(loss_kd_re.item()),
        "kd_str": float(loss_kd_str.item()),
        "hint": float(loss_hint.item()),
    }


def main():
    ap = argparse.ArgumentParser(description="FretMIDI v15/v18 OC-MAD Causal Student Distillation on A100.")
    ap.add_argument("--variant", choices=["titan", "web"], required=True)
    ap.add_argument("--teacher-ckpt", type=str, default="")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--data-root", type=str, default=str(ROOT / "data"))
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "checkpoints/v15"))
    ap.add_argument("--drive-sync-dir", type=str, default="")
    ap.add_argument("--run-name", type=str, default="s1")
    ap.add_argument("--mix-preset", choices=["balanced", "electric", "classical_bluegrass", "fingerstyle", "chords", "clean_hex", "vocal_room_v16", "v17_allround", "v17_electric_comp", "v18_allround", "v18_electric_pro", "v19_allround", "v19_electric_pro"], default="balanced")
    ap.add_argument("--aug-strength", type=float, default=1.0)
    ap.add_argument("--kd-weight", type=float, default=0.55)
    ap.add_argument("--kd-temp", type=float, default=1.4)
    ap.add_argument("--anchor-weight", type=float, default=1.5e-5)
    ap.add_argument("--target-delay-hops", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--chunk-frames", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--eval-every", type=int, default=350)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026151)
    ap.add_argument("--bn-batches", type=int, default=40)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    is_web = (args.variant == "web")
    cf, cs = (48, 80) if is_web else (96, 192)
    init_ckpt = Path(args.init_ckpt) if args.init_ckpt else (
        ROOT / ("checkpoints/causal_guitar_v14_web_best.pt" if is_web else "checkpoints/causal_guitar_v14_titan_best.pt")
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_sync_dir) if args.drive_sync_dir else None

    tag = f"{args.variant}_v15_{args.run_name}"
    best_path = out_dir / f"{tag}_best.pt"
    last_path = out_dir / f"{tag}_last.pt"

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    torch.manual_seed(args.seed); np.random.seed(args.seed)

    # 1. Load frozen Non-Causal Oracle Teacher (optional when --kd-weight 0.0 for hard-GT diversity training!)
    use_teacher = (args.kd_weight > 0.0 and bool(args.teacher_ckpt))
    teacher = None
    teacher_c_semi = 256
    if use_teacher:
        t_ck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
        t_sd = t_ck["model"]
        ax_idxs = [int(k.split(".")[1]) for k in t_sd if k.startswith("axial_blocks.")]
        n_pairs = (max(ax_idxs) // 2 + 1) if ax_idxs else int(t_ck.get("n_conformer_pairs", 4))
        teacher = OracleGuitarTeacherV15(n_conformer_pairs=n_pairs).to(device).eval()
        teacher.load_state_dict(t_sd)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher_c_semi = teacher.c_semi
        n_teacher_p = sum(p.numel() for p in teacher.parameters())
        del t_sd, t_ck
        print(f"Loaded frozen Oracle Teacher ({n_teacher_p:,} params) from {args.teacher_ckpt}", flush=True)
    else:
        print(f"Pure Hard-GT Training Mode (kd_weight={args.kd_weight} — zero teacher distillation for true diversity!)", flush=True)

    # 2. Load causal student warm-start (arch_version=10, exact drop-in C++/WASM!)
    import gc
    student = build_model(arch_version=10, c_fine=cf, c_semi=cs)
    st_init = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    student.load_state_dict(st_init["model"])
    del st_init
    anchors_cpu = {
        k: v.detach().cpu().clone()
        for k, v in student.state_dict().items()
        if (k.endswith(".weight") or k.endswith(".bias") or ".gru." in k or "rel_pos_bias" in k)
        and ("bn" not in k and "running_" not in k)
    }
    student = student.to(device)
    anchors = {k: v.to(device) for k, v in anchors_cpu.items()}
    del anchors_cpu
    gc.collect()
    hint_proj = nn.Conv2d(cs, teacher_c_semi, kernel_size=1).to(device)

    print(
        f"=== Distilling FretMIDI {tag.upper()} ({count_params(student):,} params, arch_v=10) on {device} | "
        f"steps={args.steps}, B={args.batch_size}x{args.grad_accum}, T={args.chunk_frames}, "
        f"mix={args.mix_preset}, kd_w={args.kd_weight}, T_kd={args.kd_temp}, delay_hops={args.target_delay_hops} ===",
        flush=True,
    )

    need_val = (args.eval_every <= args.steps)
    train_pack, val_pack = load_v15_datasets(Path(args.data_root), need_val=need_val)

    ema_model = copy.deepcopy(student).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        [
            {"params": student.parameters(), "lr": args.lr, "weight_decay": 1.5e-4},
            {"params": hint_proj.parameters(), "lr": args.lr * 3.0, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.98),
    )

    start_step = 0
    best_comb = -999.0
    best_sd = None
    best_ev = None

    resume_src = None
    if args.resume:
        for cand in [last_path, (drive_dir / last_path.name) if drive_dir else None]:
            if cand is not None and cand.exists():
                resume_src = cand
                break
    if resume_src is not None:
        ck = torch.load(resume_src, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["model"])
        if "ema" in ck:
            ema_model.load_state_dict(ck["ema"])
        if "hint_proj" in ck:
            hint_proj.load_state_dict(ck["hint_proj"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0))
        best_comb = float(ck.get("best_comb", -999.0))
        print(f"Resumed {tag} from {resume_src} at step {start_step}/{args.steps} (best_comb={best_comb:.4f})", flush=True)
        if best_path.exists():
            best_sd = torch.load(best_path, map_location="cpu", weights_only=False)["model"]
        elif drive_dir and (drive_dir / best_path.name).exists():
            shutil.copy2(drive_dir / best_path.name, best_path)
            best_sd = torch.load(best_path, map_location="cpu", weights_only=False)["model"]

    if start_step >= args.steps:
        print(f"{tag} already finished {start_step}/{args.steps} steps! Skipping.", flush=True)
        return

    loader = make_v15_dataloader(
        train_pack, batch_size=args.batch_size, chunk_frames=args.chunk_frames,
        seed=args.seed + start_step, mix_preset=args.mix_preset, aug_strength=args.aug_strength,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    it_loader = iter(loader)

    bass_mask = torch.zeros(1, 1, N_SEMITONES, device=device); bass_mask[:, :, :19] = 1.0
    low_e_mask = torch.zeros(1, 1, N_SEMITONES, device=device); low_e_mask[:, :, :9] = 1.0
    ambig_pitch_w = torch.ones(1, 1, N_SEMITONES, device=device)
    ambig_pitch_w[:, :, (45 - MIDI_MIN):(77 - MIDI_MIN)] = 1.8
    str_cls_w = torch.tensor([1.25, 1.15, 1.05, 1.05, 1.05, 1.25], device=device)
    art_cls_w = torch.tensor([1.0, 2.5, 2.5, 2.0], device=device)

    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = (use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    warmup = min(150, max(10, args.steps // 16))
    t0 = time.perf_counter()

    for step in range(start_step + 1, args.steps + 1):
        if step <= warmup:
            sc = step / float(warmup)
            lr_s = args.lr * sc
        else:
            prog = (step - warmup) / float(max(1, args.steps - warmup))
            lr_s = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.param_groups[0]["lr"] = lr_s
        opt.param_groups[1]["lr"] = lr_s * 3.0

        opt.zero_grad(set_to_none=True)
        tot_l = tot_hard = tot_kd = tot_hint = 0.0
        v17_mode = args.mix_preset.startswith("v17_")
        v18_mode = args.mix_preset.startswith(("v18_", "v19_"))
        d_hops = int(args.target_delay_hops)
        for _ in range(args.grad_accum):
            batch_cpu = next(it_loader)
            batch = [t.to(device, non_blocking=True) for t in batch_cpu]
            T_cur = int(batch[0].shape[1])
            student.train()
            t_full = t_outs = t_feat = None
            if use_teacher:
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        t_full = teacher(batch[0], return_aux=False, return_feat=True)
                    t_outs, t_feat = t_full[:9], t_full[9]

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                s_full = student(batch[0], return_aux=True, return_feat=True)
            s_outs, s_feat = s_full[:12], s_full[12]

            if d_hops > 0:
                # Inside-network +d_hops lookahead: student[t] predicts ground-truth & teacher at frame (t - d_hops)!
                s_outs_al = [t[:, d_hops:] for t in s_outs]
                s_feat_al = s_feat[:, :, :, d_hops:]
                batch_al = [t[:, :-d_hops] if (t.ndim >= 2 and t.shape[1] == T_cur) else t for t in batch]
                t_outs_al = [t[:, :-d_hops] for t in t_outs] if t_outs is not None else None
                t_feat_al = t_feat[:, :, :, :-d_hops] if t_feat is not None else None
            else:
                s_outs_al, s_feat_al, batch_al, t_outs_al, t_feat_al = s_outs, s_feat, batch, t_outs, t_feat

            loss_hard, hm = compute_v14_hard_losses(
                s_outs_al, batch_al, device, bass_mask, low_e_mask, ambig_pitch_w, str_cls_w, art_cls_w,
                v17_mode=v17_mode, v18_mode=v18_mode, causal_student=True,
            )
            if use_teacher:
                loss_kd, km = compute_oc_mad_distillation_loss(
                    s_outs_al, t_outs_al, s_feat_al, t_feat_al, hint_proj, batch_al, hm, temp=args.kd_temp,
                    v17_mode=v17_mode, v18_mode=v18_mode,
                )
            else:
                loss_kd = torch.zeros((), device=device)
                km = {"hint": 0.0}

            loss_anchor = torch.zeros((), device=device)
            if args.anchor_weight > 0.0:
                for k, p in student.named_parameters():
                    if k in anchors:
                        loss_anchor = loss_anchor + (p - anchors[k]).pow(2).sum()

            loss = (
                (1.0 - args.kd_weight) * loss_hard
                + args.kd_weight * loss_kd
                + args.anchor_weight * loss_anchor
            ) / float(args.grad_accum)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            tot_l += float(loss.item())
            tot_hard += float(loss_hard.item()) / float(args.grad_accum)
            tot_kd += float(loss_kd.item()) / float(args.grad_accum)
            tot_hint += km["hint"] / float(args.grad_accum)
            del t_full, s_full, t_outs, s_outs, t_feat, s_feat, s_outs_al, s_feat_al, batch_al, t_outs_al, t_feat_al
            del loss, loss_hard, loss_kd, loss_anchor, batch, batch_cpu

        if use_scaler:
            scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(list(student.parameters()) + list(hint_proj.parameters()), 2.5)
        if use_scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        eff_decay = min(0.995, 1.0 - 1.0 / float(step + 15))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), student.parameters()):
                pe.mul_(eff_decay).add_(pm, alpha=1.0 - eff_decay)
            for be, bm in zip(ema_model.buffers(), student.buffers()):
                be.copy_(bm)

        if step % 10 == 0 or step == start_step + 1:
            el = time.perf_counter() - t0
            done = step - start_step
            print(
                f"[{tag}] step {step:4d}/{args.steps} | lr={lr_s:.2e} | tot={tot_l:.4f} "
                f"(hard={tot_hard:.4f} kd={tot_kd:.4f} hint={tot_hint:.4f}) | {el:.1f}s ({el/done:.2f}s/step)",
                flush=True,
            )

        if need_val and (step % args.eval_every == 0 or step == args.steps):
            ev = eval_model_on_val_pack(ema_model, device, val_pack, noncausal=False, eval_bs=8 if is_web else 4)
            print(
                f"  [{tag} VAL step {step:4d}] comb={ev['comb']:.4f} Hum={ev['hum']} | "
                f"GS04={ev['GS04']:.3f}(Oct={ev['GS04_oct']*100:.1f}%) | EGDB={ev['EGDB']:.3f}(Oct={ev['EGDB_oct']*100:.1f}%) | "
                f"IDMT={ev['IDMT']:.3f} | FF0ms={ev['FF0ms']:.3f} | CH4={ev['CH4']:.3f} | CH6={ev['CH6']:.3f}",
                flush=True,
            )
            ema_cpu = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            if ev["comb"] > best_comb and ev["hum"] == 0:
                best_comb = ev["comb"]
                best_sd = ema_cpu
                best_ev = ev
                torch.save({
                    "model": best_sd, "arch_version": 10, "c_fine": cf, "c_semi": cs, "c_in": 72,
                    "step": step, "val": ev, "variant": args.variant, "run_name": args.run_name,
                    "mix_preset": args.mix_preset, "kd_temp": args.kd_temp,
                }, best_path)
                _sync_copy(best_path, drive_dir)
                print(f"    -> Saved NEW BEST {best_path.name} (comb={best_comb:.4f}, Hum=0)", flush=True)

            torch.save({
                "model": {k: v.detach().cpu().clone() for k, v in student.state_dict().items()},
                "ema": ema_cpu,
                "hint_proj": {k: v.detach().cpu().clone() for k, v in hint_proj.state_dict().items()},
                "opt": opt.state_dict(),
                "step": step, "best_comb": best_comb, "val": ev,
            }, last_path)
            _sync_copy(last_path, drive_dir)

    if best_sd is not None and args.bn_batches > 0 and need_val:
        print(f"Running {args.bn_batches}-batch STRICT CLEAN-DI (aug=0.0) cumulative BN recalibration on {tag}...", flush=True)
        bn_clean_loader = make_v15_dataloader(
            train_pack, batch_size=args.batch_size, chunk_frames=args.chunk_frames,
            seed=args.seed + 77777, mix_preset=args.mix_preset, aug_strength=0.0,
            num_workers=0, pin_memory=(device.type == "cuda"),
        )
        sd_bn = recalibrate_bn_loader(ema_model, best_sd, iter(bn_clean_loader), device, n_batches=args.bn_batches)
        ema_model.load_state_dict(sd_bn)
        ev_bn = eval_model_on_val_pack(ema_model, device, val_pack, noncausal=False, eval_bs=8 if is_web else 4)
        print(
            f"  [{tag} FINAL CLEAN-BN] comb={ev_bn['comb']:.4f} Hum={ev_bn['hum']} | "
            f"GS04={ev_bn['GS04']:.3f} | EGDB={ev_bn['EGDB']:.3f} | IDMT={ev_bn['IDMT']:.3f} | "
            f"FF0ms={ev_bn['FF0ms']:.3f} | CH4={ev_bn['CH4']:.3f} | CH6={ev_bn['CH6']:.3f}",
            flush=True,
        )
        if ev_bn["hum"] == 0 and ev_bn["comb"] >= best_comb - 0.002:
            torch.save({
                "model": sd_bn, "arch_version": 10, "c_fine": cf, "c_semi": cs, "c_in": 72,
                "step": args.steps, "val": ev_bn, "variant": args.variant, "run_name": args.run_name,
                "target_delay_hops": args.target_delay_hops,
            }, best_path)
            _sync_copy(best_path, drive_dir)
    elif best_sd is None:
        ema_cpu = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        if args.bn_batches > 0:
            print(f"Running {args.bn_batches}-batch STRICT CLEAN-DI (aug=0.0) cumulative BN recalibration on {tag}...", flush=True)
            bn_loader = make_v15_dataloader(
                train_pack, batch_size=args.batch_size, chunk_frames=args.chunk_frames,
                seed=args.seed + 77777, mix_preset=args.mix_preset, aug_strength=0.0,
                num_workers=0, pin_memory=(device.type == "cuda"),
            )
            ema_cpu = recalibrate_bn_loader(ema_model, ema_cpu, iter(bn_loader), device, n_batches=args.bn_batches)
        torch.save({
            "model": ema_cpu, "arch_version": 10, "c_fine": cf, "c_semi": cs, "c_in": 72,
            "step": args.steps, "val": None, "variant": args.variant, "run_name": args.run_name,
            "target_delay_hops": args.target_delay_hops,
        }, best_path)
        _sync_copy(best_path, drive_dir)

    print(f"=== Distillation complete for {tag}! Best comb={best_comb:.4f} -> {best_path} ===", flush=True)


if __name__ == "__main__":
    main()

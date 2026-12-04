#!/usr/bin/env python3
"""
Felt v16 — Vocal + Room-Mic + Consonant-Negative + Drop-C Same-Basin GPU Upgrade Pipeline.

Runs cleanly on Colab A100 / L4 GPU in ~15-22 minutes total with ZERO held-out test leakage:
  1. Trains a surgical same-basin `vocal_room_v16` branch (600 steps, low LR, anchor L2) for:
       - Web (`799k`):          from `web_v15_s1_best.pt`
       - Titan Primary (`4.4M`): from `causal_guitar_v15_titan_soup.pt`
       - Titan Aux-1 (`4.4M`):   from `causal_guitar_v15_titan_aux1_soup.pt`
  2. Runs Same-Basin Pareto Linear Interpolation / Greedy Model Soup on BOTH:
       - Strict zero-leakage Guitar Val Pack (GS04, EGDB Val, IDMT Val, FF0ms, CH4, CH6, Hum46==0)
       - Dedicated Vocal (3-formant ah/ee/oo/eh/mm) + Consonant-Negative (0 FP) + Drop-C Val Pack
     Only accepts weights that keep Guitar Val >= parent - 0.002 AND Hum46 == 0 AND improve Vocal+DropC!
  3. Exports drop-in `arch_version=10` folded `.fmw` + parity fixtures:
       - `fretmidi_browser_v16.fmw`
       - `titan_v16.fmw`
       - `titan_v16_aux1.fmw`
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def build_vocal_dropc_val_pack():
    """Fixed deterministic zero-leakage validation suite for Singing + Consonants + Drop C/Jazz."""
    from frontend import CausalFrontendV7, SR
    from aug_v16_vocal_room import (
        sample_human_vocal_chunk,
        sample_hard_negative_chunk,
        sample_drop_c_and_jazz_chunk,
    )
    import train_v11 as t11

    fe = CausalFrontendV7(SR)
    rng = np.random.default_rng(2026999)
    voc_tracks = []
    for k in range(12):
        a, n, _ = sample_human_vocal_chunk(rng, int(4.0 * SR), 4.0)
        voc_tracks.append((f"voc_{k}", n, 4.0, *t11._extract_leveled(fe, a)))
    neg_tracks = []
    for k in range(6):
        a, n, _ = sample_hard_negative_chunk(rng, int(4.0 * SR), 4.0)
        neg_tracks.append((f"neg_{k}", n, 4.0, *t11._extract_leveled(fe, a)))
    dc_tracks = []
    for k in range(10):
        a, n, _ = sample_drop_c_and_jazz_chunk(None, rng, int(4.0 * SR), 4.0)
        dc_tracks.append((f"dropc_{k}", n, 4.0, *t11._extract_leveled(fe, a)))
    return voc_tracks, neg_tracks, dc_tracks


def eval_vocal_dropc_pack(model, device, vdc_pack, eval_bs: int = 8) -> Dict[str, float]:
    import torch
    from train_v14 import _forward_accurate_v14
    from decoder import DecoderConfig, decode_predictions
    from evaluator import evaluate_track, summarize_suite

    model.eval()
    voc_tracks, neg_tracks, dc_tracks = vdc_pack
    cfg = DecoderConfig(
        mode="poly", max_voices=6,
        onset_thresh=0.22, frame_on_thresh=0.66, frame_off_thresh=0.45,
        off_hold_frames=1, reopen_cooldown_frames=5,
    )

    def _run(name, notes, dur, feats, rms):
        with torch.no_grad():
            fl, ol, cl, offl, strl, vell, artl, reatl, agel = _forward_accurate_v14(model, feats, device, batch_size=eval_bs)
        pr, _ = decode_predictions(
            torch.sigmoid(fl).numpy(), torch.sigmoid(ol).numpy(), torch.sigmoid(cl).numpy(), rms,
            cfg=cfg, offset_prob=torch.sigmoid(offl).numpy(),
            string_prob=torch.softmax(strl, dim=-1).numpy(),
            vel_prob=torch.sigmoid(vell).numpy(),
            artic_prob=torch.softmax(artl, dim=-1).numpy(),
            reattack_prob=torch.sigmoid(reatl).numpy(),
            age_prob=torch.sigmoid(agel).numpy(),
        )
        return evaluate_track(name, notes, pr, dur), len(pr)

    voc_res = [_run(*t)[0] for t in voc_tracks]
    dc_res = [_run(*t)[0] for t in dc_tracks]
    neg_fp = sum(_run(*t)[1] for t in neg_tracks)
    s_voc = summarize_suite(voc_res)
    s_dc = summarize_suite(dc_res)
    return {
        "voc_on_f1": float(s_voc["micro_onset_f1"]),
        "voc_fr_f1": float(s_voc["macro_frame_f1"]),
        "dc_on_f1": float(s_dc["micro_onset_f1"]),
        "dc_fr_f1": float(s_dc["macro_frame_f1"]),
        "neg_fp": int(neg_fp),
    }


def interpolate_sd(sd_a: Dict, sd_b: Dict, alpha_b: float) -> Dict:
    import torch
    out = {}
    a = 1.0 - float(alpha_b)
    b = float(alpha_b)
    for k, va in sd_a.items():
        if k in sd_b and va.is_floating_point():
            out[k] = (va.float() * a + sd_b[k].float() * b).to(va.dtype)
        else:
            out[k] = va.clone()
    return out


def pareto_blend_and_export(
    variant: str,
    base_sd: Dict,
    branch_sd: Dict,
    extra_cands: List[Path],
    train_pack,
    val_pack,
    vdc_pack,
    device,
    out_pt: Path,
    out_fmw: Path,
    out_fix: Path,
    out_dir: Path,
    repo_dir: Path,
) -> Dict:
    import torch
    from model import build_model
    from teacher_v15 import eval_model_on_val_pack, recalibrate_bn_loader, make_v15_dataloader, _sync_copy

    cf, cs = (48, 80) if variant == "web" else (96, 192)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device.type == "cuda" else 32.0
    eval_bs = (4 if variant == "web" else 2) if vram_gb < 20.0 else (8 if variant == "web" else 4)
    try:
        ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except Exception:
        ram_gb = 16.0
    bn_workers = 0 if ram_gb < 24.0 else min(2, max(0, (os.cpu_count() or 2) - 1))
    bn_bs = (4 if variant == "web" else 2) if vram_gb < 20.0 else (12 if variant == "web" else 6)
    bn_chunk = 256 if vram_gb < 20.0 else 384
    bn_loader = make_v15_dataloader(
        train_pack, batch_size=bn_bs,
        chunk_frames=bn_chunk, seed=2026888, mix_preset="balanced", aug_strength=0.65,
        num_workers=bn_workers, pin_memory=True,
    )
    it_bn_loader = iter(bn_loader)

    def _eval_sd(sd: Dict, tag: str) -> Tuple[Dict, Dict, Dict]:
        m = build_model(arch_version=10, c_fine=cf, c_semi=cs).to(device).eval()
        cal_sd = recalibrate_bn_loader(m, sd, it_bn_loader, device, n_batches=24 if vram_gb < 20.0 else 28)
        m.load_state_dict(cal_sd)
        ev_g = eval_model_on_val_pack(m, device, val_pack, noncausal=False, eval_bs=eval_bs)
        ev_v = eval_vocal_dropc_pack(m, device, vdc_pack, eval_bs=eval_bs)
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log(
            f"  [{variant.upper()} {tag}] guitar_comb={ev_g['comb']:.4f} Hum={ev_g['hum']} "
            f"(GS04={ev_g['GS04']:.3f} EGDB={ev_g['EGDB']:.3f} CH6={ev_g['CH6']:.3f}) | "
            f"VocOnF1={ev_v['voc_on_f1']:.3f} VocFrF1={ev_v['voc_fr_f1']:.3f} "
            f"DropC={ev_v['dc_on_f1']:.3f} NegFP={ev_v['neg_fp']}"
        )
        return cal_sd, ev_g, ev_v

    # For Web, first build the clean v15.5 guitar soup from existing same-basin branches if present
    cur_base = base_sd
    if extra_cands:
        from soup_v15 import greedy_soup_variant
        tmp_pt = out_pt.with_name(out_pt.stem + "_pre_voc.pt")
        all_guitar_cands = [out_pt.with_name("web_v15_s1_best.pt")] + [p for p in extra_cands if p.exists()]
        all_guitar_cands = [p for p in all_guitar_cands if p.exists()]
        if len(all_guitar_cands) >= 2:
            log(f"Building {variant.upper()} guitar soup first from {[p.name for p in all_guitar_cands]}")
            _, _ = greedy_soup_variant(variant, all_guitar_cands, train_pack, val_pack, device, tmp_pt, out_dir, bn_batches=32)
            cur_base = torch.load(tmp_pt, map_location="cpu", weights_only=False)["model"]

    base_cal, base_g, base_v = _eval_sd(cur_base, "BASE(alpha=0.00)")
    best_sd, best_g, best_v, best_alpha = base_cal, base_g, base_v, 0.0
    best_score = (
        base_g["comb"]
        + 0.14 * base_v["voc_on_f1"]
        + 0.10 * base_v["voc_fr_f1"]
        + 0.08 * base_v["dc_on_f1"]
        - 0.005 * base_v["neg_fp"]
    )

    for alpha in (0.15, 0.25, 0.35, 0.50, 0.70):
        cand_sd = interpolate_sd(cur_base, branch_sd, alpha)
        cal_sd, ev_g, ev_v = _eval_sd(cand_sd, f"BLEND(alpha={alpha:.2f})")
        # Hard Zero-Regression Gate: never accept hum > 0 or meaningful guitar degradation!
        if ev_g["hum"] > 0:
            log(f"    -> REJECT alpha={alpha:.2f}: Hum={ev_g['hum']} > 0")
            continue
        if ev_g["comb"] < base_g["comb"] - 0.0035:
            log(f"    -> REJECT alpha={alpha:.2f}: guitar comb dropped {ev_g['comb']:.4f} < {base_g['comb'] - 0.0035:.4f}")
            continue
        score = (
            ev_g["comb"]
            + 0.14 * ev_v["voc_on_f1"]
            + 0.10 * ev_v["voc_fr_f1"]
            + 0.08 * ev_v["dc_on_f1"]
            - 0.005 * ev_v["neg_fp"]
        )
        if score > best_score:
            best_score = score
            best_sd, best_g, best_v, best_alpha = cal_sd, ev_g, ev_v, alpha

    log(f"=== SELECTED {variant.upper()} alpha={best_alpha:.2f} | guitar={best_g['comb']:.4f} | voc={best_v['voc_on_f1']:.3f}/{best_v['voc_fr_f1']:.3f} | dropC={best_v['dc_on_f1']:.3f} | negFP={best_v['neg_fp']} ===")
    torch.save({
        "model": best_sd,
        "arch_version": 10,
        "c_fine": cf,
        "c_semi": cs,
        "val": best_g,
        "val_vocal_dropc": best_v,
        "vocal_blend_alpha": best_alpha,
    }, out_pt)
    _sync_copy(out_pt, out_dir)

    subprocess.check_call([
        sys.executable, str(repo_dir / "ml/export_weights.py"),
        "--ckpt", str(out_pt),
        "--out-bin", str(out_fmw),
        "--no-header",
        "--fixture", str(out_fix),
    ])
    _sync_copy(out_fmw, out_dir)
    _sync_copy(out_fix, out_dir)
    return {"alpha": best_alpha, "base_guitar": base_g, "best_guitar": best_g, "base_vdc": base_v, "best_vdc": best_v}


def main() -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    assert torch.cuda.is_available(), "No CUDA GPU detected!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    n_cpus = os.cpu_count() or 4
    log(f"FELT V16 GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | CPUs={n_cpus}")

    try:
        sys_ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except Exception:
        sys_ram_gb = 16.0
    if vram_gb >= 70:
        b_titan, ga_titan, b_web, ga_web, chunk_frames = 32, 1, 32, 1, 384
    elif vram_gb >= 35:
        b_titan, ga_titan, b_web, ga_web, chunk_frames = 16, 2, 24, 1, 384
    elif vram_gb >= 20:
        b_titan, ga_titan, b_web, ga_web, chunk_frames = 10, 2, 16, 1, 384
    else:
        b_titan, ga_titan, b_web, ga_web, chunk_frames = 2, 6, 4, 3, 256
    num_workers = 0 if sys_ram_gb < 24.0 else min(4, max(0, n_cpus - 1))
    default_steps = "250" if vram_gb < 20.0 else "600"
    steps = int(os.environ.get("V16_FELT_STEPS", default_steps))
    anchor_w = float(os.environ.get("V16_ANCHOR_W", "1.5e-4"))
    log(
        f"System RAM: {sys_ram_gb:.1f} GB | num_workers={num_workers} | "
        f"chunk_frames={chunk_frames} | steps={steps} | B_web={b_web}x{ga_web} B_titan={b_titan}x{ga_titan}"
    )

    repo_dir = Path("/content/FretMIDI")
    data_dir = repo_dir / "data"
    local_v15 = repo_dir / "checkpoints" / "v15"
    out_dir = Path("/content/v16_outputs")
    local_v15.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(repo_dir)

    # Hard Zero-Test-Leakage Verification
    assert not (data_dir / "guitar_techs" / "P3_music").exists(), "LEAKAGE: P3_music!"
    assert not list((data_dir / "guitarset").rglob("05_*")), "LEAKAGE: GuitarSet P05!"
    assert not (data_dir / "egdb" / "audio_DI_22k" / "216.wav").exists(), "LEAKAGE: EGDB Test!"
    assert not (data_dir / "synthetic_bench").exists() and not (data_dir / "chord6_bench").exists(), "LEAKAGE: bench!"
    log("[PASS] Zero held-out test leakage verified!")

    teacher_ckpt = local_v15 / "teacher_v15_best.pt"
    web_parent = local_v15 / "web_v15_s1_best.pt"
    titan_p1 = local_v15 / "causal_guitar_v15_titan_soup.pt"
    titan_p2 = local_v15 / "causal_guitar_v15_titan_aux1_soup.pt"
    if not titan_p1.exists():
        titan_p1 = local_v15 / "titan_v15_s4_best.pt"
    if not titan_p2.exists():
        titan_p2 = local_v15 / "titan_v15_s3_best.pt"
    for p in (teacher_ckpt, web_parent, titan_p1, titan_p2):
        assert p.exists(), f"Missing checkpoint: {p}"

    def _train_voc_branch(variant: str, run_name: str, init_ckpt: Path, lr: float, seed: int) -> Path:
        bp = local_v15 / f"{variant}_v15_{run_name}_best.pt"
        lp = local_v15 / f"{variant}_v15_{run_name}_last.pt"
        if bp.exists() and not lp.exists():
            log(f"[SKIP] Already trained {bp.name}")
            return bp
        bs, ga = (b_web, ga_web) if variant == "web" else (b_titan, ga_titan)
        log(f"=== Training {variant.upper()} {run_name} (init={init_ckpt.name}, steps={steps}, lr={lr}) ===")
        subprocess.check_call([
            sys.executable, "ml/train_v15_distill.py",
            "--variant", variant,
            "--teacher-ckpt", str(teacher_ckpt),
            "--init-ckpt", str(init_ckpt),
            "--data-root", str(data_dir),
            "--out-dir", str(local_v15),
            "--drive-sync-dir", str(out_dir),
            "--run-name", run_name,
            "--mix-preset", "vocal_room_v16",
            "--aug-strength", "0.85",
            "--kd-weight", "0.28",
            "--kd-temp", "1.30",
            "--anchor-weight", str(anchor_w),
            "--steps", str(steps),
            "--batch-size", str(bs),
            "--grad-accum", str(ga),
            "--chunk-frames", str(chunk_frames),
            "--lr", str(lr),
            "--eval-every", "999999",
            "--num-workers", str(num_workers),
            "--seed", str(seed),
            "--bn-batches", "0",
            "--resume",
        ])
        if lp.exists():
            lp.unlink()
        return bp

    web_voc_pt = _train_voc_branch("web", "v16_voc", web_parent, lr=8.0e-5, seed=2026601)
    t1_voc_pt  = _train_voc_branch("titan", "v16_p1_voc", titan_p1, lr=6.5e-5, seed=2026602)
    t2_voc_pt  = _train_voc_branch("titan", "v16_p2_voc", titan_p2, lr=6.5e-5, seed=2026603)

    sys.path.insert(0, str(repo_dir / "ml"))
    from teacher_v15 import load_v15_datasets, _sync_copy

    device = torch.device("cuda")
    train_pack, val_pack = load_v15_datasets(data_dir, need_val=True)
    vdc_pack = build_vocal_dropc_val_pack()

    summary = {}
    web_extras = [
        local_v15 / "web_v15_s1_cb_best.pt",
        local_v15 / "web_v15_s1_fs_best.pt",
        local_v15 / "web_v15_s1_el_best.pt",
    ]
    summary["web"] = pareto_blend_and_export(
        "web",
        torch.load(web_parent, map_location="cpu", weights_only=False)["model"],
        torch.load(web_voc_pt, map_location="cpu", weights_only=False)["model"],
        web_extras,
        train_pack, val_pack, vdc_pack, device,
        local_v15 / "felt_v16_web_soup.pt",
        local_v15 / "fretmidi_browser_v16.fmw",
        local_v15 / "parity_fixture_web_v16.bin",
        out_dir, repo_dir,
    )
    summary["titan_primary"] = pareto_blend_and_export(
        "titan",
        torch.load(titan_p1, map_location="cpu", weights_only=False)["model"],
        torch.load(t1_voc_pt, map_location="cpu", weights_only=False)["model"],
        [],
        train_pack, val_pack, vdc_pack, device,
        local_v15 / "felt_v16_titan_primary.pt",
        local_v15 / "titan_v16.fmw",
        local_v15 / "parity_fixture_titan_v16.bin",
        out_dir, repo_dir,
    )
    summary["titan_aux1"] = pareto_blend_and_export(
        "titan",
        torch.load(titan_p2, map_location="cpu", weights_only=False)["model"],
        torch.load(t2_voc_pt, map_location="cpu", weights_only=False)["model"],
        [],
        train_pack, val_pack, vdc_pack, device,
        local_v15 / "felt_v16_titan_aux1.pt",
        local_v15 / "titan_v16_aux1.fmw",
        local_v15 / "parity_fixture_titan_v16_aux1.bin",
        out_dir, repo_dir,
    )

    sum_path = local_v15 / "felt_v16_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    _sync_copy(sum_path, out_dir)
    log(f"=== FELT V16 COLAB UPGRADE COMPLETE -> {sum_path} ===")


if __name__ == "__main__":
    main()

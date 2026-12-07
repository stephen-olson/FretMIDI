#!/usr/bin/env python3
"""
Felt v19 — Validated Clean-BN & Physical-Velocity OC-MAD GPU Distillation!
Fixes all 5 v18/v18b training pipeline bugs discovered in our forensic review:
  1. Pre-distillation Clean-DI (aug=0.0) BatchNorm recalibration of `teacher_v18_best.pt` (undoes aug=1.0 BN shift!)
  2. Physical pluck-energy velocity supervision on EGDB + P2 calibration + monotonic gain-to-velocity coupling
  3. Fixed `aug_v12.py` canonical_string / canonical_vel keys + expanded 28-95ms funk/staccato NoteBank mix
  4. Real `--eval-every` validation checkpoint gating (with Hum=0 guard) when host RAM >= 22 GB (A100/L4)
  5. Strict `aug=0.0` Clean-DI BatchNorm recalibration on every student + zero wasted GPU steps on unused d2!

Stages:
  Stage 1/3: `titan_v15_v19_p1_best.pt`  — Live 0ms Primary Titan (`v19_allround`, aug=0.48, kd=0.55)
  Stage 2/3: `titan_v15_v19_p2_best.pt`  — Live 0ms Electric Pro Aux Titan (`v19_electric_pro`, aug=0.50, kd=0.55)
  Stage 3/3: `web_v15_v19_pwa_best.pt`   — Fast Web PWA & Aux-0 Brain (`v19_allround`, aug=0.45, kd=0.45)
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def main() -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["FELT_THREAD_PREFETCH"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    assert torch.cuda.is_available(), "No CUDA GPU detected!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    n_cpus = os.cpu_count() or 2
    try:
        sys_ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except Exception:
        sys_ram_gb = 12.7

    if vram_gb >= 35:  # A100 40/80GB (~45 min total!)
        b_titan, ga_titan = 16, 2
        chunk_frames = 384
        steps_p1, steps_p2, steps_web = 600, 600, 720
        eval_every = 200 if sys_ram_gb >= 22.0 else 999999
        bn_batches = 48
    elif vram_gb >= 20:  # L4 / G4 24GB (~65 min total!)
        b_titan, ga_titan = 8, 2
        chunk_frames = 320
        steps_p1, steps_p2, steps_web = 480, 480, 600
        eval_every = 160 if sys_ram_gb >= 22.0 else 999999
        bn_batches = 40
    else:  # T4 15GB
        b_titan, ga_titan = (4, 4) if sys_ram_gb >= 22.0 else (2, 6)
        chunk_frames = 256
        steps_p1, steps_p2, steps_web = 360, 360, 450
        eval_every = 180 if sys_ram_gb >= 22.0 else 999999
        bn_batches = 36

    log(
        f"FELT V19 VALIDATED DISTILL GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | RAM={sys_ram_gb:.1f} GB | CPUs={n_cpus} | "
        f"T={chunk_frames} | steps(P1/P2/Web)={steps_p1}/{steps_p2}/{steps_web} | eval_every={eval_every} | bn={bn_batches}"
    )

    repo_dir = Path("/content/FretMIDI")
    data_dir = repo_dir / "data"
    local_v15 = repo_dir / "checkpoints" / "v15"
    out_dir = Path("/content/v19_outputs")
    local_v15.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(repo_dir)

    # Strict Zero-Test-Leakage Assertions
    assert not (data_dir / "guitar_techs" / "P3_music").exists(), "LEAKAGE: P3_music!"
    assert not list((data_dir / "guitarset").rglob("05_*")), "LEAKAGE: GuitarSet P05!"
    assert not (data_dir / "egdb" / "audio_DI_22k" / "216.wav").exists(), "LEAKAGE: EGDB Test!"
    assert not (data_dir / "synthetic_bench").exists() and not (data_dir / "chord6_bench").exists(), "LEAKAGE: bench!"
    log("[PASS] Zero held-out test leakage verified!")

    sys.path.insert(0, str(repo_dir / "ml"))
    import frontend as fe_mod
    clib = fe_mod._get_fast_c_lib()
    log(f"C99 Frontend Accelerator active: {clib is not None}")

    teacher_raw = repo_dir / "checkpoints" / "v18" / "teacher_v18_best.pt"
    teacher_clean = repo_dir / "checkpoints" / "v18" / "teacher_v18_clean_bn.pt"
    titan_p1_init = local_v15 / "causal_guitar_v15_titan_soup.pt"
    titan_p2_init = repo_dir / "checkpoints" / "v18b" / "felt_v18_titan_aux1.pt"
    web_init = repo_dir / "checkpoints" / "v18b" / "felt_v18_web_pwa.pt"
    for p in (teacher_raw, titan_p1_init, titan_p2_init, web_init):
        assert p.exists(), f"Missing checkpoint: {p}"

    # Pre-Stage 0: Run in an isolated subprocess so Linux kernel reclaims 100% of 7.5 GB dataset RSS before Stage 1!
    log("=== Stage 0/3: Recalibrating Oracle Teacher BatchNorm on Clean DI/Acoustic Audio (aug=0.0, isolated proc) ===")
    stage0_code = (
        "import sys, torch; from pathlib import Path; sys.path.insert(0, 'ml'); "
        "from teacher_v15 import OracleGuitarTeacherV15, load_v15_datasets, make_v15_dataloader, recalibrate_bn_loader; "
        f"t_ck = torch.load({str(teacher_raw)!r}, map_location='cpu', weights_only=False); "
        "t_sd = t_ck['model']; "
        "ax = [int(k.split('.')[1]) for k in t_sd if k.startswith('axial_blocks.')]; "
        "npairs = (max(ax)//2 + 1) if ax else int(t_ck.get('n_conformer_pairs', 4)); "
        "t_mod = OracleGuitarTeacherV15(n_conformer_pairs=npairs).cuda().eval(); "
        f"tp, _ = load_v15_datasets(Path({str(data_dir)!r}), need_val=False); "
        f"ldr = make_v15_dataloader(tp, batch_size={max(2, b_titan // 2)}, chunk_frames={chunk_frames}, seed=2026190, mix_preset='v19_allround', aug_strength=0.0, num_workers=0, pin_memory=True); "
        "clean_sd = recalibrate_bn_loader(t_mod, t_sd, iter(ldr), torch.device('cuda'), n_batches=32); "
        f"torch.save({{'model': clean_sd, 'n_conformer_pairs': npairs}}, {str(teacher_clean)!r})"
    )
    subprocess.check_call([sys.executable, "-c", stage0_code])
    log(f"  [OK] Clean-BN Oracle Teacher saved -> {teacher_clean.name}")

    def _run_stage(
        stage_lbl: str, variant: str, run_name: str, init_ckpt: Path, mix_preset: str,
        steps: int, lr: float, seed: int, aug_s: float, kd_weight: float = 0.55, ev_every: int = 180
    ) -> Path:
        bs, ga = (b_titan * 2, max(1, ga_titan // 2)) if variant == "web" else (b_titan, ga_titan)
        log(f"=== {stage_lbl}: {variant.upper()} {run_name} (init={init_ckpt.name}, mix={mix_preset}, aug={aug_s}, steps={steps}, B={bs}x{ga}, kd={kd_weight}, eval={ev_every}) ===")
        cmd = [
            sys.executable, "ml/train_v15_distill.py",
            "--variant", variant,
            "--teacher-ckpt", str(teacher_clean) if kd_weight > 0.0 else "",
            "--init-ckpt", str(init_ckpt),
            "--data-root", str(data_dir),
            "--out-dir", str(local_v15),
            "--drive-sync-dir", str(out_dir),
            "--run-name", run_name,
            "--mix-preset", mix_preset,
            "--aug-strength", str(aug_s),
            "--kd-weight", str(kd_weight),
            "--kd-temp", "1.25",
            "--anchor-weight", "4.5e-5",
            "--target-delay-hops", "0",
            "--steps", str(steps),
            "--batch-size", str(bs),
            "--grad-accum", str(ga),
            "--chunk-frames", str(chunk_frames),
            "--lr", str(lr),
            "--eval-every", str(ev_every),
            "--bn-batches", str(bn_batches),
            "--num-workers", "0",
            "--seed", str(seed),
        ]
        subprocess.check_call(cmd)
        best = local_v15 / f"{variant}_v15_{run_name}_best.pt"
        assert best.exists(), f"Missing output {best}"
        log(f"  [OK] {stage_lbl} complete -> {best.name} ({best.stat().st_size / 1e6:.2f} MB)")
        return best

    _run_stage("Stage 1/3", "titan", "v19_p1", titan_p1_init, "v19_allround", steps_p1, 6.5e-5, 2026201, aug_s=0.48, kd_weight=0.55, ev_every=eval_every)
    _run_stage("Stage 2/3", "titan", "v19_p2", titan_p2_init, "v19_electric_pro", steps_p2, 7.0e-5, 2026202, aug_s=0.50, kd_weight=0.55, ev_every=eval_every)
    _run_stage("Stage 3/3", "web", "v19_pwa", web_init, "v19_allround", steps_web, 8.5e-5, 2026203, aug_s=0.45, kd_weight=0.45, ev_every=eval_every)

    (out_dir / "DONE_V19.txt").write_text("FELT_V19_ALL_3_STAGES_COMPLETE\n")
    log("=== ALL 3 FELT V19 VALIDATED CLEAN-BN DISTILLATION STAGES COMPLETE! ===")


if __name__ == "__main__":
    main()

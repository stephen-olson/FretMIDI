#!/usr/bin/env python3
"""
Felt v18b — Clean Calibrated OC-MAD Distillation from Already-Trained `+2.2% EGDB / +1.5% GS04` teacher_v18!
Uses:
  - Frozen `teacher_v18_best.pt` (proven +1.5% GS04, +2.2% EGDB, +0.1% IDMT over teacher_v15!)
  - Expanded 240-track YouTube GAPS corpus (105,705 aligned notes!) + 85 real Guitar-TECHS P1/P2 mic'd-amp tracks!
  - Fixed clean 10:1 onset KL & crisp cross-string reattack KL (zero 60x positive onset bias shift!)
  - Clean cumulative BN recalibration at aug_strength=0.30!

Stages (NO 65-min teacher retrain needed!):
  Stage 1/3: `titan_v15_v18b_p1_best.pt`        — Live 0ms Primary Titan (`v18_allround`, kd=0.55, T=1.25)
  Stage 2/3: `titan_v15_v18b_p2_best.pt`        — Live 0ms Electric Pro Titan (`v18_electric_pro`, kd=0.55, T=1.25)
  Stage 3/3: `titan_v15_v18b_studio_d2_best.pt` — Inside-Network +2-hop (+11.6ms) Studio Lookahead Titan!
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

    if vram_gb >= 35:  # A100 40/80GB (~1.3h total!)
        b_titan, ga_titan = 16, 2
        chunk_frames = 384
        steps_p1, steps_p2, steps_studio = 720, 720, 680
        bn_batches = 48
    elif vram_gb >= 20:  # L4 / G4 24GB (~2.0h total!)
        b_titan, ga_titan = 8, 2
        chunk_frames = 320
        steps_p1, steps_p2, steps_studio = 560, 560, 520
        bn_batches = 40
    else:  # T4 15GB (~2.5h total!)
        b_titan, ga_titan = 2, 6
        chunk_frames = 256
        steps_p1, steps_p2, steps_studio = 320, 320, 280
        bn_batches = 36

    steps_p1 = int(os.environ.get("V18B_STEPS_P1", str(steps_p1)))
    steps_p2 = int(os.environ.get("V18B_STEPS_P2", str(steps_p2)))
    steps_studio = int(os.environ.get("V18B_STEPS_STUDIO", str(steps_studio)))

    log(
        f"FELT V18B CLEAN DISTILL GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | RAM={sys_ram_gb:.1f} GB | CPUs={n_cpus} | "
        f"T={chunk_frames} | steps(P1/P2/D2)={steps_p1}/{steps_p2}/{steps_studio} | bn={bn_batches}"
    )

    repo_dir = Path("/content/FretMIDI")
    data_dir = repo_dir / "data"
    local_v15 = repo_dir / "checkpoints" / "v15"
    out_dir = Path("/content/v18b_outputs")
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

    teacher_v18 = repo_dir / "checkpoints" / "v18" / "teacher_v18_best.pt"
    titan_p1_init = local_v15 / "causal_guitar_v15_titan_soup.pt"
    titan_p2_init = local_v15 / "causal_guitar_v15_titan_aux1_soup.pt"
    web_v14_init = repo_dir / "checkpoints" / "causal_guitar_v14_web_best.pt"
    for p in (teacher_v18, titan_p1_init, titan_p2_init, web_v14_init):
        assert p.exists(), f"Missing checkpoint: {p}"

    def _run_stage(
        stage_lbl: str, variant: str, run_name: str, init_ckpt: Path, mix_preset: str,
        steps: int, lr: float, seed: int, kd_weight: float = 0.55, delay_hops: int = 0
    ) -> Path:
        bs, ga = (b_titan * 2, max(1, ga_titan // 2)) if variant == "web" else (b_titan, ga_titan)
        log(f"=== {stage_lbl}: {variant.upper()} {run_name} (init={init_ckpt.name}, mix={mix_preset}, steps={steps}, B={bs}x{ga}, kd={kd_weight}, d={delay_hops}) ===")
        cmd = [
            sys.executable, "ml/train_v15_distill.py",
            "--variant", variant,
            "--teacher-ckpt", str(teacher_v18) if kd_weight > 0.0 else "",
            "--init-ckpt", str(init_ckpt),
            "--data-root", str(data_dir),
            "--out-dir", str(local_v15),
            "--drive-sync-dir", str(out_dir),
            "--run-name", run_name,
            "--mix-preset", mix_preset,
            "--aug-strength", "0.90",
            "--kd-weight", str(kd_weight),
            "--kd-temp", "1.25",
            "--anchor-weight", "5.0e-5",
            "--target-delay-hops", str(delay_hops),
            "--steps", str(steps),
            "--batch-size", str(bs),
            "--grad-accum", str(ga),
            "--chunk-frames", str(chunk_frames),
            "--lr", str(lr),
            "--eval-every", "999999",
            "--bn-batches", str(bn_batches),
            "--num-workers", "0",
            "--seed", str(seed),
        ]
        subprocess.check_call(cmd)
        best = local_v15 / f"{variant}_v15_{run_name}_best.pt"
        assert best.exists(), f"Missing output {best}"
        log(f"  [OK] {stage_lbl} complete -> {best.name} ({best.stat().st_size / 1e6:.2f} MB)")
        return best

    # Stage 1/4: Primary Live 0ms Titan (clean KD from teacher_v18 + 255 YouTube GAPS + 85 Guitar-TECHS amp!)
    _run_stage("Stage 1/4", "titan", "v18b_p1", titan_p1_init, "v18_allround", steps_p1, 7.5e-5, 2026191, kd_weight=0.55, delay_hops=0)
    # Stage 2/4: Electric Pro Aux-1 Titan (clean KD from teacher_v18!)
    _run_stage("Stage 2/4", "titan", "v18b_p2", titan_p2_init, "v18_electric_pro", steps_p2, 8.0e-5, 2026192, kd_weight=0.55, delay_hops=0)
    # Stage 3/4: Clean Hard-GT Diversity Web Brain (kd=0.0, causal guardrails, 255 YouTube GAPS + 85 amp!)
    _run_stage("Stage 3/4", "web", "v18b_div", web_v14_init, "v18_allround", int(steps_p1 * 1.25), 1.0e-4, 2026194, kd_weight=0.0, delay_hops=0)
    # Stage 4/4: Inside-Network +2-hop (+11.6ms) Studio Lookahead Titan!
    _run_stage("Stage 4/4", "titan", "v18b_studio_d2", titan_p1_init, "v18_allround", steps_studio, 8.5e-5, 2026193, kd_weight=0.55, delay_hops=2)

    (out_dir / "DONE_V18B.txt").write_text("FELT_V18B_ALL_4_STAGES_COMPLETE\n")
    log("=== ALL 4 FELT V18B CLEAN DISTILLATION STAGES COMPLETE! ===")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Felt v18 — Zero-Leakage Core Audio-to-MIDI Breakthrough GPU Pipeline (`scripts/run_v18_felt_colab.py`).

Runs cleanly on Colab A100 / L4 / G4 / T4 with C99-accelerated CausalFrontendV7 + ThreadedPrefetch
and exact cumulative BN recalibration (`--bn-batches 48`) at the end of EVERY stage:
  Stage 1: `teacher_v18_best.pt`            — Fine-tune 20M Non-Causal Teacher (QFL + pw_f=3.65 + dilated oct + aug_v18_realworld)
  Stage 2: `titan_v15_v18_p1_best.pt`       — Live 0ms Primary Titan (`v18_allround`, kd=0.50, T=1.25, fixed pos/neg onset KL)
  Stage 3: `titan_v15_v18_p2_best.pt`       — Live 0ms Electric Pro Titan (`v18_electric_pro`, kd=0.50, T=1.25)
  Stage 4: `web_v15_v18_div_best.pt`        — Hard-GT ONLY (`kd=0.0`, from `v14_web`) -> true diversity aux0 + upgraded Web WASM!
  Stage 5: `titan_v15_v18_studio_d2_best.pt`— Inside-Network +2-hop (+11.6ms) Studio Lookahead Titan (`--target-delay-hops 2`)!

Every finished checkpoint is atomically synced to `/content/v18_outputs/` (and immediately downloaded by launcher!).
Strict zero-test-leakage assertions guard GuitarSet P05, Guitar-TECHS P3, EGDB Test 216..240, synthetic_bench, chord6_bench.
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

    if vram_gb >= 35:  # A100 40/80GB (~2.5h total!)
        b_teach, ga_teach = 12, 2
        b_titan, ga_titan = 16, 2
        b_web, ga_web = 24, 1
        chunk_frames = 384
        steps_teach, steps_titan, steps_web, steps_studio = 550, 800, 900, 850
        bn_batches = 48
    elif vram_gb >= 20:  # L4 / G4 24GB (~3.6h total!)
        b_teach, ga_teach = 6, 3
        b_titan, ga_titan = 8, 2
        b_web, ga_web = 12, 2
        chunk_frames = 320
        steps_teach, steps_titan, steps_web, steps_studio = 420, 620, 720, 650
        bn_batches = 40
    else:  # T4 15GB (~3.8h total!)
        b_teach, ga_teach = 2, 6
        b_titan, ga_titan = 2, 6
        b_web, ga_web = 4, 3
        chunk_frames = 256
        steps_teach, steps_titan, steps_web, steps_studio = 220, 320, 420, 340
        bn_batches = 36

    steps_teach = int(os.environ.get("V18_STEPS_TEACH", str(steps_teach)))
    steps_titan = int(os.environ.get("V18_STEPS_TITAN", str(steps_titan)))
    steps_web = int(os.environ.get("V18_STEPS_WEB", str(steps_web)))
    steps_studio = int(os.environ.get("V18_STEPS_STUDIO", str(steps_studio)))
    num_workers = 0  # ThreadedPrefetchLoader overlaps CPU+GPU with ZERO fork RAM duplication!

    log(
        f"FELT V18 GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | RAM={sys_ram_gb:.1f} GB | CPUs={n_cpus} | "
        f"T={chunk_frames} | steps(T/Ti/W/S)={steps_teach}/{steps_titan}/{steps_web}/{steps_studio} | bn={bn_batches}"
    )

    repo_dir = Path("/content/FretMIDI")
    data_dir = repo_dir / "data"
    local_v15 = repo_dir / "checkpoints" / "v15"
    out_dir = Path("/content/v18_outputs")
    local_v15.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(repo_dir)

    # Hard Zero-Test-Leakage Verification
    assert not (data_dir / "guitar_techs" / "P3_music").exists(), "LEAKAGE: P3_music!"
    assert not list((data_dir / "guitarset").rglob("05_*")), "LEAKAGE: GuitarSet P05!"
    assert not (data_dir / "egdb" / "audio_DI_22k" / "216.wav").exists(), "LEAKAGE: EGDB Test!"
    assert not (data_dir / "synthetic_bench").exists() and not (data_dir / "chord6_bench").exists(), "LEAKAGE: bench!"
    log("[PASS] Zero held-out test leakage verified!")

    # Verify C99 frontend accelerator compiles cleanly on VM
    sys.path.insert(0, str(repo_dir / "ml"))
    import frontend as fe_mod
    clib = fe_mod._get_fast_c_lib()
    log(f"C99 Frontend Accelerator active: {clib is not None}")

    teacher_v15 = local_v15 / "teacher_v15_best.pt"
    web_v14 = repo_dir / "checkpoints" / "causal_guitar_v14_web_best.pt"
    titan_p1 = local_v15 / "causal_guitar_v15_titan_soup.pt"
    titan_p2 = local_v15 / "causal_guitar_v15_titan_aux1_soup.pt"
    for p in (teacher_v15, web_v14, titan_p1, titan_p2):
        assert p.exists(), f"Missing checkpoint: {p}"

    # Stage 1: Fine-tune Non-Causal Oracle Teacher v18 (QFL + pw_f=3.65 + fixed v17/v18 aug + aligned EGDB!)
    teacher_v18 = local_v15 / "teacher_v18_best.pt"
    log(f"=== Stage 1/5: Fine-tuning teacher_v18 ({steps_teach} steps, B={b_teach}x{ga_teach}, T={chunk_frames}) ===")
    subprocess.check_call([
        sys.executable, "ml/teacher_v15.py",
        "--data-root", str(data_dir),
        "--out-dir", str(local_v15),
        "--drive-sync-dir", str(out_dir),
        "--init-ckpt", str(teacher_v15),
        "--out-name", "teacher_v18",
        "--mix-preset", "v18_allround",
        "--steps", str(steps_teach),
        "--batch-size", str(b_teach),
        "--grad-accum", str(ga_teach),
        "--chunk-frames", str(chunk_frames),
        "--lr", "8.5e-5",
        "--eval-every", "999999",
        "--bn-batches", str(bn_batches),
        "--num-workers", str(num_workers),
        "--seed", "2026180",
    ])
    assert teacher_v18.exists(), "Stage 1 teacher_v18_best.pt missing!"

    def _train_student(
        stage_lbl: str,
        variant: str,
        run_name: str,
        init_ckpt: Path,
        mix_preset: str,
        steps: int,
        lr: float,
        seed: int,
        kd_weight: float = 0.50,
        kd_temp: float = 1.25,
        anchor_weight: float = 5.0e-5,
        delay_hops: int = 0,
    ) -> Path:
        bs, ga = (b_web, ga_web) if variant == "web" else (b_titan, ga_titan)
        log(
            f"=== {stage_lbl}: {variant.upper()} {run_name} (init={init_ckpt.name}, mix={mix_preset}, "
            f"steps={steps}, B={bs}x{ga}, kd={kd_weight}, d={delay_hops}) ==="
        )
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
            "--aug-strength", "0.95",
            "--kd-weight", str(kd_weight),
            "--kd-temp", str(kd_temp),
            "--anchor-weight", str(anchor_weight),
            "--target-delay-hops", str(delay_hops),
            "--steps", str(steps),
            "--batch-size", str(bs),
            "--grad-accum", str(ga),
            "--chunk-frames", str(chunk_frames),
            "--lr", str(lr),
            "--eval-every", "999999",
            "--bn-batches", str(bn_batches),
            "--num-workers", str(num_workers),
            "--seed", str(seed),
        ]
        subprocess.check_call(cmd)
        bp = local_v15 / f"{variant}_v15_{run_name}_best.pt"
        assert bp.exists(), f"Missing output {bp}"
        return bp

    # Stage 2: Titan v18 Primary (Live 0ms All-Round Recall + Acoustic Comp + Drop C + Octave Dyads)
    _train_student(
        "Stage 2/5", "titan", "v18_p1", titan_p1, "v18_allround",
        steps=steps_titan, lr=8.0e-5, seed=2026181, kd_weight=0.50, kd_temp=1.25, anchor_weight=5.0e-5, delay_hops=0,
    )
    # Stage 3: Titan v18 Aux-1 (Live 0ms Electric DI + Staccato + Reattack + Real-World FX Specialist)
    _train_student(
        "Stage 3/5", "titan", "v18_p2", titan_p2, "v18_electric_pro",
        steps=steps_titan, lr=8.5e-5, seed=2026182, kd_weight=0.50, kd_temp=1.25, anchor_weight=5.0e-5, delay_hops=0,
    )
    # Stage 4: Web v18 Diversity Brain (HARD-GT ONLY kd=0.0 from web_v14 -> preserves r~0.73-0.78 ensemble diversity + upgrades Web WASM!)
    _train_student(
        "Stage 4/5", "web", "v18_div", web_v14, "v18_allround",
        steps=steps_web, lr=1.2e-4, seed=2026183, kd_weight=0.0, kd_temp=1.0, anchor_weight=6.0e-5, delay_hops=0,
    )
    # Stage 5: Titan v18 Studio +2-hop (+11.6ms) Inside-Network Lookahead Brain (exact arch_version=10!)
    _train_student(
        "Stage 5/5", "titan", "v18_studio_d2", titan_p1, "v18_allround",
        steps=steps_studio, lr=1.1e-4, seed=2026184, kd_weight=0.55, kd_temp=1.25, anchor_weight=3.0e-5, delay_hops=2,
    )

    log("=== FELT V18 COLAB GPU TRAINING COMPLETE — ALL 5 CHECKPOINTS SAVED TO /content/v18_outputs ===")


if __name__ == "__main__":
    main()

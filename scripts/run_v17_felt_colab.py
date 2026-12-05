#!/usr/bin/env python3
"""
Felt v17 — Overnight Zero-Leakage Recall + Electric DI + Comping + Octave-Dyad + Drop-C GPU Pipeline.

Runs cleanly on Colab A100 / L4 / G4 / T4 with C99-accelerated CausalFrontendV7 + ThreadedPrefetch:
  Stage 1: Fine-tune Non-Causal Oracle Teacher `teacher_v17_best.pt` (from `teacher_v15_best.pt`, `v17_allround`)
  Stage 2: Distill `web_v15_v17_all_best.pt`   (from `web_v15_s1_best.pt`,   `v17_allround`,      teacher_v17)
  Stage 3: Distill `titan_v15_v17_p1_best.pt`  (from `causal_guitar_v15_titan_soup.pt`, `v17_allround`, teacher_v17)
  Stage 4: Distill `titan_v15_v17_p2_best.pt`  (from `causal_guitar_v15_titan_aux1_soup.pt`, `v17_electric_comp`, teacher_v17)

Every finished checkpoint is immediately synced to `/content/v17_outputs/` so zero GPU work is ever lost.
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

    if vram_gb >= 35:  # A100 40/80GB
        b_teach, ga_teach = 12, 2
        b_titan, ga_titan = 16, 2
        b_web, ga_web = 24, 1
        chunk_frames = 384
        steps_teach, steps_web, steps_titan = 500, 900, 750
    elif vram_gb >= 20:  # L4 / G4 24GB
        b_teach, ga_teach = 6, 3
        b_titan, ga_titan = 8, 2
        b_web, ga_web = 12, 2
        chunk_frames = 320
        steps_teach, steps_web, steps_titan = 400, 700, 600
    else:  # T4 15GB
        b_teach, ga_teach = 2, 6
        b_titan, ga_titan = 2, 6
        b_web, ga_web = 4, 3
        chunk_frames = 256
        steps_teach, steps_web, steps_titan = 220, 400, 350

    steps_teach = int(os.environ.get("V17_STEPS_TEACH", str(steps_teach)))
    steps_web = int(os.environ.get("V17_STEPS_WEB", str(steps_web)))
    steps_titan = int(os.environ.get("V17_STEPS_TITAN", str(steps_titan)))
    num_workers = 0  # ThreadedPrefetchLoader overlaps CPU+GPU with ZERO fork RAM duplication!

    log(
        f"FELT V17 GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | RAM={sys_ram_gb:.1f} GB | CPUs={n_cpus} | "
        f"T={chunk_frames} | steps(T/W/Ti)={steps_teach}/{steps_web}/{steps_titan}"
    )

    repo_dir = Path("/content/FretMIDI")
    data_dir = repo_dir / "data"
    local_v15 = repo_dir / "checkpoints" / "v15"
    out_dir = Path("/content/v17_outputs")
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
    web_parent = local_v15 / "web_v15_s1_best.pt"
    titan_p1 = local_v15 / "causal_guitar_v15_titan_soup.pt"
    titan_p2 = local_v15 / "causal_guitar_v15_titan_aux1_soup.pt"
    for p in (teacher_v15, web_parent, titan_p1, titan_p2):
        assert p.exists(), f"Missing checkpoint: {p}"

    # Stage 1: Fine-tune Non-Causal Oracle Teacher v17 (Drop C + Staccato + Octave Dyads + Comping!)
    teacher_v17 = local_v15 / "teacher_v17_best.pt"
    log(f"=== Stage 1: Fine-tuning teacher_v17 ({steps_teach} steps, B={b_teach}x{ga_teach}, T={chunk_frames}) ===")
    subprocess.check_call([
        sys.executable, "ml/teacher_v15.py",
        "--data-root", str(data_dir),
        "--out-dir", str(local_v15),
        "--drive-sync-dir", str(out_dir),
        "--init-ckpt", str(teacher_v15),
        "--out-name", "teacher_v17",
        "--mix-preset", "v17_allround",
        "--steps", str(steps_teach),
        "--batch-size", str(b_teach),
        "--grad-accum", str(ga_teach),
        "--chunk-frames", str(chunk_frames),
        "--lr", "9.0e-5",
        "--eval-every", "999999",
        "--bn-batches", "0",
        "--num-workers", str(num_workers),
        "--seed", "2026170",
    ])
    assert teacher_v17.exists(), "Stage 1 teacher_v17_best.pt missing!"

    def _distill(variant: str, run_name: str, init_ckpt: Path, mix_preset: str, steps: int, lr: float, seed: int) -> Path:
        bs, ga = (b_web, ga_web) if variant == "web" else (b_titan, ga_titan)
        log(f"=== Distilling {variant.upper()} {run_name} (init={init_ckpt.name}, mix={mix_preset}, steps={steps}, B={bs}x{ga}) ===")
        subprocess.check_call([
            sys.executable, "ml/train_v15_distill.py",
            "--variant", variant,
            "--teacher-ckpt", str(teacher_v17),
            "--init-ckpt", str(init_ckpt),
            "--data-root", str(data_dir),
            "--out-dir", str(local_v15),
            "--drive-sync-dir", str(out_dir),
            "--run-name", run_name,
            "--mix-preset", mix_preset,
            "--aug-strength", "0.90",
            "--kd-weight", "0.35",
            "--kd-temp", "1.35",
            "--anchor-weight", "1.0e-4",
            "--steps", str(steps),
            "--batch-size", str(bs),
            "--grad-accum", str(ga),
            "--chunk-frames", str(chunk_frames),
            "--lr", str(lr),
            "--eval-every", "999999",
            "--bn-batches", "0",
            "--num-workers", str(num_workers),
            "--seed", str(seed),
        ])
        bp = local_v15 / f"{variant}_v15_{run_name}_best.pt"
        assert bp.exists(), f"Missing output {bp}"
        return bp

    # Stage 2: Web v17 (simultaneously upgrades Web WASM AND Desktop aux0!)
    _distill("web", "v17_all", web_parent, "v17_allround", steps_web, lr=1.1e-4, seed=2026171)
    # Stage 3: Titan v17 Primary (Recall + Acoustic Comping + Staccato + Drop C + Octave Dyads!)
    _distill("titan", "v17_p1", titan_p1, "v17_allround", steps_titan, lr=7.5e-5, seed=2026172)
    # Stage 4: Titan v17 Aux-1 (Electric DI + Staccato + Reattack + Barre + Drop C Specialist!)
    _distill("titan", "v17_p2", titan_p2, "v17_electric_comp", steps_titan, lr=8.5e-5, seed=2026173)

    log("=== FELT V17 COLAB GPU TRAINING COMPLETE — ALL 4 CHECKPOINTS SAVED TO /content/v17_outputs ===")


if __name__ == "__main__":
    main()

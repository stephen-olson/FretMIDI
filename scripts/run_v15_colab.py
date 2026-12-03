#!/usr/bin/env python3
"""
FretMIDI v15 — Autonomous Remote GPU Pipeline Runner (Colab CLI / H100 / A100 / G4 / L4).

Runs all 4 stages end-to-end on a remote Colab GPU VM with strict zero test leakage,
automatic checkpoint sync to Google Drive (if mounted), and full auto-resume:
  Stage A: 19.44M Non-Causal Bidirectional Oracle Teacher (6,000 steps, 2.23s chunks)
  Stage B: 5 diverse specialist seeds of Causal Titan v15 (4.40M, 3,200 steps/seed)
  Stage C: 5 diverse specialist seeds of Causal Web v15 (799k, 4,000 steps/seed)
  Stage D: Greedy Model Soups + Live/Studio Decoder Sweep + Drop-in .fmw Export
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def write_status(status_path: Path, stage: str, detail: str, extra: dict | None = None) -> None:
    payload = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": stage,
        "detail": detail,
    }
    if extra:
        payload.update(extra)
    status_path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch

    assert torch.cuda.is_available(), "No CUDA GPU detected!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.is_bf16_supported()
    n_cpus = os.cpu_count() or 4
    log(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | bf16={bf16_ok} | CPUs={n_cpus}")

    if vram_gb >= 70:
        b_teacher, ga_teacher = 24, 1
        b_titan, ga_titan = 32, 1
        b_web, ga_web = 32, 1
    elif vram_gb >= 35:
        b_teacher, ga_teacher = 12, 2
        b_titan, ga_titan = 16, 2
        b_web, ga_web = 24, 1
    else:
        b_teacher, ga_teacher = 6, 4
        b_titan, ga_titan = 8, 3
        b_web, ga_web = 12, 2
    num_workers = min(10, max(2, n_cpus - 2))
    chunk_frames = int(os.environ.get("V15_CHUNK_FRAMES", "384"))
    teacher_steps = int(os.environ.get("V15_TEACHER_STEPS", "6000"))
    titan_steps = int(os.environ.get("V15_TITAN_STEPS", "3200"))
    web_steps = int(os.environ.get("V15_WEB_STEPS", "4000"))

    log(
        f"Auto-tuned config: Teacher B={b_teacher}x{ga_teacher} ({teacher_steps} steps) | "
        f"Titan B={b_titan}x{ga_titan} ({titan_steps} steps x5) | "
        f"Web B={b_web}x{ga_web} ({web_steps} steps x5) | workers={num_workers} | T={chunk_frames}"
    )

    drive_root = Path("/content/drive/MyDrive/FretMIDI_Colab")
    local_sync_fallback = Path("/content/v15_outputs")
    if (drive_root / "fretmidi_trainval_v15.tar").exists():
        drive_out = drive_root / "outputs"
        drive_out.mkdir(parents=True, exist_ok=True)
        data_tar = drive_root / "fretmidi_trainval_v15.tar"
        log(f"Using mounted Google Drive: {drive_root}")
    else:
        drive_out = local_sync_fallback
        drive_out.mkdir(parents=True, exist_ok=True)
        data_tar = Path("/content/fretmidi_trainval_v15.tar")
        log(f"Google Drive not mounted; using local archive/output path: {data_tar} / {drive_out}")

    status_path = Path("/content/v15_status.json")
    write_status(
        status_path,
        "setup",
        "Preparing repo and dataset",
        {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "drive_out": str(drive_out)},
    )

    repo_dir = Path("/content/FretMIDI")
    if not (repo_dir / ".git").exists():
        log("Cloning FretMIDI repo...")
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/stephen-olson/FretMIDI.git", str(repo_dir)]
        )
    else:
        log("Updating FretMIDI repo...")
        subprocess.check_call(["git", "-C", str(repo_dir), "pull", "--ff-only"])

    data_dir = repo_dir / "data"
    if not (data_dir / "guitarset" / "audio_22k").exists():
        assert data_tar.exists(), f"Missing dataset archive: {data_tar}"
        if data_tar.parent != Path("/content"):
            local_tar = Path("/content/fretmidi_trainval_v15.tar")
            log(f"Copying {data_tar} -> {local_tar} ...")
            shutil.copy2(data_tar, local_tar)
        else:
            local_tar = data_tar
        log(f"Extracting {local_tar} -> {repo_dir} ...")
        subprocess.check_call(["tar", "-xf", str(local_tar), "-C", str(repo_dir)])
        if local_tar != data_tar:
            local_tar.unlink()
        log("Dataset extracted to fast local NVMe SSD!")
    else:
        log("Dataset already extracted on local NVMe SSD.")

    # Hard Zero-Test-Leakage Verification
    assert not (data_dir / "guitar_techs" / "P3_music").exists(), "LEAKAGE: P3_music found!"
    assert not list((data_dir / "guitarset").rglob("05_*")), "LEAKAGE: GuitarSet P05 found!"
    assert not (data_dir / "egdb" / "audio_DI_22k" / "216.wav").exists(), "LEAKAGE: EGDB Test found!"
    assert not (data_dir / "synthetic_bench").exists() and not (data_dir / "chord6_bench").exists(), "LEAKAGE: bench found!"
    log("[PASS] Zero held-out test leakage physically verified on Colab SSD!")

    local_v15 = repo_dir / "checkpoints" / "v15"
    local_v15.mkdir(parents=True, exist_ok=True)
    os.chdir(repo_dir)

    # Restore any previously saved v15 checkpoints for seamless resume
    restored = 0
    for p in drive_out.glob("*.pt"):
        dst = local_v15 / p.name
        if not dst.exists():
            shutil.copy2(p, dst)
            restored += 1
    if restored:
        log(f"Restored {restored} checkpoint(s) from {drive_out} -> {local_v15}")

    # ---------------- STAGE A: NON-CAUSAL ORACLE TEACHER ----------------
    t_best = local_v15 / "teacher_v15_best.pt"
    if not t_best.exists() and (drive_out / "teacher_v15_best.pt").exists():
        shutil.copy2(drive_out / "teacher_v15_best.pt", t_best)

    skip_teacher = False
    if t_best.exists() and not (local_v15 / "teacher_v15_last.pt").exists():
        try:
            _ck = torch.load(t_best, map_location="cpu", weights_only=False)
            _c = float((_ck.get("val") or {}).get("comb", 0.0))
            if _c >= 0.85:
                log(f"[SKIP STAGE A] Pre-trained Oracle Teacher already present: {t_best.name} (comb={_c:.4f})")
                skip_teacher = True
        except Exception as e:
            log(f"Warning: could not inspect existing {t_best.name}: {e}")

    if not skip_teacher:
        write_status(status_path, "stage_a_teacher", f"Training 19.44M Oracle Teacher ({teacher_steps} steps)")
        teacher_cmd = [
            sys.executable, "ml/teacher_v15.py",
            "--data-root", str(data_dir),
            "--out-dir", str(local_v15),
            "--drive-sync-dir", str(drive_out),
            "--steps", str(teacher_steps),
            "--batch-size", str(b_teacher),
            "--grad-accum", str(ga_teacher),
            "--chunk-frames", str(chunk_frames),
            "--n-conformer-pairs", "5",
            "--lr", "5.5e-4",
            "--eval-every", "400",
            "--num-workers", str(num_workers),
            "--bn-batches", "32",
            "--resume",
        ]
        log("Running Stage A: " + " ".join(teacher_cmd))
        subprocess.check_call(teacher_cmd)

    if not t_best.exists() and (drive_out / "teacher_v15_best.pt").exists():
        shutil.copy2(drive_out / "teacher_v15_best.pt", t_best)
    t_ck = torch.load(t_best, map_location="cpu", weights_only=False)
    t_val = t_ck.get("val") or {}
    t_comb = float(t_val.get("comb", 0.0))
    log(f"=== STAGE A TEACHER GATE: comb={t_comb:.4f} (v14 causal Titan baseline=0.7689) | {t_val} ===")
    assert t_comb >= 0.775, f"Teacher did not beat causal v14 baseline ({t_comb:.4f} < 0.775)! Halting."
    log("[PASS] Non-Causal Oracle Teacher cleared gate! Proceeding to 5-Seed OC-MAD Distillation.")

    teacher_ckpt = str(t_best)

    def _already_finished_seed(variant: str, name: str, min_comb: float) -> bool:
        bp = local_v15 / f"{variant}_v15_{name}_best.pt"
        lp = local_v15 / f"{variant}_v15_{name}_last.pt"
        if bp.exists() and not lp.exists():
            try:
                ck = torch.load(bp, map_location="cpu", weights_only=False)
                ev = ck.get("val") or {}
                c = float(ev.get("comb", 0.0))
                if c >= min_comb:
                    log(f"[SKIP] Completed seed already present: {bp.name} (comb={c:.4f})")
                    return True
            except Exception as e:
                log(f"Warning: could not inspect {bp.name}: {e}")
        return False

    # ---------------- STAGE B: 5-SEED TITAN v15 DISTILLATION ----------------
    titan_runs = [
        ("s1", "balanced",            1.00, 0.55, 1.40, 2.6e-4, 2026151),
        ("s2", "electric",            1.25, 0.60, 1.25, 2.8e-4, 2026152),
        ("s3", "classical_bluegrass", 0.70, 0.60, 1.30, 2.5e-4, 2026153),
        ("s4", "fingerstyle",         0.95, 0.60, 1.35, 2.7e-4, 2026154),
        ("s5", "chords",              0.80, 0.55, 1.55, 2.3e-4, 2026155),
    ]
    allow_titan = set(os.environ.get("V15_TITAN_SEEDS", "s1,s2,s3,s4,s5").split(","))
    for idx, (name, mix, aug_s, kdw, kdt, lr, seed) in enumerate(titan_runs, 1):
        if name not in allow_titan:
            log(f"[SKIP] Titan seed {name} excluded by V15_TITAN_SEEDS")
            continue
        if _already_finished_seed("titan", name, min_comb=0.80):
            continue
        write_status(status_path, f"stage_b_titan_{name}", f"Titan v15 seed {idx}/5 ({mix}, {titan_steps} steps)", {"teacher_comb": t_comb})
        log(f"================ TITAN v15 SEED {name} ({mix}, aug={aug_s}, kd={kdw}, T={kdt}) ================")
        cmd = [
            sys.executable, "ml/train_v15_distill.py",
            "--variant", "titan",
            "--teacher-ckpt", teacher_ckpt,
            "--data-root", str(data_dir),
            "--out-dir", str(local_v15),
            "--drive-sync-dir", str(drive_out),
            "--run-name", name,
            "--mix-preset", mix,
            "--aug-strength", str(aug_s),
            "--kd-weight", str(kdw),
            "--kd-temp", str(kdt),
            "--steps", str(titan_steps),
            "--batch-size", str(b_titan),
            "--grad-accum", str(ga_titan),
            "--chunk-frames", str(chunk_frames),
            "--lr", str(lr),
            "--eval-every", "400",
            "--num-workers", str(num_workers),
            "--seed", str(seed),
            "--bn-batches", "40",
            "--resume",
        ]
        subprocess.check_call(cmd)

    # ---------------- STAGE C: 5-SEED WEB v15 DISTILLATION ----------------
    web_runs = [
        ("s1", "balanced",            1.00, 0.60, 1.40, 3.6e-4, 2026251),
        ("s2", "electric",            1.20, 0.65, 1.25, 3.8e-4, 2026252),
        ("s3", "classical_bluegrass", 0.70, 0.65, 1.30, 3.5e-4, 2026253),
        ("s4", "fingerstyle",         0.95, 0.65, 1.35, 3.7e-4, 2026254),
        ("s5", "chords",              0.80, 0.58, 1.55, 3.3e-4, 2026255),
    ]
    allow_web = set(os.environ.get("V15_WEB_SEEDS", "s1,s2,s3,s4,s5").split(","))
    for idx, (name, mix, aug_s, kdw, kdt, lr, seed) in enumerate(web_runs, 1):
        if name not in allow_web:
            log(f"[SKIP] Web seed {name} excluded by V15_WEB_SEEDS")
            continue
        if _already_finished_seed("web", name, min_comb=0.72):
            continue
        write_status(status_path, f"stage_c_web_{name}", f"Web v15 seed {idx}/5 ({mix}, {web_steps} steps)", {"teacher_comb": t_comb})
        log(f"================ WEB v15 SEED {name} ({mix}, aug={aug_s}, kd={kdw}, T={kdt}) ================")
        cmd = [
            sys.executable, "ml/train_v15_distill.py",
            "--variant", "web",
            "--teacher-ckpt", teacher_ckpt,
            "--data-root", str(data_dir),
            "--out-dir", str(local_v15),
            "--drive-sync-dir", str(drive_out),
            "--run-name", name,
            "--mix-preset", mix,
            "--aug-strength", str(aug_s),
            "--kd-weight", str(kdw),
            "--kd-temp", str(kdt),
            "--steps", str(web_steps),
            "--batch-size", str(b_web),
            "--grad-accum", str(ga_web),
            "--chunk-frames", str(chunk_frames),
            "--lr", str(lr),
            "--eval-every", "400",
            "--num-workers", str(num_workers),
            "--seed", str(seed),
            "--bn-batches", "40",
            "--resume",
        ]
        subprocess.check_call(cmd)

    # ---------------- STAGE D: GREEDY SOUPS, DECODER SWEEP & EXPORT ----------------
    write_status(status_path, "stage_d_soup_and_sweep", "Running Greedy Model Soups, Decoder Sweep & .fmw Export")
    log("================ STAGE D: GREEDY MODEL SOUP & .FMW EXPORT ================")
    subprocess.check_call([
        sys.executable, "ml/soup_v15.py",
        "--data-root", str(data_dir),
        "--v15-dir", str(local_v15),
        "--drive-sync-dir", str(drive_out),
        "--bn-batches", "40",
    ])

    dec_json = local_v15 / "decoder_v15_tuned.json"
    log("================ STAGE D: LIVE/STUDIO DECODER SWEEP ================")
    subprocess.check_call([
        sys.executable, "ml/sweep_v14.py",
        "--titan", str(local_v15 / "causal_guitar_v15_titan_soup.pt"),
        "--web", str(local_v15 / "causal_guitar_v15_web_soup.pt"),
        "--v12-titan", "",
        "--v12-web", "",
        "--v13-json", "checkpoints/decoder_v14_tuned.json",
        "--cache-dir", "/tmp/fretmidi_v15_sweep_cache",
        "--out-json", str(dec_json),
    ])
    shutil.copy2(dec_json, drive_out / dec_json.name)

    v14 = json.loads(Path("checkpoints/decoder_v14_tuned.json").read_text())
    v15 = json.loads((drive_out / "decoder_v15_tuned.json").read_text())
    soup = json.loads((drive_out / "v15_soup_summary.json").read_text())

    print("\n=== GREEDY MODEL SOUP WINNERS ===")
    print("Titan v15 soup:", soup.get("titan", {}).get("members"))
    print("Web   v15 soup:", soup.get("web", {}).get("members"))
    print("Selected ensemble weights:", v15.get("weights"))
    print()
    print(f"{'Mode':22s} | {'v14 Score':>9s} | {'v15 Score':>9s} | {'Delta':>8s} | {'GS04':>6s} | {'EGDB':>6s} | {'IDMT':>6s} | {'FF0ms':>6s} | {'CH4':>6s} | {'CH6':>6s} | {'Hum':>3s}")
    print("-" * 112)
    for key in ("web_live", "web_studio", "native_live", "native_studio"):
        s14 = v14[key]["score"]
        s15 = v15[key]["score"]
        st = v15[key]["stats"]
        print(
            f"{key:22s} | {s14:9.4f} | {s15:9.4f} | {s15 - s14:+8.4f} | "
            f"{st['GS04']['micro_onset_f1']:6.3f} | {st['EGDB_VAL']['micro_onset_f1']:6.3f} | "
            f"{st['IDMT_VAL']['micro_onset_f1']:6.3f} | {st['FF_0MS_VAL']['micro_onset_f1']:6.3f} | "
            f"{st['CH4_MIC']['micro_onset_f1']:6.3f} | {st['CH6']['micro_onset_f1']:6.3f} | {st['hum_fp']:3d}"
        )

    write_status(status_path, "done", "All v15 stages completed successfully!", {"teacher_comb": t_comb, "drive_out": str(drive_out)})
    log("=== ALL FRETMIDI v15 STAGES COMPLETE! ===")


if __name__ == "__main__":
    main()

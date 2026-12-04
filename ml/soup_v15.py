"""
FretMIDI v15 — Strict Zero-Leakage Greedy Model Soup, Decoder Sweep & Export (`ml/soup_v15.py`).

Given multi-seed distilled v15 checkpoints (plus v14 baseline), strictly on zero-leakage
validation suites (`GS04, EGDB_VAL, IDMT_VAL, FF_0MS_VAL, CH4_MIC, CH6, HUM46 == 0`):
  1. Ranks every individual seed checkpoint on validation score (requiring `Hum46 == 0`).
  2. Runs Greedy Model Soup (testing uniform & weighted soups + cumulative BN recalibration)
     and keeps a candidate ONLY if it strictly improves validation score with `Hum46 == 0`.
  3. Saves winning `causal_guitar_v15_titan_soup.pt` and `causal_guitar_v15_web_soup.pt`.
  4. Exports drop-in `arch_version=10` C++/WASM folded binary weights (`titan_v15.fmw`,
     `fretmidi_browser_v15.fmw`) + parity fixtures (`parity_fixture_titan_v15.bin`,
     `parity_fixture_web_v15.bin`) and syncs everything cleanly to Google Drive!
"""
from __future__ import annotations
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from model import build_model
from teacher_v15 import (
    eval_model_on_val_pack,
    load_v15_datasets,
    make_v15_dataloader,
    recalibrate_bn_loader,
    _sync_copy,
)


def blend_state_dicts(sds: List[Dict[str, torch.Tensor]], weights: List[float]) -> Dict[str, torch.Tensor]:
    w_sum = sum(weights)
    ws = [w / w_sum for w in weights]
    out: Dict[str, torch.Tensor] = {}
    for k, v0 in sds[0].items():
        if v0.is_floating_point():
            acc = torch.zeros_like(v0, dtype=torch.float32)
            for sd, w in zip(sds, ws):
                acc += float(w) * sd[k].float()
            out[k] = acc.to(v0.dtype)
        else:
            out[k] = v0.clone()
    return out


def greedy_soup_variant(
    variant: str,
    ckpt_paths: List[Path],
    train_pack: Dict,
    val_pack,
    device: torch.device,
    out_path: Path,
    drive_dir: Path | None,
    bn_batches: int = 40,
) -> Tuple[Path, Dict]:
    is_web = (variant == "web")
    cf, cs = (48, 80) if is_web else (96, 192)
    eval_bs = 8 if is_web else 4

    model = build_model(arch_version=10, c_fine=cf, c_semi=cs).to(device).eval()
    import os
    try:
        ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except Exception:
        ram_gb = 16.0
    nw = 0 if ram_gb < 24.0 else min(2, max(0, (os.cpu_count() or 2) - 1))
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device.type == "cuda" else 32.0
    bn_bs = (4 if is_web else 2) if vram_gb < 20.0 else (16 if is_web else 12)
    bn_chunk = 256 if vram_gb < 20.0 else 384
    if vram_gb < 20.0:
        eval_bs = 4 if is_web else 2
    loader = make_v15_dataloader(
        train_pack, batch_size=bn_bs, chunk_frames=bn_chunk,
        seed=2026999, mix_preset="balanced", aug_strength=1.0,
        num_workers=nw, pin_memory=(device.type == "cuda"),
    )
    it_loader = iter(loader)

    scored = []
    print(f"\n=== Evaluating {len(ckpt_paths)} candidates for {variant.upper()} Greedy Soup ===", flush=True)
    for p in ckpt_paths:
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        model.load_state_dict(sd)
        ev = eval_model_on_val_pack(model, device, val_pack, noncausal=False, eval_bs=eval_bs)
        print(
            f"  [CAND] {p.name:36s} | comb={ev['comb']:.4f} Hum={ev['hum']} | "
            f"GS04={ev['GS04']:.3f} EGDB={ev['EGDB']:.3f} IDMT={ev['IDMT']:.3f} FF0ms={ev['FF0ms']:.3f} CH4={ev['CH4']:.3f} CH6={ev['CH6']:.3f}",
            flush=True,
        )
        if ev["hum"] == 0:
            scored.append((ev["comb"], p.name, sd, ev))

    if not scored:
        raise RuntimeError(f"No zero-hum candidates found for {variant}!")

    scored.sort(key=lambda x: x[0], reverse=True)
    soup_names = [scored[0][1]]
    soup_sds = [scored[0][2]]
    best_sd = scored[0][2]
    best_ev = scored[0][3]
    best_comb = scored[0][0]
    print(f"  -> Soup seed #1: {soup_names[0]} (comb={best_comb:.4f})", flush=True)

    # Greedy addition with exact cumulative BN recalibration
    for cand_comb, cand_name, cand_sd, _ in scored[1:]:
        trial_sds = soup_sds + [cand_sd]
        # Test uniform soup AND 70/30 weighted soup toward current best
        trials = [
            ("uniform", [1.0] * len(trial_sds)),
            ("70/30", [0.70 / len(soup_sds)] * len(soup_sds) + [0.30]),
        ]
        improved = False
        best_trial = None
        for label, ws in trials:
            blended = blend_state_dicts(trial_sds, ws)
            if bn_batches > 0:
                blended = recalibrate_bn_loader(model, blended, it_loader, device, n_batches=bn_batches)
            model.load_state_dict(blended)
            ev_t = eval_model_on_val_pack(model, device, val_pack, noncausal=False, eval_bs=eval_bs)
            print(
                f"  [SOUP +{cand_name} ({label:7s})] comb={ev_t['comb']:.4f} Hum={ev_t['hum']} | "
                f"GS04={ev_t['GS04']:.3f} EGDB={ev_t['EGDB']:.3f} FF0ms={ev_t['FF0ms']:.3f}",
                flush=True,
            )
            if ev_t["hum"] == 0 and ev_t["comb"] > best_comb + 1e-4:
                if best_trial is None or ev_t["comb"] > best_trial[0]:
                    best_trial = (ev_t["comb"], label, blended, ev_t)
                    improved = True
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if improved and best_trial is not None:
            best_comb, win_lbl, best_sd, best_ev = best_trial
            soup_sds = [best_sd]
            soup_names.append(f"{cand_name}({win_lbl})")
            print(f"    -> ACCEPTED into {variant.upper()} soup! New best comb={best_comb:.4f}", flush=True)

    torch.save({
        "model": best_sd, "arch_version": 10, "c_fine": cf, "c_semi": cs, "c_in": 72,
        "variant": variant, "soup_members": soup_names, "val": best_ev,
    }, out_path)
    _sync_copy(out_path, drive_dir)
    print(f"=== Saved {variant.upper()} Soup ({soup_names}) -> {out_path} (comb={best_comb:.4f}) ===", flush=True)
    return out_path, {"members": soup_names, "val": best_ev}


def main():
    ap = argparse.ArgumentParser(description="FretMIDI v15 Greedy Model Soup & .fmw Export.")
    ap.add_argument("--data-root", type=str, default=str(ROOT / "data"))
    ap.add_argument("--v15-dir", type=str, default=str(ROOT / "checkpoints/v15"))
    ap.add_argument("--drive-sync-dir", type=str, default="")
    ap.add_argument("--bn-batches", type=int, default=40)
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    v15_dir = Path(args.v15_dir)
    drive_dir = Path(args.drive_sync_dir) if args.drive_sync_dir else None
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    train_pack, val_pack = load_v15_datasets(Path(args.data_root), need_val=True)

    titan_cands = sorted(v15_dir.glob("titan_v15_*_best.pt"))
    v14_titan = ROOT / "checkpoints/causal_guitar_v14_titan_best.pt"
    if v14_titan.exists():
        titan_cands.append(v14_titan)

    web_cands = sorted(v15_dir.glob("web_v15_*_best.pt"))
    v14_web = ROOT / "checkpoints/causal_guitar_v14_web_best.pt"
    if v14_web.exists():
        web_cands.append(v14_web)

    summary = {}
    titan_soup_pt = v15_dir / "causal_guitar_v15_titan_soup.pt"
    web_soup_pt = v15_dir / "causal_guitar_v15_web_soup.pt"

    if titan_cands:
        _, summary["titan"] = greedy_soup_variant(
            "titan", titan_cands, train_pack, val_pack, device, titan_soup_pt, drive_dir, bn_batches=args.bn_batches,
        )
    if web_cands:
        _, summary["web"] = greedy_soup_variant(
            "web", web_cands, train_pack, val_pack, device, web_soup_pt, drive_dir, bn_batches=args.bn_batches,
        )

    # Export drop-in folded C++/WASM .fmw weights & parity fixtures!
    if not args.skip_export:
        if titan_soup_pt.exists():
            t_fmw = v15_dir / "titan_v15.fmw"
            t_fix = v15_dir / "parity_fixture_titan_v15.bin"
            subprocess.check_call([
                sys.executable, str(ROOT / "ml/export_weights.py"),
                "--ckpt", str(titan_soup_pt),
                "--out-bin", str(t_fmw),
                "--no-header",
                "--fixture", str(t_fix),
            ])
            _sync_copy(t_fmw, drive_dir)
            _sync_copy(t_fix, drive_dir)
        if web_soup_pt.exists():
            w_fmw = v15_dir / "fretmidi_browser_v15.fmw"
            w_fix = v15_dir / "parity_fixture_web_v15.bin"
            subprocess.check_call([
                sys.executable, str(ROOT / "ml/export_weights.py"),
                "--ckpt", str(web_soup_pt),
                "--out-bin", str(w_fmw),
                "--no-header",
                "--fixture", str(w_fix),
            ])
            _sync_copy(w_fmw, drive_dir)
            _sync_copy(w_fix, drive_dir)

    sum_path = v15_dir / "v15_soup_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    _sync_copy(sum_path, drive_dir)
    print(f"\n=== FretMIDI v15 Soup & Export complete -> {sum_path} ===", flush=True)


if __name__ == "__main__":
    main()

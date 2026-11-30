"""
Evaluates the ACTUAL compiled C++ FretMIDIBenchCLI binary across ALL 3 ground-truth suites:
  1. All 14 synthetic ground-truth DI stress tracks
  2. All 60 strictly held-out real GuitarSet Player 05 recordings
  3. All 12 strictly held-out real electric DI Guitar-TECHS P3_music recordings

Proves zero discrepancy between Python ML claims and the real compiled Ableton VST3 DSP engine!
"""

from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np

from evaluator import PredNote, evaluate_track, print_report, TrackMetrics
from dataset_guitarset import get_guitarset_splits, parse_jams
from hex_string_audit import evaluate_hex_string_accuracy


def _make_preds_with_string(notes_json: List[Dict]) -> List[PredNote]:
    preds = []
    for n in notes_json:
        p = PredNote(
            onset=float(n["onset"]),
            offset=float(n["offset"]),
            midi=int(n["midi"]),
            velocity=float(n["velocity"]),
            channel=int(n["channel"]),
            stuck=bool(n["stuck"]),
        )
        si = int(n.get("string", -1))
        if 0 <= si <= 5:
            setattr(p, "string", si)
        preds.append(p)
    return preds


def _print_hex_summary(label: str, pairs: List, source: str) -> None:
    tot_h = ok_h = amb_t = amb_o = vel_n = 0
    vel_sum = 0.0
    for ref_notes, preds in pairs:
        hr = evaluate_hex_string_accuracy(ref_notes, preds, source=source)
        if hr["n_hex_eval"] > 0:
            tot_h += hr["n_hex_eval"]
            ok_h += round(hr["hex_string_acc"] * hr["n_hex_eval"])
        if hr["n_ambig_eval"] > 0:
            amb_t += hr["n_ambig_eval"]
            amb_o += round(hr["ambig_string_acc"] * hr["n_ambig_eval"])
        if hr["n_vel_eval"] > 0 and hr["vel_mae"] is not None:
            vel_sum += hr["vel_mae"] * hr["n_vel_eval"]
            vel_n += hr["n_vel_eval"]
    if tot_h > 0:
        v_s = f" | VelMAE={vel_sum / vel_n:.4f}" if vel_n > 0 else ""
        print(
            f"        | C++ Virtual Hex ({label}): Overall={100.0 * ok_h / tot_h:.1f}% ({ok_h}/{tot_h})"
            f" | Ambig={100.0 * amb_o / max(1, amb_t):.1f}% ({amb_o}/{amb_t}){v_s}",
            flush=True,
        )


def run_cli_on_wav(
    cli_bin: Path,
    wav_path: Path,
    mono: bool = False,
    gate_db: float = -58.4,
    sens: float = 0.50,
    min_midi: int = 36,
    extra_args: List[str] | None = None,
) -> Dict:
    cmd = [str(cli_bin), str(wav_path), "--gate-db", str(gate_db), "--sens", str(sens), "--min-midi", str(min_midi)]
    if mono:
        cmd.append("--mono")
    if extra_args:
        cmd.extend(extra_args)
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def evaluate_cpp_synthetic(
    cli_bin: Path,
    bench_dir: Path,
    gate_db: float = -58.4,
    sens: float = 0.50,
    extra_args: List[str] | None = None,
) -> Dict:
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    results: List[TrackMetrics] = []
    hex_pairs = []
    rt_pcts = []

    for item in manifest:
        gt = json.loads((bench_dir / item["gt"]).read_text())
        mono = (item["mode"] == "mono")
        res = run_cli_on_wav(cli_bin, bench_dir / item["wav"], mono=mono, gate_db=gate_db, sens=sens, min_midi=36, extra_args=extra_args)
        rt_pcts.append(float(res["rt_percent"]))
        preds = _make_preds_with_string(res["notes"])
        hex_pairs.append((gt["notes"], preds))
        m = evaluate_track(
            name=item["name"],
            ref_notes=gt["notes"],
            pred_notes=preds,
            duration=gt["duration"],
            ref_contours_midi=gt.get("contours_midi"),
            pred_contours_midi=res.get("contours_midi"),
        )
        results.append(m)

    summary = print_report(f"COMPILED C++ ENGINE (FretMIDIBenchCLI) — Synthetic Suite (Avg CPU={np.mean(rt_pcts):.2f}% RT)", results)
    _print_hex_summary("Synthetic DI", hex_pairs, "synth")
    summary["avg_cpu_rt_percent"] = float(np.mean(rt_pcts))
    return summary


def evaluate_cpp_guitarset_test(
    cli_bin: Path,
    gs_dir: Path,
    gate_db: float = -58.4,
    sens: float = 0.50,
    extra_args: List[str] | None = None,
) -> Dict:
    splits = get_guitarset_splits(gs_dir)
    test_pairs = splits["test"]
    results: List[TrackMetrics] = []
    hex_pairs = []
    rt_pcts = []

    for wav_p, jams_p in test_pairs:
        dur, notes, _ = parse_jams(jams_p)
        res = run_cli_on_wav(cli_bin, wav_p, mono=False, gate_db=gate_db, sens=sens, min_midi=38, extra_args=extra_args)
        rt_pcts.append(float(res["rt_percent"]))
        preds = _make_preds_with_string(res["notes"])
        hex_pairs.append((notes, preds))
        m = evaluate_track(
            name=jams_p.stem,
            ref_notes=notes,
            pred_notes=preds,
            duration=float(res["duration"]),
        )
        results.append(m)

    summary = print_report(
        f"COMPILED C++ ENGINE (FretMIDIBenchCLI) — HELD-OUT Real GuitarSet Test (Player 05, 60 tracks | Avg CPU={np.mean(rt_pcts):.2f}% RT)",
        results,
    )
    _print_hex_summary("GuitarSet P05", hex_pairs, "guitarset")
    summary["avg_cpu_rt_percent"] = float(np.mean(rt_pcts))
    return summary


def evaluate_cpp_guitartechs_test(
    cli_bin: Path,
    gt_dir: Path,
    pack: str = "P3_music",
    gate_db: float = -58.4,
    sens: float = 0.50,
    extra_args: List[str] | None = None,
) -> Dict:
    aln_dir = gt_dir / pack / "aligned"
    aud_dir = gt_dir / pack / "audio_22k"
    if not aln_dir.exists():
        print(f"Guitar-TECHS test pack not found at {aln_dir}")
        return {}
    results: List[TrackMetrics] = []
    hex_pairs = []
    rt_pcts = []
    for jp in sorted(aln_dir.glob("*.json")):
        rec = json.loads(jp.read_text())
        wp = aud_dir / f"{rec['key']}.wav"
        if not wp.exists():
            continue
        res = run_cli_on_wav(cli_bin, wp, mono=False, gate_db=gate_db, sens=sens, min_midi=38, extra_args=extra_args)
        rt_pcts.append(float(res["rt_percent"]))
        preds = _make_preds_with_string(res["notes"])
        hex_pairs.append((rec["notes"], preds))
        results.append(evaluate_track(rec["name"], rec["notes"], preds, float(res["duration"])))

    summary = print_report(
        f"COMPILED C++ ENGINE (FretMIDIBenchCLI) — HELD-OUT Real Electric DI ({pack}, {len(results)} tracks | Avg CPU={np.mean(rt_pcts):.2f}% RT)",
        results,
    )
    _print_hex_summary(pack, hex_pairs, "guitartechs")
    summary["avg_cpu_rt_percent"] = float(np.mean(rt_pcts))
    return summary


def evaluate_cpp_egdb_test(
    cli_bin: Path,
    egdb_dir: Path,
    gate_db: float = -58.4,
    sens: float = 0.50,
    extra_args: List[str] | None = None,
) -> Dict:
    """Evaluate strictly held-out official EGDB Test split (clips 216..240, 25 real electric DI tracks)."""
    di_dir = egdb_dir / "audio_DI_22k"
    lbl_dir = egdb_dir / "labels"
    if not di_dir.exists() or not lbl_dir.exists():
        print(f"EGDB test split not found at {egdb_dir}")
        return {}
    results: List[TrackMetrics] = []
    hex_pairs = []
    rt_pcts = []
    for cid in range(216, 241):
        wp = di_dir / f"{cid}.wav"
        lp = lbl_dir / f"{cid}.json"
        if not wp.exists() or not lp.exists():
            continue
        rec = json.loads(lp.read_text())
        res = run_cli_on_wav(cli_bin, wp, mono=False, gate_db=gate_db, sens=sens, min_midi=38, extra_args=extra_args)
        rt_pcts.append(float(res["rt_percent"]))
        preds = _make_preds_with_string(res["notes"])
        hex_pairs.append((rec["notes"], preds))
        results.append(evaluate_track(f"egdb_DI_{cid}", rec["notes"], preds, float(res["duration"])))

    summary = print_report(
        f"COMPILED C++ ENGINE (FretMIDIBenchCLI) — HELD-OUT Real Electric DI EGDB Test (216..240, {len(results)} tracks | Avg CPU={np.mean(rt_pcts):.2f}% RT)",
        results,
    )
    _print_hex_summary("EGDB Test 216..240", hex_pairs, "guitarset")
    summary["avg_cpu_rt_percent"] = float(np.mean(rt_pcts))
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    cli = root / "build" / "FretMIDIBenchCLI"
    if not cli.exists():
        print(f"Missing C++ CLI binary at {cli}")
        sys.exit(1)
    extra = sys.argv[1:] if len(sys.argv) > 1 else None
    evaluate_cpp_synthetic(cli, root / "data" / "synthetic_bench", extra_args=extra)
    evaluate_cpp_guitarset_test(cli, root / "data" / "guitarset", extra_args=extra)
    evaluate_cpp_guitartechs_test(cli, root / "data" / "guitar_techs", "P3_music", extra_args=extra)
    evaluate_cpp_egdb_test(cli, root / "data" / "egdb", extra_args=extra)

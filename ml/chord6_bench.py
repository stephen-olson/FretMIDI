"""
Deterministic 6-Notes-At-Once Ground-Truth Guitar Stress Suite (`data/chord6_bench/`).

Purpose:
  Proves (and stress-tests!) bulletproof 6-string simultaneous polyphony across every real-world
  guitar chord playing scenario, with ZERO leakage from GuitarSet Player 05 or Guitar-TECHS P3_music:
    01_block_simultaneous_6note      : Exact 0 ms simultaneous 6-note block hits (E, Em, G, F, Gbarre, Abarre, Em7, E7)
    02_fast_downstrum_6note          : Fast 5 ms/string rock down-strums (25 ms sweep)
    03_medium_slow_strum_6note       : Medium/slow 14-20 ms/string ballad strums (70-100 ms sweep)
    04_upstrum_and_alt_6note         : High-to-low up-strums & alternating down/up strums
    05_octave_heavy_6note            : Maximum +12/+19/+24 harmonic-overlap 6-string shapes (E, F, G, A, Drop-D, Drop-C)
    06_passive_singlecoil_soft_6note : Soft -36 dBFS passive single-coil DI + weak f0 + 60Hz hum
    07_crunch_overdrive_6note        : Mild-to-medium overdrive/crunch 6-string open & barre chords
    08_back_to_back_changes_6note    : 0ms-gap 6-string chord changes (brutal max-6 voice-stealing test!)
    09_real_di_layered_strat_6note   : 6 REAL Fender Strat Neck SC isolated DI strings layered per chord
    10_real_di_layered_ibanez_6note  : 6 REAL Ibanez Bridge HU isolated DI strings layered per chord

Metrics reported per track & overall:
  - Standard mir_eval Onset F1 (P, R), Frame F1, OctErr, SilFP, Stuck, MaxPoly, MedLat, CPU % RT
  - 6/6 Exact Simultaneous Chord Completeness % (all 6 exact MIDI notes matched <=50ms AND simultaneously active >=25ms!)
  - 5+/6 Chord Completeness % & Mean Matched Notes / 6.00
  - Distinct MPE Channels per 6/6 Chord (confirms all 6 MPE channels Ch 2..7 fire cleanly!)
  - Per-String Recall (Str1 LowE .. Str6 HighE) & Harmonic-Overlap (+12/+19) vs Non-Harmonic Recall!
"""

from __future__ import annotations
import argparse
import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from frontend import SR
from synth_guitar import GTNote, render_track, save_wav, load_wav
from evaluator import PredNote, evaluate_track, summarize_suite, _max_bipartite_matching

# Authentic 6-string guitar chord voicings: list of (midi, string_idx 0..5)
CHORDS_CLASSIC: List[Tuple[str, List[Tuple[int, int]]]] = [
    ("E_maj",    [(40, 0), (47, 1), (52, 2), (56, 3), (59, 4), (64, 5)]),
    ("E_min",    [(40, 0), (47, 1), (52, 2), (55, 3), (59, 4), (64, 5)]),
    ("G_maj",    [(43, 0), (47, 1), (50, 2), (55, 3), (59, 4), (67, 5)]),
    ("F_barre",  [(41, 0), (48, 1), (53, 2), (57, 3), (60, 4), (65, 5)]),
    ("G_barre",  [(43, 0), (50, 1), (55, 2), (59, 3), (62, 4), (67, 5)]),
    ("A_barre",  [(45, 0), (52, 1), (57, 2), (61, 3), (64, 4), (69, 5)]),
    ("Em7",      [(40, 0), (47, 1), (50, 2), (55, 3), (59, 4), (64, 5)]),
    ("E7",       [(40, 0), (47, 1), (50, 2), (56, 3), (59, 4), (64, 5)]),
]

CHORDS_ALT: List[Tuple[str, List[Tuple[int, int]]]] = [
    ("E_maj",    [(40, 0), (47, 1), (52, 2), (56, 3), (59, 4), (64, 5)]),
    ("C_over_G", [(43, 0), (48, 1), (52, 2), (55, 3), (60, 4), (64, 5)]),
    ("F_barre",  [(41, 0), (48, 1), (53, 2), (57, 3), (60, 4), (65, 5)]),
    ("G_maj",    [(43, 0), (47, 1), (50, 2), (55, 3), (59, 4), (67, 5)]),
    ("Am_over_E",[(40, 0), (45, 1), (52, 2), (57, 3), (60, 4), (64, 5)]),
    ("Fs_min",   [(42, 0), (49, 1), (54, 2), (57, 3), (61, 4), (66, 5)]),
    ("D_over_Fs",[(42, 0), (45, 1), (50, 2), (57, 3), (62, 4), (66, 5)]),
    ("B_barre",  [(47, 0), (54, 1), (59, 2), (63, 3), (66, 4), (71, 5)]),
]

CHORDS_OCTAVE_HEAVY: List[Tuple[str, List[Tuple[int, int]]]] = [
    ("E_maj_3oct",   [(40, 0), (47, 1), (52, 2), (56, 3), (59, 4), (64, 5)]),
    ("E_min_3oct",   [(40, 0), (47, 1), (52, 2), (55, 3), (59, 4), (64, 5)]),
    ("F_barre_3oct", [(41, 0), (48, 1), (53, 2), (57, 3), (60, 4), (65, 5)]),
    ("G_barre_3oct", [(43, 0), (50, 1), (55, 2), (59, 3), (62, 4), (67, 5)]),
    ("A_barre_3oct", [(45, 0), (52, 1), (57, 2), (61, 3), (64, 4), (69, 5)]),
    ("DropD_Dmaj",   [(38, 0), (45, 1), (50, 2), (57, 3), (62, 4), (66, 5)]),
    ("DropD_Dmin",   [(38, 0), (45, 1), (50, 2), (57, 3), (62, 4), (65, 5)]),
    ("DropC_Cmaj",   [(36, 0), (43, 1), (48, 2), (55, 3), (60, 4), (64, 5)]),
]


def _build_real_di_layered_track(
    idmt_dir: Path,
    guitar_filter: str,
    chords: List[Tuple[str, List[Tuple[int, int]]]],
    staggers_ms: List[float],
    target_rms_db: float,
    seed: int,
) -> Optional[Tuple[np.ndarray, Dict]]:
    """
    Synthesizes realistic 6-string electric DI chords by onset-aligning and summing 6 REAL
    isolated single-note recordings from IDMT dataset1 (Fender Strat SC or Ibanez Bridge HU).
    """
    m_path = idmt_dir / "manifest.json"
    if not m_path.exists():
        return None
    manifest = json.loads(m_path.read_text())
    # Index 1-note tracks by MIDI pitch for the requested guitar
    by_midi: Dict[int, Tuple[Path, float]] = {}
    for rec in manifest:
        if rec.get("subset") != "dataset1" or rec.get("n_notes") != 1:
            continue
        if guitar_filter.lower() not in rec.get("rel_wav", "").lower():
            continue
        aln = json.loads((idmt_dir / "aligned" / f"{rec['id']}.json").read_text())
        nt = aln["notes"][0]
        m = int(nt["midi"])
        wp = idmt_dir / "audio_22k" / f"{rec['id']}.wav"
        if wp.exists() and m not in by_midi:
            by_midi[m] = (wp, float(nt["onset"]))

    # Verify we have coverage for all chords (skip any missing chord pitch by shifting if needed)
    usable_chords = [
        (cname, vo) for cname, vo in chords
        if all(m in by_midi for m, _ in vo)
    ]
    if len(usable_chords) < 4:
        return None

    rng = np.random.default_rng(seed)
    chord_dur = 0.85
    chord_step = 1.15
    total_dur = 0.25 + len(usable_chords) * chord_step + 0.45
    n_samp = int(round(total_dur * SR))
    mix = np.zeros(n_samp, dtype=np.float64)

    gt_notes: List[Dict] = []
    chord_events: List[Dict] = []
    loaded_cache: Dict[int, np.ndarray] = {}

    def get_trimmed_note(midi: int) -> np.ndarray:
        if midi in loaded_cache:
            return loaded_cache[midi]
        wp, on_sec = by_midi[midi]
        aud, _ = load_wav(wp)
        # Start 1ms before annotated onset so pick transient is preserved cleanly
        i0 = max(0, int(round((on_sec - 0.001) * SR)))
        seg = aud[i0 : i0 + int(round((chord_dur + 0.06) * SR))].astype(np.float64)
        # Normalize individual string RMS slightly so all 6 strings sound balanced like a real strum
        rms_s = float(np.sqrt(np.mean(seg[: int(0.35 * SR)] ** 2)) + 1e-8)
        seg = seg / rms_s * 0.08
        # Smooth 15ms tail fadeout at chord_dur
        n_act = min(len(seg), int(round(chord_dur * SR)))
        n_tail = min(len(seg) - n_act, int(round(0.035 * SR)))
        if n_tail > 0:
            seg[n_act : n_act + n_tail] *= np.linspace(1.0, 0.0, n_tail)
            seg[n_act + n_tail :] = 0.0
        loaded_cache[midi] = seg
        return seg

    t = 0.25
    for ci, (cname, voicing) in enumerate(usable_chords):
        stagger = staggers_ms[ci % len(staggers_ms)] / 1000.0
        c_notes = []
        for k, (m, s_idx) in enumerate(voicing):
            seg = get_trimmed_note(m)
            # Small natural string-to-string velocity variation (+-1.5 dB)
            gain = float(rng.uniform(0.84, 1.16))
            on_t = t + k * stagger
            off_t = t + chord_dur
            idx0 = int(round(on_t * SR))
            idx1 = min(n_samp, idx0 + len(seg))
            if idx1 > idx0:
                mix[idx0:idx1] += seg[: idx1 - idx0] * gain
            nt_d = {
                "onset": round(on_t, 4),
                "offset": round(off_t, 4),
                "midi": int(m),
                "velocity": round(0.75 * gain, 3),
                "string": int(s_idx),
                "chord_id": ci,
                "chord_name": cname,
            }
            gt_notes.append(nt_d)
            c_notes.append(nt_d)
        chord_events.append({"chord_id": ci, "chord_name": cname, "onset": round(t, 4), "offset": round(t + chord_dur, 4), "midis": [m for m, _ in voicing]})
        t += chord_step

    # Scale active RMS to target_rms_db (realistic passive DI!) + subtle -62 dBFS floor
    active_rms = float(np.sqrt(np.mean(mix[int(0.25 * SR) : int((total_dur - 0.45) * SR)] ** 2)) + 1e-9)
    target_rms = 10.0 ** (target_rms_db / 20.0)
    mix *= target_rms / active_rms
    mix += rng.standard_normal(n_samp) * (10.0 ** (-62.0 / 20.0))
    audio = np.clip(mix, -0.95, 0.95).astype(np.float32)

    gt = {
        "sr": SR,
        "duration": round(total_dur, 4),
        "notes": gt_notes,
        "chord_events": chord_events,
    }
    return audio, gt


def generate_chord6_suite(out_dir: Path, idmt_dir: Optional[Path] = None) -> List[Dict]:
    """Generate the 10-track deterministic 6-notes-at-once stress benchmark suite."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict] = []

    def add_synth_track(
        name: str,
        chords: List[Tuple[str, List[Tuple[int, int]]]],
        staggers_ms: List[float],
        chord_dur: float,
        chord_step: float,
        seed: int,
        reverse_flags: Optional[List[bool]] = None,
        scale_rms_db: Optional[float] = None,
        **render_kw,
    ):
        notes: List[GTNote] = []
        chord_events: List[Dict] = []
        t = 0.25
        for ci, (cname, voicing) in enumerate(chords):
            stagger = staggers_ms[ci % len(staggers_ms)] / 1000.0
            rev = reverse_flags[ci % len(reverse_flags)] if reverse_flags else False
            order = list(reversed(voicing)) if rev else list(voicing)
            for k, (m, s_idx) in enumerate(order):
                on_t = t + k * stagger
                off_t = t + chord_dur
                notes.append(GTNote(onset=on_t, offset=off_t, midi=m, velocity=0.76, string=s_idx))
            chord_events.append({
                "chord_id": ci,
                "chord_name": cname,
                "onset": round(t, 4),
                "offset": round(t + chord_dur, 4),
                "midis": [m for m, _ in voicing],
            })
            t += chord_step

        total_dur = t + 0.40
        audio, gt = render_track(notes, duration=total_dur, sr=SR, seed=seed, **render_kw)
        if scale_rms_db is not None:
            # Scale active region cleanly to target passive-DI RMS dBFS
            act = audio[int(0.25 * SR) : int((total_dur - 0.40) * SR)]
            cur_rms = float(np.sqrt(np.mean(act * act)) + 1e-9)
            audio = np.clip(audio * ((10.0 ** (scale_rms_db / 20.0)) / cur_rms), -0.98, 0.98).astype(np.float32)

        # Tag chord_id onto gt notes for exact chord-level completeness evaluation
        for nt in gt["notes"]:
            best_c = min(chord_events, key=lambda ce: abs(nt["onset"] - ce["onset"]))
            nt["chord_id"] = best_c["chord_id"]
            nt["chord_name"] = best_c["chord_name"]
        gt["chord_events"] = chord_events
        gt["name"] = name
        gt["mode"] = "poly"

        wav_p = out_dir / f"{name}.wav"
        gt_p = out_dir / f"{name}.gt.json"
        save_wav(wav_p, audio, SR)
        gt_p.write_text(json.dumps(gt, indent=2))
        manifest.append({"name": name, "mode": "poly", "wav": wav_p.name, "gt": gt_p.name, "n_chords": len(chord_events)})

    # 1. Exact 0 ms simultaneous 6-note block hits
    add_synth_track(
        "01_block_simultaneous_6note", CHORDS_CLASSIC,
        staggers_ms=[0.0], chord_dur=0.85, chord_step=1.15, seed=701,
        pickup_pos=0.22, pluck_pos=0.18, brightness=1.0, noise_db=-58.0, hum_db=-66.0,
    )

    # 2. Fast rock down-strums (5 ms/string = 25 ms sweep)
    add_synth_track(
        "02_fast_downstrum_6note", CHORDS_ALT,
        staggers_ms=[4.0, 5.0, 6.0, 5.0], chord_dur=0.85, chord_step=1.15, seed=702,
        pickup_pos=0.18, pluck_pos=0.16, brightness=1.08, noise_db=-56.0, hum_db=-64.0,
    )

    # 3. Medium/slow ballad strums (14-20 ms/string = 70-100 ms sweep)
    add_synth_track(
        "03_medium_slow_strum_6note", CHORDS_CLASSIC,
        staggers_ms=[14.0, 18.0, 16.0, 20.0], chord_dur=1.00, chord_step=1.35, seed=703,
        pickup_pos=0.28, pluck_pos=0.22, brightness=0.95, noise_db=-58.0, hum_db=-66.0,
    )

    # 4. Up-strums & alternating down/up 6-string strums
    add_synth_track(
        "04_upstrum_and_alt_6note", CHORDS_ALT,
        staggers_ms=[7.0, 6.0, 8.0, 6.0], chord_dur=0.75, chord_step=1.00, seed=704,
        reverse_flags=[True, False, True, False, True, True, False, True],
        pickup_pos=0.24, pluck_pos=0.20, brightness=1.05, noise_db=-56.0, hum_db=-64.0,
    )

    # 5. Heavy +12/+19/+24 harmonic-overlap 6-string shapes (incl. Drop-D & Drop-C!)
    add_synth_track(
        "05_octave_heavy_6note", CHORDS_OCTAVE_HEAVY,
        staggers_ms=[0.0, 6.0, 0.0, 8.0], chord_dur=0.88, chord_step=1.18, seed=705,
        pickup_pos=0.20, pluck_pos=0.18, brightness=1.05, body_hpf_hz=45.0, noise_db=-58.0, hum_db=-66.0,
    )

    # 6. Soft -36 dBFS passive single-coil DI + weak fundamental + 60Hz hum
    add_synth_track(
        "06_passive_singlecoil_soft_6note", CHORDS_CLASSIC,
        staggers_ms=[6.0, 8.0, 0.0, 7.0], chord_dur=0.85, chord_step=1.15, seed=706,
        pickup_pos=0.11, pluck_pos=0.13, brightness=1.28, weak_fundamental=True,
        body_hpf_hz=100.0, noise_db=-64.0, hum_db=-56.0, scale_rms_db=-36.0,
    )

    # 7. Mild-to-medium overdrive/crunch 6-string chords
    add_synth_track(
        "07_crunch_overdrive_6note", CHORDS_ALT,
        staggers_ms=[5.0, 0.0, 6.0, 5.0], chord_dur=0.82, chord_step=1.12, seed=707,
        pickup_pos=0.15, pluck_pos=0.16, brightness=1.12, saturation=0.35, noise_db=-54.0, hum_db=-62.0,
    )

    # 8. Rapid 0 ms-gap back-to-back 6-string chord changes (brutal max-6 voice-stealing test!)
    prog = [
        CHORDS_CLASSIC[0], CHORDS_CLASSIC[3], CHORDS_CLASSIC[2], CHORDS_CLASSIC[5],
        CHORDS_CLASSIC[1], CHORDS_CLASSIC[2], CHORDS_CLASSIC[3], CHORDS_CLASSIC[0],
    ]
    add_synth_track(
        "08_back_to_back_changes_6note", prog,
        staggers_ms=[5.0, 6.0, 5.0, 6.0], chord_dur=0.58, chord_step=0.60, seed=708,
        pickup_pos=0.22, pluck_pos=0.18, brightness=1.02, noise_db=-58.0, hum_db=-66.0,
    )

    # 9 & 10. Real Electric DI Layered 6-String Chords (Fender Strat Neck SC & Ibanez Bridge HU)
    if idmt_dir is not None and idmt_dir.exists():
        for name, gfilt, rms_db, sd in (
            ("09_real_di_layered_strat_6note", "Fender Strat Clean Neck SC", -28.0, 709),
            ("10_real_di_layered_ibanez_6note", "Ibanez Power Strat Clean Bridge HU", -32.0, 710),
        ):
            res = _build_real_di_layered_track(idmt_dir, gfilt, CHORDS_CLASSIC, [0.0, 6.0, 10.0, 5.0], rms_db, sd)
            if res is not None:
                aud, gt = res
                gt["name"] = name
                gt["mode"] = "poly"
                wav_p = out_dir / f"{name}.wav"
                gt_p = out_dir / f"{name}.gt.json"
                save_wav(wav_p, aud, SR)
                gt_p.write_text(json.dumps(gt, indent=2))
                manifest.append({"name": name, "mode": "poly", "wav": wav_p.name, "gt": gt_p.name, "n_chords": len(gt["chord_events"])})

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Generated {len(manifest)} deterministic 6-notes-at-once stress tracks in {out_dir}")
    return manifest


def score_chord6_track(gt: Dict, preds: List[PredNote], onset_tol: float = 0.050, min_simul_overlap: float = 0.025) -> Dict:
    """
    Computes exact 6-notes-at-once chord completeness, simultaneous overlap, distinct MPE channels,
    per-string recall (0..5), and harmonic-overlap (+12/+19) recall!
    """
    ref_notes = gt["notes"]
    adj = [[] for _ in range(len(ref_notes))]
    for i, r in enumerate(ref_notes):
        r_on, r_m = float(r["onset"]), int(r["midi"])
        for j, p in enumerate(preds):
            if p.midi == r_m and abs(p.onset - r_on) <= onset_tol:
                adj[i].append(j)
    matched = _max_bipartite_matching(adj, len(preds))
    matched_ref = {i: preds[j] for i, j in matched}

    by_chord: Dict[int, List[Tuple[int, Dict]]] = {}
    for i, r in enumerate(ref_notes):
        cid = int(r.get("chord_id", 0))
        by_chord.setdefault(cid, []).append((i, r))

    n_chords = 0
    exact_6of6 = 0
    exact_6of6_simul = 0
    ge_5of6 = 0
    sum_hits = 0
    mpe_ch_counts = []
    str_hits = [0] * 6
    str_tot = [0] * 6
    harm_hits = harm_tot = nonharm_hits = nonharm_tot = 0

    for cid, items in sorted(by_chord.items()):
        if len(items) != 6:
            continue
        n_chords += 1
        midis_in_chord = sorted({int(r["midi"]) for _, r in items})
        matched_preds_c: List[PredNote] = []

        for idx, r in items:
            s_idx = int(r.get("string", 0))
            m = int(r["midi"])
            hit = idx in matched_ref
            if 0 <= s_idx < 6:
                str_tot[s_idx] += 1
                if hit:
                    str_hits[s_idx] += 1
            is_harm = any((m - lm) in (12, 19) for lm in midis_in_chord if lm < m)
            if is_harm:
                harm_tot += 1
                if hit:
                    harm_hits += 1
            else:
                nonharm_tot += 1
                if hit:
                    nonharm_hits += 1
            if hit:
                matched_preds_c.append(matched_ref[idx])

        k = len(matched_preds_c)
        sum_hits += k
        if k >= 5:
            ge_5of6 += 1
        if k == 6:
            exact_6of6 += 1
            # Check TRUE simultaneous overlap of all 6 matched predicted notes!
            ov_start = max(p.onset for p in matched_preds_c)
            ov_end = min(p.offset for p in matched_preds_c)
            if ov_end - ov_start >= min_simul_overlap:
                exact_6of6_simul += 1
            mpe_ch_counts.append(len({p.channel for p in matched_preds_c}))

    return {
        "n_chords": n_chords,
        "exact_6of6": exact_6of6,
        "exact_6of6_simul": exact_6of6_simul,
        "ge_5of6": ge_5of6,
        "mean_hits": sum_hits / max(1, n_chords),
        "mpe_6ch_rate": sum(1 for c in mpe_ch_counts if c == 6) / max(1, len(mpe_ch_counts)) if mpe_ch_counts else 0.0,
        "str_hits": str_hits,
        "str_tot": str_tot,
        "harm_hits": harm_hits,
        "harm_tot": harm_tot,
        "nonharm_hits": nonharm_hits,
        "nonharm_tot": nonharm_tot,
    }


def evaluate_chord6_cpp(
    cli_bin: Path,
    bench_dir: Path,
    gate_db: float = -56.0,
    sens: float = 0.50,
    min_midi: int = 36,
    extra_args: Optional[List[str]] = None,
) -> Dict:
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    track_metrics = []
    chord_stats = []
    rt_pcts = []

    print(f"\n{'=' * 106}")
    print(f" COMPILED C++ ENGINE ({cli_bin.name}) — 6-NOTES-AT-ONCE STRESS SUITE (gate={gate_db} dB)")
    print(f"{'=' * 106}")
    print(
        f"{'Track':<33} {'OnF1':>6} {'P':>5} {'R':>5} {'FrF1':>6} {'6/6Sim':>7} {'5+/6':>6} {'Avg/6':>6} {'MaxP':>4} {'LatMs':>6} {'CPU%':>6}"
    )
    print("-" * 106)

    for item in manifest:
        gt = json.loads((bench_dir / item["gt"]).read_text())
        cmd = [str(cli_bin), str(bench_dir / item["wav"]), "--gate-db", str(gate_db), "--sens", str(sens), "--min-midi", str(min_midi)]
        if extra_args:
            cmd.extend(extra_args)
        res = json.loads(subprocess.check_output(cmd, text=True))
        rt_pcts.append(float(res["rt_percent"]))
        preds = []
        for n in res["notes"]:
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
        tm = evaluate_track(item["name"], gt["notes"], preds, float(gt["duration"]))
        cs = score_chord6_track(gt, preds)
        from hex_string_audit import evaluate_hex_string_accuracy
        cs["hex"] = evaluate_hex_string_accuracy(gt["notes"], preds, source="chord6")
        track_metrics.append(tm)
        chord_stats.append(cs)

        pct6 = 100.0 * cs["exact_6of6_simul"] / max(1, cs["n_chords"])
        pct5 = 100.0 * cs["ge_5of6"] / max(1, cs["n_chords"])
        print(
            f"{item['name']:<33} {tm.onset_f1:6.3f} {tm.onset_precision:5.3f} {tm.onset_recall:5.3f} "
            f"{tm.frame_f1:6.3f} {cs['exact_6of6_simul']:2d}/{cs['n_chords']:<2d}({pct6:3.0f}%) "
            f"{pct5:5.0f}% {cs['mean_hits']:5.2f} {tm.max_polyphony:4d} {tm.median_latency_ms:6.1f} {float(res['rt_percent']):5.2f}%"
        )

    s = summarize_suite(track_metrics)
    tot_ch = sum(c["n_chords"] for c in chord_stats)
    tot_6 = sum(c["exact_6of6"] for c in chord_stats)
    tot_6sim = sum(c["exact_6of6_simul"] for c in chord_stats)
    tot_5 = sum(c["ge_5of6"] for c in chord_stats)
    avg_hits = sum(c["mean_hits"] * c["n_chords"] for c in chord_stats) / max(1, tot_ch)
    str_hits = [sum(c["str_hits"][k] for c in chord_stats) for k in range(6)]
    str_tot = [sum(c["str_tot"][k] for c in chord_stats) for k in range(6)]
    h_hits = sum(c["harm_hits"] for c in chord_stats)
    h_tot = sum(c["harm_tot"] for c in chord_stats)
    nh_hits = sum(c["nonharm_hits"] for c in chord_stats)
    nh_tot = sum(c["nonharm_tot"] for c in chord_stats)

    print("-" * 106)
    print(
        f"SUMMARY | Micro OnF1={s['micro_onset_f1']:.3f} (P={s['micro_onset_precision']:.3f}, R={s['micro_onset_recall']:.3f}) | "
        f"Frame F1={s['macro_frame_f1']:.3f} | OctErr={s['octave_error_rate']*100:.1f}% | "
        f"MaxPoly={s['max_polyphony']} | Stuck={s['stuck_notes']} | MedLat={s['median_latency_ms']:.1f}ms | CPU={np.mean(rt_pcts):.2f}%"
    )
    print(
        f"6-NOTE  | Exact 6/6 Simultaneous={tot_6sim}/{tot_ch} ({100.0*tot_6sim/max(1,tot_ch):.1f}%) | "
        f"6/6 Onset={tot_6}/{tot_ch} ({100.0*tot_6/max(1,tot_ch):.1f}%) | "
        f"5+/6={tot_5}/{tot_ch} ({100.0*tot_5/max(1,tot_ch):.1f}%) | Mean Notes/Chord={avg_hits:.2f}/6.00"
    )
    str_names = ("S1(E2)", "S2(A2)", "S3(D3)", "S4(G3)", "S5(B3)", "S6(E4)")
    print("STRINGS | " + " | ".join(f"{nm}:{str_hits[k]}/{str_tot[k]}({100.0*str_hits[k]/max(1,str_tot[k]):.1f}%)" for k, nm in enumerate(str_names)))
    print(
        f"OVERLAP | +12/+19 Chord Octaves/12ths={h_hits}/{h_tot} ({100.0*h_hits/max(1,h_tot):.1f}%) vs "
        f"Non-Harmonic Chord Tones={nh_hits}/{nh_tot} ({100.0*nh_hits/max(1,nh_tot):.1f}%)"
    )
    hx_tot = sum(c["hex"]["n_hex_eval"] for c in chord_stats)
    hx_ok = sum(round(c["hex"]["hex_string_acc"] * c["hex"]["n_hex_eval"]) for c in chord_stats)
    hx_amb_t = sum(c["hex"]["n_ambig_eval"] for c in chord_stats)
    hx_amb_o = sum(round(c["hex"]["ambig_string_acc"] * c["hex"]["n_ambig_eval"]) for c in chord_stats)
    if hx_tot > 0:
        print(
            f"HEX-STR | C++ Virtual Hex 6-String Acc={100.0*hx_ok/hx_tot:.1f}% ({hx_ok}/{hx_tot}) | "
            f"Ambiguous={100.0*hx_amb_o/max(1,hx_amb_t):.1f}% ({hx_amb_o}/{hx_amb_t})"
        )
    print("=" * 106)

    return {
        **s,
        "avg_cpu_rt_percent": float(np.mean(rt_pcts)),
        "total_6note_chords": tot_ch,
        "exact_6of6_simul": tot_6sim,
        "exact_6of6_simul_pct": round(100.0 * tot_6sim / max(1, tot_ch), 2),
        "exact_6of6_onset_pct": round(100.0 * tot_6 / max(1, tot_ch), 2),
        "ge_5of6_pct": round(100.0 * tot_5 / max(1, tot_ch), 2),
        "mean_notes_per_chord": round(avg_hits, 3),
        "per_string_recall": {str_names[k]: round(str_hits[k] / max(1, str_tot[k]), 4) for k in range(6)},
        "harm_overlap_recall": round(h_hits / max(1, h_tot), 4),
        "nonharm_recall": round(nh_hits / max(1, nh_tot), 4),
    }


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Generate & evaluate 6-Notes-At-Once stress benchmark")
    ap.add_argument("--generate", action="store_true", help="(Re)generate data/chord6_bench WAVs + GT")
    ap.add_argument("--eval-cpp", action="store_true", help="Evaluate compiled C++ FretMIDIBenchCLI")
    ap.add_argument("--gate-db", type=float, default=-56.0)
    ap.add_argument("--sens", type=float, default=0.50)
    ap.add_argument("--studio", action="store_true", help="Enable Studio (+11.6ms) 2-hop lookahead mode")
    ap.add_argument("--out-json", type=str, default=str(root / "data" / "chord6_v6_baseline.json"))
    args = ap.parse_args()

    bench_dir = root / "data" / "chord6_bench"
    if args.generate or not (bench_dir / "manifest.json").exists():
        generate_chord6_suite(bench_dir, idmt_dir=root / "data" / "idmt_guitar")

    if args.eval_cpp or not args.generate:
        cli = root / "build" / "FretMIDIBenchCLI"
        if not cli.exists():
            print(f"Missing C++ CLI binary at {cli}", file=sys.stderr)
            sys.exit(1)
        summary = evaluate_chord6_cpp(cli, bench_dir, gate_db=args.gate_db, sens=args.sens, extra_args=(["--studio"] if args.studio else None))
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
        print(f"Saved chord6 baseline summary -> {args.out_json}")


if __name__ == "__main__":
    main()

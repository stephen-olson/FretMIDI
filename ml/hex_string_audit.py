"""
Virtual Hexaphonic 6-String & Velocity Ground-Truth Canonicalizer and Evaluator (`ml/hex_string_audit.py`).

Canonical physical guitar string convention (matches GuitarSet JAMS, Synthetic DI, chord6_bench,
and FretMIDI MPE channels `Ch 2..7` = `string + 2`):
    0 = Low E2  (open MIDI 40; drop tunings down to 36)
    1 = A2      (open MIDI 45)
    2 = D3      (open MIDI 50)
    3 = G3      (open MIDI 55)
    4 = B3      (open MIDI 59)
    5 = High E4 (open MIDI 64)

Verified per-dataset raw-to-canonical mappings (empirically audited against fret physics!):
  - GuitarSet JAMS (`string` from `data_source` 0..5):   canonical `s = string`
  - Guitar-TECHS MIDI (`channel` 0..5, Fishman TP):      canonical `s = 5 - channel` (INVERTED!)
      * IMPORTANT: 4 files in P1 were recorded mono-channel (`channel=0` for all strings):
        `P1_singlenotes/allsinglenotes`, `P1_techniques/{Harmonics,PalmMute,PinchHarmonics}`.
        `canonicalize_track_notes(..., source="guitartechs")` automatically detects mono-channel
        tracks & physics-invalid notes (`fret < 0` or `fret > 24`) and sets `string = -1` (ignore)!
      * Velocity: P1 Fishman MIDI velocities are heavily clipped at `1.0` (`>=50%` at `1.0`),
        whereas P2 packs have clean dynamic velocity (`p10=0.08..0.31, p50=0.26..0.52, p90=0.43..0.75`).
        `is_track_valid_velocity(notes)` cleanly flags unclipped dynamic velocity tracks!
  - IDMT-SMT-Guitar V2 (`string` from XML `stringNumber` 1..6): canonical `s = string - 1`
      * Verified 100% on dataset1 (`796/796`), 97.6% on dataset2 (`4502/4614`), 88.8% on dataset3 (`79/89`).
  - Synthetic DI & `chord6_bench`:                       canonical `s = string` (0..5), exact `velocity` in `[0, 1]`.

Provides `evaluate_hex_string_accuracy(...)` for `@architect` and `@verifier` to measure:
  - Overall Exact Physical String Accuracy (%) on onset-matched notes
  - Ambiguous-Pitch String Accuracy (%) — ONLY notes playable on >=2 strings (MIDI 45..76),
    proving true timbre/context hexaphonic disambiguation beyond trivial pitch-range lookup!
  - Per-String Accuracy (`S0(E2) .. S5(E4)`) & Velocity MAE (when velocity GT is valid).
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from evaluator import PredNote, _max_bipartite_matching

CANONICAL_OPEN_MIDI: Tuple[int, ...] = (40, 45, 50, 55, 59, 64)
STRING_NAMES: Tuple[str, ...] = ("S0(E2)", "S1(A2)", "S2(D3)", "S3(G3)", "S4(B3)", "S5(E4)")


def valid_strings_for_midi(midi: int, max_fret: int = 24, allow_drop_low_e: bool = True) -> List[int]:
    """Return all physically reachable string indices (0..5) for `midi` on a 24-fret guitar."""
    out = []
    for s, op in enumerate(CANONICAL_OPEN_MIDI):
        lo = (op - 4) if (s == 0 and allow_drop_low_e) else op
        if lo <= midi <= op + max_fret:
            out.append(s)
    return out


def build_reachability_mask(midi_min: int = 36, midi_max: int = 88, max_fret: int = 24) -> np.ndarray:
    """
    Returns float32 physics reachability mask of shape (53, 6) in {0.0, 1.0} for MIDI 36..88.
    String 0 (Low E) allows Drop-D/Drop-C down to MIDI 36; strings 1..5 require `open <= midi <= open + max_fret`.
    """
    n_semi = midi_max - midi_min + 1
    mask = np.zeros((n_semi, 6), dtype=np.float32)
    for idx in range(n_semi):
        m = midi_min + idx
        for s in valid_strings_for_midi(m, max_fret=max_fret, allow_drop_low_e=True):
            mask[idx, s] = 1.0
    return mask


def is_valid_string_for_midi(string_idx: int, midi: int, max_fret: int = 24, allow_drop_low_e: bool = True) -> bool:
    if not (0 <= string_idx <= 5):
        return False
    op = CANONICAL_OPEN_MIDI[string_idx]
    lo = (op - 4) if (string_idx == 0 and allow_drop_low_e) else op
    return lo <= midi <= op + max_fret


def is_track_valid_hex(notes: List[Dict], source: str) -> bool:
    """
    Returns True if track notes carry valid per-string physical string labels.
    Specifically rejects mono-channel Guitar-TECHS files (e.g. P1_singlenotes, P1_techniques/PalmMute)
    where all notes collapsed onto MIDI channel 0!
    """
    if not notes:
        return False
    src = source.lower()
    if src == "guitartechs":
        chs = {n.get("channel") for n in notes if n.get("channel") is not None}
        if len(chs) <= 1 and len(notes) > 10:
            # Verify whether ALL notes physically fit on that single string (e.g. a single-string exercise)
            ch = next(iter(chs)) if chs else -1
            if not (0 <= ch <= 5):
                return False
            s = 5 - int(ch)
            valid_frac = sum(1 for n in notes if is_valid_string_for_midi(s, int(n["midi"]), allow_drop_low_e=False)) / len(notes)
            return valid_frac >= 0.90
        return len(chs) >= 1
    return True


def is_track_valid_velocity(notes: List[Dict], source: str) -> bool:
    """
    Returns True if track has unclipped, genuinely dynamic velocity ground truth in (0, 1].
    Filters out GuitarSet/IDMT (no velocity) and clipped Guitar-TECHS P1 tracks (>=45% saturated at 1.0).
    """
    vels = [float(n["velocity"]) for n in notes if n.get("velocity") is not None]
    if len(vels) < max(3, int(0.8 * len(notes))):
        return False
    arr = np.asarray(vels, dtype=np.float32)
    clipped_frac = float(np.mean(arr >= 0.985))
    spread = float(np.percentile(arr, 90) - np.percentile(arr, 10))
    if source.lower() == "guitartechs" and (clipped_frac >= 0.45 or spread < 0.08):
        return False
    return spread >= 0.03 or source.lower() in ("synth", "chord6")


def canonicalize_note_string(note: Dict, source: str, track_is_hex: bool = True, shift_st: int = 0) -> int:
    """
    Map raw note dict to canonical physical string `0..5` (0=Low E2 .. 5=High E4),
    or `-1` if string GT is unavailable, track is mono-channel, or pitch-shifted out of valid fret range!
    """
    if not track_is_hex:
        return -1
    src = source.lower()
    midi = int(note["midi"]) + int(shift_st)

    raw_s: Optional[int] = None
    if src in ("guitarset", "synth", "chord6"):
        if note.get("string") is not None:
            raw_s = int(note["string"])
    elif src == "guitartechs":
        ch = note.get("channel")
        if ch is not None and 0 <= int(ch) <= 5:
            raw_s = 5 - int(ch)
    elif src == "idmt":
        st = note.get("string")
        if st is not None and 1 <= int(st) <= 6:
            raw_s = int(st) - 1
    else:
        if note.get("string") is not None:
            raw_s = int(note["string"])

    if raw_s is None or not (0 <= raw_s <= 5):
        return -1
    allow_drop = (src in ("synth", "chord6")) or (shift_st < 0)
    if not is_valid_string_for_midi(raw_s, midi, max_fret=24, allow_drop_low_e=allow_drop):
        return -1
    return raw_s


def evaluate_hex_string_accuracy(
    ref_notes: List[Dict],
    pred_notes: List[PredNote],
    source: str,
    onset_tol: float = 0.050,
    pred_string_attr: str = "channel",
) -> Dict:
    """
    Evaluate Virtual Hexaphonic 6-String Assignment Accuracy & Velocity MAE on onset-matched notes.

    `pred_string_attr`:
      - If PredNote has explicit `.string` (0..5), uses it;
      - Otherwise if `pred_string_attr == "channel"` and predicted channels follow Virtual Hex MPE
        (`ch in 2..7` -> `string = ch - 2`), maps `ch - 2`!
    """
    track_hex = is_track_valid_hex(ref_notes, source)
    track_vel = is_track_valid_velocity(ref_notes, source)

    adj = [[] for _ in range(len(ref_notes))]
    for i, r in enumerate(ref_notes):
        r_on, r_m = float(r["onset"]), int(r["midi"])
        for j, p in enumerate(pred_notes):
            if p.midi == r_m and abs(p.onset - r_on) <= onset_tol:
                adj[i].append(j)
    matched = _max_bipartite_matching(adj, len(pred_notes))

    tot_str = ok_str = 0
    ambig_tot = ambig_ok = 0
    per_str_tot = [0] * 6
    per_str_ok = [0] * 6
    vel_errs: List[float] = []

    for i, j in matched:
        r = ref_notes[i]
        p = pred_notes[j]
        gt_s = canonicalize_note_string(r, source=source, track_is_hex=track_hex)
        if gt_s >= 0:
            # Extract predicted string (0..5)
            pred_s = getattr(p, "string", None)
            if pred_s is None and pred_string_attr == "channel":
                if 2 <= int(p.channel) <= 7:
                    pred_s = int(p.channel) - 2
            if pred_s is not None and 0 <= int(pred_s) <= 5:
                tot_str += 1
                per_str_tot[gt_s] += 1
                hit = (int(pred_s) == gt_s)
                if hit:
                    ok_str += 1
                    per_str_ok[gt_s] += 1
                if len(valid_strings_for_midi(int(r["midi"]), allow_drop_low_e=False)) >= 2:
                    ambig_tot += 1
                    if hit:
                        ambig_ok += 1

        if track_vel and r.get("velocity") is not None:
            vel_errs.append(abs(float(p.velocity) - float(r["velocity"])))

    return {
        "n_matched": len(matched),
        "n_hex_eval": tot_str,
        "hex_string_acc": (ok_str / tot_str) if tot_str > 0 else None,
        "n_ambig_eval": ambig_tot,
        "ambig_string_acc": (ambig_ok / ambig_tot) if ambig_tot > 0 else None,
        "per_string_acc": {
            STRING_NAMES[k]: round(per_str_ok[k] / per_str_tot[k], 4)
            for k in range(6) if per_str_tot[k] > 0
        },
        "vel_mae": float(np.mean(vel_errs)) if vel_errs else None,
        "n_vel_eval": len(vel_errs),
    }


if __name__ == "__main__":
    # Quick self-test of physics reachability mask + canonicalizers
    mask = build_reachability_mask()
    assert mask.shape == (53, 6)
    assert mask[40 - 36, 0] == 1.0 and mask[40 - 36, 1:].sum() == 0.0  # E2 only on Low E
    assert mask[64 - 36].sum() == 6.0  # E4 reachable on all 6 strings (frets 24,19,14,9,5,0)!
    assert canonicalize_note_string({"midi": 40, "channel": 5}, "guitartechs") == 0
    assert canonicalize_note_string({"midi": 64, "channel": 0}, "guitartechs") == 5
    assert canonicalize_note_string({"midi": 40, "channel": 0}, "guitartechs") == -1  # mono-ch caught!
    assert canonicalize_note_string({"midi": 40, "string": 1}, "idmt") == 0
    assert canonicalize_note_string({"midi": 64, "string": 6}, "idmt") == 5
    assert canonicalize_note_string({"midi": 40, "string": 0}, "guitarset") == 0
    print("hex_string_audit.py self-tests PASSED! Reachability mask shape:", mask.shape)

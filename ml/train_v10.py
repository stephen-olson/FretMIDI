"""
FretMIDI v10 ("Studio Pro / Hyper-Hex") — Multi-Dataset 7-Head Causal Trainer
==============================================================================
Trains CausalGuitarNetV10 (arch_version=9, c_fine=64, c_semi=128, 1.67M params, 7 heads)
on ALL 6 strict zero-leakage real-guitar training sources:
  1. EGDB Train (clips 1..195 x DI + Ftwin + Marshall = 585 real electric tracks, ~30k exact 6-string + vel notes!)
  2. EGFxSet (1,380 real 22-fret Fender Stratocaster clips across all 5 pickups x Clean + BluesDriver -> RealDISingleNoteBank!)
  3. GAPS v1.1 (64 diverse real solo guitar performances, 26,087 real polyphonic aligned notes!)
  4. GuitarSet Train (Players 00..03, 240 real acoustic tracks w/ exact 6-string labels)
  5. Guitar-TECHS Train (P1 + P2, 92 real electric DI + micamp tracks w/ exact 6-string, vel & PalmMute labels)
  6. IDMT-SMT-Guitar Train (592 electric/acoustic tracks w/ exact string + HA/SL/MU/NO articulation labels)

STRICT ZERO TEST LEAKAGE:
  - GuitarSet Player 05 (60 tracks): NEVER touched!
  - Guitar-TECHS P3_music (12 tracks): NEVER touched!
  - EGDB clips 216..240 (25 tracks): NEVER touched!
"""

from __future__ import annotations
import argparse
import copy
import gc
import json
import math
import queue
import threading
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend import CausalFrontendV6, SR, HOP, MIDI_MIN, MIDI_MAX, N_SEMITONES, N_BINS
from model import build_model, count_params
from dataset_guitarset import get_guitarset_splits
from dataset_idmt import IdmtGuitarCache
from synth_guitar import load_wav
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, summarize_suite
from hex_string_audit import evaluate_hex_string_accuracy, is_track_valid_hex, is_track_valid_velocity
import train as base_train

ROOT = Path(__file__).resolve().parent.parent


def _load_wav_int16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == SR and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).copy()


class EgdbCache:
    """Strict clip-disjoint EGDB loader (Train 1..195, Val 196..215, Test 216..240)."""

    def __init__(self, egdb_dir: Path, split: str = "train"):
        self.items: List[Dict] = []
        lbl_dir = egdb_dir / "labels"
        if split == "train":
            id_lo, id_hi = 1, 195
            packs = [("DI", "audio_DI_22k"), ("Ftwin", "audio_Ftwin_22k"), ("Marshall", "audio_Marshall_22k")]
        elif split == "val":
            id_lo, id_hi = 196, 215
            packs = [("DI", "audio_DI_22k")]
        elif split == "test":
            id_lo, id_hi = 216, 240
            packs = [("DI", "audio_DI_22k")]
        else:
            raise ValueError(split)

        n_aligned_fix = 0
        from dataset_guitartechs import estimate_midi_offset_sec

        def _onset_rms_jump(aud_f32: np.ndarray, nts: List[Dict], shift_s: float = 0.0) -> float:
            win = int(0.025 * SR)
            n_s = len(aud_f32)
            jumps = []
            for nt in nts:
                t = float(nt["onset"]) + shift_s
                i0 = int(round(t * SR))
                if i0 < win or i0 + win >= n_s:
                    continue
                pre = float(np.sqrt(np.mean(aud_f32[i0 - win : i0] ** 2) + 1e-10))
                post = float(np.sqrt(np.mean(aud_f32[i0 : i0 + win] ** 2) + 1e-10))
                jumps.append(max(0.0, post - pre))
            return float(np.mean(jumps)) if jumps else 0.0

        for jp in sorted(lbl_dir.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 9999):
            if not jp.stem.isdigit():
                continue
            cid = int(jp.stem)
            if not (id_lo <= cid <= id_hi):
                continue
            if split == "train":
                assert cid <= 195, f"EGDB LEAKAGE: {cid}"
            elif split == "val":
                assert 196 <= cid <= 215, f"EGDB VAL LEAKAGE: {cid}"
            rec = json.loads(jp.read_text())
            notes = rec.get("notes", [])
            if not notes:
                continue
            # Waveform-verified alignment rescue ONLY on split == "train" (never touches val or test!)
            if split == "train":
                wp_di = egdb_dir / "audio_DI_22k" / f"{cid}.wav"
                if wp_di.exists():
                    aud_di = _load_wav_int16(wp_di).astype(np.float32) / 32768.0
                    sh, z = estimate_midi_offset_sec(aud_di, notes, sr=SR, max_shift_sec=0.15)
                    if z >= 4.8 and 0.018 <= abs(sh) <= 0.145:
                        j_before = _onset_rms_jump(aud_di, notes, 0.0)
                        j_after = _onset_rms_jump(aud_di, notes, sh)
                        if j_after > j_before * 1.15 and j_after > 0.004:
                            dur_di = len(aud_di) / float(SR)
                            notes = [
                                dict(nt, onset=max(0.0, float(nt["onset"]) + sh), offset=min(dur_di, max(0.01, float(nt["offset"]) + sh)))
                                for nt in notes
                                if float(nt["offset"]) + sh > 0.01 and float(nt["onset"]) + sh < dur_di - 0.01
                            ]
                            n_aligned_fix += 1
            has_vel_dyn = len({round(float(n.get("velocity", 0.5)), 2) for n in notes}) >= 4
            for ptag, sub in packs:
                wp = egdb_dir / sub / f"{cid}.wav"
                if not wp.exists():
                    continue
                pcm16 = _load_wav_int16(wp)
                dur = len(pcm16) / float(SR)
                self.items.append({
                    "name": f"egdb_{ptag}_{cid}",
                    "clip_id": cid,
                    "tone": ptag,
                    "pcm16": pcm16,
                    "duration": dur,
                    "notes": notes,
                    "source": "egdb",
                    "valid_hex": True,
                    "valid_vel": has_vel_dyn,
                    "is_electric": True,
                })
        n_notes = sum(len(it["notes"]) for it in self.items)
        fix_str = f", fixed {n_aligned_fix} misaligned train clips" if n_aligned_fix else ""
        print(f"EGDB [{split:5s}]: {len(self.items)} tracks ({n_notes:,} aligned notes, exact 6-string tagged!{fix_str})", flush=True)


class GapsCache:
    """GAPS v1.1 diverse real human solo guitar performances (compact int16 in RAM)."""

    def __init__(self, gaps_dir: Path):
        self.items: List[Dict] = []
        for jp in sorted((gaps_dir / "labels").glob("*.json")):
            rec = json.loads(jp.read_text())
            wp = gaps_dir / "audio_22k" / f"{rec['id']}.wav"
            if not wp.exists() or len(rec.get("notes", [])) < 8:
                continue
            pcm16 = _load_wav_int16(wp)
            self.items.append({
                "name": f"gaps_{rec['id']}",
                "pcm16": pcm16,
                "duration": len(pcm16) / float(SR),
                "notes": rec["notes"],
                "source": "gaps",
                "valid_hex": False,
                "valid_vel": False,
                "is_electric": False,
            })
        n_notes = sum(len(it["notes"]) for it in self.items)
        print(f"GAPS v1.1 [train]: {len(self.items)} diverse solo performances ({n_notes:,} aligned notes)", flush=True)


def augment_bank_with_egfxset(bank: base_train.RealDISingleNoteBank, egfx_dir: Path) -> int:
    """Inject all 1,380 verified 5-pickup Fender Stratocaster Clean + BluesDriver clips into RealDISingleNoteBank!"""
    man_p = egfx_dir / "manifest.json"
    if not man_p.exists():
        return 0
    recs = json.loads(man_p.read_text())
    added = 0
    for r in recs:
        wp = egfx_dir / r["wav"]
        if not wp.exists():
            continue
        m = int(r["midi"])
        s = int(r["string"])
        if not (MIDI_MIN <= m <= MIDI_MAX and 0 <= s <= 5):
            continue
        audio = _load_wav_int16(wp).astype(np.float32) / 32768.0
        # RMS-normalize active portion to 0.14 matching RealDISingleNoteBank._extract_note_clip
        seg = audio[: int(1.25 * SR)]
        if len(seg) < int(0.24 * SR):
            continue
        act_rms = float(np.sqrt(np.mean(seg[: int(0.4 * SR)] ** 2) + 1e-10))
        if act_rms < 1e-4:
            continue
        seg = np.clip(seg * (0.14 / act_rms), -0.98, 0.98).astype(np.float32)
        bank.by_midi.setdefault(m, []).append(seg)
        bank.by_midi_str.setdefault((m, s), []).append(seg)
        added += 1
    bank.available_midis = sorted(bank.by_midi.keys())
    print(
        f"EGFxSet Stratocaster injected into RealDISingleNoteBank: +{added} clips across 5 pickups "
        f"-> total {len(bank.by_midi_str)} (midi,str) pairs, {len(bank.available_midis)} MIDI pitches!",
        flush=True,
    )
    return added


def _note_articulation_class(note: Dict, item_name: str, source: str) -> int:
    """
    Map real/synthetic playing style labels to 4-class articulation ID:
      0 = Normal Pick/Pluck, 1 = Hammer-On/Pull-Off, 2 = Slide, 3 = Palm-Mute, -1 = Unknown (masked)
    """
    if "artic_cls" in note:
        return int(note["artic_cls"])
    if source == "idmt":
        ex = str(note.get("expression", "NO")).upper()
        xc = str(note.get("excitation", "PK")).upper()
        if ex == "HA":
            return 1
        if ex == "SL":
            return 2
        if xc == "MU":
            return 3
        if ex == "NO" and xc in ("PK", "FS"):
            return 0
        return -1
    if source == "guitartechs":
        nl = item_name.lower()
        if "palmmute" in nl:
            return 3
        if "chords" in nl or "singlenotes" in nl or "scales" in nl:
            return 0
        return -1
    if source == "synth":
        if note.get("palm_mute", False):
            return 3
        if note.get("legato", False):
            return 1
        return 0
    if source == "egdb" or source == "chord6_bank":
        return 0
    return -1


def sample_compact_real_chunk(
    item: Dict,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
    is_electric_di: bool,
    pitch_shift_aug: bool = True,
) -> Tuple[np.ndarray, List[Dict]]:
    """Fast int16-backed chunk sampler with rate-accurate pitch-shift & physical timbre preservation."""
    pcm16 = item["pcm16"]
    audio_full = pcm16.astype(np.float32) / 32768.0
    notes = item["notes"]
    source = item["source"]
    valid_hex = bool(item.get("valid_hex", False))
    valid_vel = bool(item.get("valid_vel", False))

    shift_st = 0
    if pitch_shift_aug and rng.random() < 0.30:
        shift_st = int(rng.choice([-4, -3, -2, -1, -1, 1, 1, 2, 3]))
    rate = 2.0 ** (shift_st / 12.0)
    src_needed = int(math.ceil(chunk_samples * rate)) + 4

    if len(audio_full) <= src_needed:
        t0 = 0.0
        raw_seg = np.pad(audio_full, (0, max(0, src_needed - len(audio_full))))
    else:
        if notes and rng.random() < 0.82:
            anchor = notes[int(rng.integers(0, len(notes)))]
            t_anchor = max(0.0, float(anchor["onset"]) - float(rng.uniform(0.05, chunk_sec * 0.58 * rate)))
            start_s = int(np.clip(round(t_anchor * SR), 0, max(0, len(audio_full) - src_needed)))
        else:
            start_s = int(rng.integers(0, len(audio_full) - src_needed))
        raw_seg = audio_full[start_s : start_s + src_needed]
        t0 = start_s / float(SR)

    if shift_st != 0:
        seg = base_train.resample_pitch_shift(raw_seg, chunk_samples, rate)
    else:
        seg = raw_seg[:chunk_samples].copy()

    lead_sil_sec = 0.0
    if rng.random() < 0.14:
        lead_sil_samples = int(rng.integers(int(0.06 * SR), int(0.30 * SR)))
        lead_sil_sec = lead_sil_samples / float(SR)
        seg = np.concatenate([np.zeros(lead_sil_samples, dtype=np.float32), seg[:-lead_sil_samples]])

    pt_prob = 0.48 if shift_st == 0 else 0.20
    seg = base_train.augment_guitar_audio(
        seg, rng, is_electric_di=is_electric_di, v6_physics=True, preserve_timbre_prob=pt_prob,
    )

    # Clip & rate-shift notes into [lead_sil_sec, chunk_sec]
    out_notes: List[Dict] = []
    for n in notes:
        m = int(n["midi"]) + shift_st
        if not (MIDI_MIN <= m <= MIDI_MAX):
            continue
        on_s = (float(n["onset"]) - t0) / rate + lead_sil_sec
        off_s = (float(n["offset"]) - t0) / rate + lead_sil_sec
        if off_s <= lead_sil_sec + 0.015 or on_s >= chunk_sec - 0.015:
            continue
        trunc_start = bool(on_s < lead_sil_sec - 0.005)
        cs = -1
        if valid_hex and shift_st == 0 and "string" in n:
            cs = int(n["string"])
        out_notes.append({
            "onset": max(lead_sil_sec, on_s),
            "offset": min(chunk_sec, off_s),
            "midi": m,
            "truncated_start": trunc_start,
            "canonical_string": cs,
            "canonical_vel": float(n["velocity"]) if (valid_vel and "velocity" in n) else None,
            "artic_cls": _note_articulation_class(n, item["name"], source),
        })
    return seg, out_notes


def synthesize_fast_electric_phrase(
    bank: base_train.RealDISingleNoteBank,
    rng: np.random.Generator,
    chunk_samples: int,
    chunk_sec: float,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Directly attacks the P3_music real-electric recall & high-fret string-ID gap!
    Builds rapid real-pickup electric single-note/dyad/high-fret runs (frets 0..20 across all 5 Strat pickups + P1/P2)
    with realistic legato/soft attacks, passive single-coil levels, and exact physical string tags!
    """
    audio = np.zeros(chunk_samples, dtype=np.float32)
    notes: List[Dict] = []
    # Pick a realistic 4-fret hand box anywhere on the neck (0..16!)
    hand_pos = int(rng.integers(0, 16))
    open_m = [40, 45, 50, 55, 59, 64]
    box_pairs = []
    for s in range(6):
        for df in range(5):
            fr = hand_pos + df
            m = open_m[s] + fr
            if (m, s) in bank.by_midi_str:
                box_pairs.append((m, s))
    if len(box_pairs) < 4:
        box_pairs = list(bank.by_midi_str.keys())

    t = float(rng.uniform(0.04, 0.14))
    step_sec = float(rng.uniform(0.085, 0.185))
    cur_idx = int(rng.integers(0, len(box_pairs)))
    is_quiet_passive = bool(rng.random() < 0.50)

    while t < chunk_sec - 0.10:
        # 25% dyad / power chord, 75% rapid melodic lead run
        n_sim = 2 if (rng.random() < 0.25) else 1
        chosen = []
        used_s = set()
        for k in range(n_sim):
            if k == 0:
                cur_idx = int(np.clip(cur_idx + int(rng.choice([-2, -1, 0, 1, 2])), 0, len(box_pairs) - 1))
                cand = box_pairs[cur_idx]
            else:
                alts = [p for p in box_pairs if p[1] not in used_s and p[0] != chosen[0][0]]
                if not alts:
                    break
                cand = alts[int(rng.integers(0, len(alts)))]
            chosen.append(cand)
            used_s.add(cand[1])

        dur = float(rng.uniform(step_sec * 0.75, min(0.45, step_sec * 1.45)))
        is_soft_legato = bool(n_sim == 1 and len(notes) > 0 and rng.random() < 0.35)
        for m, s in chosen:
            clips = bank.by_midi_str[(m, s)]
            clip = clips[int(rng.integers(0, len(clips)))].copy()
            i0 = int(round(t * SR))
            n_len = min(len(clip), int(round(dur * SR)), chunk_samples - i0)
            if n_len < int(0.06 * SR):
                continue
            seg = clip[:n_len].copy()
            if is_soft_legato:
                # Soft hammer-on / pull-off envelope (gentler attack, slightly softer body!)
                fade_in = min(n_len, int(0.018 * SR))
                seg[:fade_in] *= np.linspace(0.15, 1.0, fade_in, dtype=np.float32)
                vel = float(rng.uniform(0.28, 0.62))
                artic = 1
            else:
                vel = float(rng.uniform(0.45, 0.92))
                artic = 0
            # Clean release fade
            fade_out = min(n_len, int(0.025 * SR))
            seg[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
            audio[i0: i0 + n_len] += seg * (vel * (0.42 if is_quiet_passive else 0.78))
            notes.append({
                "onset": t,
                "offset": min(chunk_sec, t + n_len / float(SR)),
                "midi": int(m),
                "truncated_start": False,
                "canonical_string": int(s),
                "canonical_vel": vel,
                "artic_cls": artic,
            })
        t += step_sec * float(rng.uniform(0.85, 1.15))

    peak = float(np.max(np.abs(audio)))
    if peak > 0.92:
        audio *= 0.92 / peak
    audio = base_train.augment_guitar_audio(audio, rng, is_electric_di=True, v6_physics=True)
    return audio, notes


def build_artic_target(notes: List[Dict], n_frames: int) -> np.ndarray:
    """Build (T, 53) int64 articulation target (-1 masked, 0=Norm, 1=HO/PO, 2=Slide, 3=Palm-Mute)."""
    hop_sec = float(HOP) / float(SR)
    tgt = np.full((n_frames, N_SEMITONES), -1, dtype=np.int64)
    for n in notes:
        ac = int(n.get("artic_cls", -1))
        if ac < 0 or ac > 3:
            continue
        m = int(n["midi"])
        if not (MIDI_MIN <= m <= MIDI_MAX):
            continue
        s = m - MIDI_MIN
        f0 = max(0, int(round(float(n["onset"]) / hop_sec)))
        f1 = min(n_frames, max(f0 + 2, int(round(float(n["offset"]) / hop_sec))))
        tgt[f0:f1, s] = ac
    return tgt


def sample_v10_batch(
    fe: CausalFrontendV6,
    rng: np.random.Generator,
    batch_size: int,
    chunk_frames: int,
    egdb_train: EgdbCache,
    gaps_train: GapsCache,
    gs_train: base_train.GuitarSetCache,
    gt_train: base_train.GuitarTechsCache,
    idmt_train: IdmtGuitarCache,
    chord6_bank: base_train.RealDISingleNoteBank,
    c2_precision: bool = False,
    c4_apex: bool = False,
    gt_probs: Optional[np.ndarray] = None,
    idmt_probs: Optional[np.ndarray] = None,
    mixup_pool: Optional[List[Dict]] = None,
    mixup_probs: Optional[np.ndarray] = None,
):
    chunk_samples = chunk_frames * HOP
    chunk_sec = chunk_samples / float(SR)

    xs, rmss, fts, ots, cts, cms, offs, strs, vels, vms, arts = [], [], [], [], [], [], [], [], [], [], []

    # Exact v10 multi-dataset mix probabilities
    if c4_apex:
        # Cycle 4 Apex Mastery: brings back v9's full 6-chord + poly-electric-mixup + quiet passive DI phrase
        # + silence/hum hard negatives ON TOP of v10's 3x bigger 7-head EGDB/EGFxSet/GAPS brain!
        sources = ["egdb", "chord6_real", "elec_phrase", "poly_mixup", "guitartechs", "guitarset", "gaps", "idmt", "synth", "silence"]
        probs   = [0.16,   0.22,          0.11,          0.12,         0.14,          0.10,        0.04,   0.04,   0.04,    0.03]
    else:
        sources = ["egdb", "chord6_real", "fast_elec", "guitartechs", "guitarset", "gaps", "idmt", "synth"]
        probs = [0.24, 0.14, 0.08, 0.17, 0.14, 0.10, 0.08, 0.05]  # sum=1.00
        if c2_precision:
            probs = [0.28, 0.16, 0.12, 0.16, 0.12, 0.06, 0.05, 0.05]

    for _ in range(batch_size):
        pick = str(rng.choice(sources, p=probs))
        contours = None
        if pick == "silence":
            t_arr = np.arange(chunk_samples, dtype=np.float32) / float(SR)
            audio = np.zeros(chunk_samples, dtype=np.float32)
            if rng.random() < 0.85:
                audio += rng.standard_normal(chunk_samples).astype(np.float32) * (10.0 ** (float(rng.uniform(-68.0, -43.0)) / 20.0))
            if rng.random() < 0.70:
                h_amp = 10.0 ** (float(rng.uniform(-68.0, -44.0)) / 20.0)
                f0_h = 50.0 if rng.random() < 0.3 else 60.0
                phi = float(rng.uniform(0.0, 2.0 * math.pi))
                audio += h_amp * (np.sin(2.0 * math.pi * f0_h * t_arr + phi) + 0.5 * np.sin(4.0 * math.pi * f0_h * t_arr + 2.0 * phi) + 0.25 * np.sin(6.0 * math.pi * f0_h * t_arr + 3.0 * phi)).astype(np.float32)
            audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
            notes = []
            contours = []
        elif pick == "egdb" and egdb_train.items:
            it = egdb_train.items[int(rng.integers(0, len(egdb_train.items)))]
            audio, notes = sample_compact_real_chunk(it, rng, chunk_samples, chunk_sec, is_electric_di=True, pitch_shift_aug=True)
        elif pick == "chord6_real":
            audio, notes, contours = base_train._sample_real_di_6chord(
                chord6_bank, rng, chunk_samples, chunk_sec, c4_hard=True,
            )
            for n in notes:
                n["artic_cls"] = 0
        elif pick == "elec_phrase":
            if rng.random() < 0.65:
                audio, notes, contours = base_train._sample_real_di_electric_phrase(chord6_bank, rng, chunk_samples, chunk_sec)
                for n in notes:
                    n["artic_cls"] = 0
            else:
                audio, notes = synthesize_fast_electric_phrase(chord6_bank, rng, chunk_samples, chunk_sec)
        elif pick == "poly_mixup" and mixup_pool:
            audio, notes, contours = base_train._sample_poly_electric_mixup(
                mixup_pool, mixup_probs, rng, chunk_samples, chunk_sec, pitch_shift_aug=True,
            )
            for n in notes:
                n["artic_cls"] = -1
        elif pick == "fast_elec":
            audio, notes = synthesize_fast_electric_phrase(chord6_bank, rng, chunk_samples, chunk_sec)
        elif pick == "guitartechs" and gt_train.items:
            idx = int(rng.choice(len(gt_train.items), p=gt_probs)) if gt_probs is not None else int(rng.integers(0, len(gt_train.items)))
            it = gt_train.items[idx]
            audio, notes, contours = base_train._crop_real_item(
                it, rng, chunk_samples, chunk_sec, pitch_shift_aug=True, is_electric_di=True,
                apply_aug=True, v6_physics=True, v8_apex=True,
            )
            for n in notes:
                n["artic_cls"] = _note_articulation_class(n, it["name"], "guitartechs")
        elif pick == "guitarset" and gs_train.items:
            it = gs_train.items[int(rng.integers(0, len(gs_train.items)))]
            audio, notes, contours = base_train._crop_real_item(
                it, rng, chunk_samples, chunk_sec, pitch_shift_aug=True, is_electric_di=False,
                apply_aug=True, v6_physics=True, v8_apex=True,
            )
            for n in notes:
                n["artic_cls"] = -1
        elif pick == "gaps" and gaps_train.items:
            it = gaps_train.items[int(rng.integers(0, len(gaps_train.items)))]
            audio, notes = sample_compact_real_chunk(it, rng, chunk_samples, chunk_sec, is_electric_di=False, pitch_shift_aug=True)
        elif pick == "idmt" and idmt_train.items:
            idx = int(rng.choice(len(idmt_train.items), p=idmt_probs)) if idmt_probs is not None else int(rng.integers(0, len(idmt_train.items)))
            it = idmt_train.items[idx]
            audio, notes, contours = base_train._crop_real_item(
                it, rng, chunk_samples, chunk_sec, pitch_shift_aug=True,
                is_electric_di=bool(it.get("is_electric", True)), apply_aug=True,
                v6_physics=True, v8_apex=True,
            )
            for n in notes:
                n["artic_cls"] = _note_articulation_class(n, it["name"], "idmt")
        else:
            audio, notes, contours = base_train.generate_random_synth_chunk(rng, chunk_sec=chunk_sec)
            for n in notes:
                n["artic_cls"] = _note_articulation_class(n, "synth", "synth")

        feats, rms = fe.extract(audio)
        T = feats.shape[0]
        ft, ot, ct, offt, strt, velt, vm = base_train.build_frame_targets_v8(
            T, notes, contours=contours, sr=SR, hop=HOP,
        )
        artt = build_artic_target(notes, T)
        xs.append(feats)
        rmss.append(rms)
        fts.append(ft); ots.append(ot); cts.append(ct); cms.append(1.0 if contours is not None else 0.0)
        offs.append(offt); strs.append(strt); vels.append(velt); vms.append(vm); arts.append(artt)

    return (
        torch.from_numpy(np.stack(xs, axis=0)),
        torch.from_numpy(np.stack(rmss, axis=0)),
        torch.from_numpy(np.stack(fts, axis=0)),
        torch.from_numpy(np.stack(ots, axis=0)),
        torch.from_numpy(np.stack(cts, axis=0)),
        torch.tensor(cms, dtype=torch.float32),
        torch.from_numpy(np.stack(offs, axis=0)),
        torch.from_numpy(np.stack(strs, axis=0)),
        torch.from_numpy(np.stack(vels, axis=0)),
        torch.from_numpy(np.stack(vms, axis=0)),
        torch.from_numpy(np.stack(arts, axis=0)),
    )


def eval_validation_v10(model, fe, device, syn_f, gs_f, id_f, eg_f):
    """Strict zero-leakage validation across Synthetic + GuitarSet P04 + IDMT Electric Val + EGDB Val 196..215."""
    model.eval()
    poly_cfg = DecoderConfig(mode="poly", max_voices=6)
    mono_cfg = DecoderConfig(mode="mono", max_voices=1, frame_on_thresh=0.60, onset_thresh=0.30)

    def _run_one(feats, rms):
        out = base_train._forward_chunked_mps_safe(model, feats, device)
        fl, ol, cl, offl, strl, vell, artl = out[:7]
        return (
            torch.sigmoid(fl).numpy(),
            torch.sigmoid(ol).numpy(),
            torch.sigmoid(cl).numpy(),
            rms,
            torch.sigmoid(offl).numpy(),
            torch.softmax(strl, dim=-1).numpy(),
            torch.sigmoid(vell).numpy(),
            torch.softmax(artl, dim=-1).numpy(),
        )

    syn_r = []; sh_o = sh_t = 0
    for it, gt, feats, rms in syn_f:
        fp, op, cp, r, offp, strp, velp, artp = _run_one(feats, rms)
        c = mono_cfg if it["mode"] == "mono" else poly_cfg
        pr, pc = decode_predictions(fp, op, cp, r, cfg=c, offset_prob=offp, string_prob=strp, vel_prob=velp, artic_prob=artp)
        syn_r.append(evaluate_track(it["name"], gt["notes"], pr, gt["duration"], ref_contours_midi=gt.get("contours_midi"), pred_contours_midi=pc))
        hr = evaluate_hex_string_accuracy(gt["notes"], pr, source="synth")
        if hr["n_hex_eval"] > 0: sh_t += hr["n_hex_eval"]; sh_o += round(hr["hex_string_acc"] * hr["n_hex_eval"])
    ss = summarize_suite(syn_r)

    gs_r = []; gh_o = gh_t = 0
    for it, feats, rms in gs_f:
        fp, op, cp, r, offp, strp, velp, artp = _run_one(feats, rms)
        pr, _ = decode_predictions(fp, op, cp, r, cfg=poly_cfg, offset_prob=offp, string_prob=strp, vel_prob=velp, artic_prob=artp)
        gs_r.append(evaluate_track(it["name"], it["notes"], pr, it["duration"]))
        hr = evaluate_hex_string_accuracy(it["notes"], pr, source="guitarset")
        if hr["n_hex_eval"] > 0: gh_t += hr["n_hex_eval"]; gh_o += round(hr["hex_string_acc"] * hr["n_hex_eval"])
    sgs = summarize_suite(gs_r)

    id_r = []
    for it, feats, rms in id_f:
        fp, op, cp, r, offp, strp, velp, artp = _run_one(feats, rms)
        pr, _ = decode_predictions(fp, op, cp, r, cfg=poly_cfg, offset_prob=offp, string_prob=strp, vel_prob=velp, artic_prob=artp)
        id_r.append(evaluate_track(it["name"], it["notes"], pr, it["duration"]))
    sid = summarize_suite(id_r)

    eg_r = []; eh_o = eh_t = 0
    for it, feats, rms in eg_f:
        fp, op, cp, r, offp, strp, velp, artp = _run_one(feats, rms)
        pr, _ = decode_predictions(fp, op, cp, r, cfg=poly_cfg, offset_prob=offp, string_prob=strp, vel_prob=velp, artic_prob=artp)
        eg_r.append(evaluate_track(it["name"], it["notes"], pr, it["duration"]))
        hr = evaluate_hex_string_accuracy(it["notes"], pr, source="guitarset")
        if hr["n_hex_eval"] > 0: eh_t += hr["n_hex_eval"]; eh_o += round(hr["hex_string_acc"] * hr["n_hex_eval"])
    seg = summarize_suite(eg_r)

    gs_hex = gh_o / max(1, gh_t)
    eg_hex = eh_o / max(1, eh_t)
    syn_hex = sh_o / max(1, sh_t)
    comb = (
        0.25 * sgs["micro_onset_f1"]
        + 0.25 * seg["micro_onset_f1"]
        + 0.20 * sid["micro_onset_f1"]
        + 0.12 * ss["macro_onset_f1"]
        + 0.10 * (0.40 * sgs["macro_frame_f1"] + 0.35 * seg["macro_frame_f1"] + 0.25 * sid["macro_frame_f1"])
        + 0.08 * (0.50 * gs_hex + 0.50 * eg_hex)
    )
    return {
        "comb": comb,
        "syn": ss["micro_onset_f1"], "syn_mac": ss["macro_onset_f1"], "syn_hex": syn_hex,
        "gs": sgs["micro_onset_f1"], "gs_fr": sgs["macro_frame_f1"], "gs_oct": sgs["octave_error_rate"], "gs_lat": sgs["median_latency_ms"], "gs_hex": gs_hex,
        "id": sid["micro_onset_f1"], "id_fr": sid["macro_frame_f1"],
        "eg": seg["micro_onset_f1"], "eg_fr": seg["macro_frame_f1"], "eg_oct": seg["octave_error_rate"], "eg_hex": eg_hex,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2600)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--chunk-frames", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=202610)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--c2-precision", action="store_true")
    ap.add_argument("--c3-ohem", action="store_true")
    ap.add_argument("--c4-apex", action="store_true")
    ap.add_argument("--ckpt", type=str, default="causal_guitar_v10_c1.pt")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== Training FretMIDI v10 (arch_v=9, 64/128, 7-Head) on {device} for {args.steps} steps ===", flush=True)
    fe = CausalFrontendV6(SR)

    # Load ALL 6 strict zero-leakage datasets!
    splits = get_guitarset_splits(ROOT / "data/guitarset")
    gs_train = base_train.GuitarSetCache(splits["train"])
    for it in gs_train.items:
        it["source"] = "guitarset"; it["valid_hex"] = True; it["valid_vel"] = False
    gt_packs = base_train._discover_gt_train_packs(ROOT / "data/guitar_techs", ["AUTO"])
    gt_train = base_train.GuitarTechsCache(ROOT / "data/guitar_techs", gt_packs, min_xcorr_z=3.0)
    for it in gt_train.items:
        it["source"] = "guitartechs"
        it["valid_hex"] = is_track_valid_hex(it["notes"], "guitartechs")
        it["valid_vel"] = is_track_valid_velocity(it["notes"], "guitartechs")
    idmt_train = IdmtGuitarCache(ROOT / "data/idmt_guitar", split="train", electric_only=False, min_notes=0)
    for it in idmt_train.items:
        it["source"] = "idmt"; it["valid_hex"] = is_track_valid_hex(it["notes"], "idmt"); it["valid_vel"] = False
    base_train._assert_zero_test_leakage(gs_train, gt_train, idmt_train)

    egdb_train = EgdbCache(ROOT / "data/egdb", split="train")
    egdb_val = EgdbCache(ROOT / "data/egdb", split="val")
    gaps_train = GapsCache(ROOT / "data/gaps")

    chord6_bank = base_train.RealDISingleNoteBank(gt_train=gt_train, idmt_train=idmt_train)
    augment_bank_with_egfxset(chord6_bank, ROOT / "data/egfxset")

    gt_probs = base_train._sqrt_note_probs(gt_train.items)
    idmt_probs = base_train._sqrt_note_probs(idmt_train.items)
    mixup_pool = [it for it in gt_train.items if len(it["notes"]) >= 2] + [
        it for it in idmt_train.items if it.get("is_electric", True) and len(it["notes"]) >= 2
    ]
    mixup_probs = base_train._sqrt_note_probs(mixup_pool)
    print(f"Poly-electric mixup pool: {len(mixup_pool)} real electric DI tracks (strict zero test leakage!)", flush=True)

    # Precompute strict validation features ONCE (ZERO GuitarSet P05, ZERO P3_music, ZERO EGDB 216..240!)
    t_val0 = time.perf_counter()
    syn_dir = ROOT / "data/synthetic_bench"
    syn_f = [(it, json.loads((syn_dir / it["gt"]).read_text()), *fe.extract(load_wav(syn_dir / it["wav"])[0]))
             for it in json.loads((syn_dir / "manifest.json").read_text())]
    gs_val_c = base_train.GuitarSetCache(splits["val"])
    gs_f = [(it, *fe.extract(it["audio"])) for it in gs_val_c.items[::4]]  # 15 mixed solo+comp P04 tracks
    idmt_val_c = IdmtGuitarCache(ROOT / "data/idmt_guitar", split="val", electric_only=True, min_notes=4)
    id_f = [(it, *fe.extract(it["audio"])) for it in idmt_val_c.items[::3][:20]]
    eg_f = [(it, *fe.extract(it["pcm16"].astype(np.float32) / 32768.0)) for it in egdb_val.items[::2]]  # 10 EGDB val tracks (fast during training; full 20 in soup!)
    print(f"Precomputed {len(syn_f)+len(gs_f)+len(id_f)+len(eg_f)} strict-val tracks in {time.perf_counter()-t_val0:.1f}s", flush=True)

    model = build_model(arch_version=9, c_fine=64, c_semi=128).to(device)
    print(f"CausalGuitarNetV10 parameters: {count_params(model):,} (arch_v=9, c_in=60, 7 heads)", flush=True)
    if args.resume:
        rp = ROOT / args.resume if not Path(args.resume).is_absolute() else Path(args.resume)
        st = torch.load(rp, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        print(f"Resumed 100% weights from {rp.name}", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Battle-tested v9/v10 structured loss weights:
    if args.c4_apex:
        # Cycle 4 Apex Mastery: high-recall 6-chord + passive electric DI + gentle top-1.0% OHEM!
        pw_f, pw_o = 3.02, 9.5
        ohem_wf, ohem_wo = 1.35, 1.45
        ohem_kf_frac, ohem_ko_frac = 0.010, 0.008
        ohem_f_min, ohem_o_min = 0.22, 0.20
    elif args.c3_ohem:
        pw_f, pw_o = 2.62, 7.8
        ohem_wf, ohem_wo = 2.60, 2.80
        ohem_kf_frac, ohem_ko_frac = 0.015, 0.012
        ohem_f_min, ohem_o_min = 0.16, 0.14
    elif args.c2_precision:
        pw_f, pw_o = 3.06, 9.6
        ohem_wf, ohem_wo = 1.45, 1.55
        ohem_kf_frac, ohem_ko_frac = 0.011, 0.009
        ohem_f_min, ohem_o_min = 0.20, 0.18
    else:
        pw_f, pw_o = 2.96, 9.2
        ohem_wf, ohem_wo = 1.35, 1.45
        ohem_kf_frac, ohem_ko_frac = 0.010, 0.008
        ohem_f_min, ohem_o_min = 0.22, 0.20
    bass_mask = torch.zeros(1, 1, N_SEMITONES, device=device, dtype=torch.float32)
    bass_mask[:, :, :19] = 1.0  # E2..A#3 bass & low-mid attack/sustain reinforcement
    # Ambiguous-pitch weight (MIDI 45..76, playable on >=2 strings -> 1.8x Virtual Hex focus!)
    ambig_pitch_w = torch.ones(1, 1, N_SEMITONES, device=device, dtype=torch.float32)
    ambig_pitch_w[:, :, (45 - MIDI_MIN):(77 - MIDI_MIN)] = 1.8
    str_cls_w = torch.tensor([1.25, 1.15, 1.05, 1.05, 1.05, 1.25], device=device, dtype=torch.float32)
    art_cls_w = torch.tensor([1.0, 2.5, 2.5, 2.0], device=device)

    # 2-thread background CPU batch prefetch queue so Apple M4 GPU NEVER waits on feature extraction!
    q: queue.Queue = queue.Queue(maxsize=4)
    stop_ev = threading.Event()

    def _prefetch_worker(wid: int):
        fe_w = CausalFrontendV6(SR)
        rng_w = np.random.default_rng(args.seed + 1000 * wid + 7)
        try:
            while not stop_ev.is_set():
                b = sample_v10_batch(
                    fe_w, rng_w, args.batch_size, args.chunk_frames,
                    egdb_train, gaps_train, gs_train, gt_train, idmt_train, chord6_bank,
                    c2_precision=(args.c2_precision or args.c3_ohem),
                    c4_apex=args.c4_apex,
                    gt_probs=gt_probs if args.c4_apex else None,
                    idmt_probs=idmt_probs if args.c4_apex else None,
                    mixup_pool=mixup_pool if args.c4_apex else None,
                    mixup_probs=mixup_probs if args.c4_apex else None,
                )
                while not stop_ev.is_set():
                    try:
                        q.put(b, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            q.put(e)

    workers = [threading.Thread(target=_prefetch_worker, args=(w,), daemon=True) for w in range(2)]
    for w in workers:
        w.start()

    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.ckpt).stem
    best_comb = -1.0
    t_start = time.perf_counter()
    warmup = min(150, max(30, args.steps // 15))
    ema_decay = 0.996 if not args.c2_precision else 0.994

    for step in range(1, args.steps + 1):
        # Cosine LR with linear warmup
        if step <= warmup:
            cur_lr = args.lr * (step / float(warmup))
        else:
            prog = (step - warmup) / float(max(1, args.steps - warmup))
            cur_lr = args.lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        item_b = q.get()
        if isinstance(item_b, Exception):
            raise item_b
        xb, rmsb, ftb, otb, ctb, cmb, offb, strb, velb, vmb, artb = item_b
        xb = xb.to(device); rmsb = rmsb.to(device)
        ftb = ftb.to(device); otb = otb.to(device); ctb = ctb.to(device); cmb = cmb.to(device); offb = offb.to(device)
        strb = strb.to(device); velb = velb.to(device); vmb = vmb.to(device); artb = artb.to(device)

        model.train()
        fl, ol, cl, offl, strl, vell, pre_fl, pre_ol, polyl, artl = model(xb, return_aux=True)

        # Battle-tested v9/v10 Structured Hard-Negative + Early-Attack + Bass + Re-Attack + 6-Chord + Split-Harmonic + OHEM Loss!
        o_t_near = F.max_pool1d(otb.transpose(1, 2), kernel_size=3, stride=1, padding=1).transpose(1, 2)
        sustain_non_onset = ((ftb > 0.5) & (o_t_near < 0.05)).float()
        any_onset_t = (otb.amax(dim=-1, keepdim=True) > 0.35)
        cross_str_neg = ((sustain_non_onset > 0.5) & any_onset_t).float()

        f_pad_left = F.pad(ftb.transpose(1, 2), (8, 0))
        recently_active = F.max_pool1d(f_pad_left, kernel_size=9, stride=1).transpose(1, 2)
        post_offset_tail_f = ((recently_active > 0.5) & (ftb < 0.5) & (o_t_near < 0.05)).float()

        rms_exp = rmsb.unsqueeze(-1)
        soft_v7 = 0.42 * (1.0 - (rms_exp / 0.05).clamp(0.0, 1.0)) * (rms_exp > 0.0007).float()
        f_dur_density = F.avg_pool1d(ftb.transpose(1, 2), kernel_size=25, stride=1, padding=12).transpose(1, 2)
        short_v7_f = 0.22 * ((f_dur_density < 0.50) & (ftb > 0.5)).float()
        short_v7_o = 0.25 * (f_dur_density < 0.50).float()
        n_active_t = ftb.sum(dim=-1, keepdim=True)
        poly_extra_f = 0.14 * (n_active_t - 1.0).clamp(0.0, 5.0)
        poly_extra_o = 0.13 * (n_active_t - 1.0).clamp(0.0, 5.0)

        o_att6 = F.max_pool1d(F.pad(otb.transpose(1, 2), (5, 0)), kernel_size=6, stride=1).transpose(1, 2)
        is_att6 = ((o_att6 > 0.25) & (ftb > 0.5)).float()
        is_chord = (n_active_t >= 2.5).float()
        attack_frame_extra = (1.05 + 0.65 * is_chord) * is_att6
        bass_attack_extra = 0.72 * bass_mask * (o_t_near > 0.20).float()
        bass_sustain_extra = 0.24 * bass_mask * (ftb > 0.5).float()
        f_prev = F.pad(ftb.transpose(1, 2), (10, 0))[:, :, :-2]
        prev_active_2_10 = F.max_pool1d(f_prev, kernel_size=9, stride=1).transpose(1, 2)
        reattack_pos_extra = 0.95 * ((otb > 0.35) & (prev_active_2_10 > 0.5)).float()

        sustain_extra_f = (soft_v7 + short_v7_f + poly_extra_f + bass_sustain_extra).clamp(max=0.80)
        pos_extra_f = (sustain_extra_f + attack_frame_extra + bass_attack_extra).clamp(max=2.05)
        pos_extra_o = (soft_v7 + short_v7_o + poly_extra_o + bass_attack_extra + reattack_pos_extra).clamp(max=1.40)

        up_oct_f, sub_oct_f, adj_neg_f, fif_neg_f = base_train.build_split_harmonic_negative_masks(ftb)
        up_oct_o, sub_oct_o, adj_neg_o, fif_neg_o = base_train.build_split_harmonic_negative_masks(torch.maximum(ftb, otb))

        with torch.no_grad():
            pf_det = torch.sigmoid(fl.detach())
            po_det = torch.sigmoid(ol.detach())
            neg_f_scores = pf_det * (ftb < 0.5).float()
            neg_o_scores = po_det * (o_t_near < 0.05).float()
            k_f = max(1, int(ohem_kf_frac * neg_f_scores.numel()))
            k_o = max(1, int(ohem_ko_frac * neg_o_scores.numel()))
            thr_f = torch.topk(neg_f_scores.reshape(-1), k_f).values[-1].clamp(min=ohem_f_min)
            thr_o = torch.topk(neg_o_scores.reshape(-1), k_o).values[-1].clamp(min=ohem_o_min)
            ohem_f = ((neg_f_scores >= thr_f) & (ftb < 0.5)).float()
            ohem_o = ((neg_o_scores >= thr_o) & (o_t_near < 0.05)).float()

        extra_neg_f = 4.5 * up_oct_f + 3.3 * sub_oct_f + 2.9 * adj_neg_f + 1.15 * fif_neg_f + 0.88 * post_offset_tail_f + ohem_wf * ohem_f
        extra_neg_o = 3.9 * up_oct_o + 2.9 * sub_oct_o + 2.5 * adj_neg_o + 1.05 * fif_neg_o + 2.0 * sustain_non_onset + 2.4 * cross_str_neg + ohem_wo * ohem_o

        loss_f = base_train.focal_bce_with_logits(fl, ftb, pos_weight=pw_f, gamma=1.5, extra_neg_weight=extra_neg_f, extra_pos_weight=pos_extra_f)
        loss_o = base_train.focal_bce_with_logits(ol, otb, pos_weight=pw_o, gamma=1.5, extra_neg_weight=extra_neg_o, extra_pos_weight=pos_extra_o)
        loss_pre_f = base_train.focal_bce_with_logits(pre_fl, ftb, pos_weight=pw_f, gamma=1.5, extra_neg_weight=extra_neg_f, extra_pos_weight=pos_extra_f)
        loss_pre_o = base_train.focal_bce_with_logits(pre_ol, otb, pos_weight=pw_o, gamma=1.5, extra_neg_weight=extra_neg_o, extra_pos_weight=pos_extra_o)

        if cmb.sum() > 0.5:
            idx_c = (cmb > 0.5)
            loss_c = base_train.focal_bce_with_logits(cl[idx_c], ctb[idx_c], pos_weight=6.5, gamma=1.5)
        else:
            loss_c = torch.zeros((), device=device)

        sustain_non_off = ((ftb > 0.5) & (offb < 0.05)).float()
        loss_off = base_train.focal_bce_with_logits(
            offl, offb, pos_weight=5.6, gamma=1.5, extra_neg_weight=2.6 * sustain_non_off,
        )

        poly_tgt = torch.clamp((ftb > 0.5).sum(dim=-1), 0, 6).long()
        loss_poly = F.cross_entropy(polyl.reshape(-1, 7), poly_tgt.reshape(-1))

        # Virtual Hex 6-String Head CE (MUST use label_smoothing=0.0 because unreachable strings are masked to -1e4!)
        # 4.0x early-attack focus + 1.8x ambiguous-pitch (MIDI 45..76) + class-balanced S0..S5 weights!
        str_valid = (strb >= 0)
        if str_valid.any():
            ce_elem = F.cross_entropy(strl[str_valid], strb[str_valid], reduction="none")
            w_cls = str_cls_w[strb[str_valid]]
            att_boost = 1.0 + 3.0 * (o_att6[str_valid] > 0.25).float()
            w_amb = ambig_pitch_w.expand_as(strb)[str_valid]
            w_tot = w_cls * att_boost * w_amb
            loss_str = (ce_elem * w_tot).sum() / (w_tot.sum() + 1e-6)
        else:
            loss_str = torch.zeros((), device=device)

        # Gain-Preserving Velocity Smooth-L1
        vm_sum = vmb.sum()
        if vm_sum > 0.5:
            loss_vel = (F.smooth_l1_loss(torch.sigmoid(vell), velb, beta=0.05, reduction="none") * vmb).sum() / vm_sum
        else:
            loss_vel = torch.zeros((), device=device)

        # 7th Head: Playing-Style Articulation CE (masked to known-technique frames!)
        art_valid = (artb >= 0)
        if art_valid.any():
            loss_art = F.cross_entropy(artl[art_valid], artb[art_valid], weight=art_cls_w)
        else:
            loss_art = torch.zeros((), device=device)

        str_w = 0.44 if (args.c2_precision or args.c3_ohem or args.c4_apex) else 0.34
        loss = (
            1.05 * loss_f
            + 1.85 * loss_o
            + 0.42 * loss_pre_f
            + 0.42 * loss_pre_o
            + 0.75 * loss_c
            + 0.95 * loss_off
            + 0.025 * loss_poly
            + str_w * loss_str
            + 0.22 * loss_vel
            + 0.14 * loss_art
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.5)
        opt.step()

        # EMA update (fast warmup during first 150 steps so EMA tracks early convergence!)
        eff_decay = min(ema_decay, 1.0 - 1.0 / float(step + 10))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(eff_decay).add_(pm, alpha=1.0 - eff_decay)
            for be, bm in zip(ema_model.buffers(), model.buffers()):
                be.copy_(bm)

        if step % 50 == 0 or step == 1:
            if device.type == "mps":
                torch.mps.empty_cache()
            el = time.perf_counter() - t_start
            print(
                f"step {step:4d}/{args.steps} | loss={loss.item():.4f} "
                f"(fr={loss_f.item():.4f} on={loss_o.item():.4f} str={loss_str.item():.3f} "
                f"vel={loss_vel.item():.3f} art={loss_art.item():.3f}) | "
                f"lr={cur_lr:.5f} | {el:.1f}s ({el/step:.2f}s/step)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            if device.type == "mps":
                torch.mps.empty_cache()
            gc.collect()
            ev = eval_validation_v10(ema_model, fe, device, syn_f, gs_f, id_f, eg_f)
            print(
                f"  [VAL step {step:4d}] comb={ev['comb']:.4f} | "
                f"SYN={ev['syn']:.3f}/{ev['syn_mac']:.3f}(H{100*ev['syn_hex']:.0f}%) | "
                f"GS04={ev['gs']:.3f}(Fr{ev['gs_fr']:.3f},O={100*ev['gs_oct']:.1f}%,L={ev['gs_lat']:.1f}ms,H={100*ev['gs_hex']:.1f}%) | "
                f"IDMT={ev['id']:.3f}(Fr{ev['id_fr']:.3f}) | "
                f"EGDB_VAL={ev['eg']:.3f}(Fr{ev['eg_fr']:.3f},O={100*ev['eg_oct']:.1f}%,H={100*ev['eg_hex']:.1f}%)",
                flush=True,
            )
            sd_cpu = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
            snap_p = ckpt_dir / f"{stem}_step{step}.pt"
            torch.save({"model": sd_cpu, "arch_version": 9, "c_fine": 64, "c_semi": 128, "c_in": 60, "step": step, "val": ev}, snap_p)
            if ev["comb"] > best_comb:
                best_comb = ev["comb"]
                torch.save({"model": sd_cpu, "arch_version": 9, "c_fine": 64, "c_semi": 128, "c_in": 60, "step": step, "val": ev}, ckpt_dir / args.ckpt)
                print(f"  >> Saved new best EMA checkpoint -> checkpoints/{args.ckpt} (comb={best_comb:.4f})", flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()
            gc.collect()

    stop_ev.set()
    print(f"\nDONE! Total training time: {(time.perf_counter()-t_start)/60.0:.1f} min | Best val comb={best_comb:.4f}", flush=True)


if __name__ == "__main__":
    main()

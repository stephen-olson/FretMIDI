"""
IDMT-SMT-Guitar V2 (Zenodo 7544110) Unpacker, XML Parser, Compactor & Cache Loader.

- Stream-extracts WAVs directly from IDMT-SMT-GUITAR_V2.zip into compact 22,050 Hz mono int16 WAVs
  and immediately deletes the 1.27 GB zip to keep disk usage tiny.
- Parses exact Fraunhofer IDMT XML note/onset/offset/expression/excitation annotations
  (<onsetSec>, <offsetSec>, <pitch>, <expressionStyle>, <excitationStyle>, <stringNumber>, <fretNumber>).
- Verifies acoustic-to-annotation alignment via model-free onset-flux cross-correlation on all
  multi-note tracks (auto-correcting only if significant systematic lag is requested).
- Classifies electric vs acoustic recordings and creates a deterministic, piece-grouped
  Train / Val split (100% disjoint from GuitarSet Player 05 & Guitar-TECHS P3_music!).
- Exposes `IdmtGuitarCache` with the exact same item schema as `GuitarSetCache` & `GuitarTechsCache`
  for seamless drop-in use in `ml/train.py` and `ml/forensics_v5.py`.
"""

from __future__ import annotations
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from frontend import SR, HOP, MIDI_MIN, MIDI_MAX
from dataset_guitartechs import read_wav_bytes, downsample_to_22k, estimate_midi_offset_sec
from synth_guitar import save_wav, load_wav

# Expressions that represent unpitched percussive dead notes (no pitched MIDI event expected)
UNPITCHED_EXPRESSIONS = {"DN", "DEAD", "DEADNOTE", "DEAD_NOTE", "CHUCK", "MUTE_PERC"}


def _local_tag(tag: str) -> str:
    """Strip XML namespace prefix if present."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _find_child_text(elem: ET.Element, candidates: Tuple[str, ...]) -> Optional[str]:
    cand_low = {c.lower() for c in candidates}
    for ch in elem:
        if _local_tag(ch.tag).lower() in cand_low and ch.text is not None:
            txt = ch.text.strip()
            if txt != "":
                return txt
    return None


def parse_idmt_xml_bytes(
    raw: bytes,
    exclude_dead_notes: bool = True,
) -> Tuple[List[Dict], Dict]:
    """
    Parse an IDMT-SMT-Guitar V2 XML annotation file into sorted note dicts:
      {
        'onset': float, 'offset': float, 'midi': int, 'exact_midi': float,
        'expression': str, 'excitation': str, 'string': int | None, 'fret': int | None
      }
    """
    # Strip occasional UTF-8 BOM or stray trailing null bytes
    text = raw.decode("utf-8", errors="replace").lstrip("\ufeff").strip("\x00 \t\r\n")
    root = ET.fromstring(text)

    global_meta: Dict[str, str] = {}
    for elem in root.iter():
        lt = _local_tag(elem.tag).lower()
        if lt in ("instrument", "guitar", "audiofilename", "pickup", "playingstyle", "style", "composer"):
            if elem.text and elem.text.strip():
                global_meta[lt] = elem.text.strip()

    events = [el for el in root.iter() if _local_tag(el.tag).lower() in ("event", "note")]

    notes: List[Dict] = []
    expr_counts: Counter = Counter()
    exci_counts: Counter = Counter()
    n_dead_skipped = 0
    n_out_of_range = 0

    for ev in events:
        on_s = _find_child_text(ev, ("onsetSec", "onset", "startTime", "onsetTime"))
        off_s = _find_child_text(ev, ("offsetSec", "offset", "endTime", "offsetTime"))
        dur_s = _find_child_text(ev, ("durationSec", "duration"))
        pitch_s = _find_child_text(ev, ("pitch", "midi", "midiNote", "pitchMidi"))

        if on_s is None or pitch_s is None:
            continue
        try:
            onset = float(on_s)
            exact_midi = float(pitch_s)
        except ValueError:
            continue

        if off_s is not None:
            try:
                offset = float(off_s)
            except ValueError:
                offset = onset + 0.10
        elif dur_s is not None:
            try:
                offset = onset + float(dur_s)
            except ValueError:
                offset = onset + 0.10
        else:
            offset = onset + 0.10

        expr = (_find_child_text(ev, ("expressionStyle", "expression", "articulation")) or "NO").upper()
        exci = (_find_child_text(ev, ("excitationStyle", "excitation", "pluckStyle")) or "UK").upper()
        str_s = _find_child_text(ev, ("stringNumber", "string"))
        fret_s = _find_child_text(ev, ("fretNumber", "fret"))

        expr_counts[expr] += 1
        exci_counts[exci] += 1

        if exclude_dead_notes and (expr in UNPITCHED_EXPRESSIONS or exact_midi <= 0.0):
            n_dead_skipped += 1
            continue

        m = int(round(exact_midi))
        if not (MIDI_MIN <= m <= MIDI_MAX):
            n_out_of_range += 1
            continue
        if offset - onset < 0.015:
            offset = onset + 0.025

        nt: Dict = {
            "onset": float(max(0.0, onset)),
            "offset": float(max(onset + 0.015, offset)),
            "midi": m,
            "exact_midi": float(exact_midi),
            "expression": expr,
            "excitation": exci,
        }
        if str_s is not None:
            try:
                nt["string"] = int(float(str_s))
            except ValueError:
                pass
        if fret_s is not None:
            try:
                nt["fret"] = int(float(fret_s))
            except ValueError:
                pass
        notes.append(nt)

    notes.sort(key=lambda n: (n["onset"], n["midi"]))
    stats = {
        "n_notes": len(notes),
        "n_raw_events": len(events),
        "n_dead_skipped": n_dead_skipped,
        "n_out_of_range": n_out_of_range,
        "expression_counts": dict(expr_counts),
        "excitation_counts": dict(exci_counts),
        "global_meta": global_meta,
    }
    return notes, stats


def _detect_subset(zip_member: str) -> str:
    low = zip_member.lower()
    for ds in ("dataset1", "dataset2", "dataset3", "dataset4"):
        if ds in low:
            return ds
    return "dataset_other"


def _detect_is_electric(zip_member: str, global_meta: Dict[str, str]) -> bool:
    blob = (zip_member + " " + " ".join(global_meta.values())).lower()
    # Explicit acoustic / classical markers
    acoustic_tokens = ("acoustic", "nylon", "classical", "konzert", "western", "martin", "taylor", "yamaha_ac")
    electric_tokens = (
        "strat", "fender", "ibanez", "gibson", "les_paul", "lespaul", "lp_", "tele",
        "career", "electric", "eg_", "sc_", "hb_", "humbuck", "singlecoil", "neck", "bridge", "clean",
    )
    has_ac = any(t in blob for t in acoustic_tokens)
    has_el = any(t in blob for t in electric_tokens)
    if has_ac and not has_el:
        return False
    if has_el:
        return True
    # In IDMT-SMT-Guitar V2, dataset2/dataset3/dataset4 are predominantly electric unless labeled acoustic
    return True


def _normalize_piece_group(subset: str, stem: str) -> str:
    """Group related takes/guitars of the same piece so Train/Val split has zero piece leakage."""
    s = stem.lower()
    # Strip guitar prefix in dataset2 (AR_, FS_, LP_) and trailing expression/take tags
    s = re.sub(r"^(ar|fs|lp)_", "", s)
    m_lick = re.match(r"^(lick\d+)", s)
    if m_lick:
        return f"{subset}:{m_lick.group(1)}"
    s = re.sub(r"[_-](mono|poly|take|v|ver)?\d*$", "", s)
    return f"{subset}:{s}"


def _assign_split(subset: str, stem: str, is_electric: bool, n_notes: int) -> str:
    """
    Deterministic Train / Val split (100% disjoint from GuitarSet P05 & Guitar-TECHS P3_music):
      - Keep all dataset1 (400 single-note & chord electric tracks) in train.
      - Hold out ~12% of multi-note dataset2 licks (grouped by lick ID across AR/FS/LP guitars!)
        plus 1 musical piece from dataset3 (`quintfall`) for real electric DI validation.
    """
    if not is_electric or n_notes < 4 or subset == "dataset1":
        return "train"
    if subset == "dataset3":
        return "val" if stem.lower() in ("quintfall", "nocturnenr2") else "train"
    grp = _normalize_piece_group(subset, stem)
    h = int(hashlib.md5(grp.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 7 == 0) else "train"


def _match_wav_and_xml(names: List[str]) -> List[Tuple[str, str, str]]:
    """
    Match WAV members with their corresponding XML annotation members inside IDMT-SMT-GUITAR_V2.zip.
    Restricts to note-level annotated subsets (dataset1, dataset2, dataset3; dataset4 has chord-label CSVs only).
    Returns list of (track_id, wav_member, xml_member).
    """
    valid_subs = {"dataset1", "dataset2", "dataset3"}
    wavs = [n for n in names if n.lower().endswith(".wav") and _detect_subset(n) in valid_subs]
    xmls = [n for n in names if n.lower().endswith(".xml") and _detect_subset(n) in valid_subs]

    def norm_parent(path_str: str) -> str:
        parts = [p.lower() for p in Path(path_str).parts[:-1]]
        filtered = [p for p in parts if p not in ("audio", "annotation", "annotations", "wav", "xml")]
        return "/".join(filtered)

    xml_by_full: Dict[Tuple[str, str], str] = {}
    xml_by_sub_stem: Dict[Tuple[str, str], List[str]] = {}
    xml_by_parent: Dict[str, List[Tuple[str, str]]] = {}
    for x in xmls:
        stem = Path(x).stem.lower()
        sub = _detect_subset(x)
        np_x = norm_parent(x)
        xml_by_full[(np_x, stem)] = x
        xml_by_sub_stem.setdefault((sub, stem), []).append(x)
        xml_by_parent.setdefault(np_x, []).append((stem, x))

    matched: List[Tuple[str, str, str]] = []
    used_ids: Counter = Counter()

    for w in sorted(wavs):
        stem = Path(w).stem
        stem_low = stem.lower()
        sub = _detect_subset(w)
        np_w = norm_parent(w)

        xml_match = xml_by_full.get((np_w, stem_low))
        if xml_match is None:
            # Handle truncated WAV stems in dataset2 (e.g., AR_Lick11_FN.wav -> AR_Lick11_FNVSBHD.xml)
            prefix_hits = [x for xs, x in xml_by_parent.get(np_w, []) if xs.startswith(stem_low)]
            if len(prefix_hits) == 1:
                xml_match = prefix_hits[0]
        if xml_match is None:
            for alt_stem in (stem_low.replace("_mix", ""), stem_low.replace("-mix", "")):
                if (np_w, alt_stem) in xml_by_full:
                    xml_match = xml_by_full[(np_w, alt_stem)]
                    break
        if xml_match is None:
            cands = xml_by_sub_stem.get((sub, stem_low), [])
            if len(cands) == 1:
                xml_match = cands[0]
            elif len(cands) > 1:
                xml_match = max(cands, key=lambda c: len(set(Path(c).parts) & set(Path(w).parts)))

        if xml_match is None:
            continue

        # Build clean unique filesystem-safe track_id
        safe_parent = re.sub(r"[^A-Za-z0-9_-]+", "_", np_w).strip("_")
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
        tid = f"{safe_parent}__{safe_stem}" if safe_parent else f"{sub}__{safe_stem}"
        if len(tid) > 120:
            h8 = hashlib.md5(w.encode("utf-8")).hexdigest()[:8]
            tid = f"{sub}__{safe_stem[:80]}_{h8}"
        used_ids[tid] += 1
        if used_ids[tid] > 1:
            tid = f"{tid}_{used_ids[tid]}"

        matched.append((tid, w, xml_match))

    return matched


def unpack_idmt_zip(
    zip_path: Path,
    out_root: Path,
    delete_zip: bool = True,
    apply_xcorr_align: bool = True,
    min_align_z: float = 4.0,
    min_apply_shift_ms: float = 8.0,
    exclude_dead_notes: bool = True,
) -> Dict:
    """
    Extract & compact IDMT-SMT-GUITAR_V2.zip into 22,050 Hz mono int16 WAVs + JSON annotations.
    Measures XCorr alignment across multi-note tracks for empirical verification; only shifts
    timestamps if `apply_xcorr_align=True`, `z >= min_align_z`, and `|shift| >= min_apply_shift_ms`.
    Deletes the raw 1.27 GB zip immediately on success if `delete_zip=True`.
    """
    aud_dir = out_root / "audio_22k"
    aln_dir = out_root / "aligned"
    aud_dir.mkdir(parents=True, exist_ok=True)
    aln_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict] = []
    subset_stats: Dict[str, Dict] = {}
    xcorr_shifts_ms: List[float] = []
    xcorr_zs: List[float] = []
    expr_total: Counter = Counter()
    exci_total: Counter = Counter()
    errors: List[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [
            n for n in zf.namelist()
            if not n.endswith("/")
            and not n.startswith("__MACOSX")
            and not Path(n).name.startswith("._")
        ]
        pairs = _match_wav_and_xml(names)
        wav_total = sum(1 for n in names if n.lower().endswith(".wav"))
        xml_total = sum(1 for n in names if n.lower().endswith(".xml"))
        print(f"[IDMT-SMT-Guitar] Archive contains {wav_total} WAVs, {xml_total} XMLs -> {len(pairs)} matched pairs.", flush=True)

        for idx, (tid, wav_mem, xml_mem) in enumerate(pairs, 1):
            try:
                wav_raw = zf.read(wav_mem)
                xml_raw = zf.read(xml_mem)
                audio_raw, src_sr = read_wav_bytes(wav_raw)
                audio_22k = downsample_to_22k(audio_raw, src_sr, SR)
                dur = len(audio_22k) / float(SR)

                notes, xstats = parse_idmt_xml_bytes(xml_raw, exclude_dead_notes=exclude_dead_notes)
                subset = _detect_subset(wav_mem)
                is_elec = _detect_is_electric(wav_mem, xstats["global_meta"])

                # Verify acoustic alignment on multi-note tracks (>=3 notes)
                if len(notes) >= 3:
                    shift_sec, z_score = estimate_midi_offset_sec(audio_22k, notes, sr=SR, max_shift_sec=0.15)
                    if z_score >= 4.0:
                        xcorr_shifts_ms.append(shift_sec * 1000.0)
                        xcorr_zs.append(z_score)
                else:
                    shift_sec, z_score = 0.0, 0.0

                applied_shift = 0.0
                if (
                    apply_xcorr_align
                    and z_score >= min_align_z
                    and abs(shift_sec * 1000.0) >= min_apply_shift_ms
                ):
                    applied_shift = shift_sec

                aligned_notes = []
                for nt in notes:
                    on = nt["onset"] + applied_shift
                    off = nt["offset"] + applied_shift
                    if off > 0.01 and on < dur - 0.01:
                        item_n = dict(nt)
                        item_n["onset"] = float(max(0.0, on))
                        item_n["offset"] = float(min(dur, max(item_n["onset"] + 0.015, off)))
                        aligned_notes.append(item_n)

                split = _assign_split(subset, Path(wav_mem).stem, is_elec, len(aligned_notes))

                wav_out = aud_dir / f"{tid}.wav"
                aln_out = aln_dir / f"{tid}.json"
                save_wav(wav_out, audio_22k, SR)

                rec = {
                    "id": tid,
                    "name": f"idmt_{tid}",
                    "subset": subset,
                    "pack": f"idmt_{subset}",
                    "split": split,
                    "is_electric": is_elec,
                    "rel_wav": wav_mem,
                    "rel_xml": xml_mem,
                    "src_sr": src_sr,
                    "duration": round(dur, 4),
                    "raw_shift_ms": round(shift_sec * 1000.0, 2),
                    "applied_shift_ms": round(applied_shift * 1000.0, 2),
                    "xcorr_z": round(z_score, 2),
                    "n_notes": len(aligned_notes),
                    "n_dead_skipped": xstats["n_dead_skipped"],
                    "expression_counts": xstats["expression_counts"],
                    "excitation_counts": xstats["excitation_counts"],
                    "notes": aligned_notes,
                }
                aln_out.write_text(json.dumps(rec))
                manifest.append({k: v for k, v in rec.items() if k != "notes"})

                st = subset_stats.setdefault(subset, {"tracks": 0, "electric": 0, "acoustic": 0, "train": 0, "val": 0, "notes": 0, "dur_sec": 0.0})
                st["tracks"] += 1
                st["electric" if is_elec else "acoustic"] += 1
                st[split] += 1
                st["notes"] += len(aligned_notes)
                st["dur_sec"] += dur
                expr_total.update(xstats["expression_counts"])
                exci_total.update(xstats["excitation_counts"])

                if idx % 200 == 0 or idx == len(pairs):
                    print(f"  Compacted {idx}/{len(pairs)} IDMT tracks...", flush=True)
            except Exception as exc:
                errors.append(f"{wav_mem}: {exc}")

    summary = {
        "n_tracks": len(manifest),
        "n_train": sum(1 for m in manifest if m["split"] == "train"),
        "n_val": sum(1 for m in manifest if m["split"] == "val"),
        "n_electric": sum(1 for m in manifest if m["is_electric"]),
        "n_acoustic": sum(1 for m in manifest if not m["is_electric"]),
        "total_notes": sum(m["n_notes"] for m in manifest),
        "total_duration_sec": round(sum(m["duration"] for m in manifest), 2),
        "subsets": subset_stats,
        "xcorr_verified_tracks": len(xcorr_shifts_ms),
        "xcorr_median_shift_ms": round(float(np.median(xcorr_shifts_ms)), 2) if xcorr_shifts_ms else 0.0,
        "xcorr_p90_abs_shift_ms": round(float(np.percentile(np.abs(xcorr_shifts_ms), 90)), 2) if xcorr_shifts_ms else 0.0,
        "expression_counts": dict(expr_total),
        "excitation_counts": dict(exci_total),
        "n_errors": len(errors),
        "sample_errors": errors[:10],
    }

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))

    print(
        f"[IDMT-SMT-Guitar] Done: {summary['n_tracks']} tracks "
        f"(train={summary['n_train']}, val={summary['n_val']}; "
        f"elec={summary['n_electric']}, acous={summary['n_acoustic']}), "
        f"{summary['total_notes']:,} notes, {summary['total_duration_sec']/60.0:.1f} min | "
        f"XCorr med_shift={summary['xcorr_median_shift_ms']:+.2f}ms "
        f"(p90 |shift|={summary['xcorr_p90_abs_shift_ms']:.2f}ms across {summary['xcorr_verified_tracks']} multi-note tracks)",
        flush=True,
    )

    if delete_zip and len(manifest) > 0:
        zip_path.unlink()
        print(f"[IDMT-SMT-Guitar] Deleted {zip_path.name} after compacting {len(manifest)} tracks.", flush=True)

    return summary


class IdmtGuitarCache:
    """
    Loads compact 22,050 Hz IDMT-SMT-Guitar tracks + XML-parsed notes into RAM.
    Drop-in compatible with `GuitarSetCache` and `GuitarTechsCache` in `ml/train.py`.

    Usage:
        idmt_train = IdmtGuitarCache(Path("data/idmt_guitar"), split="train", electric_only=True)
        idmt_val   = IdmtGuitarCache(Path("data/idmt_guitar"), split="val", electric_only=True)
    """

    def __init__(
        self,
        idmt_root: Path,
        split: str = "train",
        subsets: Optional[List[str]] = None,
        electric_only: bool = False,
        min_notes: int = 1,
        max_tracks: Optional[int] = None,
    ):
        self.items: List[Dict] = []
        aln_dir = idmt_root / "aligned"
        aud_dir = idmt_root / "audio_22k"
        if not aln_dir.exists():
            return

        allowed_subsets = set(subsets) if subsets is not None else None
        for jp in sorted(aln_dir.glob("*.json")):
            rec = json.loads(jp.read_text())
            if split != "all" and rec.get("split") != split:
                continue
            if allowed_subsets is not None and rec.get("subset") not in allowed_subsets:
                continue
            if electric_only and not rec.get("is_electric", True):
                continue
            notes = rec.get("notes", [])
            if len(notes) < min_notes:
                continue
            wp = aud_dir / f"{rec['id']}.wav"
            if not wp.exists():
                continue
            audio, sr = load_wav(wp)
            self.items.append({
                "name": rec["name"],
                "pack": rec.get("pack", f"idmt_{rec.get('subset', 'other')}"),
                "subset": rec.get("subset", "other"),
                "split": rec.get("split", "train"),
                "is_electric": bool(rec.get("is_electric", True)),
                "audio": audio,
                "duration": len(audio) / float(sr),
                "notes": notes,
                "contours": None,
                "xcorr_z": float(rec.get("xcorr_z", 0.0)),
                "applied_shift_ms": float(rec.get("applied_shift_ms", 0.0)),
            })
            if max_tracks is not None and len(self.items) >= max_tracks:
                break

    def __len__(self) -> int:
        return len(self.items)


if __name__ == "__main__":
    import argparse

    root = Path(__file__).resolve().parent.parent / "data" / "idmt_guitar"
    ap = argparse.ArgumentParser(description="Unpack & compact IDMT-SMT-GUITAR_V2.zip")
    ap.add_argument("--zip", type=str, default=str(root / "IDMT-SMT-GUITAR_V2.zip"))
    ap.add_argument("--out", type=str, default=str(root))
    ap.add_argument("--keep-zip", action="store_true")
    ap.add_argument("--apply-xcorr", action="store_true")
    args = ap.parse_args()

    zp = Path(args.zip)
    if zp.exists():
        unpack_idmt_zip(zp, Path(args.out), delete_zip=not args.keep_zip, apply_xcorr_align=args.apply_xcorr)
    else:
        tr = IdmtGuitarCache(Path(args.out), split="train")
        va = IdmtGuitarCache(Path(args.out), split="val")
        print(f"Loaded existing IDMT cache: train={len(tr)}, val={len(va)}")

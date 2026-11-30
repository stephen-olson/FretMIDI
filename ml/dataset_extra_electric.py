"""
Extra Real Electric Guitar DI & Amp Dataset Utilities (FretMIDI v6).

1. `unpack_guitartechs_with_amp`: Wraps existing `dataset_guitartechs.unpack_guitartechs_zip`
   (keeping `audio_22k/` 100% pure `directinput` DI) while also optionally extracting
   `audio/micamp/*.wav` into a separate `micamp_22k/` folder (22,050 Hz mono int16) for
   P1/P2 training packs (NEVER P3_music!), measuring mic-amp XCorr alignment, and immediately
   deleting the raw zip afterward.
2. `GuitarTechsAmpCache`: Drop-in cache loader for `micamp_22k/` tracks (strictly P1/P2 train only,
   hardcoded guard against `P3_music`!).
3. `unpack_egset12` & `EgSet12Cache`: Compactor and JAMS loader for EGSet12 (Zenodo 11406378,
   12 real solo electric guitar performances) with XCorr alignment verification.
"""

from __future__ import annotations
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from frontend import SR
from dataset_guitarset import parse_jams
from dataset_guitartechs import (
    unpack_guitartechs_zip,
    read_wav_bytes,
    downsample_to_22k,
    estimate_midi_offset_sec,
)
from synth_guitar import save_wav, load_wav


def unpack_guitartechs_with_amp(
    zip_path: Path,
    out_root: Path,
    delete_zip: bool = True,
    save_micamp: bool = True,
    max_micamp_mb: float = 65.0,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Unpack a Guitar-TECHS zip cleanly:
      - Extracts pure `directinput` DI into `<pack>/audio_22k/` via `unpack_guitartechs_zip`
      - For P1/P2 packs (NEVER P3_music!), also extracts `audio/micamp/*.wav` into
        `<pack>/micamp_22k/` at 22,050 Hz mono int16 if estimated footprint <= `max_micamp_mb`
      - Measures mic-amp XCorr shift against aligned DI notes to verify amp-to-DI sync
      - Deletes `zip_path` immediately afterward.
    """
    pack_name = zip_path.stem
    di_manifest = unpack_guitartechs_zip(zip_path, out_root, delete_zip=False)
    amp_manifest: List[Dict] = []

    if save_micamp and pack_name.lower() != "p3_music" and len(di_manifest) > 0:
        pack_dir = out_root / pack_name
        amp_dir = pack_dir / "micamp_22k"
        aln_dir = pack_dir / "aligned"

        # Estimate total 22kHz int16 footprint from already-unpacked DI durations (44.1 KB/sec)
        est_mb = sum(float(m["duration"]) for m in di_manifest) * (SR * 2.0) / (1024.0 * 1024.0)
        if est_mb > max_micamp_mb:
            print(
                f"[{pack_name}] Skipping micamp_22k (estimated {est_mb:.1f} MB > limit {max_micamp_mb:.1f} MB).",
                flush=True,
            )
        else:
            amp_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = [
                    n for n in zf.namelist()
                    if not n.startswith("__MACOSX") and not Path(n).name.startswith("._")
                ]
                amp_wavs: Dict[str, str] = {}
                for n in names:
                    low = n.lower()
                    if low.endswith(".wav") and "micamp" in low:
                        stem = Path(n).stem
                        key = stem[len("micamp_"):] if stem.lower().startswith("micamp_") else stem
                        amp_wavs[key] = n

                for m in di_manifest:
                    key = m["key"]
                    if key not in amp_wavs:
                        continue
                    aln_p = aln_dir / f"{key}.json"
                    if not aln_p.exists():
                        continue
                    rec = json.loads(aln_p.read_text())
                    raw_bytes = zf.read(amp_wavs[key])
                    audio_raw, src_sr = read_wav_bytes(raw_bytes)
                    audio_22k = downsample_to_22k(audio_raw, src_sr, SR)

                    # Measure residual shift vs already-aligned DI notes (typically ~0-3ms speaker distance)
                    res_shift_sec, res_z = estimate_midi_offset_sec(
                        audio_22k, rec["notes"], sr=SR, max_shift_sec=0.10
                    )
                    dst = amp_dir / f"{key}.wav"
                    save_wav(dst, audio_22k, SR)
                    amp_rec = {
                        "pack": pack_name,
                        "key": key,
                        "name": f"{pack_name}_micamp_{key}",
                        "duration": round(len(audio_22k) / float(SR), 3),
                        "residual_shift_vs_di_ms": round(res_shift_sec * 1000.0, 2),
                        "xcorr_z": round(res_z, 2),
                        "size_mb": round(dst.stat().st_size / (1024.0 * 1024.0), 2),
                    }
                    amp_manifest.append(amp_rec)
                    print(
                        f"  [micamp] {pack_name}/{key:24s} | {amp_rec['size_mb']:5.1f} MB | "
                        f"shift_vs_DI={amp_rec['residual_shift_vs_di_ms']:+5.1f}ms (z={res_z:5.1f})",
                        flush=True,
                    )

            (pack_dir / "micamp_manifest.json").write_text(json.dumps(amp_manifest, indent=2))
            tot_mb = sum(a["size_mb"] for a in amp_manifest)
            print(
                f"[{pack_name}] Saved {len(amp_manifest)} micamp_22k tracks ({tot_mb:.1f} MB total).",
                flush=True,
            )

    if delete_zip and len(di_manifest) > 0 and zip_path.exists():
        zip_path.unlink()
        print(f"[{pack_name}] Deleted {zip_path.name} after compacting DI + optional micamp.", flush=True)

    return di_manifest, amp_manifest


class GuitarTechsAmpCache:
    """
    Loads optional compact 22kHz Guitar-TECHS `micamp_22k/` amplifier recordings paired with
    XCorr-aligned notes into RAM. Strictly P1/P2 training packs only (forbids P3_music!).
    """

    def __init__(self, gt_root: Path, packs: List[str], min_xcorr_z: float = 3.0):
        self.items: List[Dict] = []
        for pack in packs:
            if pack.lower() == "p3_music":
                raise RuntimeError("ZERO-LEAKAGE GUARD: GuitarTechsAmpCache refuses P3_music!")
            pdir = gt_root / pack
            aln_dir = pdir / "aligned"
            amp_dir = pdir / "micamp_22k"
            if not aln_dir.exists() or not amp_dir.exists():
                continue
            amp_meta = {}
            mp = pdir / "micamp_manifest.json"
            if mp.exists():
                amp_meta = {r["key"]: r for r in json.loads(mp.read_text())}

            for jp in sorted(aln_dir.glob("*.json")):
                rec = json.loads(jp.read_text())
                if rec.get("xcorr_z", 0.0) < min_xcorr_z or len(rec.get("notes", [])) < 3:
                    continue
                wp = amp_dir / f"{rec['key']}.wav"
                if not wp.exists():
                    continue
                audio, sr = load_wav(wp)
                # Apply tiny residual mic-to-DI offset if strong and > 6ms
                notes = rec["notes"]
                am = amp_meta.get(rec["key"], {})
                res_ms = float(am.get("residual_shift_vs_di_ms", 0.0))
                res_z = float(am.get("xcorr_z", 0.0))
                if res_z >= 5.0 and abs(res_ms) >= 6.0:
                    shift_s = res_ms / 1000.0
                    dur = len(audio) / float(sr)
                    notes = [
                        {
                            **nt,
                            "onset": max(0.0, nt["onset"] + shift_s),
                            "offset": min(dur, max(nt["onset"] + shift_s + 0.015, nt["offset"] + shift_s)),
                        }
                        for nt in notes
                        if nt["offset"] + shift_s > 0.01 and nt["onset"] + shift_s < dur - 0.01
                    ]
                self.items.append({
                    "name": f"{rec['name']}_micamp",
                    "pack": f"{pack}_micamp",
                    "audio": audio,
                    "duration": len(audio) / float(sr),
                    "notes": notes,
                    "contours": None,
                    "xcorr_z": float(am.get("xcorr_z", rec["xcorr_z"])),
                    "applied_shift_ms": round(float(rec.get("applied_shift_ms", 0.0)) + (res_ms if (res_z >= 5.0 and abs(res_ms) >= 6.0) else 0.0), 2),
                })

    def __len__(self) -> int:
        return len(self.items)


def prepare_egset12_dir(eg_root: Path, delete_raw_wavs: bool = True) -> List[Dict]:
    """
    Compact EGSet12 (Zenodo 11406378) WAV + JAMS tracks into 22,050 Hz mono int16 WAVs +
    XCorr-verified aligned JSONs.
    """
    aud_dir = eg_root / "audio_22k"
    aln_dir = eg_root / "aligned"
    aud_dir.mkdir(parents=True, exist_ok=True)
    aln_dir.mkdir(parents=True, exist_ok=True)

    # Locate raw wav & jams anywhere under eg_root (excluding audio_22k)
    wavs = {p.stem: p for p in sorted(eg_root.rglob("*.wav")) if "audio_22k" not in p.parts}
    jams = {p.stem: p for p in sorted(eg_root.rglob("*.jams"))}
    common = sorted(set(wavs.keys()) & set(jams.keys()))
    manifest: List[Dict] = []

    for stem in common:
        raw_bytes = wavs[stem].read_bytes()
        audio_raw, src_sr = read_wav_bytes(raw_bytes)
        audio_22k = downsample_to_22k(audio_raw, src_sr, SR)
        dur = len(audio_22k) / float(SR)

        _jdur, notes, contours = parse_jams(jams[stem])
        shift_sec, z_score = estimate_midi_offset_sec(audio_22k, notes, sr=SR, max_shift_sec=0.15)
        applied_shift = shift_sec if (z_score >= 5.0 and abs(shift_sec * 1000.0) >= 8.0) else 0.0

        aligned_notes = [
            {
                **nt,
                "onset": max(0.0, nt["onset"] + applied_shift),
                "offset": min(dur, max(nt["onset"] + applied_shift + 0.015, nt["offset"] + applied_shift)),
            }
            for nt in notes
            if nt["offset"] + applied_shift > 0.01 and nt["onset"] + applied_shift < dur - 0.01
        ]
        aligned_contours = (
            [(t + applied_shift, m) for t, m in contours if 0.0 <= t + applied_shift <= dur]
            if contours else None
        )

        save_wav(aud_dir / f"{stem}.wav", audio_22k, SR)
        rec = {
            "id": stem,
            "name": f"egset12_{stem}",
            "pack": "egset12",
            "src_sr": src_sr,
            "duration": round(dur, 3),
            "raw_shift_ms": round(shift_sec * 1000.0, 2),
            "applied_shift_ms": round(applied_shift * 1000.0, 2),
            "xcorr_z": round(z_score, 2),
            "n_notes": len(aligned_notes),
            "n_contours": len(aligned_contours) if aligned_contours else 0,
            "notes": aligned_notes,
            "contours": aligned_contours,
        }
        (aln_dir / f"{stem}.json").write_text(json.dumps(rec))
        manifest.append({k: v for k, v in rec.items() if k not in ("notes", "contours")})
        print(
            f"  [EGSet12] {stem:24s} | dur={dur:5.1f}s (src={src_sr}Hz) | "
            f"notes={len(aligned_notes):4d} | shift={shift_sec*1000:+5.1f}ms (z={z_score:5.1f})",
            flush=True,
        )
        if delete_raw_wavs and wavs[stem].parent != aud_dir:
            wavs[stem].unlink()

    (eg_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


class EgSet12Cache:
    """Drop-in cache loader for EGSet12 (12 real electric guitar musical pieces + JAMS)."""

    def __init__(self, eg_root: Path):
        self.items: List[Dict] = []
        aln_dir = eg_root / "aligned"
        aud_dir = eg_root / "audio_22k"
        if not aln_dir.exists():
            return
        for jp in sorted(aln_dir.glob("*.json")):
            rec = json.loads(jp.read_text())
            wp = aud_dir / f"{rec['id']}.wav"
            if not wp.exists():
                continue
            audio, sr = load_wav(wp)
            contours = [tuple(c) for c in rec["contours"]] if rec.get("contours") else None
            self.items.append({
                "name": rec["name"],
                "pack": "egset12",
                "audio": audio,
                "duration": len(audio) / float(sr),
                "notes": rec["notes"],
                "contours": contours,
                "xcorr_z": float(rec.get("xcorr_z", 0.0)),
                "applied_shift_ms": float(rec.get("applied_shift_ms", 0.0)),
            })

    def __len__(self) -> int:
        return len(self.items)


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parent.parent / "data" / "guitar_techs"
    zips = [Path(p) for p in sys.argv[1:]]
    for zp in zips:
        unpack_guitartechs_with_amp(zp, root, delete_zip=True, save_micamp=True)

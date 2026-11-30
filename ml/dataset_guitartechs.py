"""
Guitar-TECHS (CC BY 4.0) Real Electric Guitar DI Unpacker, MIDI Parser & Acoustic XCorr Aligner.

- Stream-extracts ONLY clean electric DI WAVs (directinput/*.wav) and per-string MIDI (midi/*.mid)
  directly from Zenodo zips, downsampling to compact 22,050 Hz mono int16 WAVs and deleting the
  large zips immediately so disk footprint stays tiny (<100 MB).
- Pure-Python RIFF WAV reader (handles 16/24/32-bit PCM & 32-bit IEEE float) and pure-Python
  Standard MIDI File (SMF format 0/1) parser with full tempo-map support.
- Automatically measures & corrects the <=100ms recording setup offset documented by the
  Guitar-TECHS authors via model-free acoustic onset-flux vs MIDI-onset cross-correlation!
- Strict player-disjoint splits:
    * Train: P1_* and P2_* (single notes, techniques, scales)
    * Test:  P3_music (12 real electric guitar musical excerpts — strictly held out!)
"""

from __future__ import annotations
import json
import math
import struct
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

from frontend import SR, HOP, MIDI_MIN, MIDI_MAX, resample_linear
from synth_guitar import save_wav, load_wav


def read_wav_bytes(raw: bytes) -> Tuple[np.ndarray, int]:
    """Read 16/24/32-bit PCM or 32-bit IEEE float WAV from raw bytes into mono float32 [-1, 1]."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Not a RIFF/WAVE file")
    pos = 12
    audio_fmt = 1
    nch = 1
    sr = 44100
    bits = 16
    data_bytes = b""

    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csz = struct.unpack_from("<I", raw, pos + 4)[0]
        cdata = raw[pos + 8 : pos + 8 + csz]
        if cid == b"fmt ":
            audio_fmt, nch, sr, _br, _ba, bits = struct.unpack_from("<HHIIHH", cdata, 0)
            if audio_fmt == 0xFFFE and len(cdata) >= 26:
                # WAVE_FORMAT_EXTENSIBLE: check SubFormat GUID first 2 bytes
                audio_fmt = struct.unpack_from("<H", cdata, 24)[0]
        elif cid == b"data":
            data_bytes = cdata
        pos += 8 + csz + (csz & 1)

    if not data_bytes:
        raise ValueError("WAV missing data chunk")

    if audio_fmt == 3 and bits == 32:
        arr = np.frombuffer(data_bytes, dtype="<f4").astype(np.float32)
    elif audio_fmt == 1 and bits == 16:
        arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_fmt == 1 and bits == 24:
        b = np.frombuffer(data_bytes, dtype=np.uint8)
        n_samp = len(b) // 3
        b = b[: n_samp * 3].reshape(n_samp, 3)
        # Sign-extend 24-bit little-endian signed int into int32
        u = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        u = np.where(u >= 0x800000, u - 0x1000000, u)
        arr = u.astype(np.float32) / 8388608.0
    elif audio_fmt == 1 and bits == 32:
        arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV format={audio_fmt}, bits={bits}")

    if nch > 1:
        n_frames = len(arr) // nch
        arr = arr[: n_frames * nch].reshape(n_frames, nch).mean(axis=1)

    return arr.astype(np.float32), int(sr)


def downsample_to_22k(audio: np.ndarray, src_sr: int, dst_sr: int = SR) -> np.ndarray:
    """Anti-aliased causal-friendly downsampling to 22,050 Hz mono float32."""
    x = audio.astype(np.float32)
    if src_sr == dst_sr:
        return x
    if src_sr == 44100 and dst_sr == 22050:
        padded = np.pad(x, (1, 1), mode="edge")
        filt = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]
        return filt[::2].astype(np.float32)
    # Anti-aliasing binomial filter before linear interpolation for 48k/96k -> 22.05k
    if src_sr > dst_sr * 1.5:
        passes = 2 if src_sr >= dst_sr * 3 else 1
        for _ in range(passes):
            p = np.pad(x, (1, 1), mode="edge")
            x = 0.25 * p[:-2] + 0.50 * p[1:-1] + 0.25 * p[2:]
    return resample_linear(x, src_sr, dst_sr)


def _read_vlq(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def parse_midi_bytes(raw: bytes) -> Tuple[List[Dict], Dict]:
    """
    Parse Standard MIDI File (SMF format 0 or 1) into sorted note dicts:
      {'onset': float, 'offset': float, 'midi': int, 'velocity': float, 'channel': int}
    Handles tempo maps cleanly and returns diagnostic stats (n_pitch_bends, channels, tempo_events).
    """
    if len(raw) < 14 or raw[:4] != b"MThd":
        raise ValueError("Not a valid MIDI file")
    hdr_len = struct.unpack_from(">I", raw, 4)[0]
    _fmt, n_tracks, division = struct.unpack_from(">HHH", raw, 8)
    if division & 0x8000:
        raise ValueError("SMPTE MIDI time division not supported")
    tpq = int(division)

    pos = 8 + hdr_len
    tempo_changes: List[Tuple[int, int]] = [(0, 500000)]  # (tick, us_per_quarter)
    raw_events: List[Tuple[int, int, str, int, int, int]] = []  # (tick, seq, kind, ch, d1, d2)
    n_pitch_bends = 0
    seq = 0

    for _ in range(n_tracks):
        if pos + 8 > len(raw) or raw[pos : pos + 4] != b"MTrk":
            break
        tlen = struct.unpack_from(">I", raw, pos + 4)[0]
        end = min(len(raw), pos + 8 + tlen)
        p = pos + 8
        tick = 0
        running_status = 0

        while p < end:
            delta, p = _read_vlq(raw, p)
            tick += delta
            if p >= end:
                break
            status = raw[p]
            if status < 0x80:
                status = running_status
            else:
                p += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if p >= end:
                    break
                meta_type = raw[p]
                p += 1
                mlen, p = _read_vlq(raw, p)
                mdata = raw[p : p + mlen]
                p += mlen
                if meta_type == 0x51 and len(mdata) == 3:
                    us_per_q = (mdata[0] << 16) | (mdata[1] << 8) | mdata[2]
                    tempo_changes.append((tick, us_per_q))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                slen, p = _read_vlq(raw, p)
                p += slen
            else:
                ev_type = status & 0xF0
                ch = status & 0x0F
                if ev_type in (0xC0, 0xD0):
                    p += 1
                elif ev_type in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    if p + 2 > end:
                        break
                    d1, d2 = raw[p], raw[p + 1]
                    p += 2
                    seq += 1
                    if ev_type == 0x90 and d2 > 0:
                        raw_events.append((tick, seq, "on", ch, d1, d2))
                    elif ev_type == 0x80 or (ev_type == 0x90 and d2 == 0):
                        raw_events.append((tick, seq, "off", ch, d1, d2))
                    elif ev_type == 0xE0:
                        n_pitch_bends += 1
                else:
                    break
        pos = end

    # Build monotonic tempo segment table: (tick_start, sec_start, sec_per_tick)
    tempo_changes.sort(key=lambda x: x[0])
    # Deduplicate same-tick tempo events keeping the last
    dedup_tempo: List[Tuple[int, int]] = []
    for tk, us in tempo_changes:
        if dedup_tempo and dedup_tempo[-1][0] == tk:
            dedup_tempo[-1] = (tk, us)
        else:
            dedup_tempo.append((tk, us))

    segs: List[Tuple[int, float, float]] = []
    cur_t = 0
    cur_sec = 0.0
    cur_spt = 500000.0 / 1e6 / float(tpq)
    for tk, us in dedup_tempo:
        if tk > cur_t:
            cur_sec += (tk - cur_t) * cur_spt
            cur_t = tk
        cur_spt = float(us) / 1e6 / float(tpq)
        segs.append((cur_t, cur_sec, cur_spt))

    def tick_to_sec(tk: int) -> float:
        lo, hi = 0, len(segs) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if segs[mid][0] <= tk:
                lo = mid
            else:
                hi = mid - 1
        t0, s0, spt = segs[lo]
        return s0 + (tk - t0) * spt

    # Match Note-On / Note-Off per (channel, pitch)
    raw_events.sort(key=lambda e: (e[0], 0 if e[2] == "off" else 1, e[1]))
    active: Dict[Tuple[int, int], Tuple[float, int]] = {}
    notes: List[Dict] = []
    channels_seen = set()

    for tk, _sq, kind, ch, pitch, vel in raw_events:
        t_sec = tick_to_sec(tk)
        key = (ch, pitch)
        channels_seen.add(ch)
        if kind == "on":
            if key in active:
                on_t, on_vel = active[key]
                if t_sec - on_t >= 0.015 and MIDI_MIN <= pitch <= MIDI_MAX:
                    notes.append({
                        "onset": on_t,
                        "offset": t_sec,
                        "midi": int(pitch),
                        "exact_midi": float(pitch),
                        "velocity": float(on_vel) / 127.0,
                        "channel": int(ch),
                    })
            active[key] = (t_sec, vel)
        elif kind == "off":
            if key in active:
                on_t, on_vel = active.pop(key)
                if t_sec - on_t >= 0.015 and MIDI_MIN <= pitch <= MIDI_MAX:
                    notes.append({
                        "onset": on_t,
                        "offset": t_sec,
                        "midi": int(pitch),
                        "exact_midi": float(pitch),
                        "velocity": float(on_vel) / 127.0,
                        "channel": int(ch),
                    })

    # Close any lingering unclosed notes cleanly at last event + 0.1s
    last_t = tick_to_sec(raw_events[-1][0]) + 0.10 if raw_events else 0.0
    for (ch, pitch), (on_t, on_vel) in active.items():
        if last_t - on_t >= 0.015 and MIDI_MIN <= pitch <= MIDI_MAX:
            notes.append({
                "onset": on_t,
                "offset": last_t,
                "midi": int(pitch),
                "exact_midi": float(pitch),
                "velocity": float(on_vel) / 127.0,
                "channel": int(ch),
            })

    notes.sort(key=lambda n: (n["onset"], n["midi"]))
    stats = {
        "n_notes": len(notes),
        "n_pitch_bends": n_pitch_bends,
        "channels": sorted(channels_seen),
        "n_tempo_events": len(dedup_tempo),
    }
    return notes, stats


def estimate_midi_offset_sec(
    audio: np.ndarray,
    notes: List[Dict],
    sr: int = SR,
    hop: int = HOP,
    max_shift_sec: float = 0.25,
) -> Tuple[float, float]:
    """
    Model-free acoustic onset-flux vs MIDI onset cross-correlation!
    Returns (shift_sec, z_score) where adding `shift_sec` to MIDI timestamps aligns them
    with the acoustic DI waveform (i.e. aligned_time = raw_midi_time + shift_sec).
    """
    n_frames = len(audio) // hop
    if n_frames < 20 or len(notes) < 2:
        return 0.0, 0.0
    hop_sec = float(hop) / float(sr)

    # Pre-emphasized broadband log-RMS positive flux (sharply marks guitar pick transients)
    x = audio[: n_frames * hop].astype(np.float32)
    pe = np.empty_like(x)
    pe[0] = x[0]
    pe[1:] = x[1:] - 0.88 * x[:-1]
    frames = pe.reshape(n_frames, hop)
    e = np.log1p(120.0 * np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))
    flux = np.zeros(n_frames, dtype=np.float32)
    flux[1:] = np.maximum(0.0, e[1:] - e[:-1])
    flux = flux - flux.mean()
    f_norm = float(np.linalg.norm(flux)) + 1e-8

    # MIDI onset impulse train (deduplicated slightly across chord strums, smoothed with 3-tap triangle)
    imp = np.zeros(n_frames, dtype=np.float32)
    for n in notes:
        fi = int(round(float(n["onset"]) / hop_sec))
        if 0 <= fi < n_frames:
            imp[fi] = min(2.0, imp[fi] + 1.0)
    if imp.max() <= 0:
        return 0.0, 0.0
    imp = np.convolve(imp, np.array([0.35, 1.0, 0.35], dtype=np.float32), mode="same")
    imp = imp - imp.mean()
    i_norm = float(np.linalg.norm(imp)) + 1e-8

    # Evaluate correlation across integer frame lags `lag` in [-L, +L]
    # lag > 0 means acoustic flux occurs AFTER raw MIDI (so aligned_midi = raw_midi + lag * hop_sec)
    max_lag = int(round(max_shift_sec / hop_sec))
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int32)
    corrs = np.zeros(len(lags), dtype=np.float32)
    for idx, lag in enumerate(lags):
        if lag >= 0:
            c = float(np.dot(flux[lag:], imp[: n_frames - lag]))
        else:
            k = -lag
            c = float(np.dot(flux[: n_frames - k], imp[k:]))
        corrs[idx] = c / (f_norm * i_norm)

    best_i = int(np.argmax(corrs))
    peak = float(corrs[best_i])
    med = float(np.median(corrs))
    mad = float(np.median(np.abs(corrs - med))) + 1e-6
    z_score = (peak - med) / (1.4826 * mad)

    # Sub-frame parabolic interpolation around peak
    best_lag = float(lags[best_i])
    if 0 < best_i < len(corrs) - 1:
        y0, y1, y2 = float(corrs[best_i - 1]), float(corrs[best_i]), float(corrs[best_i + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9 and y1 >= y0 and y1 >= y2:
            best_lag += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))

    return best_lag * hop_sec, float(z_score)


def unpack_guitartechs_zip(
    zip_path: Path,
    out_root: Path,
    delete_zip: bool = True,
    apply_xcorr_align: bool = True,
    min_align_z: float = 4.0,
) -> List[Dict]:
    """
    Extract ONLY directinput WAVs (downsampled to 22,050 Hz mono int16) and MIDI annotations
    from a Guitar-TECHS zip, align MIDI to DI audio via acoustic XCorr, and optionally delete zip.
    """
    pack_name = zip_path.stem  # e.g. P1_singlenotes, P3_music, P1_techniques
    pack_dir = out_root / pack_name
    aud_dir = pack_dir / "audio_22k"
    mid_dir = pack_dir / "midi"
    aln_dir = pack_dir / "aligned"
    aud_dir.mkdir(parents=True, exist_ok=True)
    mid_dir.mkdir(parents=True, exist_ok=True)
    aln_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not Path(n).name.startswith("._")]
        di_wavs = {}
        mids = {}
        for n in names:
            low = n.lower()
            base = Path(n).name
            if low.endswith(".wav") and "directinput" in low:
                # Extract matching key suffix after "directinput_"
                stem = Path(base).stem
                key = stem[len("directinput_"):] if stem.lower().startswith("directinput_") else stem
                di_wavs[key] = n
            elif low.endswith(".mid") and "/midi/" in low:
                stem = Path(base).stem
                key = stem[len("midi_"):] if stem.lower().startswith("midi_") else stem
                mids[key] = n

        common_keys = sorted(set(di_wavs.keys()) & set(mids.keys()))
        print(f"[{pack_name}] Found {len(di_wavs)} DI WAVs, {len(mids)} MIDIs -> {len(common_keys)} matched pairs.")

        for key in common_keys:
            wav_raw = zf.read(di_wavs[key])
            mid_raw = zf.read(mids[key])

            audio_raw, src_sr = read_wav_bytes(wav_raw)
            audio_22k = downsample_to_22k(audio_raw, src_sr, SR)
            dur = len(audio_22k) / float(SR)

            notes, mid_stats = parse_midi_bytes(mid_raw)
            shift_sec, z_score = estimate_midi_offset_sec(audio_22k, notes, sr=SR)

            applied_shift = shift_sec if (apply_xcorr_align and z_score >= min_align_z) else 0.0
            aligned_notes = []
            for nt in notes:
                on = nt["onset"] + applied_shift
                off = nt["offset"] + applied_shift
                if off > 0.01 and on < dur - 0.01:
                    aligned_notes.append({
                        "onset": max(0.0, on),
                        "offset": min(dur, off),
                        "midi": nt["midi"],
                        "exact_midi": nt["exact_midi"],
                        "velocity": nt["velocity"],
                        "channel": nt["channel"],
                    })

            wav_out = aud_dir / f"{key}.wav"
            mid_out = mid_dir / f"{key}.mid"
            aln_out = aln_dir / f"{key}.json"
            save_wav(wav_out, audio_22k, SR)
            mid_out.write_bytes(mid_raw)

            rec = {
                "pack": pack_name,
                "key": key,
                "name": f"{pack_name}_{key}",
                "src_sr": src_sr,
                "duration": dur,
                "raw_shift_ms": round(shift_sec * 1000.0, 2),
                "applied_shift_ms": round(applied_shift * 1000.0, 2),
                "xcorr_z": round(z_score, 2),
                "n_notes": len(aligned_notes),
                "n_pitch_bends": mid_stats["n_pitch_bends"],
                "notes": aligned_notes,
            }
            aln_out.write_text(json.dumps(rec))
            manifest.append({k: v for k, v in rec.items() if k != "notes"})
            print(
                f"  {pack_name}/{key:24s} | dur={dur:6.1f}s (src={src_sr}Hz) | "
                f"notes={len(aligned_notes):4d} | bends={mid_stats['n_pitch_bends']:4d} | "
                f"shift={shift_sec*1000:+6.1f}ms (z={z_score:5.1f}, applied={applied_shift*1000:+6.1f}ms)"
            )

    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if delete_zip and len(manifest) > 0:
        zip_path.unlink()
        print(f"[{pack_name}] Deleted {zip_path.name} after compacting {len(manifest)} DI tracks.")
    return manifest


class GuitarTechsCache:
    """Loads compact 22kHz Guitar-TECHS DI tracks + XCorr-aligned MIDI notes into RAM."""

    def __init__(self, gt_root: Path, packs: List[str], min_xcorr_z: float = 4.0):
        self.items: List[Dict] = []
        for pack in packs:
            pdir = gt_root / pack
            aln_dir = pdir / "aligned"
            aud_dir = pdir / "audio_22k"
            if not aln_dir.exists():
                continue
            for jp in sorted(aln_dir.glob("*.json")):
                rec = json.loads(jp.read_text())
                if rec.get("xcorr_z", 0.0) < min_xcorr_z or len(rec.get("notes", [])) < 3:
                    continue
                wp = aud_dir / f"{rec['key']}.wav"
                if not wp.exists():
                    continue
                audio, sr = load_wav(wp)
                self.items.append({
                    "name": rec["name"],
                    "pack": pack,
                    "audio": audio,
                    "duration": len(audio) / float(sr),
                    "notes": rec["notes"],
                    "contours": None,  # uses note exact_midi Gaussian fallback cleanly
                    "xcorr_z": rec["xcorr_z"],
                    "applied_shift_ms": rec["applied_shift_ms"],
                })

    def __len__(self) -> int:
        return len(self.items)


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parent.parent / "data" / "guitar_techs"
    zips = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else sorted(root.glob("*.zip"))
    for zp in zips:
        unpack_guitartechs_zip(zp, root, delete_zip=True)

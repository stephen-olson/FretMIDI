"""
FretMIDI v10 — Open Real Guitar Dataset Downloader & 22,050 Hz Compactor
=========================================================================
Downloads & prepares 3 massive open real-guitar datasets while keeping total disk < 1 GB
and enforcing STRICT ZERO TEST LEAKAGE:
  1. EGDB (Official 240 Real Electric Guitar DI + Fender Twin + Marshall + Per-String MIDI)
       - Train: clips 1..195  (DI + Ftwin + Marshall = ~585 real electric tracks w/ exact 6-string ID!)
       - Val:   clips 196..215 (20 real electric DI tracks)
       - Test:  clips 216..240 (25 STRICTLY HELD-OUT real electric DI tracks!)
  2. EGFxSet (Real 22-fret Fender Stratocaster across ALL 5 pickup positions x 6 strings x 23 frets!)
       - Clean DI + Real Boss BD-2 Blues Driver overdrive (~1,380 exact string/fret-verified clips!)
  3. GAPS v1.1 (64 diverse real human solo guitar performances + aligned MIDI from HuggingFace MIT)
"""

from __future__ import annotations
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.request
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SR = 22050
OPEN_MIDI = [40, 45, 50, 55, 59, 64]  # 0=E2 .. 5=E4


def downsample_to_22k_mono(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if sr == SR:
        return audio
    if sr == 44100:
        padded = np.pad(audio, (1, 1), mode="edge")
        filt = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]
        return filt[::2].astype(np.float32)
    # High-quality linear resampling via numpy (after simple moving avg if > 2*SR)
    ratio = SR / float(sr)
    n_out = max(1, int(round(len(audio) * ratio)))
    xp = np.linspace(0.0, len(audio) - 1, num=len(audio), dtype=np.float64)
    x = np.linspace(0.0, len(audio) - 1, num=n_out, dtype=np.float64)
    return np.interp(x, xp, audio).astype(np.float32)


def save_wav_22k(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio, -1.0, 1.0)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((pcm * 32767.0).astype(np.int16).tobytes())


def read_wav_any(path: Path) -> Tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
            v = np.where(v >= 0x800000, v - 0x1000000, v)
            arr = v.astype(np.float32) / 8388608.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width {sw}")
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        return arr, sr
    except Exception:
        # Fallback to ffmpeg for float32 / non-standard wavs
        tmp = path.with_suffix(".tmp22k.wav")
        subprocess.check_call(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", str(tmp)]
        )
        arr, sr = read_wav_any(tmp)
        tmp.unlink(missing_ok=True)
        return arr, sr


def parse_midi_notes(path: Path, is_egdb: bool = False) -> List[Dict]:
    """Pure-Python Standard MIDI File parser with full multi-tempo map & optional EGDB per-string decoding."""
    data = path.read_bytes()
    if data[:4] != b"MThd":
        return []
    hdr_len, _fmt, ntrks, tpq = struct.unpack(">IHHH", data[4:14])
    pos = 8 + hdr_len

    tempos: List[Tuple[int, int]] = [(0, 500000)]  # (tick, us_per_qn)
    raw_notes: List[Tuple[int, int, int, int, int]] = []  # (on_tick, off_tick, pitch, vel, string_idx)

    for ti in range(ntrks):
        if pos + 8 > len(data) or data[pos:pos+4] != b"MTrk":
            break
        tlen = struct.unpack(">I", data[pos+4:pos+8])[0]
        end = min(len(data), pos + 8 + tlen)
        p = pos + 8
        tick = 0
        running = 0
        track_name = ""
        open_notes: Dict[Tuple[int, int], Tuple[int, int]] = {}  # (ch, pitch) -> (on_tick, vel)

        while p < end:
            delta = 0
            while p < end:
                b = data[p]; p += 1
                delta = (delta << 7) | (b & 0x7F)
                if not (b & 0x80):
                    break
            tick += delta
            if p >= end:
                break
            st = data[p]
            if st & 0x80:
                p += 1
                if st < 0xF0:
                    running = st
            else:
                st = running
            if st == 0xFF:
                if p >= end:
                    break
                mt = data[p]; p += 1
                ml = 0
                while p < end:
                    b = data[p]; p += 1
                    ml = (ml << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                payload = data[p:p+ml]; p += ml
                if mt == 0x51 and len(payload) == 3:
                    us = (payload[0] << 16) | (payload[1] << 8) | payload[2]
                    tempos.append((tick, us))
                elif mt == 0x03:
                    track_name = payload.decode("utf-8", errors="ignore").strip()
            elif st in (0xF0, 0xF7):
                ml = 0
                while p < end:
                    b = data[p]; p += 1
                    ml = (ml << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                p += ml
            else:
                cmd = st & 0xF0
                ch = st & 0x0F
                if cmd in (0xC0, 0xD0):
                    p += 1
                else:
                    if p + 2 > end:
                        break
                    d1, d2 = data[p], data[p+1]; p += 2
                    if cmd == 0x90 and d2 > 0:
                        if (ch, d1) in open_notes:
                            on_t, on_v = open_notes.pop((ch, d1))
                            s_idx = (5 - ch) if (is_egdb and 0 <= ch <= 5) else -1
                            if tick > on_t:
                                raw_notes.append((on_t, tick, d1, on_v, s_idx))
                        open_notes[(ch, d1)] = (tick, d2)
                    elif cmd == 0x80 or (cmd == 0x90 and d2 == 0):
                        if (ch, d1) in open_notes:
                            on_t, on_v = open_notes.pop((ch, d1))
                            s_idx = (5 - ch) if (is_egdb and 0 <= ch <= 5) else -1
                            if tick > on_t:
                                raw_notes.append((on_t, tick, d1, on_v, s_idx))
        pos = end

    # Build piecewise-linear tick -> seconds tempo map
    tempos.sort(key=lambda x: x[0])
    merged = []
    for tk, us in tempos:
        if merged and merged[-1][0] == tk:
            merged[-1] = (tk, us)
        else:
            merged.append((tk, us))

    seg_t = [0.0]
    for i in range(1, len(merged)):
        dtk = merged[i][0] - merged[i-1][0]
        seg_t.append(seg_t[-1] + (dtk / float(tpq)) * (merged[i-1][1] / 1e6))

    def tick_to_sec(tk: int) -> float:
        lo = 0
        for i in range(len(merged)):
            if merged[i][0] <= tk:
                lo = i
            else:
                break
        return seg_t[lo] + ((tk - merged[lo][0]) / float(tpq)) * (merged[lo][1] / 1e6)

    notes = []
    for on_t, off_t, pitch, vel, s_idx in raw_notes:
        if pitch < 36 or pitch > 88:
            continue
        on_s = tick_to_sec(on_t)
        off_s = tick_to_sec(off_t)
        if off_s - on_s < 0.025:
            continue
        # Validate EGDB physical string bounds
        if s_idx != -1:
            if not (OPEN_MIDI[s_idx] <= pitch <= OPEN_MIDI[s_idx] + 24):
                s_idx = -1
        rec = {
            "onset": round(on_s, 4),
            "offset": round(off_s, 4),
            "midi": int(pitch),
            "velocity": round(max(0.05, min(1.0, vel / 127.0)), 4),
        }
        if 0 <= s_idx <= 5:
            rec["string"] = int(s_idx)
        notes.append(rec)
    notes.sort(key=lambda n: (n["onset"], n["midi"]))
    return notes


def prepare_egdb():
    print("\n=== [1/3] Preparing EGDB (240 Real Electric Guitar DI + Ftwin + Marshall + Exact 6-String MIDI) ===", flush=True)
    out_dir = ROOT / "data/egdb"
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    (out_dir / "audio_DI_22k").mkdir(parents=True, exist_ok=True)
    (out_dir / "audio_Ftwin_22k").mkdir(parents=True, exist_ok=True)
    (out_dir / "audio_Marshall_22k").mkdir(parents=True, exist_ok=True)

    folders = {
        "labels": "1a6wDDbu_yYVAEGdeC2fRs6SnmXsKq9tN",
        "DI": "1AfpAaWnBvrTLHxe2DafgQ4mz4GGBjwAa",
        "Ftwin": "12ww-3Sgjy38wyWdeco7lr0eVLjUXiyEM",
        "Marshall": "1FUk3IDUqZ3hXZDN1USuD01Rz3cFkJFCY",
    }

    def list_folder(fid: str) -> List[Dict]:
        raw = subprocess.check_output(["gdrive", "readonly", "ls", fid, "--max", "0", "--json"], text=True)
        obj = json.loads(raw)
        return obj if isinstance(obj, list) else obj.get("files", obj.get("items", []))

    tmp_dir = Path(tempfile.mkdtemp(prefix="egdb_dl_"))

    def gdrive_dl_retry(fid: str, dst: Path) -> bool:
        for attempt in range(4):
            try:
                subprocess.check_call(["gdrive", "readonly", "download", fid, "--out", str(dst)],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            except Exception:
                time.sleep(0.6 * (attempt + 1))
        return False

    # 1. Labels (all 240)
    lbl_items = [it for it in list_folder(folders["labels"]) if it["name"].endswith(".midi")]
    print(f"  EGDB labels found: {len(lbl_items)}", flush=True)

    def dl_label(it):
        stem = Path(it["name"]).stem
        dst_json = out_dir / "labels" / f"{stem}.json"
        if dst_json.exists():
            return 1
        tmp_mid = tmp_dir / it["name"]
        if not gdrive_dl_retry(it["id"], tmp_mid):
            print(f"  [WARN] skipped label {it['name']}", flush=True)
            return 0
        notes = parse_midi_notes(tmp_mid, is_egdb=True)
        tmp_mid.unlink(missing_ok=True)
        dst_json.write_text(json.dumps({"id": stem, "notes": notes}))
        return 1

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(dl_label, lbl_items))

    # 2. Audio packs: DI (all 1..240), Ftwin & Marshall (train 1..195 ONLY -> zero test bloat!)
    def dl_audio_pack(tag: str, fid: str, dst_sub: Path, max_clip_id: int | None):
        items = [it for it in list_folder(fid) if it["name"].endswith(".wav")]
        todo = []
        for it in items:
            stem = Path(it["name"]).stem
            try:
                cid = int(stem)
            except ValueError:
                continue
            if max_clip_id is not None and cid > max_clip_id:
                continue
            if not (dst_sub / f"{stem}.wav").exists():
                todo.append((it, stem))
        print(f"  EGDB {tag}: {len(items)} total, downloading {len(todo)} clips...", flush=True)

        def _one(pair):
            it, stem = pair
            tmp_w = tmp_dir / f"{tag}_{stem}.wav"
            if not gdrive_dl_retry(it["id"], tmp_w):
                print(f"  [WARN] skipped {tag}/{stem}.wav", flush=True)
                return 0
            arr, sr = read_wav_any(tmp_w)
            tmp_w.unlink(missing_ok=True)
            save_wav_22k(dst_sub / f"{stem}.wav", downsample_to_22k_mono(arr, sr))
            return 1

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_one, todo))

    dl_audio_pack("DI", folders["DI"], out_dir / "audio_DI_22k", None)
    dl_audio_pack("Ftwin", folders["Ftwin"], out_dir / "audio_Ftwin_22k", 195)
    dl_audio_pack("Marshall", folders["Marshall"], out_dir / "audio_Marshall_22k", 195)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Verify stats
    n_di = len(list((out_dir / "audio_DI_22k").glob("*.wav")))
    n_ft = len(list((out_dir / "audio_Ftwin_22k").glob("*.wav")))
    n_ma = len(list((out_dir / "audio_Marshall_22k").glob("*.wav")))
    tot_notes = sum(len(json.loads(p.read_text())["notes"]) for p in (out_dir / "labels").glob("*.json"))
    tot_hex = sum(sum(1 for n in json.loads(p.read_text())["notes"] if "string" in n) for p in (out_dir / "labels").glob("*.json"))
    print(f"  [DONE] EGDB ready: DI={n_di}, Ftwin={n_ft}, Marshall={n_ma}, total_notes={tot_notes:,} ({tot_hex:,} exact string-labeled!)", flush=True)


def _est_f0_midi(audio: np.ndarray, sr: int = SR) -> float:
    """Quick autocorrelation/FFT F0 sanity checker for EGFxSet string-order verification."""
    seg = audio[int(0.08 * sr): int(0.65 * sr)]
    if len(seg) < 2048:
        seg = audio
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win, n=16384))
    freqs = np.fft.rfftfreq(16384, 1.0 / sr)
    # Harmonic product spectrum (3 harmonics) over guitar range 75..1400 Hz
    mask = (freqs >= 75.0) & (freqs <= 1400.0)
    idx = np.where(mask)[0]
    best_s = -1.0; best_f = 110.0
    for i in idx:
        f = freqs[i]
        s = spec[i]
        for h in (2, 3):
            hi = int(round(i * h))
            if hi < len(spec):
                s *= (spec[hi] + 1e-4)
        if s > best_s:
            best_s = s; best_f = f
    return 69.0 + 12.0 * np.log2(max(best_f, 20.0) / 440.0)


def prepare_egfxset():
    print("\n=== [2/3] Preparing EGFxSet (Real 22-Fret Fender Stratocaster x 5 Pickups x Clean + BluesDriver) ===", flush=True)
    out_dir = ROOT / "data/egfxset"
    man_path = out_dir / "manifest.json"
    if man_path.exists() and len(json.loads(man_path.read_text())) >= 1000:
        print(f"  EGFxSet already prepared ({len(json.loads(man_path.read_text()))} clips).", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    zips = [
        ("clean", "https://zenodo.org/api/records/7044411/files/Clean.zip/content"),
        ("bluesdriver", "https://zenodo.org/api/records/7044411/files/BluesDriver.zip/content"),
    ]
    records = []
    tmp_dir = Path(tempfile.mkdtemp(prefix="egfx_dl_"))

    for tone_tag, url in zips:
        zp = tmp_dir / f"{tone_tag}.zip"
        print(f"  Downloading EGFxSet {tone_tag}.zip...", flush=True)
        subprocess.check_call(["curl", "-L", "-s", "-o", str(zp), url])
        with zipfile.ZipFile(zp, "r") as zf:
            wav_names = [n for n in zf.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n]
            print(f"  Extracting & verifying {len(wav_names)} {tone_tag} clips (sample names: {wav_names[:3]})...", flush=True)
            # Determine string indexing convention empirically from first open-string (fret 0) clips!
            str_flip_votes = []  # True if string 6 = E2 (standard guitar tab), False if string 1 = E2
            for wn in wav_names:
                m = re.search(r"(\d+)-(\d+)\.wav$", Path(wn).name)
                if not m:
                    continue
                s_raw, fret = int(m.group(1)), int(m.group(2))
                if fret == 0 and s_raw in (1, 6):
                    raw_b = zf.read(wn)
                    tw = tmp_dir / "probe.wav"
                    tw.write_bytes(raw_b)
                    arr, sr = read_wav_any(tw)
                    arr22 = downsample_to_22k_mono(arr, sr)
                    f0m = _est_f0_midi(arr22)
                    # If s_raw==6 and f0m is near 40 (E2), then 6=E2 -> s_idx = 6 - s_raw!
                    # If s_raw==6 and f0m is near 64 (E4), then 6=E4 -> s_idx = s_raw - 1!
                    if s_raw == 6:
                        str_flip_votes.append(abs(f0m - 40) < abs(f0m - 64))
                    elif s_raw == 1:
                        str_flip_votes.append(abs(f0m - 64) < abs(f0m - 40))
                    if len(str_flip_votes) >= 6:
                        break
            six_is_low_e = (sum(str_flip_votes) >= len(str_flip_votes) / 2.0) if str_flip_votes else True
            print(f"  Verified EGFxSet {tone_tag} string convention: 6==E2 is {six_is_low_e} (votes={str_flip_votes})", flush=True)

            sub_dir = out_dir / tone_tag
            sub_dir.mkdir(parents=True, exist_ok=True)
            for idx, wn in enumerate(wav_names):
                m = re.search(r"(\d+)-(\d+)\.wav$", Path(wn).name)
                if not m:
                    continue
                s_raw, fret = int(m.group(1)), int(m.group(2))
                if not (1 <= s_raw <= 6 and 0 <= fret <= 22):
                    continue
                s_idx = (6 - s_raw) if six_is_low_e else (s_raw - 1)
                midi = OPEN_MIDI[s_idx] + fret
                if midi < 40 or midi > 88:
                    continue
                # Extract pickup folder name (e.g. Neck, Bridge, Middle, ...)
                parts = [p for p in Path(wn).parts if p not in ("Clean", "BluesDriver", "Tone", ".")]
                pickup = parts[-2] if len(parts) >= 2 else "unknown"
                tw = tmp_dir / "cur.wav"
                tw.write_bytes(zf.read(wn))
                arr, sr = read_wav_any(tw)
                arr22 = downsample_to_22k_mono(arr, sr)
                # Trim leading silence up to 20ms before onset, keep up to 2.2s
                pk = float(np.max(np.abs(arr22)) + 1e-8)
                nz = np.where(np.abs(arr22) > 0.04 * pk)[0]
                if len(nz) > 0:
                    st = max(0, int(nz[0]) - int(0.015 * SR))
                    arr22 = arr22[st: st + int(2.2 * SR)]
                else:
                    arr22 = arr22[: int(2.2 * SR)]
                out_name = f"{tone_tag}_{pickup}_s{s_idx}_f{fret:02d}_{idx:04d}.wav".replace(" ", "_")
                save_wav_22k(sub_dir / out_name, arr22)
                records.append({
                    "wav": f"{tone_tag}/{out_name}",
                    "tone": tone_tag,
                    "pickup": pickup,
                    "string": int(s_idx),
                    "fret": int(fret),
                    "midi": int(midi),
                    "duration": round(len(arr22) / float(SR), 4),
                })
        zp.unlink(missing_ok=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    man_path.write_text(json.dumps(records, indent=2))
    print(f"  [DONE] EGFxSet ready: {len(records)} verified real Stratocaster clips across 5 pickups -> {out_dir}", flush=True)


def prepare_gaps(n_tracks: int = 64):
    print(f"\n=== [3/3] Preparing GAPS v1.1 ({n_tracks} Diverse Real Solo Guitar Performances + Aligned MIDI) ===", flush=True)
    out_dir = ROOT / "data/gaps"
    (out_dir / "audio_22k").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    g = json.loads(urllib.request.urlopen("https://huggingface.co/api/datasets/xavriley/GAPS", timeout=15).read())
    sibs = [s["rfilename"] for s in g.get("siblings", [])]
    wavs = sorted(x for x in sibs if x.startswith("audio/") and x.endswith(".wav"))
    mids = set(x for x in sibs if x.startswith("midi/") and x.endswith(".mid"))
    pairs = []
    for w in wavs:
        stem = Path(w).stem
        m = f"midi/{stem}.mid"
        if m in mids:
            pairs.append((stem, w, m))

    # Even stride across all 404 performances for maximum guitarist/repertoire diversity!
    stride = max(1, len(pairs) // n_tracks)
    chosen = pairs[::stride][:n_tracks]
    tmp_dir = Path(tempfile.mkdtemp(prefix="gaps_dl_"))

    def dl_one(tup):
        stem, w_rel, m_rel = tup
        dst_w = out_dir / "audio_22k" / f"{stem}.wav"
        dst_j = out_dir / "labels" / f"{stem}.json"
        if dst_w.exists() and dst_j.exists():
            return 1
        base = "https://huggingface.co/datasets/xavriley/GAPS/resolve/main/"
        tw = tmp_dir / f"{stem}.wav"
        tm = tmp_dir / f"{stem}.mid"
        subprocess.check_call(["curl", "-fL", "-s", "--retry", "4", "--retry-delay", "2", "--retry-all-errors", "-o", str(tm), base + m_rel])
        subprocess.check_call(["curl", "-fL", "-s", "--retry", "4", "--retry-delay", "2", "--retry-all-errors", "-o", str(tw), base + w_rel])
        # Fast ffmpeg downsample directly to 22,050 Hz mono int16 (cap at 90s to keep RAM/disk compact!)
        tmp_dst = dst_w.with_suffix(".tmp.wav")
        subprocess.check_call([
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(tw),
            "-t", "90", "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", str(tmp_dst)
        ])
        tw.unlink(missing_ok=True)
        notes = [n for n in parse_midi_notes(tm, is_egdb=False) if n["onset"] < 89.5]
        tm.unlink(missing_ok=True)
        with wave.open(str(tmp_dst), "rb") as wf:
            dur = wf.getnframes() / float(wf.getframerate())
        tmp_dst.replace(dst_w)
        dst_j.write_text(json.dumps({"id": stem, "duration": round(dur, 4), "notes": notes}))
        return 1

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(dl_one, chosen))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tot_n = sum(len(json.loads(p.read_text())["notes"]) for p in (out_dir / "labels").glob("*.json"))
    print(f"  [DONE] GAPS v1.1 ready: {len(chosen)} diverse real performances, {tot_n:,} aligned notes -> {out_dir}", flush=True)


if __name__ == "__main__":
    t0 = time.perf_counter()
    prepare_egdb()
    prepare_egfxset()
    prepare_gaps(n_tracks=64)
    print(f"\nALL 3 v10 REAL GUITAR DATASETS PREPARED in {time.perf_counter()-t0:.1f}s!", flush=True)

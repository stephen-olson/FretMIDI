"""
GuitarSet Dataset Unpacker, Compactor & Strict Player-Disjoint Loader.

- Unpacks audio_mono-pickup_mix.zip directly into compact 22,050 Hz mono int16 WAVs
  and immediately deletes the zip + 44.1 kHz originals (keeps disk footprint ~300 MB).
- Parses exact per-string JAMS ground truth (note_midi + 5.8ms pitch_contour).
- Enforces strict PLAYER-DISJOINT splits:
    * Train: Players 00, 01, 02, 03 (240 real recordings)
    * Val:   Player 04 (60 real recordings)
    * Test:  Player 05 (60 real recordings — strictly held out!)
"""

from __future__ import annotations
import json
import math
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

from frontend import (
    CausalFrontend, SR, HOP, MIDI_MIN, MIDI_MAX, N_SEMITONES, BINS_PER_SEMITONE, N_BINS,
    resample_linear,
)
from synth_guitar import save_wav, load_wav, hz_to_midi


def prepare_guitarset_audio(gs_dir: Path) -> int:
    """
    Extract audio_mono-pickup_mix.zip -> resample to 22,050 Hz mono WAVs in gs_dir/audio_22k
    and delete the 651MB zip immediately to preserve disk space.
    """
    zip_path = gs_dir / "audio_mono-pickup_mix.zip"
    out_dir = gs_dir / "audio_22k"
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = list(out_dir.glob("*.wav"))
    if len(existing) >= 355 and not zip_path.exists():
        print(f"GuitarSet 22kHz audio already prepared ({len(existing)} files).")
        return len(existing)

    if not zip_path.exists():
        raise FileNotFoundError(f"Missing {zip_path}")

    import io
    import wave

    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        wav_names = [n for n in zf.namelist() if n.endswith(".wav") and not n.startswith("__MACOSX")]
        print(f"Converting {len(wav_names)} GuitarSet pickup WAVs to compact 22,050 Hz mono...")
        for name in wav_names:
            base = Path(name).name
            # Strip trailing _mix.wav to match JAMS stem cleanly
            stem = base.replace("_mix.wav", "")
            dst = out_dir / f"{stem}.wav"
            if dst.exists():
                count += 1
                continue
            raw_bytes = zf.read(name)
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                sr = wf.getframerate()
                nch = wf.getnchannels()
                sw = wf.getsampwidth()
                pcm = wf.readframes(wf.getnframes())
            if sw == 2:
                audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 4:
                audio = np.frombuffer(pcm, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                continue
            if nch > 1:
                audio = audio.reshape(-1, nch).mean(axis=1)
            if sr == 44100:
                # Anti-aliased causal-friendly 2:1 decimation via 3-tap binomial [0.25, 0.5, 0.25]
                padded = np.pad(audio, (1, 1), mode="edge")
                filt = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]
                audio_22k = filt[::2].astype(np.float32)
            else:
                audio_22k = resample_linear(audio, sr, SR)
            save_wav(dst, audio_22k, SR)
            count += 1

    # Free 651 MB immediately!
    zip_path.unlink()
    print(f"Converted {count} tracks to {out_dir} and deleted {zip_path.name}.")
    return count


def parse_jams(jams_path: Path) -> Tuple[float, List[Dict], List[Tuple[float, float]]]:
    """
    Parse a GuitarSet JAMS file into:
      duration: float (sec)
      notes: list of {'onset', 'offset', 'midi', 'string', 'exact_midi'}
      contours: list of (time_sec, exact_midi) across all 6 strings for voiced frames
    """
    d = json.loads(jams_path.read_text())
    duration = float(d.get("file_metadata", {}).get("duration", 0.0))

    notes: List[Dict] = []
    contours: List[Tuple[float, float]] = []

    for ann in d.get("annotations", []):
        ns = ann.get("namespace")
        src = ann.get("annotation_metadata", {}).get("data_source", "0")
        string_idx = int(src) if str(src).isdigit() else 0
        data = ann.get("data")

        if ns == "note_midi":
            if isinstance(data, list):
                for item in data:
                    t0 = float(item["time"])
                    dur = float(item["duration"])
                    val = float(item["value"])
                    m = int(round(val))
                    if MIDI_MIN <= m <= MIDI_MAX and dur >= 0.015:
                        notes.append({
                            "onset": t0,
                            "offset": t0 + dur,
                            "midi": m,
                            "exact_midi": val,
                            "string": string_idx,
                        })
            elif isinstance(data, dict):
                times = data.get("time", [])
                durs = data.get("duration", [])
                vals = data.get("value", [])
                for t0, dur, val in zip(times, durs, vals):
                    m = int(round(float(val)))
                    if MIDI_MIN <= m <= MIDI_MAX and float(dur) >= 0.015:
                        notes.append({
                            "onset": float(t0),
                            "offset": float(t0) + float(dur),
                            "midi": m,
                            "exact_midi": float(val),
                            "string": string_idx,
                        })

        elif ns == "pitch_contour":
            if isinstance(data, dict):
                times = data.get("time", [])
                vals = data.get("value", [])
                for t0, v in zip(times, vals):
                    if isinstance(v, dict) and v.get("voiced", False):
                        hz = float(v.get("frequency", 0.0))
                        if hz > 55.0:
                            m = hz_to_midi(hz)
                            if (MIDI_MIN - 0.5) <= m <= (MIDI_MAX + 0.5):
                                contours.append((float(t0), m))
            elif isinstance(data, list):
                for item in data:
                    v = item.get("value", {})
                    if isinstance(v, dict) and v.get("voiced", False):
                        hz = float(v.get("frequency", 0.0))
                        if hz > 55.0:
                            m = hz_to_midi(hz)
                            if (MIDI_MIN - 0.5) <= m <= (MIDI_MAX + 0.5):
                                contours.append((float(item["time"]), m))

    notes.sort(key=lambda n: (n["onset"], n["midi"]))
    return duration, notes, contours


def build_frame_targets(
    n_frames: int,
    notes: List[Dict],
    contours: Optional[List[Tuple[float, float]]] = None,
    sr: int = SR,
    hop: int = HOP,
    return_offset: bool = False,
):
    """
    Build strictly CAUSAL training targets aligned with CausalFrontend frames
    (frame t ends at t_end = (t + 1) * hop / sr).

    Returns:
        frame_tgt:  (T, 53) float32 in {0, 1}
        onset_tgt:  (T, 53) float32 in [0, 1] (high-res causal onset window: +0..+3 frames)
        fine_tgt:   (T, 159) float32 in [0, 1] (Gaussian pitch contour, sigma=0.55 bins)
        offset_tgt: (T, 53) float32 in [0, 1] (only when return_offset=True; causal release +0..+3 frames)
    """
    hop_sec = float(hop) / float(sr)
    chunk_dur = n_frames * hop_sec
    frame_tgt = np.zeros((n_frames, N_SEMITONES), dtype=np.float32)
    onset_tgt = np.zeros((n_frames, N_SEMITONES), dtype=np.float32)
    fine_tgt = np.zeros((n_frames, N_BINS), dtype=np.float32)
    offset_tgt = np.zeros((n_frames, N_SEMITONES), dtype=np.float32) if return_offset else None

    for n in notes:
        m = int(n["midi"])
        if not (MIDI_MIN <= m <= MIDI_MAX):
            continue
        s = m - MIDI_MIN
        t_on = float(n["onset"])
        t_off = float(n["offset"])

        # Frame index when onset first enters the causal window (t_end >= t_on)
        f_on_exact = t_on / hop_sec
        f_on = int(math.floor(f_on_exact))
        frac = float(np.clip(f_on_exact - f_on, 0.0, 1.0))
        f_off = int(round(t_off / hop_sec))

        # Active frame target starts 1 frame (~5.8ms) after onset so causal window has audio
        f_start = max(0, f_on + 1)
        f_end = min(n_frames, max(f_start + 1, f_off))
        if f_start < n_frames:
            frame_tgt[f_start:f_end, s] = 1.0

        # High-resolution strictly-causal onset target (peaks at +1..+2 frames = ~6-17ms latency!)
        # Only place onset targets when onset wasn't truncated at the chunk's left boundary
        if not n.get("truncated_start", False):
            onset_weights = (
                (0, 0.35 * (1.0 - frac)),
                (1, 1.0),
                (2, 1.0),
                (3, 0.55 + 0.35 * frac),
            )
            for df, w in onset_weights:
                fi = f_on + df
                if 0 <= fi < n_frames and w > onset_tgt[fi, s]:
                    onset_tgt[fi, s] = w

        # Strictly-causal offset release target (only when note actually ends inside chunk!)
        if offset_tgt is not None and (not n.get("truncated_end", False)) and t_off < chunk_dur - 0.004:
            f_off_exact = t_off / hop_sec
            fo = int(math.floor(f_off_exact))
            off_frac = float(np.clip(f_off_exact - fo, 0.0, 1.0))
            for df, w in (
                (0, 0.45 * (1.0 - off_frac)),
                (1, 1.0),
                (2, 0.75),
                (3, 0.30 + 0.25 * off_frac),
            ):
                fi = fo + df
                if 0 <= fi < n_frames and w > offset_tgt[fi, s]:
                    offset_tgt[fi, s] = w

        # Fallback fine target from note MIDI if pitch_contour isn't provided
        if contours is None:
            exact_m = float(n.get("exact_midi", m))
            c_bin = (exact_m - MIDI_MIN) * BINS_PER_SEMITONE + 1.0
            b0 = max(0, int(math.floor(c_bin)) - 2)
            b1 = min(N_BINS, int(math.ceil(c_bin)) + 3)
            if f_start < n_frames:
                for b in range(b0, b1):
                    g = math.exp(-0.5 * ((b - c_bin) / 0.55) ** 2)
                    fine_tgt[f_start:f_end, b] = np.maximum(fine_tgt[f_start:f_end, b], g)

    # Exact continuous pitch contour targets (handles bends, vibrato, tuning drift!)
    if contours:
        for t_sec, exact_m in contours:
            fi = int(math.floor(t_sec / hop_sec))
            if 0 <= fi < n_frames:
                c_bin = (exact_m - MIDI_MIN) * BINS_PER_SEMITONE + 1.0
                b0 = max(0, int(math.floor(c_bin)) - 2)
                b1 = min(N_BINS, int(math.ceil(c_bin)) + 3)
                for b in range(b0, b1):
                    g = math.exp(-0.5 * ((b - c_bin) / 0.55) ** 2)
                    if g > fine_tgt[fi, b]:
                        fine_tgt[fi, b] = g

    if return_offset:
        return frame_tgt, onset_tgt, fine_tgt, offset_tgt
    return frame_tgt, onset_tgt, fine_tgt


def get_guitarset_splits(gs_dir: Path) -> Dict[str, List[Tuple[Path, Path]]]:
    """Return strict player-disjoint (wav_path, jams_path) lists."""
    ann_dir = gs_dir / "annotations"
    aud_dir = gs_dir / "audio_22k"
    splits: Dict[str, List[Tuple[Path, Path]]] = {"train": [], "val": [], "test": []}

    for jams_path in sorted(ann_dir.glob("*.jams")):
        stem = jams_path.stem
        wav_path = aud_dir / f"{stem}.wav"
        if not wav_path.exists():
            continue
        player = stem[:2]
        if player in ("00", "01", "02", "03"):
            splits["train"].append((wav_path, jams_path))
        elif player == "04":
            splits["val"].append((wav_path, jams_path))
        elif player == "05":
            splits["test"].append((wav_path, jams_path))

    return splits


if __name__ == "__main__":
    gs_dir = Path(__file__).resolve().parent.parent / "data" / "guitarset"
    if (gs_dir / "audio_mono-pickup_mix.zip").exists() or (gs_dir / "audio_22k").exists():
        prepare_guitarset_audio(gs_dir)
        splits = get_guitarset_splits(gs_dir)
        print({k: len(v) for k, v in splits.items()})

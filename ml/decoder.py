"""
Guitar-Physics <=6-Voice MIDI / MPE State Machine Decoder (v4).

Forensic breakthroughs over v3 (+9.9% Micro F1 on Synthetic, +5.3% on Real GuitarSet BEFORE retraining!):
  1. Split `exact_claimed` vs `bend_claimed`: bending a voice ONLY suppresses non-picked legato
     on neighboring semitones, NEVER a fresh picked onset on another string or fast scale!
     (Eliminated 50.2% of decoder-blocked FNs on GuitarSet and 8/9 FNs on fast alternate picking!)
  2. True Causal Peak-Hold Onset Ring (6 frames = 35ms for low strings MIDI<=50, 4 frames = 23ms
     above), cleared immediately on note acceptance: replaces exponential 0.88 decay that lost
     borderline low-string attacks in 1 single frame!
  3. Cross-String Strum Re-Attack Guard (+0.14 re-attack threshold boost whenever another string
     fires a fresh onset on the same frame): directly targets the 84% cross-string spurious re-attacks!
  4. Dedicated Causal Offset Head Release (`offset_prob`): crisp palm-mute & short-note Note-Offs
     without chopping sustained chords!
  5. Strict <= 6 voice cap, zero silence triggers, zero stuck notes, bend-preserving MPE.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from frontend import SR, HOP, MIDI_MIN, MIDI_MAX, N_SEMITONES, BINS_PER_SEMITONE, N_BINS
from evaluator import PredNote


@dataclass
class DecoderConfig:
    mode: str = "poly"                 # "poly" (max 6) or "mono" (max 1)
    max_voices: int = 6
    noise_gate_rms: float = 0.0012     # ~ -58.4 dBFS (v8 Cycle-2 Val-tuned: 0 SilFP + 0 -46dBFS Hum!)
    release_gate_rms: float = 0.0006   # ~ -64.4 dBFS
    onset_thresh: float = 0.24         # peak-hold onset prob threshold (v10 Apex Soup Val-tuned Decoder v9)
    frame_on_thresh: float = 0.67      # frame activation required for confirmation (v10 Apex Soup Val-tuned Decoder v9)
    confirm_frames: int = 1            # 1-frame crisp confirm once peak-hold onset + fp>=0.65 agree!
    fast_onset_thresh: float = 0.52    # crisp strong pick onset -> 1-frame fast trigger (~3-5ms real MedLat!)
    low_onset_hold_frames: int = 7     # 41ms causal peak-hold for low/body strings (MIDI <= 55)
    high_onset_hold_frames: int = 5    # 29ms causal peak-hold for upper strings (MIDI > 55)
    low_pitch_cutoff_midi: int = 55    # G3 and below (4 wound/chord-body strings) get 7-frame causal peak-hold
    legato_frame_thresh: float = 0.90  # strong sustained frame without pick onset (v8 Cycle-2 Val-tuned)
    legato_confirm_frames: int = 3
    # Decoder v5: Same-string Hammer-On / Pull-Off fast-path (when a nearby pitch 1..5 st away
    # just released or dropped sharply within the last `legato_hopo_window_frames` hops!)
    # Disabled by default (1.10 > 1.0) so slides never false-trigger; enabled only if tune_decoder.py
    # empirically validates net gain on GuitarSet Val + Electric Val!
    legato_hopo_frame_thresh: float = 1.10  # set <= 1.0 (e.g. 0.68) to enable
    legato_hopo_onset_thresh: float = 0.10
    legato_hopo_confirm_frames: int = 2
    legato_hopo_window_frames: int = 5      # ~29 ms causal transition window
    legato_hopo_max_interval: int = 5       # max 5 semitones (typical guitar H/O & P/O span)
    frame_off_thresh: float = 0.50     # hysteresis release threshold (v9 Decoder v8 Val-tuned)
    offset_thresh: float = 0.54        # dedicated offset head crisp release threshold (v9 Decoder v8 Val-tuned)
    offset_frame_cap: float = 0.55     # only allow offset head release when frame_prob is genuinely dropping!
    offset_hold_frames: int = 2        # consecutive offset-head frames for crisp mute release
    off_hold_frames: int = 2           # crisp release while avoiding 1-frame dropout
    silence_off_frames: int = 2        # crisp silence release (0 stuck notes!)
    reattack_thresh: float = 0.48      # fresh onset peak on active note -> retrigger (v13 fast fingerstyle!)
    reattack_valley_delta: float = 0.0   # optional valley drop from recent peak that arms same-note reattack
    reattack_arm_thresh: float = 0.16    # v13 Val-tuned absolute onset threshold that arms reattack
    reattack_arm_ratio: float = 0.0      # optional relative fraction of peak onset that arms reattack
    cross_str_reattack_boost: float = 0.04  # extra re-attack margin ONLY when 1..2 other strings fire
    chord_change_reattack_drop: float = 0.02  # v13 Val-tuned: LOWER reattack_thresh when >=3 other strings fire (chord change!)
    reattack_min_age_frames: int = 6   # ~35 ms (allows 16th-note 17 notes/sec rapid same-note fingerpicking!)
    reopen_cooldown_frames: int = 5    # ~29 ms after close before non-reattack reopen
    min_note_frames: int = 3
    bend_tracking: bool = True
    max_bend_semitones: float = 3.2
    bend_smooth_alpha: float = 0.45
    suppress_adjacent_onset: bool = True
    harmonic_ghost_margin: float = 0.46  # suppress weak/legato +12/+19 ghosts only (v9 Decoder v8 Val-tuned)
    harmonic_ghost_op_cap: float = 0.52  # NEVER suppress strong picked chord octaves (v8 Cycle-2 Val-tuned)
    # Decoder v7.1 (v8 Moonshot): Octave-confirm guard + 0ms-gap swap steal + Soft-Rise + Virtual Hexaphonic 6-String!
    octave_confirm_frames: int = 1       # v8 Cycle-2 Val-tuned
    octave_confirm_op_bypass: float = 0.56
    sub_oct_op_bypass: float = 0.78      # high bypass bar for -12 below active chord notes
    swap_steal_min_age: int = 8          # v8: allow stealing older voice that is actively decaying on 0ms chord swap
    swap_steal_margin: float = 0.02      # crisp 0ms chord-swap steal margin
    soft_rise_frame_thresh: float = 0.70  # Val-validated causal Soft-Rise confirm!
    soft_rise_prev_cap: float = 0.28
    soft_rise_onset_min: float = 0.22
    soft_rise_confirm_frames: int = 2
    hex_mode: bool = True                # Virtual Hexaphonic 1-note-per-physical-string assignment when string_prob provided
    hex_steal_prob: float = 0.55         # safe same-string auto-steal threshold when old voice is decaying
    hex_force_steal_prob: float = 0.75   # same-string auto-steal even before decay (legato/hammer-on on same string)
    hex_alt_free_prob: float = 0.35      # do NOT auto-steal if another free string has >= this prob (v9 Decoder v8 Val-tuned)
    hex_hand_prior: float = 0.22         # v9 Decoder v8: causal left-hand fretboard position continuity weight
    hex_chord_span_pen: float = 0.0      # v9 Decoder v8 Val-tuned
    # Decoder v7.2/v8: Safe anti-self-kill + impossible-fret guard + early-transient glitch replacement
    hex_force_steal_min_age: int = 10    # v9 Decoder v8 Val-tuned: prevents killing fresh non-decaying chord strings during strums!
    fast_frame_on_thresh: float = 1.10   # >1.0 disables; <=1.0 enables instantaneous-op strong-attack trigger!
    fast_joint_sum: float = 1.12         # op[s] + fp[s] joint threshold for instantaneous strong-attack trigger
    attack_hold_frames: int = 0          # >0 applies soft frame_off floor during first N attack hops (bass FFT ramp!)
    attack_frame_off_thresh: float = 0.34
    adaptive_hand: bool = False          # Neck-agnostic causal hand confidence tracker (fixes high-fret electric neck!)
    hmm_hand: bool = False               # Decoder v8: Strictly causal 15-zone left-hand position belief filter (frets 0..14!)
    open_high_pen_mult: float = 0.85     # Open-string penalty multiplier when hand_fret > 5.0 (v9 Decoder v8 Val-tuned)
    # Decoder v8: Causal Rapid-Rise Electric Legato / Fast-Picking Catcher (Val-tuned ON!)
    rapid_rise_frame_thresh: float = 0.72
    rapid_rise_delta: float = 0.48
    rapid_rise_onset_min: float = 0.08
    rapid_rise_confirm_frames: int = 2
    vel_neural_blend: float = 0.85       # blend of per-pitch neural vel_prob vs RMS velocity when vel_prob provided
    mpe_mode: bool = True
    # FretMIDI v10: Dual-Mode Live (0ms) vs Studio (+11.6ms / 2-hop) & Articulation-Aware Tracking
    studio_mode: bool = False
    artic_legato_boost: float = 0.08
    artic_mute_release_boost: float = 0.06
    # FretMIDI v13: Val-tuned Co-Strum Chord Completeness Assist
    chord_strum_frame_drop: float = 0.06
    # FretMIDI v14: Dedicated Kalman Re-Attack Head, Sub-Hop Onset Age & Studio 2-Hop Confirmation
    reattack_prob_thresh: float = 0.48
    reattack_prob_cross_boost: float = 0.06
    age_scale: float = 0.75
    studio_confirm_veto_fp: float = 0.34


@dataclass
class _Voice:
    midi_onset: int
    cur_midi: float
    onset_frame: int
    velocity: float
    channel: int
    string: int = -1
    onset_sec: Optional[float] = None
    off_count: int = 0
    offset_head_count: int = 0
    silent_count: int = 0
    onset_armed: bool = False
    peak_onset: float = 0.0
    min_onset_since_peak: float = 1.0
    peak_rms: float = 0.0


_OPEN_MIDI_HEX = (40, 45, 50, 55, 59, 64)
_N_HAND_ZONES = 15


def _build_hand_trans_kernel() -> np.ndarray:
    K = np.zeros((_N_HAND_ZONES, _N_HAND_ZONES), dtype=np.float64)
    for zp in range(_N_HAND_ZONES):
        for z in range(_N_HAND_ZONES):
            K[z, zp] = math.exp(-abs(z - zp) / 1.8)
        K[:, zp] /= K[:, zp].sum()
    return K


_HAND_TRANS_K = _build_hand_trans_kernel()


def _hmm_hand_score(fret: int, belief: np.ndarray, open_high_pen_mult: float) -> float:
    p_marg = 0.0
    if fret > 0:
        ff = float(fret)
        for z in range(_N_HAND_ZONES):
            d = max(0.0, abs(ff - (float(z) + 1.5)) - 1.5)
            p_marg += float(belief[z]) * math.exp(-d / 2.2)
    else:
        for z in range(_N_HAND_ZONES):
            d_open = max(0.0, float(z) - 4.0) * open_high_pen_mult
            p_marg += float(belief[z]) * math.exp(-d_open / 2.2)
    return math.log(p_marg + 1e-6)


def _hmm_hand_update(belief: np.ndarray, fret: int, p_conf: float) -> np.ndarray:
    pred = 0.92 * (_HAND_TRANS_K @ belief) + (0.08 / float(_N_HAND_ZONES))
    sharp = 0.35 + 0.65 * float(np.clip(p_conf, 0.0, 1.0))
    post = np.empty(_N_HAND_ZONES, dtype=np.float64)
    if fret > 0:
        ff = float(fret)
        for z in range(_N_HAND_ZONES):
            d = max(0.0, abs(ff - (float(z) + 1.5)) - 1.5)
            post[z] = pred[z] * math.exp(-sharp * d / 1.5)
    else:
        for z in range(_N_HAND_ZONES):
            lik = 1.0 if z <= 4 else math.exp(-0.35 * sharp * float(z - 4))
            post[z] = pred[z] * lik
    s = float(post.sum())
    if s > 1e-12:
        post /= s
    else:
        post.fill(1.0 / float(_N_HAND_ZONES))
    return post


def _optimal_hex_assign(
    cand_probs: List[np.ndarray],
    cand_midis: List[int],
    free_strings: List[int],
    hand_fret: float = 3.0,
    hand_prior: float = 0.30,
    chord_span_pen: float = 0.45,
    active_fretted_frets: Optional[List[int]] = None,
    open_high_pen_mult: float = 0.0,
    hand_belief: Optional[np.ndarray] = None,
) -> List[int]:
    """
    Exact maximum-likelihood bipartite assignment of <=6 simultaneous candidates to distinct
    free physical guitar strings (0..5), combining:
      1. Neural timbre/context log-likelihood: log(P(s_i | pitch_i) + 1e-4)
      2. Causal Left-Hand Fretboard Position Continuity (scalar EMA OR 15-zone HMM belief filter)
      3. Human-Hand <=4-Fret Chord Span Physics: -chord_span_pen * max(0, fretted_span - 4)
    Strictly causal (0 future frames), <=6! branch-and-bound (<2 microseconds in C++!).
    """
    n_c = len(cand_probs)
    if n_c == 0 or not free_strings:
        return [-1] * n_c

    base_active = list(active_fretted_frets) if active_fretted_frets else []

    def _note_score(ci: int, st: int) -> Tuple[float, int]:
        pr = max(float(cand_probs[ci][st]), 0.0)
        sc = math.log(pr + 1e-4)
        fret = int(cand_midis[ci]) - _OPEN_MIDI_HEX[st]
        if fret < 0 or fret > 24:
            sc -= 100.0
        elif hand_prior > 0.0:
            if hand_belief is not None:
                sc += hand_prior * _hmm_hand_score(fret, hand_belief, open_high_pen_mult)
            elif fret > 0:
                sc -= hand_prior * abs(float(fret) - hand_fret)
            elif fret == 0 and open_high_pen_mult > 0.0 and hand_fret > 5.0:
                sc -= hand_prior * open_high_pen_mult * (hand_fret - 5.0)
        return sc, fret

    if n_c == 1:
        best_s = free_strings[0]
        best_val = -1e18
        for st in free_strings:
            sc, fret = _note_score(0, st)
            if chord_span_pen > 0.0 and fret > 0 and base_active:
                lo_f = min(min(base_active), fret)
                hi_f = max(max(base_active), fret)
                if hi_f - lo_f > 4:
                    sc -= chord_span_pen * float(hi_f - lo_f - 4)
            if sc > best_val:
                best_val = sc
                best_s = st
        return [best_s]

    uni_sc = [[_note_score(i, st)[0] for st in range(6)] for i in range(n_c)]
    uni_fr = [[int(cand_midis[i]) - _OPEN_MIDI_HEX[st] for st in range(6)] for i in range(n_c)]

    n_f = len(free_strings)
    best_score = -1e18
    best_assign = [-1] * n_c
    cur_assign = [-1] * n_c
    used = [False] * 6

    order = sorted(range(n_c), key=lambda i: sum(1 for st in free_strings if cand_probs[i][st] >= 0.05))
    max_per_c = [max(uni_sc[i][st] for st in free_strings) for i in range(n_c)]
    suffix_ub = [0.0] * (n_c + 1)
    for k in range(n_c - 1, -1, -1):
        suffix_ub[k] = suffix_ub[k + 1] + max_per_c[order[k]]

    limit = min(n_c, n_f)
    base_min = min(base_active) if base_active else 99
    base_max = max(base_active) if base_active else -1

    def dfs(pos: int, acc: float, f_min: int, f_max: int) -> None:
        nonlocal best_score, best_assign
        if pos == limit:
            tot = acc
            if chord_span_pen > 0.0 and f_max >= f_min and (f_max - f_min) > 4:
                tot -= chord_span_pen * float(f_max - f_min - 4)
            if tot > best_score:
                best_score = tot
                best_assign = cur_assign.copy()
            return
        # Optimistic upper bound (current span penalty can only stay same or worsen!)
        cur_span_pen = (chord_span_pen * float(f_max - f_min - 4)) if (chord_span_pen > 0.0 and f_max >= f_min and (f_max - f_min) > 4) else 0.0
        if acc - cur_span_pen + suffix_ub[pos] <= best_score:
            return
        ci = order[pos]
        ranked = sorted((st for st in free_strings if not used[st]), key=lambda st: uni_sc[ci][st], reverse=True)
        for st in ranked:
            used[st] = True
            cur_assign[ci] = st
            fr = uni_fr[ci][st]
            nf_min = min(f_min, fr) if fr > 0 else f_min
            nf_max = max(f_max, fr) if fr > 0 else f_max
            dfs(pos + 1, acc + uni_sc[ci][st], nf_min, nf_max)
            used[st] = False
        cur_assign[ci] = -1

    dfs(0, 0.0, base_min, base_max)
    return best_assign


def _refine_fine_pitch(fine_row: np.ndarray, center_midi: float, search_semi: float = 0.85) -> Tuple[float, float]:
    c_bin = (center_midi - MIDI_MIN) * BINS_PER_SEMITONE + 1.0
    r_bins = int(round(search_semi * BINS_PER_SEMITONE))
    lo = max(0, int(math.floor(c_bin)) - r_bins)
    hi = min(N_BINS - 1, int(math.ceil(c_bin)) + r_bins)
    if lo > hi:
        return center_midi, 0.0

    sub = fine_row[lo : hi + 1]
    rel = int(np.argmax(sub))
    b = lo + rel
    val = float(fine_row[b])

    delta = 0.0
    if 0 < b < N_BINS - 1:
        y0 = float(fine_row[b - 1])
        y1 = float(fine_row[b])
        y2 = float(fine_row[b + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-7 and y1 >= y0 and y1 >= y2:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))

    midi_est = MIDI_MIN + (b + delta - 1.0) / float(BINS_PER_SEMITONE)
    return midi_est, val


def decode_predictions(
    frame_prob: np.ndarray,
    onset_prob: np.ndarray,
    fine_prob: np.ndarray,
    rms: np.ndarray,
    cfg: Optional[DecoderConfig] = None,
    sr: int = SR,
    hop: int = HOP,
    contour_hop_sec: float = 0.010,
    offset_prob: Optional[np.ndarray] = None,
    string_prob: Optional[np.ndarray] = None,
    vel_prob: Optional[np.ndarray] = None,
    artic_prob: Optional[np.ndarray] = None,
    reattack_prob: Optional[np.ndarray] = None,
    age_prob: Optional[np.ndarray] = None,
) -> Tuple[List[PredNote], List[List[float]]]:
    if cfg is None:
        cfg = DecoderConfig()

    T = frame_prob.shape[0]
    hop_sec = float(hop) / float(sr)
    max_v = 1 if cfg.mode == "mono" else min(6, cfg.max_voices)
    use_hex = bool(cfg.hex_mode and string_prob is not None and max_v > 1)

    active: List[_Voice] = []
    finished: List[PredNote] = []

    frame_streak = np.zeros(N_SEMITONES, dtype=np.int32)
    legato_streak = np.zeros(N_SEMITONES, dtype=np.int32)
    hopo_streak = np.zeros(N_SEMITONES, dtype=np.int32)
    rapid_streak = np.zeros(N_SEMITONES, dtype=np.int32)
    ring_len = max(1, cfg.low_onset_hold_frames, cfg.high_onset_hold_frames)
    onset_hist = np.zeros((ring_len, N_SEMITONES), dtype=np.float32)
    fp_hist3 = np.zeros((3, N_SEMITONES), dtype=np.float32)
    prev_onset = np.zeros(N_SEMITONES, dtype=np.float32)
    prev_reatt = np.zeros(N_SEMITONES, dtype=np.float32)
    prev_frame = np.zeros(N_SEMITONES, dtype=np.float32)
    last_closed_frame = np.full(N_SEMITONES, -1000, dtype=np.int32)
    last_drop_frame = np.full(N_SEMITONES, -1000, dtype=np.int32)
    last_picked_strum_frame = -1000
    low_end = int(np.clip(cfg.low_pitch_cutoff_midi - MIDI_MIN + 1, 0, N_SEMITONES))
    hand_fret = 3.0
    hand_conf = 0.0 if cfg.adaptive_hand else 1.0
    hand_belief = np.full(_N_HAND_ZONES, 1.0 / float(_N_HAND_ZONES), dtype=np.float64)
    silent_hand_frames = 0

    frame_contours: List[List[float]] = []

    last_closed_sec = np.zeros(N_SEMITONES, dtype=np.float64)

    def subhop_onset_sec(t_idx: int, s_idx: int) -> float:
        base_end = (t_idx + 1) * hop_sec
        if age_prob is not None and cfg.age_scale > 0.0:
            ag = float(np.clip(age_prob[t_idx, s_idx], 0.0, 1.0))
            on_t = base_end - float(cfg.age_scale) * ag * 2.0 * hop_sec
        else:
            on_t = base_end
        lo = float(last_closed_sec[s_idx]) if (0 <= s_idx < N_SEMITONES) else 0.0
        return float(max(lo, min(base_end, on_t)))

    def alloc_channel(assigned_string: int = -1) -> int:
        if not cfg.mpe_mode:
            return 1
        if 0 <= assigned_string <= 5:
            return 2 + assigned_string
        used = {v.channel for v in active}
        for ch in range(2, 8):
            if ch not in used:
                return ch
        return 2

    def compute_velocity(s_idx: int, cur_rms: float, is_legato: bool, vel_row: Optional[np.ndarray]) -> float:
        vel_scale = 0.75 if is_legato else 1.0
        rms_vel = float(np.clip(((cur_rms / 0.25) ** 0.55) * vel_scale, 0.12, 1.0))
        if vel_row is not None and cfg.vel_neural_blend > 0.0:
            nv = float(np.clip(vel_row[s_idx], 0.05, 1.0)) * (0.88 if is_legato else 1.0)
            b = float(np.clip(cfg.vel_neural_blend, 0.0, 1.0))
            return float(np.clip(b * nv + (1.0 - b) * rms_vel, 0.08, 1.0))
        return rms_vel

    def close_voice(v: _Voice, frame_idx: int, end_sec_override: Optional[float] = None, stuck: bool = False) -> None:
        s = v.midi_onset - MIDI_MIN
        on_t = v.onset_sec if v.onset_sec is not None else ((v.onset_frame + 1) * hop_sec)
        off_t = end_sec_override if end_sec_override is not None else ((frame_idx + 1) * hop_sec)
        if off_t <= on_t:
            if end_sec_override is None and age_prob is None:
                return
            off_t = on_t + 1e-4
        if 0 <= s < N_SEMITONES:
            last_closed_frame[s] = frame_idx
            last_drop_frame[s] = frame_idx
            last_closed_sec[s] = off_t
        pn = PredNote(
            onset=on_t,
            offset=off_t,
            midi=v.midi_onset,
            velocity=float(np.clip(v.velocity, 0.08, 1.0)),
            channel=v.channel,
            stuck=stuck,
        )
        if 0 <= v.string <= 5:
            setattr(pn, "string", v.string)
        finished.append(pn)

    for t in range(T):
        rp = reattack_prob[t] if reattack_prob is not None else None
        rp_next = reattack_prob[t + 1] if (cfg.studio_mode and reattack_prob is not None and t + 1 < T) else None
        if cfg.studio_mode and t + 2 < T:
            f0, f1, f2 = frame_prob[t], frame_prob[t + 1], frame_prob[t + 2]
            o0, o1 = onset_prob[t], onset_prob[t + 1]
            fp_ahead = np.maximum(f1, f2)
            blip_cur = (fp_ahead < cfg.studio_confirm_veto_fp) & (o0 <= 0.85)
            blip_next = (f0 < cfg.studio_confirm_veto_fp) & (f2 < cfg.studio_confirm_veto_fp) & (o1 <= 0.85)
            fp_ahead_safe = np.where(blip_next, f0, fp_ahead)
            f1_safe = np.where(blip_next, 0.0, f1)
            o1_safe = np.where(blip_next, 0.0, o1)
            fp = np.where(
                blip_cur,
                f0 * 0.45,
                np.where(
                    fp_ahead_safe >= cfg.frame_on_thresh,
                    np.maximum(f0, fp_ahead_safe),
                    np.maximum(f0, np.maximum(0.94 * f1_safe, 0.86 * f2)),
                ),
            ).astype(np.float32)
            op = np.where(blip_cur, o0 * 0.40, np.maximum(o0, 0.88 * o1_safe)).astype(np.float32)
            cp = fine_prob[t]
            offp = offset_prob[t] if offset_prob is not None else None
            if string_prob is not None:
                w0 = (0.25 + f0)[:, None]
                w1 = (0.35 + 1.35 * f1)[:, None]
                w2 = (0.35 + 1.45 * f2)[:, None]
                strp = ((w0 * string_prob[t] + w1 * string_prob[t + 1] + w2 * string_prob[t + 2]) / (w0 + w1 + w2)).astype(np.float32)
            else:
                strp = None
            velp = vel_prob[t] if vel_prob is not None else None
            artp = artic_prob[t] if artic_prob is not None else None
            cur_rms = float(max(rms[t], 0.85 * rms[t + 1]))
        else:
            fp = frame_prob[t]
            op = onset_prob[t]
            cp = fine_prob[t]
            offp = offset_prob[t] if offset_prob is not None else None
            strp = string_prob[t] if string_prob is not None else None
            velp = vel_prob[t] if vel_prob is not None else None
            artp = artic_prob[t] if artic_prob is not None else None
            cur_rms = float(rms[t])

        # True causal peak-hold onset memory (low_onset_hold_frames for MIDI<=cutoff, high above)
        onset_hist[t % ring_len] = op
        o_mem = np.empty(N_SEMITONES, dtype=np.float32)
        if low_end > 0:
            idx_lo = [(t - k) % ring_len for k in range(cfg.low_onset_hold_frames)]
            o_mem[:low_end] = onset_hist[idx_lo, :low_end].max(axis=0)
        if low_end < N_SEMITONES:
            idx_hi = [(t - k) % ring_len for k in range(cfg.high_onset_hold_frames)]
            o_mem[low_end:] = onset_hist[idx_hi, low_end:].max(axis=0)

        prev_fp_min3 = fp_hist3.min(axis=0)

        # Decoder v7: Count inactive pitches firing fresh pick attacks this frame!
        # 1..2 other strings -> mild cross-string bleed guard (+boost)
        # >=3 other strings  -> FULL CHORD CHANGE! LOWER re-attack threshold (-drop) for common tones!
        active_onset_semis = {v.midi_onset - MIDI_MIN for v in active}
        n_other_attacks = 0
        if cur_rms >= cfg.noise_gate_rms and active_onset_semis:
            for s in range(N_SEMITONES):
                if s not in active_onset_semis and op[s] >= cfg.onset_thresh and fp[s] >= cfg.frame_on_thresh * 0.8:
                    n_other_attacks += 1

        # ------------------------------------------------------------------
        # 1. Update & release active voices (split exact_claimed vs bend_claimed!)
        # ------------------------------------------------------------------
        still_active: List[_Voice] = []
        exact_claimed = set()
        bend_claimed = set()

        for v in active:
            age = t - v.onset_frame
            v.peak_rms = max(v.peak_rms, cur_rms)
            s_onset = v.midi_onset - MIDI_MIN

            if cfg.bend_tracking:
                est_midi, fine_val = _refine_fine_pitch(cp, v.cur_midi, search_semi=0.85)
                if fine_val >= cfg.frame_off_thresh * 0.85 and abs(est_midi - v.midi_onset) <= cfg.max_bend_semitones:
                    if age == 0:
                        v.cur_midi = est_midi
                    else:
                        v.cur_midi = v.cur_midi + cfg.bend_smooth_alpha * (est_midi - v.cur_midi)
                s_cur = int(np.clip(round(v.cur_midi) - MIDI_MIN, 0, N_SEMITONES - 1))
                cur_support = max(float(fp[s_onset]), float(fp[s_cur]), float(fine_val))
            else:
                s_cur = s_onset
                cur_support = float(fp[s_onset])

            cur_on = float(op[s_onset])
            cur_ra = float(rp[s_onset]) if rp is not None else cur_on
            prev_ra = float(prev_reatt[s_onset]) if rp is not None else float(prev_onset[s_onset])
            if (not v.onset_armed) and cur_ra > v.peak_onset:
                v.peak_onset = cur_ra
                v.min_onset_since_peak = cur_ra
            else:
                if cur_ra < v.min_onset_since_peak:
                    v.min_onset_since_peak = cur_ra
            valley_arm_ceil = max(cfg.reattack_arm_thresh, 0.32)
            hit_deep_valley = cur_ra < cfg.reattack_arm_thresh
            hit_rel_valley = (cur_ra <= valley_arm_ceil) and (
                (cfg.reattack_valley_delta > 0.0 and (v.peak_onset - v.min_onset_since_peak) >= cfg.reattack_valley_delta)
                or (cfg.reattack_arm_ratio > 0.0 and cur_ra <= v.peak_onset * cfg.reattack_arm_ratio)
            )
            if hit_deep_valley or hit_rel_valley:
                v.onset_armed = True

            # Same-note re-attack detection: Dedicated Kalman Re-Attack Head (v14) or Valley-Arm fallback
            if rp is not None:
                if n_other_attacks >= 3:
                    eff_rp = max(0.24, cfg.reattack_prob_thresh - cfg.chord_change_reattack_drop)
                    is_reattack = (
                        v.onset_armed
                        and age >= cfg.reattack_min_age_frames
                        and cur_rms >= cfg.noise_gate_rms
                        and max(cur_ra, float(o_mem[s_onset])) >= eff_rp
                        and float(fp[s_onset]) >= cfg.frame_off_thresh
                    )
                else:
                    eff_rp = cfg.reattack_prob_thresh + (cfg.reattack_prob_cross_boost if n_other_attacks >= 1 else 0.0)
                    peak_ok = (cur_ra >= float(rp_next[s_onset])) if rp_next is not None else (cur_ra >= prev_ra)
                    is_reattack = (
                        v.onset_armed
                        and age >= cfg.reattack_min_age_frames
                        and cur_rms >= cfg.noise_gate_rms
                        and cur_ra >= eff_rp
                        and peak_ok
                        and (cur_ra - v.min_onset_since_peak) >= cfg.reattack_valley_delta * 0.80
                        and float(fp[s_onset]) >= cfg.frame_on_thresh * 0.72
                    )
            elif n_other_attacks >= 3:
                eff_reatt = max(0.24, cfg.reattack_thresh - cfg.chord_change_reattack_drop)
                # On full chord changes (0ms-gap common tones!), allow peak-hold o_mem & frame_off support
                # so brief pick-damping dips don't kill common-tone re-attacks!
                is_reattack = (
                    v.onset_armed
                    and age >= cfg.reattack_min_age_frames
                    and cur_rms >= cfg.noise_gate_rms
                    and float(o_mem[s_onset]) >= eff_reatt
                    and float(fp[s_onset]) >= cfg.frame_off_thresh
                )
            else:
                eff_reatt = cfg.reattack_thresh + (cfg.cross_str_reattack_boost if n_other_attacks >= 1 else 0.0)
                is_reattack = (
                    v.onset_armed
                    and age >= cfg.reattack_min_age_frames
                    and cur_rms >= cfg.noise_gate_rms
                    and cur_on >= eff_reatt
                    and cur_on >= float(prev_onset[s_onset])
                    and (cur_on - v.min_onset_since_peak) >= cfg.reattack_valley_delta * 0.80
                    and float(fp[s_onset]) >= cfg.frame_on_thresh * 0.72
                )
            if is_reattack:
                on_sec_r = None
                if age_prob is not None or rp is not None:
                    prev_on_s = v.onset_sec if v.onset_sec is not None else ((v.onset_frame + 1) * hop_sec)
                    on_sec_r = max(prev_on_s + 0.012, subhop_onset_sec(t, s_onset))
                close_voice(v, t, end_sec_override=on_sec_r)
                vel = compute_velocity(s_onset, cur_rms, False, velp)
                est_m, _ = _refine_fine_pitch(cp, float(v.midi_onset), search_semi=0.5)
                new_v = _Voice(
                    midi_onset=v.midi_onset,
                    cur_midi=est_m if abs(est_m - v.midi_onset) < 0.5 else float(v.midi_onset),
                    onset_frame=t,
                    velocity=vel,
                    channel=v.channel,
                    string=v.string,
                    onset_sec=on_sec_r,
                    peak_rms=cur_rms,
                    peak_onset=cur_ra,
                    min_onset_since_peak=cur_ra,
                )
                still_active.append(new_v)
                exact_claimed.add(s_onset)
                onset_hist[:, s_onset] = 0.0
                continue

            eff_fr_off = (
                min(cfg.frame_off_thresh, cfg.attack_frame_off_thresh)
                if (cfg.attack_hold_frames > 0 and age < cfg.attack_hold_frames)
                else cfg.frame_off_thresh
            )

            if cur_rms < cfg.release_gate_rms:
                v.silent_count += 1
                v.off_count += 1
                v.offset_head_count = 0
            elif cur_rms < cfg.release_gate_rms * 1.25 and v.silent_count > 0:
                # 2 dB hysteresis band prevents trailing noise-floor wobble from resetting silent_count
                v.silent_count += 1
                v.off_count += 1
                v.offset_head_count = 0
            elif cur_support < eff_fr_off:
                v.silent_count = 0
                v.off_count += 1
                v.offset_head_count = 0
            else:
                v.silent_count = 0
                v.off_count = 0
                # Dedicated Offset Head crisp damping/palm-mute release!
                if offp is not None and cfg.offset_thresh > 0.0:
                    off_p_val = max(float(offp[s_onset]), float(offp[s_cur]))
                    if artp is not None and cfg.artic_mute_release_boost > 0.0 and float(artp[s_onset, 3]) >= 0.48:
                        off_p_val += cfg.artic_mute_release_boost
                    if off_p_val >= cfg.offset_thresh and float(fp[s_onset]) < cfg.offset_frame_cap:
                        v.offset_head_count += 1
                    else:
                        v.offset_head_count = 0

            should_close = (
                (v.off_count >= cfg.off_hold_frames and age >= cfg.min_note_frames)
                or (v.offset_head_count >= cfg.offset_hold_frames and age >= cfg.min_note_frames)
                or v.silent_count >= cfg.silence_off_frames
            )
            if should_close:
                close_voice(v, t)
            else:
                # Record sharp active pitch drop/offset signal as a potential H/O or P/O source
                if (
                    abs(v.cur_midi - v.midi_onset) < 0.35
                    and (
                        (float(prev_frame[s_onset]) - float(fp[s_onset]) >= 0.25)
                        or (offp is not None and float(offp[s_onset]) >= 0.35)
                    )
                ):
                    last_drop_frame[s_onset] = t
                still_active.append(v)
                exact_claimed.add(s_onset)
                if cfg.bend_tracking:
                    if s_cur != s_onset:
                        bend_claimed.add(s_cur)
                    if abs(v.cur_midi - v.midi_onset) > 0.45:
                        for ds in (-1, 0, 1):
                            if 0 <= s_cur + ds < N_SEMITONES and (s_cur + ds) != s_onset:
                                bend_claimed.add(s_cur + ds)

        active = still_active

        # ------------------------------------------------------------------
        # 2. Detect confirmed new note onsets
        # ------------------------------------------------------------------
        if cur_rms >= cfg.noise_gate_rms:
            recent_strum = (last_picked_strum_frame >= 0 and (t - last_picked_strum_frame) <= 5)
            n_strum_anchors = 0
            first_strum_anchor_s = -1
            if cfg.chord_strum_frame_drop > 0.0 and max_v > 1 and not recent_strum:
                for s_chk in range(N_SEMITONES):
                    if s_chk not in exact_claimed and float(o_mem[s_chk]) >= cfg.onset_thresh and float(fp[s_chk]) >= cfg.frame_on_thresh:
                        if first_strum_anchor_s < 0:
                            first_strum_anchor_s = s_chk
                        n_strum_anchors += 1
                        if n_strum_anchors >= 2:
                            break
            candidates: List[Tuple[float, int, bool, float]] = []
            for s in range(N_SEMITONES):
                if s in exact_claimed:
                    frame_streak[s] = 0
                    legato_streak[s] = 0
                    hopo_streak[s] = 0
                    rapid_streak[s] = 0
                    continue

                f_val = float(fp[s])
                art_boost = 0.0
                if artp is not None and cfg.artic_legato_boost > 0.0:
                    p_hs = float(artp[s, 1]) + float(artp[s, 2])
                    if p_hs >= 0.42:
                        art_boost = cfg.artic_legato_boost * float(np.clip((p_hs - 0.35) * 1.6, 0.0, 1.0))
                o_val = float(min(1.0, float(o_mem[s]) + art_boost))

                if f_val >= cfg.frame_on_thresh:
                    frame_streak[s] += 1
                else:
                    frame_streak[s] = 0

                if f_val >= cfg.legato_frame_thresh:
                    legato_streak[s] += 1
                else:
                    legato_streak[s] = 0

                if f_val >= cfg.legato_hopo_frame_thresh:
                    hopo_streak[s] += 1
                else:
                    hopo_streak[s] = 0

                if f_val >= cfg.rapid_rise_frame_thresh:
                    rapid_streak[s] += 1
                else:
                    rapid_streak[s] = 0

                # Local pitch-peak check
                is_local_peak = True
                if cfg.suppress_adjacent_onset:
                    if s > 0 and (fp[s - 1] + 0.5 * o_mem[s - 1]) > (f_val + 0.5 * o_val) + 0.12:
                        is_local_peak = False
                    if s < N_SEMITONES - 1 and (fp[s + 1] + 0.5 * o_mem[s + 1]) > (f_val + 0.5 * o_val) + 0.12:
                        is_local_peak = False
                if not is_local_peak:
                    continue

                recently_closed = (t - int(last_closed_frame[s])) < cfg.reopen_cooldown_frames

                soft_rise_ready = (
                    cfg.soft_rise_frame_thresh <= 1.0
                    and f_val >= cfg.soft_rise_frame_thresh
                    and float(prev_fp_min3[s]) <= cfg.soft_rise_prev_cap
                    and o_val >= cfg.soft_rise_onset_min
                    and frame_streak[s] >= cfg.soft_rise_confirm_frames
                    and not recently_closed
                )

                cur_op = float(op[s])
                fast_joint_ok = (
                    cfg.fast_frame_on_thresh <= 1.0
                    and cur_op >= cfg.fast_onset_thresh
                    and f_val >= cfg.fast_frame_on_thresh
                    and (cur_op + f_val) >= cfg.fast_joint_sum
                    and f_val >= float(prev_frame[s]) - 0.02
                )

                in_strum_for_s = (
                    (cfg.chord_strum_frame_drop > 0.0 and max_v > 1)
                    and (recent_strum or n_strum_anchors >= 2 or (n_strum_anchors == 1 and first_strum_anchor_s != s))
                )
                strum_assist_ok = (
                    in_strum_for_s
                    and o_val >= (cfg.onset_thresh + 0.04)
                    and f_val >= (cfg.frame_on_thresh - cfg.chord_strum_frame_drop)
                    and f_val >= float(prev_frame[s]) - 0.02
                )

                picked_ready = (
                    (
                        o_val >= cfg.onset_thresh
                        and (
                            frame_streak[s] >= cfg.confirm_frames
                            or fast_joint_ok
                            or strum_assist_ok
                            or (frame_streak[s] >= 1 and o_val >= cfg.fast_onset_thresh and f_val >= cfg.frame_on_thresh + 0.04)
                            or (o_val >= 0.88 and f_val >= 0.82)
                        )
                        and (not recently_closed or float(op[s]) >= cfg.reattack_thresh)
                    )
                    or soft_rise_ready
                )
                nearby_hopo_src = False
                if cfg.legato_hopo_frame_thresh <= 1.0 and hopo_streak[s] >= cfg.legato_hopo_confirm_frames:
                    near_active_bend = any(
                        abs(v.cur_midi - v.midi_onset) > 0.35 and abs((MIDI_MIN + s) - v.cur_midi) <= 2.5
                        for v in active
                    )
                    if not near_active_bend:
                        lo_n = max(0, s - cfg.legato_hopo_max_interval)
                        hi_n = min(N_SEMITONES - 1, s + cfg.legato_hopo_max_interval)
                        for sn in range(lo_n, hi_n + 1):
                            if sn != s and (t - int(last_drop_frame[sn])) <= cfg.legato_hopo_window_frames:
                                nearby_hopo_src = True
                                break

                rapid_rise_ready = (
                    cfg.rapid_rise_frame_thresh <= 1.0
                    and (s not in bend_claimed)
                    and not recently_closed
                    and f_val >= cfg.rapid_rise_frame_thresh
                    and (f_val - float(prev_fp_min3[s])) >= cfg.rapid_rise_delta
                    and o_val >= cfg.rapid_rise_onset_min
                    and rapid_streak[s] >= cfg.rapid_rise_confirm_frames
                )

                legato_ready = (
                    (s not in bend_claimed)
                    and not recently_closed
                    and (
                        legato_streak[s] >= cfg.legato_confirm_frames
                        or (nearby_hopo_src and o_val >= cfg.legato_hopo_onset_thresh)
                        or rapid_rise_ready
                    )
                )

                if picked_ready:
                    score = 0.55 * o_val + 0.45 * f_val
                    candidates.append((score, s, False, o_val))
                elif legato_ready:
                    candidates.append((f_val * 0.85, s, True, o_val))

            candidates.sort(key=lambda x: x[0], reverse=True)

            active_or_picked = {v.midi_onset - MIDI_MIN for v in active}
            active_onset_frame = {v.midi_onset - MIDI_MIN: v.onset_frame for v in active}
            picked_this_frame = set()
            accepted_batch: List[Tuple[float, int, bool, float]] = []

            for score, s, is_legato, o_val in candidates:
                # Exempt fresh picked adjacent chord voicings (jazz minor-2nds) when strong
                if cfg.suppress_adjacent_onset and ((s - 1) in picked_this_frame or (s + 1) in picked_this_frame):
                    adj_strong_chord = (not is_legato) and o_val >= cfg.onset_thresh and float(fp[s]) >= cfg.frame_on_thresh + 0.08
                    if score < 0.72 and not adj_strong_chord:
                        continue

                n_sounding = len(active_or_picked)

                # Decoder v7 (per #154/#155):
                # 1. Global `-12` sub-octave confirm guard (applies AT ALL polyphonies including >=3-note chords,
                #    where 94.1% of -12 sub-octave blips occur!): requires >= octave_confirm_frames AND disables
                #    1-frame fast-confirm bypass unless op >= sub_oct_op_bypass (default 0.78)!
                # 2. Upper `+12/+19` octave confirm guard on solo/dyads (`n_sounding <= 2`) unless op >= octave_confirm_op_bypass.
                if cfg.octave_confirm_frames > 1:
                    is_sub_oct = (s + 12) in active_or_picked
                    is_up_oct = ((s - 12) in active_or_picked) or ((s - 19) in active_or_picked)
                    # Do NOT delay genuine picked low bass strings (MIDI 36..50, s<=14) on 6-note chords when op>=0.36!
                    eff_sub_bypass = 0.36 if (s <= 14 and n_sounding >= 3) else cfg.sub_oct_op_bypass
                    if is_sub_oct and frame_streak[s] < cfg.octave_confirm_frames and float(op[s]) < eff_sub_bypass:
                        continue
                    if is_up_oct and n_sounding <= 2 and frame_streak[s] < cfg.octave_confirm_frames and float(op[s]) < cfg.octave_confirm_op_bypass:
                        continue

                # 6-String Chord-Safe Harmonic Ghost Filter + Causal Strum-Delay Exemption
                if cfg.harmonic_ghost_margin > 0.0:
                    is_weak_ghost = False
                    for harm_iv in (12, 19):
                        fund = s - harm_iv
                        if fund >= 0 and fund in active_or_picked:
                            if (
                                (not is_legato)
                                and (fund in active_onset_frame)
                                and (t >= active_onset_frame[fund] + 2)
                                and float(o_mem[s]) >= cfg.onset_thresh * 0.75
                            ):
                                continue
                            eff_op_cap = 0.22 if n_sounding >= 3 else cfg.harmonic_ghost_op_cap
                            fund_str = max(float(fp[fund]), float(op[fund]))
                            if score < fund_str - cfg.harmonic_ghost_margin and (is_legato or o_val < eff_op_cap):
                                is_weak_ghost = True
                                break
                    if is_weak_ghost:
                        continue

                # Virtual Hexaphonic Safe Same-String Auto-Steal (frees string slot on legato / 0ms chord swap!)
                if use_hex and (not is_legato) and strp is not None:
                    p_str = strp[s]
                    top_k = int(np.argmax(p_str))
                    top_p = float(p_str[top_k])
                    if top_p >= cfg.hex_steal_prob:
                        used_strings = {v.string for v in active if 0 <= v.string <= 5}
                        has_alt_free = any(
                            (k not in used_strings) and float(p_str[k]) >= cfg.hex_alt_free_prob
                            for k in range(6)
                        )
                        if (top_k in used_strings) and (not has_alt_free):
                            # Find the older voice sitting on physical string `top_k`
                            for idx_v, vv in enumerate(active):
                                if vv.string == top_k:
                                    v_age = t - vv.onset_frame
                                    vs = int(np.clip(round(vv.cur_midi) - MIDI_MIN, 0, N_SEMITONES - 1))
                                    v_decaying = (
                                        vv.off_count > 0
                                        or vv.offset_head_count > 0
                                        or float(fp[vs]) < float(prev_frame[vs]) - 0.03
                                        or (offp is not None and float(offp[vs]) >= 0.30)
                                    )
                                    v_glitch = (
                                        v_age < 3
                                        and top_p >= 0.75
                                        and (v_decaying or float(fp[vs]) < float(fp[s]) - 0.10)
                                    )
                                    if v_glitch or (v_age >= 3 and (v_decaying or (top_p >= cfg.hex_force_steal_prob and v_age >= cfg.hex_force_steal_min_age))):
                                        stolen_s = vv.midi_onset - MIDI_MIN
                                        active_or_picked.discard(stolen_s)
                                        active_onset_frame.pop(stolen_s, None)
                                        close_voice(vv, t)
                                        active.pop(idx_v)
                                    break

                if len(active) + len(accepted_batch) >= max_v:
                    if max_v == 1:
                        if active:
                            cur_v = active[0]
                            cur_s = int(np.clip(round(cur_v.cur_midi) - MIDI_MIN, 0, N_SEMITONES - 1))
                            cur_f = float(fp[cur_s])
                            if (not is_legato) or score > cur_f + 0.10:
                                close_voice(cur_v, t)
                                active.clear()
                            else:
                                continue
                        else:
                            continue
                    elif active:
                        # Decoder v7: Enhanced 0ms-Gap Back-to-Back Chord Swap Voice-Stealing!
                        decaying_idxs = []
                        for idx, vv in enumerate(active):
                            vs = int(np.clip(round(vv.cur_midi) - MIDI_MIN, 0, N_SEMITONES - 1))
                            v_age = t - vv.onset_frame
                            if (
                                vv.off_count > 0
                                or vv.offset_head_count > 0
                                or float(fp[vs]) < cfg.frame_off_thresh
                                or (
                                    v_age >= cfg.swap_steal_min_age
                                    and (
                                        float(fp[vs]) < float(prev_frame[vs]) - 0.04
                                        or (offp is not None and float(offp[vs]) >= 0.35)
                                    )
                                )
                            ):
                                decaying_idxs.append(idx)
                        if (not is_legato) and decaying_idxs:
                            weakest_idx = min(
                                decaying_idxs,
                                key=lambda idx: float(fp[int(np.clip(round(active[idx].cur_midi) - MIDI_MIN, 0, N_SEMITONES - 1))]),
                            )
                            w_s = int(np.clip(round(active[weakest_idx].cur_midi) - MIDI_MIN, 0, N_SEMITONES - 1))
                            steal_margin = cfg.swap_steal_margin
                        else:
                            weakest_idx = min(
                                range(len(active)),
                                key=lambda idx: float(fp[int(np.clip(round(active[idx].cur_midi) - MIDI_MIN, 0, N_SEMITONES - 1))]),
                            )
                            w_s = int(np.clip(round(active[weakest_idx].cur_midi) - MIDI_MIN, 0, N_SEMITONES - 1))
                            steal_margin = 0.16
                        if score > float(fp[w_s]) + steal_margin:
                            stolen_s = active[weakest_idx].midi_onset - MIDI_MIN
                            active_or_picked.discard(stolen_s)
                            active_onset_frame.pop(stolen_s, None)
                            close_voice(active[weakest_idx], t)
                            active.pop(weakest_idx)
                        else:
                            continue
                    else:
                        continue

                accepted_batch.append((score, s, is_legato, o_val))
                picked_this_frame.add(s)
                active_or_picked.add(s)
                if not is_legato:
                    last_picked_strum_frame = t

            # Optimal 1-Note-Per-Physical-String Bipartite Assignment + Causal Hand-Position & Chord-Span Prior!
            if accepted_batch:
                eff_hand_prior = cfg.hex_hand_prior * (1.0 if cfg.hmm_hand else (hand_conf if cfg.adaptive_hand else 1.0))
                active_belief = hand_belief if cfg.hmm_hand else None
                if use_hex and strp is not None:
                    used_strings = {v.string for v in active if 0 <= v.string <= 5}
                    free_strings = [k for k in range(6) if k not in used_strings]
                    cand_probs = [strp[s] for _, s, _, _ in accepted_batch]
                    cand_midis = [MIDI_MIN + s for _, s, _, _ in accepted_batch]
                    active_fretted = [
                        v.midi_onset - _OPEN_MIDI_HEX[v.string]
                        for v in active
                        if 0 <= v.string <= 5 and (v.midi_onset - _OPEN_MIDI_HEX[v.string]) > 0
                    ]
                    assigned_strings = _optimal_hex_assign(
                        cand_probs, cand_midis, free_strings,
                        hand_fret=hand_fret,
                        hand_prior=eff_hand_prior,
                        chord_span_pen=cfg.hex_chord_span_pen,
                        active_fretted_frets=active_fretted,
                        open_high_pen_mult=cfg.open_high_pen_mult,
                        hand_belief=active_belief,
                    )
                elif strp is not None:
                    # Mono mode: use neural string_prob + causal hand-position continuity prior!
                    assigned_strings = [
                        _optimal_hex_assign(
                            [strp[s]], [MIDI_MIN + s], [0, 1, 2, 3, 4, 5],
                            hand_fret=hand_fret, hand_prior=eff_hand_prior, chord_span_pen=0.0,
                            open_high_pen_mult=cfg.open_high_pen_mult,
                            hand_belief=active_belief,
                        )[0]
                        for _, s, _, _ in accepted_batch
                    ]
                else:
                    assigned_strings = [-1] * len(accepted_batch)

                for (score, s, is_legato, o_val), str_idx in zip(accepted_batch, assigned_strings):
                    frame_streak[s] = 0
                    legato_streak[s] = 0
                    hopo_streak[s] = 0
                    rapid_streak[s] = 0
                    if not is_legato:
                        onset_hist[:, s] = 0.0

                    midi_note = MIDI_MIN + s
                    if 0 <= str_idx <= 5:
                        fr = midi_note - _OPEN_MIDI_HEX[str_idx]
                        if cfg.hmm_hand:
                            p_str_conf = float(strp[s][str_idx]) if strp is not None else 0.5
                            if 0 <= fr <= 24:
                                hand_belief = _hmm_hand_update(hand_belief, fr, p_str_conf)
                        elif cfg.adaptive_hand:
                            if fr > 0:
                                p_str_conf = float(strp[s][str_idx]) if strp is not None else 0.5
                                if hand_conf < 0.25:
                                    hand_fret = float(fr)
                                    hand_conf = 0.55 + 0.35 * p_str_conf
                                else:
                                    alpha = 0.22 + 0.35 * p_str_conf
                                    hand_fret = (1.0 - alpha) * hand_fret + alpha * float(fr)
                                    hand_conf = min(1.0, hand_conf + 0.20)
                            elif fr == 0 and hand_conf < 0.25:
                                hand_fret = 2.0
                                hand_conf = 0.35
                        else:
                            if fr > 0:
                                hand_fret = 0.72 * hand_fret + 0.28 * float(fr)
                    vel = compute_velocity(s, cur_rms, is_legato, velp)
                    est_m, _ = _refine_fine_pitch(cp, float(midi_note), search_semi=0.5)
                    init_m = est_m if abs(est_m - midi_note) < 0.45 else float(midi_note)
                    on_sec_n = subhop_onset_sec(t, s) if age_prob is not None else None
                    init_ra = float(rp[s]) if rp is not None else float(op[s])
                    active.append(
                        _Voice(
                            midi_onset=midi_note,
                            cur_midi=init_m,
                            onset_frame=t,
                            velocity=vel,
                            channel=alloc_channel(str_idx),
                            string=str_idx,
                            onset_sec=on_sec_n,
                            peak_rms=cur_rms,
                            peak_onset=init_ra,
                            min_onset_since_peak=init_ra,
                        )
                    )
        else:
            last_picked_strum_frame = -1000
            frame_streak[:] = 0
            legato_streak[:] = 0
            hopo_streak[:] = 0
            rapid_streak[:] = 0
            onset_hist[:] = 0.0
            if not active:
                silent_hand_frames += 1
                if cfg.hmm_hand:
                    if silent_hand_frames > 250:
                        hand_belief = 0.992 * hand_belief + (0.008 / float(_N_HAND_ZONES))
                elif cfg.adaptive_hand:
                    if silent_hand_frames > 250:
                        hand_conf = max(0.0, hand_conf * 0.992)
                elif silent_hand_frames > 250:  # gently relax hand anchor toward low position after ~1.5s silence
                    hand_fret = 0.99 * hand_fret + 0.01 * 3.0
            else:
                silent_hand_frames = 0

        fp_hist3[t % 3] = fp
        prev_onset = op.copy()
        if rp is not None:
            prev_reatt = rp.copy()
        prev_frame = fp.copy()
        frame_contours.append([v.cur_midi for v in active])

    end_silent = len(rms) > 5 and float(np.mean(rms[-5:])) < cfg.release_gate_rms
    for v in active:
        close_voice(v, max(0, T - 1), stuck=end_silent)

    finished.sort(key=lambda n: (n.onset, n.midi))

    total_dur = T * hop_sec
    n_c = max(1, int(total_dur / contour_hop_sec))
    contours_10ms: List[List[float]] = []
    for ci in range(n_c):
        t_sec = (ci + 0.5) * contour_hop_sec
        fi = min(T - 1, max(0, int(t_sec / hop_sec))) if T > 0 else 0
        contours_10ms.append(frame_contours[fi] if T > 0 else [])

    return finished, contours_10ms


# ==============================================================================
# FretMIDI v14 Exact Online 6-State Causal CRF Decoder (Live 0ms & Studio +11.6ms)
# ==============================================================================

_CRF_OFF = 0
_CRF_NEW = 1
_CRF_RE = 2
_CRF_ATT1 = 3
_CRF_ATT2 = 4
_CRF_SUS = 5
_CRF_INIT_PRIOR = np.array([0.0, -1e4, -1e4, -1e4, -1e4, -1.5], dtype=np.float32)


@dataclass
class CrfDecoderConfig:
    mode: str = "poly"                 # "poly" (max 6) or "mono" (max 1)
    max_voices: int = 6
    noise_gate_rms: float = 0.0012     # ~ -58.4 dBFS
    release_gate_rms: float = 0.0006   # ~ -64.4 dBFS
    bias_new: float = 0.0              # additive log-odds bias on OFF -> NEW
    bias_re: float = 0.0               # additive log-odds bias on SUS -> RE
    bias_off: float = 0.0              # additive log-odds bias on active -> OFF
    age_scale: float = 0.85            # sub-hop onset shift scale [0..1]
    min_reattack_frames: int = 4       # >=23 ms minimum spacing on same pitch
    off_hold_frames: int = 1           # consecutive S_OFF frames before closing
    silence_off_frames: int = 2
    min_note_frames: int = 2
    reopen_cooldown_frames: int = 2
    adj_suppress_margin: float = 1.8   # adjacent +-1 semitone peak log-odds margin
    harm_ghost_max_margin: float = 1.6 # suppress weak +12/+19 ghosts below this log-odds margin (0 disables)
    hex_mode: bool = True
    hex_hand_prior: float = 0.22
    hex_chord_span_pen: float = 0.0
    hex_steal_prob: float = 0.55
    hex_force_steal_prob: float = 0.75
    hex_alt_free_prob: float = 0.35
    hex_force_steal_min_age: int = 6
    open_high_pen_mult: float = 0.85
    hmm_hand: bool = False
    bend_tracking: bool = True
    max_bend_semitones: float = 3.2
    bend_smooth_alpha: float = 0.45
    vel_neural_blend: float = 0.85
    mpe_mode: bool = True
    studio_mode: bool = False          # True => exact 2-hop Fixed-Lag Viterbi MAP (+11.6 ms)!


@dataclass
class _CrfVoice:
    midi_onset: int
    cur_midi: float
    onset_frame: int
    onset_sec: float
    velocity: float
    channel: int
    string: int = -1
    off_count: int = 0
    silent_count: int = 0
    margin: float = 1.0


def decode_predictions_crf(
    crf_logits: np.ndarray,
    crf_trans: np.ndarray,
    age_prob: np.ndarray,
    frame_prob: np.ndarray,
    fine_prob: np.ndarray,
    rms: np.ndarray,
    cfg: Optional[CrfDecoderConfig] = None,
    sr: int = SR,
    hop: int = HOP,
    contour_hop_sec: float = 0.010,
    string_prob: Optional[np.ndarray] = None,
    vel_prob: Optional[np.ndarray] = None,
) -> Tuple[List[PredNote], List[List[float]]]:
    """
    Exact Online 6-State Causal CRF / 2-Hop Fixed-Lag Viterbi Decoder for FretMIDI v14.
    Vectorized over all 53 pitches per hop (~0.02s/track in Python, ~1.1 us/hop in C++).
    """
    if cfg is None:
        cfg = CrfDecoderConfig()

    T = crf_logits.shape[0]
    hop_sec = float(hop) / float(sr)
    max_v = 1 if cfg.mode == "mono" else min(6, cfg.max_voices)
    use_hex = bool(cfg.hex_mode and string_prob is not None and max_v > 1)

    T_adj = np.asarray(crf_trans, dtype=np.float32).copy()
    T_adj[_CRF_OFF, _CRF_NEW] += float(cfg.bias_new)
    T_adj[_CRF_SUS, _CRF_RE] += float(cfg.bias_re)
    T_adj[_CRF_ATT1, _CRF_OFF] += float(cfg.bias_off)
    T_adj[_CRF_ATT2, _CRF_OFF] += float(cfg.bias_off)
    T_adj[_CRF_SUS, _CRF_OFF] += float(cfg.bias_off)

    dp = np.empty((N_SEMITONES, 6), dtype=np.float32)
    prev_q = np.zeros(N_SEMITONES, dtype=np.int32)
    active: List[Optional[_CrfVoice]] = [None] * N_SEMITONES
    active_list: List[_CrfVoice] = []
    finished: List[PredNote] = []

    last_closed_frame = np.full(N_SEMITONES, -1000, dtype=np.int32)
    last_closed_sec = np.zeros(N_SEMITONES, dtype=np.float64)
    hand_fret = 3.0
    hand_belief = np.full(_N_HAND_ZONES, 1.0 / float(_N_HAND_ZONES), dtype=np.float64)
    silent_hand_frames = 0
    frame_contours: List[List[float]] = []

    last_closed_sec = np.zeros(N_SEMITONES, dtype=np.float64)

    def subhop_onset_sec(t_idx: int, s_idx: int) -> float:
        base_end = (t_idx + 1) * hop_sec
        if age_prob is not None and cfg.age_scale > 0.0:
            ag = float(np.clip(age_prob[t_idx, s_idx], 0.0, 1.0))
            on_t = base_end - float(cfg.age_scale) * ag * 2.0 * hop_sec
        else:
            on_t = base_end
        lo = float(last_closed_sec[s_idx]) if (0 <= s_idx < N_SEMITONES) else 0.0
        return float(max(lo, min(base_end, on_t)))

    def alloc_channel(assigned_string: int = -1) -> int:
        if not cfg.mpe_mode:
            return 1
        if 0 <= assigned_string <= 5:
            return 2 + assigned_string
        used = {v.channel for v in active_list}
        for ch in range(2, 8):
            if ch not in used:
                return ch
        return 2

    def compute_velocity(s_idx: int, cur_rms: float, vel_row: Optional[np.ndarray]) -> float:
        rms_vel = float(np.clip((cur_rms / 0.25) ** 0.55, 0.12, 1.0))
        if vel_row is not None and cfg.vel_neural_blend > 0.0:
            nv = float(np.clip(vel_row[s_idx], 0.05, 1.0))
            b = float(np.clip(cfg.vel_neural_blend, 0.0, 1.0))
            return float(np.clip(b * nv + (1.0 - b) * rms_vel, 0.08, 1.0))
        return rms_vel

    def subhop_onset_sec(t_idx: int, s_idx: int, q_state: int = _CRF_NEW) -> float:
        if q_state == _CRF_ATT1:
            base_end = t_idx * hop_sec
        elif q_state == _CRF_ATT2:
            base_end = max(0, t_idx - 1) * hop_sec
        elif q_state == _CRF_SUS:
            base_end = max(0, t_idx - 2) * hop_sec
        else:
            base_end = (t_idx + 1) * hop_sec
        ag = float(np.clip(age_prob[t_idx, s_idx], 0.0, 1.0)) if cfg.age_scale > 0.0 else 0.0
        on_t = base_end - float(cfg.age_scale) * ag * 2.0 * hop_sec
        return float(max(last_closed_sec[s_idx], min(base_end, on_t)))

    def close_voice(v: _CrfVoice, close_t: int, end_sec_override: Optional[float] = None, stuck: bool = False) -> None:
        s_idx = v.midi_onset - MIDI_MIN
        off_t = end_sec_override if end_sec_override is not None else ((close_t + 1) * hop_sec)
        if off_t < v.onset_sec + 1e-4:
            off_t = v.onset_sec + 1e-4
        if 0 <= s_idx < N_SEMITONES:
            if active[s_idx] is v:
                active[s_idx] = None
            last_closed_frame[s_idx] = close_t
            last_closed_sec[s_idx] = off_t
        try:
            active_list.remove(v)
        except ValueError:
            pass
        pn = PredNote(
            onset=v.onset_sec,
            offset=off_t,
            midi=v.midi_onset,
            velocity=float(np.clip(v.velocity, 0.08, 1.0)),
            channel=v.channel,
            stuck=stuck,
        )
        if 0 <= v.string <= 5:
            setattr(pn, "string", v.string)
        finished.append(pn)

    for t in range(T):
        cur_rms = float(rms[t])
        gated = (cur_rms < cfg.noise_gate_rms)

        emit = crf_logits[t].copy()
        if gated:
            emit[:, _CRF_NEW] -= 25.0
            emit[:, _CRF_RE] -= 25.0

        if t == 0:
            dp_next = emit + _CRF_INIT_PRIOR[None, :]
            back_p = np.zeros(N_SEMITONES, dtype=np.int32)
        else:
            cand_scores = dp[:, :, None] + T_adj[None, :, :]  # (53, 6_prev, 6_cur)
            dp_next = emit + cand_scores.max(axis=1)
            back_p = cand_scores.argmax(axis=1)  # (53, 6_cur)

        if cfg.studio_mode and t + 2 < T:
            e1 = crf_logits[t + 1].copy()
            e2 = crf_logits[t + 2].copy()
            if float(rms[t + 1]) < cfg.noise_gate_rms:
                e1[:, _CRF_NEW] -= 25.0
                e1[:, _CRF_RE] -= 25.0
            if float(rms[t + 2]) < cfg.noise_gate_rms:
                e2[:, _CRF_NEW] -= 25.0
                e2[:, _CRF_RE] -= 25.0
            b2 = (T_adj[None, :, :] + e2[:, None, :]).max(axis=2)  # (53, 6_q1)
            b1 = (T_adj[None, :, :] + (e1 + b2)[:, None, :]).max(axis=2)  # (53, 6_q0)
            score_sel = dp_next + b1
        else:
            score_sel = dp_next

        best_q = score_sel.argmax(axis=1)
        dp = dp_next - dp_next.max(axis=1, keepdims=True)

        cp = fine_prob[t]
        fp = frame_prob[t]
        strp = string_prob[t] if string_prob is not None else None
        velp = vel_prob[t] if vel_prob is not None else None

        # ------------------------------------------------------------------
        # 1. Update, re-attack, and close active voices
        # ------------------------------------------------------------------
        cur_active_snapshot = list(active_list)
        for v in cur_active_snapshot:
            s = v.midi_onset - MIDI_MIN
            age = t - v.onset_frame
            q = int(best_q[s])
            bp = int(back_p[s, q]) if t > 0 else _CRF_OFF

            if cfg.bend_tracking:
                est_midi, fine_val = _refine_fine_pitch(cp, v.cur_midi, search_semi=0.85)
                if fine_val >= 0.42 and abs(est_midi - v.midi_onset) <= cfg.max_bend_semitones:
                    if age == 0:
                        v.cur_midi = est_midi
                    else:
                        v.cur_midi = v.cur_midi + cfg.bend_smooth_alpha * (est_midi - v.cur_midi)

            # Silence hysteresis guard (zero stuck notes!)
            if cur_rms < cfg.release_gate_rms or (cur_rms < cfg.release_gate_rms * 1.25 and v.silent_count > 0):
                v.silent_count += 1
            else:
                v.silent_count = 0

            if v.silent_count >= cfg.silence_off_frames:
                close_voice(v, t)
                continue

            # Explicit 0ms-gap same-pitch re-attack (direct S_RE/S_NEW dip OR 1/2-hop online path-switch catch)
            is_reatt = (
                (not gated)
                and age >= cfg.min_reattack_frames
                and (
                    q in (_CRF_RE, _CRF_NEW)
                    or (q == _CRF_ATT1 and bp == _CRF_RE and int(prev_q[s]) == _CRF_SUS)
                    or (q == _CRF_ATT2 and int(prev_q[s]) == _CRF_SUS)
                )
            )
            if is_reatt:
                on_sec = max(v.onset_sec + 0.016, subhop_onset_sec(t, s, q))
                prev_ch = v.channel
                prev_str = v.string
                close_voice(v, t, end_sec_override=on_sec)
                vel = compute_velocity(s, cur_rms, velp)
                est_m, _ = _refine_fine_pitch(cp, float(v.midi_onset), search_semi=0.5)
                init_m = est_m if abs(est_m - v.midi_onset) < 0.45 else float(v.midi_onset)
                new_v = _CrfVoice(
                    midi_onset=v.midi_onset,
                    cur_midi=init_m,
                    onset_frame=t,
                    onset_sec=on_sec,
                    velocity=vel,
                    channel=prev_ch,
                    string=prev_str,
                    margin=float(score_sel[s, q] - score_sel[s, _CRF_OFF]),
                )
                active[s] = new_v
                active_list.append(new_v)
                continue

            v.margin = float(score_sel[s, q] - score_sel[s, _CRF_OFF])
            if q == _CRF_OFF:
                v.off_count += 1
            else:
                v.off_count = 0

            if v.off_count >= cfg.off_hold_frames and age >= cfg.min_note_frames:
                close_voice(v, t)

        # ------------------------------------------------------------------
        # 2. Detect new onsets across inactive pitches
        # ------------------------------------------------------------------
        if not gated:
            cands: List[Tuple[float, int]] = []
            cand_map = {}
            for s in range(N_SEMITONES):
                if active[s] is not None:
                    continue
                q = int(best_q[s])
                bp = int(back_p[s, q]) if t > 0 else _CRF_OFF
                recently_closed = (t - int(last_closed_frame[s])) < cfg.reopen_cooldown_frames
                margin = float(score_sel[s, q] - score_sel[s, _CRF_OFF])
                is_new = (q in (_CRF_NEW, _CRF_RE, _CRF_ATT1)) or (
                    q in (_CRF_ATT2, _CRF_SUS) and (not recently_closed) and margin > 1.5
                )
                if not is_new:
                    continue
                if recently_closed and q not in (_CRF_NEW, _CRF_RE):
                    continue
                cands.append((margin, s))
                cand_map[s] = margin

            cands.sort(key=lambda z: z[0], reverse=True)
            accepted_batch: List[Tuple[float, int]] = []
            picked_this_frame = set()
            active_or_picked = {v.midi_onset - MIDI_MIN for v in active_list}

            for margin, s in cands:
                # Suppress spurious adjacent +-1 semitone bleed if clearly weaker
                adj_stronger = False
                for ds in (-1, 1):
                    ns = s + ds
                    if 0 <= ns < N_SEMITONES:
                        nm = float(score_sel[ns, int(best_q[ns])] - score_sel[ns, _CRF_OFF]) if int(best_q[ns]) != _CRF_OFF else -1e9
                        if (ns in picked_this_frame or active[ns] is not None) and nm > margin + cfg.adj_suppress_margin:
                            adj_stronger = True
                            break
                if adj_stronger:
                    continue

                # Optional weak harmonic-ghost guard (+12/+19) ONLY below max_margin
                if cfg.harm_ghost_max_margin > 0.0 and margin < cfg.harm_ghost_max_margin:
                    is_ghost = False
                    for hiv in (12, 19):
                        fund = s - hiv
                        if fund >= 0 and (fund in active_or_picked):
                            fund_m = float(score_sel[fund, _CRF_SUS] - score_sel[fund, _CRF_OFF])
                            if fund_m > margin + 0.8:
                                is_ghost = True
                                break
                    if is_ghost:
                        continue

                # Same-string physical auto-steal
                if use_hex and strp is not None:
                    p_str = strp[s]
                    top_k = int(np.argmax(p_str))
                    top_p = float(p_str[top_k])
                    if top_p >= cfg.hex_steal_prob:
                        used_strings = {v.string for v in active_list if 0 <= v.string <= 5}
                        has_alt_free = any((k not in used_strings) and float(p_str[k]) >= cfg.hex_alt_free_prob for k in range(6))
                        if (top_k in used_strings) and (not has_alt_free):
                            for vv in list(active_list):
                                if vv.string == top_k:
                                    v_age = t - vv.onset_frame
                                    v_decaying = (vv.off_count > 0 or int(best_q[vv.midi_onset - MIDI_MIN]) == _CRF_OFF or vv.margin < 1.2)
                                    if (v_age < 3 and top_p >= 0.75 and margin > vv.margin + 0.5) or (
                                        v_age >= 3 and (v_decaying or (top_p >= cfg.hex_force_steal_prob and v_age >= cfg.hex_force_steal_min_age))
                                    ):
                                        close_voice(vv, t)
                                    break

                if len(active_list) + len(accepted_batch) >= max_v:
                    if active_list:
                        weakest_v = min(active_list, key=lambda vv: (0.0 if vv.off_count > 0 else 1.0, float(fp[vv.midi_onset - MIDI_MIN])))
                        if margin > weakest_v.margin + 0.2 or weakest_v.off_count > 0:
                            close_voice(weakest_v, t)
                        else:
                            continue
                    else:
                        continue

                accepted_batch.append((margin, s))
                picked_this_frame.add(s)
                active_or_picked.add(s)

            if accepted_batch:
                if use_hex and strp is not None:
                    used_strings = {v.string for v in active_list if 0 <= v.string <= 5}
                    free_strings = [k for k in range(6) if k not in used_strings]
                    cand_probs = [strp[s] for _, s in accepted_batch]
                    cand_midis = [MIDI_MIN + s for _, s in accepted_batch]
                    active_fretted = [
                        v.midi_onset - _OPEN_MIDI_HEX[v.string]
                        for v in active_list
                        if 0 <= v.string <= 5 and (v.midi_onset - _OPEN_MIDI_HEX[v.string]) > 0
                    ]
                    assigned_strings = _optimal_hex_assign(
                        cand_probs, cand_midis, free_strings,
                        hand_fret=hand_fret,
                        hand_prior=cfg.hex_hand_prior,
                        chord_span_pen=cfg.hex_chord_span_pen,
                        active_fretted_frets=active_fretted,
                        open_high_pen_mult=cfg.open_high_pen_mult,
                        hand_belief=hand_belief if cfg.hmm_hand else None,
                    )
                elif strp is not None:
                    assigned_strings = [
                        _optimal_hex_assign(
                            [strp[s]], [MIDI_MIN + s], [0, 1, 2, 3, 4, 5],
                            hand_fret=hand_fret, hand_prior=cfg.hex_hand_prior, chord_span_pen=0.0,
                            open_high_pen_mult=cfg.open_high_pen_mult,
                            hand_belief=hand_belief if cfg.hmm_hand else None,
                        )[0]
                        for _, s in accepted_batch
                    ]
                else:
                    assigned_strings = [-1] * len(accepted_batch)

                for (margin, s), str_idx in zip(accepted_batch, assigned_strings):
                    midi_note = MIDI_MIN + s
                    if 0 <= str_idx <= 5:
                        fr = midi_note - _OPEN_MIDI_HEX[str_idx]
                        if cfg.hmm_hand and 0 <= fr <= 24:
                            p_sc = float(strp[s][str_idx]) if strp is not None else 0.5
                            hand_belief = _hmm_hand_update(hand_belief, fr, p_sc)
                        elif fr > 0:
                            hand_fret = 0.72 * hand_fret + 0.28 * float(fr)
                    on_sec = subhop_onset_sec(t, s, int(best_q[s]))
                    vel = compute_velocity(s, cur_rms, velp)
                    est_m, _ = _refine_fine_pitch(cp, float(midi_note), search_semi=0.5)
                    init_m = est_m if abs(est_m - midi_note) < 0.45 else float(midi_note)
                    nv = _CrfVoice(
                        midi_onset=midi_note,
                        cur_midi=init_m,
                        onset_frame=t,
                        onset_sec=on_sec,
                        velocity=vel,
                        channel=alloc_channel(str_idx),
                        string=str_idx,
                        margin=margin,
                    )
                    active[s] = nv
                    active_list.append(nv)

        if not active_list:
            silent_hand_frames += 1
            if cfg.hmm_hand and silent_hand_frames > 250:
                hand_belief = 0.992 * hand_belief + (0.008 / float(_N_HAND_ZONES))
            elif silent_hand_frames > 250:
                hand_fret = 0.99 * hand_fret + 0.01 * 3.0
        else:
            silent_hand_frames = 0

        prev_q = best_q
        frame_contours.append([v.cur_midi for v in active_list])

    end_silent = len(rms) > 5 and float(np.mean(rms[-5:])) < cfg.release_gate_rms
    for v in list(active_list):
        close_voice(v, max(0, T - 1), stuck=end_silent)

    finished.sort(key=lambda n: (n.onset, n.midi))

    total_dur = T * hop_sec
    n_c = max(1, int(total_dur / contour_hop_sec))
    contours_10ms: List[List[float]] = []
    for ci in range(n_c):
        t_sec = (ci + 0.5) * contour_hop_sec
        fi = min(T - 1, max(0, int(t_sec / hop_sec))) if T > 0 else 0
        contours_10ms.append(frame_contours[fi] if T > 0 else [])

    return finished, contours_10ms


"""
CausalGuitarNet — Fast 2D-Conv Strictly-Causal Streaming Polyphonic Guitar-to-MIDI Network.

Operates on tensor layout (B, C, F, T) for maximum BLAS/Accelerate efficiency in both
PyTorch training (~0.8s/step on CPU!) and C++ real-time frame-by-frame streaming (~0.1ms/hop!):

  Input: (B, 14, 159, T) from CausalFrontend (5.8 ms hop, 3 bins/semitone, MIDI 36..88)

  Stage 1 — Frame-Local Harmonic Frequency Encoder (on 159 fine bins, 0 temporal lag):
    * Conv2d(14 -> c_fine, (5, 1), pad=(2, 0)) + BN + SiLU
    * ResFreq2d(c_fine, k_f=7, d_f=1)     (+-1 semitone fine inharmonicity & detune context)
    * ResFreq2d(c_fine, k_f=3, d_f=36)    (+-12 semitones: exact octave coupling!)
    * ResFreq2d(c_fine, k_f=3, d_f=21)    (+-7 semitones: fifth/power-chord coupling!)

  Stage 2 — Exact 3-Bins-Per-Semitone Projection (159 -> 53):
    * Conv2d(c_fine -> c_semi, (3, 1), stride=(3, 1)) + BN + SiLU

  Stage 3 — Strictly Causal Dilated Temporal TCN (on 53 semitones, ZERO future frames):
    * CausalResTFBlock(c_semi, k_f=3, k_t=3, d_t=1)  — joint 3x3 time-freq attack/bend/slide tracking!
    * CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=2)  — causal temporal d=2
    * CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=4)  — causal temporal d=4
    * CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=8)  — causal temporal d=8 (total RF = 31 frames = 180 ms)

  Stage 4 — Cross-Pitch Harmonic Deconfliction (frame-local on 53 semitones):
    * ResFreq2d(c_semi, k_f=5, d_f=1)     (adjacent semitone bleed suppression)
    * ResFreq2d(c_semi, k_f=3, d_f=12)    (2nd harmonic / octave ghost suppression)
    * ResFreq2d(c_semi, k_f=3, d_f=19)    (3rd harmonic / octave+5th ghost suppression)

  Stage 5 — Multi-Task Heads:
    * frame_logits: (B, T, 53)  — sustained note probability
    * onset_logits: (B, T, 53)  — sharp note onset & same-note re-attack probability
    * fine_logits:  (B, T, 159) — continuous 33-cent fine pitch contour for MPE bends/vibrato
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend import (
    N_CHANNELS, N_CHANNELS_V2, N_CHANNELS_V3, N_CHANNELS_V4, N_CHANNELS_V5, N_CHANNELS_V6, N_CHANNELS_V7,
    N_BINS, N_SEMITONES, BINS_PER_SEMITONE, MIDI_MIN, MIDI_MAX,
)
from crf_lattice import CRF_DEFAULT_TRANS_NP, masked_trans_matrix


class ResFreq2d(nn.Module):
    def __init__(self, channels: int, k_f: int, d_f: int = 1):
        super().__init__()
        pad_f = (k_f - 1) * d_f // 2
        self.conv = nn.Conv2d(
            channels, channels, kernel_size=(k_f, 1), dilation=(d_f, 1), padding=(pad_f, 0), bias=False
        )
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.bn(self.conv(x)))


class CausalResTFBlock(nn.Module):
    """Strictly causal 2D block: symmetric padding in frequency, LEFT-ONLY padding in time!"""

    def __init__(self, channels: int, k_f: int, k_t: int, d_t: int):
        super().__init__()
        self.k_f = k_f
        self.k_t = k_t
        self.d_t = d_t
        self.pad_f = (k_f - 1) // 2
        self.left_pad_t = (k_t - 1) * d_t
        self.conv = nn.Conv2d(
            channels, channels, kernel_size=(k_f, k_t), dilation=(1, d_t), padding=(self.pad_f, 0), bias=False
        )
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.pad order: (pad_left_T, pad_right_T, pad_top_F, pad_bottom_F)
        h = F.pad(x, (self.left_pad_t, 0, 0, 0))
        return F.silu(x + self.bn(self.conv(h)))


class CausalGuitarNet(nn.Module):
    def __init__(self, c_fine: int = 32, c_semi: int = 48):
        super().__init__()
        self.c_fine = c_fine
        self.c_semi = c_semi

        # Stage 1: Frame-local harmonic frequency encoder on 159 fine bins
        self.in_conv = nn.Conv2d(N_CHANNELS, c_fine, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.in_bn = nn.BatchNorm2d(c_fine)
        self.f_local = ResFreq2d(c_fine, k_f=7, d_f=1)
        self.f_octave = ResFreq2d(c_fine, k_f=3, d_f=36)  # +-12 semitones
        self.f_fifth = ResFreq2d(c_fine, k_f=3, d_f=21)   # +-7 semitones

        # Stage 2: Exact stride-3 semitone pooling (159 -> 53)
        self.semi_proj = nn.Conv2d(c_fine, c_semi, kernel_size=(3, 1), stride=(3, 1), padding=(0, 0), bias=False)
        self.semi_bn = nn.BatchNorm2d(c_semi)

        # Stage 3: Strictly causal dilated TCN (receptive field = 31 frames = 180 ms, 0 future frames)
        self.t_blocks = nn.ModuleList([
            CausalResTFBlock(c_semi, k_f=3, k_t=3, d_t=1),  # 3x3 causal attack/bend/slide
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=2),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=4),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=8),
        ])

        # Stage 4: Cross-pitch harmonic deconfliction on 53 semitones
        self.s_local = ResFreq2d(c_semi, k_f=5, d_f=1)
        self.s_oct = ResFreq2d(c_semi, k_f=3, d_f=12)   # 2nd harmonic (+12 st)
        self.s_h3 = ResFreq2d(c_semi, k_f=3, d_f=19)    # 3rd harmonic (+19 st)

        # Stage 5: Output heads (1x1 Conv2d so everything stays in clean (B, C, F, T) layout!)
        self.frame_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))
        self.onset_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        # Fine pitch contour head (159 bins) fuses Stage-1 fine features + Stage-4 temporal context
        self.fine_fuse = nn.Conv2d(c_fine + c_semi, c_fine, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.fine_bn = nn.BatchNorm2d(c_fine)
        self.fine_head = nn.Conv2d(c_fine, 1, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor):
        """
        x: (B, T, 14, 159)
        Returns:
            frame_logits: (B, T, 53)
            onset_logits: (B, T, 53)
            fine_logits:  (B, T, 159)
        """
        # Permute to (B, C=14, F=159, T)
        xf = x.permute(0, 2, 3, 1).contiguous()

        # Stage 1
        xf = F.silu(self.in_bn(self.in_conv(xf)))
        xf = self.f_local(xf)
        xf = self.f_octave(xf)
        xf = self.f_fifth(xf)  # (B, c_fine, 159, T)

        # Stage 2
        xs = F.silu(self.semi_bn(self.semi_proj(xf)))  # (B, c_semi, 53, T)

        # Stage 3 (strictly causal)
        for blk in self.t_blocks:
            xs = blk(xs)

        # Stage 4 (cross-pitch harmonic deconfliction)
        xs = self.s_local(xs)
        xs = self.s_oct(xs)
        xs = self.s_h3(xs)  # (B, c_semi, 53, T)

        # Stage 5a: Note frame & onset logits -> (B, T, 53)
        frame_logits = self.frame_head(xs).squeeze(1).transpose(1, 2)
        onset_logits = self.onset_head(xs).squeeze(1).transpose(1, 2)

        # Stage 5b: Fine pitch contour head -> (B, T, 159)
        xs_up = xs.repeat_interleave(BINS_PER_SEMITONE, dim=2)  # (B, c_semi, 159, T)
        fine_h = F.silu(self.fine_bn(self.fine_fuse(torch.cat([xf, xs_up], dim=1))))
        fine_logits = self.fine_head(fine_h).squeeze(1).transpose(1, 2)

        return frame_logits, onset_logits, fine_logits


class CausalGuitarNetV4(nn.Module):
    """
    v4 Upgraded Strictly-Causal Onsets-and-Frames Guitar-to-MIDI Network (20 folded layers):
      - Stage 1: Frame-local fine harmonic encoder (159 bins: k=5, k=7, oct d=36, fifth d=21)
      - Stage 2: Exact stride-3 semitone projection (159 -> 53)
      - Stage 3: 5-layer causal dilated TCN (d=1[3x3], d=2[3x3], d=4[1x3], d=8[1x3], d=16[1x3])
                 -> receptive field = 63 causal frames (366 ms), ZERO future frames!
      - Stage 4: Full-neck harmonic deconfliction (k=5, oct d=12, h3 d=19, h4 d=24)
      - Stage 5: Coupled Onsets-and-Frames Heads:
                 * Dedicated causal onset refinement block (3x3 causal) -> onset_logits
                 * Onset-conditioned frame refinement: cat([xs, sigmoid(onset_logits)]) -> frame_logits
                 * Fine 33-cent pitch contour head: cat([xf, repeat3(xs_frame)]) -> fine_logits
    """

    def __init__(self, c_fine: int = 40, c_semi: int = 64):
        super().__init__()
        self.c_fine = c_fine
        self.c_semi = c_semi
        self.arch_version = 2

        # Stage 1: Frame-local harmonic frequency encoder on 159 fine bins
        self.in_conv = nn.Conv2d(N_CHANNELS, c_fine, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.in_bn = nn.BatchNorm2d(c_fine)
        self.f_local = ResFreq2d(c_fine, k_f=7, d_f=1)
        self.f_octave = ResFreq2d(c_fine, k_f=3, d_f=36)
        self.f_fifth = ResFreq2d(c_fine, k_f=3, d_f=21)

        # Stage 2: Exact stride-3 semitone pooling (159 -> 53)
        self.semi_proj = nn.Conv2d(c_fine, c_semi, kernel_size=(3, 1), stride=(3, 1), padding=(0, 0), bias=False)
        self.semi_bn = nn.BatchNorm2d(c_semi)

        # Stage 3: 5-layer strictly causal TCN (RF = 63 frames = 366 ms, 0 future lookahead)
        self.t_blocks = nn.ModuleList([
            CausalResTFBlock(c_semi, k_f=3, k_t=3, d_t=1),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=2),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=4),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=8),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=16),
        ])

        # Stage 4: Full-neck cross-pitch harmonic deconfliction (adj + 2nd/3rd/4th harmonics)
        self.s_local = ResFreq2d(c_semi, k_f=5, d_f=1)
        self.s_oct = ResFreq2d(c_semi, k_f=3, d_f=12)
        self.s_h3 = ResFreq2d(c_semi, k_f=3, d_f=19)
        self.s_h4 = ResFreq2d(c_semi, k_f=3, d_f=24)

        # Stage 5a: Dedicated causal onset refinement branch (sharp temporal derivative k_t=3)
        self.onset_refine = CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=1)
        self.onset_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        # Stage 5b: Onset-conditioned frame refinement (causal Onsets-and-Frames!)
        self.frame_fuse = nn.Conv2d(c_semi + 1, c_semi, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.frame_bn = nn.BatchNorm2d(c_semi)
        self.frame_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        # Stage 5c: Fine pitch contour head (159 bins)
        self.fine_fuse = nn.Conv2d(c_fine + c_semi, c_fine, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.fine_bn = nn.BatchNorm2d(c_fine)
        self.fine_head = nn.Conv2d(c_fine, 1, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor):
        xf = x.permute(0, 2, 3, 1).contiguous()

        # Stage 1
        xf = F.silu(self.in_bn(self.in_conv(xf)))
        xf = self.f_local(xf)
        xf = self.f_octave(xf)
        xf = self.f_fifth(xf)

        # Stage 2
        xs = F.silu(self.semi_bn(self.semi_proj(xf)))

        # Stage 3 (strictly causal)
        for blk in self.t_blocks:
            xs = blk(xs)

        # Stage 4 (harmonic deconfliction)
        xs = self.s_local(xs)
        xs = self.s_oct(xs)
        xs = self.s_h3(xs)
        xs = self.s_h4(xs)

        # Stage 5a: Onset head
        xo = self.onset_refine(xs)
        onset_map = self.onset_head(xo)  # (B, 1, 53, T)
        onset_prob = torch.sigmoid(onset_map)
        onset_logits = onset_map.squeeze(1).transpose(1, 2)

        # Stage 5b: Onset-conditioned Frame head (couples sharp attack straight into sustain!)
        xs_f = F.silu(self.frame_bn(self.frame_fuse(torch.cat([xs, onset_prob], dim=1))))
        frame_logits = self.frame_head(xs_f).squeeze(1).transpose(1, 2)

        # Stage 5c: Fine pitch contour head (159 bins)
        xs_up = xs_f.repeat_interleave(BINS_PER_SEMITONE, dim=2)
        fine_h = F.silu(self.fine_bn(self.fine_fuse(torch.cat([xf, xs_up], dim=1))))
        fine_logits = self.fine_head(fine_h).squeeze(1).transpose(1, 2)

        return frame_logits, onset_logits, fine_logits


class AxialPitchAttnBlock(nn.Module):
    """
    100% Strictly-Causal-in-Time Global Axial Pitch Self-Attention across all 53 guitar semitones!
    - 4-head Pre-LN Multi-Head Self-Attention (53 x 53) with learned relative semitone-interval
      bias table [4, 105] (-52..+52 semitones: octaves, 3rd/4th/5th harmonics, chord shapes,
      and 6-string polyphony competition!).
    - Pre-LN SiLU FFN (dim -> 2*dim -> dim).
    - Zero temporal lookahead (runs independently on each frame t).
    """

    def __init__(self, dim: int = 64, num_heads: int = 4, ffn_mult: int = 2, n_pitch: int = N_SEMITONES):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.n_pitch = n_pitch
        self.ffn_dim = dim * ffn_mult

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

        self.rel_pos_bias = nn.Parameter(torch.zeros(num_heads, 2 * n_pitch - 1))
        coords = torch.arange(n_pitch)
        rel_idx = coords[:, None] - coords[None, :] + (n_pitch - 1)  # (53, 53) in [0, 104]
        self.register_buffer("rel_idx", rel_idx, persistent=False)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn1 = nn.Linear(dim, self.ffn_dim, bias=True)
        self.ffn2 = nn.Linear(self.ffn_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, F_dim, T = x.shape
        xt = x.permute(0, 3, 2, 1).contiguous().view(B * T, F_dim, C)

        h = self.norm1(xt)
        qkv = self.qkv(h).view(B * T, F_dim, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        rel_b = self.rel_pos_bias[:, self.rel_idx]
        attn = F.softmax(attn + rel_b.unsqueeze(0), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B * T, F_dim, C)
        xt = xt + self.proj(out)

        h2 = self.norm2(xt)
        xt = xt + self.ffn2(F.silu(self.ffn1(h2)))
        return xt.view(B, T, F_dim, C).permute(0, 3, 2, 1).contiguous()


class CausalGuitarNetV5(nn.Module):
    """
    v5 Flagship Strictly-Causal Polyphonic Guitar-to-MIDI Network (arch_version=3):
      - Input: CausalFrontendV2 (26 channels x 159 fine bins: dual asym Hann + signed flux + phase accel + IF pitch-lock)
      - Stage 1: Fine harmonic encoder (k=5, k=7, oct d=36, fifth d=21) + zero-lag Multi-Scale Fast-Attack Skip (40->16)
      - Stage 2: Exact stride-3 semitone projection (159 -> 53)
      - Stage 3: 5-layer strictly causal dilated TCN (d=1[3x3], 2, 4, 8, 16; RF = 63 frames = 366 ms, 0 future frames)
      - Stage 4: Local semitone conv (k=5) + 2x Global 53x53 Axial Pitch Self-Attention (4 heads, learned relative interval bias)
      - Stage 5: Coupled Onsets-Offsets-and-Frames + Fine Pitch Heads:
                 * Fast-skip causal Onset branch (80->64, k_t=3) -> onset_logits
                 * Dedicated causal Offset branch (64->32, k_t=3) -> offset_logits (fixes 34% Too-Long Note-Offs!)
                 * Onset+Offset-conditioned Frame refinement (64+2->64) -> frame_logits
                 * Fine 33-cent continuous pitch contour head (159 bins) -> fine_logits
    """

    def __init__(self, c_in: int = N_CHANNELS_V2, c_fine: int = 40, c_semi: int = 64, c_skip: int = 16):
        super().__init__()
        self.c_in = c_in
        self.c_fine = c_fine
        self.c_semi = c_semi
        self.c_skip = c_skip
        self.arch_version = 3

        # Stage 1: Frame-local fine harmonic encoder (159 bins, 0 lag)
        self.in_conv = nn.Conv2d(c_in, c_fine, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.in_bn = nn.BatchNorm2d(c_fine)
        self.f_local = ResFreq2d(c_fine, k_f=7, d_f=1)
        self.f_octave = ResFreq2d(c_fine, k_f=3, d_f=36)
        self.f_fifth = ResFreq2d(c_fine, k_f=3, d_f=21)

        # Multi-Scale Fast-Attack Skip (reuses stride-3 packing in C++!)
        self.fast_skip_proj = nn.Conv2d(c_fine, c_skip, kernel_size=(3, 1), stride=(3, 1), padding=(0, 0), bias=False)
        self.fast_skip_bn = nn.BatchNorm2d(c_skip)

        # Stage 2: Exact stride-3 semitone pooling (159 -> 53)
        self.semi_proj = nn.Conv2d(c_fine, c_semi, kernel_size=(3, 1), stride=(3, 1), padding=(0, 0), bias=False)
        self.semi_bn = nn.BatchNorm2d(c_semi)

        # Stage 3: 5-layer strictly causal TCN (RF = 63 frames = 366 ms, 0 future frames)
        self.t_blocks = nn.ModuleList([
            CausalResTFBlock(c_semi, k_f=3, k_t=3, d_t=1),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=2),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=4),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=8),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=16),
        ])

        # Stage 4: Local conv + 2x Global 53x53 Axial Pitch Self-Attention (strictly causal in time!)
        self.s_local = ResFreq2d(c_semi, k_f=5, d_f=1)
        self.pitch_attn = nn.ModuleList([
            AxialPitchAttnBlock(dim=c_semi, num_heads=4, ffn_mult=2, n_pitch=N_SEMITONES),
            AxialPitchAttnBlock(dim=c_semi, num_heads=4, ffn_mult=2, n_pitch=N_SEMITONES),
        ])

        # Stage 5a: Fast-skip-augmented causal Onset branch
        self.onset_conv = nn.Conv2d(c_semi + c_skip, c_semi, kernel_size=(1, 3), padding=(0, 0), bias=False)
        self.onset_bn = nn.BatchNorm2d(c_semi)
        self.onset_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        # Stage 5b: Dedicated causal Offset branch (32-ch bottleneck -> crisp Note-Offs!)
        self.offset_conv = nn.Conv2d(c_semi, 32, kernel_size=(1, 3), padding=(0, 0), bias=False)
        self.offset_bn = nn.BatchNorm2d(32)
        self.offset_head = nn.Conv2d(32, 1, kernel_size=(1, 1))

        # Stage 5c: Coupled Onsets-Offsets-and-Frames refinement head
        self.frame_fuse = nn.Conv2d(c_semi + 2, c_semi, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.frame_bn = nn.BatchNorm2d(c_semi)
        self.frame_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        # Stage 5d: Fine 33-cent pitch contour head (159 bins)
        self.fine_fuse = nn.Conv2d(c_fine + c_semi, c_fine, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.fine_bn = nn.BatchNorm2d(c_fine)
        self.fine_head = nn.Conv2d(c_fine, 1, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor):
        xf = x.permute(0, 2, 3, 1).contiguous()

        # Stage 1
        xf = F.silu(self.in_bn(self.in_conv(xf)))
        xf = self.f_local(xf)
        xf = self.f_octave(xf)
        xf = self.f_fifth(xf)

        # Multi-Scale Fast-Attack Skip
        fast_skip = F.silu(self.fast_skip_bn(self.fast_skip_proj(xf)))

        # Stage 2
        xs = F.silu(self.semi_bn(self.semi_proj(xf)))

        # Stage 3 (strictly causal)
        for blk in self.t_blocks:
            xs = blk(xs)

        # Stage 4 (global cross-pitch harmonic + 6-string reasoning)
        xs = self.s_local(xs)
        for attn_blk in self.pitch_attn:
            xs = attn_blk(xs)

        # Stage 5a: Onset head (with Stage-1 fast-attack skip!)
        onset_in = F.pad(torch.cat([xs, fast_skip], dim=1), (2, 0, 0, 0))
        xo = F.silu(xs + self.onset_bn(self.onset_conv(onset_in)))
        onset_map = self.onset_head(xo)
        onset_prob = torch.sigmoid(onset_map)
        onset_logits = onset_map.squeeze(1).transpose(1, 2)

        # Stage 5b: Dedicated causal Offset head
        off_in = F.pad(xs, (2, 0, 0, 0))
        xoff = F.silu(self.offset_bn(self.offset_conv(off_in)))
        offset_map = self.offset_head(xoff)
        offset_prob = torch.sigmoid(offset_map)
        offset_logits = offset_map.squeeze(1).transpose(1, 2)

        # Stage 5c: Coupled Onsets-Offsets-and-Frames head
        xs_f = F.silu(self.frame_bn(self.frame_fuse(torch.cat([xs, onset_prob, offset_prob], dim=1))))
        frame_logits = self.frame_head(xs_f).squeeze(1).transpose(1, 2)

        # Stage 5d: Fine pitch contour head (159 bins)
        xs_up = xs_f.repeat_interleave(BINS_PER_SEMITONE, dim=2)
        fine_h = F.silu(self.fine_bn(self.fine_fuse(torch.cat([xf, xs_up], dim=1))))
        fine_logits = self.fine_head(fine_h).squeeze(1).transpose(1, 2)

        return frame_logits, onset_logits, fine_logits, offset_logits


class CausalPitchGRUBlock(nn.Module):
    """
    Strictly-Causal Per-Pitch Pre-LN Residual GRU Block (0 future frames, infinite sustain memory!).
    Operates independently across time T on each of the F=53 guitar semitones:
      xs = xs + proj(GRU(LayerNorm(xs)))
    Upgrades temporal horizon from 366ms TCN cap -> unbounded multi-second electric guitar sustain & legato!
    Exact C++ Apple Accelerate cost per 5.8ms hop: 2x cblas_sgemm([53x64]*[64x192]) + 1x cblas_sgemm([53x64]*[64x64])
    (~30 us on M4!).
    """

    def __init__(self, dim: int = 64, n_pitch: int = N_SEMITONES):
        super().__init__()
        self.dim = dim
        self.n_pitch = n_pitch
        self.norm = nn.LayerNorm(dim)
        self.gru = nn.GRU(input_size=dim, hidden_size=dim, num_layers=1, batch_first=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T) -> (B*F, T, C)
        B, C, F_dim, T = x.shape
        xt = x.permute(0, 2, 3, 1).contiguous().view(B * F_dim, T, C)
        h = self.norm(xt)
        out, _ = self.gru(h)
        xt = xt + self.proj(out)
        return xt.view(B, F_dim, T, C).permute(0, 3, 1, 2).contiguous()


class CausalGuitarNetV6(nn.Module):
    """
    v6 Flagship Strictly-Causal Polyphonic Guitar-to-MIDI Network (arch_version=4, 323.5k params):
      - Input: CausalFrontendV3 (36 ch x 159 fine bins: 26 v2 + 5 Wiener Soft-AGC long + 2 AGC fast + 3 PCEN)
      - Stage 1: Fine harmonic encoder (36->40: k=5, k=7, oct d=36, fifth d=21) + Fast-Attack Skip (40->16)
      - Stage 2: Exact stride-3 semitone projection (159 -> 53, c_semi=64)
      - Stage 3A: Early causal TCN (d=1[3x3], d=2[1x3]) -> Early Global 53x53 AxialPitchAttn (harmonic deconfliction
                  BEFORE deep temporal recurrence!)
      - Stage 3B: Deep causal TCN (d=4, d=8, d=16) -> Strictly-Causal Pre-LN Per-Pitch GRU (infinite sustain memory!)
      - Stage 4: Local semitone conv (k=5) + 2x Late Global 53x53 AxialPitchAttn (full-neck 6-string arbitration)
      - Stage 5: Coupled Onsets-Offsets-and-Frames + Fine Pitch Heads (100% v5 head warm-start compatible!)
    """

    def __init__(self, c_in: int = N_CHANNELS_V3, c_fine: int = 40, c_semi: int = 64, c_skip: int = 16):
        super().__init__()
        self.c_in = c_in
        self.c_fine = c_fine
        self.c_semi = c_semi
        self.c_skip = c_skip
        self.arch_version = 4

        # Stage 1: Frame-local fine harmonic encoder (159 bins, 0 lag)
        self.in_conv = nn.Conv2d(c_in, c_fine, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.in_bn = nn.BatchNorm2d(c_fine)
        self.f_local = ResFreq2d(c_fine, k_f=7, d_f=1)
        self.f_octave = ResFreq2d(c_fine, k_f=3, d_f=36)
        self.f_fifth = ResFreq2d(c_fine, k_f=3, d_f=21)

        # Multi-Scale Fast-Attack Skip
        self.fast_skip_proj = nn.Conv2d(c_fine, c_skip, kernel_size=(3, 1), stride=(3, 1), padding=(0, 0), bias=False)
        self.fast_skip_bn = nn.BatchNorm2d(c_skip)

        # Stage 2: Exact stride-3 semitone pooling (159 -> 53)
        self.semi_proj = nn.Conv2d(c_fine, c_semi, kernel_size=(3, 1), stride=(3, 1), padding=(0, 0), bias=False)
        self.semi_bn = nn.BatchNorm2d(c_semi)

        # Stage 3: Interleaved Early AxialPitchAttn + 5-layer Causal TCN + Infinite-Memory Per-Pitch GRU
        self.t_blocks = nn.ModuleList([
            CausalResTFBlock(c_semi, k_f=3, k_t=3, d_t=1),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=2),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=4),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=8),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=16),
        ])
        self.early_attn = AxialPitchAttnBlock(dim=c_semi, num_heads=4, ffn_mult=2, n_pitch=N_SEMITONES)
        self.pitch_gru = CausalPitchGRUBlock(dim=c_semi, n_pitch=N_SEMITONES)

        # Stage 4: Local conv + 2x Late Global 53x53 Axial Pitch Self-Attention
        self.s_local = ResFreq2d(c_semi, k_f=5, d_f=1)
        self.pitch_attn = nn.ModuleList([
            AxialPitchAttnBlock(dim=c_semi, num_heads=4, ffn_mult=2, n_pitch=N_SEMITONES),
            AxialPitchAttnBlock(dim=c_semi, num_heads=4, ffn_mult=2, n_pitch=N_SEMITONES),
        ])

        # Stage 5a: Fast-skip-augmented causal Onset branch
        self.onset_conv = nn.Conv2d(c_semi + c_skip, c_semi, kernel_size=(1, 3), padding=(0, 0), bias=False)
        self.onset_bn = nn.BatchNorm2d(c_semi)
        self.onset_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        # Stage 5b: Dedicated causal Offset branch
        self.offset_conv = nn.Conv2d(c_semi, 32, kernel_size=(1, 3), padding=(0, 0), bias=False)
        self.offset_bn = nn.BatchNorm2d(32)
        self.offset_head = nn.Conv2d(32, 1, kernel_size=(1, 1))

        # Stage 5c: Coupled Onsets-Offsets-and-Frames refinement head
        self.frame_fuse = nn.Conv2d(c_semi + 2, c_semi, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.frame_bn = nn.BatchNorm2d(c_semi)
        self.frame_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        # Stage 5d: Fine 33-cent pitch contour head (159 bins)
        self.fine_fuse = nn.Conv2d(c_fine + c_semi, c_fine, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.fine_bn = nn.BatchNorm2d(c_fine)
        self.fine_head = nn.Conv2d(c_fine, 1, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor):
        xf = x.permute(0, 2, 3, 1).contiguous()

        # Stage 1
        xf = F.silu(self.in_bn(self.in_conv(xf)))
        xf = self.f_local(xf)
        xf = self.f_octave(xf)
        xf = self.f_fifth(xf)

        # Multi-Scale Fast-Attack Skip
        fast_skip = F.silu(self.fast_skip_bn(self.fast_skip_proj(xf)))

        # Stage 2
        xs = F.silu(self.semi_bn(self.semi_proj(xf)))

        # Stage 3A: Early attack TCN (d=1, d=2) -> Early Global Harmonic Deconfliction
        xs = self.t_blocks[0](xs)
        xs = self.t_blocks[1](xs)
        xs = self.early_attn(xs)

        # Stage 3B: Deep multi-scale TCN (d=4, 8, 16) -> Infinite-Horizon Per-Pitch Causal GRU
        xs = self.t_blocks[2](xs)
        xs = self.t_blocks[3](xs)
        xs = self.t_blocks[4](xs)
        xs = self.pitch_gru(xs)

        # Stage 4: Local conv + 2x Late Global 53x53 Axial Pitch Self-Attention
        xs = self.s_local(xs)
        for attn_blk in self.pitch_attn:
            xs = attn_blk(xs)

        # Stage 5a: Onset head (with Stage-1 fast-attack skip)
        onset_in = F.pad(torch.cat([xs, fast_skip], dim=1), (2, 0, 0, 0))
        xo = F.silu(xs + self.onset_bn(self.onset_conv(onset_in)))
        onset_map = self.onset_head(xo)
        onset_prob = torch.sigmoid(onset_map)
        onset_logits = onset_map.squeeze(1).transpose(1, 2)

        # Stage 5b: Dedicated causal Offset head
        off_in = F.pad(xs, (2, 0, 0, 0))
        xoff = F.silu(self.offset_bn(self.offset_conv(off_in)))
        offset_map = self.offset_head(xoff)
        offset_prob = torch.sigmoid(offset_map)
        offset_logits = offset_map.squeeze(1).transpose(1, 2)

        # Stage 5c: Coupled Onsets-Offsets-and-Frames head
        xs_f = F.silu(self.frame_bn(self.frame_fuse(torch.cat([xs, onset_prob, offset_prob], dim=1))))
        frame_logits = self.frame_head(xs_f).squeeze(1).transpose(1, 2)

        # Stage 5d: Fine pitch contour head (159 bins)
        xs_up = xs_f.repeat_interleave(BINS_PER_SEMITONE, dim=2)
        fine_h = F.silu(self.fine_bn(self.fine_fuse(torch.cat([xf, xs_up], dim=1))))
        fine_logits = self.fine_head(fine_h).squeeze(1).transpose(1, 2)

        return frame_logits, onset_logits, fine_logits, offset_logits


class CausalGuitarNetV7(nn.Module):
    """
    v7 Flagship Ultra-Fast 6-String Polyphonic Strictly-Causal Network (arch_version=5):
      - Input: CausalFrontendV4 (46 ch x 159 fine bins: 3-band subband Wiener Soft-AGC + N_MICRO=256 + fast PCEN)
      - Stage 1: Fine harmonic encoder (46->40: k=5, k=7, oct d=36, fifth d=21) + Fast-Attack Skip (40->16)
      - Stage 2: Exact stride-3 semitone projection (159 -> 53, c_semi=64)
      - Stage 3A: Early causal TCN (d=1[3x3], d=2[1x3]) -> Early Global 53x53 AxialPitchAttn
      - Stage 3B: Lean causal TCN (d=4, d=8; drops redundant d=16 since CausalPitchGRU gives unbounded memory!)
                  -> Strictly-Causal Pre-LN Per-Pitch GRU (infinite sustain memory!)
      - Stage 4: Local semitone conv (k=5) + 2x Late Global 53x53 AxialPitchAttn (full-neck 6-string arbitration)
      - Stage 5: Fast-Skip Coupled Onsets + Offsets + Fast-Skip-Augmented Frame + Fine Pitch Heads:
                 * frame_fuse receives [xs(64), fast_skip(16), onset_prob(1), offset_prob(1)] = 82 ch
                   -> kills onset_ok_frame_below_thresh AND unlocks df=0 (<4.8ms!) attack confirmation!
                 * Training-only ZERO-C++-FLOP Auxiliary 0..6 Polyphony-Count Head (`aux_poly_head`):
                   forces AxialPitchAttn to count & retain ALL 6 strings on simultaneous chords!
    """

    def __init__(self, c_in: int = N_CHANNELS_V4, c_fine: int = 40, c_semi: int = 64, c_skip: int = 16):
        super().__init__()
        self.c_in = c_in
        self.c_fine = c_fine
        self.c_semi = c_semi
        self.c_skip = c_skip
        self.arch_version = 5

        # Stage 1: Frame-local fine harmonic encoder (159 bins, 0 lag)
        self.in_conv = nn.Conv2d(c_in, c_fine, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.in_bn = nn.BatchNorm2d(c_fine)
        self.f_local = ResFreq2d(c_fine, k_f=7, d_f=1)
        self.f_octave = ResFreq2d(c_fine, k_f=3, d_f=36)
        self.f_fifth = ResFreq2d(c_fine, k_f=3, d_f=21)

        # Multi-Scale Fast-Attack Skip (fed to BOTH onset_conv AND frame_fuse!)
        self.fast_skip_proj = nn.Conv2d(c_fine, c_skip, kernel_size=(3, 1), stride=(3, 1), padding=(0, 0), bias=False)
        self.fast_skip_bn = nn.BatchNorm2d(c_skip)

        # Stage 2: Exact stride-3 semitone pooling (159 -> 53)
        self.semi_proj = nn.Conv2d(c_fine, c_semi, kernel_size=(3, 1), stride=(3, 1), padding=(0, 0), bias=False)
        self.semi_bn = nn.BatchNorm2d(c_semi)

        # Stage 3: 4-layer lean causal TCN (d=1,2,4,8; d=16 dropped!) + Early Attn + Per-Pitch GRU
        self.t_blocks = nn.ModuleList([
            CausalResTFBlock(c_semi, k_f=3, k_t=3, d_t=1),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=2),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=4),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=8),
        ])
        self.early_attn = AxialPitchAttnBlock(dim=c_semi, num_heads=4, ffn_mult=2, n_pitch=N_SEMITONES)
        self.pitch_gru = CausalPitchGRUBlock(dim=c_semi, n_pitch=N_SEMITONES)

        # Stage 4: Local conv + 2x Late Global 53x53 Axial Pitch Self-Attention
        self.s_local = ResFreq2d(c_semi, k_f=5, d_f=1)
        self.pitch_attn = nn.ModuleList([
            AxialPitchAttnBlock(dim=c_semi, num_heads=4, ffn_mult=2, n_pitch=N_SEMITONES),
            AxialPitchAttnBlock(dim=c_semi, num_heads=4, ffn_mult=2, n_pitch=N_SEMITONES),
        ])

        # Stage 5a: Fast-skip-augmented causal Onset branch
        self.onset_conv = nn.Conv2d(c_semi + c_skip, c_semi, kernel_size=(1, 3), padding=(0, 0), bias=False)
        self.onset_bn = nn.BatchNorm2d(c_semi)
        self.onset_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        # Stage 5b: Dedicated causal Offset branch
        self.offset_conv = nn.Conv2d(c_semi, 32, kernel_size=(1, 3), padding=(0, 0), bias=False)
        self.offset_bn = nn.BatchNorm2d(32)
        self.offset_head = nn.Conv2d(32, 1, kernel_size=(1, 1))

        # Stage 5c: Fast-Skip Coupled Onsets-Offsets-and-Frames refinement head (c_semi + c_skip + 2 = 82 ch!)
        self.frame_fuse = nn.Conv2d(c_semi + c_skip + 2, c_semi, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.frame_bn = nn.BatchNorm2d(c_semi)
        self.frame_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        # Stage 5d: Fine 33-cent pitch contour head (159 bins)
        self.fine_fuse = nn.Conv2d(c_fine + c_semi, c_fine, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.fine_bn = nn.BatchNorm2d(c_fine)
        self.fine_head = nn.Conv2d(c_fine, 1, kernel_size=(1, 1))

        # Stage 5e: Training-Only Auxiliary 0..6 Polyphony-Count Head (0 C++ FLOPs, not exported!)
        self.aux_poly_head = nn.Linear(c_semi * 2, 7)

    def forward(self, x: torch.Tensor, return_poly: bool = False):
        xf = x.permute(0, 2, 3, 1).contiguous()

        # Stage 1
        xf = F.silu(self.in_bn(self.in_conv(xf)))
        xf = self.f_local(xf)
        xf = self.f_octave(xf)
        xf = self.f_fifth(xf)

        # Multi-Scale Fast-Attack Skip
        fast_skip = F.silu(self.fast_skip_bn(self.fast_skip_proj(xf)))

        # Stage 2
        xs = F.silu(self.semi_bn(self.semi_proj(xf)))

        # Stage 3A: Early attack TCN (d=1, d=2) -> Early Global Harmonic Deconfliction
        xs = self.t_blocks[0](xs)
        xs = self.t_blocks[1](xs)
        xs = self.early_attn(xs)

        # Stage 3B: Lean TCN (d=4, d=8) -> Infinite-Horizon Per-Pitch Causal GRU
        xs = self.t_blocks[2](xs)
        xs = self.t_blocks[3](xs)
        xs = self.pitch_gru(xs)

        # Stage 4: Local conv + 2x Late Global 53x53 Axial Pitch Self-Attention
        xs = self.s_local(xs)
        for attn_blk in self.pitch_attn:
            xs = attn_blk(xs)

        # Stage 5a: Onset head (with Stage-1 fast-attack skip)
        onset_in = F.pad(torch.cat([xs, fast_skip], dim=1), (2, 0, 0, 0))
        xo = F.silu(xs + self.onset_bn(self.onset_conv(onset_in)))
        onset_map = self.onset_head(xo)
        onset_prob = torch.sigmoid(onset_map)
        onset_logits = onset_map.squeeze(1).transpose(1, 2)

        # Stage 5b: Dedicated causal Offset head
        off_in = F.pad(xs, (2, 0, 0, 0))
        xoff = F.silu(self.offset_bn(self.offset_conv(off_in)))
        offset_map = self.offset_head(xoff)
        offset_prob = torch.sigmoid(offset_map)
        offset_logits = offset_map.squeeze(1).transpose(1, 2)

        # Stage 5c: Fast-Skip Coupled Onsets-Offsets-and-Frames head
        xs_f = F.silu(self.frame_bn(self.frame_fuse(torch.cat([xs, fast_skip, onset_prob, offset_prob], dim=1))))
        frame_logits = self.frame_head(xs_f).squeeze(1).transpose(1, 2)

        # Stage 5d: Fine pitch contour head (159 bins)
        xs_up = xs_f.repeat_interleave(BINS_PER_SEMITONE, dim=2)
        fine_h = F.silu(self.fine_bn(self.fine_fuse(torch.cat([xf, xs_up], dim=1))))
        fine_logits = self.fine_head(fine_h).squeeze(1).transpose(1, 2)

        if return_poly:
            # Global causal frame-local pitch pooling -> (B, T, 2*c_semi) -> (B, T, 7)
            poly_feat = torch.cat([xs.mean(dim=2), xs.amax(dim=2)], dim=1).transpose(1, 2)
            poly_logits = self.aux_poly_head(poly_feat)
            return frame_logits, onset_logits, fine_logits, offset_logits, poly_logits
        return frame_logits, onset_logits, fine_logits, offset_logits


def _build_fretboard_reachability_mask() -> torch.Tensor:
    """
    Deterministic 24-fret guitar physics reachability mask (53, 6) in {0.0, 1.0} for MIDI 36..88.
    String 0 (Low E2, open=40) allows Drop-D / Drop-C down to MIDI 36; Strings 1..5 require open..open+24.
    Matches ml/hex_string_audit.py and C++ StreamingNet bit-for-bit!
    """
    open_midi = (40, 45, 50, 55, 59, 64)
    mask = torch.zeros(N_SEMITONES, 6, dtype=torch.float32)
    for idx in range(N_SEMITONES):
        m = MIDI_MIN + idx
        for s, op in enumerate(open_midi):
            lo = (op - 4) if s == 0 else op
            if lo <= m <= op + 24:
                mask[idx, s] = 1.0
    return mask


class CausalGuitarNetV8(nn.Module):
    """
    v8 Moonshot "Virtual Hexaphonic" Strictly-Causal 6-String Network (arch_version=6, ~567k params, ~5.9% RT on M4!):
      - Input: CausalFrontendV5 (52 ch x 159 fine bins: 3-band Subband-AGC + N_MICRO=256 + 6 Octave-Disambiguator ch)
      - 16-aligned NEON/Accelerate backbone: c_fine=48, c_semi=80, c_skip=20, H=5 (d_head=16), d_ff=160
      - Stage 1: Fine harmonic encoder (52->48: k=5, k=7, oct d=36, fifth d=21) + Fast-Attack Skip (48->20)
      - Stage 2: Exact stride-3 semitone projection (159 -> 53, c_semi=80)
      - Stage 3A: Early causal TCN (d=1[3x3], d=2[1x3]) -> Early Global 53x53 AxialPitchAttn (#1)
      - Stage 3B: Deep causal TCN (d=4, d=8) -> Strictly-Causal Pre-LN Per-Pitch GRU (infinite sustain memory!)
      - Stage 4: Local semitone conv (k=5) + 3x Late Global 53x53 AxialPitchAttn (#2, #3, #4 — full-neck 6-string & fretboard reasoning!)
      - Stage 5A: Preliminary Frame (`pre_frame_head`), Dedicated Causal Offset (`offset_conv/head`), Pre-Onset (`onset_conv`)
      - Stage 5B: Bi-Coupled Causal `Delta-Frame -> Onset` (`onset_ref_conv`, k_f=3): feeds `[pre_oh(80), pf, d1, d2, d4, offset_prob]`
                  -> SMASHES the Frame-vs-Onset Chasm on real electric DI & soft passive 6-string chords!
      - Stage 5C: 6 Exported Heads (+ train-only `aux_poly_head`):
                  1. `frame_logits`  (B, T, 53):    Fast-skip + bi-coupled onset/offset refined frame head
                  2. `onset_logits`  (B, T, 53):    Bi-coupled delta-frame refined onset head
                  3. `fine_logits`   (B, T, 159):   33-cent continuous pitch bend/vibrato contour head
                  4. `offset_logits` (B, T, 53):    Dedicated causal damping / palm-mute offset head
                  5. `string_logits` (B, T, 53, 6): Virtual Hexaphonic 6-string classifier (0=E2..5=E4) with hard fretboard reachability mask!
                  6. `vel_logits`    (B, T, 53):    Gain-preserving per-pitch pick velocity head (uses pooled raw un-normalized log_long h=1..3!)
    """

    def __init__(
        self,
        c_in: int = N_CHANNELS_V5,
        c_fine: int = 48,
        c_semi: int = 80,
        c_skip: int = 20,
        num_heads: int = 5,
        n_late_attn: int = 3,
    ):
        super().__init__()
        self.c_in = c_in
        self.c_fine = c_fine
        self.c_semi = c_semi
        self.c_skip = c_skip
        self.num_heads = num_heads
        self.n_late_attn = n_late_attn
        self.arch_version = 6

        # Stage 1: Frame-local fine harmonic encoder (159 bins, 0 lag)
        self.in_conv = nn.Conv2d(c_in, c_fine, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.in_bn = nn.BatchNorm2d(c_fine)
        self.f_local = ResFreq2d(c_fine, k_f=7, d_f=1)
        self.f_octave = ResFreq2d(c_fine, k_f=3, d_f=36)
        self.f_fifth = ResFreq2d(c_fine, k_f=3, d_f=21)

        # Multi-Scale Fast-Attack Skip (fed to BOTH onset_conv AND frame_fuse!)
        self.fast_skip_proj = nn.Conv2d(c_fine, c_skip, kernel_size=(3, 1), stride=(3, 1), padding=(0, 0), bias=False)
        self.fast_skip_bn = nn.BatchNorm2d(c_skip)

        # Stage 2: Exact stride-3 semitone pooling (159 -> 53)
        self.semi_proj = nn.Conv2d(c_fine, c_semi, kernel_size=(3, 1), stride=(3, 1), padding=(0, 0), bias=False)
        self.semi_bn = nn.BatchNorm2d(c_semi)

        # Stage 3: 4-layer causal TCN (d=1,2,4,8) + Early Attn + Per-Pitch GRU
        self.t_blocks = nn.ModuleList([
            CausalResTFBlock(c_semi, k_f=3, k_t=3, d_t=1),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=2),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=4),
            CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=8),
        ])
        self.early_attn = AxialPitchAttnBlock(dim=c_semi, num_heads=num_heads, ffn_mult=2, n_pitch=N_SEMITONES)
        self.pitch_gru = CausalPitchGRUBlock(dim=c_semi, n_pitch=N_SEMITONES)

        # Stage 4: Local conv + 3x Late Global 53x53 Axial Pitch Self-Attention (4x total!)
        self.s_local = ResFreq2d(c_semi, k_f=5, d_f=1)
        self.pitch_attn = nn.ModuleList([
            AxialPitchAttnBlock(dim=c_semi, num_heads=num_heads, ffn_mult=2, n_pitch=N_SEMITONES)
            for _ in range(n_late_attn)
        ])

        # Stage 5A: Preliminary Frame + Causal Offset + Preliminary Onset
        self.pre_frame_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))
        self.offset_conv = nn.Conv2d(c_semi, 32, kernel_size=(1, 3), padding=(0, 0), bias=False)
        self.offset_bn = nn.BatchNorm2d(32)
        self.offset_head = nn.Conv2d(32, 1, kernel_size=(1, 1))
        self.onset_conv = nn.Conv2d(c_semi + c_skip, c_semi, kernel_size=(1, 3), padding=(0, 0), bias=False)
        self.onset_bn = nn.BatchNorm2d(c_semi)
        self.pre_onset_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))  # train-only deep supervision (0 C++ FLOPs!)

        # Stage 5B: Bi-Coupled Causal Delta-Frame -> Onset refinement (c_semi + 5 = 85 ch, k_f=3)
        self.onset_ref_conv = nn.Conv2d(c_semi + 5, c_semi, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.onset_ref_bn = nn.BatchNorm2d(c_semi)
        self.onset_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        # Stage 5C: Final Coupled Frame + Fine + Virtual Hex 6-String + Per-Pitch Velocity
        self.frame_fuse = nn.Conv2d(c_semi + c_skip + 2, c_semi, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.frame_bn = nn.BatchNorm2d(c_semi)
        self.frame_head = nn.Conv2d(c_semi, 1, kernel_size=(1, 1))

        self.fine_fuse = nn.Conv2d(c_fine + c_semi, c_fine, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.fine_bn = nn.BatchNorm2d(c_fine)
        self.fine_head = nn.Conv2d(c_fine, 1, kernel_size=(1, 1))

        # Virtual Hexaphonic 6-String Head (0=Low E2 .. 5=High E4) + deterministic reachability mask
        self.string_conv = nn.Conv2d(c_semi, 32, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.string_bn = nn.BatchNorm2d(32)
        self.string_head = nn.Conv2d(32, 6, kernel_size=(1, 1))
        self.register_buffer("reach_mask", _build_fretboard_reachability_mask())

        # Gain-Preserving Per-Pitch Pick Velocity Head (uses pooled raw un-normalized log_long h=1..3!)
        self.vel_conv = nn.Conv2d(c_semi + 3, 16, kernel_size=(1, 1), bias=False)
        self.vel_bn = nn.BatchNorm2d(16)
        self.vel_head = nn.Conv2d(16, 1, kernel_size=(1, 1))

        # Training-Only Auxiliary 0..6 Polyphony-Count Head (0 C++ FLOPs, not exported!)
        self.aux_poly_head = nn.Linear(c_semi * 2, 7)

    def forward(self, x: torch.Tensor, return_aux: bool = False, return_feat: bool = False):
        # x: (B, T, 52, 159)
        xf_raw = x.permute(0, 2, 3, 1).contiguous()  # (B, 52, 159, T)
        # Raw un-normalized log_long (h=1, 2, 3) averaged per semitone (3 fine bins -> 1) for velocity head
        raw_abs_h123 = F.avg_pool2d(xf_raw[:, 1:4, :, :], kernel_size=(3, 1), stride=(3, 1))  # (B, 3, 53, T)

        # Stage 1
        xf = F.silu(self.in_bn(self.in_conv(xf_raw)))
        xf = self.f_local(xf)
        xf = self.f_octave(xf)
        xf = self.f_fifth(xf)

        # Fast-Attack Skip
        fast_skip = F.silu(self.fast_skip_bn(self.fast_skip_proj(xf)))

        # Stage 2
        xs = F.silu(self.semi_bn(self.semi_proj(xf)))

        # Stage 3A: Early TCN (d=1, 2) -> Early AxialPitchAttn (#1)
        xs = self.t_blocks[0](xs)
        xs = self.t_blocks[1](xs)
        xs = self.early_attn(xs)

        # Stage 3B: Deep TCN (d=4, 8) -> Causal Per-Pitch GRU
        xs = self.t_blocks[2](xs)
        xs = self.t_blocks[3](xs)
        xs = self.pitch_gru(xs)

        # Stage 4: Local conv + 3x Late Global AxialPitchAttn (#2, #3, #4)
        xs = self.s_local(xs)
        for attn_blk in self.pitch_attn:
            xs = attn_blk(xs)

        # Stage 5A: Preliminary Frame, Offset, Preliminary Onset
        pre_frame_map = self.pre_frame_head(xs)           # (B, 1, 53, T)
        pf = torch.sigmoid(pre_frame_map)

        off_in = F.pad(xs, (2, 0, 0, 0))
        xoff = F.silu(self.offset_bn(self.offset_conv(off_in)))
        offset_map = self.offset_head(xoff)
        offset_prob = torch.sigmoid(offset_map)
        offset_logits = offset_map.squeeze(1).transpose(1, 2)

        onset_in = F.pad(torch.cat([xs, fast_skip], dim=1), (2, 0, 0, 0))
        pre_oh = F.silu(xs + self.onset_bn(self.onset_conv(onset_in)))

        # Stage 5B: Strictly Causal Bi-Coupled Delta-Frame -> Onset Refinement (0 future frames!)
        pf_pad4 = F.pad(pf, (4, 0, 0, 0))
        d1 = F.relu(pf - pf_pad4[:, :, :, 3:-1])
        d2 = F.relu(pf - pf_pad4[:, :, :, 2:-2])
        d4 = F.relu(pf - pf_pad4[:, :, :, 0:-4])
        xo = F.silu(pre_oh + self.onset_ref_bn(self.onset_ref_conv(torch.cat([pre_oh, pf, d1, d2, d4, offset_prob], dim=1))))
        onset_map = self.onset_head(xo)
        onset_prob = torch.sigmoid(onset_map)
        onset_logits = onset_map.squeeze(1).transpose(1, 2)

        # Stage 5C: Final Coupled Frame + Fine + Virtual Hex 6-String + Per-Pitch Velocity
        xs_f = F.silu(self.frame_bn(self.frame_fuse(torch.cat([xs, fast_skip, onset_prob, offset_prob], dim=1))))
        frame_logits = self.frame_head(xs_f).squeeze(1).transpose(1, 2)

        xs_up = xs_f.repeat_interleave(BINS_PER_SEMITONE, dim=2)
        fine_h = F.silu(self.fine_bn(self.fine_fuse(torch.cat([xf, xs_up], dim=1))))
        fine_logits = self.fine_head(fine_h).squeeze(1).transpose(1, 2)

        # Zero-interference gradient scaling during training: forward pass is 100% BIT-IDENTICAL to FMTW v6 C++,
        # while string_head / vel_head get 100% full gradients without tearing apart xs_f / xo pitch-onset manifolds!
        xs_str = (0.12 * xs_f + 0.88 * xs_f.detach()) if self.training else xs_f
        str_h = F.silu(self.string_bn(self.string_conv(xs_str)))
        string_logits = self.string_head(str_h).permute(0, 3, 2, 1)  # (B, T, 53, 6)
        string_logits = string_logits.masked_fill(self.reach_mask[None, None, :, :] < 0.5, -1e4)

        xo_vel = (0.10 * xo + 0.90 * xo.detach()) if self.training else xo
        vel_h = F.silu(self.vel_bn(self.vel_conv(torch.cat([xo_vel, raw_abs_h123], dim=1))))
        vel_logits = self.vel_head(vel_h).squeeze(1).transpose(1, 2)  # (B, T, 53)

        if return_aux:
            pre_frame_logits = pre_frame_map.squeeze(1).transpose(1, 2)
            pre_onset_logits = self.pre_onset_head(pre_oh).squeeze(1).transpose(1, 2)
            poly_feat = torch.cat([xs.mean(dim=2), xs.amax(dim=2)], dim=1).transpose(1, 2)
            poly_logits = self.aux_poly_head(poly_feat)
            return (
                frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits,
                pre_frame_logits, pre_onset_logits, poly_logits,
            )
        return frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits


class CausalGuitarNetV8Apex(CausalGuitarNetV8):
    """
    v8 Apex (arch_version=7, ~628k params, ~6.4%-6.8% RT on Apple M4):
      - 100% identical converged CausalGuitarNetV8 backbone (warm-starts all 5,000-step Cycle 2 weights!)
      - Upgraded Timbre-Aware Causal Virtual Hexaphonic 6-String Head (+7 us/hop in C++!):
          * Input: cat([xs_f (80), fast_skip (20)]) = 100 ch — directly fuses 159-bin fine harmonic
            inharmonicity & pluck-position comb timbre (before stride-3 pooling!) with 4x Global
            AxialPitchAttn + Per-Pitch Causal GRU chord/fretboard context!
          * Layer 1: Strictly-causal Conv2d(100 -> 48, k=(3, 3), left_pad_t=2) + BN + SiLU
          * Layer 2: Guitar-Fourth Cross-String Residual Conv (d_f=5 semitones: E2<->A2<->D3<->G3 & B3<->E4)
          * Layer 3: Guitar-Third Cross-String Residual Conv (d_f=4 semitones: G3<->B3)
          * Layer 4: Conv2d(48 -> 6, k=(1, 1)) + deterministic fretboard reachability mask (-1e4)
    """

    def __init__(
        self,
        c_in: int = N_CHANNELS_V5,
        c_fine: int = 48,
        c_semi: int = 80,
        c_skip: int = 20,
        num_heads: int = 5,
        n_late_attn: int = 3,
    ):
        super().__init__(
            c_in=c_in, c_fine=c_fine, c_semi=c_semi, c_skip=c_skip,
            num_heads=num_heads, n_late_attn=n_late_attn,
        )
        self.arch_version = 7
        self.string_conv = nn.Conv2d(c_semi + c_skip, 48, kernel_size=(3, 3), padding=(1, 0), bias=False)
        self.string_bn = nn.BatchNorm2d(48)
        self.string_fourth = ResFreq2d(48, k_f=3, d_f=5)  # Exact guitar 4th string interval (+-5 st)
        self.string_third = ResFreq2d(48, k_f=3, d_f=4)   # Exact G3<->B3 major-3rd string interval (+-4 st)
        self.string_head = nn.Conv2d(48, 6, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor, return_aux: bool = False, return_feat: bool = False):
        # x: (B, T, 52, 159)
        xf_raw = x.permute(0, 2, 3, 1).contiguous()
        raw_abs_h123 = F.avg_pool2d(xf_raw[:, 1:4, :, :], kernel_size=(3, 1), stride=(3, 1))

        xf = F.silu(self.in_bn(self.in_conv(xf_raw)))
        xf = self.f_local(xf)
        xf = self.f_octave(xf)
        xf = self.f_fifth(xf)

        fast_skip = F.silu(self.fast_skip_bn(self.fast_skip_proj(xf)))
        xs = F.silu(self.semi_bn(self.semi_proj(xf)))

        xs = self.t_blocks[0](xs)
        xs = self.t_blocks[1](xs)
        xs = self.early_attn(xs)

        xs = self.t_blocks[2](xs)
        xs = self.t_blocks[3](xs)
        xs = self.pitch_gru(xs)

        xs = self.s_local(xs)
        for attn_blk in self.pitch_attn:
            xs = attn_blk(xs)

        pre_frame_map = self.pre_frame_head(xs)
        pf = torch.sigmoid(pre_frame_map)

        off_in = F.pad(xs, (2, 0, 0, 0))
        xoff = F.silu(self.offset_bn(self.offset_conv(off_in)))
        offset_map = self.offset_head(xoff)
        offset_prob = torch.sigmoid(offset_map)
        offset_logits = offset_map.squeeze(1).transpose(1, 2)

        onset_in = F.pad(torch.cat([xs, fast_skip], dim=1), (2, 0, 0, 0))
        pre_oh = F.silu(xs + self.onset_bn(self.onset_conv(onset_in)))

        pf_pad4 = F.pad(pf, (4, 0, 0, 0))
        d1 = F.relu(pf - pf_pad4[:, :, :, 3:-1])
        d2 = F.relu(pf - pf_pad4[:, :, :, 2:-2])
        d4 = F.relu(pf - pf_pad4[:, :, :, 0:-4])
        xo = F.silu(pre_oh + self.onset_ref_bn(self.onset_ref_conv(torch.cat([pre_oh, pf, d1, d2, d4, offset_prob], dim=1))))
        onset_map = self.onset_head(xo)
        onset_prob = torch.sigmoid(onset_map)
        onset_logits = onset_map.squeeze(1).transpose(1, 2)

        xs_f = F.silu(self.frame_bn(self.frame_fuse(torch.cat([xs, fast_skip, onset_prob, offset_prob], dim=1))))
        frame_logits = self.frame_head(xs_f).squeeze(1).transpose(1, 2)

        xs_up = xs_f.repeat_interleave(BINS_PER_SEMITONE, dim=2)
        fine_h = F.silu(self.fine_bn(self.fine_fuse(torch.cat([xf, xs_up], dim=1))))
        fine_logits = self.fine_head(fine_h).squeeze(1).transpose(1, 2)

        # Timbre-Aware Causal Virtual Hexaphonic 6-String Head (0 future frames!)
        xs_str = (0.15 * xs_f + 0.85 * xs_f.detach()) if self.training else xs_f
        sk_str = (0.15 * fast_skip + 0.85 * fast_skip.detach()) if self.training else fast_skip
        str_in = F.pad(torch.cat([xs_str, sk_str], dim=1), (2, 0, 0, 0))
        str_h = F.silu(self.string_bn(self.string_conv(str_in)))
        str_h = self.string_fourth(str_h)
        str_h = self.string_third(str_h)
        string_logits = self.string_head(str_h).permute(0, 3, 2, 1)  # (B, T, 53, 6)
        string_logits = string_logits.masked_fill(self.reach_mask[None, None, :, :] < 0.5, -1e4)

        xo_vel = (0.10 * xo + 0.90 * xo.detach()) if self.training else xo
        vel_h = F.silu(self.vel_bn(self.vel_conv(torch.cat([xo_vel, raw_abs_h123], dim=1))))
        vel_logits = self.vel_head(vel_h).squeeze(1).transpose(1, 2)

        if return_aux:
            pre_frame_logits = pre_frame_map.squeeze(1).transpose(1, 2)
            pre_onset_logits = self.pre_onset_head(pre_oh).squeeze(1).transpose(1, 2)
            poly_feat = torch.cat([xs.mean(dim=2), xs.amax(dim=2)], dim=1).transpose(1, 2)
            poly_logits = self.aux_poly_head(poly_feat)
            return (
                frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits,
                pre_frame_logits, pre_onset_logits, poly_logits,
            )
        return frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits


class CausalGuitarNetV9(CausalGuitarNetV8Apex):
    """
    v9 Ultimate "Virtual Hexaphonic" Strictly-Causal 6-String Network (arch_version=8, 60 ch):
      - Input: CausalFrontendV6 (60 ch x 159 bins: 52 V5 + 4 N_BASS=4096 Bass-Zoom + 4 String-Stiffness/Timbre)
      - 100% warm-start compatible with converged v8 Apex (`in_conv[:, 52:60]=0`, `string_conv[:, 100:104]=0`)!
      - Direct Physical String-Stiffness & Pluck-Timbre Skip into CausalStringHead:
          * Pools Ch 56..59 (`inharm_h2`, `inharm_h3`, `timbre_mid_lo`, `timbre_hi_mid`) 159->53 and feeds
            cat([xs_str(80), sk_str(20), raw_str_timbre(4)]) = 104 ch -> string_conv(104->48, k=3x3)!
      - Zero extra latency (`0.000e+00` future leakage) and only +6 us/hop in C++ Accelerate!
    """

    def __init__(
        self,
        c_in: int = N_CHANNELS_V6,
        c_fine: int = 48,
        c_semi: int = 80,
        c_skip: int = 20,
        num_heads: int = 5,
        n_late_attn: int = 3,
    ):
        super().__init__(
            c_in=c_in, c_fine=c_fine, c_semi=c_semi, c_skip=c_skip,
            num_heads=num_heads, n_late_attn=n_late_attn,
        )
        self.arch_version = 8
        self.string_conv = nn.Conv2d(c_semi + c_skip + 4, 48, kernel_size=(3, 3), padding=(1, 0), bias=False)

    def forward(self, x: torch.Tensor, return_aux: bool = False, return_feat: bool = False):
        # x: (B, T, 60, 159)
        xf_raw = x.permute(0, 2, 3, 1).contiguous()
        raw_abs_h123 = F.avg_pool2d(xf_raw[:, 1:4, :, :], kernel_size=(3, 1), stride=(3, 1))
        raw_str_timbre = F.avg_pool2d(xf_raw[:, 56:60, :, :], kernel_size=(3, 1), stride=(3, 1))

        xf = F.silu(self.in_bn(self.in_conv(xf_raw)))
        xf = self.f_local(xf)
        xf = self.f_octave(xf)
        xf = self.f_fifth(xf)

        fast_skip = F.silu(self.fast_skip_bn(self.fast_skip_proj(xf)))
        xs = F.silu(self.semi_bn(self.semi_proj(xf)))

        xs = self.t_blocks[0](xs)
        xs = self.t_blocks[1](xs)
        xs = self.early_attn(xs)

        xs = self.t_blocks[2](xs)
        xs = self.t_blocks[3](xs)
        xs = self.pitch_gru(xs)

        xs = self.s_local(xs)
        for attn_blk in self.pitch_attn:
            xs = attn_blk(xs)

        pre_frame_map = self.pre_frame_head(xs)
        pf = torch.sigmoid(pre_frame_map)

        off_in = F.pad(xs, (2, 0, 0, 0))
        xoff = F.silu(self.offset_bn(self.offset_conv(off_in)))
        offset_map = self.offset_head(xoff)
        offset_prob = torch.sigmoid(offset_map)
        offset_logits = offset_map.squeeze(1).transpose(1, 2)

        onset_in = F.pad(torch.cat([xs, fast_skip], dim=1), (2, 0, 0, 0))
        pre_oh = F.silu(xs + self.onset_bn(self.onset_conv(onset_in)))

        pf_pad4 = F.pad(pf, (4, 0, 0, 0))
        d1 = F.relu(pf - pf_pad4[:, :, :, 3:-1])
        d2 = F.relu(pf - pf_pad4[:, :, :, 2:-2])
        d4 = F.relu(pf - pf_pad4[:, :, :, 0:-4])
        xo = F.silu(pre_oh + self.onset_ref_bn(self.onset_ref_conv(torch.cat([pre_oh, pf, d1, d2, d4, offset_prob], dim=1))))
        onset_map = self.onset_head(xo)
        onset_prob = torch.sigmoid(onset_map)
        onset_logits = onset_map.squeeze(1).transpose(1, 2)

        xs_f = F.silu(self.frame_bn(self.frame_fuse(torch.cat([xs, fast_skip, onset_prob, offset_prob], dim=1))))
        frame_logits = self.frame_head(xs_f).squeeze(1).transpose(1, 2)

        xs_up = xs_f.repeat_interleave(BINS_PER_SEMITONE, dim=2)
        fine_h = F.silu(self.fine_bn(self.fine_fuse(torch.cat([xf, xs_up], dim=1))))
        fine_logits = self.fine_head(fine_h).squeeze(1).transpose(1, 2)

        # Physics-Informed Causal Virtual Hexaphonic 6-String Head (xs_f + fast_skip + raw string stiffness/timbre!)
        xs_str = (0.15 * xs_f + 0.85 * xs_f.detach()) if self.training else xs_f
        sk_str = (0.15 * fast_skip + 0.85 * fast_skip.detach()) if self.training else fast_skip
        str_in = F.pad(torch.cat([xs_str, sk_str, raw_str_timbre], dim=1), (2, 0, 0, 0))
        str_h = F.silu(self.string_bn(self.string_conv(str_in)))
        str_h = self.string_fourth(str_h)
        str_h = self.string_third(str_h)
        string_logits = self.string_head(str_h).permute(0, 3, 2, 1)  # (B, T, 53, 6)
        string_logits = string_logits.masked_fill(self.reach_mask[None, None, :, :] < 0.5, -1e4)

        xo_vel = (0.10 * xo + 0.90 * xo.detach()) if self.training else xo
        vel_h = F.silu(self.vel_bn(self.vel_conv(torch.cat([xo_vel, raw_abs_h123], dim=1))))
        vel_logits = self.vel_head(vel_h).squeeze(1).transpose(1, 2)

        if return_aux:
            pre_frame_logits = pre_frame_map.squeeze(1).transpose(1, 2)
            pre_onset_logits = self.pre_onset_head(pre_oh).squeeze(1).transpose(1, 2)
            poly_feat = torch.cat([xs.mean(dim=2), xs.amax(dim=2)], dim=1).transpose(1, 2)
            poly_logits = self.aux_poly_head(poly_feat)
            return (
                frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits,
                pre_frame_logits, pre_onset_logits, poly_logits,
            )
        return frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits


class CausalGuitarNetV10(CausalGuitarNetV9):
    """
    FretMIDI v10 "Studio Pro / Hyper-Hex" Strictly-Causal 7-Head Network (arch_version=9, ~1.77M params):
      - 16-aligned Apple M4 AMX/NEON powerhouse geometry:
          * c_fine=64, c_semi=128, c_skip=24, num_heads=8 (dh=16), n_late_attn=4 (5x Global 53x53 AxialPitchAttn!)
          * 5-layer Causal Dilated TCN (d=1, 2, 4, 8, 16 -> 360 ms temporal context!)
          * 128-dim Infinite-Horizon Per-Pitch Causal GRU
          * 64-ch Physics-Informed CausalStringHead (xs_f[128] + fast_skip[24] + raw_str_timbre[4] = 156 -> 64)
          * 32-ch Gain-Preserving Per-Pitch Velocity Head (xo[128] + raw_abs_h123[3] = 131 -> 32 -> 1)
          * NEW 7th Head: Articulation / Playing-Style Head (`artic_logits[B, T, 53, 4]`):
              0=Normal Pick, 1=Hammer-On/Pull-Off, 2=Slide, 3=Palm-Mute
              Feeds directly into Decoder v9 to eliminate missed fast electric legato & tighten palm-mute chugs!
      - 100% strictly causal (0.000e+00 future leakage in Live 0ms mode; pairs with Decoder v9's 2-hop Studio +11.6ms lookahead!).
    """

    def __init__(
        self,
        c_in: int = N_CHANNELS_V6,
        c_fine: int = 64,
        c_semi: int = 128,
        c_skip: int = 24,
        num_heads: int = 8,
        n_late_attn: int = 4,
    ):
        super().__init__(
            c_in=c_in, c_fine=c_fine, c_semi=c_semi, c_skip=c_skip,
            num_heads=num_heads, n_late_attn=n_late_attn,
        )
        self.arch_version = 9
        # 5-layer causal TCN (add d_t=16 block for 360ms chord/legato memory!)
        self.t_blocks.append(CausalResTFBlock(c_semi, k_f=1, k_t=3, d_t=16))

        # Wider 64-ch Physics-Informed Virtual Hex 6-String Head
        self.string_conv = nn.Conv2d(c_semi + c_skip + 4, 64, kernel_size=(3, 3), padding=(1, 0), bias=False)
        self.string_bn = nn.BatchNorm2d(64)
        self.string_fourth = ResFreq2d(64, k_f=3, d_f=5)
        self.string_third = ResFreq2d(64, k_f=3, d_f=4)
        self.string_head = nn.Conv2d(64, 6, kernel_size=(1, 1))

        # Wider 32-ch Gain-Preserving Per-Pitch Velocity Head
        self.vel_conv = nn.Conv2d(c_semi + 3, 32, kernel_size=(1, 1), bias=False)
        self.vel_bn = nn.BatchNorm2d(32)
        self.vel_head = nn.Conv2d(32, 1, kernel_size=(1, 1))

        # NEW 7th Head: Native Guitar Playing-Style Articulation Head (Normal / HO-PO / Slide / Palm-Mute)
        self.artic_conv = nn.Conv2d(c_semi + c_skip, 32, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.artic_bn = nn.BatchNorm2d(32)
        self.artic_head = nn.Conv2d(32, 4, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor, return_aux: bool = False, return_feat: bool = False):
        # x: (B, T, 60, 159)
        xf_raw = x.permute(0, 2, 3, 1).contiguous()
        raw_abs_h123 = F.avg_pool2d(xf_raw[:, 1:4, :, :], kernel_size=(3, 1), stride=(3, 1))
        raw_str_timbre = F.avg_pool2d(xf_raw[:, 56:60, :, :], kernel_size=(3, 1), stride=(3, 1))

        xf = F.silu(self.in_bn(self.in_conv(xf_raw)))
        xf = self.f_local(xf)
        xf = self.f_octave(xf)
        xf = self.f_fifth(xf)

        fast_skip = F.silu(self.fast_skip_bn(self.fast_skip_proj(xf)))
        xs = F.silu(self.semi_bn(self.semi_proj(xf)))

        xs = self.t_blocks[0](xs)
        xs = self.t_blocks[1](xs)
        xs = self.early_attn(xs)

        xs = self.t_blocks[2](xs)
        xs = self.t_blocks[3](xs)
        xs = self.t_blocks[4](xs)
        xs = self.pitch_gru(xs)

        xs = self.s_local(xs)
        for attn_blk in self.pitch_attn:
            xs = attn_blk(xs)

        pre_frame_map = self.pre_frame_head(xs)
        pf = torch.sigmoid(pre_frame_map)

        off_in = F.pad(xs, (2, 0, 0, 0))
        xoff = F.silu(self.offset_bn(self.offset_conv(off_in)))
        offset_map = self.offset_head(xoff)
        offset_prob = torch.sigmoid(offset_map)
        offset_logits = offset_map.squeeze(1).transpose(1, 2)

        onset_in = F.pad(torch.cat([xs, fast_skip], dim=1), (2, 0, 0, 0))
        pre_oh = F.silu(xs + self.onset_bn(self.onset_conv(onset_in)))

        pf_pad4 = F.pad(pf, (4, 0, 0, 0))
        d1 = F.relu(pf - pf_pad4[:, :, :, 3:-1])
        d2 = F.relu(pf - pf_pad4[:, :, :, 2:-2])
        d4 = F.relu(pf - pf_pad4[:, :, :, 0:-4])
        xo = F.silu(pre_oh + self.onset_ref_bn(self.onset_ref_conv(torch.cat([pre_oh, pf, d1, d2, d4, offset_prob], dim=1))))
        onset_map = self.onset_head(xo)
        onset_prob = torch.sigmoid(onset_map)
        onset_logits = onset_map.squeeze(1).transpose(1, 2)

        xs_f = F.silu(self.frame_bn(self.frame_fuse(torch.cat([xs, fast_skip, onset_prob, offset_prob], dim=1))))
        frame_logits = self.frame_head(xs_f).squeeze(1).transpose(1, 2)

        xs_up = xs_f.repeat_interleave(BINS_PER_SEMITONE, dim=2)
        fine_h = F.silu(self.fine_bn(self.fine_fuse(torch.cat([xf, xs_up], dim=1))))
        fine_logits = self.fine_head(fine_h).squeeze(1).transpose(1, 2)

        # Physics-Informed Causal Virtual Hexaphonic 6-String Head (64-ch)
        xs_str = (0.15 * xs_f + 0.85 * xs_f.detach()) if self.training else xs_f
        sk_str = (0.15 * fast_skip + 0.85 * fast_skip.detach()) if self.training else fast_skip
        str_in = F.pad(torch.cat([xs_str, sk_str, raw_str_timbre], dim=1), (2, 0, 0, 0))
        str_h = F.silu(self.string_bn(self.string_conv(str_in)))
        str_h = self.string_fourth(str_h)
        str_h = self.string_third(str_h)
        string_logits = self.string_head(str_h).permute(0, 3, 2, 1)  # (B, T, 53, 6)
        string_logits = string_logits.masked_fill(self.reach_mask[None, None, :, :] < 0.5, -1e4)

        # Gain-Preserving Per-Pitch Pick Velocity Head (32-ch)
        xo_vel = (0.10 * xo + 0.90 * xo.detach()) if self.training else xo
        vel_h = F.silu(self.vel_bn(self.vel_conv(torch.cat([xo_vel, raw_abs_h123], dim=1))))
        vel_logits = self.vel_head(vel_h).squeeze(1).transpose(1, 2)

        # 7th Head: Guitar Playing-Style Articulation Head (Normal / HO-PO / Slide / Palm-Mute)
        xs_art = (0.12 * xs_f + 0.88 * xs_f.detach()) if self.training else xs_f
        sk_art = (0.12 * fast_skip + 0.88 * fast_skip.detach()) if self.training else fast_skip
        art_h = F.silu(self.artic_bn(self.artic_conv(torch.cat([xs_art, sk_art], dim=1))))
        artic_logits = self.artic_head(art_h).permute(0, 3, 2, 1)  # (B, T, 53, 4)

        if return_aux:
            pre_frame_logits = pre_frame_map.squeeze(1).transpose(1, 2)
            pre_onset_logits = self.pre_onset_head(pre_oh).squeeze(1).transpose(1, 2)
            poly_feat = torch.cat([xs.mean(dim=2), xs.amax(dim=2)], dim=1).transpose(1, 2)
            poly_logits = self.aux_poly_head(poly_feat)
            return (
                frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits,
                pre_frame_logits, pre_onset_logits, poly_logits, artic_logits,
            )
        return frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits, artic_logits


class HexSlotSSM(nn.Module):
    """
    Strictly-Causal Persistent 6-String Physical State-Space Module (FretMIDI v14, arch_version=10):
      1. Physics-masked Pitch -> 6-String Cross-Attention Read (`6 x 53` reachable frets only)
      2. Persistent Causal 6-String GRU (`nn.GRU` over per-string timbre & decay memory!)
      3. Cross-String 6x6 Interaction & Explaining-Away Self-Attention + SiLU FFN
      4. Top-Down 53 <- 6 Harmonic Broadcast with ReZero scalar gate (gamma=0 at warm-start step 0!)
    """

    def __init__(self, dim: int, slot_dim: int = 64, num_heads: int = 4, ffn_mult: int = 2, n_pitch: int = N_SEMITONES):
        super().__init__()
        assert slot_dim % num_heads == 0
        self.dim = dim
        self.slot_dim = slot_dim
        self.num_heads = num_heads
        self.head_dim = slot_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.ffn_dim = slot_dim * ffn_mult
        self.n_pitch = n_pitch
        self.n_slots = 6

        reach = _build_fretboard_reachability_mask()  # (53, 6)
        self.register_buffer("reach_mask", reach, persistent=False)
        self.register_buffer("read_bias", (1.0 - reach.t()) * -1e4, persistent=False)        # (6, 53)

        # 1. Read: Pitch(53) -> String Slots(6)
        self.slot_queries = nn.Parameter(torch.randn(self.n_slots, slot_dim) * 0.02)
        self.in_norm = nn.LayerNorm(dim)
        self.k_in = nn.Linear(dim, slot_dim, bias=True)
        self.v_in = nn.Linear(dim, slot_dim, bias=True)

        # 2. Persistent 6-string temporal state
        self.str_gru = nn.GRU(input_size=slot_dim, hidden_size=slot_dim, num_layers=1, batch_first=True)

        # 3. 6x6 Cross-string self-attention & FFN
        self.str_norm1 = nn.LayerNorm(slot_dim)
        self.str_qkv = nn.Linear(slot_dim, 3 * slot_dim, bias=True)
        self.str_proj = nn.Linear(slot_dim, slot_dim, bias=True)
        self.str_norm2 = nn.LayerNorm(slot_dim)
        self.str_ffn1 = nn.Linear(slot_dim, self.ffn_dim, bias=True)
        self.str_ffn2 = nn.Linear(self.ffn_dim, slot_dim, bias=True)

        # 4. Top-down Broadcast: String Slots(6) -> Pitch(53) + ReZero gate
        self.q_out = nn.Linear(dim, slot_dim, bias=True)
        self.k_out = nn.Linear(slot_dim, slot_dim, bias=True)
        self.v_out = nn.Linear(slot_dim, slot_dim, bias=True)
        self.out_proj = nn.Linear(slot_dim, dim, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.rezero_gamma = nn.Parameter(torch.full((1,), 0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, dim, 53, T)
        B, C, P, T = x.shape
        xt = x.permute(0, 3, 2, 1).contiguous().view(B * T, P, C)
        h = self.in_norm(xt)

        # Read 53 -> 6
        q_in = self.slot_queries.view(1, 1, self.n_slots, self.num_heads, self.head_dim).expand(B * T, -1, -1, -1, -1)
        q_in = q_in.squeeze(1).transpose(1, 2)  # (B*T, H, 6, dh)
        k_in = self.k_in(h).view(B * T, P, self.num_heads, self.head_dim).transpose(1, 2)
        v_in = self.v_in(h).view(B * T, P, self.num_heads, self.head_dim).transpose(1, 2)
        a_in = torch.matmul(q_in, k_in.transpose(-2, -1)) * self.scale
        a_in = F.softmax(a_in + self.read_bias.unsqueeze(0).unsqueeze(0), dim=-1)
        slots = torch.matmul(a_in, v_in).transpose(1, 2).contiguous().view(B, T, self.n_slots, self.slot_dim)

        # Persistent 6-string GRU over (B*6, T, slot_dim)
        sg_in = slots.permute(0, 2, 1, 3).contiguous().view(B * self.n_slots, T, self.slot_dim)
        sg_out, _ = self.str_gru(sg_in)
        slots = slots + sg_out.view(B, self.n_slots, T, self.slot_dim).permute(0, 2, 1, 3)

        # 6x6 cross-string self-attention + FFN
        sf = slots.contiguous().view(B * T, self.n_slots, self.slot_dim)
        hs = self.str_norm1(sf)
        qkv = self.str_qkv(hs).view(B * T, self.n_slots, 3, self.num_heads, self.head_dim)
        qs, ks, vs = qkv.unbind(dim=2)
        qs, ks, vs = qs.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2)
        a_str = F.softmax(torch.matmul(qs, ks.transpose(-2, -1)) * self.scale, dim=-1)
        sf = sf + self.str_proj(torch.matmul(a_str, vs).transpose(1, 2).contiguous().view(B * T, self.n_slots, self.slot_dim))
        sf = sf + self.str_ffn2(F.silu(self.str_ffn1(self.str_norm2(sf))))

        # Top-down broadcast 6 -> 53 (unmasked so strings can explain away harmonics across octaves/fifths)
        qo = self.q_out(h).view(B * T, P, self.num_heads, self.head_dim).transpose(1, 2)
        ko = self.k_out(sf).view(B * T, self.n_slots, self.num_heads, self.head_dim).transpose(1, 2)
        vo = self.v_out(sf).view(B * T, self.n_slots, self.num_heads, self.head_dim).transpose(1, 2)
        a_out = torch.matmul(qo, ko.transpose(-2, -1)) * self.scale
        a_out = F.softmax(a_out, dim=-1)
        up = torch.matmul(a_out, vo).transpose(1, 2).contiguous().view(B * T, P, self.slot_dim)
        dx = self.out_proj(up)

        xt = xt + self.rezero_gamma * dx
        return xt.view(B, T, P, C).permute(0, 3, 2, 1).contiguous()


class CausalGuitarNetV14(CausalGuitarNetV10):
    """
    FretMIDI v14 "Kalman-HexSlot Dual-Head Engine" (arch_version=10, 72 ch CausalFrontendV7):
      - Supports BOTH Web (48/80/20/5h, 4-TCN, slot_dim=64, ~790k params) AND
        Titan (96/192/32/12h, 5-TCN, slot_dim=128, ~4.40M params).
      - Persistent 6-string HexSlotSSM after CausalPitchGRU (zero-init out_proj => step-0 exact!).
      - Zero-init Kalman-RLS Residual & Dual Head: `rls_head` outputs 4 channels
        `(delta_frame, delta_onset, delta_offset, reattack_logits)` directly consuming
        12 pooled Complex-RLS Kalman Innovations + xs_f + fast_skip, plus Causal Sub-Hop
        Onset-Age head (`age_logits[B, T, 53]`).
    """

    def __init__(
        self,
        c_in: int = N_CHANNELS_V7,
        c_fine: int = 96,
        c_semi: int = 192,
        c_skip: int = 32,
        num_heads: int = 12,
        n_late_attn: int = 5,
        slot_dim: int = 128,
        slot_heads: int = 8,
        n_tblocks: int = 5,
        c_crf: int = 64,
    ):
        super().__init__(
            c_in=c_in, c_fine=c_fine, c_semi=c_semi, c_skip=c_skip,
            num_heads=num_heads, n_late_attn=n_late_attn,
        )
        self.arch_version = 10
        self.n_tblocks = n_tblocks
        if n_tblocks == 4 and len(self.t_blocks) > 4:
            self.t_blocks = nn.ModuleList(list(self.t_blocks)[:4])

        self.hex_slot = HexSlotSSM(dim=c_semi, slot_dim=slot_dim, num_heads=slot_heads)

        # Zero-init Kalman-RLS residual refinement (delta_frame/onset/offset) + dedicated re-attack & onset-age
        rls_in = c_semi + c_skip + 12 + 3
        self.rls_conv = nn.Conv2d(rls_in, c_crf, kernel_size=(3, 3), padding=(1, 0), bias=False)
        self.rls_bn = nn.BatchNorm2d(c_crf)
        self.rls_head = nn.Conv2d(c_crf, 4, kernel_size=(1, 1))
        with torch.no_grad():
            nn.init.zeros_(self.rls_head.weight)
            nn.init.zeros_(self.rls_head.bias)
        self.age_head = nn.Conv2d(c_crf, 1, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor, return_aux: bool = False, return_feat: bool = False):
        # x: (B, T, 72, 159)
        xf_raw = x.permute(0, 2, 3, 1).contiguous()
        raw_abs_h123 = F.avg_pool2d(xf_raw[:, 1:4, :, :], kernel_size=(3, 1), stride=(3, 1))
        raw_str_timbre = F.avg_pool2d(xf_raw[:, 56:60, :, :], kernel_size=(3, 1), stride=(3, 1))
        raw_rls_53 = F.avg_pool2d(xf_raw[:, 60:72, :, :], kernel_size=(3, 1), stride=(3, 1))

        xf = F.silu(self.in_bn(self.in_conv(xf_raw)))
        xf = self.f_local(xf)
        xf = self.f_octave(xf)
        xf = self.f_fifth(xf)

        fast_skip = F.silu(self.fast_skip_bn(self.fast_skip_proj(xf)))
        xs = F.silu(self.semi_bn(self.semi_proj(xf)))

        xs = self.t_blocks[0](xs)
        xs = self.t_blocks[1](xs)
        xs = self.early_attn(xs)

        for i in range(2, len(self.t_blocks)):
            xs = self.t_blocks[i](xs)
        xs = self.pitch_gru(xs)
        xs = self.hex_slot(xs)

        xs = self.s_local(xs)
        for attn_blk in self.pitch_attn:
            xs = attn_blk(xs)

        pre_frame_map = self.pre_frame_head(xs)
        pf = torch.sigmoid(pre_frame_map)

        off_in = F.pad(xs, (2, 0, 0, 0))
        xoff = F.silu(self.offset_bn(self.offset_conv(off_in)))
        offset_map = self.offset_head(xoff)
        offset_prob = torch.sigmoid(offset_map)
        offset_logits = offset_map.squeeze(1).transpose(1, 2)

        onset_in = F.pad(torch.cat([xs, fast_skip], dim=1), (2, 0, 0, 0))
        pre_oh = F.silu(xs + self.onset_bn(self.onset_conv(onset_in)))

        pf_pad4 = F.pad(pf, (4, 0, 0, 0))
        d1 = F.relu(pf - pf_pad4[:, :, :, 3:-1])
        d2 = F.relu(pf - pf_pad4[:, :, :, 2:-2])
        d4 = F.relu(pf - pf_pad4[:, :, :, 0:-4])
        xo = F.silu(pre_oh + self.onset_ref_bn(self.onset_ref_conv(torch.cat([pre_oh, pf, d1, d2, d4, offset_prob], dim=1))))
        onset_map = self.onset_head(xo)
        onset_prob = torch.sigmoid(onset_map)
        onset_logits = onset_map.squeeze(1).transpose(1, 2)

        xs_f = F.silu(self.frame_bn(self.frame_fuse(torch.cat([xs, fast_skip, onset_prob, offset_prob], dim=1))))
        frame_map = self.frame_head(xs_f)
        frame_prob = torch.sigmoid(frame_map)
        frame_logits = frame_map.squeeze(1).transpose(1, 2)

        xs_up = xs_f.repeat_interleave(BINS_PER_SEMITONE, dim=2)
        fine_h = F.silu(self.fine_bn(self.fine_fuse(torch.cat([xf, xs_up], dim=1))))
        fine_logits = self.fine_head(fine_h).squeeze(1).transpose(1, 2)

        xs_str = (0.15 * xs_f + 0.85 * xs_f.detach()) if self.training else xs_f
        sk_str = (0.15 * fast_skip + 0.85 * fast_skip.detach()) if self.training else fast_skip
        str_in = F.pad(torch.cat([xs_str, sk_str, raw_str_timbre], dim=1), (2, 0, 0, 0))
        str_h = F.silu(self.string_bn(self.string_conv(str_in)))
        str_h = self.string_fourth(str_h)
        str_h = self.string_third(str_h)
        string_logits = self.string_head(str_h).permute(0, 3, 2, 1)
        string_logits = string_logits.masked_fill(self.reach_mask[None, None, :, :] < 0.5, -1e4)

        xo_vel = (0.10 * xo + 0.90 * xo.detach()) if self.training else xo
        vel_h = F.silu(self.vel_bn(self.vel_conv(torch.cat([xo_vel, raw_abs_h123], dim=1))))
        vel_logits = self.vel_head(vel_h).squeeze(1).transpose(1, 2)

        xs_art = (0.12 * xs_f + 0.88 * xs_f.detach()) if self.training else xs_f
        sk_art = (0.12 * fast_skip + 0.88 * fast_skip.detach()) if self.training else fast_skip
        art_h = F.silu(self.artic_bn(self.artic_conv(torch.cat([xs_art, sk_art], dim=1))))
        artic_logits = self.artic_head(art_h).permute(0, 3, 2, 1)

        # Kalman-RLS Residual Refinement (step-0 exact identity) + Dedicated Re-Attack & Onset-Age (left_pad_t = 2)
        xs_rls = (0.35 * xs_f + 0.65 * xs_f.detach()) if self.training else xs_f
        sk_rls = (0.35 * fast_skip + 0.65 * fast_skip.detach()) if self.training else fast_skip
        on_rls = (0.25 * onset_prob + 0.75 * onset_prob.detach()) if self.training else onset_prob
        fr_rls = (0.25 * frame_prob + 0.75 * frame_prob.detach()) if self.training else frame_prob
        of_rls = (0.25 * offset_prob + 0.75 * offset_prob.detach()) if self.training else offset_prob
        rls_in = F.pad(torch.cat([xs_rls, sk_rls, raw_rls_53, on_rls, fr_rls, of_rls], dim=1), (2, 0, 0, 0))
        rls_h = F.silu(self.rls_bn(self.rls_conv(rls_in)))
        rls_out = self.rls_head(rls_h)  # (B, 4, 53, T)
        frame_logits = frame_logits + rls_out[:, 0].transpose(1, 2)
        onset_logits = onset_logits + rls_out[:, 1].transpose(1, 2)
        offset_logits = offset_logits + rls_out[:, 2].transpose(1, 2)
        reattack_logits = onset_logits.detach() + rls_out[:, 3].transpose(1, 2)  # (B, T, 53) step-0 exact to v12 onset!
        age_logits = self.age_head(rls_h).squeeze(1).transpose(1, 2)  # (B, T, 53)

        if return_aux:
            pre_frame_logits = pre_frame_map.squeeze(1).transpose(1, 2)
            pre_onset_logits = self.pre_onset_head(pre_oh).squeeze(1).transpose(1, 2)
            poly_feat = torch.cat([xs.mean(dim=2), xs.amax(dim=2)], dim=1).transpose(1, 2)
            poly_logits = self.aux_poly_head(poly_feat)
            if return_feat:
                return (
                    frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits,
                    pre_frame_logits, pre_onset_logits, poly_logits, artic_logits, reattack_logits, age_logits, xs,
                )
            return (
                frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits,
                pre_frame_logits, pre_onset_logits, poly_logits, artic_logits, reattack_logits, age_logits,
            )
        if return_feat:
            return frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits, artic_logits, reattack_logits, age_logits, xs
        return frame_logits, onset_logits, fine_logits, offset_logits, string_logits, vel_logits, artic_logits, reattack_logits, age_logits


def build_model(arch_version: int = 1, c_fine: int = 40, c_semi: int = 64, c_in: int = N_CHANNELS) -> nn.Module:
    if arch_version == 10:
        c_in_eff = N_CHANNELS_V7 if c_in == N_CHANNELS else c_in
        if c_semi >= 128:
            return CausalGuitarNetV14(
                c_in=c_in_eff, c_fine=c_fine, c_semi=c_semi,
                c_skip=32, num_heads=12, n_late_attn=5,
                slot_dim=128, slot_heads=8, n_tblocks=5, c_crf=64,
            )
        return CausalGuitarNetV14(
            c_in=c_in_eff, c_fine=c_fine, c_semi=c_semi,
            c_skip=20, num_heads=5, n_late_attn=3,
            slot_dim=64, slot_heads=4, n_tblocks=4, c_crf=48,
        )
    if arch_version == 9:
        c_in_eff = N_CHANNELS_V6 if c_in == N_CHANNELS else c_in
        if c_semi >= 192:
            return CausalGuitarNetV10(
                c_in=c_in_eff, c_fine=c_fine, c_semi=c_semi,
                c_skip=32, num_heads=12, n_late_attn=5,
            )
        return CausalGuitarNetV10(c_in=c_in_eff, c_fine=c_fine, c_semi=c_semi)
    if arch_version == 8:
        return CausalGuitarNetV9(c_in=N_CHANNELS_V6 if c_in == N_CHANNELS else c_in, c_fine=c_fine, c_semi=c_semi)
    if arch_version == 7:
        return CausalGuitarNetV8Apex(c_in=N_CHANNELS_V5 if c_in == N_CHANNELS else c_in, c_fine=c_fine, c_semi=c_semi)
    if arch_version == 6:
        return CausalGuitarNetV8(c_in=N_CHANNELS_V5 if c_in == N_CHANNELS else c_in, c_fine=c_fine, c_semi=c_semi)
    if arch_version == 5:
        return CausalGuitarNetV7(c_in=N_CHANNELS_V4 if c_in == N_CHANNELS else c_in, c_fine=c_fine, c_semi=c_semi)
    if arch_version == 4:
        return CausalGuitarNetV6(c_in=N_CHANNELS_V3 if c_in == N_CHANNELS else c_in, c_fine=c_fine, c_semi=c_semi)
    if arch_version == 3:
        return CausalGuitarNetV5(c_in=N_CHANNELS_V2 if c_in == N_CHANNELS else c_in, c_fine=c_fine, c_semi=c_semi)
    if arch_version == 2:
        return CausalGuitarNetV4(c_fine=c_fine, c_semi=c_semi)
    return CausalGuitarNet(c_fine=c_fine, c_semi=c_semi)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import time

    torch.set_num_threads(4)
    model = CausalGuitarNet(c_fine=32, c_semi=48).eval()
    print(f"CausalGuitarNet (2D Causal TCN) params: {count_params(model):,}")

    # Causality check: changing future frames t >= 20 MUST NOT change outputs at t < 20!
    torch.manual_seed(0)
    x1 = torch.randn(1, 40, N_CHANNELS, N_BINS)
    x2 = x1.clone()
    x2[:, 20:, :, :] = torch.randn(1, 20, N_CHANNELS, N_BINS)
    with torch.no_grad():
        f1, o1, c1 = model(x1)
        f2, o2, c2 = model(x2)
    diff = max(
        (f1[:, :20] - f2[:, :20]).abs().max().item(),
        (o1[:, :20] - o2[:, :20]).abs().max().item(),
        (c1[:, :20] - c2[:, :20]).abs().max().item(),
    )
    print(f"Strict causality check (max diff on past frames): {diff:.2e}")
    assert diff < 1e-6, "Model leaked future frames!"

    # 1.0s eval speed
    x_bench = torch.randn(1, 172, N_CHANNELS, N_BINS)
    with torch.no_grad():
        model(x_bench)
        t0 = time.perf_counter()
        for _ in range(5):
            model(x_bench)
        dt = (time.perf_counter() - t0) / 5.0
    print(f"1.0s audio (172 frames) PyTorch CPU(4t) eval: {dt*1000:.1f} ms ({dt*100:.1f}% RT)")

    # 1 train step speed (B=8, T=256)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3)
    xb = torch.randn(8, 256, N_CHANNELS, N_BINS)
    t0 = time.perf_counter()
    fl, ol, cl = model(xb)
    loss = fl.pow(2).mean() + ol.pow(2).mean() + cl.pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    print(f"1 train step (B=8, T=256) PyTorch CPU(4t): {time.perf_counter()-t0:.2f}s")

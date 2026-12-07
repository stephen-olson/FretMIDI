"""
FretMIDI v15 — Non-Causal Bidirectional "Oracle Teacher" (~20M Params) & A100 Trainer (`ml/teacher_v15.py`).

Why a Non-Causal Oracle Teacher unlocks real-time causal Guitar-to-MIDI at 0 us added latency:
  - Sees the ENTIRE 2.23s (384-frame) guitar phrase symmetrically forward AND backward via:
      1. Symmetric 2D Harmonic Fine Encoder (72-ch CausalFrontendV7 -> 128 -> 256 semitone bins)
      2. 4 Symmetric Non-Causal Dilated ResBlocks (d=1, 2, 4, 8)
      3. 2-Layer Bidirectional Per-Pitch GRU (sees full past & future decay of every note!)
      4. Bidirectional 6-String HexSlotBiSSM (resolves physical strings using attack + full sustain!)
      5. 6 Factorized Axial Pitch-Time Conformer Blocks (53x53 Pitch MHSA + FlashAttention T×T Time MHSA
         + k=15 Symmetric Conformer Depthwise Conv!)
      6. All 9 aligned output heads (`frame, onset, fine, offset, string, vel, artic, reattack, age`)
         + rich non-causal `teacher_feat (B, 256, 53, T)` for Predictive-Coding Feature Hint distillation!
  - Trains on Colab A100 in `bfloat16` with `DataLoader` multiprocessing (fork-shared datasets,
    zero GPU starvation!) and automatic Google Drive checkpointing / resume.
  - Strict zero test leakage: NEVER touches GuitarSet P05, Guitar-TECHS P3, EGDB Test 216..240,
    synthetic_bench, or chord6_bench!
"""
from __future__ import annotations
import argparse
import copy
import gc
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from frontend import (
    CausalFrontendV7, SR, HOP, MIDI_MIN, N_SEMITONES, N_BINS, BINS_PER_SEMITONE, N_CHANNELS_V7,
    causal_auto_level,
)
from model import ResFreq2d, AxialPitchAttnBlock, _build_fretboard_reachability_mask, count_params
from crf_lattice import build_v14_reattack_and_age_targets
from decoder import DecoderConfig, decode_predictions
from evaluator import evaluate_track, summarize_suite
from hex_string_audit import is_track_valid_hex, is_track_valid_velocity
from dataset_guitarset import get_guitarset_splits
from dataset_idmt import IdmtGuitarCache
import train as base_train
import train_v10 as t10
import train_v11 as t11
from aug_v12 import (
    apply_room_mic_aug,
    build_ff_0ms_val_suite,
    sample_fast_fingerstyle_chunk,
    sample_uneven_chord_chunk,
)
from aug_v15 import apply_v15_domain_randomization
from aug_v16_vocal_room import (
    sample_human_vocal_chunk,
    sample_hard_negative_chunk,
    sample_drop_c_and_jazz_chunk,
)
from aug_v17_pro import (
    sample_real_drop_c_chunk,
    sample_octave_dyad_and_slide_chunk,
    sample_staccato_palm_mute_chunk,
    sample_electric_barre_chunk,
)
from aug_v18_realworld import apply_v18_realworld_fx


# ==============================================================================
# Non-Causal Bidirectional Oracle Teacher Architecture (~20M Params, bfloat16 A100)
# ==============================================================================

class NonCausalResTFBlock(nn.Module):
    """Symmetric non-causal dilated residual time-frequency conv block (sees past & future!)."""

    def __init__(self, channels: int, k_f: int = 3, k_t: int = 5, d_t: int = 1, dropout: float = 0.05):
        super().__init__()
        pt = ((k_t - 1) * d_t) // 2
        pf = k_f // 2
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=(k_f, k_t), dilation=(1, d_t), padding=(pf, pt), bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=(1, k_t), dilation=(1, d_t), padding=(0, pt), bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.silu(x + h)


class BiPitchGRU(nn.Module):
    """2-Layer Bidirectional Per-Pitch GRU seeing the full phrase forward & backward."""

    def __init__(self, dim: int, num_layers: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gru = nn.GRU(
            input_size=dim, hidden_size=dim // 2, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=0.08 if num_layers > 1 else 0.0,
        )
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, P, T)
        B, C, P, T = x.shape
        xt = x.permute(0, 2, 3, 1).contiguous().view(B * P, T, C)
        h, _ = self.gru(self.norm(xt))
        xt = xt + self.out_proj(h)
        return xt.view(B, P, T, C).permute(0, 3, 1, 2).contiguous()


class HexSlotBiSSM(nn.Module):
    """Bidirectional 6-String Physical State-Space Module for the Non-Causal Oracle Teacher."""

    def __init__(self, dim: int, slot_dim: int = 192, num_heads: int = 8, n_pitch: int = N_SEMITONES):
        super().__init__()
        self.dim = dim
        self.slot_dim = slot_dim
        self.num_heads = num_heads
        self.head_dim = slot_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.n_slots = 6

        reach = _build_fretboard_reachability_mask()
        self.register_buffer("read_bias", (1.0 - reach.t()) * -1e4, persistent=False)

        self.slot_queries = nn.Parameter(torch.randn(6, slot_dim) * 0.02)
        self.in_norm = nn.LayerNorm(dim)
        self.k_in = nn.Linear(dim, slot_dim)
        self.v_in = nn.Linear(dim, slot_dim)

        self.str_bigru = nn.GRU(
            input_size=slot_dim, hidden_size=slot_dim // 2, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.05,
        )
        self.str_norm1 = nn.LayerNorm(slot_dim)
        self.str_qkv = nn.Linear(slot_dim, 3 * slot_dim)
        self.str_proj = nn.Linear(slot_dim, slot_dim)
        self.str_norm2 = nn.LayerNorm(slot_dim)
        self.str_ffn1 = nn.Linear(slot_dim, slot_dim * 2)
        self.str_ffn2 = nn.Linear(slot_dim * 2, slot_dim)

        self.q_out = nn.Linear(dim, slot_dim)
        self.k_out = nn.Linear(slot_dim, slot_dim)
        self.v_out = nn.Linear(slot_dim, slot_dim)
        self.out_proj = nn.Linear(slot_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, P, T = x.shape
        xt = x.permute(0, 3, 2, 1).contiguous().view(B * T, P, C)
        h = self.in_norm(xt)

        q_in = self.slot_queries.view(1, 6, self.num_heads, self.head_dim).expand(B * T, -1, -1, -1).transpose(1, 2)
        k_in = self.k_in(h).view(B * T, P, self.num_heads, self.head_dim).transpose(1, 2)
        v_in = self.v_in(h).view(B * T, P, self.num_heads, self.head_dim).transpose(1, 2)
        a_in = F.softmax(torch.matmul(q_in, k_in.transpose(-2, -1)) * self.scale + self.read_bias[None, None], dim=-1)
        slots = torch.matmul(a_in, v_in).transpose(1, 2).contiguous().view(B, T, 6, self.slot_dim)

        sg_in = slots.permute(0, 2, 1, 3).contiguous().view(B * 6, T, self.slot_dim)
        sg_out, _ = self.str_bigru(sg_in)
        slots = slots + sg_out.view(B, 6, T, self.slot_dim).permute(0, 2, 1, 3)

        sf = slots.contiguous().view(B * T, 6, self.slot_dim)
        qkv = self.str_qkv(self.str_norm1(sf)).view(B * T, 6, 3, self.num_heads, self.head_dim)
        qs, ks, vs = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        a_str = F.scaled_dot_product_attention(qs, ks, vs)
        sf = sf + self.str_proj(a_str.transpose(1, 2).contiguous().view(B * T, 6, self.slot_dim))
        sf = sf + self.str_ffn2(F.silu(self.str_ffn1(self.str_norm2(sf))))

        qo = self.q_out(h).view(B * T, P, self.num_heads, self.head_dim).transpose(1, 2)
        ko = self.k_out(sf).view(B * T, 6, self.num_heads, self.head_dim).transpose(1, 2)
        vo = self.v_out(sf).view(B * T, 6, self.num_heads, self.head_dim).transpose(1, 2)
        up = F.scaled_dot_product_attention(qo, ko, vo).transpose(1, 2).contiguous().view(B * T, P, self.slot_dim)
        xt = xt + self.out_proj(up)
        return xt.view(B, T, P, C).permute(0, 3, 2, 1).contiguous()


class TimeConformerBlock(nn.Module):
    """Non-causal Time-Axis Conformer block (FlashAttention T×T + Symmetric k=15 Depthwise Conv + FFN)."""

    def __init__(self, dim: int, num_heads: int = 8, conv_k: int = 15, ffn_mult: int = 2, dropout: float = 0.06):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

        self.conv_norm = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.dw = nn.Conv1d(dim, dim, kernel_size=conv_k, padding=conv_k // 2, groups=dim)
        self.cbn = nn.BatchNorm1d(dim)
        self.pw2 = nn.Conv1d(dim, dim, kernel_size=1)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn1 = nn.Linear(dim, dim * ffn_mult)
        self.ffn2 = nn.Linear(dim * ffn_mult, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, P, T)
        B, C, P, T = x.shape
        xt = x.permute(0, 2, 3, 1).contiguous().view(B * P, T, C)

        # 1. Global Bidirectional Time Self-Attention (FlashAttention SDPA on A100!)
        qkv = self.qkv(self.norm1(xt)).view(B * P, T, 3, self.num_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        att = F.scaled_dot_product_attention(q, k, v, dropout_p=0.05 if self.training else 0.0)
        xt = xt + self.drop(self.proj(att.transpose(1, 2).contiguous().view(B * P, T, C)))

        # 2. Symmetric Conformer Depthwise Conv Module (k=15 -> +/- 40 ms crisp local alignment!)
        hc = self.conv_norm(xt).transpose(1, 2)  # (B*P, C, T)
        hc = F.glu(self.pw1(hc), dim=1)
        hc = F.silu(self.cbn(self.dw(hc)))
        hc = self.pw2(hc).transpose(1, 2)
        xt = xt + self.drop(hc)

        # 3. FFN
        xt = xt + self.drop(self.ffn2(F.silu(self.ffn1(self.norm2(xt)))))
        return xt.view(B, P, T, C).permute(0, 3, 1, 2).contiguous()


class OracleGuitarTeacherV15(nn.Module):
    """
    ~20M Non-Causal Bidirectional Pitch-Time Conformer + BiGRU + Bi-HexSlot Teacher.
    Consumes exact 72-ch CausalFrontendV7 features `(B, T, 72, 159)` and predicts all 9
    FretMIDI v14/v15 heads + a 256-dim semitone latent feature map for Hint Distillation.
    """

    def __init__(
        self,
        c_in: int = N_CHANNELS_V7,
        c_fine: int = 128,
        c_semi: int = 256,
        c_skip: int = 48,
        num_heads: int = 8,
        n_conformer_pairs: int = 4,
    ):
        super().__init__()
        self.c_in = c_in
        self.c_fine = c_fine
        self.c_semi = c_semi
        self.c_skip = c_skip

        reach = _build_fretboard_reachability_mask()
        self.register_buffer("reach_mask", reach, persistent=False)

        # Stage 1: Symmetric Non-Causal Harmonic Fine Encoder (159 bins)
        self.in_conv = nn.Conv2d(c_in, c_fine, kernel_size=(5, 3), padding=(2, 1), bias=False)
        self.in_bn = nn.BatchNorm2d(c_fine)
        self.f_local = ResFreq2d(c_fine, k_f=7, d_f=1)
        self.f_octave = ResFreq2d(c_fine, k_f=3, d_f=36)
        self.f_fifth = ResFreq2d(c_fine, k_f=3, d_f=21)

        self.fast_skip_proj = nn.Conv2d(c_fine, c_skip, kernel_size=(3, 3), stride=(3, 1), padding=(0, 1), bias=False)
        self.fast_skip_bn = nn.BatchNorm2d(c_skip)
        self.semi_proj = nn.Conv2d(c_fine, c_semi, kernel_size=(3, 3), stride=(3, 1), padding=(0, 1), bias=False)
        self.semi_bn = nn.BatchNorm2d(c_semi)

        # Stage 2: Non-Causal Symmetric TCN + 2-Layer BiGRU + Bi-HexSlot + Factorized Axial Conformer
        self.t_blocks = nn.ModuleList([
            NonCausalResTFBlock(c_semi, k_f=3, k_t=5, d_t=1),
            NonCausalResTFBlock(c_semi, k_f=1, k_t=5, d_t=2),
            NonCausalResTFBlock(c_semi, k_f=1, k_t=5, d_t=4),
            NonCausalResTFBlock(c_semi, k_f=1, k_t=5, d_t=8),
        ])
        self.early_pitch_attn = AxialPitchAttnBlock(c_semi, num_heads=num_heads, ffn_mult=2)
        self.bi_gru = BiPitchGRU(c_semi, num_layers=2)
        self.hex_bissm = HexSlotBiSSM(c_semi, slot_dim=192, num_heads=8)

        self.axial_blocks = nn.ModuleList()
        for _ in range(n_conformer_pairs):
            self.axial_blocks.append(AxialPitchAttnBlock(c_semi, num_heads=num_heads, ffn_mult=2))
            self.axial_blocks.append(TimeConformerBlock(c_semi, num_heads=num_heads, conv_k=15, ffn_mult=2))
        self.final_pitch_attn = AxialPitchAttnBlock(c_semi, num_heads=num_heads, ffn_mult=2)

        # Stage 3: Bidirectional Coupled 9 Heads (symmetric time kernels k_t=5!)
        self.pre_frame_head = nn.Conv2d(c_semi, 1, kernel_size=1)
        self.offset_conv = nn.Conv2d(c_semi, c_semi, kernel_size=(3, 5), padding=(1, 2), bias=False)
        self.offset_bn = nn.BatchNorm2d(c_semi)
        self.offset_head = nn.Conv2d(c_semi, 1, kernel_size=1)

        self.onset_conv = nn.Conv2d(c_semi + c_skip + 12, c_semi, kernel_size=(3, 5), padding=(1, 2), bias=False)
        self.onset_bn = nn.BatchNorm2d(c_semi)
        self.pre_onset_head = nn.Conv2d(c_semi, 1, kernel_size=1)

        # Non-causal onset refiner sees BOTH past AND future frame rise/fall!
        self.onset_ref_conv = nn.Conv2d(c_semi + 6, c_semi, kernel_size=(3, 5), padding=(1, 2), bias=False)
        self.onset_ref_bn = nn.BatchNorm2d(c_semi)
        self.onset_head = nn.Conv2d(c_semi, 1, kernel_size=1)

        self.frame_fuse = nn.Conv2d(c_semi + c_skip + 2, c_semi, kernel_size=(3, 5), padding=(1, 2), bias=False)
        self.frame_bn = nn.BatchNorm2d(c_semi)
        self.frame_head = nn.Conv2d(c_semi, 1, kernel_size=1)

        self.fine_fuse = nn.Conv2d(c_fine + c_semi, c_fine, kernel_size=(5, 3), padding=(2, 1), bias=False)
        self.fine_bn = nn.BatchNorm2d(c_fine)
        self.fine_head = nn.Conv2d(c_fine, 1, kernel_size=1)

        self.string_conv = nn.Conv2d(c_semi + c_skip + 4, 96, kernel_size=(3, 5), padding=(1, 2), bias=False)
        self.string_bn = nn.BatchNorm2d(96)
        self.string_fourth = ResFreq2d(96, k_f=3, d_f=5)
        self.string_third = ResFreq2d(96, k_f=3, d_f=4)
        self.string_head = nn.Conv2d(96, 6, kernel_size=1)

        self.vel_conv = nn.Conv2d(c_semi + 3, 48, kernel_size=(3, 3), padding=(1, 1), bias=False)
        self.vel_bn = nn.BatchNorm2d(48)
        self.vel_head = nn.Conv2d(48, 1, kernel_size=1)

        self.artic_conv = nn.Conv2d(c_semi + c_skip, 64, kernel_size=(3, 5), padding=(1, 2), bias=False)
        self.artic_bn = nn.BatchNorm2d(64)
        self.artic_head = nn.Conv2d(64, 4, kernel_size=1)

        self.rls_conv = nn.Conv2d(c_semi + c_skip + 12 + 3, 96, kernel_size=(3, 5), padding=(1, 2), bias=False)
        self.rls_bn = nn.BatchNorm2d(96)
        self.reattack_head = nn.Conv2d(96, 1, kernel_size=1)
        self.age_head = nn.Conv2d(96, 1, kernel_size=1)

        self.aux_poly_head = nn.Sequential(
            nn.Linear(c_semi * 2, 128),
            nn.SiLU(),
            nn.Linear(128, 7),
        )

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
        xs = self.early_pitch_attn(xs)
        xs = self.t_blocks[2](xs)
        xs = self.t_blocks[3](xs)
        xs = self.bi_gru(xs)
        xs = self.hex_bissm(xs)

        if self.training and xs.requires_grad:
            from torch.utils.checkpoint import checkpoint as _grad_ckpt
            for blk in self.axial_blocks:
                xs = _grad_ckpt(blk, xs, use_reentrant=False)
        else:
            for blk in self.axial_blocks:
                xs = blk(xs)
        xs = self.final_pitch_attn(xs)  # (B, 256, 53, T) -> rich non-causal hint feature!

        pre_frame_map = self.pre_frame_head(xs)
        pf = torch.sigmoid(pre_frame_map)

        xoff = F.silu(self.offset_bn(self.offset_conv(xs)))
        offset_map = self.offset_head(xoff)
        offset_prob = torch.sigmoid(offset_map)
        offset_logits = offset_map.squeeze(1).transpose(1, 2)

        pre_oh = F.silu(xs + self.onset_bn(self.onset_conv(torch.cat([xs, fast_skip, raw_rls_53], dim=1))))
        pf_pad = F.pad(pf, (2, 2, 0, 0))
        d_prev1 = F.relu(pf - pf_pad[:, :, :, 1:-3])
        d_prev2 = F.relu(pf - pf_pad[:, :, :, 0:-4])
        d_next1 = F.relu(pf_pad[:, :, :, 3:-1] - pf)
        d_next2 = F.relu(pf_pad[:, :, :, 4:] - pf)
        xo = F.silu(pre_oh + self.onset_ref_bn(self.onset_ref_conv(
            torch.cat([pre_oh, pf, d_prev1, d_prev2, d_next1, d_next2, offset_prob], dim=1)
        )))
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

        str_h = F.silu(self.string_bn(self.string_conv(torch.cat([xs_f, fast_skip, raw_str_timbre], dim=1))))
        str_h = self.string_third(self.string_fourth(str_h))
        string_logits = self.string_head(str_h).permute(0, 3, 2, 1)
        string_logits = string_logits.masked_fill(self.reach_mask[None, None, :, :] < 0.5, -1e4)

        vel_h = F.silu(self.vel_bn(self.vel_conv(torch.cat([xo, raw_abs_h123], dim=1))))
        vel_logits = self.vel_head(vel_h).squeeze(1).transpose(1, 2)

        art_h = F.silu(self.artic_bn(self.artic_conv(torch.cat([xs_f, fast_skip], dim=1))))
        artic_logits = self.artic_head(art_h).permute(0, 3, 2, 1)

        rls_h = F.silu(self.rls_bn(self.rls_conv(torch.cat([xs_f, fast_skip, raw_rls_53, onset_prob, frame_prob, offset_prob], dim=1))))
        reattack_logits = onset_logits.detach() + self.reattack_head(rls_h).squeeze(1).transpose(1, 2)
        age_logits = self.age_head(rls_h).squeeze(1).transpose(1, 2)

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


# ==============================================================================
# Shared Multi-Process Dataset Loader & Sampler for A100 (Zero Test Leakage!)
# ==============================================================================

def load_v15_datasets(data_root: Path, need_val: bool = True):
    """Load all 6 strictly zero-leakage training sources + strict validation suites."""
    splits = get_guitarset_splits(data_root / "guitarset")
    gs_train = base_train.GuitarSetCache(splits["train"])
    for it in gs_train.items:
        it["source"] = "guitarset"; it["valid_hex"] = True; it["valid_vel"] = False

    gt_packs = base_train._discover_gt_train_packs(data_root / "guitar_techs", ["AUTO"])
    gt_train = base_train.GuitarTechsCache(data_root / "guitar_techs", gt_packs, min_xcorr_z=3.0)
    for it in gt_train.items:
        it["source"] = "guitartechs"
        it["valid_hex"] = is_track_valid_hex(it["notes"], "guitartechs")
        it["valid_vel"] = is_track_valid_velocity(it["notes"], "guitartechs")

    idmt_train = IdmtGuitarCache(data_root / "idmt_guitar", split="train", electric_only=False, min_notes=0)
    for it in idmt_train.items:
        it["source"] = "idmt"; it["valid_hex"] = is_track_valid_hex(it["notes"], "idmt"); it["valid_vel"] = False

    base_train._assert_zero_test_leakage(gs_train, gt_train, idmt_train)

    egdb_train = t10.EgdbCache(data_root / "egdb", split="train")
    gaps_train = t10.GapsCache(data_root / "gaps")
    try:
        _sys_ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except Exception:
        _sys_ram_gb = 32.0
    if _sys_ram_gb < 18.0 and len(gaps_train.items) > 130:
        import gc as _gc
        gaps_train.items = gaps_train.items[::2]
        _gc.collect()
        print(f"  [low-RAM guard: {_sys_ram_gb:.1f} GB] Subsampled GAPS to {len(gaps_train.items)} tracks to prevent host OOM", flush=True)
    # Build clean DI single-note bank BEFORE injecting real mic'd-amp tracks (saves ~3.5 GB RAM & keeps bank pure DI!)
    chord6_bank = base_train.RealDISingleNoteBank(gt_train=gt_train, idmt_train=idmt_train)
    t10.augment_bank_with_egfxset(chord6_bank, data_root / "egfxset")

    # Inject strictly P1/P2 real mic'd-amp recordings AFTER chord6_bank (stride 2 -> 43 diverse amp tracks, ~0.55 GB RAM!)
    try:
        from dataset_extra_electric import GuitarTechsAmpCache
        gt_amp = GuitarTechsAmpCache(data_root / "guitar_techs", gt_packs, min_xcorr_z=3.0)
        sel_amp = gt_amp.items[::2]
        for it in sel_amp:
            assert not it["name"].lower().startswith("p3_") and not it.get("pack", "").lower().startswith("p3_"), f"LEAKAGE: {it['name']}"
            it["source"] = "guitartechs"
            it["valid_hex"] = is_track_valid_hex(it["notes"], "guitartechs")
            it["valid_vel"] = is_track_valid_velocity(it["notes"], "guitartechs")
        if sel_amp:
            gt_train.items.extend(sel_amp)
            print(f"GuitarTechsAmpCache [train]: +{len(sel_amp)} real mic'd-amp P1/P2 tracks injected (post-bank, low-RAM)!", flush=True)
        del gt_amp
    except Exception as _e:
        print(f"  [info] GuitarTechsAmpCache skipped: {_e}", flush=True)

    gt_probs = base_train._sqrt_note_probs(gt_train.items)
    idmt_probs = base_train._sqrt_note_probs(idmt_train.items)
    mixup_pool = [it for it in gt_train.items if len(it["notes"]) >= 2] + [
        it for it in idmt_train.items if it.get("is_electric", True) and len(it["notes"]) >= 2
    ]
    mixup_probs = base_train._sqrt_note_probs(mixup_pool)

    val_pack = None
    if need_val:
        import gc
        fe = CausalFrontendV7(SR)
        egdb_val = t10.EgdbCache(data_root / "egdb", split="val")
        gs_val_c = base_train.GuitarSetCache(splits["val"])
        for it in gs_val_c.items:
            assert it["name"].startswith("04_") and not it["name"].startswith("05_"), f"LEAKAGE: {it['name']}"
        # Stratified val selection including BOTH _comp and _solo (fixes comp-only [::2] bug!)
        gs_val_comp = [it for it in gs_val_c.items if "_comp" in it["name"]]
        gs_val_solo = [it for it in gs_val_c.items if "_solo" in it["name"]]
        gs_val_sel = gs_val_comp[::2] + gs_val_solo[::2]
        if not gs_val_sel:
            gs_val_sel = gs_val_c.items[::2]
        gs_f = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["audio"])) for it in gs_val_sel]
        del gs_val_c
        eg_f = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["pcm16"].astype(np.float32) / 32768.0)) for it in egdb_val.items]
        del egdb_val
        idmt_val_c = IdmtGuitarCache(data_root / "idmt_guitar", split="val", electric_only=True, min_notes=4)
        id_f = [(it["name"], it["notes"], it["duration"], *t11._extract_leveled(fe, it["audio"])) for it in idmt_val_c.items[::3][:20]]
        del idmt_val_c
        gc.collect()

        rng_v = np.random.default_rng(121212)
        ch4_f = []
        for k in range(10):
            a, n, _ = sample_uneven_chord_chunk(chord6_bank, rng_v, int(4.5 * SR), 4.5)
            if k % 2 == 1:
                a = apply_room_mic_aug(a, rng_v)
            ch4_f.append((f"ch4_mic_{k}", n, 4.5, *t11._extract_leveled(fe, a)))
        ch6_f = []
        for k in range(10):
            a, n, _ = base_train._sample_real_di_6chord(chord6_bank, rng_v, int(4.0 * SR), 4.0, c4_hard=True)
            if k % 2 == 1:
                a = (a * (10.0 ** (-10.0 / 20.0))).astype(np.float32)
            ch6_f.append((f"ch6_{k}", n, 4.0, *t11._extract_leveled(fe, a)))
        ff_raw = build_ff_0ms_val_suite(chord6_bank, n_tracks=12, chunk_sec=4.5, seed=131313)
        ff_f = [(name, notes, dur, *t11._extract_leveled(fe, aud)) for name, notes, dur, aud in ff_raw]

        t_hum = np.arange(10 * SR, dtype=np.float32) / float(SR)
        hum_46 = (0.55 * np.sin(2.0 * np.pi * 60.0 * t_hum)
                  + 0.30 * np.sin(2.0 * np.pi * 120.0 * t_hum)
                  + 0.15 * np.sin(2.0 * np.pi * 180.0 * t_hum)).astype(np.float32)
        hum_46 *= (10.0 ** (-46.0 / 20.0)) / float(np.sqrt(np.mean(hum_46 ** 2)) + 1e-12)
        hum_f = ("hum46", [], 10.0, *t11._extract_leveled(fe, hum_46))
        val_pack = (gs_f, eg_f, id_f, ff_f, ch4_f, ch6_f, hum_f)

    train_pack = {
        "egdb_train": egdb_train, "gaps_train": gaps_train, "gs_train": gs_train,
        "gt_train": gt_train, "idmt_train": idmt_train, "chord6_bank": chord6_bank,
        "gt_probs": gt_probs, "idmt_probs": idmt_probs,
        "mixup_pool": mixup_pool, "mixup_probs": mixup_probs,
    }
    return train_pack, val_pack


MIX_PRESETS: Dict[str, List[float]] = {
    # Order: fast_fingerstyle, gaps, uneven_chord, chord6_real, elec_phrase, poly_mixup, guitartechs, egdb, guitarset, idmt, silence, vocal_phrase, hard_neg, drop_c_jazz, v17_drop_c, v17_oct_slide, v17_staccato, v17_barre
    "balanced":            [0.22, 0.14, 0.11, 0.08, 0.06, 0.05, 0.11, 0.11, 0.08, 0.01, 0.03, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    "electric":            [0.18, 0.08, 0.10, 0.08, 0.11, 0.07, 0.16, 0.14, 0.04, 0.01, 0.03, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    "classical_bluegrass": [0.30, 0.22, 0.09, 0.06, 0.03, 0.03, 0.06, 0.05, 0.12, 0.01, 0.03, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    "fingerstyle":         [0.28, 0.16, 0.11, 0.07, 0.06, 0.04, 0.09, 0.08, 0.07, 0.01, 0.03, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    "chords":              [0.16, 0.12, 0.17, 0.14, 0.06, 0.05, 0.10, 0.10, 0.06, 0.01, 0.03, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    "clean_hex":           [0.18, 0.13, 0.13, 0.11, 0.06, 0.05, 0.12, 0.11, 0.07, 0.01, 0.03, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    "vocal_room_v16":      [0.09, 0.06, 0.06, 0.06, 0.04, 0.03, 0.10, 0.10, 0.08, 0.01, 0.03, 0.18, 0.06, 0.10, 0.00, 0.00, 0.00, 0.00],
    "v17_allround":        [0.04, 0.11, 0.03, 0.02, 0.01, 0.01, 0.16, 0.15, 0.15, 0.01, 0.03, 0.03, 0.02, 0.00, 0.06, 0.05, 0.07, 0.05],
    "v17_electric_comp":   [0.03, 0.07, 0.03, 0.01, 0.01, 0.01, 0.19, 0.16, 0.13, 0.01, 0.03, 0.02, 0.02, 0.00, 0.07, 0.06, 0.09, 0.06],
    "v18_allround":        [0.04, 0.10, 0.04, 0.03, 0.01, 0.02, 0.16, 0.16, 0.14, 0.01, 0.03, 0.02, 0.02, 0.00, 0.06, 0.05, 0.06, 0.05],
    "v18_electric_pro":    [0.03, 0.06, 0.03, 0.03, 0.02, 0.02, 0.19, 0.18, 0.11, 0.02, 0.03, 0.01, 0.02, 0.00, 0.07, 0.06, 0.07, 0.05],
    "v19_allround":        [0.06, 0.10, 0.05, 0.03, 0.02, 0.02, 0.16, 0.14, 0.14, 0.01, 0.03, 0.02, 0.02, 0.00, 0.05, 0.04, 0.10, 0.01],
    "v19_electric_pro":    [0.05, 0.06, 0.05, 0.03, 0.03, 0.02, 0.20, 0.15, 0.10, 0.01, 0.03, 0.01, 0.02, 0.00, 0.06, 0.05, 0.11, 0.02],
}


class FretMidiV15IterableDataset(IterableDataset):
    """Fork-safe multi-process on-the-fly 72-ch feature + heavy electric & vocal realism generator."""

    def __init__(
        self,
        train_pack: Dict,
        chunk_frames: int = 384,
        seed: int = 2026150,
        mix_preset: str = "balanced",
        aug_strength: float = 1.0,
    ):
        super().__init__()
        self.tp = train_pack
        self.chunk_frames = chunk_frames
        self.seed = seed
        self.mix_preset = mix_preset
        self.probs = MIX_PRESETS.get(mix_preset, MIX_PRESETS["balanced"])
        self.aug_strength = float(aug_strength)
        self.sources = [
            "fast_fingerstyle", "gaps", "uneven_chord", "chord6_real", "elec_phrase",
            "poly_mixup", "guitartechs", "egdb", "guitarset", "idmt", "silence",
            "vocal_phrase", "hard_neg", "drop_c_jazz",
            "v17_drop_c", "v17_oct_slide", "v17_staccato", "v17_barre",
        ]
        # Upweight GuitarSet _comp tracks 1.8x in v17 presets (directly closes COMP recall gap!)
        gs_items = train_pack["gs_train"].items
        if gs_items:
            w_gs = np.array([1.8 if "_comp" in it.get("name", "") else 1.0 for it in gs_items], dtype=np.float64)
            self.gs_comp_probs = w_gs / w_gs.sum()
        else:
            self.gs_comp_probs = None

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        fe = CausalFrontendV7(SR)
        rng = np.random.default_rng(self.seed + 10007 * (wid + 1))
        chunk_samples = self.chunk_frames * HOP
        chunk_sec = chunk_samples / float(SR)
        tp = self.tp

        while True:
            pick = str(rng.choice(self.sources, p=self.probs))
            contours = None
            is_electric = True

            if pick == "silence":
                t_arr = np.arange(chunk_samples, dtype=np.float32) / float(SR)
                audio = np.zeros(chunk_samples, dtype=np.float32)
                if rng.random() < 0.85:
                    audio += rng.standard_normal(chunk_samples).astype(np.float32) * (10.0 ** (float(rng.uniform(-68.0, -38.0)) / 20.0))
                if rng.random() < 0.85:
                    h_amp = 10.0 ** (float(rng.uniform(-68.0, -35.0)) / 20.0)
                    f0_h = 50.0 if rng.random() < 0.3 else 60.0
                    phi = float(rng.uniform(0.0, 2.0 * math.pi))
                    audio += h_amp * (
                        np.sin(2.0 * math.pi * f0_h * t_arr + phi)
                        + 0.50 * np.sin(4.0 * math.pi * f0_h * t_arr + 2.0 * phi)
                        + 0.25 * np.sin(6.0 * math.pi * f0_h * t_arr + 3.0 * phi)
                    ).astype(np.float32)
                audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
                notes, contours = [], []
            elif pick == "vocal_phrase":
                is_electric = False
                audio, notes, contours = sample_human_vocal_chunk(rng, chunk_samples, chunk_sec)
            elif pick == "hard_neg":
                is_electric = False
                audio, notes, contours = sample_hard_negative_chunk(rng, chunk_samples, chunk_sec)
            elif pick == "drop_c_jazz":
                is_electric = True
                audio, notes, contours = sample_drop_c_and_jazz_chunk(tp["chord6_bank"], rng, chunk_samples, chunk_sec)
            elif pick == "v17_drop_c":
                is_electric = True
                audio, notes, contours = sample_real_drop_c_chunk(tp["chord6_bank"], rng, chunk_samples, chunk_sec)
            elif pick == "v17_oct_slide":
                is_electric = True
                audio, notes, contours = sample_octave_dyad_and_slide_chunk(tp["chord6_bank"], rng, chunk_samples, chunk_sec)
            elif pick == "v17_staccato":
                is_electric = True
                audio, notes, contours = sample_staccato_palm_mute_chunk(tp["chord6_bank"], rng, chunk_samples, chunk_sec)
            elif pick == "v17_barre":
                is_electric = bool(rng.random() < 0.72)
                audio, notes, contours = sample_electric_barre_chunk(tp["chord6_bank"], rng, chunk_samples, chunk_sec)
            elif pick == "fast_fingerstyle":
                # 65% acoustic nylon/steel classical & bluegrass mic/piezo, 35% electric DI/amp
                is_electric = bool(rng.random() < 0.35)
                audio, notes, contours = sample_fast_fingerstyle_chunk(tp["chord6_bank"], rng, chunk_samples, chunk_sec)
            elif pick == "uneven_chord":
                audio, notes, contours = sample_uneven_chord_chunk(tp["chord6_bank"], rng, chunk_samples, chunk_sec)
            elif pick == "chord6_real":
                audio, notes, contours = base_train._sample_real_di_6chord(tp["chord6_bank"], rng, chunk_samples, chunk_sec, c4_hard=True)
            elif pick == "elec_phrase":
                if rng.random() < 0.55:
                    audio, notes, contours = base_train._sample_real_di_electric_phrase(tp["chord6_bank"], rng, chunk_samples, chunk_sec)
                else:
                    audio, notes = t10.synthesize_fast_electric_phrase(tp["chord6_bank"], rng, chunk_samples, chunk_sec)
            elif pick == "poly_mixup" and tp["mixup_pool"]:
                audio, notes, contours = base_train._sample_poly_electric_mixup(
                    tp["mixup_pool"], tp["mixup_probs"], rng, chunk_samples, chunk_sec, pitch_shift_aug=True,
                )
            elif pick == "egdb" and tp["egdb_train"].items:
                it = tp["egdb_train"].items[int(rng.integers(0, len(tp["egdb_train"].items)))]
                audio, notes = t10.sample_compact_real_chunk(it, rng, chunk_samples, chunk_sec, is_electric_di=True, pitch_shift_aug=True)
            elif pick == "guitartechs" and tp["gt_train"].items:
                idx = int(rng.choice(len(tp["gt_train"].items), p=tp["gt_probs"]))
                it = tp["gt_train"].items[idx]
                audio, notes, contours = base_train._crop_real_item(
                    it, rng, chunk_samples, chunk_sec, pitch_shift_aug=True, is_electric_di=True,
                    apply_aug=True, v6_physics=True, v8_apex=True,
                )
            elif pick == "guitarset" and tp["gs_train"].items:
                is_electric = False
                if (self.mix_preset.startswith("v17_") or self.mix_preset.startswith("v18_")) and self.gs_comp_probs is not None:
                    gs_i = int(rng.choice(len(tp["gs_train"].items), p=self.gs_comp_probs))
                else:
                    gs_i = int(rng.integers(0, len(tp["gs_train"].items)))
                it = tp["gs_train"].items[gs_i]
                audio, notes, contours = base_train._crop_real_item(
                    it, rng, chunk_samples, chunk_sec, pitch_shift_aug=True, is_electric_di=False,
                    apply_aug=True, v6_physics=True, v8_apex=True,
                )
            elif pick == "gaps" and tp["gaps_train"].items:
                is_electric = False
                it = tp["gaps_train"].items[int(rng.integers(0, len(tp["gaps_train"].items)))]
                audio, notes = t10.sample_compact_real_chunk(it, rng, chunk_samples, chunk_sec, is_electric_di=False, pitch_shift_aug=True)
            else:
                idx = int(rng.choice(len(tp["idmt_train"].items), p=tp["idmt_probs"]))
                it = tp["idmt_train"].items[idx]
                is_electric = bool(it.get("is_electric", True))
                audio, notes, contours = base_train._crop_real_item(
                    it, rng, chunk_samples, chunk_sec, pitch_shift_aug=True,
                    is_electric_di=is_electric, apply_aug=True, v6_physics=True, v8_apex=True,
                )

            if pick not in ("silence", "hard_neg", "vocal_phrase"):
                preserve_low_end = any(int(n["midi"]) <= 39 for n in notes)
                # Calibrate physical velocity targets BEFORE random gain:
                # - EGDB has score-constant Guitar Pro velocities (~0.75, r=+0.16 with audio); derive physical pluck energy!
                # - Guitar-TECHS P2 has compressed Fishman velocities (med ~0.38 vs 0.72); apply gentle power calibration!
                if pick == "egdb" and notes:
                    n_e = []
                    for n in notes:
                        s0 = max(0, min(len(audio) - 256, int(float(n["onset"]) * SR)))
                        seg = audio[s0 : min(len(audio), s0 + 768)]
                        rms_n = float(np.sqrt(np.mean(seg * seg) + 1e-12)) if len(seg) > 0 else 1e-5
                        n_e.append(20.0 * math.log10(rms_n + 1e-9))
                    p90_db = float(np.percentile(n_e, 90))
                    top_db = max(-22.0, p90_db + 3.0)
                    for n, db_v in zip(notes, n_e):
                        phys_v = float(np.clip(0.20 + 0.76 * ((db_v - (top_db - 28.0)) / 28.0), 0.10, 0.98))
                        tab_v = float(n.get("canonical_vel") or 0.72)
                        n["canonical_vel"] = float(0.80 * phys_v + 0.20 * tab_v)
                elif pick == "guitartechs" and notes:
                    for n in notes:
                        cv = n.get("canonical_vel")
                        if cv is not None and 0.02 < float(cv) < 0.99:
                            n["canonical_vel"] = float(np.clip(float(cv) ** 0.65, 0.08, 0.98))

                audio = apply_v15_domain_randomization(
                    audio, rng, is_electric=is_electric, strength=self.aug_strength,
                    preserve_low_end=preserve_low_end,
                )
                if self.mix_preset.startswith(("v18_", "v19_")):
                    audio = apply_v18_realworld_fx(
                        audio, rng, is_electric=is_electric, preserve_low_end=preserve_low_end,
                        strength=self.aug_strength * 0.45,
                    )
                if rng.random() < 0.78:
                    gain_db = float(rng.uniform(-16.0, 6.0))
                    audio = np.clip(audio * (10.0 ** (gain_db / 20.0)), -0.99, 0.99).astype(np.float32)
                    # Couple random gain monotonically so SmoothL1 velocity head never sees contradictory gain vs label!
                    for n in notes:
                        cv = n.get("canonical_vel")
                        if cv is not None and float(cv) > 0.0:
                            n["canonical_vel"] = float(np.clip(float(cv) + 0.016 * gain_db, 0.06, 0.99))
            elif pick == "vocal_phrase":
                if rng.random() < 0.70:
                    gain_db = float(rng.uniform(-14.0, 5.0))
                    audio = np.clip(audio * (10.0 ** (gain_db / 20.0)), -0.99, 0.99).astype(np.float32)

            leveled, raw_rms = causal_auto_level(audio)
            feats, _ = fe.extract(leveled)
            T = feats.shape[0]
            raw_rms = np.pad(raw_rms, (0, T - len(raw_rms))) if len(raw_rms) < T else raw_rms[:T]

            ft, ot, ct, offt, strt, velt, vm = base_train.build_frame_targets_v8(
                T, notes, contours=contours, sr=SR, hop=HOP,
            )
            artt = t10.build_artic_target(notes, T)
            reatt_t, reatt_m, age_t, age_m = build_v14_reattack_and_age_targets(T, notes, sr=SR, hop=HOP)

            yield (
                torch.from_numpy(feats),
                torch.from_numpy(raw_rms),
                torch.from_numpy(ft),
                torch.from_numpy(ot),
                torch.from_numpy(ct),
                torch.tensor(1.0 if contours is not None else 0.0, dtype=torch.float32),
                torch.from_numpy(offt),
                torch.from_numpy(strt),
                torch.from_numpy(velt),
                torch.from_numpy(vm),
                torch.from_numpy(artt),
                torch.from_numpy(reatt_t),
                torch.from_numpy(reatt_m),
                torch.from_numpy(age_t),
                torch.from_numpy(age_m),
            )


class _ThreadedPrefetchLoader:
    """Zero-RAM-duplication threaded batch prefetcher (replaces fork workers on low-RAM Colab VMs!)."""

    def __init__(self, ds: FretMidiV15IterableDataset, batch_size: int, n_threads: int = 2, pin_memory: bool = True):
        self.ds = ds
        self.batch_size = batch_size
        self.n_threads = max(1, n_threads)
        self.pin_memory = pin_memory

    def __iter__(self):
        import queue
        import threading

        q: queue.Queue = queue.Queue(maxsize=3)
        stop = threading.Event()

        def _worker(tid: int):
            sub_ds = FretMidiV15IterableDataset(
                self.ds.tp,
                chunk_frames=self.ds.chunk_frames,
                seed=self.ds.seed + 7919 * (tid + 1),
                mix_preset=self.ds.mix_preset,
                aug_strength=self.ds.aug_strength,
            )
            it = iter(sub_ds)
            while not stop.is_set():
                items = [next(it) for _ in range(self.batch_size)]
                batch = [torch.stack([it_k[j] for it_k in items], dim=0) for j in range(len(items[0]))]
                if self.pin_memory and torch.cuda.is_available():
                    batch = [t.pin_memory() for t in batch]
                while not stop.is_set():
                    try:
                        q.put(batch, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(self.n_threads)]
        for th in threads:
            th.start()
        try:
            while True:
                yield q.get()
        finally:
            stop.set()


def make_v15_dataloader(
    train_pack: Dict,
    batch_size: int,
    chunk_frames: int,
    seed: int,
    mix_preset: str = "balanced",
    aug_strength: float = 1.0,
    num_workers: int = 8,
    pin_memory: bool = True,
):
    ds = FretMidiV15IterableDataset(
        train_pack, chunk_frames=chunk_frames, seed=seed, mix_preset=mix_preset, aug_strength=aug_strength,
    )
    if num_workers == 0 and os.environ.get("FELT_THREAD_PREFETCH", "1") == "1":
        n_th = min(3, max(2, os.cpu_count() or 2))
        return _ThreadedPrefetchLoader(ds, batch_size=batch_size, n_threads=n_th, pin_memory=pin_memory)
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        kw["prefetch_factor"] = 3
        kw["persistent_workers"] = True
    return DataLoader(ds, **kw)


@torch.no_grad()
def forward_noncausal_teacher(
    model: nn.Module, feats: np.ndarray, device: torch.device, win: int = 512, hop_w: int = 256,
):
    """Overlap-add symmetric center-crop inference for arbitrary-length tracks with the non-causal teacher."""
    T = int(feats.shape[0])
    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if T <= win:
        xb = torch.from_numpy(feats).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            o = model(xb)
        return [t[0].float().cpu() for t in o]

    margin = (win - hop_w) // 2
    fp = np.pad(feats, ((margin, margin + hop_w), (0, 0), (0, 0)))
    n_chunks = max(1, (T + hop_w - 1) // hop_w)
    outs = None
    for i in range(0, n_chunks, 4):
        batch = np.stack([fp[j * hop_w : j * hop_w + win] for j in range(i, min(n_chunks, i + 4))], axis=0)
        xb = torch.from_numpy(batch).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            o = model(xb)
        trimmed = [t[:, margin : margin + hop_w].float().cpu() for t in o]
        if outs is None:
            outs = [[c] for c in trimmed]
        else:
            for k, c in enumerate(trimmed):
                outs[k].append(c)
    return [torch.cat(lst, dim=0).reshape(-1, *lst[0].shape[2:])[:T] for lst in outs]


@torch.no_grad()
def eval_model_on_val_pack(
    model: nn.Module,
    device: torch.device,
    val_pack,
    noncausal: bool = False,
    eval_bs: int = 4,
):
    """Evaluate causal OR non-causal model on the exact 6+1 strict zero-leakage validation suites."""
    from train_v14 import _forward_accurate_v14
    model.eval()
    gs_f, eg_f, id_f, ff_f, ch4_f, ch6_f, hum_f = val_pack
    cfg = DecoderConfig(
        mode="poly", max_voices=6,
        onset_thresh=0.22, frame_on_thresh=0.69, frame_off_thresh=0.50,
        off_hold_frames=1, reopen_cooldown_frames=5, chord_strum_frame_drop=0.04,
        chord_change_reattack_drop=0.0, reattack_min_age_frames=7,
        reattack_prob_thresh=0.38, reattack_prob_cross_boost=0.06, age_scale=0.95,
    )

    def _run_one(name, notes, dur, feats, rms):
        if noncausal:
            out = forward_noncausal_teacher(model, feats, device)
        else:
            out = _forward_accurate_v14(model, feats, device, batch_size=eval_bs)
        fl, ol, cl, offl, strl, vell, artl, reatl, agel = out
        pr, _ = decode_predictions(
            torch.sigmoid(fl).numpy(), torch.sigmoid(ol).numpy(), torch.sigmoid(cl).numpy(), rms,
            cfg=cfg, offset_prob=torch.sigmoid(offl).numpy(),
            string_prob=torch.softmax(strl, dim=-1).numpy(),
            vel_prob=torch.sigmoid(vell).numpy(),
            artic_prob=torch.softmax(artl, dim=-1).numpy(),
            reattack_prob=torch.sigmoid(reatl).numpy(),
            age_prob=torch.sigmoid(agel).numpy(),
        )
        return evaluate_track(name, notes, pr, dur)

    def _run_ds(ds):
        return summarize_suite([_run_one(n, nt, d, f, r) for n, nt, d, f, r in ds])

    v_gs, v_eg, v_id, v_ff, v_c4, v_c6 = (_run_ds(d) for d in (gs_f, eg_f, id_f, ff_f, ch4_f, ch6_f))
    _, _, _, h_feats, h_rms = hum_f
    h_out = forward_noncausal_teacher(model, h_feats, device) if noncausal else _forward_accurate_v14(model, h_feats, device, batch_size=eval_bs)
    h_pr, _ = decode_predictions(
        torch.sigmoid(h_out[0]).numpy(), torch.sigmoid(h_out[1]).numpy(), torch.sigmoid(h_out[2]).numpy(), h_rms,
        cfg=cfg, offset_prob=torch.sigmoid(h_out[3]).numpy(),
        string_prob=torch.softmax(h_out[4], dim=-1).numpy(),
        vel_prob=torch.sigmoid(h_out[5]).numpy(),
        artic_prob=torch.softmax(h_out[6], dim=-1).numpy(),
        reattack_prob=torch.sigmoid(h_out[7]).numpy(),
        age_prob=torch.sigmoid(h_out[8]).numpy(),
    )
    hum_fp = len(h_pr)
    comb = (
        0.20 * v_gs["micro_onset_f1"]
        + 0.20 * v_eg["micro_onset_f1"]
        + 0.14 * v_id["micro_onset_f1"]
        + 0.22 * v_ff["micro_onset_f1"]
        + 0.12 * v_c4["micro_onset_f1"]
        + 0.12 * v_c6["micro_onset_f1"]
        - 0.10 * float(hum_fp)
    )
    return {
        "comb": comb, "hum": hum_fp,
        "GS04": v_gs["micro_onset_f1"], "EGDB": v_eg["micro_onset_f1"],
        "IDMT": v_id["micro_onset_f1"], "FF0ms": v_ff["micro_onset_f1"],
        "CH4": v_c4["micro_onset_f1"], "CH6": v_c6["micro_onset_f1"],
        "GS04_lat": v_gs["median_latency_ms"], "FF0ms_lat": v_ff["median_latency_ms"],
        "GS04_oct": v_gs["octave_error_rate"], "EGDB_oct": v_eg["octave_error_rate"],
    }


def compute_v14_hard_losses(
    outs, batch, device, bass_mask, low_e_mask, ambig_pitch_w, str_cls_w, art_cls_w,
    v17_mode: bool = False,
    v18_mode: bool = False,
    causal_student: bool = False,
):
    """Exact calibrated v14/v15/v17/v18 9-head hard GT loss + harmonic negative masks (reused by Teacher & Student!)."""
    fl, ol, cl, offl, strl, vell, pre_fl, pre_ol, polyl, artl, reatl, agel = outs[:12]
    _, _, ftb, otb, ctb, cmb, offb, strb, velb, vmb, artb, retb, retmb, agetb, agemb = batch
    is_v17_plus = v17_mode or v18_mode

    o_t_near = F.max_pool1d(otb.transpose(1, 2), kernel_size=3, stride=1, padding=1).transpose(1, 2)
    sustain_non_onset = ((ftb > 0.5) & (o_t_near < 0.05)).float()
    if is_v17_plus:
        # Exempt df=5..7 (+29..46ms) strictly on low bass s<6 (Drop C..F2) where N_BASS=4096 settles!
        k_bass = 8 if v18_mode else 7
        o_bass_near = F.max_pool1d(F.pad(otb[:, :, :6].transpose(1, 2), (k_bass - 1, 0)), kernel_size=k_bass, stride=1).transpose(1, 2)
        sustain_non_onset = sustain_non_onset.clone()
        sustain_non_onset[:, :, :6] = ((ftb[:, :, :6] > 0.5) & (o_bass_near < 0.05)).float()
    any_onset_t = (otb.amax(dim=-1, keepdim=True) > 0.35)
    cross_str_neg = ((sustain_non_onset > 0.5) & any_onset_t).float()

    f_pad_left = F.pad(ftb.transpose(1, 2), (8, 0))
    recently_active = F.max_pool1d(f_pad_left, kernel_size=9, stride=1).transpose(1, 2)
    post_offset_tail_f = ((recently_active > 0.5) & (ftb < 0.5) & (o_t_near < 0.05)).float()

    n_active_t = ftb.sum(dim=-1, keepdim=True)
    o_att2 = F.max_pool1d(F.pad(otb.transpose(1, 2), (1, 0)), kernel_size=2, stride=1).transpose(1, 2)
    o_att6 = F.max_pool1d(F.pad(otb.transpose(1, 2), (5, 0)), kernel_size=6, stride=1).transpose(1, 2)
    is_att2 = ((o_att2 > 0.25) & (ftb > 0.5)).float()
    is_att6 = ((o_att6 > 0.25) & (ftb > 0.5)).float()
    is_chord = (n_active_t >= 2.5).float()

    poly_extra_f = 0.22 * (n_active_t - 1.0).clamp(0.0, 5.0)
    poly_extra_o = 0.20 * (n_active_t - 1.0).clamp(0.0, 5.0)
    attack_frame_extra = (1.55 + 0.85 * is_chord) * is_att2 + (0.85 + 0.55 * is_chord) * is_att6
    bass_attack_extra = (0.70 * bass_mask + 0.45 * low_e_mask) * (o_t_near > 0.20).float()

    f_prev = F.pad(ftb.transpose(1, 2), (10, 0))[:, :, :-2]
    prev_active_2_10 = F.max_pool1d(f_prev, kernel_size=9, stride=1).transpose(1, 2)
    reattack_pos_extra = 0.65 * ((otb > 0.35) & (prev_active_2_10 > 0.5)).float()

    pos_extra_f = (poly_extra_f + attack_frame_extra + bass_attack_extra).clamp(max=2.80)
    pos_extra_o = (poly_extra_o + bass_attack_extra + reattack_pos_extra + 1.20 * is_att2 * is_chord).clamp(max=2.10)

    oct_pair_dil = None
    if is_v17_plus:
        # 1. Short-note / staccato (< 110ms = <=19 frames) frame recall boost (31.8% P3_music FN bucket!)
        local_dur = F.avg_pool1d(ftb.transpose(1, 2), kernel_size=21, stride=1, padding=10).transpose(1, 2) * 21.0
        is_short_note = ((ftb > 0.5) & (local_dur <= 18.5)).float()
        # 2. True simultaneous octave-dyad boost (dilated +/-1 hop in v18 so staggered +12 attacks aren't crushed!)
        oct_pair = torch.zeros_like(ftb)
        both_oct = ((ftb[:, :, :-12] > 0.5) & (ftb[:, :, 12:] > 0.5)).float()
        if v18_mode:
            both_oct_d = F.max_pool1d(both_oct.transpose(1, 2), kernel_size=3, stride=1, padding=1).transpose(1, 2)
            oct_pair[:, :, :-12] = torch.maximum(oct_pair[:, :, :-12], both_oct_d)
            oct_pair[:, :, 12:] = torch.maximum(oct_pair[:, :, 12:], both_oct_d)
            oct_pair_dil = oct_pair
        else:
            oct_pair[:, :, :-12] = torch.maximum(oct_pair[:, :, :-12], both_oct)
            oct_pair[:, :, 12:] = torch.maximum(oct_pair[:, :, 12:], both_oct)
        # 3. Drop C / low-bass (MIDI 36..39) extra boost
        dropc_m = torch.zeros_like(bass_mask)
        dropc_m[:, :, :4] = 1.0
        if v18_mode and causal_student:
            # Causal 0ms students keep v15-calibrated caps so precision never collapses while still boosting short notes, genuine octaves & Drop C!
            pos_extra_f = (pos_extra_f + 0.50 * is_short_note + 0.55 * oct_pair + 0.65 * dropc_m * (ftb > 0.5).float()).clamp(max=3.10)
            pos_extra_o = (pos_extra_o + 0.35 * is_short_note + 0.45 * oct_pair + 0.60 * dropc_m * (o_t_near > 0.15).float()).clamp(max=2.35)
        else:
            pos_extra_f = (pos_extra_f + 1.15 * is_short_note + (1.05 if v18_mode else 0.85) * oct_pair + 0.90 * dropc_m * (ftb > 0.5).float()).clamp(max=3.80 if v18_mode else 3.60)
            pos_extra_o = (pos_extra_o + 0.65 * is_short_note + (0.75 if v18_mode else 0.60) * oct_pair + 0.85 * dropc_m * (o_t_near > 0.15).float()).clamp(max=2.90 if v18_mode else 2.80)

    up_oct_f, sub_oct_f, adj_neg_f, fif_neg_f = base_train.build_split_harmonic_negative_masks(ftb)
    up_oct_o, sub_oct_o, adj_neg_o, fif_neg_o = base_train.build_split_harmonic_negative_masks(torch.maximum(ftb, otb))
    if v18_mode and oct_pair_dil is not None:
        # Exempt +/-1-hop staggered genuine octave dyads from upper-octave harmonic suppression!
        no_oct_exempt = (1.0 - oct_pair_dil).clamp(0.0, 1.0)
        up_oct_f = up_oct_f * no_oct_exempt
        up_oct_o = up_oct_o * no_oct_exempt

    with torch.no_grad():
        pf_det = torch.sigmoid(fl.detach().float())
        po_det = torch.sigmoid(ol.detach().float())
        neg_f_scores = pf_det * (ftb < 0.5).float()
        neg_o_scores = po_det * (o_t_near < 0.05).float()
        thr_f = torch.topk(neg_f_scores.reshape(-1), max(1, int(0.010 * neg_f_scores.numel()))).values[-1].clamp(min=0.20)
        thr_o = torch.topk(neg_o_scores.reshape(-1), max(1, int(0.008 * neg_o_scores.numel()))).values[-1].clamp(min=0.18)
        ohem_f = ((neg_f_scores >= thr_f) & (ftb < 0.5)).float()
        ohem_o = ((neg_o_scores >= thr_o) & (o_t_near < 0.05)).float()

    oct_w_f = 4.3 if (v18_mode and not causal_student) else 5.4
    oct_w_o = 4.0 if (v18_mode and not causal_student) else 4.8
    extra_neg_f = oct_w_f * up_oct_f + oct_w_f * sub_oct_f + 2.9 * adj_neg_f + 1.15 * fif_neg_f + 0.88 * post_offset_tail_f + (1.55 if v18_mode else 1.45) * ohem_f
    extra_neg_o = oct_w_o * up_oct_o + oct_w_o * sub_oct_o + 2.5 * adj_neg_o + 1.05 * fif_neg_o + 2.0 * sustain_non_onset + 3.2 * cross_str_neg + (1.60 if v18_mode else 1.50) * ohem_o

    fl32, ol32, cl32, offl32 = fl.float(), ol.float(), cl.float(), offl.float()
    pre_fl32, pre_ol32, reatl32, agel32 = pre_fl.float(), pre_ol.float(), reatl.float(), agel.float()
    strl32, vell32, artl32, polyl32 = strl.float(), vell.float(), artl.float(), polyl.float()

    # Non-causal teacher uses pw_f=3.65 (+2.2% EGDB / +1.5% GS04); causal 0ms students stay at calibrated pw_f=3.00!
    pw_f, pw_o = (3.65 if (v18_mode and not causal_student) else 3.00), 9.0
    loss_f = base_train.focal_bce_with_logits(fl32, ftb, pos_weight=pw_f, gamma=1.5, extra_neg_weight=extra_neg_f, extra_pos_weight=pos_extra_f)
    loss_o = base_train.focal_bce_with_logits(ol32, otb, pos_weight=pw_o, gamma=1.5, extra_neg_weight=extra_neg_o, extra_pos_weight=pos_extra_o)
    loss_pre_f = base_train.focal_bce_with_logits(pre_fl32, ftb, pos_weight=pw_f, gamma=1.5, extra_neg_weight=extra_neg_f, extra_pos_weight=pos_extra_f)
    loss_pre_o = base_train.focal_bce_with_logits(pre_ol32, otb, pos_weight=pw_o, gamma=1.5, extra_neg_weight=extra_neg_o, extra_pos_weight=pos_extra_o)
    loss_c = base_train.focal_bce_with_logits(cl32[cmb > 0.5], ctb[cmb > 0.5], pos_weight=6.5, gamma=1.5) if cmb.sum() > 0.5 else torch.zeros((), device=device)
    sustain_non_off = ((ftb > 0.5) & (offb < 0.05)).float()
    loss_off = base_train.focal_bce_with_logits(offl32, offb, pos_weight=5.6, gamma=1.5, extra_neg_weight=2.6 * sustain_non_off)
    loss_poly = F.cross_entropy(polyl32.reshape(-1, 7), torch.clamp((ftb > 0.5).sum(dim=-1), 0, 6).long().reshape(-1))

    str_valid = (strb >= 0)
    if str_valid.any():
        ce_elem = F.cross_entropy(strl32[str_valid], strb[str_valid], reduction="none")
        w_tot = str_cls_w[strb[str_valid]] * (1.0 + 3.0 * (o_att6[str_valid] > 0.25).float()) * ambig_pitch_w.expand_as(strb)[str_valid]
        loss_str = (ce_elem * w_tot).sum() / (w_tot.sum() + 1e-6)
    else:
        loss_str = torch.zeros((), device=device)

    vm_sum = vmb.sum()
    loss_vel = (F.smooth_l1_loss(torch.sigmoid(vell32), velb, beta=0.05, reduction="none") * vmb).sum() / vm_sum if vm_sum > 0.5 else torch.zeros((), device=device)
    art_valid = (artb >= 0)
    loss_art = F.cross_entropy(artl32[art_valid], artb[art_valid], weight=art_cls_w) if art_valid.any() else torch.zeros((), device=device)

    bce_re = F.binary_cross_entropy_with_logits(reatl32, retb, reduction="none")
    p_re = torch.sigmoid(reatl32)
    pt_re = torch.where(retb > 0.5, p_re, 1.0 - p_re).clamp(1e-6, 1.0)
    is_pos_re = (retb > 0.5) & (retmb > 0.5)
    is_neg_re = (retb <= 0.5) & (retmb > 0.5)
    if is_neg_re.any():
        with torch.no_grad():
            neg_scores_re = p_re.detach() * is_neg_re.float()
            k_ohem_re = max(1, int(0.05 * float(is_neg_re.sum().item())))
            thr_re = torch.topk(neg_scores_re.reshape(-1), k_ohem_re).values[-1].clamp(min=0.12)
            ohem_re = ((neg_scores_re >= thr_re) & is_neg_re).float()
    else:
        ohem_re = torch.zeros_like(retb)
    if v18_mode and causal_student:
        # Causal 0ms students keep crisp cross-string & OHEM reattack suppression so chords never spam false reattacks!
        pos_w_re = torch.where(is_pos_re, reatl32.new_full((), 9.0), 1.0 + 7.5 * cross_str_neg + 3.5 * ohem_re)
    elif v18_mode:
        # Non-causal teacher: boost true reattack positives + moderate cross-string suppression
        pos_w_re = torch.where(is_pos_re, reatl32.new_full((), 13.5), 1.0 + 2.8 * cross_str_neg + 2.2 * ohem_re)
    elif v17_mode:
        # Moderate cross-string & OHEM reattack over-suppression + boost true repeated-note reattacks
        pos_w_re = torch.where(is_pos_re, reatl32.new_full((), 11.0), 1.0 + 4.5 * cross_str_neg + 2.5 * ohem_re)
    else:
        pos_w_re = torch.where(is_pos_re, reatl32.new_full((), 8.0), 1.0 + 9.0 * cross_str_neg + 4.0 * ohem_re)
    loss_reatt = (bce_re * ((1.0 - pt_re) ** 1.5) * pos_w_re * retmb).sum() / retmb.sum().clamp(min=1.0)

    am_sum = agemb.sum()
    loss_age = (F.smooth_l1_loss(torch.sigmoid(agel32), agetb, beta=0.08, reduction="none") * agemb).sum() / am_sum if am_sum > 0.5 else torch.zeros((), device=device)

    loss_v12 = (
        1.05 * loss_f + 1.85 * loss_o + 0.42 * loss_pre_f + 0.42 * loss_pre_o
        + 0.75 * loss_c + 0.95 * loss_off + 0.025 * loss_poly
        + 0.44 * loss_str + 0.22 * loss_vel + 0.14 * loss_art
    )
    loss_total = loss_v12 + 2.20 * loss_reatt + 0.35 * loss_age

    masks = {
        "harm_neg_f": (up_oct_f > 0.5) | (sub_oct_f > 0.5) | (adj_neg_f > 0.5) | (fif_neg_f > 0.5),
        "harm_neg_o": (up_oct_o > 0.5) | (sub_oct_o > 0.5) | (adj_neg_o > 0.5) | (fif_neg_o > 0.5),
        "cross_str_neg": (cross_str_neg > 0.5),
        "o_t_near": o_t_near,
        "loss_f": float(loss_f.item()),
        "loss_o": float(loss_o.item()),
        "loss_reatt": float(loss_reatt.item()),
        "loss_age": float(loss_age.item()),
    }
    return loss_total, masks


@torch.no_grad()
def recalibrate_bn_loader(model: nn.Module, sd: Dict, loader_iter, device: torch.device, n_batches: int = 32):
    if n_batches <= 0:
        return sd
    model.load_state_dict(sd)
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.reset_running_stats()
            m.momentum = None
    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    for _ in range(n_batches):
        b = next(loader_iter)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            model(b[0].to(device, non_blocking=True))
    model.eval()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _sync_copy(src: Path, dst_dir: Optional[Path]):
    if dst_dir is None or not src.exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst_dir / (src.name + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst_dir / src.name)


def main():
    ap = argparse.ArgumentParser(description="Train FretMIDI v15 Non-Causal Oracle Teacher on A100.")
    ap.add_argument("--data-root", type=str, default=str(ROOT / "data"))
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "checkpoints/v15"))
    ap.add_argument("--drive-sync-dir", type=str, default="")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--chunk-frames", type=int, default=384)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026150)
    ap.add_argument("--bn-batches", type=int, default=32)
    ap.add_argument("--n-conformer-pairs", type=int, default=4)
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--mix-preset", type=str, default="balanced")
    ap.add_argument("--out-name", type=str, default="teacher_v15")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_sync_dir) if args.drive_sync_dir else None
    best_path = out_dir / f"{args.out_name}_best.pt"
    last_path = out_dir / f"{args.out_name}_last.pt"

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ck_init = None
    n_pairs = args.n_conformer_pairs
    if args.init_ckpt:
        ck_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        n_pairs = int(ck_init.get("n_conformer_pairs", n_pairs))
        args.n_conformer_pairs = n_pairs
    model = OracleGuitarTeacherV15(n_conformer_pairs=n_pairs).to(device)
    if ck_init is not None:
        model.load_state_dict(ck_init["model"])
        print(f"Warm-started Oracle Teacher (pairs={n_pairs}) from {args.init_ckpt}", flush=True)
    print(
        f"=== FretMIDI Non-Causal Oracle Teacher {args.out_name} ({count_params(model):,} params) on {device} | "
        f"steps={args.steps}, B={args.batch_size}x{args.grad_accum}, T={args.chunk_frames}, mix={args.mix_preset} ===",
        flush=True,
    )

    need_val = (args.eval_every <= args.steps)
    train_pack, val_pack = load_v15_datasets(Path(args.data_root), need_val=need_val)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4, betas=(0.9, 0.98))
    start_step = 0
    best_comb = -999.0
    best_sd = None
    best_ev = None

    # Auto-resume from local OR Drive checkpoint if --resume is set
    resume_src = None
    if args.resume:
        for cand in [last_path, (drive_dir / "teacher_v15_last.pt") if drive_dir else None]:
            if cand is not None and cand.exists():
                resume_src = cand
                break
    if resume_src is not None:
        ck = torch.load(resume_src, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "ema" in ck:
            ema_model.load_state_dict(ck["ema"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0))
        best_comb = float(ck.get("best_comb", -999.0))
        print(f"Resumed Oracle Teacher from {resume_src} at step {start_step}/{args.steps} (best_comb={best_comb:.4f})", flush=True)
        if best_path.exists():
            best_sd = torch.load(best_path, map_location="cpu", weights_only=False)["model"]
        elif drive_dir and (drive_dir / "teacher_v15_best.pt").exists():
            shutil.copy2(drive_dir / "teacher_v15_best.pt", best_path)
            best_sd = torch.load(best_path, map_location="cpu", weights_only=False)["model"]

    if start_step >= args.steps:
        print(f"Teacher already completed {start_step}/{args.steps} steps! Skipping training.", flush=True)
        return

    loader = make_v15_dataloader(
        train_pack, batch_size=args.batch_size, chunk_frames=args.chunk_frames,
        seed=args.seed + start_step, mix_preset=args.mix_preset, aug_strength=1.0,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    it_loader = iter(loader)
    v17_mode = args.mix_preset.startswith("v17_")
    v18_mode = args.mix_preset.startswith("v18_")

    bass_mask = torch.zeros(1, 1, N_SEMITONES, device=device); bass_mask[:, :, :19] = 1.0
    low_e_mask = torch.zeros(1, 1, N_SEMITONES, device=device); low_e_mask[:, :, :9] = 1.0
    ambig_pitch_w = torch.ones(1, 1, N_SEMITONES, device=device)
    ambig_pitch_w[:, :, (45 - MIDI_MIN):(77 - MIDI_MIN)] = 1.8
    str_cls_w = torch.tensor([1.25, 1.15, 1.05, 1.05, 1.05, 1.25], device=device)
    art_cls_w = torch.tensor([1.0, 2.5, 2.5, 2.0], device=device)

    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = (use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    warmup = min(150, max(10, args.steps // 15))
    t0 = time.perf_counter()

    for step in range(start_step + 1, args.steps + 1):
        if step <= warmup:
            lr_cur = args.lr * (step / float(warmup))
        else:
            prog = (step - warmup) / float(max(1, args.steps - warmup))
            lr_cur = args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        opt.zero_grad(set_to_none=True)
        tot_l = tot_lf = tot_lo = tot_lre = 0.0
        for _ in range(args.grad_accum):
            batch_cpu = next(it_loader)
            batch = [t.to(device, non_blocking=True) for t in batch_cpu]
            model.train()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outs = model(batch[0], return_aux=True)
            loss, m = compute_v14_hard_losses(
                outs, batch, device, bass_mask, low_e_mask, ambig_pitch_w, str_cls_w, art_cls_w,
                v17_mode=v17_mode, v18_mode=v18_mode,
            )
            scaled_loss = loss / float(args.grad_accum)
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            tot_l += float(loss.item()) / float(args.grad_accum)
            tot_lf += m["loss_f"] / float(args.grad_accum)
            tot_lo += m["loss_o"] / float(args.grad_accum)
            tot_lre += m["loss_reatt"] / float(args.grad_accum)
            del outs, loss, scaled_loss, batch, batch_cpu

        if use_scaler:
            scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 2.5)
        if use_scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        eff_decay = min(0.995, 1.0 - 1.0 / float(step + 15))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(eff_decay).add_(pm, alpha=1.0 - eff_decay)
            for be, bm in zip(ema_model.buffers(), model.buffers()):
                be.copy_(bm)

        if step % 15 == 0 or step == start_step + 1:
            el = time.perf_counter() - t0
            done = step - start_step
            print(
                f"[Teacher] step {step:4d}/{args.steps} | lr={lr_cur:.2e} | loss={tot_l:.4f} "
                f"(fr={tot_lf:.4f} on={tot_lo:.4f} re={tot_lre:.4f}) | {el:.1f}s ({el/done:.2f}s/step)",
                flush=True,
            )

        if need_val and (step % args.eval_every == 0 or step == args.steps):
            ev = eval_model_on_val_pack(ema_model, device, val_pack, noncausal=True)
            print(
                f"  [TEACHER VAL step {step:4d}] comb={ev['comb']:.4f} Hum={ev['hum']} | "
                f"GS04={ev['GS04']:.3f}(Oct={ev['GS04_oct']*100:.1f}%) | EGDB={ev['EGDB']:.3f}(Oct={ev['EGDB_oct']*100:.1f}%) | "
                f"IDMT={ev['IDMT']:.3f} | FF0ms={ev['FF0ms']:.3f} | CH4={ev['CH4']:.3f} | CH6={ev['CH6']:.3f}",
                flush=True,
            )
            ema_cpu = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            if ev["comb"] > best_comb:
                best_comb = ev["comb"]
                best_sd = ema_cpu
                best_ev = ev
                torch.save({
                    "model": best_sd, "teacher_class": "OracleGuitarTeacherV15",
                    "n_conformer_pairs": args.n_conformer_pairs,
                    "step": step, "val": ev,
                }, best_path)
                _sync_copy(best_path, drive_dir)
                print(f"    -> Saved NEW BEST Teacher -> {best_path.name} (comb={best_comb:.4f})", flush=True)

            torch.save({
                "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "ema": ema_cpu, "opt": opt.state_dict(),
                "n_conformer_pairs": args.n_conformer_pairs,
                "step": step, "best_comb": best_comb, "val": ev,
            }, last_path)
            _sync_copy(last_path, drive_dir)

    if best_sd is not None and args.bn_batches > 0 and need_val:
        print(f"Recalibrating Teacher BN over {args.bn_batches} batches...", flush=True)
        sd_bn = recalibrate_bn_loader(ema_model, best_sd, it_loader, device, n_batches=args.bn_batches)
        ema_model.load_state_dict(sd_bn)
        ev_bn = eval_model_on_val_pack(ema_model, device, val_pack, noncausal=True)
        print(
            f"  [TEACHER FINAL BN] comb={ev_bn['comb']:.4f} Hum={ev_bn['hum']} | "
            f"GS04={ev_bn['GS04']:.3f} | EGDB={ev_bn['EGDB']:.3f} | IDMT={ev_bn['IDMT']:.3f} | "
            f"FF0ms={ev_bn['FF0ms']:.3f} | CH4={ev_bn['CH4']:.3f} | CH6={ev_bn['CH6']:.3f}",
            flush=True,
        )
        if ev_bn["comb"] >= best_comb - 0.002:
            torch.save({
                "model": sd_bn, "teacher_class": "OracleGuitarTeacherV15",
                "n_conformer_pairs": args.n_conformer_pairs,
                "step": args.steps, "val": ev_bn,
            }, best_path)
            _sync_copy(best_path, drive_dir)
    elif best_sd is None:
        ema_cpu = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        if args.bn_batches > 0:
            print(f"Recalibrating final Teacher BN over {args.bn_batches} batches (no-val mode)...", flush=True)
            ema_cpu = recalibrate_bn_loader(ema_model, ema_cpu, it_loader, device, n_batches=args.bn_batches)
        torch.save({
            "model": ema_cpu, "teacher_class": "OracleGuitarTeacherV15",
            "n_conformer_pairs": args.n_conformer_pairs,
            "step": args.steps, "val": None,
        }, best_path)
        _sync_copy(best_path, drive_dir)

    print(f"=== Oracle Teacher V15 training complete! Best comb={best_comb:.4f} -> {best_path} ===", flush=True)


if __name__ == "__main__":
    main()

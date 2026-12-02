"""
Exports a trained CausalGuitarNet checkpoint (v1/v2/v4/v5, with BatchNorm algebraically
folded into Conv2d weights & biases for ZERO runtime BN overhead) to:
  1. Compact C++ header `src/dsp/ModelWeights.h` (embedded float32 arrays)
  2. Binary parity test fixture `tests/parity_fixture.bin` containing real audio,
     exact Python CausalFrontend(V2) features, and exact Python logits (including offset
     head for arch_version=3) so C++ unit tests prove bit-exact (<1e-4) parity end-to-end!
"""

from __future__ import annotations
import struct
from pathlib import Path
from typing import Tuple, List
import numpy as np
import torch
import torch.nn as nn

from frontend import (
    CausalFrontend, CausalFrontendV2, CausalFrontendV3, CausalFrontendV4, CausalFrontendV5, CausalFrontendV6, CausalFrontendV7, SR, HOP,
    N_CHANNELS, N_CHANNELS_V2, N_CHANNELS_V3, N_CHANNELS_V4, N_CHANNELS_V5, N_CHANNELS_V6, N_CHANNELS_V7, N_BINS, N_SEMITONES,
)
from model import build_model


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[np.ndarray, np.ndarray]:
    """Fold Conv2d(bias=False) + BatchNorm2d into (weight, bias) float32 numpy arrays."""
    w = conv.weight.detach().cpu().float()  # (Cout, Cin, Kf, Kt)
    gamma = bn.weight.detach().cpu().float()
    beta = bn.bias.detach().cpu().float()
    mean = bn.running_mean.detach().cpu().float()
    var = bn.running_var.detach().cpu().float()
    eps = bn.eps

    scale = gamma / torch.sqrt(var + eps)
    w_folded = w * scale.view(-1, 1, 1, 1)
    b_folded = beta - mean * scale
    return w_folded.numpy().astype(np.float32), b_folded.numpy().astype(np.float32)


def export_model_to_cpp(
    ckpt_path: Path,
    out_bin: Path,
    out_hdr: Path,
    parity_bin: Path,
    sample_wav: Path | None = None,
):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    c_fine = int(state["c_fine"])
    c_semi = int(state["c_semi"])
    arch_version = int(state.get("arch_version", 1))

    model = build_model(arch_version=arch_version, c_fine=c_fine, c_semi=c_semi).eval()
    model.load_state_dict(state["model"])

    # Ordered list of all folded/plain Conv2d layers (must match src/dsp/StreamingNet.h load order!)
    layers: List[Tuple[str, np.ndarray, np.ndarray]] = []

    def add_folded(name: str, conv: nn.Conv2d, bn: nn.BatchNorm2d):
        w, b = fold_conv_bn(conv, bn)
        layers.append((name, w, b))

    def add_plain(name: str, conv: nn.Conv2d):
        w = conv.weight.detach().cpu().float().numpy().astype(np.float32)
        b = conv.bias.detach().cpu().float().numpy().astype(np.float32)
        layers.append((name, w, b))

    # Stage 1
    add_folded("in_conv", model.in_conv, model.in_bn)
    add_folded("f_local", model.f_local.conv, model.f_local.bn)
    add_folded("f_octave", model.f_octave.conv, model.f_octave.bn)
    add_folded("f_fifth", model.f_fifth.conv, model.f_fifth.bn)

    if arch_version >= 3:
        add_folded("fast_skip_proj", model.fast_skip_proj, model.fast_skip_bn)

    # Stage 2
    add_folded("semi_proj", model.semi_proj, model.semi_bn)

    # Stage 3
    for i, blk in enumerate(model.t_blocks):
        add_folded(f"t_block_{i}", blk.conv, blk.bn)

    # Stage 4 + Stage 5
    if arch_version >= 6:
        add_folded("s_local", model.s_local.conv, model.s_local.bn)
        # (AxialPitchAttnBlocks [1 early + 3 late] & CausalPitchGRUBlock written right after Conv layers!)
        add_plain("pre_frame_head", model.pre_frame_head)
        add_folded("onset_conv", model.onset_conv, model.onset_bn)
        add_folded("onset_ref_conv", model.onset_ref_conv, model.onset_ref_bn)
        add_plain("onset_head", model.onset_head)
        add_folded("offset_conv", model.offset_conv, model.offset_bn)
        add_plain("offset_head", model.offset_head)
        add_folded("frame_fuse", model.frame_fuse, model.frame_bn)
        add_plain("frame_head", model.frame_head)
        add_folded("fine_fuse", model.fine_fuse, model.fine_bn)
        add_plain("fine_head", model.fine_head)
        add_folded("string_conv", model.string_conv, model.string_bn)
        if arch_version >= 7:
            add_folded("string_fourth", model.string_fourth.conv, model.string_fourth.bn)
            add_folded("string_third", model.string_third.conv, model.string_third.bn)
        add_plain("string_head", model.string_head)
        add_folded("vel_conv", model.vel_conv, model.vel_bn)
        add_plain("vel_head", model.vel_head)
        if arch_version >= 9:
            add_folded("artic_conv", model.artic_conv, model.artic_bn)
            add_plain("artic_head", model.artic_head)
        if arch_version >= 10:
            add_folded("rls_conv", model.rls_conv, model.rls_bn)
            add_plain("rls_head", model.rls_head)
            add_plain("age_head", model.age_head)
    elif arch_version >= 3:
        add_folded("s_local", model.s_local.conv, model.s_local.bn)
        # (AxialPitchAttnBlocks & v6 CausalPitchGRUBlock written right after Conv layers!)
        add_folded("onset_conv", model.onset_conv, model.onset_bn)
        add_plain("onset_head", model.onset_head)
        add_folded("offset_conv", model.offset_conv, model.offset_bn)
        add_plain("offset_head", model.offset_head)
        add_folded("frame_fuse", model.frame_fuse, model.frame_bn)
        add_plain("frame_head", model.frame_head)
        add_folded("fine_fuse", model.fine_fuse, model.fine_bn)
        add_plain("fine_head", model.fine_head)
    else:
        add_folded("s_local", model.s_local.conv, model.s_local.bn)
        add_folded("s_oct", model.s_oct.conv, model.s_oct.bn)
        add_folded("s_h3", model.s_h3.conv, model.s_h3.bn)
        if arch_version == 2:
            add_folded("s_h4", model.s_h4.conv, model.s_h4.bn)
            add_folded("onset_refine", model.onset_refine.conv, model.onset_refine.bn)
            add_plain("onset_head", model.onset_head)
            add_folded("frame_fuse", model.frame_fuse, model.frame_bn)
            add_plain("frame_head", model.frame_head)
            add_folded("fine_fuse", model.fine_fuse, model.fine_bn)
            add_plain("fine_head", model.fine_head)
        else:
            add_plain("frame_head", model.frame_head)
            add_plain("onset_head", model.onset_head)
            add_folded("fine_fuse", model.fine_fuse, model.fine_bn)
            add_plain("fine_head", model.fine_head)

    # Pack into compact binary blob
    buf = bytearray()
    buf += b"FMTW"
    buf += struct.pack("<IIII", arch_version, c_fine, c_semi, len(layers))
    total_floats = 0
    for _name, w, b in layers:
        w_flat = np.ascontiguousarray(w, dtype="<f4")
        b_flat = np.ascontiguousarray(b, dtype="<f4")
        buf += struct.pack("<IIIIII", w.shape[0], w.shape[1], w.shape[2], w.shape[3], w_flat.size, b_flat.size)
        buf += w_flat.tobytes()
        buf += b_flat.tobytes()
        total_floats += w_flat.size + b_flat.size

    if arch_version >= 3:
        attn_list = ([model.early_attn] + list(model.pitch_attn)) if arch_version >= 4 else list(model.pitch_attn)
        n_attn = len(attn_list)
        buf += struct.pack("<II", int(model.c_skip), n_attn)
        for blk in attn_list:
            buf += struct.pack("<IIII", blk.dim, blk.num_heads, blk.ffn_dim, blk.n_pitch)
            rel_mat = blk.rel_pos_bias[:, blk.rel_idx].detach().cpu().float().numpy()  # (H, 53, 53)
            tensors = [
                blk.norm1.weight, blk.norm1.bias,
                blk.qkv.weight, blk.qkv.bias,
                blk.proj.weight, blk.proj.bias,
                torch.from_numpy(rel_mat),
                blk.norm2.weight, blk.norm2.bias,
                blk.ffn1.weight, blk.ffn1.bias,
                blk.ffn2.weight, blk.ffn2.bias,
            ]
            for t in tensors:
                arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype="<f4")
                buf += arr.tobytes()
                total_floats += arr.size

    if arch_version >= 4:
        gblk = model.pitch_gru
        buf += struct.pack("<II", int(gblk.dim), int(gblk.n_pitch))
        gru_tensors = [
            gblk.norm.weight, gblk.norm.bias,
            gblk.gru.weight_ih_l0, gblk.gru.bias_ih_l0,
            gblk.gru.weight_hh_l0, gblk.gru.bias_hh_l0,
            gblk.proj.weight, gblk.proj.bias,
        ]
        for t in gru_tensors:
            arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype="<f4")
            buf += arr.tobytes()
            total_floats += arr.size

    if arch_version >= 10:
        hblk = model.hex_slot
        buf += struct.pack("<IIII", int(hblk.dim), int(hblk.slot_dim), int(hblk.num_heads), int(hblk.ffn_dim))
        hex_tensors = [
            hblk.slot_queries,
            hblk.in_norm.weight, hblk.in_norm.bias,
            hblk.k_in.weight, hblk.k_in.bias,
            hblk.v_in.weight, hblk.v_in.bias,
            hblk.str_gru.weight_ih_l0, hblk.str_gru.bias_ih_l0,
            hblk.str_gru.weight_hh_l0, hblk.str_gru.bias_hh_l0,
            hblk.str_norm1.weight, hblk.str_norm1.bias,
            hblk.str_qkv.weight, hblk.str_qkv.bias,
            hblk.str_proj.weight, hblk.str_proj.bias,
            hblk.str_norm2.weight, hblk.str_norm2.bias,
            hblk.str_ffn1.weight, hblk.str_ffn1.bias,
            hblk.str_ffn2.weight, hblk.str_ffn2.bias,
            hblk.q_out.weight, hblk.q_out.bias,
            hblk.k_out.weight, hblk.k_out.bias,
            hblk.v_out.weight, hblk.v_out.bias,
            hblk.out_proj.weight, hblk.out_proj.bias,
            hblk.rezero_gamma,
        ]
        for t in hex_tensors:
            arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype="<f4")
            buf += arr.tobytes()
            total_floats += arr.size

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(buf)
    raw = bytes(buf)

    if out_hdr is not None:
        # Embed directly into C++ header as uint8_t array (zero external file dependency in Ableton VST3!)
        out_hdr.parent.mkdir(parents=True, exist_ok=True)
        hex_lines = []
        for i in range(0, len(raw), 16):
            chunk = raw[i : i + 16]
            hex_lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")

        hdr_text = f"""#pragma once
// Auto-generated by ml/export_weights.py from {ckpt_path.name}
// arch_version={arch_version}, c_fine={c_fine}, c_semi={c_semi}, total_floats={total_floats} ({len(raw)} bytes)
#include <cstddef>
#include <cstdint>

namespace fretmidi {{

inline constexpr int MODEL_ARCH_VERSION = {arch_version};
inline constexpr int MODEL_C_FINE = {c_fine};
inline constexpr int MODEL_C_SEMI = {c_semi};
inline constexpr size_t MODEL_WEIGHTS_SIZE = {len(raw)};

alignas(16) inline constexpr uint8_t MODEL_WEIGHTS_DATA[MODEL_WEIGHTS_SIZE] = {{
{chr(10).join(hex_lines)}
}};

}}  // namespace fretmidi
"""
        out_hdr.write_text(hdr_text)
        print(f"Exported folded weights (arch_v={arch_version}): {total_floats:,} floats ({len(raw)/1024:.1f} KB) -> {out_bin} & {out_hdr}")
    else:
        print(f"Exported folded weights (arch_v={arch_version}): {total_floats:,} floats ({len(raw)/1024:.1f} KB) -> {out_bin}")

    # Generate bit-exact end-to-end parity fixture (48 frames = 6144 samples)
    if arch_version >= 10:
        fe = CausalFrontendV7(SR)
        n_ch = N_CHANNELS_V7
    elif arch_version >= 8:
        fe = CausalFrontendV6(SR)
        n_ch = N_CHANNELS_V6
    elif arch_version >= 6:
        fe = CausalFrontendV5(SR)
        n_ch = N_CHANNELS_V5
    elif arch_version == 5:
        fe = CausalFrontendV4(SR)
        n_ch = N_CHANNELS_V4
    elif arch_version == 4:
        fe = CausalFrontendV3(SR)
        n_ch = N_CHANNELS_V3
    elif arch_version == 3:
        fe = CausalFrontendV2(SR)
        n_ch = N_CHANNELS_V2
    else:
        fe = CausalFrontend(SR)
        n_ch = N_CHANNELS
    if sample_wav and sample_wav.exists():
        from synth_guitar import load_wav
        audio, _ = load_wav(sample_wav)
        audio = audio[: 48 * HOP].astype(np.float32)
    else:
        rng = np.random.default_rng(12345)
        audio = (0.3 * rng.standard_normal(48 * HOP)).astype(np.float32)

    feats, rms = fe.extract(audio)
    with torch.no_grad():
        out = model(torch.from_numpy(feats).unsqueeze(0))
        strl_np = None
        vell_np = None
        artl_np = None
        crfl_np = None
        agel_np = None
        if len(out) == 9:
            fl, ol, cl, offl, strl, vell, artl, crfl, agel = out
            offl_np = offl[0].numpy().astype("<f4")
            strl_np = strl[0].numpy().astype("<f4")
            vell_np = vell[0].numpy().astype("<f4")
            artl_np = artl[0].numpy().astype("<f4")
            crfl_np = crfl[0].numpy().astype("<f4")
            agel_np = agel[0].numpy().astype("<f4")
            flags = 15  # bit0=offset, bit1=hex+vel, bit2=artic, bit3=crf+age
        elif len(out) == 7:
            fl, ol, cl, offl, strl, vell, artl = out
            offl_np = offl[0].numpy().astype("<f4")
            strl_np = strl[0].numpy().astype("<f4")
            vell_np = vell[0].numpy().astype("<f4")
            artl_np = artl[0].numpy().astype("<f4")
            flags = 7  # bit0=offset, bit1=hex+vel, bit2=artic(4-class)
        elif len(out) == 6:
            fl, ol, cl, offl, strl, vell = out
            offl_np = offl[0].numpy().astype("<f4")
            strl_np = strl[0].numpy().astype("<f4")
            vell_np = vell[0].numpy().astype("<f4")
            flags = 3  # bit0=has_offset, bit1=has_hex_and_vel
        elif len(out) == 4:
            fl, ol, cl, offl = out
            offl_np = offl[0].numpy().astype("<f4")
            flags = 1
        else:
            fl, ol, cl = out
            offl_np = None
            flags = 0
        fl_np = fl[0].numpy().astype("<f4")
        ol_np = ol[0].numpy().astype("<f4")
        cl_np = cl[0].numpy().astype("<f4")

    pbuf = bytearray()
    n_frames = feats.shape[0]
    pbuf += struct.pack("<IIIII", len(audio), n_frames, n_ch, N_BINS, flags)
    pbuf += np.ascontiguousarray(audio, dtype="<f4").tobytes()
    pbuf += np.ascontiguousarray(feats, dtype="<f4").tobytes()
    pbuf += np.ascontiguousarray(rms, dtype="<f4").tobytes()
    pbuf += fl_np.tobytes()
    pbuf += ol_np.tobytes()
    pbuf += cl_np.tobytes()
    if offl_np is not None:
        pbuf += offl_np.tobytes()
    if strl_np is not None:
        pbuf += strl_np.tobytes()
    if vell_np is not None:
        pbuf += vell_np.tobytes()
    if artl_np is not None:
        pbuf += artl_np.tobytes()
    if crfl_np is not None:
        pbuf += crfl_np.tobytes()
    if agel_np is not None:
        pbuf += agel_np.tobytes()

    parity_bin.parent.mkdir(parents=True, exist_ok=True)
    parity_bin.write_bytes(pbuf)
    print(f"Wrote bit-exact parity fixture ({n_frames} frames, {n_ch} ch, flags={flags}) -> {parity_bin}")


if __name__ == "__main__":
    import argparse
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(root / "checkpoints" / "causal_guitar_v5.pt"))
    ap.add_argument("--out-bin", type=str, default=str(root / "checkpoints" / "model_weights.bin"))
    ap.add_argument("--out-hdr", type=str, default=str(root / "src" / "dsp" / "ModelWeights.h"))
    ap.add_argument("--no-header", action="store_true")
    ap.add_argument("--parity-bin", "--fixture", dest="parity_bin", type=str, default=str(root / "tests" / "parity_fixture.bin"))
    args = ap.parse_args()
    export_model_to_cpp(
        ckpt_path=Path(args.ckpt),
        out_bin=Path(args.out_bin),
        out_hdr=None if args.no_header else Path(args.out_hdr),
        parity_bin=Path(args.parity_bin),
        sample_wav=root / "data" / "synthetic_bench" / "07_open_and_barre_chords.wav",
    )

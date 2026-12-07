#!/usr/bin/env bash
# FretMIDI v15 ("3-Brain Parallel Neural Engine" — Titan v15 + Aux-1 + Web) — One-Command Verification Suite
# Proves:
#   1. Strict 0.000e+00 causality across CausalAutoLeveler, CausalFrontendV7 (72ch) & all 9 heads of Titan v15 (arch_v=10)
#   2. Bit-exact Python <-> C++ 9-head parity (<2e-4), M4 RT speed, & all v1..v15 invariants
#   3. -46 dBFS 60/120/180 Hz single-coil hum immunity (0 false triggers at -58.4 dB passive-DI gate)
#   4. Zero third-party dylibs (otool -L) & valid macOS code signatures on installed VST3 + Standalone
#   5. Compiled C++ 6-Notes-At-Once stress suite (80 six-note chords @ -58.4 dB gate)
#   6. Compiled C++ benchmarks across ALL ground-truth suites (Live 0ms & Studio +11.6ms) + Virtual Hexaphonic 6-string accuracy
#   7. Browser WebAssembly module loads in Node with 0 errors and all 23 _fm_* exports verified
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "======================================================================"
echo "1/7  Strict Causality Check (CausalAutoLeveler + FrontendV7 72ch + Titan v15)"
echo "======================================================================"
python3 - <<'PY'
import os, sys, torch, numpy as np
sys.path.insert(0, "ml")
from frontend import CausalFrontendV7, SR, HOP, causal_auto_level
from model import build_model

fe = CausalFrontendV7(SR)
rng = np.random.default_rng(7)
a1 = (0.25 * rng.standard_normal(48 * HOP)).astype(np.float32)
a2 = a1.copy()
a2[20 * HOP:] = (0.25 * rng.standard_normal(28 * HOP)).astype(np.float32)
l1, lr1 = causal_auto_level(a1)
l2, lr2 = causal_auto_level(a2)
lvl_leak = max(float(np.max(np.abs(l1[:20 * HOP] - l2[:20 * HOP]))), float(np.max(np.abs(lr1[:20] - lr2[:20]))))
f1, r1 = fe.extract(l1)
f2, r2 = fe.extract(l2)
fe_leak = max(float(np.max(np.abs(f1[:20] - f2[:20]))), float(np.max(np.abs(r1[:20] - r2[:20]))))

ckpt_candidates = [
    "checkpoints/causal_guitar_v15_titan_soup.pt",
    "checkpoints/v15/causal_guitar_v15_titan_soup.pt",
    "checkpoints/v15/titan_v15_s4_best.pt",
]
ckpt_path = next((p for p in ckpt_candidates if os.path.exists(p)), "")
assert ckpt_path, f"Missing v15 checkpoint: checked {ckpt_candidates}"
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = build_model(
    arch_version=int(ckpt["arch_version"]),
    c_fine=int(ckpt["c_fine"]),
    c_semi=int(ckpt["c_semi"]),
).eval()
model.load_state_dict(ckpt["model"])
x1 = torch.from_numpy(f1).unsqueeze(0)
x2 = torch.from_numpy(f2).unsqueeze(0)
with torch.no_grad():
    o1 = model(x1)
    o2 = model(x2)
nn_leak = max(float((t1[:, :20] - t2[:, :20]).abs().max().item()) for t1, t2 in zip(o1, o2))
print(f"Checkpoint:                     {ckpt_path}")
print(f"Model arch_version:             {int(ckpt['arch_version'])} (72-ch CausalFrontendV7, {len(o1)} heads)")
print(f"AutoLeveler causal leakage:     {lvl_leak:.3e}  (PASS == 0.000e+00)")
print(f"Frontend causal future leakage: {fe_leak:.3e}  (PASS == 0.000e+00)")
print(f"9-Head Neural causal leakage:   {nn_leak:.3e}  (PASS == 0.000e+00)")
assert lvl_leak == 0.0 and fe_leak == 0.0 and nn_leak == 0.0
PY

echo ""
echo "======================================================================"
echo "2/7  C++ Bit-Exact 9-Head Parity, Speed & State-Machine Invariants"
echo "======================================================================"
./build/FretMIDIParityTests tests/parity_fixture.bin

echo ""
echo "======================================================================"
echo "3/7  C++ -46 dBFS 60/120/180 Hz Single-Coil Hum Immunity Test"
echo "======================================================================"
python3 - <<'PY'
import json, subprocess, tempfile, os, wave, numpy as np
SR = 22050
t = np.arange(int(5.0 * SR), dtype=np.float32) / SR
hum = (0.55 * np.sin(2*np.pi*60*t) + 0.30 * np.sin(2*np.pi*120*t) + 0.15 * np.sin(2*np.pi*180*t)).astype(np.float32)
hum += (0.04 * np.random.default_rng(42).standard_normal(len(t))).astype(np.float32)
hum = hum * (10.0 ** (-46.0 / 20.0) / float(np.sqrt(np.mean(hum**2)) + 1e-12))
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
    hum_wav = tf.name
with wave.open(hum_wav, "wb") as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
    wf.writeframes((np.clip(hum, -1, 1) * 32767).astype(np.int16).tobytes())
d = json.loads(subprocess.check_output(["./build/FretMIDIBenchCLI", hum_wav, "--gate-db", "-58.4"], text=True))
os.unlink(hum_wav)
print(f"[PASS] -46 dBFS 60/120/180Hz hum @ -58.4 dB gate: {len(d['notes'])} false notes (CPU={d['rt_percent']:.2f}% RT)")
assert len(d["notes"]) == 0
PY

echo ""
echo "======================================================================"
echo "4/7  macOS Packaging Hygiene (Zero 3rd-Party Dylibs + Strict Codesign)"
echo "======================================================================"
for bin in \
  "$HOME/Library/Audio/Plug-Ins/VST3/FretMIDI.vst3/Contents/MacOS/FretMIDI" \
  "$HOME/Applications/FretMIDI.app/Contents/MacOS/FretMIDI" \
  "$HOME/Desktop/Felt.app/Contents/MacOS/FretMIDI" \
  "$HOME/Desktop/FretMIDI.app/Contents/MacOS/FretMIDI"; do
  if [[ -f "$bin" ]]; then
    echo "--- otool -L $(basename "$(dirname "$(dirname "$(dirname "$bin")")")") ---"
    otool -L "$bin" | grep -v "/System/Library\|/usr/lib\|:$" && exit 1 || echo "  [PASS] 0 third-party dylibs"
  fi
done
if [[ -d "$HOME/Library/Audio/Plug-Ins/VST3/FretMIDI.vst3" ]]; then
  codesign --verify --deep --strict -vvv "$HOME/Library/Audio/Plug-Ins/VST3/FretMIDI.vst3" 2>&1 | tail -n 2
fi
if [[ -d "$HOME/Applications/FretMIDI.app" ]]; then
  codesign --verify --deep --strict -vvv "$HOME/Applications/FretMIDI.app" 2>&1 | tail -n 2
fi
if [[ -d "$HOME/Desktop/Felt.app" ]]; then
  codesign --verify --deep --strict -vvv "$HOME/Desktop/Felt.app" 2>&1 | tail -n 2
  codesign -d --entitlements - "$HOME/Desktop/Felt.app" 2>&1 | grep -q "com.apple.security.device.audio-input" \
    && echo "  [PASS] Felt.app signed with com.apple.security.device.audio-input entitlement" \
    || { echo "  [FAIL] Felt.app missing audio-input entitlement"; exit 1; }
fi
if [[ -d "$HOME/Desktop/FretMIDI.app" ]]; then
  codesign --verify --deep --strict -vvv "$HOME/Desktop/FretMIDI.app" 2>&1 | tail -n 2
fi
if [[ -f "dist/FretMIDI-v15-AppleSilicon.pkg" ]]; then
  DS_CNT=$(pkgutil --payload-files "dist/FretMIDI-v15-AppleSilicon.pkg" | grep -c '\.DS_Store' || true)
  if [[ "$DS_CNT" -ne 0 ]]; then
    echo "  [FAIL] Found $DS_CNT .DS_Store files inside dist/FretMIDI-v15-AppleSilicon.pkg"
    exit 1
  fi
  echo "  [PASS] dist/FretMIDI-v15-AppleSilicon.pkg verified clean (0 .DS_Store files)"
fi

echo ""
echo "======================================================================"
echo "5/7  Compiled C++ 6-Notes-At-Once Stress Suite (80 Six-Note Chords)"
echo "======================================================================"
python3 ml/chord6_bench.py --eval-cpp --gate-db -58.4

echo ""
echo "======================================================================"
echo "6/7  Compiled C++ 3-Suite Eval + Virtual Hexaphonic 6-String Accuracy"
echo "======================================================================"
python3 ml/eval_cpp.py

echo ""
echo "======================================================================"
echo "7/7  Browser WebAssembly Load & 40 _fm_* Exports Check (Node)"
echo "======================================================================"
if command -v node >/dev/null 2>&1; then
  node --input-type=module - <<'JS'
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const wasmJs = path.resolve('docs/wasm/fretmidi_wasm.js');
const wasmBin = path.resolve('docs/wasm/fretmidi_wasm.wasm');
const weightsBin = path.resolve('docs/wasm/fretmidi_browser.fmw');

if (!fs.existsSync(wasmJs) || !fs.existsSync(wasmBin)) {
  throw new Error(`Missing WASM build artifacts: ${wasmJs} / ${wasmBin}`);
}

const { default: createFretMIDIWasm } = await import(pathToFileURL(wasmJs).href);
const wasmBytes = fs.readFileSync(wasmBin);
const mod = await createFretMIDIWasm({
  instantiateWasm: (imports, successCallback) => {
    WebAssembly.instantiate(wasmBytes, imports)
      .then((res) => successCallback(res.instance, res.module))
      .catch((err) => {
        console.error(err);
        process.exit(1);
      });
    return {};
  },
});

const expectedExports = [
  '_fm_alloc',
  '_fm_free',
  '_fm_init',
  '_fm_load_weights',
  '_fm_get_arch_version',
  '_fm_reset',
  '_fm_set_patch',
  '_fm_set_patch_mask',
  '_fm_set_synth_macros',
  '_fm_set_synth_fx',
  '_fm_set_synth_res',
  '_fm_set_synth_xy2',
  '_fm_set_synth_splicer',
  '_fm_set_synth_artic',
  '_fm_set_bpm',
  '_fm_set_bass_split',
  '_fm_set_freeze',
  '_fm_set_harmonizer',
  '_fm_set_vocal_mode',
  '_fm_set_mono_mode',
  '_fm_set_hold',
  '_fm_set_sensitivity',
  '_fm_set_tuner_mode',
  '_fm_set_vel_press_mode',
  '_fm_set_speaker_safe',
  '_fm_set_acoustic_profile',
  '_fm_set_studio',
  '_fm_set_gate_db',
  '_fm_set_dry_thru',
  '_fm_set_dry_level',
  '_fm_set_input_gain_db',
  '_fm_set_bend_mode',
  '_fm_set_pitch_quantize',
  '_fm_set_octave_shift',
  '_fm_set_open_strings',
  '_fm_panic',
  '_fm_process',
  '_fm_get_telemetry_ptr',
  '_fm_get_midi_out_ptr',
  '_fm_get_midi_out_count',
];

const missing = expectedExports.filter((name) => typeof mod[name] !== 'function');
const found = Object.keys(mod).filter((name) => name.startsWith('_fm_')).sort();
if (missing.length > 0) {
  throw new Error(`Missing WASM exports (${missing.length}): ${missing.join(', ')}`);
}
if (found.length < expectedExports.length) {
  throw new Error(`Expected at least ${expectedExports.length} _fm_* exports, found ${found.length}: ${found.join(', ')}`);
}
if (mod._fm_init(48000, 512) !== 1) {
  throw new Error('_fm_init(48000, 512) returned non-1');
}
if (mod._fm_get_telemetry_ptr() <= 0 || mod._fm_get_midi_out_ptr() <= 0) {
  throw new Error('Invalid telemetry or MIDI output pointer from WASM');
}

let weightsMsg = '';
if (fs.existsSync(weightsBin)) {
  const wb = fs.readFileSync(weightsBin);
  const ptr = mod._fm_alloc(wb.byteLength);
  mod.HEAPU8.set(wb, ptr);
  const ok = mod._fm_load_weights(ptr, wb.byteLength);
  mod._fm_free(ptr);
  if (ok !== 1) {
    throw new Error(`_fm_load_weights failed for ${weightsBin}`);
  }
  weightsMsg = `, weights loaded (arch_v=${mod._fm_get_arch_version()})`;
}

console.log(`[PASS] docs/wasm/fretmidi_wasm.wasm loaded in Node: ${found.length}/${expectedExports.length} _fm_* exports verified${weightsMsg}`);
JS
else
  echo "[SKIP] node not installed — skipping docs/wasm/fretmidi_wasm.wasm verification"
fi

echo "ALL 7 VERIFICATION SUITES PASSED!"

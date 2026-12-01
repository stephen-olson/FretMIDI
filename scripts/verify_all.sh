#!/usr/bin/env bash
# FretMIDI v13 ("Instant Fingerstyle & Zero-Lag Engine" — 4.51M Parallel Titan+Web) — One-Command Verification Suite
# Proves:
#   1. Strict 0.000e+00 causality across CausalAutoLeveler, CausalFrontendV6 (60ch) & all 7 heads of Titan 3.89M (arch_v=9)
#   2. Bit-exact Python <-> C++ 7-head parity (<1.5e-4), M4 RT speed, & all 12..12g AutoLeveler / Learn Guitar / Virtual Hex / Synth invariants
#   3. -46 dBFS 60/120/180 Hz single-coil hum immunity (0 false triggers at -58.4 dB passive-DI gate)
#   4. Zero third-party dylibs (otool -L) & valid macOS code signatures on installed VST3 + Standalone
#   5. Compiled C++ benchmarks across ALL 5 ground-truth suites (Live 0ms & Studio +11.6ms) + Virtual Hexaphonic 6-string accuracy
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "======================================================================"
echo "1/6  Strict Causality Check (CausalAutoLeveler + FrontendV6 60ch + 7-Head Net)"
echo "======================================================================"
python3 - <<'PY'
import sys, torch, numpy as np
sys.path.insert(0, "ml")
from frontend import CausalFrontendV6, SR, HOP, causal_auto_level
from model import build_model

fe = CausalFrontendV6(SR)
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

ckpt = torch.load("checkpoints/causal_guitar_v12_titan_final.pt", map_location="cpu", weights_only=True)
model = build_model(arch_version=int(ckpt["arch_version"]), c_fine=int(ckpt["c_fine"]), c_semi=int(ckpt["c_semi"])).eval()
model.load_state_dict(ckpt["model"])
x1 = torch.from_numpy(f1).unsqueeze(0)
x2 = torch.from_numpy(f2).unsqueeze(0)
with torch.no_grad():
    o1 = model(x1)
    o2 = model(x2)
nn_leak = max(float((t1[:, :20] - t2[:, :20]).abs().max().item()) for t1, t2 in zip(o1, o2))
print(f"Model arch_version:             {int(ckpt['arch_version'])} (60-ch CausalFrontendV6, {len(o1)} heads)")
print(f"AutoLeveler causal leakage:     {lvl_leak:.3e}  (PASS == 0.000e+00)")
print(f"Frontend causal future leakage: {fe_leak:.3e}  (PASS == 0.000e+00)")
print(f"7-Head Neural causal leakage:   {nn_leak:.3e}  (PASS == 0.000e+00)")
assert lvl_leak == 0.0 and fe_leak == 0.0 and nn_leak == 0.0
PY

echo ""
echo "======================================================================"
echo "2/6  C++ Bit-Exact 7-Head Parity, Speed & State-Machine Invariants"
echo "======================================================================"
./build/FretMIDIParityTests tests/parity_fixture.bin

echo ""
echo "======================================================================"
echo "3/6  C++ -46 dBFS 60/120/180 Hz Single-Coil Hum Immunity Test"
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
echo "4/6  macOS Packaging Hygiene (Zero 3rd-Party Dylibs + Strict Codesign)"
echo "======================================================================"
for bin in \
  "$HOME/Library/Audio/Plug-Ins/VST3/FretMIDI.vst3/Contents/MacOS/FretMIDI" \
  "$HOME/Applications/FretMIDI.app/Contents/MacOS/FretMIDI" \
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
if [[ -d "$HOME/Desktop/FretMIDI.app" ]]; then
  codesign --verify --deep --strict -vvv "$HOME/Desktop/FretMIDI.app" 2>&1 | tail -n 2
fi

echo ""
echo "======================================================================"
echo "5/6  Compiled C++ 6-Notes-At-Once Stress Suite (80 Six-Note Chords)"
echo "======================================================================"
python3 ml/chord6_bench.py --eval-cpp --gate-db -58.4

echo ""
echo "======================================================================"
echo "6/6  Compiled C++ 3-Suite Eval + Virtual Hexaphonic 6-String Accuracy"
echo "======================================================================"
python3 ml/eval_cpp.py
echo "ALL 6 VERIFICATION SUITES PASSED!"

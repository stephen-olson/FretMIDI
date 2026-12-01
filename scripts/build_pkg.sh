#!/usr/bin/env bash
set -euo pipefail

# FretMIDI v14 — Native macOS 1-Click .pkg Installer Builder (Apple Silicon)
# Bundles BOTH:
#   - FretMIDI.vst3  -> /Library/Audio/Plug-Ins/VST3/FretMIDI.vst3  (or ~/Library/Audio/Plug-Ins/VST3/)
#   - FretMIDI.app   -> /Applications/FretMIDI.app
# Zero external dependencies — uses Apple's built-in pkgbuild & productbuild!

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ART="$ROOT_DIR/build/FretMIDI_artefacts/Release"
VST3_SRC="$BUILD_ART/VST3/FretMIDI.vst3"
APP_SRC="$BUILD_ART/Standalone/FretMIDI.app"
DIST_DIR="$ROOT_DIR/dist"
STAGE_DIR="/tmp/fretmidi_v14_pkg_stage"
VERSION="14.0.0"
OUT_PKG="$DIST_DIR/FretMIDI-v14-AppleSilicon.pkg"

if [ ! -d "$VST3_SRC" ] || [ ! -d "$APP_SRC" ]; then
    echo "ERROR: Built VST3 or Standalone .app not found under $BUILD_ART"
    exit 1
fi

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/vst3_root/Library/Audio/Plug-Ins/VST3"
mkdir -p "$STAGE_DIR/app_root/Applications"
mkdir -p "$STAGE_DIR/pkgs"
mkdir -p "$STAGE_DIR/resources"
mkdir -p "$DIST_DIR"

ditto "$VST3_SRC" "$STAGE_DIR/vst3_root/Library/Audio/Plug-Ins/VST3/FretMIDI.vst3"
ditto "$APP_SRC"  "$STAGE_DIR/app_root/Applications/FretMIDI.app"

# Ensure clean ad-hoc signature inside staged payloads
codesign --force --deep --sign - "$STAGE_DIR/vst3_root/Library/Audio/Plug-Ins/VST3/FretMIDI.vst3"
codesign --force --deep --sign - "$STAGE_DIR/app_root/Applications/FretMIDI.app"

pkgbuild \
    --root "$STAGE_DIR/vst3_root" \
    --identifier "com.fretmidi.vst3" \
    --version "$VERSION" \
    --install-location "/" \
    "$STAGE_DIR/pkgs/FretMIDI_VST3.pkg"

pkgbuild \
    --root "$STAGE_DIR/app_root" \
    --identifier "com.fretmidi.standalone" \
    --version "$VERSION" \
    --install-location "/" \
    "$STAGE_DIR/pkgs/FretMIDI_Standalone.pkg"

cat > "$STAGE_DIR/resources/welcome.html" << 'HTML'
<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><style>
body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; color: #1f2937; padding: 12px; line-height: 1.5; }
h1 { font-size: 20px; margin: 0 0 8px; color: #0f172a; }
ul { padding-left: 20px; }
li { margin-bottom: 6px; }
</style></head>
<body>
<h1>Welcome to FretMIDI v14 — Kalman-HexSlot Dual-Head Engine</h1>
<p>Plug any standard electric or acoustic guitar straight into your Mac — no hex pickup and no calibration required.</p>
<ul>
  <li><strong>FretMIDI.vst3</strong> — Installed to <code>/Library/Audio/Plug-Ins/VST3/</code> for Ableton Live 12 &amp; any VST3 DAW</li>
  <li><strong>FretMIDI.app</strong> — Installed to <code>/Applications/</code> with built-in stackable 24-Voice Multi-Layer Studio Synths (Warm Rhodes, Lush Pad, Sub Bass, Vangelis, Ethereal Cat) &amp; CoreMIDI MPE output</li>
  <li><strong>72-Channel Complex-RLS Kalman Innovation + HexSlot 6-String SSM</strong> — Tracks per-harmonic phase-locked decay trajectories and persistent 6-string state to separate rapid fingerstyle re-attacks and full 6-note chords</li>
  <li><strong>Dual-Head Re-Attack &amp; Sub-Hop Onset Age (5.20M Parallel Ensemble)</strong> — Dedicated causal re-attack head + sub-hop onset timestamping cuts real-guitar onset latency while running Titan v14 (4.40M) + Web v14 (799k) in parallel on Apple Silicon</li>
  <li><strong>Lock-Free Async P-Core Engine &amp; 64-Sample Low-Latency Standalone</strong> — Audio callback &lt; 0.05 ms with zero dropouts and one-click Audio/MIDI Settings</li>
  <li><strong>Zero-Calibration Auto-Leveling</strong> — Automatically adapts in real time from quiet single-coils to hot humbuckers with zero hum boost</li>
</ul>
</body>
</html>
HTML

cat > "$STAGE_DIR/distribution.xml" << 'XML'
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>FretMIDI v14 (Kalman-HexSlot Dual-Head Guitar-to-MIDI)</title>
    <welcome file="welcome.html" mime-type="text/html"/>
    <options customize="allow" require-scripts="false" hostArchitectures="arm64"/>
    <domains enable_anywhere="false" enable_currentUserHome="true" enable_localSystem="true"/>
    <choices-outline>
        <line choice="choice_vst3"/>
        <line choice="choice_app"/>
    </choices-outline>
    <choice id="choice_vst3" title="FretMIDI VST3 Plugin" description="VST3 plugin for Ableton Live 12 and compatible macOS DAWs." selected="true">
        <pkg-ref id="com.fretmidi.vst3"/>
    </choice>
    <choice id="choice_app" title="FretMIDI Standalone App" description="Standalone macOS app with 64-sample low-latency auto-config, 24-voice multi-layer synths (Rhodes, Pad, Bass, Vangelis, Ethereal Cat), and CoreMIDI MPE output." selected="true">
        <pkg-ref id="com.fretmidi.standalone"/>
    </choice>
    <pkg-ref id="com.fretmidi.vst3" version="14.0.0" onConclusion="none">FretMIDI_VST3.pkg</pkg-ref>
    <pkg-ref id="com.fretmidi.standalone" version="14.0.0" onConclusion="none">FretMIDI_Standalone.pkg</pkg-ref>
</installer-gui-script>
XML

productbuild \
    --distribution "$STAGE_DIR/distribution.xml" \
    --resources "$STAGE_DIR/resources" \
    --package-path "$STAGE_DIR/pkgs" \
    "$OUT_PKG"

rm -rf "$STAGE_DIR"
ls -lh "$OUT_PKG"
echo "Built native macOS installer: $OUT_PKG"

#!/usr/bin/env bash
set -euo pipefail

# FretMIDI v15 — Native macOS 1-Click .pkg Installer Builder (Apple Silicon)
# Bundles BOTH:
#   - FretMIDI.vst3  -> /Library/Audio/Plug-Ins/VST3/FretMIDI.vst3  (or ~/Library/Audio/Plug-Ins/VST3/)
#   - FretMIDI.app   -> /Applications/FretMIDI.app
# Zero external dependencies — uses Apple's built-in pkgbuild & productbuild!

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ART="$ROOT_DIR/build/FretMIDI_artefacts/Release"
VST3_SRC="$BUILD_ART/VST3/FretMIDI.vst3"
APP_SRC="$BUILD_ART/Standalone/FretMIDI.app"
DIST_DIR="$ROOT_DIR/dist"
STAGE_DIR="/tmp/fretmidi_v15_pkg_stage"
VERSION="15.0.0"
OUT_PKG="$DIST_DIR/FretMIDI-v15-AppleSilicon.pkg"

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
<h1>Welcome to FretMIDI v15 — 3-Brain Parallel Neural Guitar Engine</h1>
<p>Plug any standard electric or acoustic guitar — or a wireless acoustic mic — straight into your Mac with no hex pickup and no calibration required.</p>
<ul>
  <li><strong>FretMIDI.vst3 &amp; FretMIDI.app</strong> — Installs <code>FretMIDI.vst3</code> to <code>/Library/Audio/Plug-Ins/VST3/</code> (Ableton Live 12 &amp; any VST3 DAW) and <code>FretMIDI.app</code> to <code>/Applications/</code> with 64-sample low-latency auto-config &amp; CoreMIDI MPE output</li>
  <li><strong>3-Brain Parallel Neural Engine (Zero Extra Latency)</strong> — Runs <code>Titan v15 + Aux-1 + Web</code> simultaneously on Apple Silicon with 72-ch Complex-RLS Kalman Innovation + HexSlotSSM, delivering our Fast Classical &amp; Bluegrass Fingerstyle breakthrough and full 6-Notes-At-Once simultaneous chord tracking</li>
  <li><strong>60fps Real-Time Multi-Voice Pitch &amp; Harmony Visualizer</strong> — Continuous per-string pitch-bend ribbons, ethereal harmony trails, live chord detection, sweet-spot input meter, and an animated 6-string fretboard</li>
  <li><strong>Cutting-Edge Mk.gee / Sigur R&oacute;s Multi-Layer Studio Synths</strong> — Stack any combination of 5 24-voice MPE studio layers (<em>Mk.gee Tape</em>, <em>Sigur Bow</em>, <em>Sub Organ</em>, <em>Vangelis</em>, <em>Glass Choir</em>) with Tube-Tape Saturation, Dimension Chorus, and Modulated Octave Shimmer Space</li>
  <li><strong>Polyphonic In-Key Harmonizer (-12 to +14)</strong> — Zero-latency diatonic &amp; custom interval stacking (<em>Sigur Open</em>, <em>Mk.gee Dream</em>, <em>Triad</em>, <em>Oct Halo</em>) that follows per-string MPE bends automatically</li>
  <li><strong>Speaker-Safe Anti-Feedback Acoustic Mic Mode</strong> — Built-in NLMS acoustic bleed cancellation lets you play acoustic guitar or wireless mics alongside live speakers without howling, paired with Zero-Calibration Auto-Leveling</li>
</ul>
</body>
</html>
HTML

cat > "$STAGE_DIR/distribution.xml" << 'XML'
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>FretMIDI v15 (3-Brain Parallel Neural Guitar-to-MIDI, Studio Synths &amp; Harmonizer)</title>
    <welcome file="welcome.html" mime-type="text/html"/>
    <options customize="allow" require-scripts="false" hostArchitectures="arm64"/>
    <domains enable_anywhere="false" enable_currentUserHome="true" enable_localSystem="true"/>
    <choices-outline>
        <line choice="choice_vst3"/>
        <line choice="choice_app"/>
    </choices-outline>
    <choice id="choice_vst3" title="FretMIDI VST3 Plugin" description="VST3 plugin for Ableton Live 12 and compatible macOS DAWs featuring the 3-Brain Parallel Neural Engine, 60fps Pitch &amp; Harmony Visualizer, Polyphonic In-Key Harmonizer, and Speaker-Safe Acoustic Mic mode." selected="true">
        <pkg-ref id="com.fretmidi.vst3"/>
    </choice>
    <choice id="choice_app" title="FretMIDI Standalone App" description="Standalone macOS app with 64-sample low-latency auto-config, 60fps Pitch &amp; Harmony Visualizer, 24-voice multi-layer studio synths (Mk.gee Tape, Sigur Bow, Sub Organ, Vangelis, Glass Choir) with Modulated Octave Shimmer Space, Polyphonic In-Key Harmonizer (-12 to +14), Speaker-Safe Anti-Feedback Acoustic Mic mode, and CoreMIDI MPE output." selected="true">
        <pkg-ref id="com.fretmidi.standalone"/>
    </choice>
    <pkg-ref id="com.fretmidi.vst3" version="15.0.0" onConclusion="none">FretMIDI_VST3.pkg</pkg-ref>
    <pkg-ref id="com.fretmidi.standalone" version="15.0.0" onConclusion="none">FretMIDI_Standalone.pkg</pkg-ref>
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

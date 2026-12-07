#!/usr/bin/env bash
set -euo pipefail
export COPYFILE_DISABLE=1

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

ditto --noextattr --norsrc "$VST3_SRC" "$STAGE_DIR/vst3_root/Library/Audio/Plug-Ins/VST3/FretMIDI.vst3"
ditto --noextattr --norsrc "$APP_SRC"  "$STAGE_DIR/app_root/Applications/FretMIDI.app"

cat > "$STAGE_DIR/entitlements.plist" << 'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.device.audio-input</key>
    <true/>
</dict>
</plist>
PLIST

# Strip any AppleDouble / Finder metadata files before signing & packaging
if command -v dot_clean >/dev/null 2>&1; then
    dot_clean -m "$STAGE_DIR/vst3_root" "$STAGE_DIR/app_root" || true
fi
find "$STAGE_DIR/vst3_root" "$STAGE_DIR/app_root" \( -name '._*' -o -name '.DS_Store' \) -delete

# Ensure clean ad-hoc signature (+ audio-input entitlement on Standalone) inside staged payloads
codesign --force --deep --sign - "$STAGE_DIR/vst3_root/Library/Audio/Plug-Ins/VST3/FretMIDI.vst3"
codesign --force --deep --entitlements "$STAGE_DIR/entitlements.plist" --sign - "$STAGE_DIR/app_root/Applications/FretMIDI.app"

find "$STAGE_DIR/vst3_root" "$STAGE_DIR/app_root" \( -name '._*' -o -name '.DS_Store' \) -delete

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
<h1>Welcome to Felt — Neural Guitar &amp; Vocal Synth Instrument</h1>
<p>Plug any electric or acoustic guitar, or sing into a mic or wireless transmitter straight into your Mac — no hex pickup and no calibration required.</p>
<ul>
  <li><strong>Felt Standalone &amp; VST3 Plugin</strong> — Installs <code>FretMIDI.vst3</code> to <code>/Library/Audio/Plug-Ins/VST3/</code> (any VST3 DAW) and <code>FretMIDI.app</code> to <code>/Applications/</code> with 64-sample low-latency auto-config &amp; CoreMIDI MPE output</li>
  <li><strong>Guitar + Vocal Engine (Zero Extra Latency)</strong> — Runs our 3-Brain Parallel Neural Guitar Engine alongside a dedicated low-latency Harmonic-YIN Vocal Mode for expressive singing and humming with sub-cent pitch tracking</li>
  <li><strong>Polyphonic Soft Pitch Quantize (Off | Soft | Lock)</strong> — Per-string magnetic semitone pitch wells gently pull slight chord drift into concert pitch while keeping vibrato and bends fluid</li>
  <li><strong>Minimalist Effects &amp; Rhythmic Stereo Splicer</strong> — 1-click LED bypass toggles and precision faders across Warp, Filter, Shimmer, Drive, Delay, Reverb, and click-free Stereo Splicer (<em>1/8</em>, <em>1/16</em>, <em>sync</em>)</li>
  <li><strong>Multi-Layer Studio Synth Voices</strong> — Stack any combination of 5 24-voice MPE studio layers (<em>tape</em>, <em>bowed</em>, <em>organ</em>, <em>brass</em>, <em>glass</em>) with Warm Tape Saturation, Stereo Chorus, Delay, and Shimmer Space</li>
  <li><strong>Polyphonic In-Key Harmonizer (-12 to +14)</strong> — Zero-latency diatonic &amp; custom interval stacking (<em>Open Fifths</em>, <em>Velvet 9th</em>, <em>Triad</em>, <em>Oct Halo</em>) that follows per-string MPE bends automatically</li>
  <li><strong>Speaker-Safe Acoustic Bleed Cancellation</strong> — Built-in NLMS + spectral-gate bleed cancellation lets you play acoustic guitar or sing next to live speakers without howling or false triggers</li>
</ul>
</body>
</html>
HTML

cat > "$STAGE_DIR/distribution.xml" << 'XML'
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>Felt — Neural Guitar &amp; Vocal Synth Instrument (Standalone + VST3)</title>
    <welcome file="welcome.html" mime-type="text/html"/>
    <options customize="allow" require-scripts="false" hostArchitectures="arm64"/>
    <domains enable_anywhere="false" enable_currentUserHome="true" enable_localSystem="true"/>
    <choices-outline>
        <line choice="choice_vst3"/>
        <line choice="choice_app"/>
    </choices-outline>
    <choice id="choice_vst3" title="Felt VST3 Plugin" description="VST3 plugin for macOS DAWs featuring the 3-Brain Parallel Neural Guitar Engine, Harmonic-YIN Vocal Mode, Soft Pitch Quantize, Minimalist Effects + Stereo Splicer, Polyphonic In-Key Harmonizer, and Speaker-Safe Acoustic Bleed Cancellation." selected="true">
        <pkg-ref id="com.fretmidi.vst3"/>
    </choice>
    <choice id="choice_app" title="Felt Standalone App" description="Standalone macOS app with 64-sample low-latency auto-config, 3-Brain Neural Guitar + Vocal Tracking, Soft Pitch Quantize, 24-voice multi-layer studio synth voices, Stereo Splicer, Polyphonic In-Key Harmonizer, Speaker-Safe Acoustic Bleed Cancellation, and CoreMIDI MPE output." selected="true">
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

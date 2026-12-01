#include "PluginEditor.h"
#include "StandaloneBridge.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
// Flagship Boutique Obsidian, Cyan, Amber & Violet Studio Palette
const juce::Colour kBgTop        = juce::Colour(0xff0b0e14);
const juce::Colour kBgBottom     = juce::Colour(0xff07090e);
const juce::Colour kHeaderTop    = juce::Colour(0xff151b26);
const juce::Colour kHeaderBot    = juce::Colour(0xff0f131c);
const juce::Colour kCardBg       = juce::Colour(0xff131822);
const juce::Colour kCardBgDeep   = juce::Colour(0xff0e121a);
const juce::Colour kCardBorder   = juce::Colour(0xff242c3c);
const juce::Colour kCardHiEdge   = juce::Colour(0x1effffff);

const juce::Colour kAccentCyan   = juce::Colour(0xff2dd4bf);
const juce::Colour kAccentTeal   = juce::Colour(0xff0ea5e9);
const juce::Colour kAccentGreen  = juce::Colour(0xff34d399);
const juce::Colour kAccentAmber  = juce::Colour(0xfff59e0b);
const juce::Colour kAccentViolet = juce::Colour(0xffa78bfa);
const juce::Colour kAccentRed    = juce::Colour(0xfff43f5e);

const juce::Colour kTextMain     = juce::Colour(0xfff8fafc);
const juce::Colour kTextSoft     = juce::Colour(0xffcbd5e1);
const juce::Colour kTextMuted    = juce::Colour(0xff7b879a);

constexpr int kTuningOpenMidi[4][6] = {
    {40, 45, 50, 55, 59, 64},  // Standard (E2 A2 D3 G3 B3 E4)
    {38, 45, 50, 55, 59, 64},  // Drop D   (D2 A2 D3 G3 B3 E4)
    {39, 44, 49, 54, 58, 63},  // Eb Std   (Eb2 Ab2 Db3 Gb3 Bb3 Eb4)
    {36, 43, 48, 53, 57, 62},  // Drop C   (C2 G2 C3 F3 A3 D4)
};
const char* kTuningStringNames[4][6] = {
    {"E2", "A2", "D3", "G3", "B3", "E4"},
    {"D2", "A2", "D3", "G3", "B3", "E4"},
    {"Eb", "Ab", "Db", "Gb", "Bb", "Eb"},
    {"C2", "G2", "C3", "F3", "A3", "D4"},
};

struct PlacedFretNote {
    int strIdx{0};
    int fret{0};
    FretMIDIProcessor::VoiceUI voice;
};

// Exact minimum-cost 1-to-1 kinematic 6-string guitar chord solver (<=6! pruned, <1 us!)
// Guarantees collision-free ergonomic fingering for all 6-string open, barre, and alternate-tuning chords.
static std::vector<PlacedFretNote> solveSixStringFingering(
    const std::array<FretMIDIProcessor::VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES>& voices,
    const int openMidi[6],
    int numFrets,
    bool preferVoiceString = false) {
    std::vector<FretMIDIProcessor::VoiceUI> active;
    active.reserve(6);
    for (const auto& v : voices) {
        if (v.active) active.push_back(v);
    }
    const int n = static_cast<int>(active.size());
    if (n == 0) return {};

    // When Virtual Hexaphonic Neural String IDs are active (v8 / Hex MPE), honor valid non-colliding string assignments!
    if (preferVoiceString) {
        std::array<bool, 6> usedHex{};
        std::vector<PlacedFretNote> hexOut;
        hexOut.reserve(static_cast<size_t>(n));
        bool allValid = true;
        for (const auto& v : active) {
            int s = v.stringIndex;
            int f = (s >= 0 && s < 6) ? (v.midiNote - openMidi[s]) : -1;
            if (s >= 0 && s < 6 && !usedHex[static_cast<size_t>(s)] && f >= 0 && f <= numFrets) {
                usedHex[static_cast<size_t>(s)] = true;
                hexOut.push_back({s, f, v});
            } else {
                allValid = false;
                break;
            }
        }
        if (allValid && !hexOut.empty()) return hexOut;
    }

    // Sort ascending by pitch so low-to-high string monotonicity is natural
    std::sort(active.begin(), active.end(),
              [](const auto& a, const auto& b) { return a.midiNote < b.midiNote; });

    int bestCost = 1000000;
    std::array<int, 6> bestStr{-1, -1, -1, -1, -1, -1};
    std::array<int, 6> bestFret{};
    std::array<int, 6> curStr{};
    std::array<int, 6> curFret{};
    std::array<bool, 6> used{};

    auto dfs = [&](auto&& self, int idx, int fretCostSum, int minFret, int maxFret,
                   int prevStr, int invPen) -> void {
        if (fretCostSum + invPen >= bestCost) return;
        if (idx == n) {
            int spanCost = (maxFret >= minFret) ? (4 * (maxFret - minFret) + 3 * minFret) : 0;
            int total = fretCostSum + spanCost + invPen;
            if (total < bestCost) {
                bestCost = total;
                bestStr = curStr;
                bestFret = curFret;
            }
            return;
        }
        const int note = active[static_cast<size_t>(idx)].midiNote;
        for (int s = 0; s < 6; ++s) {
            if (used[static_cast<size_t>(s)]) continue;
            const int f = note - openMidi[s];
            if (f < 0 || f > numFrets) continue;
            used[static_cast<size_t>(s)] = true;
            curStr[static_cast<size_t>(idx)] = s;
            curFret[static_cast<size_t>(idx)] = f;
            const int fc = (f == 0) ? 0 : (f + (f > 12 ? 6 : 0));
            const int nMin = (f > 0) ? std::min(minFret, f) : minFret;
            const int nMax = (f > 0) ? std::max(maxFret, f) : maxFret;
            const int nInv = invPen + ((idx > 0 && s < prevStr) ? 8 : 0);
            self(self, idx + 1, fretCostSum + fc, nMin, nMax, s, nInv);
            used[static_cast<size_t>(s)] = false;
        }
    };
    dfs(dfs, 0, 0, 99, -1, -1, 0);

    std::vector<PlacedFretNote> out;
    out.reserve(static_cast<size_t>(n));
    if (bestCost < 1000000) {
        for (int i = 0; i < n; ++i) {
            out.push_back({bestStr[static_cast<size_t>(i)], bestFret[static_cast<size_t>(i)],
                           active[static_cast<size_t>(i)]});
        }
        return out;
    }

    // Smart partial-exact fallback if voicing is physically impossible on 6 strings (e.g. 2 notes < A2):
    // Keep as many notes as possible on their EXACT valid guitar frets, only clamping unplaceable notes!
    int bestFallbackCost = 10000000;
    std::array<int, 6> fbBestStr{-1, -1, -1, -1, -1, -1};
    std::array<int, 6> fbBestFret{};
    used.fill(false);
    auto dfsFallback = [&](auto&& self, int idx, int costSum, int minFret, int maxFret, int prevStr) -> void {
        if (costSum >= bestFallbackCost) return;
        if (idx == n) {
            int spanCost = (maxFret >= minFret) ? (4 * (maxFret - minFret) + 3 * minFret) : 0;
            int total = costSum + spanCost;
            if (total < bestFallbackCost) {
                bestFallbackCost = total;
                fbBestStr = curStr;
                fbBestFret = curFret;
            }
            return;
        }
        const int note = active[static_cast<size_t>(idx)].midiNote;
        for (int s = 0; s < 6; ++s) {
            if (used[static_cast<size_t>(s)]) continue;
            const int rawF = note - openMidi[s];
            const int f = std::clamp(rawF, 0, numFrets);
            const int outDist = std::abs(rawF - f);
            const int fc = (outDist > 0) ? (500 + 30 * outDist) : ((f == 0) ? 0 : (f + (f > 12 ? 6 : 0)));
            const int nMin = (outDist == 0 && f > 0) ? std::min(minFret, f) : minFret;
            const int nMax = (outDist == 0 && f > 0) ? std::max(maxFret, f) : maxFret;
            const int nInv = (idx > 0 && s < prevStr) ? 8 : 0;
            used[static_cast<size_t>(s)] = true;
            curStr[static_cast<size_t>(idx)] = s;
            curFret[static_cast<size_t>(idx)] = f;
            self(self, idx + 1, costSum + fc + nInv, nMin, nMax, s);
            used[static_cast<size_t>(s)] = false;
        }
    };
    dfsFallback(dfsFallback, 0, 0, 99, -1, -1);
    for (int i = 0; i < n; ++i) {
        out.push_back({fbBestStr[static_cast<size_t>(i)], fbBestFret[static_cast<size_t>(i)],
                       active[static_cast<size_t>(i)]});
    }
    return out;
}
const char* kPresetPillLabels[5] = {"MPE Poly", "Piano", "Lead", "Rock", "Lush Pad"};
const char* kPresetPillTips[5] = {
    "Ableton MPE Poly: 6-string chords with independent per-string pitch bends and pick brightness.",
    "Piano / Keys Snap: Quantized pitch with expressive velocity dynamics so guitar plays like a grand piano.",
    "Lead Shred Mono: Single-note solo tracking with instant voice steal, punchy attack, and tight bends.",
    "Tight Rock / Palm-Mute: Firmer noise gate, punchy velocity, and rock-solid pitch stability for tight riffs.",
    "Lush Pad + Expression: Sensitive tracking with continuous MPE brightness (CC74) and swell pressure."
};
const char* kOctaveLabels[5] = {"-2", "-1", "0", "+1", "+2"};
const char* kVelocityLabels[4] = {"Natural", "Expressive", "Punchy", "Fixed"};
const char* kKeyNames[12] = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};
const char* kScaleBadgeNames[8] = {"", "MAJ", "MIN", "PENT MAJ", "PENT MIN", "BLUES", "DORIAN", "MIXO"};

constexpr int kEditorWidth = 960;
constexpr int kSimpleHeight = 524;
constexpr int kAdvancedHeight = 716;
}  // namespace

// ============================================================================
// Custom Flagship Studio LookAndFeel
// ============================================================================
FretMIDILookAndFeel::FretMIDILookAndFeel() {
    setColour(juce::TooltipWindow::backgroundColourId, juce::Colour(0xff1c2332));
    setColour(juce::TooltipWindow::textColourId, kTextMain);
    setColour(juce::TooltipWindow::outlineColourId, kAccentCyan.withAlpha(0.55f));
    setColour(juce::PopupMenu::backgroundColourId, juce::Colour(0xff161c28));
    setColour(juce::PopupMenu::textColourId, kTextMain);
    setColour(juce::PopupMenu::highlightedBackgroundColourId, kAccentCyan.withAlpha(0.22f));
    setColour(juce::PopupMenu::highlightedTextColourId, kTextMain);
}

void FretMIDILookAndFeel::drawLinearSlider(juce::Graphics& g, int x, int y, int width, int height,
                                           float sliderPos, float /*minSliderPos*/, float /*maxSliderPos*/,
                                           juce::Slider::SliderStyle /*style*/, juce::Slider& slider) {
    const float cy = static_cast<float>(y) + static_cast<float>(height) * 0.5f;
    const float trackH = 6.0f;
    const float left = static_cast<float>(x) + 4.0f;
    const float right = static_cast<float>(x + width) - 4.0f;
    const float clampedPos = std::clamp(sliderPos, left, right);

    // Recessed dark track
    juce::Rectangle<float> trackRect(left, cy - trackH * 0.5f, right - left, trackH);
    g.setColour(juce::Colour(0xff090c12));
    g.fillRoundedRectangle(trackRect, trackH * 0.5f);
    g.setColour(kCardBorder.withAlpha(0.85f));
    g.drawRoundedRectangle(trackRect, trackH * 0.5f, 1.0f);

    // Luminous teal->cyan active fill
    if (clampedPos > left + 1.0f) {
        juce::Rectangle<float> fillRect(left, cy - trackH * 0.5f, clampedPos - left, trackH);
        juce::ColourGradient grad(kAccentTeal, left, cy, kAccentCyan, clampedPos, cy, false);
        g.setGradientFill(grad);
        g.fillRoundedRectangle(fillRect, trackH * 0.5f);
    }

    // Soft outer glow + frosted studio thumb
    const bool hover = slider.isMouseOverOrDragging();
    const float r = hover ? 8.0f : 7.0f;
    if (hover) {
        g.setColour(kAccentCyan.withAlpha(0.28f));
        g.fillEllipse(clampedPos - r - 3.5f, cy - r - 3.5f, (r + 3.5f) * 2.0f, (r + 3.5f) * 2.0f);
    }
    g.setColour(juce::Colour(0xff090c12));
    g.fillEllipse(clampedPos - r - 1.0f, cy - r - 1.0f, (r + 1.0f) * 2.0f, (r + 1.0f) * 2.0f);

    juce::ColourGradient thumbGrad(juce::Colour(0xffffffff), clampedPos, cy - r,
                                   juce::Colour(0xffcbd5e1), clampedPos, cy + r, false);
    g.setGradientFill(thumbGrad);
    g.fillEllipse(clampedPos - r, cy - r, r * 2.0f, r * 2.0f);

    g.setColour(kAccentCyan);
    g.fillEllipse(clampedPos - 2.3f, cy - 2.3f, 4.6f, 4.6f);
}

void FretMIDILookAndFeel::drawComboBox(juce::Graphics& g, int width, int height, bool isButtonDown,
                                       int /*buttonX*/, int /*buttonY*/, int /*buttonW*/, int /*buttonH*/,
                                       juce::ComboBox& box) {
    auto bounds = juce::Rectangle<float>(0.5f, 0.5f, static_cast<float>(width) - 1.0f,
                                         static_cast<float>(height) - 1.0f);
    const bool hover = box.isMouseOver() || isButtonDown;
    juce::ColourGradient bg(hover ? juce::Colour(0xff232a3a) : juce::Colour(0xff1a202e), 0.0f, 0.0f,
                            hover ? juce::Colour(0xff1b212e) : juce::Colour(0xff131722), 0.0f,
                            static_cast<float>(height), false);
    g.setGradientFill(bg);
    g.fillRoundedRectangle(bounds, 7.0f);

    g.setColour(hover ? kAccentCyan.withAlpha(0.65f) : kCardBorder);
    g.drawRoundedRectangle(bounds, 7.0f, 1.0f);

    juce::Path chev;
    const float cx = static_cast<float>(width) - 12.0f;
    const float cy = static_cast<float>(height) * 0.5f;
    chev.startNewSubPath(cx - 3.3f, cy - 1.5f);
    chev.lineTo(cx, cy + 2.1f);
    chev.lineTo(cx + 3.3f, cy - 1.5f);
    g.setColour(hover ? kAccentCyan : kTextMuted);
    g.strokePath(chev, juce::PathStrokeType(1.6f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
}

void FretMIDILookAndFeel::drawPopupMenuBackground(juce::Graphics& g, int width, int height) {
    auto bounds = juce::Rectangle<float>(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
    g.setColour(juce::Colour(0xff151a26));
    g.fillRoundedRectangle(bounds, 8.0f);
    g.setColour(kCardBorder.brighter(0.15f));
    g.drawRoundedRectangle(bounds.reduced(0.5f), 8.0f, 1.0f);
}

void FretMIDILookAndFeel::drawToggleButton(juce::Graphics& g, juce::ToggleButton& button,
                                           bool shouldDrawButtonAsHighlighted,
                                           bool /*shouldDrawButtonAsDown*/) {
    const bool on = button.getToggleState();
    const float h = static_cast<float>(button.getHeight());
    const float pillW = 34.0f;
    const float pillH = 18.0f;
    const float pillX = 2.0f;
    const float pillY = (h - pillH) * 0.5f;

    juce::Rectangle<float> pill(pillX, pillY, pillW, pillH);
    if (on) {
        juce::ColourGradient grad(kAccentTeal, pillX, pillY, kAccentCyan, pillX + pillW, pillY, false);
        g.setGradientFill(grad);
        g.fillRoundedRectangle(pill, pillH * 0.5f);
    } else {
        g.setColour(shouldDrawButtonAsHighlighted ? juce::Colour(0xff2a3244) : juce::Colour(0xff1c2230));
        g.fillRoundedRectangle(pill, pillH * 0.5f);
        g.setColour(kCardBorder.brighter(0.15f));
        g.drawRoundedRectangle(pill, pillH * 0.5f, 1.0f);
    }

    const float knobD = 12.5f;
    const float knobX = on ? (pillX + pillW - knobD - 2.8f) : (pillX + 2.8f);
    const float knobY = pillY + (pillH - knobD) * 0.5f;
    g.setColour(on ? juce::Colour(0xffffffff) : kTextSoft);
    g.fillEllipse(knobX, knobY, knobD, knobD);

    g.setColour(on ? kTextMain : (shouldDrawButtonAsHighlighted ? kTextMain : kTextSoft));
    g.setFont(juce::FontOptions(11.8f, on ? juce::Font::bold : juce::Font::plain));
    g.drawText(button.getButtonText(), static_cast<int>(pillX + pillW + 9.0f), 0,
               button.getWidth() - static_cast<int>(pillX + pillW + 10.0f), button.getHeight(),
               juce::Justification::centredLeft, true);
}

void FretMIDILookAndFeel::drawButtonBackground(juce::Graphics& g, juce::Button& button,
                                               const juce::Colour& backgroundColour,
                                               bool shouldDrawButtonAsHighlighted,
                                               bool shouldDrawButtonAsDown) {
    auto bounds = button.getLocalBounds().toFloat().reduced(0.5f);
    const float corner = std::min(bounds.getHeight() * 0.5f, 12.0f);
    auto base = backgroundColour;
    if (shouldDrawButtonAsDown) base = base.darker(0.15f);
    else if (shouldDrawButtonAsHighlighted) base = base.brighter(0.14f);

    g.setColour(base);
    g.fillRoundedRectangle(bounds, corner);

    const bool isAccent = button.getToggleState() || backgroundColour.getSaturation() > 0.35f;
    g.setColour(isAccent ? base.brighter(0.45f).withAlpha(0.78f)
                         : (shouldDrawButtonAsHighlighted ? kCardBorder.brighter(0.4f) : kCardBorder));
    g.drawRoundedRectangle(bounds, corner, 1.0f);
}

juce::Font FretMIDILookAndFeel::getTextButtonFont(juce::TextButton&, int /*buttonHeight*/) {
    return juce::Font(juce::FontOptions(11.2f, juce::Font::bold));
}

juce::Font FretMIDILookAndFeel::getComboBoxFont(juce::ComboBox&) {
    return juce::Font(juce::FontOptions(11.2f, juce::Font::plain));
}

// ============================================================================
// FretMIDI Flagship Boutique Studio Editor
// ============================================================================
FretMIDIEditor::FretMIDIEditor(FretMIDIProcessor& p)
    : AudioProcessorEditor(&p), proc(p), apvts(p.getAPVTS()) {
    setLookAndFeel(&lnf);
    setResizable(false, false);
    activePresetIdx = std::clamp(proc.getCurrentProgram(), 0, 4);

    // 5 One-Click Studio Preset Pills
    for (int i = 0; i < 5; ++i) {
        auto& btn = presetPills[static_cast<size_t>(i)];
        btn.setButtonText(kPresetPillLabels[i]);
        btn.setTooltip(kPresetPillTips[i]);
        btn.onClick = [this, i]() {
            activePresetIdx = i;
            proc.applyPreset(i);
            updatePresetPillStyles();
        };
        addAndMakeVisible(btn);
    }
    updatePresetPillStyles();

    // Header: Live/Studio Switch + 5-Sec Learn My Guitar + Mute Pro Tuner + Auto-Levels + Pro + All Off
    studioModeButton.setTooltip(
        "Live (0 ms) vs Studio (+12 ms): Live gives instant zero-delay feel for playing live; "
        "Studio adds an imperceptible 12 ms look-ahead (auto-compensated by Ableton!) for maximum chord & recording accuracy.");
    studioModeButton.onClick = [this]() {
        bool next = !proc.isStudioMode();
        proc.setStudioMode(next);
        cachedStudioMode = next;
        updateStudioModeButtonStyle();
        repaint();
    };
    addAndMakeVisible(studioModeButton);

    learnGuitarButton.setTooltip(
        "5-Second Learn My Guitar: pluck each open string once (E2 to E4) so FretMIDI learns your exact guitar's "
        "pickup balance and string tone. Saved automatically across sessions!");
    learnGuitarButton.onClick = [this]() {
        if (proc.isLearnGuitarActive()) {
            proc.cancelLearnGuitar();
            cachedLearnActive = false;
        } else {
            if (proc.isTunerMode()) {
                proc.setTunerMode(false);
                cachedTunerMode = false;
                updateTunerButtonStyle();
            }
            proc.startLearnGuitar();
            cachedLearnActive = true;
        }
        learnSkipButton.setVisible(cachedLearnActive);
        learnResetButton.setVisible(cachedLearnActive);
        updateLearnGuitarButtonStyle();
        repaint();
    };
    addAndMakeVisible(learnGuitarButton);

    learnSkipButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff1a202e));
    learnSkipButton.setColour(juce::TextButton::textColourOffId, kTextSoft);
    learnSkipButton.setTooltip("Skip this string (e.g. if using a custom tuning or broken string).");
    learnSkipButton.onClick = [this]() { proc.skipLearnGuitarString(); };
    addChildComponent(learnSkipButton);

    learnResetButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff2c1a24));
    learnResetButton.setColour(juce::TextButton::textColourOffId, juce::Colour(0xfffda4af));
    learnResetButton.setTooltip("Clear your saved guitar profile and return to the universal default model.");
    learnResetButton.onClick = [this]() {
        proc.resetGuitarProfile();
        proc.cancelLearnGuitar();
        cachedGuitarCalibrated = false;
        cachedLearnActive = false;
        learnSkipButton.setVisible(false);
        learnResetButton.setVisible(false);
        calSummaryToast = "Guitar profile reset to universal default";
        calToastTicksRemaining = 120;
        updateLearnGuitarButtonStyle();
        repaint();
    };
    addChildComponent(learnResetButton);

    tunerButton.setTooltip(
        "Built-In Mute Pro Chromatic Strobe Tuner: cleanly silences all MIDI notes while tuning "
        "with sub-cent neural + instantaneous-frequency accuracy.");
    tunerButton.onClick = [this]() {
        bool next = !proc.isTunerMode();
        if (next && proc.isLearnGuitarActive()) {
            proc.cancelLearnGuitar();
            cachedLearnActive = false;
            learnSkipButton.setVisible(false);
            learnResetButton.setVisible(false);
            updateLearnGuitarButtonStyle();
        }
        proc.setTunerMode(next);
        cachedTunerMode = next;
        updateTunerButtonStyle();
        repaint();
    };
    addAndMakeVisible(tunerButton);
    updateTunerButtonStyle();

    calibrateButton.setTooltip(
        "1-Click Guitar Auto-Calibrate: measures your exact pickup hum floor (1.5s) "
        "and playing level (2.5s) to auto-set Noise Gate & Input Gain with zero clipping.");
    calibrateButton.onClick = [this]() {
        auto ph = cachedCal.phase;
        if (ph == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
            ph == fretmidi::AutoCalibrator::Phase::PlayPrompt) {
            proc.cancelAutoCalibrate();
            calToastTicksRemaining = 0;
        } else {
            calSummaryToast.clear();
            calToastTicksRemaining = 0;
            proc.startAutoCalibrate();
        }
        updateCalibrateButtonStyle();
    };
    addAndMakeVisible(calibrateButton);
    updateCalibrateButtonStyle();

    advancedButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff1a202e));
    advancedButton.setColour(juce::TextButton::textColourOffId, kTextSoft);
    advancedButton.setTooltip("Show or hide pro MIDI, neck split, input profile, and pitch-bend settings.");
    advancedButton.onClick = [this]() {
        showAdvanced = !showAdvanced;
        updateAdvancedVisibility();
    };
    addAndMakeVisible(advancedButton);

    panicButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff3a1721));
    panicButton.setColour(juce::TextButton::textColourOffId, juce::Colour(0xfffda4af));
    panicButton.setTooltip("Stops all currently ringing or held MIDI notes immediately.");
    panicButton.onClick = [this]() {
        if (auto* hp = apvts.getParameter("sustainHold")) {
            hp->setValueNotifyingHost(0.0f);
        }
        proc.triggerPanic();
    };
    addAndMakeVisible(panicButton);

    audioSetupButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff13202a));
    audioSetupButton.setColour(juce::TextButton::buttonOnColourId, juce::Colour(0xff13202a));
    audioSetupButton.setColour(juce::TextButton::textColourOffId, kAccentCyan);
    audioSetupButton.setTooltip("Low-Latency CoreAudio Buffer - Click to open Audio/MIDI Device Settings");
    audioSetupButton.onClick = []() { fretmidi::standalone::openAudioSettings(); };
    addChildComponent(audioSetupButton);
    audioSetupButton.setVisible(fretmidi::standalone::isAvailable());

    auto styleSlider = [this](juce::Slider& sl, juce::Label& lbl, const juce::String& suffix) {
        sl.setSliderStyle(juce::Slider::LinearHorizontal);
        sl.setTextBoxStyle(juce::Slider::TextBoxRight, false, 58, 22);
        sl.setTextValueSuffix(suffix);
        sl.setColour(juce::Slider::textBoxTextColourId, kTextMain);
        sl.setColour(juce::Slider::textBoxBackgroundColourId, juce::Colour(0xff0b0e15));
        sl.setColour(juce::Slider::textBoxOutlineColourId, kCardBorder);
        addAndMakeVisible(sl);

        lbl.setFont(juce::FontOptions(9.5f, juce::Font::bold));
        lbl.setColour(juce::Label::textColourId, kTextMuted);
        lbl.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(lbl);
    };

    auto styleLabelVisible = [this](juce::Label& lbl) {
        lbl.setFont(juce::FontOptions(9.5f, juce::Font::bold));
        lbl.setColour(juce::Label::textColourId, kTextMuted);
        lbl.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(lbl);
    };

    auto styleCombo = [this](juce::ComboBox& cb, juce::Label& lbl, const juce::StringArray& items) {
        for (int i = 0; i < items.size(); ++i) cb.addItem(items[i], i + 1);
        cb.setColour(juce::ComboBox::textColourId, kTextMain);
        addChildComponent(cb);

        lbl.setFont(juce::FontOptions(9.3f, juce::Font::bold));
        lbl.setColour(juce::Label::textColourId, kTextMuted);
        lbl.setJustificationType(juce::Justification::centredLeft);
        addChildComponent(lbl);
    };

    // Row 1 Simple Controls
    styleSlider(inputGainSlider, gainLabel, " dB");
    styleSlider(gateSlider, gateLabel, " dB");
    styleSlider(sensSlider, sensLabel, "");
    static constexpr const char* kSynthLabels[5] = {"Rhodes", "Pad", "Bass", "Vangelis", "Cat"};
    static constexpr const char* kSynthTips[5] = {
        "Warm Rhodes: classic FM electric piano bell tines + stereo auto-pan.",
        "Lush Pad: 3-osc analog pad modulated by Slide CC74 & MPE Pressure.",
        "Sub Bass: deep octave-down analog bass foundation.",
        "Vangelis CS-80: sweeping Blade Runner resonant synth brass + hall shimmer.",
        "Ethereal Cat: heavenly musical feline meows + +12st angelic shimmer halo!"
    };
    for (int i = 0; i < 5; ++i) {
        auto& sb = synthPills[static_cast<size_t>(i)];
        sb.setButtonText(kSynthLabels[i]);
        sb.setClickingTogglesState(true);
        sb.setTooltip(juce::String(kSynthTips[i]) + " (Click multiple synths to layer at once!)");
        addAndMakeVisible(sb);
    }
    styleLabelVisible(synthLabel);
    addAndMakeVisible(dryThruButton);

    // Row 2 Simple Musical Performance Controls
    styleLabelVisible(octaveLabel);
    styleLabelVisible(velocityLabel);
    styleLabelVisible(bassOctLabel);
    styleLabelVisible(holdLabel);
    styleLabelVisible(timbreMiniLabel);

    for (int i = 0; i < 5; ++i) {
        auto& b = octavePills[static_cast<size_t>(i)];
        b.setButtonText(kOctaveLabels[i]);
        b.setTooltip("Instant Octave Transpose (" + juce::String(kOctaveLabels[i]) +
                     " oct): -1/-2 turns guitar into sub-bass; +1/+2 unlocks lush high synth leads. Safe to change mid-note!");
        b.onClick = [this, i]() {
            if (auto* param = apvts.getParameter("octaveShift")) {
                param->setValueNotifyingHost(param->convertTo0to1(static_cast<float>(i)));
            }
            cachedOctaveIdx = i;
            updatePerformancePillStyles();
        };
        addAndMakeVisible(b);
    }

    for (int i = 0; i < 4; ++i) {
        auto& b = velocityPills[static_cast<size_t>(i)];
        b.setButtonText(kVelocityLabels[i]);
        b.onClick = [this, i]() {
            if (auto* param = apvts.getParameter("velocityMode")) {
                param->setValueNotifyingHost(param->convertTo0to1(static_cast<float>(i)));
            }
            cachedVelocityIdx = i;
            updatePerformancePillStyles();
        };
        addAndMakeVisible(b);
    }
    velocityPills[0].setTooltip("Natural: Balanced studio guitar-to-MIDI velocity response.");
    velocityPills[1].setTooltip("Expressive: Wide dynamic range for pianos & soft fingerpicking.");
    velocityPills[2].setTooltip("Punchy: Hot, compressed velocity curve for synth leads & basslines.");
    velocityPills[3].setTooltip("Fixed (100): Even velocity across every note for organs, arps & pads.");

    bassOctButton.setTooltip(
        "Piano-Hand Sub-Bass Doubler (MPE Ch 8): automatically doubles ONLY the lowest sounding note "
        "one octave below (-12 st) for instant massive piano left-hand / bass-synth foundations!");
    bassOctButton.onClick = [this]() {
        if (auto* param = apvts.getParameter("bassOctave")) {
            bool cur = param->getValue() > 0.5f;
            param->setValueNotifyingHost(cur ? 0.0f : 1.0f);
            cachedBassOctEnabled = !cur;
        }
        updatePerformancePillStyles();
    };
    addAndMakeVisible(bassOctButton);

    holdButton.setTooltip(
        "Smart Chord Freeze / Sustain Hold (also controlled by any MIDI CC64 sustain pedal!). "
        "Strumming a new 3+ note chord automatically swaps the frozen chord cleanly.");
    holdButton.onClick = [this]() {
        if (auto* param = apvts.getParameter("sustainHold")) {
            bool cur = param->getValue() > 0.5f;
            param->setValueNotifyingHost(cur ? 0.0f : 1.0f);
        }
        updatePerformancePillStyles();
    };
    addAndMakeVisible(holdButton);

    // Advanced Pro Controls (hidden by default)
    styleCombo(modeBox, modeLabel, {"Poly (6 Strings)", "Mono (Lead)"});
    styleCombo(tuningBox, tuningLabel, {"Standard (E2)", "Drop D (D2)", "Eb (Eb2)", "Drop C (C2)"});
    styleCombo(splitZoneBox, splitZoneLabel, {"Full Neck", "Bass <= D3", "Upper >= G3"});
    styleCombo(inputProfileBox, inputProfileLabel, {"Clean DI", "Crunch / Drive", "Acoustic"});
    styleCombo(bendModeBox, bendModeLabel, {"Off (Quantized)", "Standard MIDI", "MPE (Ableton)"});
    styleCombo(bendRangeBox, bendRangeLabel, {"+/- 2 st", "+/- 12 st", "+/- 48 st (MPE)"});
    styleCombo(deadzoneBox, deadzoneLabel, {"Off (Raw)", "Tight (12 ct)", "Smart (18 ct)", "Firm (25 ct)"});

    juce::StringArray chItems;
    for (int ch = 1; ch <= 16; ++ch) chItems.add("Ch " + juce::String(ch));
    styleCombo(midiChannelBox, midiChannelLabel, chItems);

    styleCombo(scaleTypeBox, scaleTypeLabel,
               {"Off (Chromatic)", "Major", "Minor", "Pent Maj", "Pent Min", "Blues", "Dorian", "Mixolydian"});
    styleCombo(scaleRootBox, scaleRootLabel,
               {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"});
    styleCombo(pressureModeBox, pressureModeLabel, {"Off", "Dynamics", "Bow Swell"});

    addChildComponent(timbreButton);
    addChildComponent(hexMpeButton);
    addChildComponent(virtualMpeButton);

    // Virtual Hexaphonic Per-String Split/Mute Matrix (6 clickable pills + 1-click Bass/Pad split)
    for (int s = 0; s < 6; ++s) {
        auto& btn = stringModePills[static_cast<size_t>(s)];
        btn.setTooltip("Click to cycle this physical string: Normal (0) -> Sub-Bass (-1 Oct) -> High (+1 Oct) -> Mute.");
        btn.onClick = [this, s]() {
            const juce::String pid = "strMode" + juce::String(s);
            if (auto* param = apvts.getParameter(pid)) {
                int cur = std::clamp(static_cast<int>(*apvts.getRawParameterValue(pid)), 0, 3);
                int next = (cur + 1) % 4;
                param->setValueNotifyingHost(param->convertTo0to1(static_cast<float>(next)));
                cachedStrModes[static_cast<size_t>(s)] = next;
                updateStringMatrixStyles();
                repaint();
            }
        };
        addChildComponent(btn);
    }
    bassPadSplitButton.setTooltip(
        "1-Click Virtual Hex Split: toggles Low E/A strings to -1 Oct Sub-Bass + D/G/B/E to Normal (vs All Normal).");
    bassPadSplitButton.onClick = [this]() {
        const bool isSplitNow = (cachedStrModes[0] == 1 && cachedStrModes[1] == 1 &&
                                 cachedStrModes[2] == 0 && cachedStrModes[3] == 0 &&
                                 cachedStrModes[4] == 0 && cachedStrModes[5] == 0);
        for (int s = 0; s < 6; ++s) {
            const int target = isSplitNow ? 0 : ((s <= 1) ? 1 : 0);
            const juce::String pid = "strMode" + juce::String(s);
            if (auto* param = apvts.getParameter(pid)) {
                param->setValueNotifyingHost(param->convertTo0to1(static_cast<float>(target)));
            }
            cachedStrModes[static_cast<size_t>(s)] = target;
        }
        updateStringMatrixStyles();
        repaint();
    };
    addChildComponent(bassPadSplitButton);

    // Plain-English tooltips
    inputGainSlider.setTooltip("Boosts or trims your guitar level into the tracker - aim for the cyan Sweet Spot without clipping, or click Calibrate.");
    gateSlider.setTooltip("Ignores quiet pickup hum below the amber needle on the Guitar Input meter.");
    sensSlider.setTooltip("Left = stricter & cleaner; Right = catches softer picking and hammer-ons.");
    dryThruButton.setTooltip("Blend your raw guitar audio with the synth (off = hear only Ableton's synth).");
    modeBox.setTooltip("Poly tracks full 6-string chords; Mono tracks one note at a time for fast leads.");
    tuningBox.setTooltip("Match your guitar's lowest string so sub-guitar thumps are ignored.");
    splitZoneBox.setTooltip("Restrict MIDI output to Bass strings (<= D3) or Upper strings (>= G3) for instant split guitar+synth rigs.");
    inputProfileBox.setTooltip("Optimizes ghost-harmonic & decay gating for Clean DI, Crunch/Overdrive pedals, or Acoustic piezo pickups.");
    bendModeBox.setTooltip("Off snaps cleanly to piano notes; Standard bends globally; MPE bends each string independently.");
    bendRangeBox.setTooltip("Match your synth's pitch-bend range (+/- 48 st for Ableton Drift, Wavetable, and Meld).");
    deadzoneBox.setTooltip("Filters out tiny accidental finger wobble so chords stay in tune while intentional bends still glide.");
    midiChannelBox.setTooltip("MIDI channel for Standard MIDI mode (MPE automatically uses channels 2-7).");
    scaleTypeBox.setTooltip("Zero-Latency Scale / Key Lock: snaps every outgoing note cleanly into key with zero stuck notes.");
    scaleRootBox.setTooltip("Root key for Scale Lock (C..B).");
    pressureModeBox.setTooltip("MPE Aftertouch: Dynamics tracks sustain loudness; Bow Swell ramps 0->127 over 180ms for orchestral pads!");
    timbreButton.setTooltip("MPE Slide (CC74): picking near the bridge sounds brighter; picking over the neck sounds warmer.");
    hexMpeButton.setTooltip("Virtual Hexaphonic MPE: pins each physical string E2..E4 to its own dedicated MPE channel (Ch 2..7), like a hardware hex pickup!");
    virtualMpeButton.setTooltip("Exposes the native 'FretMIDI MPE Out' CoreMIDI port so Ableton receives true 6-string MPE.");

    // APVTS Attachments
    gainAtt = std::make_unique<SliderAtt>(apvts, "inputGainDb", inputGainSlider);
    gateAtt = std::make_unique<SliderAtt>(apvts, "noiseGateDb", gateSlider);
    sensAtt = std::make_unique<SliderAtt>(apvts, "sensitivity", sensSlider);
    static constexpr const char* kSynthParamIds[5] = {
        "synthRhodes", "synthPad", "synthBass", "synthVangelis", "synthCat"
    };
    for (int i = 0; i < 5; ++i) {
        synthLayerAtt[static_cast<size_t>(i)] =
            std::make_unique<ButtonAtt>(apvts, kSynthParamIds[i], synthPills[static_cast<size_t>(i)]);
    }
    dryThruAtt = std::make_unique<ButtonAtt>(apvts, "dryThru", dryThruButton);

    modeAtt = std::make_unique<ComboAtt>(apvts, "trackingMode", modeBox);
    tuningAtt = std::make_unique<ComboAtt>(apvts, "tuningRange", tuningBox);
    splitZoneAtt = std::make_unique<ComboAtt>(apvts, "splitZone", splitZoneBox);
    inputProfileAtt = std::make_unique<ComboAtt>(apvts, "inputProfile", inputProfileBox);
    bendModeAtt = std::make_unique<ComboAtt>(apvts, "bendMode", bendModeBox);
    bendRangeAtt = std::make_unique<ComboAtt>(apvts, "bendRange", bendRangeBox);
    deadzoneAtt = std::make_unique<ComboAtt>(apvts, "bendDeadzone", deadzoneBox);
    midiChannelAtt = std::make_unique<ComboAtt>(apvts, "midiChannel", midiChannelBox);
    scaleTypeAtt = std::make_unique<ComboAtt>(apvts, "scaleType", scaleTypeBox);
    scaleRootAtt = std::make_unique<ComboAtt>(apvts, "scaleRoot", scaleRootBox);
    pressureModeAtt = std::make_unique<ComboAtt>(apvts, "emitPressure", pressureModeBox);

    timbreAtt = std::make_unique<ButtonAtt>(apvts, "emitTimbre", timbreButton);
    hexMpeAtt = std::make_unique<ButtonAtt>(apvts, "hexStringMpe", hexMpeButton);
    virtualMpeAtt = std::make_unique<ButtonAtt>(apvts, "virtualMpeOut", virtualMpeButton);

    cachedOctaveIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("octaveShift")), 0, 4);
    cachedVelocityIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("velocityMode")), 0, 3);
    cachedBassOctEnabled = (*apvts.getRawParameterValue("bassOctave") > 0.5f);
    cachedSynthMask = 0u;
    for (int i = 0; i < 5; ++i) {
        if (*apvts.getRawParameterValue(kSynthParamIds[i]) > 0.5f) {
            cachedSynthMask |= (1u << static_cast<unsigned>(i));
        }
    }
    cachedTuningIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 3);
    cachedScaleType = std::clamp(static_cast<int>(*apvts.getRawParameterValue("scaleType")), 0, 7);
    cachedScaleRoot = std::clamp(static_cast<int>(*apvts.getRawParameterValue("scaleRoot")), 0, 11);
    cachedTunerMode = proc.isTunerMode();
    cachedStudioMode = proc.isStudioMode();
    cachedLearnActive = proc.isLearnGuitarActive();
    cachedGuitarCalibrated = proc.isGuitarProfileCalibrated();
    cachedLearn = proc.getLearnGuitarSnapshot();
    learnSkipButton.setVisible(cachedLearnActive);
    learnResetButton.setVisible(cachedLearnActive);
    for (int s = 0; s < 6; ++s) {
        cachedStrModes[static_cast<size_t>(s)] =
            std::clamp(static_cast<int>(*apvts.getRawParameterValue("strMode" + juce::String(s))), 0, 3);
    }
    updatePerformancePillStyles();
    updateStudioModeButtonStyle();
    updateLearnGuitarButtonStyle();
    updateTunerButtonStyle();
    updateStringMatrixStyles();
    updateAdvancedVisibility();
    startTimerHz(30);
}

FretMIDIEditor::~FretMIDIEditor() {
    stopTimer();
    if (proc.isTunerMode()) {
        proc.setTunerMode(false);
    }
    if (proc.isLearnGuitarActive()) {
        proc.cancelLearnGuitar();
    }
    auto ph = proc.getCalibrationTelemetry().phase;
    if (ph == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
        ph == fretmidi::AutoCalibrator::Phase::PlayPrompt) {
        proc.cancelAutoCalibrate();
    }
    setLookAndFeel(nullptr);
}

void FretMIDIEditor::updatePresetPillStyles() {
    for (int i = 0; i < 5; ++i) {
        auto& btn = presetPills[static_cast<size_t>(i)];
        const bool sel = (i == activePresetIdx);
        const auto bg = sel ? kAccentCyan.withAlpha(0.24f) : juce::Colour(0xff171c28);
        const auto fg = sel ? kAccentCyan : kTextSoft;
        btn.setToggleState(sel, juce::dontSendNotification);
        btn.setColour(juce::TextButton::buttonColourId, bg);
        btn.setColour(juce::TextButton::buttonOnColourId, bg);
        btn.setColour(juce::TextButton::textColourOffId, fg);
        btn.setColour(juce::TextButton::textColourOnId, fg);
    }
}

void FretMIDIEditor::updatePerformancePillStyles() {
    for (int i = 0; i < 5; ++i) {
        auto& btn = octavePills[static_cast<size_t>(i)];
        const bool sel = (i == cachedOctaveIdx);
        const bool shifted = sel && (i != 2);
        const auto bg = shifted ? kAccentAmber.withAlpha(0.24f)
                                : (sel ? kAccentCyan.withAlpha(0.22f) : juce::Colour(0xff151b26));
        const auto fg = shifted ? kAccentAmber : (sel ? kAccentCyan : kTextMuted);
        btn.setToggleState(sel, juce::dontSendNotification);
        btn.setColour(juce::TextButton::buttonColourId, bg);
        btn.setColour(juce::TextButton::buttonOnColourId, bg);
        btn.setColour(juce::TextButton::textColourOffId, fg);
        btn.setColour(juce::TextButton::textColourOnId, fg);
    }

    for (int i = 0; i < 4; ++i) {
        auto& btn = velocityPills[static_cast<size_t>(i)];
        const bool sel = (i == cachedVelocityIdx);
        const auto bg = sel ? kAccentTeal.withAlpha(0.24f) : juce::Colour(0xff151b26);
        const auto fg = sel ? kAccentCyan : kTextMuted;
        btn.setToggleState(sel, juce::dontSendNotification);
        btn.setColour(juce::TextButton::buttonColourId, bg);
        btn.setColour(juce::TextButton::buttonOnColourId, bg);
        btn.setColour(juce::TextButton::textColourOffId, fg);
        btn.setColour(juce::TextButton::textColourOnId, fg);
    }

    const bool bassOn = cachedBassOctEnabled;
    const bool bassActive = bassOn && cachedBassOct.active;
    const auto bBg = bassActive ? kAccentAmber.withAlpha(0.30f)
                                : (bassOn ? kAccentCyan.withAlpha(0.24f) : juce::Colour(0xff171c28));
    const auto bFg = bassActive ? kAccentAmber : (bassOn ? kAccentCyan : kTextSoft);
    bassOctButton.setToggleState(bassOn, juce::dontSendNotification);
    bassOctButton.setButtonText(bassActive ? ("SUB " + midiToNoteName(cachedBassOct.emittedMidiNote))
                                           : (bassOn ? "BASS -1 ON" : "BASS -1"));
    bassOctButton.setColour(juce::TextButton::buttonColourId, bBg);
    bassOctButton.setColour(juce::TextButton::buttonOnColourId, bBg);
    bassOctButton.setColour(juce::TextButton::textColourOffId, bFg);
    bassOctButton.setColour(juce::TextButton::textColourOnId, bFg);

    const bool holdOn = cachedSustainActive || (*apvts.getRawParameterValue("sustainHold") > 0.5f);
    const auto hBg = holdOn ? kAccentViolet.withAlpha(0.28f) : juce::Colour(0xff171c28);
    const auto hFg = holdOn ? juce::Colour(0xffede9fe) : kTextSoft;
    holdButton.setToggleState(holdOn, juce::dontSendNotification);
    holdButton.setButtonText(holdOn ? juce::String::fromUTF8("HOLDING \xc2\xb7 CC64") : "HOLD (CC64)");
    holdButton.setColour(juce::TextButton::buttonColourId, hBg);
    holdButton.setColour(juce::TextButton::buttonOnColourId, hBg);
    holdButton.setColour(juce::TextButton::textColourOffId, hFg);
    holdButton.setColour(juce::TextButton::textColourOnId, hFg);

    for (int i = 0; i < 5; ++i) {
        auto& sb = synthPills[static_cast<size_t>(i)];
        const bool on = (cachedSynthMask & (1u << static_cast<unsigned>(i))) != 0u;
        const juce::Colour accent = (i == 3) ? kAccentAmber
                                  : (i == 4) ? juce::Colour(0xfff472b6)
                                             : kAccentCyan;
        const auto sBg = on ? accent.withAlpha(0.26f) : juce::Colour(0xff151b26);
        const auto sFg = on ? accent : kTextSoft;
        sb.setToggleState(on, juce::dontSendNotification);
        sb.setColour(juce::TextButton::buttonColourId, sBg);
        sb.setColour(juce::TextButton::buttonOnColourId, sBg);
        sb.setColour(juce::TextButton::textColourOffId, sFg);
        sb.setColour(juce::TextButton::textColourOnId, sFg);
    }
}

void FretMIDIEditor::updateStudioModeButtonStyle() {
    const bool on = cachedStudioMode;
    const auto bg = on ? kAccentViolet.withAlpha(0.30f) : juce::Colour(0xff18222e);
    const auto fg = on ? juce::Colour(0xffede9fe) : kAccentCyan;
    studioModeButton.setToggleState(on, juce::dontSendNotification);
    studioModeButton.setButtonText(on ? "Studio" : "Live");
    studioModeButton.setColour(juce::TextButton::buttonColourId, bg);
    studioModeButton.setColour(juce::TextButton::buttonOnColourId, bg);
    studioModeButton.setColour(juce::TextButton::textColourOffId, fg);
    studioModeButton.setColour(juce::TextButton::textColourOnId, fg);
}

void FretMIDIEditor::updateLearnGuitarButtonStyle() {
    const bool active = cachedLearnActive;
    const bool cal = cachedGuitarCalibrated;
    const auto bg = active ? kAccentAmber.withAlpha(0.30f)
                           : (cal ? kAccentGreen.withAlpha(0.24f) : kAccentCyan.withAlpha(0.16f));
    const auto fg = active ? kAccentAmber : (cal ? kAccentGreen : kAccentCyan);
    learnGuitarButton.setToggleState(active || cal, juce::dontSendNotification);
    learnGuitarButton.setButtonText(active ? "Cancel" : (cal ? "My Guitar" : "Learn"));
    learnGuitarButton.setColour(juce::TextButton::buttonColourId, bg);
    learnGuitarButton.setColour(juce::TextButton::buttonOnColourId, bg);
    learnGuitarButton.setColour(juce::TextButton::textColourOffId, fg);
    learnGuitarButton.setColour(juce::TextButton::textColourOnId, fg);
}

void FretMIDIEditor::updateTunerButtonStyle() {
    const bool on = cachedTunerMode;
    const auto bg = on ? kAccentAmber.withAlpha(0.30f) : juce::Colour(0xff1a202e);
    const auto fg = on ? kAccentAmber : kTextSoft;
    tunerButton.setToggleState(on, juce::dontSendNotification);
    tunerButton.setButtonText(on ? "Tuning" : "Tuner");
    tunerButton.setColour(juce::TextButton::buttonColourId, bg);
    tunerButton.setColour(juce::TextButton::buttonOnColourId, bg);
    tunerButton.setColour(juce::TextButton::textColourOffId, fg);
    tunerButton.setColour(juce::TextButton::textColourOnId, fg);
}

void FretMIDIEditor::updateStringMatrixStyles() {
    static constexpr const char* kModeTags[4] = {"0", "-1", "+1", "MUTE"};
    const int tIdx = std::clamp(cachedTuningIdx, 0, 3);
    for (int s = 0; s < 6; ++s) {
        auto& btn = stringModePills[static_cast<size_t>(s)];
        const int m = std::clamp(cachedStrModes[static_cast<size_t>(s)], 0, 3);
        const juce::String lbl = juce::String(kTuningStringNames[tIdx][s])
                               + juce::String::fromUTF8(" \xc2\xb7 ")
                               + juce::String(kModeTags[m]);
        btn.setButtonText(lbl);
        btn.setToggleState(m != 0, juce::dontSendNotification);
        juce::Colour bg = juce::Colour(0xff171c28);
        juce::Colour fg = kTextSoft;
        if (m == 1) { bg = kAccentAmber.withAlpha(0.26f); fg = kAccentAmber; }
        else if (m == 2) { bg = kAccentCyan.withAlpha(0.24f); fg = kAccentCyan; }
        else if (m == 3) { bg = kAccentRed.withAlpha(0.24f); fg = juce::Colour(0xfffda4af); }
        btn.setColour(juce::TextButton::buttonColourId, bg);
        btn.setColour(juce::TextButton::buttonOnColourId, bg);
        btn.setColour(juce::TextButton::textColourOffId, fg);
        btn.setColour(juce::TextButton::textColourOnId, fg);
    }

    const bool isSplitNow = (cachedStrModes[0] == 1 && cachedStrModes[1] == 1 &&
                             cachedStrModes[2] == 0 && cachedStrModes[3] == 0 &&
                             cachedStrModes[4] == 0 && cachedStrModes[5] == 0);
    const auto spBg = isSplitNow ? kAccentTeal.withAlpha(0.26f) : juce::Colour(0xff1a202e);
    const auto spFg = isSplitNow ? kAccentCyan : kTextSoft;
    bassPadSplitButton.setToggleState(isSplitNow, juce::dontSendNotification);
    bassPadSplitButton.setButtonText(isSplitNow ? "All Norm" : "Bass/Pad");
    bassPadSplitButton.setColour(juce::TextButton::buttonColourId, spBg);
    bassPadSplitButton.setColour(juce::TextButton::buttonOnColourId, spBg);
    bassPadSplitButton.setColour(juce::TextButton::textColourOffId, spFg);
    bassPadSplitButton.setColour(juce::TextButton::textColourOnId, spFg);
}

void FretMIDIEditor::updateCalibrateButtonStyle() {
    const bool running = (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
                          cachedCal.phase == fretmidi::AutoCalibrator::Phase::PlayPrompt);
    const auto bg = running ? kAccentAmber.withAlpha(0.28f) : juce::Colour(0xff1a202e);
    const auto fg = running ? kAccentAmber : kTextSoft;
    calibrateButton.setButtonText(running ? "Cancel" : "Levels");
    calibrateButton.setToggleState(running, juce::dontSendNotification);
    calibrateButton.setColour(juce::TextButton::buttonColourId, bg);
    calibrateButton.setColour(juce::TextButton::buttonOnColourId, bg);
    calibrateButton.setColour(juce::TextButton::textColourOffId, fg);
    calibrateButton.setColour(juce::TextButton::textColourOnId, fg);
}

void FretMIDIEditor::updateAdvancedVisibility() {
    const auto bg = showAdvanced ? kAccentTeal.withAlpha(0.22f) : juce::Colour(0xff1a202e);
    const auto fg = showAdvanced ? kAccentCyan : kTextSoft;
    advancedButton.setButtonText(showAdvanced ? "Pro -" : "Pro +");
    advancedButton.setToggleState(showAdvanced, juce::dontSendNotification);
    advancedButton.setColour(juce::TextButton::buttonColourId, bg);
    advancedButton.setColour(juce::TextButton::buttonOnColourId, bg);
    advancedButton.setColour(juce::TextButton::textColourOffId, fg);
    advancedButton.setColour(juce::TextButton::textColourOnId, fg);

    for (juce::Component* c : std::initializer_list<juce::Component*>{
             &modeBox, &tuningBox, &splitZoneBox, &inputProfileBox,
             &bendModeBox, &bendRangeBox, &deadzoneBox, &midiChannelBox,
             &scaleTypeBox, &scaleRootBox, &pressureModeBox,
             &modeLabel, &tuningLabel, &splitZoneLabel, &inputProfileLabel,
             &bendModeLabel, &bendRangeLabel, &deadzoneLabel, &midiChannelLabel,
             &scaleTypeLabel, &scaleRootLabel, &pressureModeLabel,
             &timbreButton, &hexMpeButton, &virtualMpeButton, &bassPadSplitButton}) {
        c->setVisible(showAdvanced);
    }
    for (auto& sp : stringModePills) sp.setVisible(showAdvanced);
    setSize(kEditorWidth, showAdvanced ? kAdvancedHeight : kSimpleHeight);
    resized();
    repaint();
}

void FretMIDIEditor::syncForSnapshot(bool expandAdvanced) {
    showAdvanced = expandAdvanced;
    updateAdvancedVisibility();
    timerCallback();
}

void FretMIDIEditor::timerCallback() {
    cachedVoices = proc.getVoiceTelemetry();
    cachedTuner = proc.getTunerTelemetry();
    const auto prevBass = cachedBassOct;
    cachedBassOct = proc.getBassOctaveTelemetry();
    cachedRms = proc.getInputRms();
    cachedPeak = proc.getInputPeak();
    cachedCpu = proc.getCpuLoadPercent();
    cachedBrightness = proc.getBrightnessNorm();
    proc.resetInputPeak();

    if (fretmidi::standalone::isAvailable()) {
        const int buf = fretmidi::standalone::getCurrentBufferSize();
        if (buf > 0 && buf != cachedStandaloneBuf) {
            cachedStandaloneBuf = buf;
            const double sr = std::max(1000.0, fretmidi::standalone::getCurrentSampleRate());
            const double ioMs = 1000.0 * static_cast<double>(buf) / sr;
            audioSetupButton.setButtonText(juce::String(buf) + " smp");
            audioSetupButton.setTooltip(juce::String::formatted("%d samples (%.1f ms I/O) - Click for Audio/MIDI Settings", buf, ioMs));
        }
        if (!audioSetupButton.isVisible()) audioSetupButton.setVisible(true);
    }

    const bool tunerOn = proc.isTunerMode();
    if (tunerOn != cachedTunerMode) {
        cachedTunerMode = tunerOn;
        updateTunerButtonStyle();
    }
    const bool studioOn = proc.isStudioMode();
    if (studioOn != cachedStudioMode) {
        cachedStudioMode = studioOn;
        updateStudioModeButtonStyle();
    }
    if (proc.pollAndPersistCompletedGuitarProfile()) {
        calSummaryToast = juce::String::fromUTF8("My Guitar learned \xc2\xb7 6-string profile saved!");
        calToastTicksRemaining = 180;
    }
    cachedLearn = proc.getLearnGuitarSnapshot();
    const bool learnActiveNow = proc.isLearnGuitarActive();
    const bool guitarCalNow = proc.isGuitarProfileCalibrated();
    if (learnActiveNow != cachedLearnActive || guitarCalNow != cachedGuitarCalibrated) {
        cachedLearnActive = learnActiveNow;
        cachedGuitarCalibrated = guitarCalNow;
        learnSkipButton.setVisible(cachedLearnActive);
        learnResetButton.setVisible(cachedLearnActive);
        updateLearnGuitarButtonStyle();
    }
    if (cachedTunerMode && cachedTuner.detected && std::abs(cachedTuner.cents) > 3.0f) {
        strobePhase += std::clamp(cachedTuner.cents * 0.045f, -1.6f, 1.6f);
        if (strobePhase > 100.0f) strobePhase -= 100.0f;
        if (strobePhase < -100.0f) strobePhase += 100.0f;
    }

    // Poll lock-free Auto-Calibrate telemetry & apply completed parameters safely on message thread!
    auto prevPhase = cachedCal.phase;
    cachedCal = proc.getCalibrationTelemetry();
    fretmidi::AutoCalibrator::Telemetry doneRes{};
    if (proc.consumeCalibrationResult(doneRes)) {
        if (auto* gParam = apvts.getParameter("inputGainDb")) {
            gParam->setValueNotifyingHost(gParam->convertTo0to1(doneRes.recommendedGainDb));
        }
        if (auto* nParam = apvts.getParameter("noiseGateDb")) {
            nParam->setValueNotifyingHost(nParam->convertTo0to1(doneRes.recommendedGateDb));
        }
        const char* pickupTag = (doneRes.avgBrightness > 0.62f) ? "Single-Coil"
                              : (doneRes.avgBrightness < 0.36f) ? "Humbucker"
                                                                : "Balanced DI";
        if (doneRes.signalDetected) {
            calSummaryToast = juce::String::formatted("Gain %+.1f dB", doneRes.recommendedGainDb)
                            + juce::String::fromUTF8(" \xc2\xb7 ")
                            + juce::String::formatted("Gate %.1f dB", doneRes.recommendedGateDb)
                            + juce::String::fromUTF8(" \xc2\xb7 ")
                            + juce::String(pickupTag);
        } else {
            calSummaryToast = juce::String::fromUTF8("No strum heard \xc2\xb7 ")
                            + juce::String::formatted("Gate %.1f dB", doneRes.recommendedGateDb);
        }
        calToastTicksRemaining = 165;  // ~5.5 seconds confirmation toast
        proc.acknowledgeCalibrationIdle();
        cachedCal = proc.getCalibrationTelemetry();
    }
    if (cachedCal.phase != prevPhase) {
        updateCalibrateButtonStyle();
    }
    if (calToastTicksRemaining > 0) calToastTicksRemaining--;

    // Sync performance pills & string matrix with host automation / presets / CC64 pedal
    const int octIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("octaveShift")), 0, 4);
    const int velIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("velocityMode")), 0, 3);
    const bool sust = proc.isSustainActive();
    const bool bassEn = (*apvts.getRawParameterValue("bassOctave") > 0.5f);
    uint32_t synMaskNow = 0u;
    static constexpr const char* kSynIds[5] = {"synthRhodes", "synthPad", "synthBass", "synthVangelis", "synthCat"};
    for (int i = 0; i < 5; ++i) {
        if (*apvts.getRawParameterValue(kSynIds[i]) > 0.5f) synMaskNow |= (1u << static_cast<unsigned>(i));
    }
    if (octIdx != cachedOctaveIdx || velIdx != cachedVelocityIdx || sust != cachedSustainActive ||
        bassEn != cachedBassOctEnabled || synMaskNow != cachedSynthMask || prevBass.active != cachedBassOct.active ||
        prevBass.emittedMidiNote != cachedBassOct.emittedMidiNote) {
        cachedOctaveIdx = octIdx;
        cachedVelocityIdx = velIdx;
        cachedSustainActive = sust;
        cachedBassOctEnabled = bassEn;
        cachedSynthMask = synMaskNow;
        updatePerformancePillStyles();
    }

    const int tuningIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 3);
    cachedScaleType = std::clamp(static_cast<int>(*apvts.getRawParameterValue("scaleType")), 0, 7);
    cachedScaleRoot = std::clamp(static_cast<int>(*apvts.getRawParameterValue("scaleRoot")), 0, 11);
    bool strDirty = (tuningIdx != cachedTuningIdx);
    cachedTuningIdx = tuningIdx;
    for (int s = 0; s < 6; ++s) {
        int m = std::clamp(static_cast<int>(*apvts.getRawParameterValue("strMode" + juce::String(s))), 0, 3);
        if (m != cachedStrModes[static_cast<size_t>(s)]) {
            cachedStrModes[static_cast<size_t>(s)] = m;
            strDirty = true;
        }
    }
    if (strDirty) updateStringMatrixStyles();

    smoothedPeakHold = std::max(cachedPeak, smoothedPeakHold * 0.93f);
    pulsePhase += 0.11f;
    if (pulsePhase > 6.283185f) pulsePhase -= 6.283185f;

    // Update damped pluck-vibration shimmer per string (30 Hz decay ~280 ms)
    const bool preferHex = (*apvts.getRawParameterValue("hexStringMpe") > 0.5f) || (proc.getEngineArchVersion() >= 6);
    auto placedNow = solveSixStringFingering(cachedVoices, kTuningOpenMidi[tuningIdx], 22, preferHex);
    std::array<int, 6> curStrMidi{-1, -1, -1, -1, -1, -1};
    std::array<float, 6> curStrVel{};
    for (const auto& pn : placedNow) {
        curStrMidi[static_cast<size_t>(pn.strIdx)] = pn.voice.midiNote;
        curStrVel[static_cast<size_t>(pn.strIdx)] = pn.voice.velocity;
    }
    for (int s = 0; s < 6; ++s) {
        const size_t su = static_cast<size_t>(s);
        if (curStrMidi[su] >= 0 && curStrMidi[su] != prevStringMidi[su]) {
            stringPluckEnv[su] = std::clamp(0.55f + 0.45f * curStrVel[su], 0.55f, 1.0f);
        } else if (curStrMidi[su] < 0) {
            stringPluckEnv[su] *= 0.65f;
        } else {
            stringPluckEnv[su] *= 0.84f;
        }
        if (stringPluckEnv[su] < 0.02f) stringPluckEnv[su] = 0.0f;
        prevStringMidi[su] = curStrMidi[su];
    }
    repaint();
}

juce::String FretMIDIEditor::midiToNoteName(int midiNote) {
    static const char* names[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    if (midiNote < 0 || midiNote > 127) return "--";
    int oct = (midiNote / 12) - 1;
    return juce::String(names[midiNote % 12]) + juce::String(oct);
}

juce::String FretMIDIEditor::detectChordLabel(
    const std::array<FretMIDIProcessor::VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES>& voices) {
    static const char* pcNames[12] = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};
    std::array<bool, 12> pcs{};
    int lowest = 128;
    int count = 0;
    for (const auto& v : voices) {
        if (!v.active) continue;
        int n = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
        pcs[static_cast<size_t>(n % 12)] = true;
        lowest = std::min(lowest, n);
        count++;
    }
    if (count < 2) return {};

    int uniquePcs = 0;
    for (bool b : pcs) if (b) uniquePcs++;

    const int bassPc = lowest % 12;
    auto hasInt = [&](int root, int iv) { return pcs[static_cast<size_t>((root + iv) % 12)]; };

    // Power chord (root + P5, 2 pitch classes!)
    if (uniquePcs == 2) {
        if (hasInt(bassPc, 7)) return juce::String(pcNames[bassPc]) + "5";
        return {};
    }
    if (uniquePcs < 3) return {};

    // Prefer bass note as root first, then test any active pitch class
    for (int pass = 0; pass < 2; ++pass) {
        for (int r = 0; r < 12; ++r) {
            if (pass == 0 && r != bassPc) continue;
            if (!pcs[static_cast<size_t>(r)]) continue;
            if (hasInt(r, 4) && hasInt(r, 7)) {
                if (hasInt(r, 11)) return juce::String(pcNames[r]) + (hasInt(r, 2) ? "maj9" : "maj7");
                if (hasInt(r, 10)) return juce::String(pcNames[r]) + (hasInt(r, 2) ? "9" : "7");
                if (hasInt(r, 2))  return juce::String(pcNames[r]) + "add9";
                if (hasInt(r, 9))  return juce::String(pcNames[r]) + "6";
                return juce::String(pcNames[r]) + " maj";
            }
            if (hasInt(r, 3) && hasInt(r, 7)) {
                if (hasInt(r, 10)) return juce::String(pcNames[r]) + (hasInt(r, 2) ? "m9" : "m7");
                if (hasInt(r, 2))  return juce::String(pcNames[r]) + "m(add9)";
                if (hasInt(r, 9))  return juce::String(pcNames[r]) + "m6";
                return juce::String(pcNames[r]) + "m";
            }
            if (hasInt(r, 3) && hasInt(r, 6)) {
                if (hasInt(r, 10)) return juce::String(pcNames[r]) + "m7b5";
                return juce::String(pcNames[r]) + "dim";
            }
            if (hasInt(r, 4) && hasInt(r, 8)) return juce::String(pcNames[r]) + "aug";
            if (hasInt(r, 5) && hasInt(r, 7)) return juce::String(pcNames[r]) + "sus4";
            if (hasInt(r, 2) && hasInt(r, 7)) return juce::String(pcNames[r]) + "sus2";
        }
    }
    return {};
}

void FretMIDIEditor::paint(juce::Graphics& g) {
    // Rich obsidian studio chassis gradient
    juce::ColourGradient bgGrad(kBgTop, 0.0f, 0.0f, kBgBottom, 0.0f, static_cast<float>(getHeight()), false);
    g.setGradientFill(bgGrad);
    g.fillAll();

    // Subtle ambient studio spotlight glow behind fretboard
    juce::ColourGradient glow(kAccentCyan.withAlpha(0.065f), static_cast<float>(getWidth()) * 0.5f, 76.0f,
                              juce::Colours::transparentBlack, static_cast<float>(getWidth()) * 0.5f, 360.0f, true);
    g.setGradientFill(glow);
    g.fillRect(0, 62, getWidth(), 300);

    drawHeader(g, getLocalBounds().removeFromTop(64));
    const auto heroRect = juce::Rectangle<int>(20, 76, getWidth() - 40, 184);
    if (cachedLearnActive) {
        drawLearnGuitarWizard(g, heroRect);
    } else if (cachedTunerMode) {
        drawProTuner(g, heroRect);
    } else {
        drawFretboard(g, heroRect);
    }
    drawTunerAndVoices(g, juce::Rectangle<int>(20, 272, 606, 90));
    drawInputMeterOrCalibration(g, juce::Rectangle<int>(638, 272, getWidth() - 658, 90));

    // Simple Quick-Control & Performance Deck card (2 clean rows)
    auto simpleCard = juce::Rectangle<int>(20, 374, getWidth() - 40, 134);
    g.setColour(kCardBg);
    g.fillRoundedRectangle(simpleCard.toFloat(), 11.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(simpleCard.toFloat().reduced(0.5f), 11.0f, 1.0f);
    g.setColour(kCardHiEdge);
    g.drawHorizontalLine(simpleCard.getY() + 1, static_cast<float>(simpleCard.getX() + 14),
                         static_cast<float>(simpleCard.getRight() - 14));

    // Subtle hairline separator between Input Sliders (Row 1) & Performance Strip (Row 2)
    g.setColour(kCardBorder.withAlpha(0.65f));
    g.drawHorizontalLine(444, static_cast<float>(simpleCard.getX() + 16),
                         static_cast<float>(simpleCard.getRight() - 16));

    // Live MPE Timbre / Slide (CC74) mini-bar on right edge of Performance Strip
    drawBrightnessMiniBar(g, juce::Rectangle<int>(840, 469, 84, 26));

    // Expandable Advanced Pro Deck card (3 clean studio rows incl. Virtual Hex String Matrix!)
    if (showAdvanced) {
        auto advCard = juce::Rectangle<int>(20, 518, getWidth() - 40, 184);
        g.setColour(kCardBgDeep);
        g.fillRoundedRectangle(advCard.toFloat(), 11.0f);
        g.setColour(kCardBorder);
        g.drawRoundedRectangle(advCard.toFloat().reduced(0.5f), 11.0f, 1.0f);

        g.setColour(kTextMuted.withAlpha(0.85f));
        g.setFont(juce::FontOptions(9.2f, juce::Font::bold));
        g.drawText("PRO MIDI, SCALE LOCK & VIRTUAL HEX ENGINE", advCard.getX() + 16, advCard.getY() + 7, 320, 12,
                   juce::Justification::centredLeft);

        g.setColour(kCardBorder.withAlpha(0.55f));
        g.drawHorizontalLine(643, static_cast<float>(advCard.getX() + 16),
                             static_cast<float>(advCard.getRight() - 16));

        g.setColour(kTextMuted.withAlpha(0.90f));
        g.setFont(juce::FontOptions(9.2f, juce::Font::bold));
        g.drawText("VIRTUAL HEX STRING MATRIX", advCard.getX() + 16, 653, 180, 13,
                   juce::Justification::centredLeft);
        g.setColour(kTextMuted.withAlpha(0.62f));
        g.setFont(juce::FontOptions(9.0f));
        g.drawText(juce::String::fromUTF8("Click string: 0 \xc2\xb7 -1 \xc2\xb7 +1 \xc2\xb7 Mute"),
                   advCard.getX() + 16, 668, 180, 13, juce::Justification::centredLeft);
    }
}

void FretMIDIEditor::drawHeader(juce::Graphics& g, juce::Rectangle<int> area) {
    juce::ColourGradient hdrGrad(kHeaderTop, 0.0f, 0.0f, kHeaderBot, 0.0f, static_cast<float>(area.getBottom()), false);
    g.setGradientFill(hdrGrad);
    g.fillRect(area);

    g.setColour(kCardBorder);
    g.drawHorizontalLine(area.getBottom() - 1, 0.0f, static_cast<float>(area.getWidth()));

    // Flagship Brand Mark: FretMIDI + version pill
    g.setColour(kTextMain);
    g.setFont(juce::FontOptions(22.0f, juce::Font::bold));
    g.drawText("Fret", 20, 9, 48, 26, juce::Justification::centredLeft);
    g.setColour(kAccentCyan);
    g.drawText("MIDI", 62, 9, 60, 26, juce::Justification::centredLeft);

    const int archV = proc.getEngineArchVersion();
    const juce::String verText = (archV >= 10) ? "v14"
                               : ((archV >= 9) ? "v13"
                               : ((archV >= 8) ? "v9" : ((archV >= 6) ? "v8" : ((archV == 5) ? "v7" : "v6"))));
    const juce::Colour verCol  = (archV >= 8) ? kAccentCyan
                               : ((archV >= 6) ? kAccentViolet : ((archV == 5) ? kAccentGreen : kAccentTeal));
    auto vPill = juce::Rectangle<float>(122.0f, 14.0f, 32.0f, 16.0f);
    g.setColour(verCol.withAlpha(0.18f));
    g.fillRoundedRectangle(vPill, 8.0f);
    g.setColour(verCol.withAlpha(0.65f));
    g.drawRoundedRectangle(vPill, 8.0f, 1.0f);
    g.setColour(verCol);
    g.setFont(juce::FontOptions(9.2f, juce::Font::bold));
    g.drawText(verText, vPill.toNearestInt(), juce::Justification::centred);

    // Live CoreMIDI + Bend Range + Latency/CPU status strip
    const bool mpeLive = proc.isVirtualMidiActive();
    const float dotAlpha = mpeLive ? (0.65f + 0.35f * std::sin(pulsePhase)) : 0.4f;
    const bool midiMuted = cachedTunerMode || cachedLearnActive;
    g.setColour((midiMuted ? kAccentAmber : (mpeLive ? kAccentGreen : kTextMuted)).withAlpha(dotAlpha));
    g.fillEllipse(21.0f, 43.0f, 7.0f, 7.0f);

    int bendRangeIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("bendRange")), 0, 2);
    static constexpr const char* kBrLabels[3] = {"\xc2\xb1" "2st", "\xc2\xb1" "12st", "\xc2\xb1" "48st"};
    juce::String portLabel = cachedLearnActive ? "LEARN MODE"
                           : (cachedTunerMode ? "TUNER MUTE"
                                              : (mpeLive ? ("MPE " + juce::String::fromUTF8(kBrLabels[bendRangeIdx])) : "VST3 MIDI"));
    g.setColour(midiMuted ? kAccentAmber : (mpeLive ? kTextSoft : kTextMuted));
    g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
    g.drawText(portLabel, 32, 39, 76, 15, juce::Justification::centredLeft);

    g.setColour(cachedStudioMode ? kAccentViolet : kTextMuted);
    g.setFont(juce::FontOptions(9.4f));
    const juce::String latStr = cachedStudioMode ? juce::String::fromUTF8("+12ms \xc2\xb7 ")
                                                 : juce::String::fromUTF8("<5ms \xc2\xb7 ");
    g.drawText(latStr + juce::String::formatted("%.0f%% CPU", cachedCpu),
               108, 39, 114, 15, juce::Justification::centredLeft);
}

void FretMIDIEditor::drawFretboard(juce::Graphics& g, juce::Rectangle<int> area) {
    g.setColour(kCardBg);
    g.fillRoundedRectangle(area.toFloat(), 12.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(area.toFloat().reduced(0.5f), 12.0f, 1.0f);
    g.setColour(kCardHiEdge);
    g.drawHorizontalLine(area.getY() + 1, static_cast<float>(area.getX() + 14),
                         static_cast<float>(area.getRight() - 14));

    auto inner = area.reduced(16, 11);
    const int nutX = inner.getX() + 48;
    const int rightX = inner.getRight() - 6;
    const int numFrets = 22;
    const int boardTop = inner.getY() + 8;
    const int boardBot = inner.getBottom() - 16;
    const int boardH = boardBot - boardTop;
    const float fretW = static_cast<float>(rightX - nutX) / static_cast<float>(numFrets);

    // Rich dark ebony/rosewood fretboard gradient with studio spotlight
    juce::Rectangle<float> woodRect(static_cast<float>(nutX), static_cast<float>(boardTop),
                                      static_cast<float>(rightX - nutX), static_cast<float>(boardH));
    juce::ColourGradient woodGrad(juce::Colour(0xff201b1e), woodRect.getCentreX(), woodRect.getY(),
                                  juce::Colour(0xff110f14), woodRect.getCentreX(), woodRect.getBottom(), false);
    g.setGradientFill(woodGrad);
    g.fillRoundedRectangle(woodRect, 6.0f);

    juce::ColourGradient spot(juce::Colour(0x18ffffff), woodRect.getCentreX(), woodRect.getCentreY(),
                              juce::Colours::transparentBlack, woodRect.getX(), woodRect.getCentreY(), true);
    g.setGradientFill(spot);
    g.fillRoundedRectangle(woodRect, 6.0f);

    g.setColour(juce::Colour(0xff2e282d));
    g.drawRoundedRectangle(woodRect, 6.0f, 1.0f);

    // Brushed metallic fret wires + bone nut
    static constexpr int kInlays[] = {3, 5, 7, 9, 12, 15, 17, 19, 21};
    for (int f = 0; f <= numFrets; ++f) {
        float x = static_cast<float>(nutX) + static_cast<float>(f) * fretW;
        if (f == 0) {
            g.setColour(juce::Colour(0xffe6e2d8));
            g.fillRoundedRectangle(x - 2.5f, static_cast<float>(boardTop + 1), 5.0f,
                                   static_cast<float>(boardH - 2), 1.5f);
        } else {
            g.setColour(juce::Colour(0xff4a556a));
            g.drawLine(x, static_cast<float>(boardTop + 2), x, static_cast<float>(boardBot - 2), 1.6f);
            g.setColour(juce::Colour(0x32ffffff));
            g.drawLine(x - 0.8f, static_cast<float>(boardTop + 2), x - 0.8f, static_cast<float>(boardBot - 2), 0.7f);
        }
    }

    // Mother-of-pearl inlay dots + fret numbers
    for (int f : kInlays) {
        float cx = static_cast<float>(nutX) + (static_cast<float>(f) - 0.5f) * fretW;
        float cy = static_cast<float>(boardTop) + static_cast<float>(boardH) * 0.5f;
        auto drawPearl = [&](float px, float py) {
            g.setColour(juce::Colour(0xff525b6e));
            g.fillEllipse(px - 4.0f, py - 4.0f, 8.0f, 8.0f);
            g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.55f));
            g.fillEllipse(px - 2.5f, py - 2.5f, 5.0f, 5.0f);
        };
        if (f == 12) {
            drawPearl(cx, cy - 28.0f);
            drawPearl(cx, cy + 28.0f);
        } else {
            drawPearl(cx, cy);
        }
        g.setColour(kTextMuted.withAlpha(0.75f));
        g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
        g.drawText(juce::String(f), static_cast<int>(cx - 12.0f), boardBot + 3, 24, 14,
                   juce::Justification::centred);
    }

    // Place active voices onto guitar strings via Virtual Hex neural IDs (when active) or <=6! kinematic solver
    const int tuningIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 3);
    const bool preferHex = (*apvts.getRawParameterValue("hexStringMpe") > 0.5f) || (proc.getEngineArchVersion() >= 6);
    auto placed = solveSixStringFingering(cachedVoices, kTuningOpenMidi[tuningIdx], numFrets, preferHex);
    std::array<const PlacedFretNote*, 6> stringVoice{};
    for (const auto& pn : placed) {
        stringVoice[static_cast<size_t>(pn.strIdx)] = &pn;
    }

    // Subtle emerald studio rim glow when all 6 strings ring simultaneously!
    if (placed.size() == 6) {
        g.setColour(kAccentGreen.withAlpha(0.22f));
        g.drawRoundedRectangle(woodRect.reduced(0.5f), 6.0f, 1.6f);
    }

    const int splitIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("splitZone")), 0, 2);

    // Draw all 6 metallic strings WITH physical string bending + damped pluck shimmer!
    float stringY[6];
    for (int s = 0; s < 6; ++s) {
        int row = 5 - s;
        float y = static_cast<float>(boardTop) + 15.0f +
                  static_cast<float>(row) * (static_cast<float>(boardH - 30) / 5.0f);
        stringY[s] = y;
        const auto* pn = stringVoice[static_cast<size_t>(s)];
        const bool lit = (pn != nullptr);
        const int sMode = cachedStrModes[static_cast<size_t>(s)];
        const bool strMuted = (sMode == 3);
        const bool dimmedBySplit = strMuted || (splitIdx == 1 && s >= 3) || (splitIdx == 2 && s < 3);

        juce::Colour lblCol = lit ? (pn->voice.latched ? kAccentViolet : kAccentCyan)
                                  : (strMuted ? kAccentRed.withAlpha(0.55f)
                                              : (sMode == 1 ? kAccentAmber.withAlpha(0.85f)
                                                            : (sMode == 2 ? kAccentTeal.withAlpha(0.90f)
                                                                          : (dimmedBySplit ? kTextMuted.withAlpha(0.35f) : kTextMuted))));
        g.setColour(lblCol);
        g.setFont(juce::FontOptions(10.2f, juce::Font::bold));
        g.drawText(kTuningStringNames[tuningIdx][s], inner.getX() - 4, static_cast<int>(y) - 8, 22, 16,
                   juce::Justification::centredRight);
        if (sMode != 0) {
            g.setFont(juce::FontOptions(7.6f, juce::Font::bold));
            const char* tag = (sMode == 1) ? "-1" : ((sMode == 2) ? "+1" : "X");
            g.drawText(tag, inner.getX() + 19, static_cast<int>(y) - 7, 15, 14, juce::Justification::centredLeft);
        }

        float thickness = 1.05f + static_cast<float>(5 - s) * 0.28f;
        const float x0 = static_cast<float>(nutX);
        const float x1 = static_cast<float>(rightX);

        if (lit && !pn->voice.latched && std::abs(pn->voice.bendSemitones) > 0.12f) {
            // Physically bend the glowing string vertically at the fretted position!
            const float fretX = (pn->fret == 0)
                                    ? (x0 + 4.0f)
                                    : (x0 + (static_cast<float>(pn->fret) - 0.5f) * fretW);
            const float bendDir = (s <= 1) ? 1.0f : -1.0f;  // push toward center of neck like real guitarists!
            const float deflect = bendDir * std::clamp(pn->voice.bendSemitones, -2.5f, 2.5f) * 6.0f;
            const float bentY = std::clamp(y + deflect, static_cast<float>(boardTop + 6),
                                           static_cast<float>(boardBot - 6));

            juce::Path bentStr;
            bentStr.startNewSubPath(x0, y);
            bentStr.lineTo(std::max(x0, fretX - fretW * 0.45f), y + deflect * 0.15f);
            bentStr.quadraticTo(fretX, bentY, std::min(x1, fretX + fretW * 0.75f), bentY * 0.75f + y * 0.25f);
            bentStr.lineTo(x1, y);

            float bendAmt = std::clamp(std::abs(pn->voice.bendSemitones) / 1.5f, 0.0f, 1.0f);
            juce::Colour bendCol = kAccentCyan.interpolatedWith(kAccentAmber, bendAmt);
            g.setColour(bendCol.withAlpha(0.30f));
            g.strokePath(bentStr, juce::PathStrokeType(thickness + 4.0f, juce::PathStrokeType::curved,
                                                       juce::PathStrokeType::rounded));
            g.setColour(bendCol.brighter(0.25f));
            g.strokePath(bentStr, juce::PathStrokeType(thickness + 0.4f, juce::PathStrokeType::curved,
                                                       juce::PathStrokeType::rounded));
        } else {
            g.setColour(juce::Colour(0x55000000));
            g.drawLine(x0, y + 1.2f, x1, y + 1.2f, thickness);
            juce::Colour strCol = lit ? (pn->voice.latched ? kAccentViolet.brighter(0.2f) : kAccentCyan.brighter(0.25f))
                                      : (s < 3 ? juce::Colour(0xff8a7d6d) : juce::Colour(0xff7f8ea3));
            if (dimmedBySplit && !lit) strCol = strCol.withAlpha(0.28f);
            if (lit) {
                const float pluck = stringPluckEnv[static_cast<size_t>(s)];
                if (pluck > 0.05f && !pn->voice.latched) {
                    // Subtle damped standing-wave shimmer between fretted note and bridge on fresh pluck
                    const float startX = (pn->fret == 0)
                                             ? x0
                                             : (x0 + (static_cast<float>(pn->fret) - 0.5f) * fretW);
                    const float vibAmp = pluck * (1.8f + 0.25f * static_cast<float>(5 - s));
                    const float phase = std::sin(pulsePhase * 5.2f + static_cast<float>(s) * 1.3f);
                    const float midX = 0.5f * (startX + x1);
                    juce::Path vibHi, vibLo;
                    vibHi.startNewSubPath(startX, y);
                    vibHi.quadraticTo(midX, y + vibAmp * phase, x1, y);
                    vibLo.startNewSubPath(startX, y);
                    vibLo.quadraticTo(midX, y - vibAmp * 0.7f * phase, x1, y);
                    g.setColour(strCol.withAlpha(0.30f * pluck));
                    g.strokePath(vibHi, juce::PathStrokeType(thickness + 2.2f));
                    g.setColour(strCol.withAlpha(0.18f * pluck));
                    g.strokePath(vibLo, juce::PathStrokeType(thickness + 1.2f));
                }
                g.setColour(strCol.withAlpha(0.24f));
                g.drawLine(x0, y, x1, y, thickness + 3.4f);
            }
            g.setColour(strCol);
            g.drawLine(x0, y, x1, y, thickness);
        }
    }

    // Draw luminous note orbs (with deflected Y when bending, violet when HOLD-latched)
    for (const auto& pn : placed) {
        const auto& v = pn.voice;
        float cx = (pn.fret == 0) ? (static_cast<float>(nutX) + 2.0f)
                                  : (static_cast<float>(nutX) + (static_cast<float>(pn.fret) - 0.5f) * fretW);
        float cy = stringY[pn.strIdx];
        if (!v.latched && std::abs(v.bendSemitones) > 0.12f) {
            const float bendDir = (pn.strIdx <= 1) ? 1.0f : -1.0f;
            cy = std::clamp(cy + bendDir * std::clamp(v.bendSemitones, -2.5f, 2.5f) * 5.0f,
                            static_cast<float>(boardTop + 10), static_cast<float>(boardBot - 10));
        }
        float radius = 11.5f + std::clamp(v.velocity, 0.0f, 1.0f) * 2.5f;

        float bendAmt = std::clamp(std::abs(v.bendSemitones) / 1.5f, 0.0f, 1.0f);
        juce::Colour dotCol = v.latched ? kAccentViolet
                            : (std::abs(v.bendSemitones) > 0.16f)
                                ? kAccentCyan.interpolatedWith(kAccentAmber, bendAmt)
                                : kAccentCyan;

        // Soft ambient bloom halo
        g.setColour(dotCol.withAlpha(0.18f));
        g.fillEllipse(cx - radius - 7.0f, cy - radius - 7.0f, (radius + 7.0f) * 2.0f, (radius + 7.0f) * 2.0f);
        g.setColour(dotCol.withAlpha(0.36f));
        g.fillEllipse(cx - radius - 3.0f, cy - radius - 3.0f, (radius + 3.0f) * 2.0f, (radius + 3.0f) * 2.0f);

        juce::ColourGradient orbGrad(dotCol.brighter(0.35f), cx, cy - radius,
                                     dotCol.darker(0.2f), cx, cy + radius, false);
        g.setGradientFill(orbGrad);
        g.fillEllipse(cx - radius, cy - radius, radius * 2.0f, radius * 2.0f);

        if (!v.latched && std::abs(v.bendSemitones) > 0.15f) {
            juce::Path arc;
            float sweep = std::clamp(v.bendSemitones * 1.1f, -2.6f, 2.6f);
            arc.addCentredArc(cx, cy, radius + 3.5f, radius + 3.5f, 0.0f, 0.0f, sweep, true);
            g.setColour(kAccentAmber);
            g.strokePath(arc, juce::PathStrokeType(2.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }

        g.setColour(juce::Colour(0xff080c12));
        g.setFont(juce::FontOptions(10.0f, juce::Font::bold));
        g.drawText(midiToNoteName(v.midiNote),
                   static_cast<int>(cx - radius), static_cast<int>(cy - radius),
                   static_cast<int>(radius * 2.0f), static_cast<int>(radius * 2.0f),
                   juce::Justification::centred);
    }

    // Subtle studio overlay badges cleanly positioned in top-right corner of fretboard (zero overlap with fret numbers!)
    int badgeRight = rightX - 6;
    auto drawBadge = [&](const juce::String& text, juce::Colour col) {
        int bw = std::max(54, text.length() * 6 + 14);
        auto r = juce::Rectangle<float>(static_cast<float>(badgeRight - bw),
                                        static_cast<float>(boardTop + 5), static_cast<float>(bw), 16.0f);
        g.setColour(juce::Colour(0xff0d1118).withAlpha(0.88f));
        g.fillRoundedRectangle(r, 8.0f);
        g.setColour(col.withAlpha(0.20f));
        g.fillRoundedRectangle(r, 8.0f);
        g.setColour(col.withAlpha(0.65f));
        g.drawRoundedRectangle(r, 8.0f, 1.0f);
        g.setColour(col);
        g.setFont(juce::FontOptions(8.8f, juce::Font::bold));
        g.drawText(text, r.toNearestInt(), juce::Justification::centred);
        badgeRight -= (bw + 6);
    };
    if (placed.size() == 6) {
        drawBadge("6/6 FULL CHORD", kAccentGreen);
    }
    if (cachedStudioMode) {
        drawBadge("STUDIO +12ms", kAccentViolet);
    }
    if (cachedGuitarCalibrated) {
        drawBadge("MY GUITAR", kAccentGreen);
    }
    if (cachedBassOctEnabled && cachedBassOct.active) {
        drawBadge("SUB " + midiToNoteName(cachedBassOct.emittedMidiNote) + " CH" + juce::String(cachedBassOct.channel), kAccentAmber);
    } else if (cachedBassOctEnabled) {
        drawBadge("BASS -1", kAccentCyan);
    }
    if (cachedScaleType > 0) {
        drawBadge(juce::String(kKeyNames[cachedScaleRoot]) + " " + juce::String(kScaleBadgeNames[cachedScaleType]), kAccentViolet);
    }
    if (*apvts.getRawParameterValue("hexStringMpe") > 0.5f) {
        drawBadge("HEX CH2-7", kAccentTeal);
    }
    if (cachedOctaveIdx != 2) {
        drawBadge("OCT " + juce::String(kOctaveLabels[cachedOctaveIdx]), kAccentAmber);
    }
    if (splitIdx == 1) drawBadge("BASS <= D3", kAccentTeal);
    else if (splitIdx == 2) drawBadge("UPPER >= G3", kAccentTeal);
    int profIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("inputProfile")), 0, 2);
    if (profIdx == 1) drawBadge("CRUNCH MODE", kAccentAmber);
    else if (profIdx == 2) drawBadge("ACOUSTIC", kAccentGreen);
}

void FretMIDIEditor::drawLearnGuitarWizard(juce::Graphics& g, juce::Rectangle<int> area) {
    const int curStr = std::clamp(cachedLearn.currentString, 0, 5);
    const bool capturing = (cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::Capturing);
    const bool cooldown = (cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::NextCooldown);
    const juce::Colour accent = capturing ? kAccentGreen : kAccentCyan;

    // Boutique Obsidian Card with Emerald/Cyan Pulse Rim
    g.setColour(kCardBg);
    g.fillRoundedRectangle(area.toFloat(), 12.0f);
    juce::ColourGradient glow(accent.withAlpha(0.11f), area.toFloat().getCentreX(), area.toFloat().getCentreY(),
                              juce::Colours::transparentBlack, area.toFloat().getX(), area.toFloat().getCentreY(), true);
    g.setGradientFill(glow);
    g.fillRoundedRectangle(area.toFloat(), 12.0f);
    g.setColour(accent.withAlpha(0.60f + 0.25f * std::sin(pulsePhase * 1.5f)));
    g.drawRoundedRectangle(area.toFloat().reduced(0.6f), 12.0f, 1.4f);

    // Top row: Title + MIDI Muted badge
    g.setColour(accent);
    g.setFont(juce::FontOptions(10.0f, juce::Font::bold));
    g.drawText(juce::String::fromUTF8("5-SECOND LEARN MY GUITAR \xc2\xb7 6-STRING TONE & PICKUP FINGERPRINT"),
               area.getX() + 18, area.getY() + 10, 480, 15, juce::Justification::centredLeft);

    auto mutePill = juce::Rectangle<float>(static_cast<float>(area.getRight() - 224),
                                           static_cast<float>(area.getY() + 8), 206.0f, 19.0f);
    g.setColour(kAccentAmber.withAlpha(0.16f));
    g.fillRoundedRectangle(mutePill, 9.5f);
    g.setColour(kAccentAmber.withAlpha(0.68f));
    g.drawRoundedRectangle(mutePill, 9.5f, 1.0f);
    g.setColour(kAccentAmber);
    g.setFont(juce::FontOptions(8.8f, juce::Font::bold));
    g.drawText(juce::String::fromUTF8("MIDI MUTED \xc2\xb7 PLUCK OPEN STRINGS"),
               mutePill.toNearestInt(), juce::Justification::centred);

    // Middle Row: 6 Interactive Open-String Progress Cards (E2 -> A2 -> D3 -> G3 -> B3 -> E4)
    static constexpr const char* kLearnStrNames[6] = {"E2", "A2", "D3", "G3", "B3", "E4"};
    static constexpr const char* kLearnStrDesc[6]  = {"6th · Low E", "5th · A", "4th · D", "3rd · G", "2nd · B", "1st · High E"};
    const int cardY = area.getY() + 36;
    const int cardH = 82;
    const int cardGap = 10;
    const int totalW = area.getWidth() - 36;
    const int cardW = (totalW - 5 * cardGap) / 6;

    for (int s = 0; s < 6; ++s) {
        const bool done = ((cachedLearn.capturedMask & (1 << s)) != 0);
        const bool isCur = (s == curStr) && !done;
        auto cr = juce::Rectangle<float>(static_cast<float>(area.getX() + 18 + s * (cardW + cardGap)),
                                         static_cast<float>(cardY),
                                         static_cast<float>(cardW), static_cast<float>(cardH));

        const juce::Colour cCol = done ? kAccentGreen : (isCur ? accent : kCardBorder);
        g.setColour(done ? kAccentGreen.withAlpha(0.14f) : (isCur ? accent.withAlpha(0.16f) : kCardBgDeep));
        g.fillRoundedRectangle(cr, 9.0f);
        g.setColour(done ? kAccentGreen.withAlpha(0.85f) : (isCur ? accent.withAlpha(0.95f) : kCardBorder));
        g.drawRoundedRectangle(cr, 9.0f, isCur ? 1.8f : 1.0f);

        // String Note Label
        g.setColour(done ? kAccentGreen : (isCur ? kTextMain : kTextMuted));
        g.setFont(juce::FontOptions(22.0f, juce::Font::bold));
        g.drawText(kLearnStrNames[s], cr.toNearestInt().withHeight(34).translated(0, 6), juce::Justification::centred);

        // Subtitle
        g.setColour(done ? kTextSoft : (isCur ? accent : kTextMuted.withAlpha(0.75f)));
        g.setFont(juce::FontOptions(9.2f, juce::Font::bold));
        g.drawText(juce::String::fromUTF8(kLearnStrDesc[s]),
                   cr.toNearestInt().withTrimmedTop(37).withHeight(14), juce::Justification::centred);

        // Bottom Status / Progress Bar inside each string card
        auto pBar = juce::Rectangle<float>(cr.getX() + 12.0f, cr.getBottom() - 20.0f, cr.getWidth() - 24.0f, 11.0f);
        if (done) {
            g.setColour(kAccentGreen);
            g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
            g.drawText(juce::String::fromUTF8("\xe2\x9c\x93 LEARNED"), pBar.toNearestInt(), juce::Justification::centred);
        } else if (isCur) {
            g.setColour(juce::Colour(0xff090c12));
            g.fillRoundedRectangle(pBar, 5.5f);
            float fillFrac = capturing ? std::clamp(cachedLearn.progress, 0.08f, 1.0f)
                                       : (0.14f + 0.08f * (0.5f + 0.5f * std::sin(pulsePhase * 2.5f)));
            g.setColour(capturing ? kAccentGreen : kAccentCyan);
            g.fillRoundedRectangle(pBar.withWidth(pBar.getWidth() * fillFrac), 5.5f);
        } else {
            g.setColour(kTextMuted.withAlpha(0.45f));
            g.setFont(juce::FontOptions(9.0f));
            g.drawText("Waiting", pBar.toNearestInt(), juce::Justification::centred);
        }
    }

    // Bottom Guided Prompt + Live Detected Pitch (leaves right side clean for Skip/Reset buttons!)
    juce::String promptText;
    if (cooldown) {
        promptText = "Great! Let the string quiet slightly, then pluck the next string...";
    } else if (capturing) {
        promptText = "Hold " + juce::String(kLearnStrNames[curStr])
                   + juce::String::fromUTF8(" ringing cleanly \xe2\x80\x94 capturing tone & balance...");
    } else {
        promptText = "Step " + juce::String(curStr + 1) + " of 6: Pluck your open "
                   + juce::String(kLearnStrNames[curStr]) + " string cleanly once and let it ring.";
    }
    g.setColour(kTextMain);
    g.setFont(juce::FontOptions(12.2f, juce::Font::bold));
    g.drawText(promptText, area.getX() + 18, area.getBottom() - 52, area.getWidth() - 245, 20,
               juce::Justification::centredLeft);

    juce::String subText = cachedLearn.hasDetectedPitch
        ? ("Hearing: " + midiToNoteName(cachedLearn.detectedMidi)
           + (std::abs(cachedLearn.detectedMidi - fretmidi::GuitarFingerprintWizard::kOpenMidi[curStr]) <= 2
                  ? " (matched!)"
                  : (juce::String::fromUTF8(" \xe2\x80\x94 pluck open ") + juce::String(kLearnStrNames[curStr]))))
        : "Saved automatically to your Mac so FretMIDI remembers your guitar every time you open Ableton.";
    g.setColour(cachedLearn.hasDetectedPitch ? accent : kTextMuted);
    g.setFont(juce::FontOptions(10.0f));
    g.drawText(subText, area.getX() + 18, area.getBottom() - 29, area.getWidth() - 245, 16,
               juce::Justification::centredLeft);
}

void FretMIDIEditor::drawProTuner(juce::Graphics& g, juce::Rectangle<int> area) {
    const bool det = cachedTuner.detected;
    const float cents = cachedTuner.cents;
    const bool inTune = det && (std::abs(cents) <= 3.0f);
    const bool closeTune = det && (std::abs(cents) <= 12.0f);
    const juce::Colour tuneCol = !det ? kTextMuted
                               : (inTune ? kAccentGreen : (closeTune ? kAccentCyan : kAccentAmber));

    // Obsidian boutique card with emerald studio halo when locked in tune
    g.setColour(kCardBg);
    g.fillRoundedRectangle(area.toFloat(), 12.0f);
    if (inTune) {
        juce::ColourGradient lockGlow(kAccentGreen.withAlpha(0.14f), area.toFloat().getCentreX(), area.toFloat().getCentreY(),
                                      juce::Colours::transparentBlack, area.toFloat().getX(), area.toFloat().getCentreY(), true);
        g.setGradientFill(lockGlow);
        g.fillRoundedRectangle(area.toFloat(), 12.0f);
    }
    g.setColour(inTune ? kAccentGreen.withAlpha(0.75f) : kAccentAmber.withAlpha(0.45f));
    g.drawRoundedRectangle(area.toFloat().reduced(0.6f), 12.0f, inTune ? 1.5f : 1.1f);

    // Top row: Pro Strobe Tuner title + amber MIDI MUTED pill
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
    g.drawText(juce::String::fromUTF8("PRO CHROMATIC STROBE TUNER \xc2\xb7 A4 = 440 Hz"),
               area.getX() + 18, area.getY() + 10, 320, 15, juce::Justification::centredLeft);

    auto mutePill = juce::Rectangle<float>(static_cast<float>(area.getRight() - 238),
                                           static_cast<float>(area.getY() + 8), 220.0f, 19.0f);
    g.setColour(kAccentAmber.withAlpha(0.18f));
    g.fillRoundedRectangle(mutePill, 9.5f);
    g.setColour(kAccentAmber.withAlpha(0.72f));
    g.drawRoundedRectangle(mutePill, 9.5f, 1.0f);
    g.setColour(kAccentAmber);
    g.setFont(juce::FontOptions(8.8f, juce::Font::bold));
    g.drawText(juce::String::fromUTF8("MIDI MUTED \xc2\xb7 CLICK TUNING TO RESUME"),
               mutePill.toNearestInt(), juce::Justification::centred);

    // Left Column: 6 Tuning-Aware Guitar String Target Pills (2 cols x 3 rows)
    const int tIdx = std::clamp(cachedTuningIdx, 0, 3);
    int nearestStr = -1;
    if (det) {
        int bestDist = 999;
        for (int s = 0; s < 6; ++s) {
            int d = std::abs(cachedTuner.midiNote - kTuningOpenMidi[tIdx][s]);
            if (d < bestDist) { bestDist = d; nearestStr = s; }
        }
        if (bestDist > 2) nearestStr = -1;
    }

    const int gridX = area.getX() + 18;
    const int gridY = area.getY() + 36;
    const int pillW = 74;
    const int pillH = 38;
    const int gapX = 8;
    const int gapY = 8;
    for (int s = 0; s < 6; ++s) {
        const int col = s / 3;
        const int row = 2 - (s % 3);  // Low E bottom-left -> D3 top-left; G3 bottom-right -> E4 top-right
        auto pr = juce::Rectangle<float>(static_cast<float>(gridX + col * (pillW + gapX)),
                                         static_cast<float>(gridY + row * (pillH + gapY)),
                                         static_cast<float>(pillW), static_cast<float>(pillH));
        const bool isTarget = (s == nearestStr);
        const juce::Colour pCol = isTarget ? tuneCol : kCardBorder;
        g.setColour(isTarget ? pCol.withAlpha(0.18f) : kCardBgDeep);
        g.fillRoundedRectangle(pr, 8.0f);
        g.setColour(isTarget ? pCol.withAlpha(0.88f) : kCardBorder);
        g.drawRoundedRectangle(pr, 8.0f, isTarget ? 1.4f : 1.0f);

        const float targetHz = 440.0f * std::pow(2.0f, (static_cast<float>(kTuningOpenMidi[tIdx][s]) - 69.0f) / 12.0f);
        g.setColour(isTarget ? kTextMain : kTextSoft);
        g.setFont(juce::FontOptions(13.0f, juce::Font::bold));
        g.drawText(kTuningStringNames[tIdx][s], pr.toNearestInt().withHeight(21).translated(0, 2),
                   juce::Justification::centred);
        g.setColour(isTarget ? pCol : kTextMuted);
        g.setFont(juce::FontOptions(8.6f));
        g.drawText(juce::String::formatted("%.1f Hz", targetHz),
                   pr.toNearestInt().withTrimmedTop(20), juce::Justification::centred);
    }

    // Center-Right Boutique Studio Strobe & Cents Readout
    const int rx = area.getX() + 194;
    const int rw = area.getRight() - 20 - rx;

    // Big Note Name + Exact Hz + Cents / IN TUNE badge
    g.setColour(det ? tuneCol : kTextMuted.withAlpha(0.42f));
    g.setFont(juce::FontOptions(44.0f, juce::Font::bold));
    g.drawText(det ? midiToNoteName(cachedTuner.midiNote) : "--",
               rx, area.getY() + 34, 124, 48, juce::Justification::centredLeft);

    if (det) {
        g.setColour(kTextSoft);
        g.setFont(juce::FontOptions(16.0f, juce::Font::bold));
        g.drawText(juce::String::formatted("%.2f Hz", cachedTuner.freqHz),
                   rx + 128, area.getY() + 40, 140, 22, juce::Justification::centredLeft);

        g.setColour(kTextMuted);
        g.setFont(juce::FontOptions(10.0f));
        const juce::String dirHint = inTune ? "Locked within +/- 3 cents"
                                   : (cents < 0.0f ? "Flat - tune string UP" : "Sharp - tune string DOWN");
        g.drawText(dirHint, rx + 128, area.getY() + 62, 220, 15, juce::Justification::centredLeft);

        auto statusBox = juce::Rectangle<float>(static_cast<float>(rx + rw - 138),
                                                static_cast<float>(area.getY() + 42), 138.0f, 34.0f);
        g.setColour(tuneCol.withAlpha(0.18f));
        g.fillRoundedRectangle(statusBox, 10.0f);
        g.setColour(tuneCol.withAlpha(0.85f));
        g.drawRoundedRectangle(statusBox, 10.0f, 1.3f);
        g.setColour(tuneCol);
        g.setFont(juce::FontOptions(15.0f, juce::Font::bold));
        const juce::String cTxt = inTune ? "IN TUNE"
                                         : juce::String::formatted("%+.1f ct", cents);
        g.drawText(cTxt, statusBox.toNearestInt(), juce::Justification::centred);
    } else {
        g.setColour(kTextMuted.withAlpha(0.70f));
        g.setFont(juce::FontOptions(13.0f, juce::Font::bold));
        g.drawText("Pluck any open string to tune...", rx + 128, area.getY() + 48, 300, 22,
                   juce::Justification::centredLeft);
    }

    // Animated Boutique Strobe Ribbon
    auto strobeRect = juce::Rectangle<float>(static_cast<float>(rx), static_cast<float>(area.getY() + 92),
                                             static_cast<float>(rw), 24.0f);
    g.setColour(juce::Colour(0xff080b10));
    g.fillRoundedRectangle(strobeRect, 8.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(strobeRect, 8.0f, 1.0f);

    {
        juce::Graphics::ScopedSaveState ss(g);
        g.reduceClipRegion(strobeRect.reduced(2.0f).toNearestInt());
        const int nBars = 28;
        const float cellW = strobeRect.getWidth() / static_cast<float>(nBars);
        const float shift = det ? std::fmod(strobePhase, 2.0f) : 0.0f;
        for (int i = -2; i <= nBars + 2; ++i) {
            float x = strobeRect.getX() + (static_cast<float>(i) + shift) * cellW;
            const bool isOdd = ((i & 1) != 0);
            float distFromCenter = std::abs((x + cellW * 0.5f) - strobeRect.getCentreX()) / (strobeRect.getWidth() * 0.5f);
            float vignette = std::clamp(1.15f - 0.72f * distFromCenter, 0.15f, 1.0f);
            if (isOdd) {
                g.setColour((det ? tuneCol : kTextMuted).withAlpha((det ? (inTune ? 0.85f : 0.52f) : 0.10f) * vignette));
                g.fillRoundedRectangle(x + 2.0f, strobeRect.getY() + 4.0f, cellW - 4.0f,
                                       strobeRect.getHeight() - 8.0f, 3.0f);
            }
        }
        // Center strobe lock crosshair
        g.setColour(juce::Colour(0xddffffff));
        g.drawLine(strobeRect.getCentreX(), strobeRect.getY() + 1.0f,
                   strobeRect.getCentreX(), strobeRect.getBottom() - 1.0f, 2.0f);
    }

    // Precision +/- 50 Cents Needle Track
    auto scaleRect = juce::Rectangle<float>(static_cast<float>(rx), static_cast<float>(area.getY() + 128),
                                            static_cast<float>(rw), 20.0f);
    g.setColour(juce::Colour(0xff090c12));
    g.fillRoundedRectangle(scaleRect, 6.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(scaleRect, 6.0f, 1.0f);

    const float padX = 16.0f;
    const float trackW = scaleRect.getWidth() - 2.0f * padX;
    const float midX = scaleRect.getCentreX();
    // Emerald +/- 3 cents sweet-spot band
    const float sweetHalf = (3.0f / 50.0f) * (trackW * 0.5f);
    g.setColour(kAccentGreen.withAlpha(inTune ? 0.34f : 0.16f));
    g.fillRoundedRectangle(midX - sweetHalf, scaleRect.getY() + 2.0f, sweetHalf * 2.0f,
                           scaleRect.getHeight() - 4.0f, 3.0f);

    static constexpr int kTicks[7] = {-50, -25, -10, 0, 10, 25, 50};
    for (int tv : kTicks) {
        float tx = midX + (static_cast<float>(tv) / 50.0f) * (trackW * 0.5f);
        g.setColour(tv == 0 ? kAccentGreen : kTextMuted.withAlpha(0.55f));
        g.drawLine(tx, scaleRect.getY() + 3.0f, tx, scaleRect.getBottom() - 3.0f, tv == 0 ? 1.8f : 1.0f);
        g.setColour(tv == 0 ? kAccentGreen : kTextMuted.withAlpha(0.75f));
        g.setFont(juce::FontOptions(8.8f, tv == 0 ? juce::Font::bold : juce::Font::plain));
        juce::String lbl = (tv == 0) ? "0" : ((tv > 0 ? "+" : "") + juce::String(tv));
        g.drawText(lbl, static_cast<int>(tx - 16.0f), static_cast<int>(scaleRect.getBottom() + 2.0f),
                   32, 13, juce::Justification::centred);
    }

    if (det) {
        const float norm = std::clamp(cents / 50.0f, -1.0f, 1.0f);
        const float nx = midX + norm * (trackW * 0.5f);
        const float ny = scaleRect.getCentreY();
        g.setColour(tuneCol.withAlpha(0.28f));
        g.fillEllipse(nx - 10.0f, ny - 10.0f, 20.0f, 20.0f);
        juce::Path diamond;
        diamond.startNewSubPath(nx, ny - 8.5f);
        diamond.lineTo(nx + 6.5f, ny);
        diamond.lineTo(nx, ny + 8.5f);
        diamond.lineTo(nx - 6.5f, ny);
        diamond.closeSubPath();
        g.setColour(tuneCol);
        g.fillPath(diamond);
        g.setColour(juce::Colour(0xffffffff));
        g.fillEllipse(nx - 2.0f, ny - 2.0f, 4.0f, 4.0f);
    }
}

void FretMIDIEditor::drawTunerAndVoices(juce::Graphics& g, juce::Rectangle<int> area) {
    g.setColour(kCardBg);
    g.fillRoundedRectangle(area.toFloat(), 11.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(area.toFloat().reduced(0.5f), 11.0f, 1.0f);

    int activeCount = 0;
    const FretMIDIProcessor::VoiceUI* primary = nullptr;
    for (const auto& v : cachedVoices) {
        if (v.active) {
            activeCount++;
            if (!primary || (!v.latched && primary->latched) || v.velocity > primary->velocity) primary = &v;
        }
    }

    const juce::String chordStr = detectChordLabel(cachedVoices);
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(9.3f, juce::Font::bold));
    g.drawText(chordStr.isNotEmpty()
                   ? (juce::String::fromUTF8("CHORD \xc2\xb7 ") + juce::String(activeCount) + " NOTES")
                   : (juce::String::fromUTF8("LIVE TRACKER \xc2\xb7 ") + juce::String(activeCount) + " / 6"),
               area.getX() + 14, area.getY() + 8, 130, 13, juce::Justification::centredLeft);

    if (cachedSustainActive) {
        auto hBadge = juce::Rectangle<float>(static_cast<float>(area.getX() + 148),
                                             static_cast<float>(area.getY() + 7), 44.0f, 14.0f);
        g.setColour(kAccentViolet.withAlpha(0.24f));
        g.fillRoundedRectangle(hBadge, 7.0f);
        g.setColour(kAccentViolet);
        g.setFont(juce::FontOptions(8.5f, juce::Font::bold));
        g.drawText("HOLD", hBadge.toNearestInt(), juce::Justification::centred);
    }

    if (primary) {
        const int dispNote = (primary->emittedMidiNote > 0) ? primary->emittedMidiNote : primary->midiNote;
        g.setColour(primary->latched ? kAccentViolet : kAccentCyan);
        g.setFont(juce::FontOptions(chordStr.isNotEmpty() ? 23.0f : 28.0f, juce::Font::bold));
        g.drawText(chordStr.isNotEmpty() ? chordStr : midiToNoteName(dispNote),
                   area.getX() + 14, area.getY() + 24, 118, 32, juce::Justification::centredLeft);

        int cents = static_cast<int>(std::lround(primary->bendSemitones * 100.0f));
        juce::String bendStr = (cents >= 0 ? "+" : "") + juce::String(cents) + " ct";
        g.setColour(std::abs(cents) > 18 ? kAccentAmber : kAccentGreen);
        g.setFont(juce::FontOptions(11.2f, juce::Font::bold));
        g.drawText(bendStr, area.getX() + 130, area.getY() + 33, 60, 18, juce::Justification::centredRight);

        auto bar = juce::Rectangle<float>(static_cast<float>(area.getX() + 14),
                                          static_cast<float>(area.getBottom() - 18), 174.0f, 6.0f);
        g.setColour(juce::Colour(0xff090c12));
        g.fillRoundedRectangle(bar, 3.0f);
        float midX = bar.getCentreX();
        g.setColour(kTextMuted.withAlpha(0.55f));
        g.drawVerticalLine(static_cast<int>(midX), bar.getY() - 2.0f, bar.getBottom() + 2.0f);

        float norm = std::clamp(static_cast<float>(cents) / 100.0f, -1.0f, 1.0f);
        float px = midX + norm * (bar.getWidth() * 0.46f);
        g.setColour(std::abs(cents) > 18 ? kAccentAmber : kAccentCyan);
        g.fillEllipse(px - 4.0f, bar.getCentreY() - 4.0f, 8.0f, 8.0f);
    } else {
        const bool mutedNow = cachedTunerMode || cachedLearnActive;
        g.setColour(mutedNow ? kAccentAmber.withAlpha(0.75f) : kTextMuted.withAlpha(0.42f));
        g.setFont(juce::FontOptions(23.0f, juce::Font::bold));
        g.drawText(mutedNow ? "MIDI muted" : "Play guitar", area.getX() + 14, area.getY() + 26, 170, 30,
                   juce::Justification::centredLeft);
        g.setColour(kTextMuted.withAlpha(0.65f));
        g.setFont(juce::FontOptions(10.0f));
        g.drawText(cachedLearnActive ? "Learning your 6 strings..."
                                     : (cachedTunerMode ? "Tuner active (all notes off)" : "Waiting for signal..."),
                   area.getX() + 14, area.getBottom() - 20, 175, 14, juce::Justification::centredLeft);
    }

    // 6 Sleek Per-String / Per-Voice MPE Cards (ordered Low E2 [MPE 2] -> High E4 [MPE 7]!)
    std::array<FretMIDIProcessor::VoiceUI, 6> orderedVoices{};
    std::vector<FretMIDIProcessor::VoiceUI> unslotted;
    unslotted.reserve(6);
    for (const auto& v : cachedVoices) {
        if (!v.active) continue;
        if (v.stringIndex >= 0 && v.stringIndex < 6 && !orderedVoices[static_cast<size_t>(v.stringIndex)].active) {
            orderedVoices[static_cast<size_t>(v.stringIndex)] = v;
        } else {
            unslotted.push_back(v);
        }
    }
    std::sort(unslotted.begin(), unslotted.end(),
              [](const auto& a, const auto& b) { return a.midiNote < b.midiNote; });
    for (const auto& v : unslotted) {
        for (auto& slot : orderedVoices) {
            if (!slot.active) { slot = v; break; }
        }
    }

    const int startX = area.getX() + 200;
    const int cardW = 61;
    const int gap = 5;
    for (int i = 0; i < 6; ++i) {
        auto card = juce::Rectangle<int>(startX + i * (cardW + gap), area.getY() + 14, cardW, 62);
        const auto& v = orderedVoices[static_cast<size_t>(i)];

        juce::Colour vc = v.latched ? kAccentViolet
                        : (std::abs(v.bendSemitones) > 0.18f ? kAccentAmber : kAccentCyan);
        g.setColour(v.active ? vc.withAlpha(0.14f) : kCardBgDeep);
        g.fillRoundedRectangle(card.toFloat(), 8.0f);
        g.setColour(v.active ? vc.withAlpha(0.85f) : kCardBorder);
        g.drawRoundedRectangle(card.toFloat().reduced(0.5f), 8.0f, 1.0f);

        if (v.active) {
            int dispNote = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
            g.setColour(kTextMain);
            g.setFont(juce::FontOptions(14.0f, juce::Font::bold));
            g.drawText(midiToNoteName(dispNote), card.getX(), card.getY() + 7, card.getWidth(), 18,
                       juce::Justification::centred);

            if (v.latched) {
                g.setColour(kAccentViolet);
                g.setFont(juce::FontOptions(9.2f, juce::Font::bold));
                g.drawText("HOLD", card.getX(), card.getY() + 27, card.getWidth(), 13, juce::Justification::centred);
            } else if (v.articulation >= 1 && v.articulation <= 3) {
                static constexpr const char* kArtTags[4] = {"", "H/O", "SLIDE", "PM"};
                const juce::Colour aCol = (v.articulation == 1) ? kAccentGreen
                                        : ((v.articulation == 2) ? kAccentViolet : kAccentAmber);
                g.setColour(aCol);
                g.setFont(juce::FontOptions(9.0f, juce::Font::bold));
                g.drawText(juce::String(kArtTags[v.articulation]) + juce::String::fromUTF8("\xc2\xb7") + juce::String(v.channel),
                           card.getX(), card.getY() + 27, card.getWidth(), 13, juce::Justification::centred);
            } else {
                g.setColour(kTextMuted);
                g.setFont(juce::FontOptions(9.2f, juce::Font::bold));
                g.drawText("MPE " + juce::String(v.channel),
                           card.getX(), card.getY() + 27, card.getWidth(), 13, juce::Justification::centred);
            }

            auto vBar = juce::Rectangle<float>(static_cast<float>(card.getX() + 8),
                                               static_cast<float>(card.getBottom() - 11),
                                               static_cast<float>(card.getWidth() - 16), 4.5f);
            g.setColour(juce::Colour(0xff090c12));
            g.fillRoundedRectangle(vBar, 2.2f);
            g.setColour(vc);
            g.fillRoundedRectangle(vBar.withWidth(vBar.getWidth() * std::clamp(v.velocity, 0.1f, 1.0f)), 2.2f);
        } else {
            g.setColour(kTextMuted.withAlpha(0.32f));
            g.setFont(juce::FontOptions(10.2f, juce::Font::bold));
            g.drawText("STR " + juce::String(i + 1), card, juce::Justification::centred);
        }
    }
}

void FretMIDIEditor::drawInputMeterOrCalibration(juce::Graphics& g, juce::Rectangle<int> area) {
    const bool calPhaseA = (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor);
    const bool calPhaseB = (cachedCal.phase == fretmidi::AutoCalibrator::Phase::PlayPrompt);
    const bool calRunning = calPhaseA || calPhaseB;

    g.setColour(kCardBg);
    g.fillRoundedRectangle(area.toFloat(), 11.0f);

    if (calRunning) {
        // Sleek Animated Auto-Calibrate Wizard HUD!
        const juce::Colour stepCol = calPhaseA ? kAccentCyan : kAccentAmber;
        const float glowAlpha = 0.55f + 0.35f * std::sin(pulsePhase * 1.8f);
        g.setColour(stepCol.withAlpha(glowAlpha));
        g.drawRoundedRectangle(area.toFloat().reduced(0.75f), 11.0f, 1.6f);

        g.setColour(stepCol);
        g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
        g.drawText(calPhaseA ? juce::String::fromUTF8("CALIBRATE 1/2 \xc2\xb7 HUM FLOOR")
                             : juce::String::fromUTF8("CALIBRATE 2/2 \xc2\xb7 PLAY GUITAR"),
                   area.getX() + 14, area.getY() + 8, 196, 14, juce::Justification::centredLeft);

        g.setColour(kTextMain);
        g.setFont(juce::FontOptions(11.5f, juce::Font::bold));
        g.drawText(juce::String::formatted("%.1f dB", cachedCal.liveRawDb),
                   area.getRight() - 78, area.getY() + 7, 64, 16, juce::Justification::centredRight);

        // Animated glowing dual-phase progress bar
        auto progRect = juce::Rectangle<float>(static_cast<float>(area.getX() + 14),
                                               static_cast<float>(area.getY() + 31),
                                               static_cast<float>(area.getWidth() - 28), 18.0f);
        g.setColour(juce::Colour(0xff090c12));
        g.fillRoundedRectangle(progRect, 9.0f);
        g.setColour(kCardBorder);
        g.drawRoundedRectangle(progRect, 9.0f, 1.0f);

        float fillW = std::max(10.0f, progRect.getWidth() * std::clamp(cachedCal.totalProgress, 0.02f, 1.0f));
        auto fillRect = progRect.withWidth(fillW).reduced(1.5f);
        juce::ColourGradient pGrad(kAccentCyan, fillRect.getX(), fillRect.getCentreY(),
                                   calPhaseA ? kAccentTeal : kAccentAmber, fillRect.getRight(),
                                   fillRect.getCentreY(), false);
        g.setGradientFill(pGrad);
        g.fillRoundedRectangle(fillRect, 7.5f);

        // Phase divider tick at 1.5 / 4.0 = 37.5%
        float splitX = progRect.getX() + progRect.getWidth() * (1.5f / 4.0f);
        g.setColour(juce::Colour(0x80ffffff));
        g.drawVerticalLine(static_cast<int>(splitX), progRect.getY() + 2.0f, progRect.getBottom() - 2.0f);

        g.setColour(kTextMain);
        g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
        g.drawText(calPhaseA ? juce::String::fromUTF8("Hands off strings \xe2\x80\x94 measuring hum...")
                             : "Play a firm chord & a soft note!",
                   area.getX() + 14, area.getBottom() - 31, area.getWidth() - 28, 16,
                   juce::Justification::centredLeft);

        g.setColour(kTextMuted);
        g.setFont(juce::FontOptions(9.5f));
        g.drawText(calPhaseA ? "Auto-setting Noise Gate to floor + 6 dB"
                             : (juce::String::formatted("Floor: %.1f dB", cachedCal.floorRawDb)
                                + juce::String::fromUTF8(" \xc2\xb7 Auto-setting Input Gain")),
                   area.getX() + 14, area.getBottom() - 16, area.getWidth() - 28, 13,
                   juce::Justification::centredLeft);
        return;
    }

    // Standard Mode: Pro 24-Segment LED Meter + Sweet Spot Zone + Amber Gate Needle
    g.setColour(calToastTicksRemaining > 0 ? kAccentGreen.withAlpha(0.75f) : kCardBorder);
    g.drawRoundedRectangle(area.toFloat().reduced(0.5f), 11.0f, 1.0f);

    float db = (cachedRms > 1e-6f) ? 20.0f * std::log10(cachedRms) : -60.0f;
    float peakDb = (smoothedPeakHold > 1e-6f) ? 20.0f * std::log10(smoothedPeakHold) : -60.0f;
    float gateDb = *apvts.getRawParameterValue("noiseGateDb");

    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(9.3f, juce::Font::bold));
    g.drawText("GUITAR INPUT", area.getX() + 14, area.getY() + 8, 110, 13, juce::Justification::centredLeft);

    const bool clipping = peakDb > -2.0f;
    const bool aboveGate = db >= gateDb;
    g.setColour(clipping ? kAccentRed : (aboveGate ? kAccentCyan : kTextMuted));
    g.setFont(juce::FontOptions(12.0f, juce::Font::bold));
    g.drawText(juce::String::formatted("%.1f dB", std::max(-60.0f, db)),
               area.getRight() - 84, area.getY() + 6, 70, 16, juce::Justification::centredRight);

    auto meterBox = juce::Rectangle<int>(area.getX() + 14, area.getY() + 31, area.getWidth() - 28, 26);
    g.setColour(juce::Colour(0xff090c12));
    g.fillRoundedRectangle(meterBox.toFloat(), 6.0f);

    // Subtle Sweet Spot Target Zone (-28..-6 dBFS) highlight along meter top!
    const float pad = 4.0f;
    const float innerW = static_cast<float>(meterBox.getWidth()) - 2.0f * pad;
    const float sweetX0 = static_cast<float>(meterBox.getX()) + pad + ((-28.0f + 60.0f) / 60.0f) * innerW;
    const float sweetX1 = static_cast<float>(meterBox.getX()) + pad + ((-6.0f + 60.0f) / 60.0f) * innerW;
    g.setColour(kAccentCyan.withAlpha(0.11f));
    g.fillRoundedRectangle(sweetX0, static_cast<float>(meterBox.getY() + 1), sweetX1 - sweetX0,
                           static_cast<float>(meterBox.getHeight() - 2), 3.0f);
    g.setColour(kAccentCyan.withAlpha(0.55f));
    g.drawHorizontalLine(meterBox.getY() - 3, sweetX0, sweetX1);

    const int nSegs = 24;
    const float segGap = 2.0f;
    const float availW = innerW - segGap * static_cast<float>(nSegs - 1);
    const float segW = availW / static_cast<float>(nSegs);
    const float normLevel = std::clamp((db + 60.0f) / 60.0f, 0.0f, 1.0f);
    const float normPeak = std::clamp((peakDb + 60.0f) / 60.0f, 0.0f, 1.0f);
    const float normGate = std::clamp((gateDb + 60.0f) / 60.0f, 0.0f, 1.0f);

    const int litSegs = static_cast<int>(std::round(normLevel * static_cast<float>(nSegs)));
    const int peakSeg = static_cast<int>(std::round(normPeak * static_cast<float>(nSegs))) - 1;

    for (int i = 0; i < nSegs; ++i) {
        float sx = static_cast<float>(meterBox.getX()) + pad + static_cast<float>(i) * (segW + segGap);
        float sy = static_cast<float>(meterBox.getY()) + 4.0f;
        float sh = static_cast<float>(meterBox.getHeight()) - 8.0f;

        float frac = static_cast<float>(i + 1) / static_cast<float>(nSegs);
        juce::Colour segCol = (frac > 0.90f) ? kAccentRed
                            : (frac > 0.74f) ? kAccentAmber
                            : (frac > 0.35f) ? kAccentCyan
                                             : kAccentGreen;
        const bool isLit = (i < litSegs) || (i == peakSeg && peakSeg >= 0);
        g.setColour(isLit ? segCol : segCol.withAlpha(0.11f));
        g.fillRoundedRectangle(sx, sy, segW, sh, 2.0f);
    }

    // Amber Gate threshold needle right across the meter
    float gateX = static_cast<float>(meterBox.getX()) + pad + normGate * innerW;
    g.setColour(kAccentAmber);
    g.drawLine(gateX, static_cast<float>(meterBox.getY() - 3),
               gateX, static_cast<float>(meterBox.getBottom() + 3), 2.2f);

    if (calToastTicksRemaining > 0 && calSummaryToast.isNotEmpty()) {
        g.setColour(kAccentGreen);
        g.setFont(juce::FontOptions(9.8f, juce::Font::bold));
        g.drawText(calSummaryToast, area.getX() + 14, area.getBottom() - 22, area.getWidth() - 28, 15,
                   juce::Justification::centredLeft, true);
    } else {
        g.setColour(clipping ? kAccentRed : kTextMuted);
        g.setFont(juce::FontOptions(9.8f));
        juce::String hint = clipping ? juce::String::fromUTF8("Too hot \xe2\x80\x94 lower Gain or click Calibrate")
                          : aboveGate ? "Tracking active (cyan bar = Sweet Spot)"
                                      : juce::String::fromUTF8("Amber needle = Gate \xc2\xb7 Click Calibrate");
        g.drawText(hint, area.getX() + 14, area.getBottom() - 22, area.getWidth() - 28, 15,
                   juce::Justification::centredLeft, true);
    }
}

void FretMIDIEditor::drawBrightnessMiniBar(juce::Graphics& g, juce::Rectangle<int> area) {
    auto r = area.toFloat().reduced(0.0f, 5.0f);
    g.setColour(juce::Colour(0xff090c12));
    g.fillRoundedRectangle(r, 6.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(r, 6.0f, 1.0f);

    float norm = std::clamp(cachedBrightness, 0.05f, 1.0f);
    auto fill = r.reduced(2.0f).withWidth((r.getWidth() - 4.0f) * norm);
    juce::ColourGradient bg(kAccentTeal, fill.getX(), fill.getCentreY(),
                            kAccentCyan, fill.getRight(), fill.getCentreY(), false);
    g.setGradientFill(bg);
    g.fillRoundedRectangle(fill, 4.0f);
}

void FretMIDIEditor::resized() {
    // Header: 5 Preset Pills centered, Live/Studio + Learn + Tuner + Levels + Pro + All Off right-aligned
    const int pillW = 64;
    const int pillGap = 3;
    audioSetupButton.setBounds(158, 12, 60, 20);
    const int pillStartX = 224;
    for (int i = 0; i < 5; ++i) {
        presetPills[static_cast<size_t>(i)].setBounds(pillStartX + i * (pillW + pillGap), 18, pillW, 28);
    }
    studioModeButton.setBounds(568, 18, 56, 28);
    learnGuitarButton.setBounds(629, 18, 74, 28);
    tunerButton.setBounds(708, 18, 52, 28);
    calibrateButton.setBounds(765, 18, 60, 28);
    advancedButton.setBounds(830, 18, 53, 28);
    panicButton.setBounds(888, 18, 52, 28);

    // Guided "Learn My Guitar" wizard overlay controls (only visible when Learn Mode is active)
    learnSkipButton.setBounds(726, 212, 96, 28);
    learnResetButton.setBounds(828, 212, 96, 28);

    // Simple Quick-Control Deck Row 1: 3 sliders + 5 Multi-Layer Synths + Hear Guitar toggle
    const int deckX = 36;
    const int row1Y = 386;
    const int sW = 148;
    const int sGap = 10;

    auto placeSlider = [&](int idx, juce::Label& lbl, juce::Slider& sl) {
        int x = deckX + idx * (sW + sGap);
        lbl.setBounds(x, row1Y, sW, 14);
        sl.setBounds(x, row1Y + 17, sW, 28);
    };
    placeSlider(0, gainLabel, inputGainSlider);
    placeSlider(1, gateLabel, gateSlider);
    placeSlider(2, sensLabel, sensSlider);
    synthLabel.setBounds(512, row1Y, 282, 14);
    static constexpr int kSynW[5] = {58, 42, 46, 74, 46};
    int sx = 512;
    for (int i = 0; i < 5; ++i) {
        synthPills[static_cast<size_t>(i)].setBounds(sx, row1Y + 17, kSynW[i], 28);
        sx += kSynW[i] + 4;
    }
    dryThruButton.setBounds(806, row1Y + 17, 118, 28);

    // Simple Quick-Control Deck Row 2: Octave Shift + Velocity Feel + BASS OCT + Smart Sustain + CC74 Meter
    const int row2LblY = 452;
    const int row2CtrlY = 469;

    octaveLabel.setBounds(36, row2LblY, 218, 14);
    for (int i = 0; i < 5; ++i) {
        octavePills[static_cast<size_t>(i)].setBounds(36 + i * 44, row2CtrlY, 41, 26);
    }

    velocityLabel.setBounds(266, row2LblY, 280, 14);
    static constexpr int kVelW[4] = {66, 78, 66, 58};
    int vx = 266;
    for (int i = 0; i < 4; ++i) {
        velocityPills[static_cast<size_t>(i)].setBounds(vx, row2CtrlY, kVelW[i], 26);
        vx += kVelW[i] + 4;
    }

    bassOctLabel.setBounds(560, row2LblY, 104, 14);
    bassOctButton.setBounds(560, row2CtrlY, 104, 26);

    holdLabel.setBounds(678, row2LblY, 148, 14);
    holdButton.setBounds(678, row2CtrlY, 148, 26);
    timbreMiniLabel.setBounds(840, row2LblY, 84, 14);

    // Expandable Advanced Pro Deck (only visible when showAdvanced == true)
    if (showAdvanced) {
        const int advX = 36;
        const int advRow1Y = 540;
        const int colW = 140;
        const int gap = 9;

        auto placeCombo = [&](int idx, juce::Label& lbl, juce::ComboBox& cb) {
            int x = advX + idx * (colW + gap);
            lbl.setBounds(x, advRow1Y, colW, 13);
            cb.setBounds(x, advRow1Y + 15, colW, 26);
        };
        placeCombo(0, modeLabel, modeBox);
        placeCombo(1, tuningLabel, tuningBox);
        placeCombo(2, splitZoneLabel, splitZoneBox);
        placeCombo(3, inputProfileLabel, inputProfileBox);
        placeCombo(4, bendModeLabel, bendModeBox);
        placeCombo(5, bendRangeLabel, bendRangeBox);

        // Row 2: Stability + MIDI Ch + Scale Lock + Key + 3-Way MPE Pressure + Toggles
        const int advRow2Y = 590;
        deadzoneLabel.setBounds(36, advRow2Y, 114, 13);
        deadzoneBox.setBounds(36, advRow2Y + 15, 114, 26);

        midiChannelLabel.setBounds(158, advRow2Y, 72, 13);
        midiChannelBox.setBounds(158, advRow2Y + 15, 72, 26);

        scaleTypeLabel.setBounds(238, advRow2Y, 112, 13);
        scaleTypeBox.setBounds(238, advRow2Y + 15, 112, 26);

        scaleRootLabel.setBounds(356, advRow2Y, 58, 13);
        scaleRootBox.setBounds(356, advRow2Y + 15, 58, 26);

        pressureModeLabel.setBounds(422, advRow2Y, 118, 13);
        pressureModeBox.setBounds(422, advRow2Y + 15, 118, 26);

        const int togY = advRow2Y + 15;
        timbreButton.setBounds(552, togY, 118, 26);
        hexMpeButton.setBounds(676, togY, 118, 26);
        virtualMpeButton.setBounds(800, togY, 124, 26);

        // Row 3: Virtual Hexaphonic Per-String Split/Mute Matrix (E2..E4 + Bass/Pad 1-click split)
        const int row3Y = 656;
        for (int s = 0; s < 6; ++s) {
            stringModePills[static_cast<size_t>(s)].setBounds(222 + s * 100, row3Y, 92, 28);
        }
        bassPadSplitButton.setBounds(826, row3Y, 98, 28);
    }
}

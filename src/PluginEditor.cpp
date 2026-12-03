#include "PluginEditor.h"
#include "StandaloneBridge.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
// FretMIDI v15 Editorial Obsidian-Graphite Studio Palette
const juce::Colour kBgTop        = juce::Colour(0xff090b10);
const juce::Colour kBgBottom     = juce::Colour(0xff06080c);
const juce::Colour kHeaderTop    = juce::Colour(0xff111520);
const juce::Colour kHeaderBot    = juce::Colour(0xff0b0e15);
const juce::Colour kCardBg       = juce::Colour(0xff10141d);
const juce::Colour kCardBgDeep   = juce::Colour(0xff0b0e16);
const juce::Colour kWellBg       = juce::Colour(0xff07090f);
const juce::Colour kCardBorder   = juce::Colour(0xff222a3a);
const juce::Colour kCardHiEdge   = juce::Colour(0x14ffffff);

const juce::Colour kAccentTeal   = juce::Colour(0xff38e2c6);  // Active guitar / primary studio accent
const juce::Colour kAccentIce    = juce::Colour(0xff67e8f9);  // Sigur Bow / shimmer highlight
const juce::Colour kAccentOcean  = juce::Colour(0xff0ea5e9);  // Secondary cool teal
const juce::Colour kAccentViolet = juce::Colour(0xffa78bfa);  // Harmonizer / ethereal shimmer / Studio
const juce::Colour kAccentAmber  = juce::Colour(0xfff5a623);  // Pitch bend / noise gate / tape drive
const juce::Colour kAccentGreen  = juce::Colour(0xff34d399);  // In-tune lock / Anti-Feedback / calibrated
const juce::Colour kAccentRed    = juce::Colour(0xfff43f5e);  // Clip / panic / muted

const juce::Colour kTextMain     = juce::Colour(0xffeef2f8);
const juce::Colour kTextSoft     = juce::Colour(0xffb8c4d9);
const juce::Colour kTextMuted    = juce::Colour(0xff7c8aa3);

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

const char* kPresetPillLabels[5] = {"Mk.gee Tape", "Sigur Shimmer", "Dream 9th", "Blade Runner", "Acoustic Mic"};
const char* kPresetPillTips[5] = {
    "Mk.gee Tape: Woody VG-8 cassette tape saturation, warm Dimension chorus, and dynamic MPE expression.",
    "Sigur Shimmer: Bowed cello-guitar + Nordic Glass Choir + open -12/+7/+12 cathedral shimmer with bow-swell pressure.",
    "Dream 9th: Mk.gee Tape layered with Glass Choir + dreamy in-key +5th & +9th harmonizer extensions.",
    "Blade Runner: Deep Sub Organ + sweeping Vangelis CS-80 brass swells + E Minor diatonic 5th harmonizer.",
    "Acoustic Mic: Speaker-Safe Anti-Feedback ON (dry muted) + Acoustic profile + Mk.gee/Sigur Octave Halo for live mic + speaker rigs."
};
const char* kSynthParamIds[5] = {
    "synthMkgee", "synthSigur", "synthSubOrgan", "synthVangelis", "synthGlassChoir"
};
const char* kSynthLabels[5] = {
    "Mk.gee Tape", "Sigur Bow", "Sub Organ", "Vangelis", "Glass Choir"
};
const char* kSynthTips[5] = {
    "Mk.gee Tape: Roland VG-8 woody FM tine transient + cassette wow/flutter + warm tube-tape saturation + Dimension chorus.",
    "Sigur Bow: Bowed cello-guitar harmonic bloom + subtle rosin breath + wide ensemble strings + shimmer swell.",
    "Sub Organ: Deep locked -12 analog sub-sine + warm filtered sub-saw + subtle drawbar foundation.",
    "Vangelis: Blade Runner Yamaha CS-80 3-osc detuned brass/poly swell + resonant SVF envelope + analog drift.",
    "Glass Choir: Nordic crystalline glass harmonic bells + airy open vocal formant choir + octave-up halo."
};
const char* kHarmIntervalLabels[8] = {"-12", "-7", "-5", "+3", "+5", "+7", "+12", "+14"};
const char* kHarmIntervalTips[8] = {
    "Sub-Octave (-12 st): deep foundation one octave below every played note.",
    "Lower Fifth (-7 st / diatonic): rich baritone fifth below.",
    "Lower Fourth (-5 st / diatonic): inverted fourth anchor below.",
    "Upper Third (+3rd in key): lush diatonic harmony third above.",
    "Upper Fourth (+4th in key): open ambient suspended fourth above.",
    "Upper Fifth (+5th in key): soaring Sigur Ros / post-rock fifth above.",
    "Octave Shimmer (+12 st): radiant octave-up angelic halo.",
    "Lush Ninth (+14 st / Oct+2nd in key): dreamy Mk.gee / ambient 9th extension."
};
const char* kOctaveLabels[5] = {"-2", "-1", "0", "+1", "+2"};
const char* kVelocityLabels[4] = {"Natural", "Express", "Punchy", "Fixed"};
const char* kProfileQuickLabels[3] = {"Electric", "Drive", "Acoustic"};
const char* kKeyNames[12] = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};
const char* kScaleBadgeNames[8] = {"", "MAJ", "MIN", "PENT MAJ", "PENT MIN", "BLUES", "DORIAN", "MIXO"};

constexpr int kEditorWidth    = 1040;
constexpr int kSimpleHeight   = 702;
constexpr int kAdvancedHeight = 900;
}  // namespace

// ============================================================================
// Custom Architectural Editorial Studio LookAndFeel
// ============================================================================
FretMIDILookAndFeel::FretMIDILookAndFeel() {
    setColour(juce::TooltipWindow::backgroundColourId, juce::Colour(0xff141925));
    setColour(juce::TooltipWindow::textColourId, kTextMain);
    setColour(juce::TooltipWindow::outlineColourId, kAccentTeal.withAlpha(0.55f));
    setColour(juce::PopupMenu::backgroundColourId, juce::Colour(0xff121722));
    setColour(juce::PopupMenu::textColourId, kTextMain);
    setColour(juce::PopupMenu::highlightedBackgroundColourId, kAccentTeal.withAlpha(0.20f));
    setColour(juce::PopupMenu::highlightedTextColourId, kTextMain);
}

void FretMIDILookAndFeel::drawLinearSlider(juce::Graphics& g, int /*x*/, int /*y*/, int /*width*/, int /*height*/,
                                           float /*sliderPos*/, float /*minSliderPos*/, float /*maxSliderPos*/,
                                           juce::Slider::SliderStyle /*style*/, juce::Slider& slider) {
    auto bounds = slider.getLocalBounds().toFloat().reduced(0.5f, 2.0f);
    const bool hover = slider.isMouseOverOrDragging();
    const bool enabled = slider.isEnabled();
    const juce::Colour accent = slider.findColour(juce::Slider::trackColourId).isTransparent()
        ? kAccentTeal
        : slider.findColour(juce::Slider::trackColourId);

    // Recessed obsidian studio well (flush full-width alignment with header labels!)
    g.setColour(kWellBg);
    g.fillRoundedRectangle(bounds, 5.5f);

    const float pad = 2.0f;
    const float innerLeft = bounds.getX() + pad;
    const float innerRight = bounds.getRight() - pad;
    const float frac = static_cast<float>(std::clamp(slider.valueToProportionOfLength(slider.getValue()), 0.0, 1.0));
    const float fillX = innerLeft + frac * (innerRight - innerLeft);

    if (fillX > innerLeft + 1.0f) {
        juce::Rectangle<float> fillRect(innerLeft, bounds.getY() + pad,
                                        fillX - innerLeft, bounds.getHeight() - 2.0f * pad);
        juce::ColourGradient grad(accent.withAlpha(enabled ? (hover ? 0.24f : 0.16f) : 0.08f),
                                  innerLeft, fillRect.getCentreY(),
                                  accent.withAlpha(enabled ? (hover ? 0.48f : 0.34f) : 0.14f),
                                  fillX, fillRect.getCentreY(), false);
        g.setGradientFill(grad);
        g.fillRoundedRectangle(fillRect, 4.0f);

        // Crisp luminous bottom accent rail
        g.setColour(accent.withAlpha(enabled ? (hover ? 0.95f : 0.78f) : 0.30f));
        g.fillRoundedRectangle(innerLeft, bounds.getBottom() - 3.0f, fillX - innerLeft, 1.8f, 0.9f);

        // Minimal vertical studio thumb indicator
        g.setColour(enabled ? (hover ? juce::Colours::white : accent.brighter(0.35f)) : kTextMuted);
        g.fillRoundedRectangle(std::clamp(fillX - 1.2f, innerLeft, innerRight - 2.2f),
                               bounds.getY() + 3.0f, 2.2f, bounds.getHeight() - 6.0f, 1.1f);
    }

    // Subtle subtle tick marks at 25% / 50% / 75% for architectural hardware feel
    g.setColour(juce::Colour(0x14ffffff));
    for (int t = 1; t <= 3; ++t) {
        const float tx = innerLeft + (static_cast<float>(t) * 0.25f) * (innerRight - innerLeft);
        g.drawVerticalLine(static_cast<int>(tx), bounds.getY() + 4.0f, bounds.getY() + 7.5f);
    }

    // Crisp architectural 1px bezel
    g.setColour(hover ? accent.withAlpha(0.78f) : kCardBorder);
    g.drawRoundedRectangle(bounds, 5.5f, 1.0f);
}

void FretMIDILookAndFeel::drawComboBox(juce::Graphics& g, int width, int height, bool isButtonDown,
                                       int /*buttonX*/, int /*buttonY*/, int /*buttonW*/, int /*buttonH*/,
                                       juce::ComboBox& box) {
    auto bounds = juce::Rectangle<float>(0.5f, 0.5f, static_cast<float>(width) - 1.0f,
                                         static_cast<float>(height) - 1.0f);
    const bool hover = box.isMouseOver() || isButtonDown;
    g.setColour(hover ? juce::Colour(0xff19202e) : juce::Colour(0xff121722));
    g.fillRoundedRectangle(bounds, 6.0f);

    g.setColour(hover ? kAccentTeal.withAlpha(0.68f) : kCardBorder);
    g.drawRoundedRectangle(bounds, 6.0f, 1.0f);

    juce::Path chev;
    const float cx = static_cast<float>(width) - 11.0f;
    const float cy = static_cast<float>(height) * 0.5f;
    chev.startNewSubPath(cx - 3.2f, cy - 1.4f);
    chev.lineTo(cx, cy + 2.0f);
    chev.lineTo(cx + 3.2f, cy - 1.4f);
    g.setColour(hover ? kAccentTeal : kTextMuted);
    g.strokePath(chev, juce::PathStrokeType(1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
}

void FretMIDILookAndFeel::drawPopupMenuBackground(juce::Graphics& g, int width, int height) {
    auto bounds = juce::Rectangle<float>(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
    g.setColour(juce::Colour(0xff121722));
    g.fillRoundedRectangle(bounds, 7.0f);
    g.setColour(kCardBorder.brighter(0.18f));
    g.drawRoundedRectangle(bounds.reduced(0.5f), 7.0f, 1.0f);
}

void FretMIDILookAndFeel::drawToggleButton(juce::Graphics& g, juce::ToggleButton& button,
                                           bool shouldDrawButtonAsHighlighted,
                                           bool /*shouldDrawButtonAsDown*/) {
    const bool enabled = button.isEnabled();
    const bool on = enabled && button.getToggleState();
    const float h = static_cast<float>(button.getHeight());
    const float pillW = 32.0f;
    const float pillH = 17.0f;
    const float pillX = 2.0f;
    const float pillY = (h - pillH) * 0.5f;

    juce::Rectangle<float> pill(pillX, pillY, pillW, pillH);
    if (on) {
        juce::ColourGradient grad(kAccentOcean, pillX, pillY, kAccentTeal, pillX + pillW, pillY, false);
        g.setGradientFill(grad);
        g.fillRoundedRectangle(pill, pillH * 0.5f);
    } else {
        g.setColour(enabled && shouldDrawButtonAsHighlighted ? juce::Colour(0xff232b3c) : juce::Colour(0xff161b26));
        g.fillRoundedRectangle(pill, pillH * 0.5f);
        g.setColour(kCardBorder.withAlpha(enabled ? 0.95f : 0.45f));
        g.drawRoundedRectangle(pill, pillH * 0.5f, 1.0f);
    }

    const float knobD = 11.8f;
    const float knobX = on ? (pillX + pillW - knobD - 2.6f) : (pillX + 2.6f);
    const float knobY = pillY + (pillH - knobD) * 0.5f;
    g.setColour(on ? juce::Colour(0xffffffff) : (enabled ? kTextSoft : kTextMuted.withAlpha(0.4f)));
    g.fillEllipse(knobX, knobY, knobD, knobD);

    g.setColour(!enabled ? kTextMuted.withAlpha(0.45f)
                         : (on ? kTextMain : (shouldDrawButtonAsHighlighted ? kTextMain : kTextSoft)));
    g.setFont(juce::FontOptions(11.2f, on ? juce::Font::bold : juce::Font::plain));
    g.drawText(button.getButtonText(), static_cast<int>(pillX + pillW + 8.0f), 0,
               button.getWidth() - static_cast<int>(pillX + pillW + 9.0f), button.getHeight(),
               juce::Justification::centredLeft, true);
}

void FretMIDILookAndFeel::drawButtonBackground(juce::Graphics& g, juce::Button& button,
                                               const juce::Colour& backgroundColour,
                                               bool shouldDrawButtonAsHighlighted,
                                               bool shouldDrawButtonAsDown) {
    auto bounds = button.getLocalBounds().toFloat().reduced(0.5f);
    const float corner = 6.0f;
    auto base = backgroundColour;
    if (shouldDrawButtonAsDown) base = base.darker(0.14f);
    else if (shouldDrawButtonAsHighlighted) base = base.brighter(0.16f);

    g.setColour(base);
    g.fillRoundedRectangle(bounds, corner);

    const bool isAccent = button.getToggleState() || backgroundColour.getSaturation() > 0.30f;
    if (isAccent) {
        g.setColour(juce::Colour(0x16ffffff));
        g.drawHorizontalLine(static_cast<int>(bounds.getY()) + 1, bounds.getX() + 5.0f, bounds.getRight() - 5.0f);
    }
    g.setColour(isAccent ? base.brighter(0.55f).withAlpha(0.82f)
                         : (shouldDrawButtonAsHighlighted ? kCardBorder.brighter(0.45f) : kCardBorder));
    g.drawRoundedRectangle(bounds, corner, 1.0f);
}

juce::Font FretMIDILookAndFeel::getTextButtonFont(juce::TextButton&, int buttonHeight) {
    return juce::Font(juce::FontOptions(buttonHeight <= 21 ? 9.2f : 11.0f, juce::Font::bold));
}

juce::Font FretMIDILookAndFeel::getComboBoxFont(juce::ComboBox&) {
    return juce::Font(juce::FontOptions(11.0f, juce::Font::plain));
}

// ============================================================================
// FretMIDI v15 Editorial Studio Editor
// ============================================================================
FretMIDIEditor::FretMIDIEditor(FretMIDIProcessor& p)
    : AudioProcessorEditor(&p), proc(p), apvts(p.getAPVTS()) {
    setLookAndFeel(&lnf);
    setResizable(false, false);
    activePresetIdx = std::clamp(proc.getCurrentProgram(), 0, 4);

    // 5 One-Click Studio Preset Pills in header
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

    // Header actions
    studioModeButton.setTooltip(
        "Live (0 ms) vs Studio (+12 ms): Live gives instant zero-delay feel for playing live; "
        "Studio adds an imperceptible 12 ms look-ahead (auto-compensated by DAWs!) for maximum chord & recording accuracy.");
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
        updateRibbonHudButtonStyles();
        repaint();
    };
    addAndMakeVisible(learnGuitarButton);

    learnSkipButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff161c28));
    learnSkipButton.setColour(juce::TextButton::textColourOffId, kTextSoft);
    learnSkipButton.setTooltip("Skip this string (e.g. if using a custom tuning or broken string).");
    learnSkipButton.onClick = [this]() { proc.skipLearnGuitarString(); };
    addChildComponent(learnSkipButton);

    learnResetButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff29151d));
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
        calToastTicksRemaining = 240;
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
        updateRibbonHudButtonStyles();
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

    advancedButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff151a26));
    advancedButton.setColour(juce::TextButton::textColourOffId, kTextSoft);
    advancedButton.setTooltip("Show or hide pro MIDI, scale lock, neck split, pitch-bend, and virtual hex string matrix.");
    advancedButton.onClick = [this]() {
        showAdvanced = !showAdvanced;
        updateAdvancedVisibility();
    };
    addAndMakeVisible(advancedButton);

    panicButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff2c151d));
    panicButton.setColour(juce::TextButton::textColourOffId, juce::Colour(0xfffda4af));
    panicButton.setTooltip("Stops all currently ringing, harmonized, or held MIDI notes immediately.");
    panicButton.onClick = [this]() {
        if (auto* hp = apvts.getParameter("sustainHold")) {
            hp->setValueNotifyingHost(0.0f);
        }
        proc.triggerPanic();
    };
    addAndMakeVisible(panicButton);

    audioSetupButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff101c24));
    audioSetupButton.setColour(juce::TextButton::buttonOnColourId, juce::Colour(0xff101c24));
    audioSetupButton.setColour(juce::TextButton::textColourOffId, kAccentTeal);
    audioSetupButton.setTooltip("Low-Latency CoreAudio Buffer - Click to open Audio/MIDI Device Settings");
    audioSetupButton.onClick = []() { fretmidi::standalone::openAudioSettings(); };
    addChildComponent(audioSetupButton);
    audioSetupButton.setVisible(fretmidi::standalone::isAvailable());

    // Pitch Ribbon Top-HUD Interactive Pills: Auto-Key Sync + Live MIDI Take Recorder + Export .mid
    detectedKeyButton.setTooltip(
        "Auto-Detected Key (Krumhansl-Schmuckler): click to 1-click sync the Harmonizer's Key & Scale!");
    detectedKeyButton.onClick = [this]() {
        if (!hasDetectedKey) return;
        if (auto* pKey = apvts.getParameter("harmKey")) {
            pKey->setValueNotifyingHost(pKey->convertTo0to1(static_cast<float>(detectedKeyRoot)));
        }
        if (auto* pScale = apvts.getParameter("harmScale")) {
            pScale->setValueNotifyingHost(pScale->convertTo0to1(detectedKeyMinor ? 1.0f : 0.0f));
        }
        calSummaryToast = "Synced Harm: " + juce::String(kKeyNames[detectedKeyRoot])
                        + (detectedKeyMinor ? " Min" : " Maj");
        calToastTicksRemaining = 240;
        repaint();
    };
    addAndMakeVisible(detectedKeyButton);

    recMidiButton.setTooltip(
        "Live MIDI Take Recorder: click to start/stop zero-latency MIDI take capture (includes active harmonizer voices!).");
    recMidiButton.onClick = [this]() {
        if (proc.isMidiRecording()) {
            proc.stopMidiRecording();
            cachedMidiRecording = false;
            cachedRecNoteCount = proc.getRecordedNoteCount();
            if (cachedRecNoteCount > 0) {
                calSummaryToast = "Take ready (" + juce::String(cachedRecNoteCount) + " notes)";
                calToastTicksRemaining = 240;
            }
        } else {
            proc.startMidiRecording();
            cachedMidiRecording = true;
            cachedRecNoteCount = 0;
        }
        updateRibbonHudButtonStyles();
        repaint();
    };
    addAndMakeVisible(recMidiButton);

    exportMidiButton.setTooltip(
        "Export your recorded MIDI take directly to ~/Desktop/FretMIDI_Take_HHMMSS.mid (120 BPM Standard MIDI File).");
    exportMidiButton.onClick = [this]() {
        const auto now = juce::Time::getCurrentTime();
        const juce::String fname = "FretMIDI_Take_" + now.formatted("%H%M%S") + ".mid";
        const auto desktop = juce::File::getSpecialLocation(juce::File::userDesktopDirectory);
        const auto outFile = desktop.getChildFile(fname);
        if (proc.exportRecordedMidiToFile(outFile)) {
            cachedMidiRecording = false;
            calSummaryToast = "Saved .mid!";
            calToastTicksRemaining = 260;
        } else {
            calSummaryToast = "Record notes first";
            calToastTicksRemaining = 180;
        }
        updateRibbonHudButtonStyles();
        repaint();
    };
    addAndMakeVisible(exportMidiButton);

    auto styleMacroBar = [this](juce::Slider& sl, juce::Label& lbl, juce::Colour accent,
                                double defaultVal, std::function<juce::String(double)> fmt) {
        sl.setSliderStyle(juce::Slider::LinearHorizontal);
        sl.setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
        sl.setColour(juce::Slider::trackColourId, accent);
        sl.setDoubleClickReturnValue(true, defaultVal);
        sl.textFromValueFunction = std::move(fmt);
        addAndMakeVisible(sl);

        lbl.setFont(juce::FontOptions(9.0f, juce::Font::bold));
        lbl.setColour(juce::Label::textColourId, kTextMuted);
        lbl.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(lbl);
    };

    auto styleLabelVisible = [this](juce::Label& lbl) {
        lbl.setFont(juce::FontOptions(9.0f, juce::Font::bold));
        lbl.setColour(juce::Label::textColourId, kTextMuted);
        lbl.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(lbl);
    };

    auto styleComboVisible = [this](juce::ComboBox& cb, juce::Label& lbl, const juce::StringArray& items) {
        for (int i = 0; i < items.size(); ++i) cb.addItem(items[i], i + 1);
        cb.setColour(juce::ComboBox::textColourId, kTextMain);
        addAndMakeVisible(cb);

        lbl.setFont(juce::FontOptions(9.0f, juce::Font::bold));
        lbl.setColour(juce::Label::textColourId, kTextMuted);
        lbl.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(lbl);
    };

    auto styleComboPro = [this](juce::ComboBox& cb, juce::Label& lbl, const juce::StringArray& items) {
        for (int i = 0; i < items.size(); ++i) cb.addItem(items[i], i + 1);
        cb.setColour(juce::ComboBox::textColourId, kTextMain);
        addChildComponent(cb);

        lbl.setFont(juce::FontOptions(9.0f, juce::Font::bold));
        lbl.setColour(juce::Label::textColourId, kTextMuted);
        lbl.setJustificationType(juce::Justification::centredLeft);
        addChildComponent(lbl);
    };

    auto pctFmt = [](double v) { return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%"; };

    // Card 1: Ethereal Synth Engine (5 Stackable Layers + 5 Studio Macro Bars)
    styleLabelVisible(synthLabel);
    for (int i = 0; i < 5; ++i) {
        auto& sb = synthPills[static_cast<size_t>(i)];
        sb.setButtonText(kSynthLabels[i]);
        sb.setClickingTogglesState(true);
        sb.setTooltip(juce::String(kSynthTips[i]) + " (Click multiple layers to stack!)");
        addAndMakeVisible(sb);
    }
    styleMacroBar(synthSpaceSlider, spaceLabel, kAccentViolet, 0.58, pctFmt);
    styleMacroBar(synthShimmerSlider, shimmerLabel, kAccentIce, 0.45, pctFmt);
    styleMacroBar(synthToneSlider, toneLabel, kAccentTeal, 0.72, pctFmt);
    styleMacroBar(synthDriveSlider, driveLabel, kAccentAmber, 0.30, pctFmt);
    styleMacroBar(synthMixSlider, mixLabel, kAccentTeal, 1.00, pctFmt);

    synthSpaceSlider.setTooltip("Space: Hadamard FDN cavernous reverb size & wetness (double-click to reset).");
    synthShimmerSlider.setTooltip("Shimmer: Octave-up (+12) crystalline feedback shimmer halo (double-click to reset).");
    synthToneSlider.setTooltip("Tone: Silky 2-pole master brightness / low-pass filter (double-click to reset).");
    synthDriveSlider.setTooltip("Tape: Warm Mk.gee asymmetric tube-tape saturation & subtle analog wow/drift.");
    synthMixSlider.setTooltip("Mix: Built-in multi-layer synth output level.");

    // Card 2: Polyphonic In-Key MPE Harmonizer
    styleComboVisible(harmModeBox, harmModeLabel,
                      {"Off", "3rd", "5th", "Oct Halo", "Power 5th", "Triad", "Sigur Open", "Mk.gee Dream", "Custom"});
    styleComboVisible(harmKeyBox, harmKeyLabel,
                      {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"});
    styleComboVisible(harmScaleBox, harmScaleLabel,
                      {"Major", "Minor", "Lydian", "Dorian", "Mixolydian", "Pent Maj", "Pent Min"});
    harmModeBox.setTooltip("Select an instant harmonizer preset or click any interval chips to build custom voicings.");
    harmKeyBox.setTooltip("Musical Key root (C..B) for diatonic in-key harmonizer intervals.");
    harmScaleBox.setTooltip("Scale mode for diatonic harmonizer intervals (Major, Minor, Lydian, Dorian, Pentatonic).");

    harmSnapButton.setTooltip("Snap Custom intervals diatonically into the selected Key & Scale (OFF = fixed chromatic intervals).");
    harmSnapButton.onClick = [this]() {
        if (auto* pSnap = apvts.getParameter("harmSnap")) {
            const bool next = !(pSnap->getValue() > 0.5f);
            pSnap->setValueNotifyingHost(next ? 1.0f : 0.0f);
            cachedHarmSnap = next;
            updateSynthAndHarmStyles();
        }
    };
    addAndMakeVisible(harmSnapButton);

    styleLabelVisible(harmIntervalsLabel);
    for (int i = 0; i < 8; ++i) {
        auto& ib = harmIntervalPills[static_cast<size_t>(i)];
        ib.setButtonText(kHarmIntervalLabels[i]);
        ib.setTooltip(kHarmIntervalTips[i]);
        ib.onClick = [this, i]() {
            const int curMode = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 8);
            uint16_t curMask = static_cast<uint16_t>(
                std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("harmIntervals"))), 0, 255));
            if (curMode != static_cast<int>(fretmidi::MidiHarmonizer::Mode::Custom)) {
                curMask = fretmidi::MidiHarmonizer::presetToIntervals(
                    static_cast<fretmidi::MidiHarmonizer::Mode>(curMode));
            }
            const uint16_t bit = static_cast<uint16_t>(1u << static_cast<unsigned>(i));
            const uint16_t nextMask = static_cast<uint16_t>(curMask ^ bit);

            if (auto* pInt = apvts.getParameter("harmIntervals")) {
                pInt->setValueNotifyingHost(pInt->convertTo0to1(static_cast<float>(nextMask)));
            }
            const int nextMode = (nextMask == 0u)
                ? static_cast<int>(fretmidi::MidiHarmonizer::Mode::Off)
                : static_cast<int>(fretmidi::MidiHarmonizer::Mode::Custom);
            if (auto* pMode = apvts.getParameter("harmMode")) {
                pMode->setValueNotifyingHost(pMode->convertTo0to1(static_cast<float>(nextMode)));
            }
            cachedHarmIntervals = nextMask;
            cachedHarmMode = nextMode;
            updateSynthAndHarmStyles();
        };
        addAndMakeVisible(ib);
    }

    styleMacroBar(harmMixSlider, harmMixLabel, kAccentViolet, 0.76, pctFmt);
    harmMixSlider.setTooltip("Harmony Mix: relative velocity/level of harmonized voices vs your original guitar notes.");

    // Card 3: Input, Anti-Feedback & Performance Controls
    styleMacroBar(inputGainSlider, gainLabel, kAccentTeal, 0.0, [](double v) {
        return juce::String::formatted("%+.1f dB", v);
    });
    styleMacroBar(gateSlider, gateLabel, kAccentAmber, -58.5, [](double v) {
        return juce::String::formatted("%.1f dB", v);
    });
    styleMacroBar(sensSlider, sensLabel, kAccentTeal, 0.50, pctFmt);
    styleLabelVisible(monitorLabel);

    speakerSafeButton.setTooltip(
        "Speaker-Safe Anti-Feedback (NLMS Acoustic Bleed Canceller): negates speaker synth output from your mic "
        "in real time (-20 to -29 dB echo suppression) and mutes raw dry guitar so acoustic mic + speaker playback never howls!");
    speakerSafeButton.onClick = [this]() {
        if (auto* pSafe = apvts.getParameter("speakerSafe")) {
            const bool next = !(pSafe->getValue() > 0.5f);
            pSafe->setValueNotifyingHost(next ? 1.0f : 0.0f);
            if (next) {
                if (auto* pDry = apvts.getParameter("dryThru")) {
                    pDry->setValueNotifyingHost(0.0f);
                }
            }
            cachedSpeakerSafe = next;
            updateSpeakerSafeStyle();
            repaint();
        }
    };
    addAndMakeVisible(speakerSafeButton);
    addAndMakeVisible(dryThruButton);

    holdButton.setTooltip(
        "Smart Chord Freeze / Sustain Hold (also controlled by any MIDI CC64 sustain pedal). "
        "Strumming a new 3+ note chord cleanly swaps the frozen chord.");
    holdButton.onClick = [this]() {
        if (auto* param = apvts.getParameter("sustainHold")) {
            bool cur = param->getValue() > 0.5f;
            param->setValueNotifyingHost(cur ? 0.0f : 1.0f);
        }
        updatePerformancePillStyles();
    };
    addAndMakeVisible(holdButton);

    styleLabelVisible(octaveLabel);
    styleLabelVisible(velocityLabel);
    styleLabelVisible(profileQuickLabel);

    for (int i = 0; i < 5; ++i) {
        auto& b = octavePills[static_cast<size_t>(i)];
        b.setButtonText(kOctaveLabels[i]);
        b.setTooltip("Instant Octave Transpose (" + juce::String(kOctaveLabels[i]) +
                     " oct): safe to switch mid-note with zero stuck notes.");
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
    velocityPills[0].setTooltip("Natural: balanced studio guitar-to-MIDI velocity response.");
    velocityPills[1].setTooltip("Expressive: wide dynamic range for pianos & soft fingerpicking.");
    velocityPills[2].setTooltip("Punchy: hot, compressed velocity curve for synth leads & basslines.");
    velocityPills[3].setTooltip("Fixed (100): even velocity across every note for organs, arps & pads.");

    bassOctButton.setTooltip(
        "Piano-Hand Sub-Bass Doubler (MPE Ch 8): automatically doubles ONLY the lowest sounding note "
        "one octave below (-12 st) for instant deep foundations.");
    bassOctButton.onClick = [this]() {
        if (auto* param = apvts.getParameter("bassOctave")) {
            bool cur = param->getValue() > 0.5f;
            param->setValueNotifyingHost(cur ? 0.0f : 1.0f);
            cachedBassOctEnabled = !cur;
        }
        updatePerformancePillStyles();
    };
    addAndMakeVisible(bassOctButton);

    for (int i = 0; i < 3; ++i) {
        auto& b = profileQuickPills[static_cast<size_t>(i)];
        b.setButtonText(kProfileQuickLabels[i]);
        b.onClick = [this, i]() {
            if (auto* param = apvts.getParameter("inputProfile")) {
                param->setValueNotifyingHost(param->convertTo0to1(static_cast<float>(i)));
            }
            cachedProfileIdx = i;
            updatePerformancePillStyles();
            repaint();
        };
        addAndMakeVisible(b);
    }
    profileQuickPills[0].setTooltip("Electric / Clean DI: balanced passive & active magnetic pickup tracking.");
    profileQuickPills[1].setTooltip("Crunch / Drive: tighter harmonic ghost suppression for overdrive/amp pedals.");
    profileQuickPills[2].setTooltip("Acoustic / Piezo: forensics-verified cross-string bleed guard & gentle fingerstyle hammer-ons.");

    // Advanced Pro Controls (hidden by default)
    styleComboPro(modeBox, modeLabel, {"Poly (6 Strings)", "Mono (Lead)"});
    styleComboPro(tuningBox, tuningLabel, {"Standard (E2)", "Drop D (D2)", "Eb (Eb2)", "Drop C (C2)"});
    styleComboPro(splitZoneBox, splitZoneLabel, {"Full Neck", "Bass <= D3", "Upper >= G3"});
    styleComboPro(inputProfileBox, inputProfileLabel, {"Clean DI", "Crunch / Drive", "Acoustic"});
    styleComboPro(bendModeBox, bendModeLabel, {"Off (Quantized)", "Standard MIDI", "MPE (Ableton)"});
    styleComboPro(bendRangeBox, bendRangeLabel, {"+/- 2 st", "+/- 12 st", "+/- 48 st (MPE)"});
    styleComboPro(deadzoneBox, deadzoneLabel, {"Off (Raw)", "Tight (12 ct)", "Smart (18 ct)", "Firm (25 ct)"});

    juce::StringArray chItems;
    for (int ch = 1; ch <= 16; ++ch) chItems.add("Ch " + juce::String(ch));
    styleComboPro(midiChannelBox, midiChannelLabel, chItems);

    styleComboPro(scaleTypeBox, scaleTypeLabel,
                  {"Off (Chromatic)", "Major", "Minor", "Pent Maj", "Pent Min", "Blues", "Dorian", "Mixolydian"});
    styleComboPro(scaleRootBox, scaleRootLabel,
                  {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"});
    styleComboPro(pressureModeBox, pressureModeLabel, {"Off", "Dynamics", "Bow Swell"});

    addChildComponent(timbreButton);
    addChildComponent(hexMpeButton);
    addChildComponent(virtualMpeButton);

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

    // Tooltips
    inputGainSlider.setTooltip("Boosts or trims your guitar level into the tracker — aim for the teal Sweet Spot on the vertical meter, or click Levels.");
    gateSlider.setTooltip("Ignores quiet pickup hum below the amber Gate marker on the vertical Input Meter.");
    sensSlider.setTooltip("Left = stricter & cleaner; Right = catches softer picking and hammer-ons.");
    dryThruButton.setTooltip("Blend your raw guitar audio with the synth (automatically muted when Anti-Feedback is ON).");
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
    pressureModeBox.setTooltip("MPE Aftertouch: Dynamics tracks sustain loudness; Bow Swell ramps 0->127 over 180ms for orchestral pads.");
    timbreButton.setTooltip("MPE Slide (CC74): picking near the bridge sounds brighter; picking over the neck sounds warmer.");
    hexMpeButton.setTooltip("Virtual Hexaphonic MPE: pins each physical string E2..E4 to its own dedicated MPE channel (Ch 2..7).");
    virtualMpeButton.setTooltip("Exposes the native 'FretMIDI MPE Out' CoreMIDI port so DAWs receive true 6-string MPE.");

    // APVTS Attachments
    gainAtt = std::make_unique<SliderAtt>(apvts, "inputGainDb", inputGainSlider);
    gateAtt = std::make_unique<SliderAtt>(apvts, "noiseGateDb", gateSlider);
    sensAtt = std::make_unique<SliderAtt>(apvts, "sensitivity", sensSlider);
    synthSpaceAtt   = std::make_unique<SliderAtt>(apvts, "synthSpace", synthSpaceSlider);
    synthShimmerAtt = std::make_unique<SliderAtt>(apvts, "synthShimmer", synthShimmerSlider);
    synthToneAtt    = std::make_unique<SliderAtt>(apvts, "synthTone", synthToneSlider);
    synthDriveAtt   = std::make_unique<SliderAtt>(apvts, "synthDrive", synthDriveSlider);
    synthMixAtt     = std::make_unique<SliderAtt>(apvts, "synthMix", synthMixSlider);
    harmMixAtt      = std::make_unique<SliderAtt>(apvts, "harmMix", harmMixSlider);

    for (int i = 0; i < 5; ++i) {
        synthLayerAtt[static_cast<size_t>(i)] =
            std::make_unique<ButtonAtt>(apvts, kSynthParamIds[i], synthPills[static_cast<size_t>(i)]);
    }
    dryThruAtt = std::make_unique<ButtonAtt>(apvts, "dryThru", dryThruButton);

    harmModeAtt  = std::make_unique<ComboAtt>(apvts, "harmMode", harmModeBox);
    harmKeyAtt   = std::make_unique<ComboAtt>(apvts, "harmKey", harmKeyBox);
    harmScaleAtt = std::make_unique<ComboAtt>(apvts, "harmScale", harmScaleBox);

    modeAtt         = std::make_unique<ComboAtt>(apvts, "trackingMode", modeBox);
    tuningAtt       = std::make_unique<ComboAtt>(apvts, "tuningRange", tuningBox);
    splitZoneAtt    = std::make_unique<ComboAtt>(apvts, "splitZone", splitZoneBox);
    inputProfileAtt = std::make_unique<ComboAtt>(apvts, "inputProfile", inputProfileBox);
    bendModeAtt     = std::make_unique<ComboAtt>(apvts, "bendMode", bendModeBox);
    bendRangeAtt    = std::make_unique<ComboAtt>(apvts, "bendRange", bendRangeBox);
    deadzoneAtt     = std::make_unique<ComboAtt>(apvts, "bendDeadzone", deadzoneBox);
    midiChannelAtt  = std::make_unique<ComboAtt>(apvts, "midiChannel", midiChannelBox);
    scaleTypeAtt    = std::make_unique<ComboAtt>(apvts, "scaleType", scaleTypeBox);
    scaleRootAtt    = std::make_unique<ComboAtt>(apvts, "scaleRoot", scaleRootBox);
    pressureModeAtt = std::make_unique<ComboAtt>(apvts, "emitPressure", pressureModeBox);

    timbreAtt     = std::make_unique<ButtonAtt>(apvts, "emitTimbre", timbreButton);
    hexMpeAtt     = std::make_unique<ButtonAtt>(apvts, "hexStringMpe", hexMpeButton);
    virtualMpeAtt = std::make_unique<ButtonAtt>(apvts, "virtualMpeOut", virtualMpeButton);

    // Sync initial cached UI state
    cachedOctaveIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("octaveShift")), 0, 4);
    cachedVelocityIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("velocityMode")), 0, 3);
    cachedProfileIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("inputProfile")), 0, 2);
    cachedBassOctEnabled = (*apvts.getRawParameterValue("bassOctave") > 0.5f);
    cachedSpeakerSafe = (*apvts.getRawParameterValue("speakerSafe") > 0.5f);
    cachedSynthMask = 0u;
    for (int i = 0; i < 5; ++i) {
        if (*apvts.getRawParameterValue(kSynthParamIds[i]) > 0.5f) {
            cachedSynthMask |= (1u << static_cast<unsigned>(i));
        }
    }
    cachedHarmMode = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 8);
    cachedHarmIntervals = static_cast<uint16_t>(
        std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("harmIntervals"))), 0, 255));
    cachedHarmSnap = (*apvts.getRawParameterValue("harmSnap") > 0.5f);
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

    updateSynthAndHarmStyles();
    updatePerformancePillStyles();
    updateSpeakerSafeStyle();
    updateRibbonHudButtonStyles();
    updateStudioModeButtonStyle();
    updateLearnGuitarButtonStyle();
    updateTunerButtonStyle();
    updateStringMatrixStyles();
    updateAdvancedVisibility();
    startTimerHz(60);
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
        const auto bg = sel ? kAccentTeal.withAlpha(0.20f) : juce::Colour(0xff141925);
        const auto fg = sel ? kAccentTeal : kTextSoft;
        btn.setToggleState(sel, juce::dontSendNotification);
        btn.setColour(juce::TextButton::buttonColourId, bg);
        btn.setColour(juce::TextButton::buttonOnColourId, bg);
        btn.setColour(juce::TextButton::textColourOffId, fg);
        btn.setColour(juce::TextButton::textColourOnId, fg);
    }
}

void FretMIDIEditor::updateSynthAndHarmStyles() {
    static const juce::Colour kLayerAccents[5] = {
        kAccentTeal,    // Mk.gee Tape
        kAccentIce,     // Sigur Bow
        kAccentAmber,   // Sub Organ
        juce::Colour(0xfffbbf24),  // Vangelis
        kAccentViolet   // Glass Choir
    };
    for (int i = 0; i < 5; ++i) {
        auto& sb = synthPills[static_cast<size_t>(i)];
        const bool on = (cachedSynthMask & (1u << static_cast<unsigned>(i))) != 0u;
        const juce::Colour accent = kLayerAccents[i];
        const auto sBg = on ? accent.withAlpha(0.22f) : juce::Colour(0xff131823);
        const auto sFg = on ? accent.brighter(0.18f) : kTextSoft;
        sb.setToggleState(on, juce::dontSendNotification);
        sb.setColour(juce::TextButton::buttonColourId, sBg);
        sb.setColour(juce::TextButton::buttonOnColourId, sBg);
        sb.setColour(juce::TextButton::textColourOffId, sFg);
        sb.setColour(juce::TextButton::textColourOnId, sFg);
    }

    // Active interval chips: mirror preset voicings OR Custom bitmask cleanly!
    const uint16_t effectiveMask =
        (cachedHarmMode == static_cast<int>(fretmidi::MidiHarmonizer::Mode::Custom))
            ? cachedHarmIntervals
            : fretmidi::MidiHarmonizer::presetToIntervals(
                  static_cast<fretmidi::MidiHarmonizer::Mode>(cachedHarmMode));

    for (int i = 0; i < 8; ++i) {
        auto& ib = harmIntervalPills[static_cast<size_t>(i)];
        const bool active = (effectiveMask & (1u << static_cast<unsigned>(i))) != 0u;
        const bool isCustom = (cachedHarmMode == static_cast<int>(fretmidi::MidiHarmonizer::Mode::Custom));
        const auto bg = active ? kAccentViolet.withAlpha(isCustom ? 0.28f : 0.20f) : juce::Colour(0xff121722);
        const auto fg = active ? juce::Colour(0xffede9fe) : kTextMuted;
        ib.setToggleState(active, juce::dontSendNotification);
        ib.setColour(juce::TextButton::buttonColourId, bg);
        ib.setColour(juce::TextButton::buttonOnColourId, bg);
        ib.setColour(juce::TextButton::textColourOffId, fg);
        ib.setColour(juce::TextButton::textColourOnId, fg);
    }

    const bool snapOn = cachedHarmSnap;
    const auto snBg = snapOn ? kAccentViolet.withAlpha(0.22f) : juce::Colour(0xff131823);
    const auto snFg = snapOn ? kAccentViolet.brighter(0.25f) : kTextMuted;
    harmSnapButton.setToggleState(snapOn, juce::dontSendNotification);
    harmSnapButton.setButtonText(snapOn ? "In-Key" : "Chrom");
    harmSnapButton.setColour(juce::TextButton::buttonColourId, snBg);
    harmSnapButton.setColour(juce::TextButton::buttonOnColourId, snBg);
    harmSnapButton.setColour(juce::TextButton::textColourOffId, snFg);
    harmSnapButton.setColour(juce::TextButton::textColourOnId, snFg);
}

void FretMIDIEditor::updateSpeakerSafeStyle() {
    const bool on = cachedSpeakerSafe;
    juce::String txt = "Anti-Feedback";
    if (on) {
        if (cachedBleedErleDb >= 1.5f) {
            txt = juce::String::fromUTF8("Anti-Feedback \xc2\xb7 -")
                + juce::String(static_cast<int>(std::lround(cachedBleedErleDb))) + " dB";
        } else {
            txt = juce::String::fromUTF8("Anti-Feedback \xc2\xb7 ON");
        }
    }
    const auto bg = on ? kAccentGreen.withAlpha(0.22f) : juce::Colour(0xff141925);
    const auto fg = on ? kAccentGreen : kTextSoft;
    speakerSafeButton.setToggleState(on, juce::dontSendNotification);
    speakerSafeButton.setButtonText(txt);
    speakerSafeButton.setColour(juce::TextButton::buttonColourId, bg);
    speakerSafeButton.setColour(juce::TextButton::buttonOnColourId, bg);
    speakerSafeButton.setColour(juce::TextButton::textColourOffId, fg);
    speakerSafeButton.setColour(juce::TextButton::textColourOnId, fg);

    dryThruButton.setEnabled(!on);
}

void FretMIDIEditor::updateRibbonHudButtonStyles() {
    const bool showHud = !cachedLearnActive && !cachedTunerMode;
    detectedKeyButton.setVisible(showHud);
    recMidiButton.setVisible(showHud);
    exportMidiButton.setVisible(showHud);

    // Detected Key pill
    const juce::String keyTxt = hasDetectedKey
        ? ("KEY: " + juce::String(kKeyNames[detectedKeyRoot]) + (detectedKeyMinor ? " MIN" : " MAJ"))
        : "KEY: --";
    detectedKeyButton.setButtonText(keyTxt);
    const auto kBg = hasDetectedKey ? kAccentViolet.withAlpha(0.18f) : juce::Colour(0xff131823);
    const auto kFg = hasDetectedKey ? juce::Colour(0xffdfd6ff) : kTextMuted;
    detectedKeyButton.setToggleState(hasDetectedKey, juce::dontSendNotification);
    detectedKeyButton.setColour(juce::TextButton::buttonColourId, kBg);
    detectedKeyButton.setColour(juce::TextButton::buttonOnColourId, kBg);
    detectedKeyButton.setColour(juce::TextButton::textColourOffId, kFg);
    detectedKeyButton.setColour(juce::TextButton::textColourOnId, kFg);

    // Live MIDI Take Recorder button
    const bool rec = cachedMidiRecording;
    const juce::String recTxt = rec
        ? (juce::String::fromUTF8("\xe2\x97\x8f ") + juce::String(cachedRecNoteCount))
        : juce::String::fromUTF8("\xe2\x97\x8f Rec");
    recMidiButton.setButtonText(recTxt);
    recMidiButton.setToggleState(rec, juce::dontSendNotification);
    const auto rBg = rec ? kAccentRed.withAlpha(0.28f) : juce::Colour(0xff141925);
    const auto rFg = rec ? juce::Colour(0xffffb3c1) : kTextSoft;
    recMidiButton.setColour(juce::TextButton::buttonColourId, rBg);
    recMidiButton.setColour(juce::TextButton::buttonOnColourId, rBg);
    recMidiButton.setColour(juce::TextButton::textColourOffId, rFg);
    recMidiButton.setColour(juce::TextButton::textColourOnId, rFg);

    // Export .mid button
    const bool hasTake = (cachedRecNoteCount > 0);
    exportMidiButton.setEnabled(hasTake);
    exportMidiButton.setToggleState(hasTake && !rec, juce::dontSendNotification);
    const auto eBg = hasTake ? kAccentTeal.withAlpha(0.20f) : juce::Colour(0xff111620);
    const auto eFg = hasTake ? kAccentTeal : kTextMuted.withAlpha(0.55f);
    exportMidiButton.setColour(juce::TextButton::buttonColourId, eBg);
    exportMidiButton.setColour(juce::TextButton::buttonOnColourId, eBg);
    exportMidiButton.setColour(juce::TextButton::textColourOffId, eFg);
    exportMidiButton.setColour(juce::TextButton::textColourOnId, eFg);
}

void FretMIDIEditor::updateAutoKeyDetector() {
    // Decaying 12-bin pitch-class histogram (~4.5 s half-life at 60 Hz)
    for (float& h : keyHist) h *= 0.9965f;

    int lowest = 128;
    for (const auto& v : cachedVoices) {
        if (!v.active) continue;
        const int n = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
        lowest = std::min(lowest, n);
    }
    for (const auto& v : cachedVoices) {
        if (!v.active) continue;
        const int n = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
        const int pc = ((n % 12) + 12) % 12;
        const float bassW = (n == lowest) ? 1.35f : 1.0f;
        keyHist[static_cast<size_t>(pc)] += (0.03f + 0.05f * std::clamp(v.velocity, 0.1f, 1.0f)) * bassW;
    }

    float total = 0.0f;
    for (float h : keyHist) total += h;
    if (total < 0.25f) return;

    // Krumhansl-Schmuckler empirical major & minor tonal hierarchy profiles
    static constexpr float kMajProf[12] = {6.35f, 2.23f, 3.48f, 2.33f, 4.38f, 4.09f, 2.52f, 5.19f, 2.39f, 3.66f, 2.29f, 2.88f};
    static constexpr float kMinProf[12] = {6.33f, 2.68f, 3.52f, 5.38f, 2.60f, 3.53f, 2.54f, 4.75f, 3.98f, 2.69f, 3.34f, 3.17f};

    const float meanH = total / 12.0f;
    float varH = 1e-8f;
    for (float h : keyHist) {
        const float d = h - meanH;
        varH += d * d;
    }
    const float invNormH = 1.0f / std::sqrt(varH);

    auto corrFor = [&](int root, const float prof[12]) -> float {
        float meanP = 0.0f;
        for (int i = 0; i < 12; ++i) meanP += prof[i];
        meanP /= 12.0f;
        float dot = 0.0f, varP = 1e-8f;
        for (int i = 0; i < 12; ++i) {
            const float dh = keyHist[static_cast<size_t>((root + i) % 12)] - meanH;
            const float dp = prof[i] - meanP;
            dot += dh * dp;
            varP += dp * dp;
        }
        return dot * invNormH / std::sqrt(varP);
    };

    int bestRoot = detectedKeyRoot;
    bool bestMinor = detectedKeyMinor;
    float bestScore = -2.0f;
    for (int r = 0; r < 12; ++r) {
        const float sMaj = corrFor(r, kMajProf);
        if (sMaj > bestScore) { bestScore = sMaj; bestRoot = r; bestMinor = false; }
        const float sMin = corrFor(r, kMinProf);
        if (sMin > bestScore) { bestScore = sMin; bestRoot = r; bestMinor = true; }
    }

    if (bestScore > 0.25f) {
        const bool changed = (!hasDetectedKey || bestRoot != detectedKeyRoot || bestMinor != detectedKeyMinor);
        hasDetectedKey = true;
        detectedKeyRoot = bestRoot;
        detectedKeyMinor = bestMinor;
        if (changed) updateRibbonHudButtonStyles();
    }
}

void FretMIDIEditor::updatePerformancePillStyles() {
    for (int i = 0; i < 5; ++i) {
        auto& btn = octavePills[static_cast<size_t>(i)];
        const bool sel = (i == cachedOctaveIdx);
        const bool shifted = sel && (i != 2);
        const auto bg = shifted ? kAccentAmber.withAlpha(0.22f)
                                : (sel ? kAccentTeal.withAlpha(0.20f) : juce::Colour(0xff131823));
        const auto fg = shifted ? kAccentAmber : (sel ? kAccentTeal : kTextMuted);
        btn.setToggleState(sel, juce::dontSendNotification);
        btn.setColour(juce::TextButton::buttonColourId, bg);
        btn.setColour(juce::TextButton::buttonOnColourId, bg);
        btn.setColour(juce::TextButton::textColourOffId, fg);
        btn.setColour(juce::TextButton::textColourOnId, fg);
    }

    for (int i = 0; i < 4; ++i) {
        auto& btn = velocityPills[static_cast<size_t>(i)];
        const bool sel = (i == cachedVelocityIdx);
        const auto bg = sel ? kAccentOcean.withAlpha(0.22f) : juce::Colour(0xff131823);
        const auto fg = sel ? kAccentTeal : kTextMuted;
        btn.setToggleState(sel, juce::dontSendNotification);
        btn.setColour(juce::TextButton::buttonColourId, bg);
        btn.setColour(juce::TextButton::buttonOnColourId, bg);
        btn.setColour(juce::TextButton::textColourOffId, fg);
        btn.setColour(juce::TextButton::textColourOnId, fg);
    }

    for (int i = 0; i < 3; ++i) {
        auto& btn = profileQuickPills[static_cast<size_t>(i)];
        const bool sel = (i == cachedProfileIdx);
        const juce::Colour col = (i == 1) ? kAccentAmber : ((i == 2) ? kAccentGreen : kAccentTeal);
        const auto bg = sel ? col.withAlpha(0.20f) : juce::Colour(0xff131823);
        const auto fg = sel ? col : kTextMuted;
        btn.setToggleState(sel, juce::dontSendNotification);
        btn.setColour(juce::TextButton::buttonColourId, bg);
        btn.setColour(juce::TextButton::buttonOnColourId, bg);
        btn.setColour(juce::TextButton::textColourOffId, fg);
        btn.setColour(juce::TextButton::textColourOnId, fg);
    }

    const bool bassOn = cachedBassOctEnabled;
    const bool bassActive = bassOn && cachedBassOct.active;
    const auto bBg = bassActive ? kAccentAmber.withAlpha(0.26f)
                                : (bassOn ? kAccentTeal.withAlpha(0.20f) : juce::Colour(0xff131823));
    const auto bFg = bassActive ? kAccentAmber : (bassOn ? kAccentTeal : kTextSoft);
    bassOctButton.setToggleState(bassOn, juce::dontSendNotification);
    bassOctButton.setButtonText(bassActive ? ("SUB " + midiToNoteName(cachedBassOct.emittedMidiNote))
                                           : (bassOn ? "BASS -1 ON" : "BASS -1"));
    bassOctButton.setColour(juce::TextButton::buttonColourId, bBg);
    bassOctButton.setColour(juce::TextButton::buttonOnColourId, bBg);
    bassOctButton.setColour(juce::TextButton::textColourOffId, bFg);
    bassOctButton.setColour(juce::TextButton::textColourOnId, bFg);

    const bool holdOn = cachedSustainActive || (*apvts.getRawParameterValue("sustainHold") > 0.5f);
    const auto hBg = holdOn ? kAccentViolet.withAlpha(0.26f) : juce::Colour(0xff141925);
    const auto hFg = holdOn ? juce::Colour(0xffede9fe) : kTextSoft;
    holdButton.setToggleState(holdOn, juce::dontSendNotification);
    holdButton.setButtonText(holdOn ? juce::String::fromUTF8("HOLDING \xc2\xb7 CC64") : "HOLD (CC64)");
    holdButton.setColour(juce::TextButton::buttonColourId, hBg);
    holdButton.setColour(juce::TextButton::buttonOnColourId, hBg);
    holdButton.setColour(juce::TextButton::textColourOffId, hFg);
    holdButton.setColour(juce::TextButton::textColourOnId, hFg);
}

void FretMIDIEditor::updateStudioModeButtonStyle() {
    const bool on = cachedStudioMode;
    const auto bg = on ? kAccentViolet.withAlpha(0.26f) : juce::Colour(0xff141c27);
    const auto fg = on ? juce::Colour(0xffede9fe) : kAccentTeal;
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
    const auto bg = active ? kAccentAmber.withAlpha(0.26f)
                           : (cal ? kAccentGreen.withAlpha(0.20f) : juce::Colour(0xff141925));
    const auto fg = active ? kAccentAmber : (cal ? kAccentGreen : kTextSoft);
    learnGuitarButton.setToggleState(active || cal, juce::dontSendNotification);
    learnGuitarButton.setButtonText(active ? "Cancel" : (cal ? "My Guitar" : "Learn"));
    learnGuitarButton.setColour(juce::TextButton::buttonColourId, bg);
    learnGuitarButton.setColour(juce::TextButton::buttonOnColourId, bg);
    learnGuitarButton.setColour(juce::TextButton::textColourOffId, fg);
    learnGuitarButton.setColour(juce::TextButton::textColourOnId, fg);
}

void FretMIDIEditor::updateTunerButtonStyle() {
    const bool on = cachedTunerMode;
    const auto bg = on ? kAccentAmber.withAlpha(0.26f) : juce::Colour(0xff141925);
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
        juce::Colour bg = juce::Colour(0xff131823);
        juce::Colour fg = kTextSoft;
        if (m == 1) { bg = kAccentAmber.withAlpha(0.24f); fg = kAccentAmber; }
        else if (m == 2) { bg = kAccentTeal.withAlpha(0.22f); fg = kAccentTeal; }
        else if (m == 3) { bg = kAccentRed.withAlpha(0.22f); fg = juce::Colour(0xfffda4af); }
        btn.setColour(juce::TextButton::buttonColourId, bg);
        btn.setColour(juce::TextButton::buttonOnColourId, bg);
        btn.setColour(juce::TextButton::textColourOffId, fg);
        btn.setColour(juce::TextButton::textColourOnId, fg);
    }

    const bool isSplitNow = (cachedStrModes[0] == 1 && cachedStrModes[1] == 1 &&
                             cachedStrModes[2] == 0 && cachedStrModes[3] == 0 &&
                             cachedStrModes[4] == 0 && cachedStrModes[5] == 0);
    const auto spBg = isSplitNow ? kAccentOcean.withAlpha(0.24f) : juce::Colour(0xff141925);
    const auto spFg = isSplitNow ? kAccentTeal : kTextSoft;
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
    const auto bg = running ? kAccentAmber.withAlpha(0.24f) : juce::Colour(0xff141925);
    const auto fg = running ? kAccentAmber : kTextSoft;
    calibrateButton.setButtonText(running ? "Cancel" : "Levels");
    calibrateButton.setToggleState(running, juce::dontSendNotification);
    calibrateButton.setColour(juce::TextButton::buttonColourId, bg);
    calibrateButton.setColour(juce::TextButton::buttonOnColourId, bg);
    calibrateButton.setColour(juce::TextButton::textColourOffId, fg);
    calibrateButton.setColour(juce::TextButton::textColourOnId, fg);
}

void FretMIDIEditor::updateAdvancedVisibility() {
    const auto bg = showAdvanced ? kAccentOcean.withAlpha(0.22f) : juce::Colour(0xff141925);
    const auto fg = showAdvanced ? kAccentTeal : kTextSoft;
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

void FretMIDIEditor::pushRibbonFrame() {
    RibbonFrame frame{};
    for (int i = 0; i < fretmidi::MidiStateMachine::MAX_VOICES; ++i) {
        const auto& v = cachedVoices[static_cast<size_t>(i)];
        auto& dst = frame.voices[static_cast<size_t>(i)];
        dst.active = v.active;
        if (v.active) {
            const int baseMidi = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
            dst.midiNote = baseMidi;
            dst.contMidi = (v.continuousMidi > 10.0f)
                ? (static_cast<float>(baseMidi) + v.bendSemitones)
                : static_cast<float>(baseMidi);
            dst.velocity = v.velocity;
            dst.bendSemis = v.bendSemitones;
            dst.latched = v.latched;
            dst.stringIndex = v.stringIndex;
        }
    }
    frame.harmCount = cachedHarmCount;
    frame.harmNotes = cachedHarmNotes;

    ribbonRing[static_cast<size_t>(ribbonHead)] = frame;
    ribbonHead = (ribbonHead + 1) % kRibbonFrames;
    if (ribbonCount < kRibbonFrames) ++ribbonCount;
    ++ribbonTick;
}

void FretMIDIEditor::syncForSnapshot(bool expandAdvanced) {
    showAdvanced = expandAdvanced;
    updateAdvancedVisibility();
    timerCallback();

    // If invoked headless for static Retina UI verification while a chord is actively ringing,
    // advance the ribbon buffer with the live held telemetry so the scrolling pitch ribbon is populated cleanly.
    bool anyVoice = false;
    for (const auto& v : cachedVoices) {
        if (v.active) { anyVoice = true; break; }
    }
    if (anyVoice && ribbonCount < 110) {
        for (int k = 0; k < 120; ++k) {
            updateAutoKeyDetector();
            pushRibbonFrame();
        }
        updateRibbonHudButtonStyles();
        repaint();
    }
}

void FretMIDIEditor::timerCallback() {
    cachedVoices = proc.getVoiceTelemetry();
    cachedHarmCount = proc.getActiveHarmonyNotes(cachedHarmNotes.data(),
                                                 fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES);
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
        updateRibbonHudButtonStyles();
    }
    const bool studioOn = proc.isStudioMode();
    if (studioOn != cachedStudioMode) {
        cachedStudioMode = studioOn;
        updateStudioModeButtonStyle();
    }
    if (proc.pollAndPersistCompletedGuitarProfile()) {
        calSummaryToast = juce::String::fromUTF8("My Guitar learned \xc2\xb7 6-string profile saved");
        calToastTicksRemaining = 360;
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
        updateRibbonHudButtonStyles();
    }

    const bool recNow = proc.isMidiRecording();
    const int recNotesNow = proc.getRecordedNoteCount();
    if (recNow != cachedMidiRecording || recNotesNow != cachedRecNoteCount) {
        cachedMidiRecording = recNow;
        cachedRecNoteCount = recNotesNow;
        updateRibbonHudButtonStyles();
    }
    if (cachedTunerMode && cachedTuner.detected && std::abs(cachedTuner.cents) > 3.0f) {
        strobePhase += std::clamp(cachedTuner.cents * 0.025f, -0.9f, 0.9f);
        if (strobePhase > 100.0f) strobePhase -= 100.0f;
        if (strobePhase < -100.0f) strobePhase += 100.0f;
    }

    // Poll lock-free Auto-Calibrate telemetry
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
        calToastTicksRemaining = 330;  // ~5.5 seconds at 60 Hz
        proc.acknowledgeCalibrationIdle();
        cachedCal = proc.getCalibrationTelemetry();
    }
    if (cachedCal.phase != prevPhase) {
        updateCalibrateButtonStyle();
    }
    if (calToastTicksRemaining > 0) calToastTicksRemaining--;

    // Sync synth layers, harmonizer, anti-feedback, and performance pills with automation/presets
    uint32_t synMaskNow = 0u;
    for (int i = 0; i < 5; ++i) {
        if (*apvts.getRawParameterValue(kSynthParamIds[i]) > 0.5f) {
            synMaskNow |= (1u << static_cast<unsigned>(i));
        }
    }
    const int hModeNow = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 8);
    const uint16_t hMaskNow = static_cast<uint16_t>(
        std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("harmIntervals"))), 0, 255));
    const bool hSnapNow = (*apvts.getRawParameterValue("harmSnap") > 0.5f);

    if (synMaskNow != cachedSynthMask || hModeNow != cachedHarmMode ||
        hMaskNow != cachedHarmIntervals || hSnapNow != cachedHarmSnap) {
        cachedSynthMask = synMaskNow;
        cachedHarmMode = hModeNow;
        cachedHarmIntervals = hMaskNow;
        cachedHarmSnap = hSnapNow;
        updateSynthAndHarmStyles();
    }

    const bool spkSafeNow = (*apvts.getRawParameterValue("speakerSafe") > 0.5f);
    const float erleNow = proc.getBleedErleDb();
    const bool lockedNow = proc.isBleedDelayLocked();
    if (spkSafeNow != cachedSpeakerSafe || std::abs(erleNow - cachedBleedErleDb) >= 0.8f ||
        lockedNow != cachedBleedLocked) {
        cachedSpeakerSafe = spkSafeNow;
        cachedBleedErleDb = erleNow;
        cachedBleedLocked = lockedNow;
        updateSpeakerSafeStyle();
    }

    const int octIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("octaveShift")), 0, 4);
    const int velIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("velocityMode")), 0, 3);
    const int profIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("inputProfile")), 0, 2);
    const bool sust = proc.isSustainActive();
    const bool bassEn = (*apvts.getRawParameterValue("bassOctave") > 0.5f);
    if (octIdx != cachedOctaveIdx || velIdx != cachedVelocityIdx || profIdx != cachedProfileIdx ||
        sust != cachedSustainActive || bassEn != cachedBassOctEnabled ||
        prevBass.active != cachedBassOct.active || prevBass.emittedMidiNote != cachedBassOct.emittedMidiNote) {
        cachedOctaveIdx = octIdx;
        cachedVelocityIdx = velIdx;
        cachedProfileIdx = profIdx;
        cachedSustainActive = sust;
        cachedBassOctEnabled = bassEn;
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

    smoothedPeakHold = std::max(cachedPeak, smoothedPeakHold * 0.96f);
    pulsePhase += 0.055f;
    if (pulsePhase > 6.283185f) pulsePhase -= 6.283185f;

    // Update damped pluck-vibration shimmer per string (60 Hz smooth decay)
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
            stringPluckEnv[su] *= 0.80f;
        } else {
            stringPluckEnv[su] *= 0.91f;
        }
        if (stringPluckEnv[su] < 0.02f) stringPluckEnv[su] = 0.0f;
        prevStringMidi[su] = curStrMidi[su];
    }

    updateAutoKeyDetector();
    pushRibbonFrame();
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
    uint16_t pcMask = 0u;
    int lowest = 128;
    int count = 0;
    for (const auto& v : voices) {
        if (!v.active) continue;
        const int n = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
        pcMask |= static_cast<uint16_t>(1u << static_cast<unsigned>(((n % 12) + 12) % 12));
        lowest = std::min(lowest, n);
        ++count;
    }
    if (count < 2) return {};

    auto popcnt12 = [](uint16_t m) -> int {
        int c = 0;
        for (int b = 0; b < 12; ++b) if ((m & (1u << b)) != 0u) ++c;
        return c;
    };

    const int uniquePcs = popcnt12(pcMask);
    const int bassPc = ((lowest % 12) + 12) % 12;
    if (uniquePcs == 2) {
        if ((pcMask & (1u << ((bassPc + 7) % 12))) != 0u) {
            return juce::String(pcNames[bassPc]) + "5";
        }
        return {};
    }
    if (uniquePcs < 3) return {};

    // Extended Jazz / Neo-Soul / Studio Chord Template Table
    // reqMask: required intervals from root; allowMask: all valid chord tones (incl. optional 5th / 9th)
    struct ChordTpl {
        const char* suffix;
        uint16_t reqMask;
        uint16_t allowMask;
        int priority;
    };
    constexpr auto B = [](int iv) constexpr -> uint16_t { return static_cast<uint16_t>(1u << iv); };
    static constexpr ChordTpl kTemplates[] = {
        // 13ths (with & without 5th/9th shell voicings)
        {"13(b9)", B(0)|B(4)|B(10)|B(9)|B(1),      B(0)|B(4)|B(7)|B(10)|B(9)|B(1),      11},
        {"maj13",  B(0)|B(4)|B(11)|B(9),           B(0)|B(4)|B(7)|B(11)|B(2)|B(9),      10},
        {"13",     B(0)|B(4)|B(10)|B(9),           B(0)|B(4)|B(7)|B(10)|B(2)|B(9),      10},

        // 11ths
        {"m11",    B(0)|B(3)|B(10)|B(5),           B(0)|B(3)|B(7)|B(10)|B(2)|B(5),      10},
        {"11",     B(0)|B(10)|B(2)|B(5),           B(0)|B(4)|B(7)|B(10)|B(2)|B(5),       9},
        {"11",     B(0)|B(4)|B(10)|B(5),           B(0)|B(4)|B(7)|B(10)|B(2)|B(5),       8},

        // 9ths & Altered Dominants
        {"maj9",   B(0)|B(4)|B(11)|B(2),           B(0)|B(4)|B(7)|B(11)|B(2),           10},
        {"m9",     B(0)|B(3)|B(10)|B(2),           B(0)|B(3)|B(7)|B(10)|B(2),           10},
        {"9sus4",  B(0)|B(5)|B(10)|B(2),           B(0)|B(5)|B(7)|B(10)|B(2),           10},
        {"9",      B(0)|B(4)|B(10)|B(2),           B(0)|B(4)|B(7)|B(10)|B(2),           10},
        {"7#9",    B(0)|B(4)|B(10)|B(3),           B(0)|B(4)|B(7)|B(10)|B(3),           10},
        {"7b9",    B(0)|B(4)|B(10)|B(1),           B(0)|B(4)|B(7)|B(10)|B(1),           10},

        // 6/9, 6ths, Add9
        {"6/9",    B(0)|B(4)|B(9)|B(2),            B(0)|B(4)|B(7)|B(9)|B(2),             9},
        {"add9",   B(0)|B(4)|B(7)|B(2),            B(0)|B(4)|B(7)|B(2),                  8},
        {"madd9",  B(0)|B(3)|B(7)|B(2),            B(0)|B(3)|B(7)|B(2),                  8},
        {"6",      B(0)|B(4)|B(7)|B(9),            B(0)|B(4)|B(7)|B(9),                  7},
        {"m6",     B(0)|B(3)|B(7)|B(9),            B(0)|B(3)|B(7)|B(9),                  7},

        // 7ths
        {"mMaj7",  B(0)|B(3)|B(11),                B(0)|B(3)|B(7)|B(11),                 9},
        {"maj7",   B(0)|B(4)|B(11),                B(0)|B(4)|B(7)|B(11),                 9},
        {"m7b5",   B(0)|B(3)|B(6)|B(10),           B(0)|B(3)|B(6)|B(10),                 9},
        {"dim7",   B(0)|B(3)|B(6)|B(9),            B(0)|B(3)|B(6)|B(9),                  8},
        {"7sus4",  B(0)|B(5)|B(10),                B(0)|B(5)|B(7)|B(10),                 8},
        {"m7",     B(0)|B(3)|B(10),                B(0)|B(3)|B(7)|B(10),                 9},
        {"7",      B(0)|B(4)|B(10),                B(0)|B(4)|B(7)|B(10),                 9},

        // Triads & Suspended
        {"maj",    B(0)|B(4)|B(7),                 B(0)|B(4)|B(7),                       9},
        {"m",      B(0)|B(3)|B(7),                 B(0)|B(3)|B(7),                       9},
        {"sus4",   B(0)|B(5)|B(7),                 B(0)|B(5)|B(7),                       7},
        {"sus2",   B(0)|B(2)|B(7),                 B(0)|B(2)|B(7),                       7},
        {"dim",    B(0)|B(3)|B(6),                 B(0)|B(3)|B(6),                       7},
        {"aug",    B(0)|B(4)|B(8),                 B(0)|B(4)|B(8),                       6},
    };

    int bestScore = -10000;
    int bestRoot = -1;
    const char* bestSuffix = "";

    for (int r = 0; r < 12; ++r) {
        if ((pcMask & (1u << r)) == 0u) continue;
        // Rotate pcMask so root r sits at bit 0
        uint16_t ivMask = 0u;
        for (int b = 0; b < 12; ++b) {
            if ((pcMask & (1u << ((r + b) % 12))) != 0u) {
                ivMask |= static_cast<uint16_t>(1u << b);
            }
        }

        for (const auto& tpl : kTemplates) {
            if ((ivMask & tpl.reqMask) != tpl.reqMask) continue;
            const uint16_t extraMask = static_cast<uint16_t>(ivMask & ~tpl.allowMask);
            const int extraCnt = popcnt12(extraMask);
            if (extraCnt > 1) continue;
            const int matchedCnt = popcnt12(static_cast<uint16_t>(ivMask & tpl.allowMask));

            int score = matchedCnt * 12 + tpl.priority;
            if (extraCnt == 0) score += 16;
            else score -= 18;
            if (r == bassPc) score += 11;  // Strongly prefer root position over inverted aliases (e.g. C6 vs Am7)
            if ((ivMask & B(7)) != 0u && (tpl.allowMask & B(7)) != 0u) score += 2;  // Full voicing w/ 5th

            if (score > bestScore) {
                bestScore = score;
                bestRoot = r;
                bestSuffix = tpl.suffix;
            }
        }
    }

    if (bestRoot < 0 || bestScore < 20) return {};

    juce::String sym = juce::String(pcNames[bestRoot]) + juce::String(bestSuffix);
    if (bestRoot != bassPc) {
        sym += "/" + juce::String(pcNames[bassPc]);
    }
    return sym;
}

void FretMIDIEditor::paint(juce::Graphics& g) {
    // Deep architectural obsidian-graphite canvas
    juce::ColourGradient bgGrad(kBgTop, 0.0f, 0.0f, kBgBottom, 0.0f, static_cast<float>(getHeight()), false);
    g.setGradientFill(bgGrad);
    g.fillAll();

    // Subtle cool ambient top-center architectural wash behind hero
    juce::ColourGradient glow(kAccentTeal.withAlpha(0.045f), static_cast<float>(getWidth()) * 0.45f, 70.0f,
                              juce::Colours::transparentBlack, static_cast<float>(getWidth()) * 0.45f, 340.0f, true);
    g.setGradientFill(glow);
    g.fillRect(0, 56, getWidth(), 300);

    drawHeader(g, getLocalBounds().removeFromTop(56));

    // Hero Band (y = 66..278, h = 212) — Pitch Ribbon + Live 4-Octave Mini Keyboard + Sweet-Spot Meter
    const auto fullHeroRect = juce::Rectangle<int>(20, 66, getWidth() - 40, 212);
    if (cachedLearnActive) {
        drawLearnGuitarWizard(g, fullHeroRect);
    } else if (cachedTunerMode) {
        drawProTuner(g, fullHeroRect);
    } else {
        drawPitchRibbon(g, juce::Rectangle<int>(20, 66, 868, 212));
        drawVerticalInputMeter(g, juce::Rectangle<int>(900, 66, 120, 212));
    }

    // Compact Live 6-String Fretboard Strip (y = 288..400, h = 112)
    drawFretboard(g, juce::Rectangle<int>(20, 288, getWidth() - 40, 112));

    auto drawStudioCard = [&](juce::Rectangle<int> r, juce::Colour bg) {
        g.setColour(bg);
        g.fillRoundedRectangle(r.toFloat(), 9.0f);
        g.setColour(kCardBorder);
        g.drawRoundedRectangle(r.toFloat().reduced(0.5f), 9.0f, 1.0f);
        g.setColour(kCardHiEdge);
        g.drawHorizontalLine(r.getY() + 1, static_cast<float>(r.getX() + 12),
                             static_cast<float>(r.getRight() - 12));
    };

    auto drawMacroValue = [&](int x, int y, int w, const juce::String& valStr, juce::Colour col) {
        g.setColour(col);
        g.setFont(juce::FontOptions(9.2f, juce::Font::bold));
        g.drawText(valStr, x, y, w, 13, juce::Justification::centredRight);
    };
    auto fmtPct = [](float v) { return juce::String(static_cast<int>(std::lround(v * 100.0f))) + "%"; };

    // Card 1: Ethereal Synth Engine (y = 410..484, h = 74)
    auto synthCard = juce::Rectangle<int>(20, 410, getWidth() - 40, 74);
    drawStudioCard(synthCard, kCardBg);
    g.setColour(kCardBorder.withAlpha(0.75f));
    g.drawVerticalLine(506, static_cast<float>(synthCard.getY() + 12), static_cast<float>(synthCard.getBottom() - 12));
    g.setColour(kTextMuted.withAlpha(0.65f));
    g.setFont(juce::FontOptions(8.4f, juce::Font::bold));
    g.drawText("STACK ANY LAYERS", 132, 419, 140, 12, juce::Justification::centredLeft);

    drawMacroValue(520, 418, 90, fmtPct(*apvts.getRawParameterValue("synthSpace")), kTextSoft);
    drawMacroValue(619, 418, 90, fmtPct(*apvts.getRawParameterValue("synthShimmer")), kTextSoft);
    drawMacroValue(718, 418, 90, fmtPct(*apvts.getRawParameterValue("synthTone")), kTextSoft);
    drawMacroValue(817, 418, 90, fmtPct(*apvts.getRawParameterValue("synthDrive")), kTextSoft);
    drawMacroValue(916, 418, 90, fmtPct(*apvts.getRawParameterValue("synthMix")), kTextSoft);

    // Card 2: Polyphonic In-Key MPE Harmonizer (y = 494..572, h = 78)
    auto harmCard = juce::Rectangle<int>(20, 494, getWidth() - 40, 78);
    drawStudioCard(harmCard, kCardBg);
    if (cachedHarmMode != 0) {
        g.setColour(kAccentViolet.withAlpha(0.32f));
        g.drawRoundedRectangle(harmCard.toFloat().reduced(0.5f), 9.0f, 1.0f);
    }
    g.setColour(kCardBorder.withAlpha(0.75f));
    g.drawVerticalLine(378, static_cast<float>(harmCard.getY() + 12), static_cast<float>(harmCard.getBottom() - 12));
    g.drawVerticalLine(860, static_cast<float>(harmCard.getY() + 12), static_cast<float>(harmCard.getBottom() - 12));
    g.setColour(kTextMuted.withAlpha(0.65f));
    g.setFont(juce::FontOptions(8.4f, juce::Font::bold));
    g.drawText("CLICK CHIPS TO STACK", 514, 503, 160, 12, juce::Justification::centredLeft);
    drawMacroValue(872, 502, 134, fmtPct(*apvts.getRawParameterValue("harmMix")), kTextSoft);

    // Card 3: Input, Anti-Feedback & Performance Deck (y = 582..686, h = 104)
    auto perfCard = juce::Rectangle<int>(20, 582, getWidth() - 40, 104);
    drawStudioCard(perfCard, kCardBg);
    g.setColour(kCardBorder.withAlpha(0.75f));
    g.drawVerticalLine(546, 592.0f, 632.0f);
    g.setColour(kCardBorder.withAlpha(0.60f));
    g.drawHorizontalLine(640, static_cast<float>(perfCard.getX() + 14), static_cast<float>(perfCard.getRight() - 14));

    drawMacroValue(34,  590, 158, juce::String::formatted("%+.1f dB", apvts.getRawParameterValue("inputGainDb")->load()), kTextSoft);
    drawMacroValue(204, 590, 158, juce::String::formatted("%.1f dB", apvts.getRawParameterValue("noiseGateDb")->load()), kTextSoft);
    drawMacroValue(374, 590, 158, fmtPct(apvts.getRawParameterValue("sensitivity")->load()), kTextSoft);

    // Expandable Advanced Pro Drawer (y = 696..884, h = 188)
    if (showAdvanced) {
        auto advCard = juce::Rectangle<int>(20, 696, getWidth() - 40, 188);
        drawStudioCard(advCard, kCardBgDeep);

        g.setColour(kTextMuted.withAlpha(0.88f));
        g.setFont(juce::FontOptions(9.0f, juce::Font::bold));
        g.drawText("PRO MIDI, SCALE LOCK & VIRTUAL HEXAPHONE ENGINE",
                   advCard.getX() + 16, advCard.getY() + 8, 360, 12, juce::Justification::centredLeft);

        g.setColour(kCardBorder.withAlpha(0.55f));
        g.drawHorizontalLine(824, static_cast<float>(advCard.getX() + 16), static_cast<float>(advCard.getRight() - 16));

        g.setColour(kTextMuted.withAlpha(0.92f));
        g.setFont(juce::FontOptions(9.0f, juce::Font::bold));
        g.drawText("VIRTUAL HEX STRING MATRIX", advCard.getX() + 16, 834, 195, 13, juce::Justification::centredLeft);
        g.setColour(kTextMuted.withAlpha(0.60f));
        g.setFont(juce::FontOptions(8.8f));
        g.drawText(juce::String::fromUTF8("Click string: 0 \xc2\xb7 -1 \xc2\xb7 +1 \xc2\xb7 Mute"),
                   advCard.getX() + 16, 849, 195, 13, juce::Justification::centredLeft);
    }
}

void FretMIDIEditor::drawHeader(juce::Graphics& g, juce::Rectangle<int> area) {
    juce::ColourGradient hdrGrad(kHeaderTop, 0.0f, 0.0f, kHeaderBot, 0.0f, static_cast<float>(area.getBottom()), false);
    g.setGradientFill(hdrGrad);
    g.fillRect(area);

    g.setColour(kCardBorder);
    g.drawHorizontalLine(area.getBottom() - 1, 0.0f, static_cast<float>(area.getWidth()));

    // Editorial Wordmark: FretMIDI + v15 badge
    g.setColour(kTextMain);
    g.setFont(juce::FontOptions(20.5f, juce::Font::bold));
    g.drawText("Fret", 20, 7, 46, 24, juce::Justification::centredLeft);
    g.setColour(kAccentTeal);
    g.drawText("MIDI", 59, 7, 58, 24, juce::Justification::centredLeft);

    auto vPill = juce::Rectangle<float>(117.0f, 11.0f, 32.0f, 16.0f);
    g.setColour(kAccentTeal.withAlpha(0.14f));
    g.fillRoundedRectangle(vPill, 4.0f);
    g.setColour(kAccentTeal.withAlpha(0.55f));
    g.drawRoundedRectangle(vPill, 4.0f, 1.0f);
    g.setColour(kAccentTeal);
    g.setFont(juce::FontOptions(9.0f, juce::Font::bold));
    g.drawText("v15", vPill.toNearestInt(), juce::Justification::centred);

    // Live CoreMIDI + Latency/CPU micro-status strip
    const bool mpeLive = proc.isVirtualMidiActive();
    const float dotAlpha = mpeLive ? (0.68f + 0.32f * std::sin(pulsePhase)) : 0.4f;
    const bool midiMuted = cachedTunerMode || cachedLearnActive;
    g.setColour((midiMuted ? kAccentAmber : (mpeLive ? kAccentGreen : kTextMuted)).withAlpha(dotAlpha));
    g.fillEllipse(21.0f, 38.0f, 6.5f, 6.5f);

    const int bendRangeIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("bendRange")), 0, 2);
    static constexpr const char* kBrLabels[3] = {"\xc2\xb1" "2st", "\xc2\xb1" "12st", "\xc2\xb1" "48st"};
    juce::String portLabel = cachedLearnActive ? "LEARN MODE"
                           : (cachedTunerMode ? "TUNER MUTE"
                                              : (mpeLive ? ("MPE " + juce::String::fromUTF8(kBrLabels[bendRangeIdx])) : "VST3 MIDI"));
    g.setColour(midiMuted ? kAccentAmber : (mpeLive ? kTextSoft : kTextMuted));
    g.setFont(juce::FontOptions(9.2f, juce::Font::bold));
    g.drawText(portLabel, 32, 34, 72, 14, juce::Justification::centredLeft);

    g.setColour(cachedStudioMode ? kAccentViolet : kTextMuted);
    g.setFont(juce::FontOptions(9.0f));
    const juce::String latStr = cachedStudioMode ? juce::String::fromUTF8("+12ms \xc2\xb7 ")
                                                 : juce::String::fromUTF8("<5ms \xc2\xb7 ");
    g.drawText(latStr + juce::String::formatted("%.0f%% CPU", cachedCpu),
               104, 34, 114, 14, juce::Justification::centredLeft);
}

void FretMIDIEditor::drawPitchRibbon(juce::Graphics& g, juce::Rectangle<int> area) {
    // Architectural recessed dark screen bezel
    g.setColour(kCardBg);
    g.fillRoundedRectangle(area.toFloat(), 10.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(area.toFloat().reduced(0.5f), 10.0f, 1.0f);
    g.setColour(kCardHiEdge);
    g.drawHorizontalLine(area.getY() + 1, static_cast<float>(area.getX() + 14),
                         static_cast<float>(area.getRight() - 14));

    // Top HUD strip (title + color legend on left; chord/note + active badges on right)
    const int hudY = area.getY() + 6;
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(9.0f, juce::Font::bold));
    g.drawText("REAL-TIME PITCH & HARMONY", area.getX() + 14, hudY + 2, 174, 14, juce::Justification::centredLeft);

    // Clean legend dots: Guitar (teal) + Harmony (violet)
    g.setColour(kAccentTeal);
    g.fillEllipse(static_cast<float>(area.getX() + 190), static_cast<float>(hudY + 6), 6.0f, 6.0f);
    g.setColour(kTextSoft);
    g.setFont(juce::FontOptions(8.8f, juce::Font::bold));
    g.drawText("Guitar", area.getX() + 199, hudY + 2, 40, 14, juce::Justification::centredLeft);

    const bool harmActive = (cachedHarmMode != 0) || (cachedHarmCount > 0);
    g.setColour(harmActive ? kAccentViolet : kAccentViolet.withAlpha(0.45f));
    g.fillEllipse(static_cast<float>(area.getX() + 244), static_cast<float>(hudY + 6), 6.0f, 6.0f);
    g.setColour(harmActive ? kTextSoft : kTextMuted.withAlpha(0.75f));
    g.drawText("Harmony", area.getX() + 253, hudY + 2, 54, 14, juce::Justification::centredLeft);

    // Active summary metrics + right-aligned chord/note readout
    int activeVoices = 0;
    const FretMIDIProcessor::VoiceUI* primary = nullptr;
    for (const auto& v : cachedVoices) {
        if (v.active) {
            ++activeVoices;
            if (!primary || (!v.latched && primary->latched) || v.velocity > primary->velocity) primary = &v;
        }
    }

    int badgeRight = area.getRight() - 14;
    const int hudMinX = area.getX() + 522;  // Hard clearance right of Key/Rec/Save pills!
    auto drawHudPill = [&](const juce::String& text, juce::Colour col, bool strong = false) {
        const int bw = std::max(44, text.length() * 6 + 14);
        if (badgeRight - bw < hudMinX) return;
        auto r = juce::Rectangle<float>(static_cast<float>(badgeRight - bw), static_cast<float>(hudY + 1),
                                        static_cast<float>(bw), 17.0f);
        g.setColour(col.withAlpha(strong ? 0.22f : 0.14f));
        g.fillRoundedRectangle(r, 4.5f);
        g.setColour(col.withAlpha(strong ? 0.80f : 0.55f));
        g.drawRoundedRectangle(r, 4.5f, 1.0f);
        g.setColour(strong ? kTextMain : col);
        g.setFont(juce::FontOptions(8.8f, juce::Font::bold));
        g.drawText(text, r.toNearestInt(), juce::Justification::centred);
        badgeRight -= (bw + 6);
    };

    const juce::String chordStr = detectChordLabel(cachedVoices);
    if (primary != nullptr) {
        const int dispNote = (primary->emittedMidiNote > 0) ? primary->emittedMidiNote : primary->midiNote;
        const juce::String leadLbl = chordStr.isNotEmpty() ? chordStr : midiToNoteName(dispNote);
        const int lw = std::max(60, leadLbl.length() * 8 + 18);
        auto r = juce::Rectangle<float>(static_cast<float>(badgeRight - lw), static_cast<float>(hudY),
                                        static_cast<float>(lw), 19.0f);
        g.setColour(kAccentTeal.withAlpha(0.20f));
        g.fillRoundedRectangle(r, 5.0f);
        g.setColour(kAccentTeal.withAlpha(0.80f));
        g.drawRoundedRectangle(r, 5.0f, 1.0f);
        g.setColour(kTextMain);
        g.setFont(juce::FontOptions(11.8f, juce::Font::bold));
        g.drawText(leadLbl, r.toNearestInt(), juce::Justification::centred);
        badgeRight -= (lw + 6);
    }

    if (activeVoices > 0) {
        drawHudPill(juce::String(activeVoices) + "/6 VOICES", activeVoices == 6 ? kAccentGreen : kAccentTeal);
    }
    if (cachedHarmCount > 0) {
        drawHudPill("+" + juce::String(cachedHarmCount) + " HARM", kAccentViolet);
    }
    if (cachedSustainActive) {
        drawHudPill("HOLD", kAccentViolet, true);
    }
    if (cachedSpeakerSafe) {
        juce::String sf = (cachedBleedErleDb >= 1.5f)
            ? ("MIC SAFE -" + juce::String(static_cast<int>(std::lround(cachedBleedErleDb))) + "dB")
            : "MIC SAFE";
        drawHudPill(sf, kAccentGreen);
    }
    if (cachedStudioMode) {
        drawHudPill("STUDIO +12ms", kAccentViolet);
    }
    if (calToastTicksRemaining > 0 && calSummaryToast.isNotEmpty()) {
        drawHudPill(calSummaryToast, kAccentGreen);
    }

    // Inner deep obsidian plot well (leaves clean 26px lane at bottom for 4-Octave Live Mini Keyboard!)
    const int kbdH = 24;
    const auto plotWell = juce::Rectangle<float>(
        static_cast<float>(area.getX() + 10),
        static_cast<float>(area.getY() + 29),
        static_cast<float>(area.getWidth() - 20),
        static_cast<float>(area.getHeight() - 39 - kbdH - 4));
    g.setColour(kWellBg);
    g.fillRoundedRectangle(plotWell, 7.0f);
    g.setColour(kCardBorder.withAlpha(0.85f));
    g.drawRoundedRectangle(plotWell, 7.0f, 1.0f);

    const float axisRight = plotWell.getX() + 34.0f;
    const float nowX = plotWell.getRight() - 56.0f;
    const float plotTop = plotWell.getY() + 9.0f;
    const float plotBot = plotWell.getBottom() - 9.0f;
    const float plotH = plotBot - plotTop;
    const float plotW = nowX - axisRight;

    constexpr float kMinMidi = 35.5f;  // comfortably covers Drop C (36), Drop D (38), Standard E2 (40)
    constexpr float kMaxMidi = 88.5f;  // E6 (88) + margin
    auto midiToY = [&](float midiF) -> float {
        const float norm = std::clamp((midiF - kMinMidi) / (kMaxMidi - kMinMidi), 0.0f, 1.0f);
        return plotBot - norm * plotH;
    };

    // Subtle pitch gridlines & left axis labels
    struct GridLine { int midi; const char* name; bool isOctave; };
    static constexpr GridLine kGrid[] = {
        {40, "E2", true},  {45, "A2", false}, {50, "D3", false},
        {55, "G3", false}, {59, "B3", false}, {64, "E4", true},
        {69, "A4", false}, {76, "E5", true},  {83, "B5", false},
        {88, "E6", true},
    };
    for (const auto& gl : kGrid) {
        const float gy = midiToY(static_cast<float>(gl.midi));
        g.setColour(gl.isOctave ? juce::Colour(0xff1e2738) : juce::Colour(0xff131926));
        g.drawHorizontalLine(static_cast<int>(std::lround(gy)), axisRight, plotWell.getRight() - 4.0f);

        g.setColour(gl.isOctave ? kTextMuted : kTextMuted.withAlpha(0.65f));
        g.setFont(juce::FontOptions(8.4f, gl.isOctave ? juce::Font::bold : juce::Font::plain));
        g.drawText(gl.name, static_cast<int>(plotWell.getX() + 2.0f),
                   static_cast<int>(gy) - 6, 28, 12, juce::Justification::centredRight);
    }

    // Left axis hairline & live playhead hairline
    g.setColour(kCardBorder.withAlpha(0.65f));
    g.drawVerticalLine(static_cast<int>(axisRight), plotWell.getY() + 2.0f, plotWell.getBottom() - 2.0f);
    g.setColour(kAccentTeal.withAlpha(0.28f));
    g.drawVerticalLine(static_cast<int>(nowX), plotWell.getY() + 2.0f, plotWell.getBottom() - 2.0f);

    // Subtle scrolling 1-second time markers inside ribbon plot
    {
        juce::Graphics::ScopedSaveState ss(g);
        g.reduceClipRegion(juce::Rectangle<float>(axisRight, plotWell.getY() + 1.0f,
                                                  nowX - axisRight + 1.0f, plotWell.getHeight() - 2.0f).toNearestInt());

        const float stepX = plotW / static_cast<float>(kRibbonFrames - 1);
        for (int age = 0; age < kRibbonFrames; ++age) {
            if (((ribbonTick - age) % 60) == 0) {
                const float tx = nowX - static_cast<float>(age) * stepX;
                g.setColour(juce::Colour(0xff121824));
                g.drawVerticalLine(static_cast<int>(tx), plotWell.getY() + 2.0f, plotWell.getBottom() - 2.0f);
            }
        }

        const int nFrames = ribbonCount;
        bool anyRibbonDrawn = false;

        // 1. Draw Ethereal Iris-Violet Harmonizer Trails (behind guitar voices)
        if (nFrames >= 2) {
            for (int f = 1; f < nFrames; ++f) {
                const int idxPrev = (ribbonHead - nFrames + f - 1 + kRibbonFrames) % kRibbonFrames;
                const int idxCurr = (ribbonHead - nFrames + f + kRibbonFrames) % kRibbonFrames;
                const auto& frPrev = ribbonRing[static_cast<size_t>(idxPrev)];
                const auto& frCurr = ribbonRing[static_cast<size_t>(idxCurr)];
                if (frPrev.harmCount == 0 || frCurr.harmCount == 0) continue;

                const float agePrev = static_cast<float>(nFrames - f);
                const float ageCurr = static_cast<float>(nFrames - 1 - f);
                const float x0 = nowX - agePrev * stepX;
                const float x1 = nowX - ageCurr * stepX;
                const float edgeFade = std::clamp(static_cast<float>(f) / 28.0f, 0.0f, 1.0f);

                for (int h = 0; h < frCurr.harmCount; ++h) {
                    const int note = frCurr.harmNotes[static_cast<size_t>(h)];
                    bool existedPrev = false;
                    for (int p = 0; p < frPrev.harmCount; ++p) {
                        if (frPrev.harmNotes[static_cast<size_t>(p)] == note) { existedPrev = true; break; }
                    }
                    if (!existedPrev) continue;

                    const float y = midiToY(static_cast<float>(note));
                    g.setColour(kAccentViolet.withAlpha(0.14f * edgeFade));
                    g.drawLine(x0, y, x1, y, 7.0f);
                    g.setColour(kAccentViolet.withAlpha(0.75f * edgeFade));
                    g.drawLine(x0, y, x1, y, 2.0f);
                    anyRibbonDrawn = true;
                }
            }
        }

        // 2. Draw 6 Continuous Guitar Voice Ribbons (foreground hero!)
        if (nFrames >= 2) {
            for (int vSlot = 0; vSlot < fretmidi::MidiStateMachine::MAX_VOICES; ++vSlot) {
                for (int f = 1; f < nFrames; ++f) {
                    const int idxPrev = (ribbonHead - nFrames + f - 1 + kRibbonFrames) % kRibbonFrames;
                    const int idxCurr = (ribbonHead - nFrames + f + kRibbonFrames) % kRibbonFrames;
                    const auto& s0 = ribbonRing[static_cast<size_t>(idxPrev)].voices[static_cast<size_t>(vSlot)];
                    const auto& s1 = ribbonRing[static_cast<size_t>(idxCurr)].voices[static_cast<size_t>(vSlot)];
                    if (!s0.active || !s1.active) continue;
                    if (std::abs(s1.midiNote - s0.midiNote) > 2) continue;

                    const float x0 = nowX - static_cast<float>(nFrames - f) * stepX;
                    const float x1 = nowX - static_cast<float>(nFrames - 1 - f) * stepX;
                    const float y0 = midiToY(s0.contMidi);
                    const float y1 = midiToY(s1.contMidi);
                    const float edgeFade = std::clamp(static_cast<float>(f) / 28.0f, 0.0f, 1.0f);
                    const float velScale = 0.55f + 0.45f * std::clamp(s1.velocity, 0.0f, 1.0f);

                    const float bendAmt = std::clamp(std::abs(s1.bendSemis) / 1.5f, 0.0f, 1.0f);
                    const juce::Colour col = s1.latched
                        ? kAccentViolet
                        : ((std::abs(s1.bendSemis) > 0.16f)
                               ? kAccentTeal.interpolatedWith(kAccentAmber, bendAmt)
                               : kAccentTeal);

                    // 3-pass studio glow: ambient bloom + mid halo + sharp luminous core
                    g.setColour(col.withAlpha(0.14f * edgeFade * velScale));
                    g.drawLine(x0, y0, x1, y1, 9.0f * velScale);
                    g.setColour(col.withAlpha(0.38f * edgeFade * velScale));
                    g.drawLine(x0, y0, x1, y1, 4.0f);
                    g.setColour(col.brighter(0.35f).withAlpha(0.95f * edgeFade));
                    g.drawLine(x0, y0, x1, y1, 2.0f);
                    anyRibbonDrawn = true;
                }
            }
        }

        if (!anyRibbonDrawn && activeVoices == 0) {
            g.setColour(kTextMuted.withAlpha(0.45f));
            g.setFont(juce::FontOptions(11.5f, juce::Font::plain));
            g.drawText("Play your guitar — tracked notes & harmonies flow here in real time",
                       static_cast<int>(axisRight + 16.0f), static_cast<int>(plotTop + plotH * 0.5f - 10.0f),
                       static_cast<int>(plotW - 32.0f), 20, juce::Justification::centred);
        }
    }

    // 3. Live Right-Edge Orbs + Collision-Free Floating Note Pills (Guitar + Harmony)
    struct LivePill {
        float trueY;
        float pillY;
        int midi;
        juce::Colour col;
        bool isHarmony;
    };
    std::vector<LivePill> pills;
    pills.reserve(10);

    for (const auto& v : cachedVoices) {
        if (!v.active) continue;
        const int dispNote = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
        const float contM = static_cast<float>(dispNote) + v.bendSemitones;
        const float y = midiToY(contM);
        const float bendAmt = std::clamp(std::abs(v.bendSemitones) / 1.5f, 0.0f, 1.0f);
        const juce::Colour col = v.latched
            ? kAccentViolet
            : ((std::abs(v.bendSemitones) > 0.16f)
                   ? kAccentTeal.interpolatedWith(kAccentAmber, bendAmt)
                   : kAccentTeal);
        pills.push_back({y, y, dispNote, col, false});
    }
    // Include up to 4 active harmony note pills when space permits
    int addedHarm = 0;
    for (int h = 0; h < cachedHarmCount && addedHarm < 4 && pills.size() < 9; ++h) {
        const int hn = cachedHarmNotes[static_cast<size_t>(h)];
        bool dupGuitar = false;
        for (const auto& p : pills) {
            if (p.midi == hn) { dupGuitar = true; break; }
        }
        if (dupGuitar) continue;
        const float y = midiToY(static_cast<float>(hn));
        pills.push_back({y, y, hn, kAccentViolet, true});
        ++addedHarm;
    }

    if (!pills.empty()) {
        std::sort(pills.begin(), pills.end(),
                  [](const LivePill& a, const LivePill& b) { return a.trueY < b.trueY; });

        // Iterative vertical de-overlap inside right note-pill gutter
        constexpr float kMinGap = 15.0f;
        const float loY = plotTop + 6.0f;
        const float hiY = plotBot - 6.0f;
        for (int pass = 0; pass < 4; ++pass) {
            for (size_t i = 1; i < pills.size(); ++i) {
                if (pills[i].pillY - pills[i - 1].pillY < kMinGap) {
                    const float mid = 0.5f * (pills[i].pillY + pills[i - 1].pillY);
                    pills[i - 1].pillY = mid - 0.5f * kMinGap;
                    pills[i].pillY = mid + 0.5f * kMinGap;
                }
            }
            for (auto& p : pills) p.pillY = std::clamp(p.pillY, loY, hiY);
            if (pills.front().pillY < loY) pills.front().pillY = loY;
            for (size_t i = 1; i < pills.size(); ++i) {
                if (pills[i].pillY < pills[i - 1].pillY + kMinGap) {
                    pills[i].pillY = std::min(hiY, pills[i - 1].pillY + kMinGap);
                }
            }
            for (size_t i = pills.size() - 1; i > 0; --i) {
                if (pills[i - 1].pillY > pills[i].pillY - kMinGap) {
                    pills[i - 1].pillY = std::max(loY, pills[i].pillY - kMinGap);
                }
            }
        }

        for (const auto& p : pills) {
            // Glowing live orb on playhead
            const float orbR = p.isHarmony ? 3.2f : 4.2f;
            g.setColour(p.col.withAlpha(0.28f));
            g.fillEllipse(nowX - orbR - 3.5f, p.trueY - orbR - 3.5f, (orbR + 3.5f) * 2.0f, (orbR + 3.5f) * 2.0f);
            g.setColour(p.col.brighter(0.25f));
            g.fillEllipse(nowX - orbR, p.trueY - orbR, orbR * 2.0f, orbR * 2.0f);

            // Hairline connector to floating pill
            const float pillX = nowX + 8.0f;
            g.setColour(p.col.withAlpha(0.45f));
            g.drawLine(nowX + orbR, p.trueY, pillX, p.pillY, 1.0f);

            // Crisp dark-glass pill
            auto pr = juce::Rectangle<float>(pillX, p.pillY - 7.0f, 42.0f, 14.0f);
            g.setColour(juce::Colour(0xff0b0f17).withAlpha(0.94f));
            g.fillRoundedRectangle(pr, 4.0f);
            g.setColour(p.col.withAlpha(p.isHarmony ? 0.16f : 0.24f));
            g.fillRoundedRectangle(pr, 4.0f);
            g.setColour(p.col.withAlpha(p.isHarmony ? 0.65f : 0.85f));
            g.drawRoundedRectangle(pr, 4.0f, 1.0f);
            g.setColour(p.isHarmony ? juce::Colour(0xffede9fe) : kTextMain);
            g.setFont(juce::FontOptions(8.8f, juce::Font::bold));
            g.drawText(midiToNoteName(p.midi), pr.toNearestInt(), juce::Justification::centred);
        }
    }

    // Optional Auto-Calibrate Wizard Banner cleanly anchored at bottom of Pitch Ribbon when running
    if (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
        cachedCal.phase == fretmidi::AutoCalibrator::Phase::PlayPrompt) {
        drawCalibrationBanner(g, plotWell.toNearestInt().removeFromBottom(44).reduced(8, 4));
    }

    // Live Synced 4-Octave Mini Piano Keyboard + Velocity Pulse Strip (E2..E6) along bottom 24px
    const auto kbdRect = juce::Rectangle<int>(
        area.getX() + 10,
        static_cast<int>(plotWell.getBottom()) + 4,
        area.getWidth() - 20,
        kbdH);
    drawMiniPianoKeyboard(g, kbdRect);
}

void FretMIDIEditor::drawMiniPianoKeyboard(juce::Graphics& g, juce::Rectangle<int> area) {
    constexpr int kFirstMidi = 40;  // E2
    constexpr int kLastMidi  = 88;  // E6 (49 keys = 29 white + 20 black)

    static constexpr bool kIsBlack[12] = {
        false, true, false, true, false, false, true, false, true, false, true, false
    };

    std::array<float, 128> guitarVel{};
    std::array<bool, 128> guitarLatch{};
    std::array<bool, 128> harmActive{};

    for (const auto& v : cachedVoices) {
        if (!v.active) continue;
        const int n = std::clamp((v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote, 0, 127);
        guitarVel[static_cast<size_t>(n)] = std::max(guitarVel[static_cast<size_t>(n)],
                                                     std::clamp(v.velocity, 0.25f, 1.0f));
        if (v.latched) guitarLatch[static_cast<size_t>(n)] = true;
    }
    for (int i = 0; i < cachedHarmCount; ++i) {
        const int hn = cachedHarmNotes[static_cast<size_t>(i)];
        if (hn >= 0 && hn < 128) harmActive[static_cast<size_t>(hn)] = true;
    }

    // Recessed obsidian keyboard tray
    g.setColour(kWellBg);
    g.fillRoundedRectangle(area.toFloat(), 5.0f);

    constexpr int kNumWhite = 29;
    const float x0 = static_cast<float>(area.getX()) + 1.0f;
    const float y0 = static_cast<float>(area.getY()) + 1.0f;
    const float totalW = static_cast<float>(area.getWidth()) - 2.0f;
    const float keyH = static_cast<float>(area.getHeight()) - 2.0f;
    const float wkW = totalW / static_cast<float>(kNumWhite);

    // Pass 1: White keys (architectural dark slate + live teal/violet velocity pulse fill)
    int wIdx = 0;
    for (int m = kFirstMidi; m <= kLastMidi; ++m) {
        if (kIsBlack[m % 12]) continue;
        const float kx = x0 + static_cast<float>(wIdx) * wkW;
        juce::Rectangle<float> kr(kx, y0, wkW - 1.0f, keyH);

        const float vel = guitarVel[static_cast<size_t>(m)];
        const bool isGtr = (vel > 0.0f);
        const bool isHrm = !isGtr && harmActive[static_cast<size_t>(m)];

        g.setColour(juce::Colour(0xff141925));
        g.fillRoundedRectangle(kr, 2.0f);

        if (isGtr) {
            const juce::Colour col = guitarLatch[static_cast<size_t>(m)] ? kAccentViolet : kAccentTeal;
            g.setColour(col.withAlpha(0.24f + 0.34f * vel));
            g.fillRoundedRectangle(kr, 2.0f);
            // Crisp velocity pulse bar rising cleanly from bottom of illuminated key
            const float pulseH = std::max(4.0f, keyH * (0.28f + 0.72f * vel));
            g.setColour(col.withAlpha(0.88f));
            g.fillRoundedRectangle(kr.getX(), kr.getBottom() - pulseH, kr.getWidth(), pulseH, 2.0f);
        } else if (isHrm) {
            g.setColour(kAccentViolet.withAlpha(0.58f));
            g.fillRoundedRectangle(kr, 2.0f);
        }

        g.setColour(juce::Colour(0xff222b3c));
        g.drawRoundedRectangle(kr, 2.0f, 0.8f);

        // Subtle octave anchor labels (E2, C3, C4, C5, E6)
        if (m == 40 || m == 48 || m == 60 || m == 72 || m == 88) {
            g.setColour((isGtr || isHrm) ? juce::Colour(0xff070a10) : kTextMuted.withAlpha(0.55f));
            g.setFont(juce::FontOptions(7.2f, juce::Font::bold));
            g.drawText(midiToNoteName(m), kr.toNearestInt().withTrimmedTop(static_cast<int>(keyH) - 10),
                       juce::Justification::centred);
        }
        ++wIdx;
    }

    // Pass 2: Black keys cleanly overlaid on white-key boundaries
    const float bkW = wkW * 0.60f;
    const float bkH = keyH * 0.60f;
    wIdx = 0;
    for (int m = kFirstMidi; m <= kLastMidi; ++m) {
        if (!kIsBlack[m % 12]) {
            ++wIdx;
            continue;
        }
        const float boundaryX = x0 + static_cast<float>(wIdx) * wkW;
        juce::Rectangle<float> br(boundaryX - bkW * 0.5f - 0.5f, y0, bkW, bkH);

        const float vel = guitarVel[static_cast<size_t>(m)];
        const bool isGtr = (vel > 0.0f);
        const bool isHrm = !isGtr && harmActive[static_cast<size_t>(m)];

        if (isGtr) {
            const juce::Colour col = guitarLatch[static_cast<size_t>(m)] ? kAccentViolet : kAccentTeal;
            g.setColour(col.withAlpha(0.75f + 0.25f * vel));
            g.fillRoundedRectangle(br, 2.0f);
            g.setColour(col.brighter(0.35f));
            g.drawRoundedRectangle(br, 2.0f, 0.9f);
        } else if (isHrm) {
            g.setColour(kAccentViolet.withAlpha(0.85f));
            g.fillRoundedRectangle(br, 2.0f);
            g.setColour(kAccentViolet.brighter(0.30f));
            g.drawRoundedRectangle(br, 2.0f, 0.9f);
        } else {
            g.setColour(juce::Colour(0xff07090e));
            g.fillRoundedRectangle(br, 2.0f);
            g.setColour(juce::Colour(0xff232c3e));
            g.drawRoundedRectangle(br, 2.0f, 0.8f);
        }
    }

    g.setColour(kCardBorder.withAlpha(0.85f));
    g.drawRoundedRectangle(area.toFloat().reduced(0.5f), 5.0f, 1.0f);
}

void FretMIDIEditor::drawCalibrationBanner(juce::Graphics& g, juce::Rectangle<int> area) {
    const bool calPhaseA = (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor);
    const juce::Colour stepCol = calPhaseA ? kAccentTeal : kAccentAmber;

    g.setColour(juce::Colour(0xee0c1018));
    g.fillRoundedRectangle(area.toFloat(), 7.0f);
    g.setColour(stepCol.withAlpha(0.75f));
    g.drawRoundedRectangle(area.toFloat().reduced(0.5f), 7.0f, 1.2f);

    g.setColour(stepCol);
    g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
    g.drawText(calPhaseA ? juce::String::fromUTF8("LEVELS 1/2 \xc2\xb7 HANDS OFF STRINGS (HUM FLOOR)")
                         : juce::String::fromUTF8("LEVELS 2/2 \xc2\xb7 PLAY A FIRM CHORD & A SOFT NOTE"),
               area.getX() + 12, area.getY() + 4, 340, 14, juce::Justification::centredLeft);

    g.setColour(kTextMain);
    g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
    g.drawText(juce::String::formatted("%.1f dB", cachedCal.liveRawDb),
               area.getRight() - 78, area.getY() + 3, 66, 15, juce::Justification::centredRight);

    auto prog = juce::Rectangle<float>(static_cast<float>(area.getX() + 12),
                                       static_cast<float>(area.getBottom() - 14),
                                       static_cast<float>(area.getWidth() - 24), 8.0f);
    g.setColour(kWellBg);
    g.fillRoundedRectangle(prog, 4.0f);
    const float fw = std::max(8.0f, prog.getWidth() * std::clamp(cachedCal.totalProgress, 0.02f, 1.0f));
    juce::ColourGradient pGrad(kAccentTeal, prog.getX(), prog.getCentreY(),
                               calPhaseA ? kAccentOcean : kAccentAmber, prog.getX() + fw, prog.getCentreY(), false);
    g.setGradientFill(pGrad);
    g.fillRoundedRectangle(prog.withWidth(fw), 4.0f);
}

void FretMIDIEditor::drawVerticalInputMeter(juce::Graphics& g, juce::Rectangle<int> area) {
    g.setColour(kCardBg);
    g.fillRoundedRectangle(area.toFloat(), 10.0f);
    g.setColour(calToastTicksRemaining > 0 ? kAccentGreen.withAlpha(0.75f) : kCardBorder);
    g.drawRoundedRectangle(area.toFloat().reduced(0.5f), 10.0f, 1.0f);
    g.setColour(kCardHiEdge);
    g.drawHorizontalLine(area.getY() + 1, static_cast<float>(area.getX() + 12),
                         static_cast<float>(area.getRight() - 12));

    const float db = (cachedRms > 1e-6f) ? 20.0f * std::log10(cachedRms) : -60.0f;
    const float peakDb = (smoothedPeakHold > 1e-6f) ? 20.0f * std::log10(smoothedPeakHold) : -60.0f;
    const float gateDb = *apvts.getRawParameterValue("noiseGateDb");
    const bool clipping = peakDb > -2.0f;
    const bool aboveGate = db >= gateDb;

    // Header: INPUT + live dB
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(8.8f, juce::Font::bold));
    g.drawText("INPUT", area.getX() + 10, area.getY() + 7, 44, 13, juce::Justification::centredLeft);

    g.setColour(clipping ? kAccentRed : (aboveGate ? kAccentTeal : kTextMuted));
    g.setFont(juce::FontOptions(10.6f, juce::Font::bold));
    g.drawText(juce::String::formatted("%.1f dB", std::max(-60.0f, db)),
               area.getX() + 48, area.getY() + 6, area.getWidth() - 58, 15, juce::Justification::centredRight);

    // Vertical 26-segment precision LED meter (-60 dB bottom -> 0 dB top)
    auto meterBox = juce::Rectangle<float>(static_cast<float>(area.getX() + 12),
                                           static_cast<float>(area.getY() + 28),
                                           28.0f, static_cast<float>(area.getHeight() - 64));
    g.setColour(kWellBg);
    g.fillRoundedRectangle(meterBox, 5.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(meterBox, 5.0f, 1.0f);

    const float padV = 4.0f;
    const float innerTop = meterBox.getY() + padV;
    const float innerH = meterBox.getHeight() - 2.0f * padV;
    auto dbToY = [&](float d) -> float {
        const float norm = std::clamp((d + 60.0f) / 60.0f, 0.0f, 1.0f);
        return innerTop + (1.0f - norm) * innerH;
    };

    // Shaded Sweet Spot Target Zone (-28..-6 dBFS)
    const float sweetTop = dbToY(-6.0f);
    const float sweetBot = dbToY(-28.0f);
    g.setColour(kAccentTeal.withAlpha(0.11f));
    g.fillRoundedRectangle(meterBox.getX() + 2.0f, sweetTop, meterBox.getWidth() - 4.0f,
                           sweetBot - sweetTop, 2.5f);

    // 26 LED segments bottom -> top
    constexpr int kSegs = 26;
    const float segGap = 1.6f;
    const float segH = (innerH - segGap * static_cast<float>(kSegs - 1)) / static_cast<float>(kSegs);
    const float normLevel = std::clamp((db + 60.0f) / 60.0f, 0.0f, 1.0f);
    const float normPeak  = std::clamp((peakDb + 60.0f) / 60.0f, 0.0f, 1.0f);
    const int litSegs = static_cast<int>(std::round(normLevel * static_cast<float>(kSegs)));
    const int peakSeg = static_cast<int>(std::round(normPeak * static_cast<float>(kSegs))) - 1;

    for (int i = 0; i < kSegs; ++i) {
        const float sy = innerTop + innerH - static_cast<float>(i + 1) * segH - static_cast<float>(i) * segGap;
        const float frac = static_cast<float>(i + 1) / static_cast<float>(kSegs);
        const juce::Colour segCol = (frac > 0.90f) ? kAccentRed
                                  : (frac > 0.78f) ? kAccentAmber
                                  : (frac > 0.42f) ? kAccentTeal
                                                   : kAccentGreen;
        const bool isLit = (i < litSegs) || (i == peakSeg && peakSeg >= 0);
        g.setColour(isLit ? segCol : segCol.withAlpha(0.12f));
        g.fillRoundedRectangle(meterBox.getX() + 4.0f, sy, meterBox.getWidth() - 8.0f, segH, 1.4f);
    }

    // Amber Noise Gate threshold marker across vertical meter
    const float gateY = dbToY(gateDb);
    g.setColour(kAccentAmber);
    g.drawLine(meterBox.getX() - 2.0f, gateY, meterBox.getRight() + 3.0f, gateY, 2.0f);

    // Right side Sweet Spot bracket & callouts
    const float brX = meterBox.getRight() + 7.0f;
    g.setColour(kAccentTeal.withAlpha(0.65f));
    g.drawLine(brX, sweetTop, brX + 4.0f, sweetTop, 1.2f);
    g.drawLine(brX + 4.0f, sweetTop, brX + 4.0f, sweetBot, 1.2f);
    g.drawLine(brX, sweetBot, brX + 4.0f, sweetBot, 1.2f);

    g.setColour(kAccentTeal);
    g.setFont(juce::FontOptions(8.2f, juce::Font::bold));
    g.drawText("SWEET", static_cast<int>(brX + 8.0f), static_cast<int>(0.5f * (sweetTop + sweetBot) - 11.0f),
               52, 11, juce::Justification::centredLeft);
    g.drawText("SPOT", static_cast<int>(brX + 8.0f), static_cast<int>(0.5f * (sweetTop + sweetBot) + 1.0f),
               52, 11, juce::Justification::centredLeft);

    g.setColour(clipping ? kAccentRed : kTextMuted.withAlpha(0.65f));
    g.setFont(juce::FontOptions(8.0f, juce::Font::bold));
    g.drawText(clipping ? "CLIP" : "0 dB", static_cast<int>(brX + 6.0f), static_cast<int>(innerTop - 2.0f),
               54, 11, juce::Justification::centredLeft);

    g.setColour(kAccentAmber.withAlpha(0.90f));
    g.setFont(juce::FontOptions(8.0f, juce::Font::bold));
    const int gateLblY = std::clamp(static_cast<int>(gateY) - 5,
                                    static_cast<int>(sweetBot + 4.0f),
                                    static_cast<int>(meterBox.getBottom() - 12.0f));
    g.drawText("GATE", static_cast<int>(brX + 6.0f), gateLblY, 54, 11, juce::Justification::centredLeft);

    // Bottom compact Slide CC74 Brightness telemetry strip
    const int ccY = area.getBottom() - 28;
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(8.0f, juce::Font::bold));
    g.drawText("SLIDE CC74", area.getX() + 12, ccY, 64, 10, juce::Justification::centredLeft);
    g.setColour(kTextSoft);
    g.drawText(juce::String(static_cast<int>(std::lround(cachedBrightness * 127.0f))),
               area.getRight() - 36, ccY, 24, 10, juce::Justification::centredRight);

    auto bar = juce::Rectangle<float>(static_cast<float>(area.getX() + 12), static_cast<float>(ccY + 12),
                                      static_cast<float>(area.getWidth() - 24), 8.0f);
    g.setColour(kWellBg);
    g.fillRoundedRectangle(bar, 4.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(bar, 4.0f, 1.0f);
    const float normB = std::clamp(cachedBrightness, 0.05f, 1.0f);
    auto bFill = bar.reduced(1.5f).withWidth((bar.getWidth() - 3.0f) * normB);
    juce::ColourGradient bg(kAccentOcean, bFill.getX(), bFill.getCentreY(),
                            kAccentTeal, bFill.getRight(), bFill.getCentreY(), false);
    g.setGradientFill(bg);
    g.fillRoundedRectangle(bFill, 3.0f);
}

void FretMIDIEditor::drawFretboard(juce::Graphics& g, juce::Rectangle<int> area) {
    g.setColour(kCardBg);
    g.fillRoundedRectangle(area.toFloat(), 10.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(area.toFloat().reduced(0.5f), 10.0f, 1.0f);
    g.setColour(kCardHiEdge);
    g.drawHorizontalLine(area.getY() + 1, static_cast<float>(area.getX() + 14),
                         static_cast<float>(area.getRight() - 14));

    auto inner = area.reduced(14, 7);
    const int nutX = inner.getX() + 44;
    const int rightX = inner.getRight() - 4;
    const int numFrets = 22;
    const int boardTop = inner.getY() + 2;
    const int boardBot = inner.getBottom() - 13;
    const int boardH = boardBot - boardTop;
    const float fretW = static_cast<float>(rightX - nutX) / static_cast<float>(numFrets);

    // Architectural dark obsidian-ebony fretboard gradient
    juce::Rectangle<float> woodRect(static_cast<float>(nutX), static_cast<float>(boardTop),
                                      static_cast<float>(rightX - nutX), static_cast<float>(boardH));
    juce::ColourGradient woodGrad(juce::Colour(0xff141822), woodRect.getCentreX(), woodRect.getY(),
                                  juce::Colour(0xff0b0e15), woodRect.getCentreX(), woodRect.getBottom(), false);
    g.setGradientFill(woodGrad);
    g.fillRoundedRectangle(woodRect, 5.0f);
    g.setColour(juce::Colour(0xff232b3a));
    g.drawRoundedRectangle(woodRect, 5.0f, 1.0f);

    static constexpr int kInlays[] = {3, 5, 7, 9, 12, 15, 17, 19, 21};
    for (int f = 0; f <= numFrets; ++f) {
        const float x = static_cast<float>(nutX) + static_cast<float>(f) * fretW;
        if (f == 0) {
            g.setColour(juce::Colour(0xffdce3ee));
            g.fillRoundedRectangle(x - 2.0f, static_cast<float>(boardTop + 1), 4.0f,
                                   static_cast<float>(boardH - 2), 1.2f);
        } else {
            g.setColour(juce::Colour(0xff343e52));
            g.drawLine(x, static_cast<float>(boardTop + 2), x, static_cast<float>(boardBot - 2), 1.3f);
            g.setColour(juce::Colour(0x18ffffff));
            g.drawLine(x - 0.7f, static_cast<float>(boardTop + 2), x - 0.7f, static_cast<float>(boardBot - 2), 0.6f);
        }
    }

    for (int f : kInlays) {
        const float cx = static_cast<float>(nutX) + (static_cast<float>(f) - 0.5f) * fretW;
        const float cy = static_cast<float>(boardTop) + static_cast<float>(boardH) * 0.5f;
        auto drawPearl = [&](float px, float py) {
            g.setColour(juce::Colour(0xff465066));
            g.fillEllipse(px - 2.8f, py - 2.8f, 5.6f, 5.6f);
            g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.45f));
            g.fillEllipse(px - 1.7f, py - 1.7f, 3.4f, 3.4f);
        };
        if (f == 12) {
            drawPearl(cx, cy - 14.0f);
            drawPearl(cx, cy + 14.0f);
        } else {
            drawPearl(cx, cy);
        }
        g.setColour(kTextMuted.withAlpha(0.75f));
        g.setFont(juce::FontOptions(8.6f, juce::Font::bold));
        g.drawText(juce::String(f), static_cast<int>(cx - 10.0f), boardBot + 1, 20, 12,
                   juce::Justification::centred);
    }

    const int tuningIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 3);
    const bool preferHex = (*apvts.getRawParameterValue("hexStringMpe") > 0.5f) || (proc.getEngineArchVersion() >= 6);
    auto placed = solveSixStringFingering(cachedVoices, kTuningOpenMidi[tuningIdx], numFrets, preferHex);
    std::array<const PlacedFretNote*, 6> stringVoice{};
    for (const auto& pn : placed) {
        stringVoice[static_cast<size_t>(pn.strIdx)] = &pn;
    }

    if (placed.size() == 6) {
        g.setColour(kAccentGreen.withAlpha(0.24f));
        g.drawRoundedRectangle(woodRect.reduced(0.5f), 5.0f, 1.4f);
    }

    const int splitIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("splitZone")), 0, 2);

    float stringY[6];
    for (int s = 0; s < 6; ++s) {
        const int row = 5 - s;
        const float y = static_cast<float>(boardTop) + 8.5f +
                        static_cast<float>(row) * (static_cast<float>(boardH - 17) / 5.0f);
        stringY[s] = y;
        const auto* pn = stringVoice[static_cast<size_t>(s)];
        const bool lit = (pn != nullptr);
        const int sMode = cachedStrModes[static_cast<size_t>(s)];
        const bool strMuted = (sMode == 3);
        const bool dimmedBySplit = strMuted || (splitIdx == 1 && s >= 3) || (splitIdx == 2 && s < 3);

        juce::Colour lblCol = lit ? (pn->voice.latched ? kAccentViolet : kAccentTeal)
                                  : (strMuted ? kAccentRed.withAlpha(0.55f)
                                              : (sMode == 1 ? kAccentAmber.withAlpha(0.85f)
                                                            : (sMode == 2 ? kAccentOcean.withAlpha(0.90f)
                                                                          : (dimmedBySplit ? kTextMuted.withAlpha(0.32f) : kTextMuted))));
        g.setColour(lblCol);
        g.setFont(juce::FontOptions(8.8f, juce::Font::bold));
        g.drawText(kTuningStringNames[tuningIdx][s], inner.getX() - 4, static_cast<int>(y) - 6, 20, 12,
                   juce::Justification::centredRight);
        if (sMode != 0) {
            g.setFont(juce::FontOptions(7.2f, juce::Font::bold));
            const char* tag = (sMode == 1) ? "-1" : ((sMode == 2) ? "+1" : "X");
            g.drawText(tag, inner.getX() + 18, static_cast<int>(y) - 6, 16, 12, juce::Justification::centredLeft);
        }

        const float thickness = 0.85f + static_cast<float>(5 - s) * 0.22f;
        const float x0 = static_cast<float>(nutX);
        const float x1 = static_cast<float>(rightX);

        if (lit && !pn->voice.latched && std::abs(pn->voice.bendSemitones) > 0.12f) {
            const float fretX = (pn->fret == 0)
                                    ? (x0 + 4.0f)
                                    : (x0 + (static_cast<float>(pn->fret) - 0.5f) * fretW);
            const float bendDir = (s <= 1) ? 1.0f : -1.0f;
            const float deflect = bendDir * std::clamp(pn->voice.bendSemitones, -2.5f, 2.5f) * 3.8f;
            const float bentY = std::clamp(y + deflect, static_cast<float>(boardTop + 4),
                                           static_cast<float>(boardBot - 4));

            juce::Path bentStr;
            bentStr.startNewSubPath(x0, y);
            bentStr.lineTo(std::max(x0, fretX - fretW * 0.45f), y + deflect * 0.15f);
            bentStr.quadraticTo(fretX, bentY, std::min(x1, fretX + fretW * 0.75f), bentY * 0.75f + y * 0.25f);
            bentStr.lineTo(x1, y);

            const float bendAmt = std::clamp(std::abs(pn->voice.bendSemitones) / 1.5f, 0.0f, 1.0f);
            const juce::Colour bendCol = kAccentTeal.interpolatedWith(kAccentAmber, bendAmt);
            g.setColour(bendCol.withAlpha(0.28f));
            g.strokePath(bentStr, juce::PathStrokeType(thickness + 3.2f, juce::PathStrokeType::curved,
                                                       juce::PathStrokeType::rounded));
            g.setColour(bendCol.brighter(0.25f));
            g.strokePath(bentStr, juce::PathStrokeType(thickness + 0.3f, juce::PathStrokeType::curved,
                                                       juce::PathStrokeType::rounded));
        } else {
            juce::Colour strCol = lit ? (pn->voice.latched ? kAccentViolet.brighter(0.2f) : kAccentTeal.brighter(0.22f))
                                      : (s < 3 ? juce::Colour(0xff6b6968) : juce::Colour(0xff68768c));
            if (dimmedBySplit && !lit) strCol = strCol.withAlpha(0.26f);
            if (lit) {
                const float pluck = stringPluckEnv[static_cast<size_t>(s)];
                if (pluck > 0.05f && !pn->voice.latched) {
                    const float startX = (pn->fret == 0)
                                             ? x0
                                             : (x0 + (static_cast<float>(pn->fret) - 0.5f) * fretW);
                    const float vibAmp = pluck * (1.4f + 0.18f * static_cast<float>(5 - s));
                    const float phase = std::sin(pulsePhase * 6.5f + static_cast<float>(s) * 1.3f);
                    const float midX = 0.5f * (startX + x1);
                    juce::Path vibHi;
                    vibHi.startNewSubPath(startX, y);
                    vibHi.quadraticTo(midX, y + vibAmp * phase, x1, y);
                    g.setColour(strCol.withAlpha(0.30f * pluck));
                    g.strokePath(vibHi, juce::PathStrokeType(thickness + 2.0f));
                }
                g.setColour(strCol.withAlpha(0.22f));
                g.drawLine(x0, y, x1, y, thickness + 2.8f);
            }
            g.setColour(strCol);
            g.drawLine(x0, y, x1, y, thickness);
        }
    }

    // Sleek zero-overlap horizontal note capsules on strings (12.2px height < 13.6px string pitch!)
    for (const auto& pn : placed) {
        const auto& v = pn.voice;
        const float cx = (pn.fret == 0) ? (static_cast<float>(nutX) + 12.0f)
                                        : (static_cast<float>(nutX) + (static_cast<float>(pn.fret) - 0.5f) * fretW);
        float cy = stringY[pn.strIdx];
        if (!v.latched && std::abs(v.bendSemitones) > 0.12f) {
            const float bendDir = (pn.strIdx <= 1) ? 1.0f : -1.0f;
            cy = std::clamp(cy + bendDir * std::clamp(v.bendSemitones, -2.5f, 2.5f) * 3.6f,
                            static_cast<float>(boardTop + 7), static_cast<float>(boardBot - 7));
        }
        const float capW = 24.0f + std::clamp(v.velocity, 0.0f, 1.0f) * 2.5f;
        const float capH = 12.2f;
        const float bendAmt = std::clamp(std::abs(v.bendSemitones) / 1.5f, 0.0f, 1.0f);
        const juce::Colour dotCol = v.latched ? kAccentViolet
                                  : ((std::abs(v.bendSemitones) > 0.16f)
                                         ? kAccentTeal.interpolatedWith(kAccentAmber, bendAmt)
                                         : kAccentTeal);

        auto capRect = juce::Rectangle<float>(cx - capW * 0.5f, cy - capH * 0.5f, capW, capH);
        g.setColour(dotCol.withAlpha(0.22f));
        g.fillRoundedRectangle(capRect.expanded(3.0f, 1.8f), 7.5f);
        g.setColour(dotCol);
        g.fillRoundedRectangle(capRect, capH * 0.5f);

        g.setColour(juce::Colour(0xff070a10));
        g.setFont(juce::FontOptions(8.4f, juce::Font::bold));
        g.drawText(midiToNoteName(v.midiNote), capRect.toNearestInt(), juce::Justification::centred);
    }

    // Subtle right-aligned status micro-badges inside upper fretboard right corner
    int badgeRight = rightX - 6;
    auto drawBadge = [&](const juce::String& text, juce::Colour col) {
        const int bw = std::max(48, text.length() * 6 + 12);
        auto r = juce::Rectangle<float>(static_cast<float>(badgeRight - bw),
                                        static_cast<float>(boardTop + 4), static_cast<float>(bw), 15.0f);
        g.setColour(juce::Colour(0xff0a0d14).withAlpha(0.90f));
        g.fillRoundedRectangle(r, 4.0f);
        g.setColour(col.withAlpha(0.18f));
        g.fillRoundedRectangle(r, 4.0f);
        g.setColour(col.withAlpha(0.62f));
        g.drawRoundedRectangle(r, 4.0f, 1.0f);
        g.setColour(col);
        g.setFont(juce::FontOptions(8.2f, juce::Font::bold));
        g.drawText(text, r.toNearestInt(), juce::Justification::centred);
        badgeRight -= (bw + 5);
    };
    if (cachedGuitarCalibrated) drawBadge("MY GUITAR", kAccentGreen);
    if (cachedBassOctEnabled && cachedBassOct.active) {
        drawBadge("SUB " + midiToNoteName(cachedBassOct.emittedMidiNote), kAccentAmber);
    } else if (cachedBassOctEnabled) {
        drawBadge("BASS -1", kAccentTeal);
    }
    if (cachedScaleType > 0) {
        drawBadge(juce::String(kKeyNames[cachedScaleRoot]) + " " + juce::String(kScaleBadgeNames[cachedScaleType]),
                  kAccentViolet);
    }
    if (*apvts.getRawParameterValue("hexStringMpe") > 0.5f) drawBadge("HEX CH2-7", kAccentOcean);
    if (cachedOctaveIdx != 2) drawBadge("OCT " + juce::String(kOctaveLabels[cachedOctaveIdx]), kAccentAmber);
    if (splitIdx == 1) drawBadge("BASS <= D3", kAccentOcean);
    else if (splitIdx == 2) drawBadge("UPPER >= G3", kAccentOcean);
    if (cachedProfileIdx == 1) drawBadge("DRIVE", kAccentAmber);
    else if (cachedProfileIdx == 2) drawBadge("ACOUSTIC", kAccentGreen);
}

void FretMIDIEditor::drawLearnGuitarWizard(juce::Graphics& g, juce::Rectangle<int> area) {
    const int curStr = std::clamp(cachedLearn.currentString, 0, 5);
    const bool capturing = (cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::Capturing);
    const bool cooldown  = (cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::NextCooldown);
    const juce::Colour accent = capturing ? kAccentGreen : kAccentTeal;

    g.setColour(kCardBg);
    g.fillRoundedRectangle(area.toFloat(), 10.0f);
    g.setColour(accent.withAlpha(0.60f));
    g.drawRoundedRectangle(area.toFloat().reduced(0.5f), 10.0f, 1.2f);

    g.setColour(accent);
    g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
    g.drawText(juce::String::fromUTF8("LEARN MY GUITAR \xc2\xb7 5-SECOND 6-STRING FINGERPRINT"),
               area.getX() + 18, area.getY() + 10, 380, 14, juce::Justification::centredLeft);

    auto mutePill = juce::Rectangle<float>(static_cast<float>(area.getRight() - 224),
                                           static_cast<float>(area.getY() + 8), 206.0f, 19.0f);
    g.setColour(kAccentAmber.withAlpha(0.16f));
    g.fillRoundedRectangle(mutePill, 5.0f);
    g.setColour(kAccentAmber.withAlpha(0.65f));
    g.drawRoundedRectangle(mutePill, 5.0f, 1.0f);
    g.setColour(kAccentAmber);
    g.setFont(juce::FontOptions(8.6f, juce::Font::bold));
    g.drawText(juce::String::fromUTF8("MIDI MUTED \xc2\xb7 PLUCK OPEN STRINGS"),
               mutePill.toNearestInt(), juce::Justification::centred);

    static constexpr const char* kLearnStrNames[6] = {"E2", "A2", "D3", "G3", "B3", "E4"};
    static constexpr const char* kLearnStrDesc[6]  = {"6th · Low E", "5th · A", "4th · D", "3rd · G", "2nd · B", "1st · High E"};
    const int cardY = area.getY() + 36;
    const int cardH = 84;
    const int cardGap = 10;
    const int totalW = area.getWidth() - 36;
    const int cardW = (totalW - 5 * cardGap) / 6;

    for (int s = 0; s < 6; ++s) {
        const bool done = ((cachedLearn.capturedMask & (1 << s)) != 0);
        const bool isCur = (s == curStr) && !done;
        auto cr = juce::Rectangle<float>(static_cast<float>(area.getX() + 18 + s * (cardW + cardGap)),
                                         static_cast<float>(cardY),
                                         static_cast<float>(cardW), static_cast<float>(cardH));

        g.setColour(done ? kAccentGreen.withAlpha(0.14f) : (isCur ? accent.withAlpha(0.16f) : kCardBgDeep));
        g.fillRoundedRectangle(cr, 8.0f);
        g.setColour(done ? kAccentGreen.withAlpha(0.85f) : (isCur ? accent.withAlpha(0.95f) : kCardBorder));
        g.drawRoundedRectangle(cr, 8.0f, isCur ? 1.6f : 1.0f);

        g.setColour(done ? kAccentGreen : (isCur ? kTextMain : kTextMuted));
        g.setFont(juce::FontOptions(22.0f, juce::Font::bold));
        g.drawText(kLearnStrNames[s], cr.toNearestInt().withHeight(34).translated(0, 6), juce::Justification::centred);

        g.setColour(done ? kTextSoft : (isCur ? accent : kTextMuted.withAlpha(0.75f)));
        g.setFont(juce::FontOptions(9.2f, juce::Font::bold));
        g.drawText(juce::String::fromUTF8(kLearnStrDesc[s]),
                   cr.toNearestInt().withTrimmedTop(37).withHeight(14), juce::Justification::centred);

        auto pBar = juce::Rectangle<float>(cr.getX() + 12.0f, cr.getBottom() - 20.0f, cr.getWidth() - 24.0f, 10.0f);
        if (done) {
            g.setColour(kAccentGreen);
            g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
            g.drawText(juce::String::fromUTF8("\xe2\x9c\x93 LEARNED"), pBar.toNearestInt(), juce::Justification::centred);
        } else if (isCur) {
            g.setColour(kWellBg);
            g.fillRoundedRectangle(pBar, 5.0f);
            float fillFrac = capturing ? std::clamp(cachedLearn.progress, 0.08f, 1.0f)
                                       : (0.14f + 0.08f * (0.5f + 0.5f * std::sin(pulsePhase * 2.5f)));
            g.setColour(capturing ? kAccentGreen : kAccentTeal);
            g.fillRoundedRectangle(pBar.withWidth(pBar.getWidth() * fillFrac), 5.0f);
        } else {
            g.setColour(kTextMuted.withAlpha(0.45f));
            g.setFont(juce::FontOptions(9.0f));
            g.drawText("Waiting", pBar.toNearestInt(), juce::Justification::centred);
        }
    }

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
        : "Saved automatically to your Mac so FretMIDI remembers your guitar every time you open your DAW.";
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
                               : (inTune ? kAccentGreen : (closeTune ? kAccentTeal : kAccentAmber));

    g.setColour(kCardBg);
    g.fillRoundedRectangle(area.toFloat(), 10.0f);
    if (inTune) {
        juce::ColourGradient lockGlow(kAccentGreen.withAlpha(0.12f), area.toFloat().getCentreX(), area.toFloat().getCentreY(),
                                      juce::Colours::transparentBlack, area.toFloat().getX(), area.toFloat().getCentreY(), true);
        g.setGradientFill(lockGlow);
        g.fillRoundedRectangle(area.toFloat(), 10.0f);
    }
    g.setColour(inTune ? kAccentGreen.withAlpha(0.75f) : kAccentAmber.withAlpha(0.45f));
    g.drawRoundedRectangle(area.toFloat().reduced(0.6f), 10.0f, inTune ? 1.4f : 1.1f);

    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
    g.drawText(juce::String::fromUTF8("PRO CHROMATIC STROBE TUNER \xc2\xb7 A4 = 440 Hz"),
               area.getX() + 18, area.getY() + 10, 320, 15, juce::Justification::centredLeft);

    auto mutePill = juce::Rectangle<float>(static_cast<float>(area.getRight() - 238),
                                           static_cast<float>(area.getY() + 8), 220.0f, 19.0f);
    g.setColour(kAccentAmber.withAlpha(0.16f));
    g.fillRoundedRectangle(mutePill, 5.0f);
    g.setColour(kAccentAmber.withAlpha(0.68f));
    g.drawRoundedRectangle(mutePill, 5.0f, 1.0f);
    g.setColour(kAccentAmber);
    g.setFont(juce::FontOptions(8.6f, juce::Font::bold));
    g.drawText(juce::String::fromUTF8("MIDI MUTED \xc2\xb7 CLICK TUNING TO RESUME"),
               mutePill.toNearestInt(), juce::Justification::centred);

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
    const int gridY = area.getY() + 38;
    const int pillW = 76;
    const int pillH = 38;
    const int gapX = 8;
    const int gapY = 8;
    for (int s = 0; s < 6; ++s) {
        const int col = s / 3;
        const int row = 2 - (s % 3);
        auto pr = juce::Rectangle<float>(static_cast<float>(gridX + col * (pillW + gapX)),
                                         static_cast<float>(gridY + row * (pillH + gapY)),
                                         static_cast<float>(pillW), static_cast<float>(pillH));
        const bool isTarget = (s == nearestStr);
        const juce::Colour pCol = isTarget ? tuneCol : kCardBorder;
        g.setColour(isTarget ? pCol.withAlpha(0.18f) : kCardBgDeep);
        g.fillRoundedRectangle(pr, 7.0f);
        g.setColour(isTarget ? pCol.withAlpha(0.88f) : kCardBorder);
        g.drawRoundedRectangle(pr, 7.0f, isTarget ? 1.4f : 1.0f);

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

    const int rx = area.getX() + 202;
    const int rw = area.getRight() - 20 - rx;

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
        g.fillRoundedRectangle(statusBox, 7.0f);
        g.setColour(tuneCol.withAlpha(0.85f));
        g.drawRoundedRectangle(statusBox, 7.0f, 1.3f);
        g.setColour(tuneCol);
        g.setFont(juce::FontOptions(15.0f, juce::Font::bold));
        const juce::String cTxt = inTune ? "IN TUNE" : juce::String::formatted("%+.1f ct", cents);
        g.drawText(cTxt, statusBox.toNearestInt(), juce::Justification::centred);
    } else {
        g.setColour(kTextMuted.withAlpha(0.70f));
        g.setFont(juce::FontOptions(13.0f, juce::Font::bold));
        g.drawText("Pluck any open string to tune...", rx + 128, area.getY() + 48, 300, 22,
                   juce::Justification::centredLeft);
    }

    auto strobeRect = juce::Rectangle<float>(static_cast<float>(rx), static_cast<float>(area.getY() + 94),
                                             static_cast<float>(rw), 24.0f);
    g.setColour(kWellBg);
    g.fillRoundedRectangle(strobeRect, 6.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(strobeRect, 6.0f, 1.0f);

    {
        juce::Graphics::ScopedSaveState ss(g);
        g.reduceClipRegion(strobeRect.reduced(2.0f).toNearestInt());
        const int nBars = 32;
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
                                       strobeRect.getHeight() - 8.0f, 2.5f);
            }
        }
        g.setColour(juce::Colour(0xddffffff));
        g.drawLine(strobeRect.getCentreX(), strobeRect.getY() + 1.0f,
                   strobeRect.getCentreX(), strobeRect.getBottom() - 1.0f, 2.0f);
    }

    auto scaleRect = juce::Rectangle<float>(static_cast<float>(rx), static_cast<float>(area.getY() + 130),
                                            static_cast<float>(rw), 20.0f);
    g.setColour(kWellBg);
    g.fillRoundedRectangle(scaleRect, 5.0f);
    g.setColour(kCardBorder);
    g.drawRoundedRectangle(scaleRect, 5.0f, 1.0f);

    const float padX = 16.0f;
    const float trackW = scaleRect.getWidth() - 2.0f * padX;
    const float midX = scaleRect.getCentreX();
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

void FretMIDIEditor::resized() {
    // Header (y = 0..56): Standalone setup chip + 5 Iconic Soundscape Preset Pills + 6 Utility Actions
    audioSetupButton.setBounds(154, 10, 52, 19);

    static constexpr int kPresetW[5] = {84, 96, 74, 88, 86};
    int presetX = 216;
    for (int i = 0; i < 5; ++i) {
        presetPills[static_cast<size_t>(i)].setBounds(presetX, 14, kPresetW[i], 28);
        presetX += kPresetW[i] + 3;
    }

    studioModeButton.setBounds(668, 14, 52, 28);
    learnGuitarButton.setBounds(724, 14, 68, 28);
    tunerButton.setBounds(796, 14, 52, 28);
    calibrateButton.setBounds(852, 14, 54, 28);
    advancedButton.setBounds(910, 14, 50, 28);
    panicButton.setBounds(964, 14, 56, 28);

    // Guided "Learn My Guitar" wizard overlay controls (only visible when Learn Mode is active)
    learnSkipButton.setBounds(800, 228, 98, 28);
    learnResetButton.setBounds(906, 228, 98, 28);

    // Pitch Ribbon Top-HUD Interactive Pills (Auto-Key Sync + Live MIDI Take Rec + Save .mid)
    detectedKeyButton.setBounds(324, 71, 80, 19);
    recMidiButton.setBounds(408, 71, 56, 19);
    exportMidiButton.setBounds(468, 71, 62, 19);

    // Card 1: Ethereal Synth Engine (y = 410..484)
    synthLabel.setBounds(34, 418, 96, 13);
    static constexpr int kSynW[5] = {96, 86, 86, 78, 92};
    int sx = 34;
    for (int i = 0; i < 5; ++i) {
        synthPills[static_cast<size_t>(i)].setBounds(sx, 436, kSynW[i], 32);
        sx += kSynW[i] + 5;
    }

    auto placeMacro = [](int x, int y, int w, juce::Label& lbl, juce::Slider& sl) {
        lbl.setBounds(x, y, w - 34, 13);
        sl.setBounds(x, y + 18, w, 32);
    };
    const int macroStartX = 520;
    const int macroW = 90;
    const int macroGap = 9;
    placeMacro(macroStartX + 0 * (macroW + macroGap), 418, macroW, spaceLabel, synthSpaceSlider);
    placeMacro(macroStartX + 1 * (macroW + macroGap), 418, macroW, shimmerLabel, synthShimmerSlider);
    placeMacro(macroStartX + 2 * (macroW + macroGap), 418, macroW, toneLabel, synthToneSlider);
    placeMacro(macroStartX + 3 * (macroW + macroGap), 418, macroW, driveLabel, synthDriveSlider);
    placeMacro(macroStartX + 4 * (macroW + macroGap), 418, macroW, mixLabel, synthMixSlider);

    // Card 2: Polyphonic In-Key MPE Harmonizer (y = 494..572)
    harmModeLabel.setBounds(34, 502, 112, 13);
    harmModeBox.setBounds(34, 520, 112, 32);

    harmKeyLabel.setBounds(152, 502, 56, 13);
    harmKeyBox.setBounds(152, 520, 56, 32);

    harmScaleLabel.setBounds(214, 502, 90, 13);
    harmScaleBox.setBounds(214, 520, 90, 32);

    harmSnapButton.setBounds(310, 520, 56, 32);

    harmIntervalsLabel.setBounds(390, 502, 130, 13);
    for (int i = 0; i < 8; ++i) {
        harmIntervalPills[static_cast<size_t>(i)].setBounds(390 + i * 58, 520, 52, 32);
    }

    harmMixLabel.setBounds(872, 502, 88, 13);
    harmMixSlider.setBounds(872, 520, 134, 32);

    // Card 3: Input, Anti-Feedback & Performance Deck (y = 582..686)
    auto placeInputBar = [](int x, int w, juce::Label& lbl, juce::Slider& sl) {
        lbl.setBounds(x, 590, w - 58, 13);
        sl.setBounds(x, 605, w, 28);
    };
    placeInputBar(34, 158, gainLabel, inputGainSlider);
    placeInputBar(204, 158, gateLabel, gateSlider);
    placeInputBar(374, 158, sensLabel, sensSlider);

    monitorLabel.setBounds(560, 590, 240, 13);
    speakerSafeButton.setBounds(560, 605, 188, 28);
    dryThruButton.setBounds(762, 605, 114, 28);
    holdButton.setBounds(888, 605, 118, 28);

    // Row 2 of Card 3 (y = 648..676)
    const int r2Y = 649;
    octaveLabel.setBounds(34, r2Y, 32, 26);
    for (int i = 0; i < 5; ++i) {
        octavePills[static_cast<size_t>(i)].setBounds(68 + i * 40, r2Y, 36, 26);
    }

    velocityLabel.setBounds(280, r2Y, 30, 26);
    static constexpr int kVelW[4] = {62, 66, 60, 50};
    int vx = 312;
    for (int i = 0; i < 4; ++i) {
        velocityPills[static_cast<size_t>(i)].setBounds(vx, r2Y, kVelW[i], 26);
        vx += kVelW[i] + 4;
    }

    bassOctButton.setBounds(576, r2Y, 102, 26);

    profileQuickLabel.setBounds(696, r2Y, 44, 26);
    static constexpr int kProfW[3] = {84, 76, 92};
    int px = 744;
    for (int i = 0; i < 3; ++i) {
        profileQuickPills[static_cast<size_t>(i)].setBounds(px, r2Y, kProfW[i], 26);
        px += kProfW[i] + 5;
    }

    // Expandable Advanced Pro Drawer (y = 696..884)
    if (showAdvanced) {
        const int advX = 34;
        const int advRow1Y = 719;
        const int colW = 152;
        const int gap = 12;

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

        const int advRow2Y = 770;
        deadzoneLabel.setBounds(34, advRow2Y, 126, 13);
        deadzoneBox.setBounds(34, advRow2Y + 15, 126, 26);

        midiChannelLabel.setBounds(170, advRow2Y, 78, 13);
        midiChannelBox.setBounds(170, advRow2Y + 15, 78, 26);

        scaleTypeLabel.setBounds(258, advRow2Y, 122, 13);
        scaleTypeBox.setBounds(258, advRow2Y + 15, 122, 26);

        scaleRootLabel.setBounds(388, advRow2Y, 62, 13);
        scaleRootBox.setBounds(388, advRow2Y + 15, 62, 26);

        pressureModeLabel.setBounds(460, advRow2Y, 124, 13);
        pressureModeBox.setBounds(460, advRow2Y + 15, 124, 26);

        const int togY = advRow2Y + 15;
        timbreButton.setBounds(602, togY, 124, 26);
        hexMpeButton.setBounds(738, togY, 126, 26);
        virtualMpeButton.setBounds(876, togY, 130, 26);

        const int row3Y = 837;
        for (int s = 0; s < 6; ++s) {
            stringModePills[static_cast<size_t>(s)].setBounds(240 + s * 112, row3Y, 104, 28);
        }
        bassPadSplitButton.setBounds(914, row3Y, 92, 28);
    }
}

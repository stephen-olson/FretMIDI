#include "PluginEditor.h"
#include "StandaloneBridge.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

// Guaranteed installed macOS editorial typography (Baskerville serif + Helvetica Neue sans)
juce::Font editorialSerif(float pt, bool bold = false, bool italic = false) {
    auto opts = juce::FontOptions("Baskerville", pt, juce::Font::plain);
    if (bold && italic)      opts = opts.withStyle("Bold Italic");
    else if (bold)           opts = opts.withStyle("Bold");
    else if (italic)         opts = opts.withStyle("Italic");
    else                     opts = opts.withStyle("Regular");
    return juce::Font(opts);
}

juce::Font editorialSans(float pt, bool medium = false) {
    auto opts = juce::FontOptions("Helvetica Neue", pt, juce::Font::plain);
    opts = opts.withStyle(medium ? "Medium" : "Regular");
    return juce::Font(opts);
}

constexpr int kTuningOpenMidi[4][6] = {
    {40, 45, 50, 55, 59, 64},  // Standard (E2 A2 D3 G3 B3 E4)
    {38, 45, 50, 55, 59, 64},  // Drop D
    {39, 44, 49, 54, 58, 63},  // Eb Standard
    {36, 43, 48, 53, 57, 62},  // Drop C
};

const char* kTuningStringNames[4][6] = {
    {"E2", "A2", "D3", "G3", "B3", "E4"},
    {"D2", "A2", "D3", "G3", "B3", "E4"},
    {"Eb", "Ab", "Db", "Gb", "Bb", "Eb"},
    {"C2", "G2", "C3", "F3", "A3", "D4"},
};

const char* kPresetNames[5] = {
    "still water",
    "glass cathedral",
    "velvet ninth",
    "distant horizon",
    "open air"
};

const char* kSynthParamIds[5] = {
    "synthMkgee", "synthSigur", "synthSubOrgan", "synthVangelis", "synthGlassChoir"
};

const char* kVoiceLabels[5] = {
    "tape", "bowed", "organ", "brass", "glass"
};

const char* kVoiceTips[5] = {
    "tape: warm woody transient, gentle cassette wow/flutter, tape saturation, and stereo chorus.",
    "bowed: expressive cello-guitar harmonic bloom, soft rosin breath, and wide ensemble strings.",
    "organ: deep locked sub-octave foundation with warm filtered drawbar harmonics.",
    "brass: detuned three-oscillator analog poly swell with resonant filter contour and drift.",
    "glass: crystalline harmonic bells, airy open formant choir, and octave-up halo."
};

const char* kHarmIntervalLabels[8] = {"-12", "-7", "-5", "+3", "+5", "+7", "+12", "+14"};
const char* kHarmIntervalTips[8] = {
    "Sub-octave (-12 st): deep foundation one octave below every played note.",
    "Lower fifth (-7 st / diatonic): warm baritone fifth below.",
    "Lower fourth (-5 st / diatonic): inverted fourth anchor below.",
    "Upper third (+3rd in key): lush diatonic harmony third above.",
    "Upper fourth (+4th in key): open ambient suspended fourth above.",
    "Upper fifth (+5th in key): soaring open fifth above.",
    "Octave halo (+12 st): radiant octave-up crystalline shimmer.",
    "Velvet ninth (+14 st / oct+2nd in key): airy ambient ninth extension."
};

const char* kOctaveLabels[5]       = {"-2", "-1", "0", "+1", "+2"};
const char* kVelocityLabels[4]     = {"Natural", "Express", "Punchy", "Fixed"};
const char* kProfileLabels[3]      = {"Electric", "Drive", "Acoustic"};
const char* kKeyNames[12]          = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};

struct PlacedFretNote {
    int strIdx{0};
    int fret{0};
    FretMIDIProcessor::VoiceUI voice;
};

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
            const int s = v.stringIndex;
            const int f = (s >= 0 && s < 6) ? (v.midiNote - openMidi[s]) : -1;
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
            const int spanCost = (maxFret >= minFret) ? (4 * (maxFret - minFret) + 3 * minFret) : 0;
            const int total = fretCostSum + spanCost + invPen;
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
            const int spanCost = (maxFret >= minFret) ? (4 * (maxFret - minFret) + 3 * minFret) : 0;
            const int total = costSum + spanCost;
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

constexpr int kEditorWidth = 840;
constexpr int kBaseHeight  = 580;

}  // namespace

// ============================================================================
// EditorialTheme (Paper Light default + 1-click Ink Dark)
// ============================================================================
EditorialTheme EditorialTheme::make(bool darkMode) {
    EditorialTheme t{};
    t.dark = darkMode;
    if (!darkMode) {
        t.bg             = juce::Colour(0xfffaf9f5);
        t.panel          = juce::Colour(0xffffffff);
        t.recessed       = juce::Colour(0xfff2efe9);
        t.ink            = juce::Colour(0xff181715);
        t.inkMuted       = juce::Colour(0xff706c64);
        t.hairline       = juce::Colour(0xff232220);
        t.grid           = juce::Colour(0xffdfdcd4);
        t.gridLight      = juce::Colour(0xffedeae3);

        t.sage           = juce::Colour(0xff3d8b68);
        t.sageWash       = juce::Colour(0xffd9ece2);
        t.periwinkle     = juce::Colour(0xff5874e6);
        t.periwinkleWash = juce::Colour(0xffdce4ff);
        t.ochre          = juce::Colour(0xffd99b38);
        t.ochreWash      = juce::Colour(0xfffdeac0);
        t.terracotta     = juce::Colour(0xffc96444);
        t.terracottaWash = juce::Colour(0xfff8dfd6);
        t.iris           = juce::Colour(0xff826bc8);
        t.irisWash       = juce::Colour(0xffeae4fa);
        t.tealSage       = juce::Colour(0xff2f8f8b);
        t.tealSageWash   = juce::Colour(0xffd7efef);

        t.keyWhite       = juce::Colour(0xffffffff);
        t.keyBlack       = juce::Colour(0xff232220);
        t.keyDivider     = juce::Colour(0xff232220);
    } else {
        t.bg             = juce::Colour(0xff121210);
        t.panel          = juce::Colour(0xff191917);
        t.recessed       = juce::Colour(0xff22211e);
        t.ink            = juce::Colour(0xfff2efe8);
        t.inkMuted       = juce::Colour(0xff8f8b81);
        t.hairline       = juce::Colour(0xff42403a);
        t.grid           = juce::Colour(0xff2a2925);
        t.gridLight      = juce::Colour(0xff21201d);

        t.sage           = juce::Colour(0xff57b58b);
        t.sageWash       = juce::Colour(0xff1f382c);
        t.periwinkle     = juce::Colour(0xff7b93f2);
        t.periwinkleWash = juce::Colour(0xff212842);
        t.ochre          = juce::Colour(0xffe8b254);
        t.ochreWash      = juce::Colour(0xff3b301b);
        t.terracotta     = juce::Colour(0xffde7e5e);
        t.terracottaWash = juce::Colour(0xff3a231c);
        t.iris           = juce::Colour(0xffa490e0);
        t.irisWash       = juce::Colour(0xff2b253d);
        t.tealSage       = juce::Colour(0xff4db2ad);
        t.tealSageWash   = juce::Colour(0xff1c3433);

        t.keyWhite       = juce::Colour(0xff1d1c19);
        t.keyBlack       = juce::Colour(0xff0b0b09);
        t.keyDivider     = juce::Colour(0xff42403a);
    }
    return t;
}

// ============================================================================
// FretMIDILookAndFeel (Editorial Hairline Paper & Ink)
// ============================================================================
FretMIDILookAndFeel::FretMIDILookAndFeel() {
    setTheme(EditorialTheme::make(false));
}

void FretMIDILookAndFeel::setTheme(const EditorialTheme& t) {
    theme = t;
    setColour(juce::TooltipWindow::backgroundColourId, t.panel);
    setColour(juce::TooltipWindow::textColourId, t.ink);
    setColour(juce::TooltipWindow::outlineColourId, t.hairline);
    setColour(juce::PopupMenu::backgroundColourId, t.panel);
    setColour(juce::PopupMenu::textColourId, t.ink);
    setColour(juce::PopupMenu::highlightedBackgroundColourId, t.recessed);
    setColour(juce::PopupMenu::highlightedTextColourId, t.ink);
    setColour(juce::ComboBox::textColourId, t.ink);
    setColour(juce::ComboBox::backgroundColourId, t.panel);
    setColour(juce::ComboBox::outlineColourId, t.hairline);
}

void FretMIDILookAndFeel::drawComboBox(juce::Graphics& g, int width, int height, bool isButtonDown,
                                       int /*buttonX*/, int /*buttonY*/, int /*buttonW*/, int /*buttonH*/,
                                       juce::ComboBox& box) {
    auto bounds = juce::Rectangle<float>(0.5f, 0.5f, static_cast<float>(width) - 1.0f,
                                         static_cast<float>(height) - 1.0f);
    const bool hover = box.isMouseOver() || isButtonDown;
    g.setColour(hover ? theme.recessed : theme.panel);
    g.fillRect(bounds);
    g.setColour(hover ? theme.ink : theme.hairline.withAlpha(0.75f));
    g.drawRect(bounds, 1.0f);

    // Delicate vector chevron
    juce::Path chev;
    const float cx = static_cast<float>(width) - 10.0f;
    const float cy = static_cast<float>(height) * 0.5f;
    chev.startNewSubPath(cx - 2.8f, cy - 1.3f);
    chev.lineTo(cx, cy + 1.8f);
    chev.lineTo(cx + 2.8f, cy - 1.3f);
    g.setColour(hover ? theme.ink : theme.inkMuted);
    g.strokePath(chev, juce::PathStrokeType(1.1f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
}

void FretMIDILookAndFeel::drawPopupMenuBackground(juce::Graphics& g, int width, int height) {
    auto b = juce::Rectangle<float>(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
    g.setColour(theme.panel);
    g.fillRect(b);
    g.setColour(theme.hairline);
    g.drawRect(b.reduced(0.5f), 1.0f);
}

void FretMIDILookAndFeel::drawPopupMenuItem(juce::Graphics& g, const juce::Rectangle<int>& area,
                                            bool isSeparator, bool isActive, bool isHighlighted,
                                            bool isTicked, bool /*hasSubMenu*/,
                                            const juce::String& text, const juce::String& /*shortcutKeyText*/,
                                            const juce::Drawable* /*icon*/, const juce::Colour* /*textColour*/) {
    if (isSeparator) {
        g.setColour(theme.grid);
        g.drawHorizontalLine(area.getCentreY(), static_cast<float>(area.getX() + 6),
                             static_cast<float>(area.getRight() - 6));
        return;
    }
    if (isHighlighted && isActive) {
        g.setColour(theme.recessed);
        g.fillRect(area.reduced(1, 0));
    }
    if (isTicked) {
        g.setColour(theme.sage);
        g.fillEllipse(static_cast<float>(area.getX() + 8), static_cast<float>(area.getCentreY()) - 2.5f, 5.0f, 5.0f);
    }
    g.setColour(isActive ? theme.ink : theme.inkMuted);
    g.setFont(editorialSans(11.0f, isTicked));
    g.drawText(text, area.withTrimmedLeft(20).withTrimmedRight(8), juce::Justification::centredLeft, true);
}

void FretMIDILookAndFeel::drawToggleButton(juce::Graphics& g, juce::ToggleButton& button,
                                           bool shouldDrawButtonAsHighlighted,
                                           bool /*shouldDrawButtonAsDown*/) {
    const bool on = button.isEnabled() && button.getToggleState();
    const float h = static_cast<float>(button.getHeight());
    const float boxS = 12.0f;
    const float boxX = 2.0f;
    const float boxY = (h - boxS) * 0.5f;

    auto boxRect = juce::Rectangle<float>(boxX, boxY, boxS, boxS);
    g.setColour(on ? theme.ink : theme.panel);
    g.fillRect(boxRect);
    g.setColour(shouldDrawButtonAsHighlighted ? theme.ink : theme.hairline);
    g.drawRect(boxRect, 1.0f);

    if (on) {
        juce::Path chk;
        chk.startNewSubPath(boxX + 2.6f, boxY + 6.2f);
        chk.lineTo(boxX + 5.1f, boxY + 8.8f);
        chk.lineTo(boxX + 9.5f, boxY + 3.4f);
        g.setColour(theme.bg);
        g.strokePath(chk, juce::PathStrokeType(1.4f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
    }

    g.setColour(button.isEnabled() ? (on ? theme.ink : theme.inkMuted) : theme.inkMuted.withAlpha(0.45f));
    g.setFont(editorialSans(10.5f, on));
    g.drawText(button.getButtonText(), static_cast<int>(boxX + boxS + 7.0f), 0,
               button.getWidth() - static_cast<int>(boxX + boxS + 8.0f), button.getHeight(),
               juce::Justification::centredLeft, true);
}

void FretMIDILookAndFeel::drawButtonBackground(juce::Graphics& g, juce::Button& button,
                                               const juce::Colour& /*backgroundColour*/,
                                               bool shouldDrawButtonAsHighlighted,
                                               bool shouldDrawButtonAsDown) {
    const juce::String style = button.getProperties().getWithDefault("style", "hairlineBtn").toString();
    const bool on = button.getToggleState();
    auto bounds = button.getLocalBounds().toFloat();

    if (style == "textLink" || style == "voiceLink") {
        if (style == "voiceLink" && on) {
            const int accentIdx = static_cast<int>(button.getProperties().getWithDefault("accentIdx", 0));
            const juce::Colour cols[5] = {theme.sage, theme.tealSage, theme.ochre, theme.terracotta, theme.iris};
            const juce::Colour acc = cols[std::clamp(accentIdx, 0, 4)];
            const float cx = bounds.getCentreX();
            const float tw = std::min(bounds.getWidth() - 4.0f,
                                      editorialSans(10.5f, true).getStringWidthFloat(button.getButtonText()) + 6.0f);
            g.setColour(acc);
            g.fillEllipse(cx - 2.0f, bounds.getY() + 1.0f, 4.0f, 4.0f);
            g.drawLine(cx - tw * 0.5f, bounds.getBottom() - 1.0f,
                       cx + tw * 0.5f, bounds.getBottom() - 1.0f, 1.4f);
        } else if (style == "textLink" && (on || (shouldDrawButtonAsHighlighted && button.isEnabled()))) {
            const bool rightAlign = static_cast<bool>(button.getProperties().getWithDefault("rightAlign", false));
            const bool leftAlign  = static_cast<bool>(button.getProperties().getWithDefault("leftAlign", false));
            const bool useSage    = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
            const bool useIris    = static_cast<bool>(button.getProperties().getWithDefault("irisAccent", false));
            const bool serifLink  = static_cast<bool>(button.getProperties().getWithDefault("serifLink", false));
            const float pt        = static_cast<float>(button.getProperties().getWithDefault("fontPt", 10.5));
            const juce::Font f    = serifLink ? editorialSerif(pt, on, false) : editorialSans(pt, on);
            const float tw        = std::min(bounds.getWidth() - 4.0f, f.getStringWidthFloat(button.getButtonText()) + 4.0f);
            float lx0 = bounds.getCentreX() - tw * 0.5f;
            if (leftAlign)       lx0 = bounds.getX() + 2.0f;
            else if (rightAlign) lx0 = bounds.getRight() - 2.0f - tw;
            const juce::Colour col = on ? (useSage ? theme.sage : (useIris ? theme.iris : theme.ink)) : theme.grid;
            g.setColour(col);
            g.drawLine(lx0, bounds.getBottom() - 2.0f, lx0 + tw, bounds.getBottom() - 2.0f, on ? 1.25f : 1.0f);
        }
        return;
    }

    if (style == "gridCell") {
        auto r = bounds.reduced(0.5f);
        if (on) {
            const bool warnAccent = static_cast<bool>(button.getProperties().getWithDefault("warnAccent", false));
            g.setColour(warnAccent ? theme.terracotta : theme.ink);
            g.fillRect(r);
        } else {
            g.setColour(shouldDrawButtonAsDown ? theme.grid : (shouldDrawButtonAsHighlighted ? theme.recessed : theme.panel));
            g.fillRect(r);
        }
        g.setColour(theme.hairline);
        g.drawRect(r, 1.0f);
        return;
    }

    // Default hairlineBtn: crisp 1px rectangular architectural button
    auto r = bounds.reduced(0.5f);
    const bool sageBtn = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
    const bool warnBtn = static_cast<bool>(button.getProperties().getWithDefault("warnAccent", false));
    if (on) {
        g.setColour(sageBtn ? theme.sageWash : (warnBtn ? theme.terracottaWash : theme.ink));
        g.fillRect(r);
        g.setColour(sageBtn ? theme.sage : (warnBtn ? theme.terracotta : theme.ink));
        g.drawRect(r, 1.0f);
    } else {
        g.setColour(shouldDrawButtonAsDown ? theme.grid : (shouldDrawButtonAsHighlighted ? theme.recessed : theme.panel));
        g.fillRect(r);
        g.setColour(warnBtn ? theme.terracotta.withAlpha(0.7f)
                            : (shouldDrawButtonAsHighlighted ? theme.ink : theme.hairline.withAlpha(0.8f)));
        g.drawRect(r, 1.0f);
    }
}

void FretMIDILookAndFeel::drawButtonText(juce::Graphics& g, juce::TextButton& button,
                                         bool shouldDrawButtonAsHighlighted,
                                         bool /*shouldDrawButtonAsDown*/) {
    const juce::String style = button.getProperties().getWithDefault("style", "hairlineBtn").toString();
    const bool on = button.getToggleState();
    const bool enabled = button.isEnabled();

    juce::Colour textCol = theme.ink;
    juce::Font font = editorialSans(10.5f, on);
    juce::Justification just = juce::Justification::centred;

    if (style == "textLink") {
        const bool rightAlign = static_cast<bool>(button.getProperties().getWithDefault("rightAlign", false));
        const bool leftAlign  = static_cast<bool>(button.getProperties().getWithDefault("leftAlign", false));
        const bool useSage    = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
        const bool useIris    = static_cast<bool>(button.getProperties().getWithDefault("irisAccent", false));
        const bool serifLink  = static_cast<bool>(button.getProperties().getWithDefault("serifLink", false));
        const float pt = static_cast<float>(button.getProperties().getWithDefault("fontPt", 10.5));
        just = rightAlign ? juce::Justification::centredRight
                          : (leftAlign ? juce::Justification::centredLeft : juce::Justification::centred);
        font = serifLink ? editorialSerif(pt, on, false) : editorialSans(pt, on);
        if (!enabled) {
            textCol = theme.inkMuted.withAlpha(0.35f);
        } else if (on) {
            textCol = useSage ? theme.sage : (useIris ? theme.iris : theme.ink);
        } else {
            textCol = shouldDrawButtonAsHighlighted ? theme.ink : theme.inkMuted;
        }
    } else if (style == "voiceLink") {
        font = editorialSans(10.5f, on);
        textCol = on ? theme.ink : (shouldDrawButtonAsHighlighted ? theme.ink : theme.inkMuted);
        g.setColour(textCol);
        g.setFont(font);
        g.drawText(button.getButtonText(), button.getLocalBounds().withTrimmedTop(4), juce::Justification::centred, true);
        return;
    } else if (style == "gridCell") {
        font = editorialSans(button.getHeight() <= 24 ? 9.5f : 10.5f, on);
        textCol = on ? theme.bg : (shouldDrawButtonAsHighlighted ? theme.ink : theme.inkMuted);
    } else {
        const bool sageBtn = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
        const bool warnBtn = static_cast<bool>(button.getProperties().getWithDefault("warnAccent", false));
        font = editorialSans(10.0f, on);
        if (on) {
            textCol = sageBtn ? theme.sage : (warnBtn ? theme.terracotta : theme.bg);
        } else {
            textCol = warnBtn ? theme.terracotta : (shouldDrawButtonAsHighlighted ? theme.ink : theme.ink);
        }
    }

    g.setColour(textCol);
    g.setFont(font);
    g.drawText(button.getButtonText(), button.getLocalBounds().reduced(2, 0), just, true);
}

juce::Font FretMIDILookAndFeel::getTextButtonFont(juce::TextButton&, int buttonHeight) {
    return editorialSans(buttonHeight <= 22 ? 9.5f : 10.5f, false);
}

juce::Font FretMIDILookAndFeel::getComboBoxFont(juce::ComboBox&) {
    return editorialSans(10.2f, false);
}

// ============================================================================
// HairlineRotaryDial (Circular 1px Ink Ring + Serif Center Readout)
// ============================================================================
HairlineRotaryDial::HairlineRotaryDial(const EditorialTheme& themeRef,
                                       juce::Colour EditorialTheme::* accentMember,
                                       std::function<juce::String(double)> formatter)
    : theme(themeRef), accentField(accentMember), valueFmt(std::move(formatter)) {
    setSliderStyle(juce::Slider::RotaryVerticalDrag);
    setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
    setMouseDragSensitivity(130);
    setScrollWheelEnabled(true);
}

void HairlineRotaryDial::paint(juce::Graphics& g) {
    auto b = getLocalBounds().toFloat();
    const float cx = b.getCentreX();
    const float cy = b.getCentreY();
    const float r  = std::min(b.getWidth(), b.getHeight()) * 0.5f - 4.0f;

    const float norm = static_cast<float>(std::clamp(valueToProportionOfLength(getValue()), 0.0, 1.0));
    const bool hover = isMouseOverOrDragging();
    const juce::Colour accent = theme.*accentField;

    // Clean pure paper disc interior
    g.setColour(hover ? theme.recessed.withAlpha(0.55f) : theme.panel);
    g.fillEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f);

    // Subtle uniform chronometer tick marks around 270-degree sweep (-135 deg to +135 deg)
    constexpr float kStartA = -2.3561945f;
    constexpr float kEndA   =  2.3561945f;
    const float curA = kStartA + norm * (kEndA - kStartA);

    g.setColour(theme.inkMuted.withAlpha(0.28f));
    for (int i = 0; i <= 16; ++i) {
        const float a = kStartA + (static_cast<float>(i) / 16.0f) * (kEndA - kStartA);
        const float rIn  = r + 1.2f;
        const float rOut = r + ((i % 4 == 0) ? 3.4f : 2.3f);
        g.drawLine(cx + rIn * std::sin(a), cy - rIn * std::cos(a),
                   cx + rOut * std::sin(a), cy - rOut * std::cos(a), 0.75f);
    }

    // Crisp 1px full circular ink hairline ring
    g.setColour(hover ? theme.ink : theme.hairline);
    g.drawEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f, 1.0f);

    // Subtle colored active arc on perimeter
    if (norm > 0.005f) {
        juce::Path arc;
        arc.addCentredArc(cx, cy, r, r, 0.0f, kStartA, curA, true);
        g.setColour(accent);
        g.strokePath(arc, juce::PathStrokeType(1.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    // Crisp indicator radial notch on ring at current angle
    const float ix0 = cx + (r - 5.5f) * std::sin(curA);
    const float iy0 = cy - (r - 5.5f) * std::cos(curA);
    const float ix1 = cx + (r - 0.5f) * std::sin(curA);
    const float iy1 = cy - (r - 0.5f) * std::cos(curA);
    g.setColour(theme.ink);
    g.drawLine(ix0, iy0, ix1, iy1, 1.5f);

    // Editorial Baskerville serif value readout centered cleanly inside dial
    const juce::String txt = valueFmt ? valueFmt(getValue()) : juce::String(getValue(), 1);
    g.setColour(theme.ink);
    g.setFont(editorialSerif(13.0f, false, false));
    g.drawText(txt, b.toNearestInt().reduced(6, 0), juce::Justification::centred, false);
}

// ============================================================================
// GraphicArtPad (Interactive 1:1 Square Generative Vector Control Pads)
// ============================================================================
GraphicArtPad::GraphicArtPad(const EditorialTheme& themeRef,
                             ArtKind kind,
                             const juce::String& titleText,
                             std::function<juce::String(double)> formatter)
    : theme(themeRef), artKind(kind), labelText(titleText), valueFmt(std::move(formatter)) {
    setSliderStyle(juce::Slider::LinearHorizontal);
    setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
    setScrollWheelEnabled(true);
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}

juce::Rectangle<float> GraphicArtPad::getArtRect() const {
    const float w = static_cast<float>(getWidth());
    const float h = static_cast<float>(getHeight());
    const float topPad = 18.0f;
    const float side = std::min(w, std::max(10.0f, h - topPad));
    return juce::Rectangle<float>((w - side) * 0.5f, topPad, side, side);
}

void GraphicArtPad::applyPointerToValue(const juce::MouseEvent& e) {
    auto art = getArtRect().reduced(6.0f);
    if (art.getWidth() <= 1.0f || art.getHeight() <= 1.0f) return;

    float norm = 0.5f;
    switch (artKind) {
        case ArtKind::FeelWarp:
        case ArtKind::ToneFilter:
        case ArtKind::TapeCurve:
            norm = std::clamp((e.position.x - art.getX()) / art.getWidth(), 0.0f, 1.0f);
            break;
        case ArtKind::ShimmerBloom:
        case ArtKind::GateDots:
        case ArtKind::SpaceSquares:
            norm = std::clamp(1.0f - (e.position.y - art.getY()) / art.getHeight(), 0.0f, 1.0f);
            break;
    }
    setValue(proportionOfLengthToValue(static_cast<double>(norm)), juce::sendNotificationSync);
    repaint();
}

void GraphicArtPad::mouseDown(const juce::MouseEvent& e) {
    if (e.mods.isRightButtonDown()) return;
    applyPointerToValue(e);
}

void GraphicArtPad::mouseDrag(const juce::MouseEvent& e) {
    if (e.mods.isRightButtonDown()) return;
    applyPointerToValue(e);
}

void GraphicArtPad::mouseDoubleClick(const juce::MouseEvent&) {
    if (isDoubleClickReturnEnabled()) {
        setValue(getDoubleClickReturnValue(), juce::sendNotificationSync);
        repaint();
    }
}

void GraphicArtPad::paint(juce::Graphics& g) {
    const float norm = static_cast<float>(std::clamp(valueToProportionOfLength(getValue()), 0.0, 1.0));
    const bool hover = isMouseOverOrDragging();
    auto art = getArtRect();

    // Top micro-header: lowercase sans title left + Baskerville serif value right
    g.setColour(hover ? theme.ink : theme.inkMuted);
    g.setFont(editorialSans(10.0f, hover));
    g.drawText(labelText, 0, 0, getWidth() / 2 + 8, 15, juce::Justification::centredLeft, false);

    const juce::String valStr = valueFmt ? valueFmt(getValue()) : juce::String(static_cast<int>(std::lround(norm * 100.0f))) + "%";
    g.setColour(theme.ink);
    g.setFont(editorialSerif(10.0f, false, false));
    g.drawText(valStr, getWidth() / 2 - 8, 0, getWidth() / 2 + 8, 15, juce::Justification::centredRight, false);

    // Pure paper square frame
    g.setColour(theme.panel);
    g.fillRect(art);

    {
        juce::Graphics::ScopedSaveState ss(g);
        g.reduceClipRegion(art.reduced(1.0f).toNearestInt());

        const float x0 = art.getX() + 6.0f;
        const float y0 = art.getY() + 6.0f;
        const float w  = art.getWidth() - 12.0f;
        const float h  = art.getHeight() - 12.0f;
        const float cx = art.getCentreX();
        const float cy = art.getCentreY();

        if (artKind == ArtKind::FeelWarp) {
            // Flowing parallel cyan-sage topographic wave contours + draggable dot
            const float dotX = x0 + norm * w;
            g.setColour(theme.tealSageWash.withAlpha(theme.dark ? 0.55f : 0.72f));
            g.fillRect(art.getX() + 1.0f, art.getY() + 1.0f, (dotX - art.getX()), art.getHeight() - 2.0f);

            const int lines = 9;
            for (int l = 0; l < lines; ++l) {
                const float ly = y0 + (static_cast<float>(l) / static_cast<float>(lines - 1)) * h;
                juce::Path p;
                const int segs = 32;
                for (int s = 0; s <= segs; ++s) {
                    const float u = static_cast<float>(s) / static_cast<float>(segs);
                    const float px = art.getX() + 2.0f + u * (art.getWidth() - 4.0f);
                    const float dist = (px - dotX) / std::max(12.0f, w * 0.42f);
                    const float env = std::exp(-dist * dist);
                    const float amp = (3.5f + 9.0f * norm) * env;
                    const float py = ly + amp * std::sin(u * 9.5f + static_cast<float>(l) * 0.55f + animPhase * 0.35f);
                    if (s == 0) p.startNewSubPath(px, py);
                    else p.lineTo(px, py);
                }
                const bool midLine = (l == 4);
                g.setColour(theme.tealSage.withAlpha(midLine ? 0.90f : 0.52f));
                g.strokePath(p, juce::PathStrokeType(midLine ? 1.35f : 0.85f));
            }

            // Draggable solid ink dot
            const float dotY = cy;
            g.setColour(theme.ink);
            g.fillEllipse(dotX - 3.2f, dotY - 3.2f, 6.4f, 6.4f);

        } else if (artKind == ArtKind::ToneFilter) {
            // Periwinkle shaded lowpass filter plateau & smooth rolloff curve
            const float cutX = x0 + (0.14f + 0.74f * norm) * w;
            const float passY = art.getY() + art.getHeight() * 0.44f;
            const float baseY = art.getBottom() - 2.0f;

            juce::Path curve;
            const int segs = 40;
            for (int s = 0; s <= segs; ++s) {
                const float u = static_cast<float>(s) / static_cast<float>(segs);
                const float px = art.getX() + 1.0f + u * (art.getWidth() - 2.0f);
                float py = passY;
                const float dx = (px - cutX) / std::max(10.0f, w * 0.24f);
                if (dx < 0.0f) {
                    // Subtle warm resonant lift right approaching cutoff knee
                    const float res = std::exp(-dx * dx * 1.4f) * (3.5f + 3.5f * norm);
                    py = passY - res;
                } else {
                    const float drop = 1.0f - 1.0f / (1.0f + dx * dx * 1.55f);
                    py = passY + drop * (baseY - passY);
                }
                if (s == 0) curve.startNewSubPath(px, py);
                else curve.lineTo(px, py);
            }

            juce::Path fillPath = curve;
            fillPath.lineTo(art.getRight() - 1.0f, baseY);
            fillPath.lineTo(art.getX() + 1.0f, baseY);
            fillPath.closeSubPath();

            g.setColour(theme.periwinkleWash.withAlpha(theme.dark ? 0.65f : 0.88f));
            g.fillPath(fillPath);

            g.setColour(theme.periwinkle);
            g.strokePath(curve, juce::PathStrokeType(1.45f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

            // Fine vertical cutoff hairline + solid ink dot
            g.setColour(theme.periwinkle.withAlpha(0.35f));
            g.drawLine(cutX, passY - 5.0f, cutX, baseY, 0.8f);
            g.setColour(theme.ink);
            g.fillEllipse(cutX - 3.2f, passY - 6.5f, 6.4f, 6.4f);

        } else if (artKind == ArtKind::ShimmerBloom) {
            // Warm sunlit golden-ochre radial watercolor bloom expanding smoothly from center
            const float maxR = art.getWidth() * 0.56f;
            const float rad  = maxR * (0.20f + 0.84f * norm);

            juce::ColourGradient bloom(
                theme.ochre.withAlpha(theme.dark ? (0.42f + 0.36f * norm) : (0.50f + 0.38f * norm)), cx, cy,
                theme.panel.withAlpha(0.0f), cx + rad, cy, true);
            bloom.addColour(0.45, theme.ochreWash.withAlpha(theme.dark ? 0.45f : 0.88f));
            g.setGradientFill(bloom);
            g.fillEllipse(cx - rad, cy - rad, rad * 2.0f, rad * 2.0f);

            // Delicate concentric celestial shimmer rings
            g.setColour(theme.ochre.withAlpha(0.36f + 0.30f * norm));
            g.drawEllipse(cx - rad * 0.55f, cy - rad * 0.55f, rad * 1.10f, rad * 1.10f, 0.75f);
            if (norm > 0.25f) {
                g.setColour(theme.ochre.withAlpha(0.22f + 0.20f * norm));
                g.drawEllipse(cx - rad * 0.82f, cy - rad * 0.82f, rad * 1.64f, rad * 1.64f, 0.7f);
            }

            // Fine radial sun-dust micro-dots
            for (int d = 0; d < 6; ++d) {
                const float a = static_cast<float>(d) * 1.0472f + animPhase * 0.12f;
                const float dr = rad * (0.48f + 0.22f * ((d & 1) ? 1.0f : 0.0f));
                g.setColour(theme.ochre.withAlpha(0.55f * (0.25f + 0.75f * norm)));
                g.fillEllipse(cx + dr * std::cos(a) - 1.2f, cy + dr * std::sin(a) - 1.2f, 2.4f, 2.4f);
            }

            // Delicate astronomical vertical meridian + crisp dot showing shimmer level
            const float dotY = y0 + (1.0f - norm) * h;
            g.setColour(theme.ochre.withAlpha(0.32f));
            g.drawLine(cx, y0 + 2.0f, cx, y0 + h - 2.0f, 0.7f);
            g.setColour(theme.ink);
            g.fillEllipse(cx - 2.8f, dotY - 2.8f, 5.6f, 5.6f);

        } else if (artKind == ArtKind::TapeCurve) {
            // Faint axes + warm terracotta soft-clipping transfer S-curve + draggable dot
            g.setColour(theme.grid);
            g.drawLine(art.getX() + 4.0f, cy, art.getRight() - 4.0f, cy, 0.75f);
            g.drawLine(cx, art.getY() + 4.0f, cx, art.getBottom() - 4.0f, 0.75f);

            const float kDrive = 0.65f + 3.8f * norm;
            const float normScale = 1.0f / std::tanh(kDrive);

            juce::Path sCurve;
            juce::Path shade;
            const int segs = 36;
            for (int s = 0; s <= segs; ++s) {
                const float u = static_cast<float>(s) / static_cast<float>(segs);  // 0..1
                const float vx = (u * 2.0f - 1.0f);  // -1..+1
                const float vy = std::tanh(vx * kDrive) * normScale;
                const float px = x0 + u * w;
                const float py = cy - vy * (h * 0.46f);
                if (s == 0) {
                    sCurve.startNewSubPath(px, py);
                    shade.startNewSubPath(px, py);
                } else {
                    sCurve.lineTo(px, py);
                    shade.lineTo(px, py);
                }
            }
            shade.lineTo(x0, y0 + h);
            shade.closeSubPath();

            g.setColour(theme.terracottaWash.withAlpha(theme.dark ? 0.35f : 0.60f));
            g.fillPath(shade);

            g.setColour(theme.terracotta);
            g.strokePath(sCurve, juce::PathStrokeType(1.55f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

            // Dot rides cleanly along transfer curve
            const float du = 0.12f + 0.76f * norm;
            const float dvx = du * 2.0f - 1.0f;
            const float dvy = std::tanh(dvx * kDrive) * normScale;
            const float dotX = x0 + du * w;
            const float dotY = cy - dvy * (h * 0.46f);
            g.setColour(theme.ink);
            g.fillEllipse(dotX - 3.2f, dotY - 3.2f, 6.4f, 6.4f);

        } else if (artKind == ArtKind::GateDots) {
            // Minimalist rhythmic dot-field showing signal floor vs horizontal gate hairline
            const float gateY = y0 + (1.0f - norm) * h;

            // Subtle shaded floor below noise gate
            g.setColour(theme.recessed.withAlpha(0.75f));
            g.fillRect(art.getX() + 1.0f, gateY, art.getWidth() - 2.0f, art.getBottom() - gateY - 1.0f);

            const int cols = 7;
            const int rows = 6;
            for (int r = 0; r < rows; ++r) {
                const float rowNorm = 1.0f - static_cast<float>(r) / static_cast<float>(rows - 1);
                const float py = y0 + 4.0f + (static_cast<float>(r) / static_cast<float>(rows - 1)) * (h - 8.0f);
                const bool aboveGate = (py < gateY);
                const bool signalLit = (liveLevel >= rowNorm * 0.85f && liveLevel > 0.04f);

                for (int c = 0; c < cols; ++c) {
                    const float px = x0 + 4.0f + (static_cast<float>(c) / static_cast<float>(cols - 1)) * (w - 8.0f);
                    const float ripple = 0.65f + 0.35f * std::sin(animPhase * 1.4f + static_cast<float>(c) * 0.75f);
                    const float rad = (aboveGate && signalLit) ? (2.2f + 1.0f * ripple) : (aboveGate ? 1.7f : 1.15f);
                    g.setColour((aboveGate && signalLit) ? theme.sage
                                                         : (aboveGate ? theme.inkMuted.withAlpha(0.55f) : theme.grid));
                    g.fillEllipse(px - rad, py - rad, rad * 2.0f, rad * 2.0f);
                }
            }

            // Crisp horizontal gate threshold line + draggable dot
            g.setColour(theme.terracotta);
            g.drawLine(art.getX() + 3.0f, gateY, art.getRight() - 3.0f, gateY, 1.25f);
            g.setColour(theme.ink);
            g.fillEllipse(cx - 3.0f, gateY - 3.0f, 6.0f, 6.0f);

        } else if (artKind == ArtKind::SpaceSquares) {
            // Hypnotic 9-layer concentric receding iris perspective squares (signature reverb art!)
            const float baseSide = std::min(w, h) * 0.96f;
            const int layers = 9;
            for (int i = 0; i < layers; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(layers - 1);  // 0 outer -> 1 inner
                const float shrink = 1.0f - t * (0.48f + 0.38f * norm);
                const float side = baseSide * shrink;
                const float rot = t * (0.12f + 0.85f * norm) + 0.03f * std::sin(animPhase * 0.25f) * t;

                juce::Path sq;
                sq.addRectangle(-side * 0.5f, -side * 0.5f, side, side);
                sq.applyTransform(juce::AffineTransform::rotation(rot).translated(cx, cy));

                if (i == layers - 1) {
                    g.setColour(theme.irisWash.withAlpha(theme.dark ? 0.65f : 0.85f));
                    g.fillPath(sq);
                }
                g.setColour(theme.iris.withAlpha(0.28f + 0.62f * t));
                g.strokePath(sq, juce::PathStrokeType(0.9f));
            }

            // Minimal center perspective dot
            g.setColour(theme.ink);
            g.fillEllipse(cx - 2.6f, cy - 2.6f, 5.2f, 5.2f);
        }
    }

    // Crisp 1px architectural hairline frame
    g.setColour(hover ? theme.ink : theme.hairline);
    g.drawRect(art.reduced(0.5f), 1.0f);
}

// ============================================================================
// PresetBarComponent ([ <-   still water   -> ])
// ============================================================================
PresetBarComponent::PresetBarComponent(const EditorialTheme& themeRef,
                                       std::function<void(int)> onSelectPreset)
    : theme(themeRef), onSelect(std::move(onSelectPreset)) {
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}

void PresetBarComponent::setPresetIndex(int idx) {
    currentIdx = std::clamp(idx, 0, 4);
    repaint();
}

void PresetBarComponent::paint(juce::Graphics& g) {
    auto b = getLocalBounds().toFloat().reduced(0.5f);
    const float arrowW = 30.0f;

    g.setColour(theme.panel);
    g.fillRect(b);

    // Subtle hover wash on active segment
    if (hoverZone == 1) {
        g.setColour(theme.recessed);
        g.fillRect(b.getX(), b.getY(), arrowW, b.getHeight());
    } else if (hoverZone == 3) {
        g.setColour(theme.recessed);
        g.fillRect(b.getRight() - arrowW, b.getY(), arrowW, b.getHeight());
    } else if (hoverZone == 2) {
        g.setColour(theme.recessed.withAlpha(0.55f));
        g.fillRect(b.getX() + arrowW, b.getY(), b.getWidth() - 2.0f * arrowW, b.getHeight());
    }

    // Crisp 1px outer hairline border
    g.setColour(theme.hairline);
    g.drawRect(b, 1.0f);

    // Vector left arrow (<-)
    const float cy = b.getCentreY();
    auto drawArrow = [&](float cx, bool left) {
        const float dir = left ? -1.0f : 1.0f;
        juce::Path p;
        p.startNewSubPath(cx - dir * 5.0f, cy);
        p.lineTo(cx + dir * 5.0f, cy);
        p.startNewSubPath(cx + dir * 1.5f, cy - 3.2f);
        p.lineTo(cx + dir * 5.0f, cy);
        p.lineTo(cx + dir * 1.5f, cy + 3.2f);
        g.setColour((left ? hoverZone == 1 : hoverZone == 3) ? theme.ink : theme.inkMuted);
        g.strokePath(p, juce::PathStrokeType(1.05f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
    };
    drawArrow(b.getX() + arrowW * 0.5f, true);
    drawArrow(b.getRight() - arrowW * 0.5f, false);

    // Editorial Baskerville serif preset name centered cleanly
    g.setColour(theme.ink);
    g.setFont(editorialSerif(13.5f, false, false));
    g.drawText(kPresetNames[currentIdx],
               static_cast<int>(b.getX() + arrowW), static_cast<int>(b.getY()),
               static_cast<int>(b.getWidth() - 2.0f * arrowW), static_cast<int>(b.getHeight()),
               juce::Justification::centred, true);
}

void PresetBarComponent::mouseMove(const juce::MouseEvent& e) {
    const float x = e.position.x;
    const int z = (x < 30.0f) ? 1 : ((x > static_cast<float>(getWidth()) - 30.0f) ? 3 : 2);
    if (z != hoverZone) { hoverZone = z; repaint(); }
}

void PresetBarComponent::mouseExit(const juce::MouseEvent&) {
    if (hoverZone != 0) { hoverZone = 0; repaint(); }
}

void PresetBarComponent::mouseUp(const juce::MouseEvent& e) {
    if (!getLocalBounds().contains(e.getPosition())) return;
    const float x = e.position.x;
    if (x < 30.0f) {
        const int next = (currentIdx + 4) % 5;
        currentIdx = next;
        if (onSelect) onSelect(next);
        repaint();
    } else if (x > static_cast<float>(getWidth()) - 30.0f) {
        const int next = (currentIdx + 1) % 5;
        currentIdx = next;
        if (onSelect) onSelect(next);
        repaint();
    } else {
        juce::PopupMenu menu;
        for (int i = 0; i < 5; ++i) {
            menu.addItem(i + 1, kPresetNames[i], true, i == currentIdx);
        }
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(this),
                           [this](int chosen) {
                               if (chosen >= 1 && chosen <= 5) {
                                   currentIdx = chosen - 1;
                                   if (onSelect) onSelect(currentIdx);
                                   repaint();
                               }
                           });
    }
}

// ============================================================================
// VectorIconButton (Rec Dot, Save .mid Tray Arrow, Theme Half-Moon)
// ============================================================================
VectorIconButton::VectorIconButton(const EditorialTheme& themeRef, Kind k, const juce::String& name)
    : juce::Button(name), theme(themeRef), iconKind(k) {
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}

void VectorIconButton::setActiveState(bool active, int badgeNumber) {
    if (active != activeFlag || badgeNumber != badgeCount) {
        activeFlag = active;
        badgeCount = badgeNumber;
        repaint();
    }
}

void VectorIconButton::paintButton(juce::Graphics& g, bool isHighlighted, bool isDown) {
    auto b = getLocalBounds().toFloat().reduced(0.5f);
    const float cx = b.getCentreX();
    const float cy = b.getCentreY();

    if (iconKind == Kind::ThemeHalfMoon) {
        // Borderless crisp vector half-moon (Paper Light <-> Ink Dark)
        const float r = 6.2f;
        g.setColour(isHighlighted ? theme.ink : theme.inkMuted);
        g.drawEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f, 1.15f);

        juce::Path half;
        half.addCentredArc(cx, cy, r, r, 0.0f, 0.0f, juce::MathConstants<float>::pi, true);
        half.closeSubPath();
        g.fillPath(half);
        return;
    }

    // Crisp 1px hairline square icon box (tucked right beside Preset Bar!)
    g.setColour(isDown ? theme.grid : (isHighlighted ? theme.recessed : theme.panel));
    g.fillRect(b);
    g.setColour((iconKind == Kind::RecDot && activeFlag) ? theme.terracotta : theme.hairline);
    g.drawRect(b, 1.0f);

    if (iconKind == Kind::RecDot) {
        if (activeFlag) {
            g.setColour(theme.terracotta);
            g.fillEllipse(cx - 4.2f, cy - 4.2f, 8.4f, 8.4f);
        } else {
            g.setColour(theme.terracotta.withAlpha(isHighlighted ? 1.0f : 0.78f));
            g.drawEllipse(cx - 4.0f, cy - 4.0f, 8.0f, 8.0f, 1.3f);
            g.fillEllipse(cx - 1.8f, cy - 1.8f, 3.6f, 3.6f);
        }
    } else if (iconKind == Kind::SaveMidi) {
        // Minimal downward arrow into horizontal tray
        juce::Path p;
        p.startNewSubPath(cx, cy - 5.0f);
        p.lineTo(cx, cy + 2.2f);
        p.startNewSubPath(cx - 3.2f, cy - 0.8f);
        p.lineTo(cx, cy + 2.5f);
        p.lineTo(cx + 3.2f, cy - 0.8f);
        p.startNewSubPath(cx - 5.0f, cy + 4.8f);
        p.lineTo(cx + 5.0f, cy + 4.8f);
        g.setColour(activeFlag ? theme.sage : theme.inkMuted);
        g.strokePath(p, juce::PathStrokeType(1.25f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
    }
}

// ============================================================================
// FretMIDIEditor (Museum-Grade Editorial Gallery Instrument UI)
// ============================================================================
FretMIDIEditor::FretMIDIEditor(FretMIDIProcessor& p)
    : AudioProcessorEditor(&p),
      proc(p),
      apvts(p.getAPVTS()),
      theme(EditorialTheme::make(false)),
      presetBar(theme, [this](int idx) {
          activePresetIdx = idx;
          proc.applyPreset(idx);
      }),
      recButton(theme, VectorIconButton::Kind::RecDot, "rec"),
      saveMidiButton(theme, VectorIconButton::Kind::SaveMidi, "save"),
      themeButton(theme, VectorIconButton::Kind::ThemeHalfMoon, "theme"),
      inputDial(theme, &EditorialTheme::sage, [](double v) {
          return juce::String::formatted("%+.1f dB", v);
      }),
      mixDial(theme, &EditorialTheme::sage, [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      harmDial(theme, &EditorialTheme::iris, [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      feelPad(theme, GraphicArtPad::ArtKind::FeelWarp, "feel", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      tonePad(theme, GraphicArtPad::ArtKind::ToneFilter, "tone", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      shimmerPad(theme, GraphicArtPad::ArtKind::ShimmerBloom, "shimmer", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      tapePad(theme, GraphicArtPad::ArtKind::TapeCurve, "tape", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      gatePad(theme, GraphicArtPad::ArtKind::GateDots, "gate", [](double v) {
          return juce::String::formatted("%.0f dB", v);
      }),
      spacePad(theme, GraphicArtPad::ArtKind::SpaceSquares, "space", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }) {
    setLookAndFeel(&lnf);
    setResizable(false, false);
    activePresetIdx = std::clamp(proc.getCurrentProgram(), 0, 4);
    presetBar.setPresetIndex(activePresetIdx);

    auto markTextLink = [](juce::TextButton& b, double fontPt = 10.5, bool leftAlign = false, bool rightAlign = false) {
        b.getProperties().set("style", "textLink");
        b.getProperties().set("fontPt", fontPt);
        b.getProperties().set("leftAlign", leftAlign);
        b.getProperties().set("rightAlign", rightAlign);
        b.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    };

    // Header controls (ONLY 3 calm groups: Wordmark, Preset Bar + Rec/Save icon, Theme + Settings)
    presetBar.setTooltip("Cycle or choose one of 5 curated guitar-synth soundscapes.");
    addAndMakeVisible(presetBar);

    recButton.setTooltip("Record live MIDI take (includes active harmonizer voices).");
    recButton.onClick = [this]() {
        if (proc.isMidiRecording()) {
            proc.stopMidiRecording();
            cachedMidiRecording = false;
            cachedRecNoteCount = proc.getRecordedNoteCount();
            if (cachedRecNoteCount > 0) {
                calSummaryToast = "take ready (" + juce::String(cachedRecNoteCount) + " notes)";
                calToastTicksRemaining = 240;
            }
        } else {
            proc.startMidiRecording();
            cachedMidiRecording = true;
            cachedRecNoteCount = 0;
        }
        updateHeaderAndDrawerStyles();
        repaint();
    };
    addAndMakeVisible(recButton);

    saveMidiButton.setTooltip("Save recorded MIDI take to Desktop as a Standard .mid file.");
    saveMidiButton.onClick = [this]() {
        const auto now = juce::Time::getCurrentTime();
        const juce::String fname = "FretMIDI_Take_" + now.formatted("%H%M%S") + ".mid";
        const auto outFile = juce::File::getSpecialLocation(juce::File::userDesktopDirectory).getChildFile(fname);
        if (proc.exportRecordedMidiToFile(outFile)) {
            cachedMidiRecording = false;
            calSummaryToast = "saved .mid to desktop";
            calToastTicksRemaining = 240;
        }
        updateHeaderAndDrawerStyles();
        repaint();
    };
    addChildComponent(saveMidiButton);

    themeButton.setTooltip("Switch between Paper Light and Ink Dark theme.");
    themeButton.onClick = [this]() {
        darkMode = !darkMode;
        applyTheme();
    };
    addAndMakeVisible(themeButton);

    markTextLink(settingsButton, 11.0, false, true);
    settingsButton.setTooltip("Open studio settings: speaker-safe anti-feedback, octave, velocity, scale lock, MPE, and hex string matrix.");
    settingsButton.onClick = [this]() {
        showSettings = !showSettings;
        updateWindowGeometry();
    };
    addAndMakeVisible(settingsButton);

    // Hero Circular Hairline Rotary Dials
    inputDial.setDoubleClickReturnValue(true, 0.0);
    inputDial.setTooltip("Input gain (dB): aim for the sage sweet spot on the vertical meter. Double-click resets to 0.0 dB.");
    addAndMakeVisible(inputDial);

    mixDial.setDoubleClickReturnValue(true, 1.0);
    mixDial.setTooltip("Synth mix: master output level of stacked voices. Double-click resets to 100%.");
    addAndMakeVisible(mixDial);

    harmDial.setDoubleClickReturnValue(true, 0.76);
    harmDial.setTooltip("Harmonizer mix: relative velocity and level of harmony voices.");
    addAndMakeVisible(harmDial);

    // Whisper-quiet Hero micro-links
    markTextLink(tunerButton, 10.0);
    tunerButton.getProperties().set("sageAccent", true);
    tunerButton.setTooltip("Mute chromatic tuner: silences MIDI notes while tuning.");
    tunerButton.onClick = [this]() {
        const bool next = !proc.isTunerMode();
        if (next && proc.isLearnGuitarActive()) {
            proc.cancelLearnGuitar();
            cachedLearnActive = false;
        }
        proc.setTunerMode(next);
        cachedTunerMode = next;
        updateHeaderAndDrawerStyles();
        repaint();
    };
    addAndMakeVisible(tunerButton);

    markTextLink(learnLinkButton, 9.5);
    learnLinkButton.getProperties().set("sageAccent", true);
    learnLinkButton.setTooltip("5-second Learn My Guitar: pluck open strings E2..E4 to calibrate your pickups.");
    learnLinkButton.onClick = [this]() {
        if (proc.isLearnGuitarActive()) {
            proc.cancelLearnGuitar();
            cachedLearnActive = false;
        } else {
            if (proc.isTunerMode()) {
                proc.setTunerMode(false);
                cachedTunerMode = false;
            }
            proc.startLearnGuitar();
            cachedLearnActive = true;
        }
        updateHeaderAndDrawerStyles();
        repaint();
    };
    addAndMakeVisible(learnLinkButton);

    markTextLink(keysToggleButton, 9.5, true, false);
    keysToggleButton.setTooltip("Show or hide the 4-octave piano keyboard (E2-E6).");
    keysToggleButton.onClick = [this]() {
        showPiano = !showPiano;
        updateWindowGeometry();
    };
    addAndMakeVisible(keysToggleButton);

    markTextLink(fretToggleButton, 9.5, true, false);
    fretToggleButton.setTooltip("Show or hide the 6-string fretboard visualizer.");
    fretToggleButton.onClick = [this]() {
        showFretboard = !showFretboard;
        updateWindowGeometry();
    };
    addAndMakeVisible(fretToggleButton);

    markTextLink(monitorSynthButton, 10.0);
    monitorSynthButton.setTooltip("Synth only: hear pure built-in synth voices without dry guitar.");
    monitorSynthButton.onClick = [this]() {
        if (auto* pDry = apvts.getParameter("dryThru")) {
            pDry->setValueNotifyingHost(0.0f);
        }
        cachedDryThru = false;
        updateMonitoringStyles();
    };
    addAndMakeVisible(monitorSynthButton);

    markTextLink(monitorBlendButton, 10.0);
    monitorBlendButton.setTooltip("Blend: mix dry guitar together with synth voices (disabled when speaker-safe is on).");
    monitorBlendButton.onClick = [this]() {
        if (cachedSpeakerSafe) return;
        if (auto* pDry = apvts.getParameter("dryThru")) {
            pDry->setValueNotifyingHost(1.0f);
        }
        cachedDryThru = true;
        updateMonitoringStyles();
    };
    addAndMakeVisible(monitorBlendButton);

    markTextLink(holdButton, 9.5);
    holdButton.getProperties().set("irisAccent", true);
    holdButton.setTooltip("Chord freeze / sustain hold (CC64). Playing a new chord swaps the frozen voicing.");
    holdButton.onClick = [this]() {
        if (auto* param = apvts.getParameter("sustainHold")) {
            const bool cur = param->getValue() > 0.5f;
            param->setValueNotifyingHost(cur ? 0.0f : 1.0f);
        }
        updateMonitoringStyles();
    };
    addAndMakeVisible(holdButton);

    markTextLink(detectedKeyButton, 9.5, false, true);
    detectedKeyButton.getProperties().set("serifLink", true);
    detectedKeyButton.setTooltip("Auto-detected musical key. Click to snap Harmonizer key and scale.");
    detectedKeyButton.onClick = [this]() {
        if (!hasDetectedKey) return;
        if (auto* pKey = apvts.getParameter("harmKey")) {
            pKey->setValueNotifyingHost(pKey->convertTo0to1(static_cast<float>(detectedKeyRoot)));
        }
        if (auto* pScale = apvts.getParameter("harmScale")) {
            pScale->setValueNotifyingHost(pScale->convertTo0to1(detectedKeyMinor ? 1.0f : 0.0f));
        }
        calSummaryToast = "key synced: " + juce::String(kKeyNames[detectedKeyRoot]) + (detectedKeyMinor ? " min" : " maj");
        calToastTicksRemaining = 220;
        repaint();
    };
    addChildComponent(detectedKeyButton);

    // Learn Guitar inline wizard actions
    markTextLink(learnSkipButton, 9.5);
    learnSkipButton.setTooltip("Skip this string.");
    learnSkipButton.onClick = [this]() { proc.skipLearnGuitarString(); };
    addChildComponent(learnSkipButton);

    markTextLink(learnResetButton, 9.5);
    learnResetButton.setTooltip("Reset saved guitar fingerprint to universal default.");
    learnResetButton.onClick = [this]() {
        proc.resetGuitarProfile();
        proc.cancelLearnGuitar();
        cachedGuitarCalibrated = false;
        cachedLearnActive = false;
        calSummaryToast = "guitar profile reset";
        calToastTicksRemaining = 220;
        updateHeaderAndDrawerStyles();
        repaint();
    };
    addChildComponent(learnResetButton);

    // Lower Left: 5 Inline Stackable Voice Toggles
    for (int i = 0; i < 5; ++i) {
        auto& vb = voiceToggles[static_cast<size_t>(i)];
        vb.setButtonText(kVoiceLabels[i]);
        vb.setClickingTogglesState(true);
        vb.setTooltip(juce::String(kVoiceTips[i]) + " Click any combination to stack.");
        vb.getProperties().set("style", "voiceLink");
        vb.getProperties().set("accentIdx", i);
        vb.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        addAndMakeVisible(vb);
    }

    // Lower Left: Compact Harmonizer Bar
    auto fillCombo = [](juce::ComboBox& cb, const juce::StringArray& items) {
        for (int i = 0; i < items.size(); ++i) cb.addItem(items[i], i + 1);
    };
    fillCombo(harmModeBox, {"Off", "3rd", "5th", "Oct Halo", "Power 5th", "Triad", "Open Fifths", "Velvet 9th", "Custom"});
    fillCombo(harmKeyBox, {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"});
    fillCombo(harmScaleBox, {"Major", "Minor", "Lydian", "Dorian", "Mixolydian", "Pent Maj", "Pent Min"});
    harmModeBox.setTooltip("Choose a harmonizer voicing preset or click intervals below to build custom chords.");
    harmKeyBox.setTooltip("Musical key root for in-key harmonizer intervals.");
    harmScaleBox.setTooltip("Scale mode for diatonic harmonizer intervals.");
    addAndMakeVisible(harmModeBox);
    addAndMakeVisible(harmKeyBox);
    addAndMakeVisible(harmScaleBox);

    markTextLink(harmSnapButton, 9.5, false, true);
    harmSnapButton.getProperties().set("irisAccent", true);
    harmSnapButton.setTooltip("Snap intervals diatonically into Key and Scale (off = fixed chromatic intervals).");
    harmSnapButton.onClick = [this]() {
        if (auto* pSnap = apvts.getParameter("harmSnap")) {
            const bool next = !(pSnap->getValue() > 0.5f);
            pSnap->setValueNotifyingHost(next ? 1.0f : 0.0f);
            cachedHarmSnap = next;
            updateVoiceAndHarmStyles();
        }
    };
    addAndMakeVisible(harmSnapButton);

    for (int i = 0; i < 8; ++i) {
        auto& cell = harmIntervalCells[static_cast<size_t>(i)];
        cell.setButtonText(kHarmIntervalLabels[i]);
        cell.setTooltip(kHarmIntervalTips[i]);
        cell.getProperties().set("style", "gridCell");
        cell.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        cell.onClick = [this, i]() {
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
            updateVoiceAndHarmStyles();
        };
        addAndMakeVisible(cell);
    }

    // Lower Right: 2x3 Square Generative Graphic-Art Pads
    feelPad.setDoubleClickReturnValue(true, 0.50);
    feelPad.setTooltip("Feel (Sensitivity): drag left for stricter tracking, right for softer fingerstyle and hammer-ons.");
    tonePad.setDoubleClickReturnValue(true, 0.72);
    tonePad.setTooltip("Tone (Filter): drag horizontally to sweep the 2-pole master synth lowpass filter.");
    shimmerPad.setDoubleClickReturnValue(true, 0.45);
    shimmerPad.setTooltip("Shimmer (Bloom): drag vertically to expand the octave-up crystalline feedback halo.");
    tapePad.setDoubleClickReturnValue(true, 0.30);
    tapePad.setTooltip("Tape (Drive): drag horizontally to shape warm asymmetric tube-tape saturation and drift.");
    gatePad.setDoubleClickReturnValue(true, -58.5);
    gatePad.setTooltip("Gate (Noise Floor): drag vertically to set the pickup hum rejection threshold in dB.");
    spacePad.setDoubleClickReturnValue(true, 0.58);
    spacePad.setTooltip("Space (Reverb): drag vertically to deepen the stereo shimmer reverb chamber.");

    addAndMakeVisible(feelPad);
    addAndMakeVisible(tonePad);
    addAndMakeVisible(shimmerPad);
    addAndMakeVisible(tapePad);
    addAndMakeVisible(gatePad);
    addAndMakeVisible(spacePad);

    // Architectural Settings Drawer Controls (tucked cleanly out of sight until `settings` clicked)
    for (int i = 0; i < 3; ++i) {
        auto& b = profileCells[static_cast<size_t>(i)];
        b.setButtonText(kProfileLabels[i]);
        b.getProperties().set("style", "gridCell");
        b.onClick = [this, i]() {
            if (auto* param = apvts.getParameter("inputProfile")) {
                param->setValueNotifyingHost(param->convertTo0to1(static_cast<float>(i)));
            }
            cachedProfileIdx = i;
            updateSettingsControlStyles();
        };
        addChildComponent(b);
    }

    speakerSafeButton.getProperties().set("style", "hairlineBtn");
    speakerSafeButton.getProperties().set("sageAccent", true);
    speakerSafeButton.setTooltip("Speaker-Safe Anti-Feedback: cancels speaker synth bleed from acoustic mics and mutes dry thru.");
    speakerSafeButton.onClick = [this]() {
        if (auto* pSafe = apvts.getParameter("speakerSafe")) {
            const bool next = !(pSafe->getValue() > 0.5f);
            pSafe->setValueNotifyingHost(next ? 1.0f : 0.0f);
            if (next) {
                if (auto* pDry = apvts.getParameter("dryThru")) pDry->setValueNotifyingHost(0.0f);
            }
            cachedSpeakerSafe = next;
            updateSettingsControlStyles();
            updateMonitoringStyles();
            repaint();
        }
    };
    addChildComponent(speakerSafeButton);

    liveModeButton.getProperties().set("style", "gridCell");
    liveModeButton.setTooltip("Live (<5 ms): instant zero-lookahead response for live playing.");
    liveModeButton.onClick = [this]() {
        proc.setStudioMode(false);
        cachedStudioMode = false;
        updateSettingsControlStyles();
        repaint();
    };
    addChildComponent(liveModeButton);

    studioModeButton.getProperties().set("style", "gridCell");
    studioModeButton.setTooltip("Studio (+12 ms): DAW-compensated lookahead for maximum chord and recording precision.");
    studioModeButton.onClick = [this]() {
        proc.setStudioMode(true);
        cachedStudioMode = true;
        updateSettingsControlStyles();
        repaint();
    };
    addChildComponent(studioModeButton);

    autoLevelsButton.getProperties().set("style", "hairlineBtn");
    autoLevelsButton.setTooltip("1-click Auto-Calibrate: measures pickup hum floor and playing level to set Gate and Gain.");
    autoLevelsButton.onClick = [this]() {
        auto ph = cachedCal.phase;
        if (ph == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
            ph == fretmidi::AutoCalibrator::Phase::PlayPrompt) {
            proc.cancelAutoCalibrate();
        } else {
            calSummaryToast.clear();
            calToastTicksRemaining = 0;
            proc.startAutoCalibrate();
        }
        updateSettingsControlStyles();
    };
    addChildComponent(autoLevelsButton);

    settingsLearnButton.getProperties().set("style", "hairlineBtn");
    settingsLearnButton.getProperties().set("sageAccent", true);
    settingsLearnButton.setTooltip("Start 5-second 6-string guitar pickup calibration wizard.");
    settingsLearnButton.onClick = [this]() { learnLinkButton.triggerClick(); };
    addChildComponent(settingsLearnButton);

    panicButton.getProperties().set("style", "hairlineBtn");
    panicButton.getProperties().set("warnAccent", true);
    panicButton.setTooltip("Immediately silence all ringing, harmonized, or held MIDI notes.");
    panicButton.onClick = [this]() {
        if (auto* hp = apvts.getParameter("sustainHold")) hp->setValueNotifyingHost(0.0f);
        proc.triggerPanic();
    };
    addChildComponent(panicButton);

    audioSetupButton.getProperties().set("style", "hairlineBtn");
    audioSetupButton.setTooltip("Open Standalone CoreAudio / MIDI device settings.");
    audioSetupButton.onClick = []() { fretmidi::standalone::openAudioSettings(); };
    addChildComponent(audioSetupButton);

    for (int i = 0; i < 5; ++i) {
        auto& b = octaveCells[static_cast<size_t>(i)];
        b.setButtonText(kOctaveLabels[i]);
        b.getProperties().set("style", "gridCell");
        b.onClick = [this, i]() {
            if (auto* param = apvts.getParameter("octaveShift")) {
                param->setValueNotifyingHost(param->convertTo0to1(static_cast<float>(i)));
            }
            cachedOctaveIdx = i;
            updateSettingsControlStyles();
        };
        addChildComponent(b);
    }

    for (int i = 0; i < 4; ++i) {
        auto& b = velocityCells[static_cast<size_t>(i)];
        b.setButtonText(kVelocityLabels[i]);
        b.getProperties().set("style", "gridCell");
        b.onClick = [this, i]() {
            if (auto* param = apvts.getParameter("velocityMode")) {
                param->setValueNotifyingHost(param->convertTo0to1(static_cast<float>(i)));
            }
            cachedVelocityIdx = i;
            updateSettingsControlStyles();
        };
        addChildComponent(b);
    }

    bassOctButton.getProperties().set("style", "hairlineBtn");
    bassOctButton.setTooltip("Sub-bass doubler (MPE Ch 8): doubles only the lowest sounding note one octave below.");
    bassOctButton.onClick = [this]() {
        if (auto* param = apvts.getParameter("bassOctave")) {
            const bool cur = param->getValue() > 0.5f;
            param->setValueNotifyingHost(cur ? 0.0f : 1.0f);
            cachedBassOctEnabled = !cur;
        }
        updateSettingsControlStyles();
    };
    addChildComponent(bassOctButton);

    auto addSettingsCombo = [this, &fillCombo](juce::ComboBox& cb, const juce::StringArray& items) {
        fillCombo(cb, items);
        addChildComponent(cb);
    };
    addSettingsCombo(modeBox, {"Poly (6 Strings)", "Mono (Lead)"});
    addSettingsCombo(tuningBox, {"Standard (E2)", "Drop D (D2)", "Eb (Eb2)", "Drop C (C2)"});
    addSettingsCombo(splitZoneBox, {"Full Neck", "Bass <= D3", "Upper >= G3"});
    addSettingsCombo(bendModeBox, {"Off (Quantized)", "Standard MIDI", "MPE (Ableton)"});
    addSettingsCombo(bendRangeBox, {"+/- 2 st", "+/- 12 st", "+/- 48 st (MPE)"});
    addSettingsCombo(deadzoneBox, {"Off (Raw)", "Tight (12 ct)", "Smart (18 ct)", "Firm (25 ct)"});
    addSettingsCombo(scaleTypeBox, {"Off (Chromatic)", "Major", "Minor", "Pent Maj", "Pent Min", "Blues", "Dorian", "Mixolydian"});
    addSettingsCombo(scaleRootBox, {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"});
    addSettingsCombo(pressureModeBox, {"Off", "Dynamics", "Bow Swell"});

    juce::StringArray chItems;
    for (int ch = 1; ch <= 16; ++ch) chItems.add("Ch " + juce::String(ch));
    addSettingsCombo(midiChannelBox, chItems);

    addChildComponent(timbreButton);
    addChildComponent(hexMpeButton);
    addChildComponent(virtualMpeButton);

    for (int s = 0; s < 6; ++s) {
        auto& btn = stringModeCells[static_cast<size_t>(s)];
        btn.getProperties().set("style", "gridCell");
        btn.setTooltip("Cycle string mode: Normal (0) -> Sub (-1) -> High (+1) -> Mute.");
        btn.onClick = [this, s]() {
            const juce::String pid = "strMode" + juce::String(s);
            if (auto* param = apvts.getParameter(pid)) {
                const int cur = std::clamp(static_cast<int>(*apvts.getRawParameterValue(pid)), 0, 3);
                const int next = (cur + 1) % 4;
                param->setValueNotifyingHost(param->convertTo0to1(static_cast<float>(next)));
                cachedStrModes[static_cast<size_t>(s)] = next;
                updateStringMatrixStyles();
                repaint();
            }
        };
        addChildComponent(btn);
    }

    bassPadSplitButton.getProperties().set("style", "hairlineBtn");
    bassPadSplitButton.setTooltip("Toggle Low E/A strings to -1 Oct Sub-Bass + D/G/B/E to Normal.");
    bassPadSplitButton.onClick = [this]() {
        const bool isSplit = (cachedStrModes[0] == 1 && cachedStrModes[1] == 1 &&
                              cachedStrModes[2] == 0 && cachedStrModes[3] == 0 &&
                              cachedStrModes[4] == 0 && cachedStrModes[5] == 0);
        for (int s = 0; s < 6; ++s) {
            const int target = isSplit ? 0 : ((s <= 1) ? 1 : 0);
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

    // APVTS Attachments (100% compatible with existing DAW parameter IDs)
    gainAtt    = std::make_unique<SliderAtt>(apvts, "inputGainDb", inputDial);
    mixAtt     = std::make_unique<SliderAtt>(apvts, "synthMix", mixDial);
    harmMixAtt = std::make_unique<SliderAtt>(apvts, "harmMix", harmDial);

    feelAtt    = std::make_unique<SliderAtt>(apvts, "sensitivity", feelPad);
    toneAtt    = std::make_unique<SliderAtt>(apvts, "synthTone", tonePad);
    shimmerAtt = std::make_unique<SliderAtt>(apvts, "synthShimmer", shimmerPad);
    tapeAtt    = std::make_unique<SliderAtt>(apvts, "synthDrive", tapePad);
    gateAtt    = std::make_unique<SliderAtt>(apvts, "noiseGateDb", gatePad);
    spaceAtt   = std::make_unique<SliderAtt>(apvts, "synthSpace", spacePad);

    for (int i = 0; i < 5; ++i) {
        voiceLayerAtt[static_cast<size_t>(i)] =
            std::make_unique<ButtonAtt>(apvts, kSynthParamIds[i], voiceToggles[static_cast<size_t>(i)]);
    }

    harmModeAtt     = std::make_unique<ComboAtt>(apvts, "harmMode", harmModeBox);
    harmKeyAtt      = std::make_unique<ComboAtt>(apvts, "harmKey", harmKeyBox);
    harmScaleAtt    = std::make_unique<ComboAtt>(apvts, "harmScale", harmScaleBox);

    modeAtt         = std::make_unique<ComboAtt>(apvts, "trackingMode", modeBox);
    tuningAtt       = std::make_unique<ComboAtt>(apvts, "tuningRange", tuningBox);
    splitZoneAtt    = std::make_unique<ComboAtt>(apvts, "splitZone", splitZoneBox);
    bendModeAtt     = std::make_unique<ComboAtt>(apvts, "bendMode", bendModeBox);
    bendRangeAtt    = std::make_unique<ComboAtt>(apvts, "bendRange", bendRangeBox);
    deadzoneAtt     = std::make_unique<ComboAtt>(apvts, "bendDeadzone", deadzoneBox);
    scaleTypeAtt    = std::make_unique<ComboAtt>(apvts, "scaleType", scaleTypeBox);
    scaleRootAtt    = std::make_unique<ComboAtt>(apvts, "scaleRoot", scaleRootBox);
    pressureModeAtt = std::make_unique<ComboAtt>(apvts, "emitPressure", pressureModeBox);
    midiChannelAtt  = std::make_unique<ComboAtt>(apvts, "midiChannel", midiChannelBox);

    timbreAtt     = std::make_unique<ButtonAtt>(apvts, "emitTimbre", timbreButton);
    hexMpeAtt     = std::make_unique<ButtonAtt>(apvts, "hexStringMpe", hexMpeButton);
    virtualMpeAtt = std::make_unique<ButtonAtt>(apvts, "virtualMpeOut", virtualMpeButton);

    // Sync initial cached UI state
    cachedOctaveIdx        = std::clamp(static_cast<int>(*apvts.getRawParameterValue("octaveShift")), 0, 4);
    cachedVelocityIdx      = std::clamp(static_cast<int>(*apvts.getRawParameterValue("velocityMode")), 0, 3);
    cachedProfileIdx       = std::clamp(static_cast<int>(*apvts.getRawParameterValue("inputProfile")), 0, 2);
    cachedBassOctEnabled   = (*apvts.getRawParameterValue("bassOctave") > 0.5f);
    cachedSpeakerSafe      = (*apvts.getRawParameterValue("speakerSafe") > 0.5f);
    cachedDryThru          = (*apvts.getRawParameterValue("dryThru") > 0.5f);
    cachedHarmMode         = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 8);
    cachedHarmIntervals    = static_cast<uint16_t>(
        std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("harmIntervals"))), 0, 255));
    cachedHarmSnap         = (*apvts.getRawParameterValue("harmSnap") > 0.5f);
    cachedTuningIdx        = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 3);
    cachedScaleType        = std::clamp(static_cast<int>(*apvts.getRawParameterValue("scaleType")), 0, 7);
    cachedScaleRoot        = std::clamp(static_cast<int>(*apvts.getRawParameterValue("scaleRoot")), 0, 11);
    cachedTunerMode        = proc.isTunerMode();
    cachedStudioMode       = proc.isStudioMode();
    cachedLearnActive      = proc.isLearnGuitarActive();
    cachedGuitarCalibrated = proc.isGuitarProfileCalibrated();
    cachedLearn            = proc.getLearnGuitarSnapshot();

    cachedSynthMask = 0u;
    for (int i = 0; i < 5; ++i) {
        if (*apvts.getRawParameterValue(kSynthParamIds[i]) > 0.5f) {
            cachedSynthMask |= (1u << static_cast<unsigned>(i));
        }
    }
    for (int s = 0; s < 6; ++s) {
        cachedStrModes[static_cast<size_t>(s)] =
            std::clamp(static_cast<int>(*apvts.getRawParameterValue("strMode" + juce::String(s))), 0, 3);
    }

    applyTheme();
    updateVoiceAndHarmStyles();
    updateMonitoringStyles();
    updateSettingsControlStyles();
    updateHeaderAndDrawerStyles();
    updateStringMatrixStyles();
    updateWindowGeometry();
    startTimerHz(60);
}

FretMIDIEditor::~FretMIDIEditor() {
    stopTimer();
    if (proc.isTunerMode()) proc.setTunerMode(false);
    if (proc.isLearnGuitarActive()) proc.cancelLearnGuitar();
    auto ph = proc.getCalibrationTelemetry().phase;
    if (ph == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
        ph == fretmidi::AutoCalibrator::Phase::PlayPrompt) {
        proc.cancelAutoCalibrate();
    }
    setLookAndFeel(nullptr);
}

void FretMIDIEditor::applyTheme() {
    theme = EditorialTheme::make(darkMode);
    lnf.setTheme(theme);
    sendLookAndFeelChange();
    repaint();
}

void FretMIDIEditor::updateWindowGeometry() {
    const int pianoExtra = showPiano ? 40 : 0;
    const int fretExtra  = showFretboard ? 132 : 0;
    const int totalH     = kBaseHeight + pianoExtra + fretExtra;

    const bool instVisible = !showSettings;
    for (auto& vb : voiceToggles) vb.setVisible(instVisible);
    harmModeBox.setVisible(instVisible);
    harmKeyBox.setVisible(instVisible);
    harmScaleBox.setVisible(instVisible);
    harmSnapButton.setVisible(instVisible);
    for (auto& ic : harmIntervalCells) ic.setVisible(instVisible);
    feelPad.setVisible(instVisible);
    tonePad.setVisible(instVisible);
    shimmerPad.setVisible(instVisible);
    tapePad.setVisible(instVisible);
    gatePad.setVisible(instVisible);
    spacePad.setVisible(instVisible);

    const bool setVis = showSettings;
    for (auto& c : profileCells) c.setVisible(setVis);
    speakerSafeButton.setVisible(setVis);
    liveModeButton.setVisible(setVis);
    studioModeButton.setVisible(setVis);
    autoLevelsButton.setVisible(setVis);
    settingsLearnButton.setVisible(setVis);
    panicButton.setVisible(setVis);
    audioSetupButton.setVisible(setVis && fretmidi::standalone::isAvailable());
    for (auto& c : octaveCells) c.setVisible(setVis);
    for (auto& c : velocityCells) c.setVisible(setVis);
    bassOctButton.setVisible(setVis);
    for (juce::Component* c : std::initializer_list<juce::Component*>{
             &modeBox, &tuningBox, &splitZoneBox, &bendModeBox, &bendRangeBox, &deadzoneBox,
             &scaleTypeBox, &scaleRootBox, &pressureModeBox, &midiChannelBox,
             &timbreButton, &hexMpeButton, &virtualMpeButton, &bassPadSplitButton}) {
        c->setVisible(setVis);
    }
    for (auto& c : stringModeCells) c.setVisible(setVis);

    updateHeaderAndDrawerStyles();
    setSize(kEditorWidth, totalH);
    resized();
    repaint();
}

void FretMIDIEditor::updateVoiceAndHarmStyles() {
    for (int i = 0; i < 5; ++i) {
        const bool on = (cachedSynthMask & (1u << static_cast<unsigned>(i))) != 0u;
        voiceToggles[static_cast<size_t>(i)].setToggleState(on, juce::dontSendNotification);
    }

    const uint16_t effectiveMask =
        (cachedHarmMode == static_cast<int>(fretmidi::MidiHarmonizer::Mode::Custom))
            ? cachedHarmIntervals
            : fretmidi::MidiHarmonizer::presetToIntervals(
                  static_cast<fretmidi::MidiHarmonizer::Mode>(cachedHarmMode));

    for (int i = 0; i < 8; ++i) {
        const bool active = (effectiveMask & (1u << static_cast<unsigned>(i))) != 0u;
        harmIntervalCells[static_cast<size_t>(i)].setToggleState(active, juce::dontSendNotification);
    }

    harmSnapButton.setToggleState(cachedHarmSnap, juce::dontSendNotification);
    harmSnapButton.setButtonText(cachedHarmSnap ? "in-key" : "chrom");
}

void FretMIDIEditor::updateMonitoringStyles() {
    const bool blendAllowed = !cachedSpeakerSafe;
    const bool blendOn = blendAllowed && cachedDryThru;
    monitorSynthButton.setToggleState(!blendOn, juce::dontSendNotification);
    monitorBlendButton.setToggleState(blendOn, juce::dontSendNotification);
    monitorBlendButton.setEnabled(blendAllowed);

    const bool holdOn = cachedSustainActive || (*apvts.getRawParameterValue("sustainHold") > 0.5f);
    holdButton.setToggleState(holdOn, juce::dontSendNotification);
    holdButton.setButtonText(holdOn ? "hold on" : "hold");
}

void FretMIDIEditor::updateSettingsControlStyles() {
    for (int i = 0; i < 3; ++i) {
        profileCells[static_cast<size_t>(i)].setToggleState(i == cachedProfileIdx, juce::dontSendNotification);
    }
    for (int i = 0; i < 5; ++i) {
        octaveCells[static_cast<size_t>(i)].setToggleState(i == cachedOctaveIdx, juce::dontSendNotification);
    }
    for (int i = 0; i < 4; ++i) {
        velocityCells[static_cast<size_t>(i)].setToggleState(i == cachedVelocityIdx, juce::dontSendNotification);
    }

    liveModeButton.setToggleState(!cachedStudioMode, juce::dontSendNotification);
    studioModeButton.setToggleState(cachedStudioMode, juce::dontSendNotification);

    juce::String spkTxt = "speaker-safe";
    if (cachedSpeakerSafe) {
        if (cachedBleedErleDb >= 1.5f) {
            spkTxt = "speaker-safe (-" + juce::String(static_cast<int>(std::lround(cachedBleedErleDb))) + " dB)";
        } else {
            spkTxt = "speaker-safe (on)";
        }
    }
    speakerSafeButton.setButtonText(spkTxt);
    speakerSafeButton.setToggleState(cachedSpeakerSafe, juce::dontSendNotification);

    const bool calRun = (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
                         cachedCal.phase == fretmidi::AutoCalibrator::Phase::PlayPrompt);
    autoLevelsButton.setButtonText(calRun ? "cancel cal" : "auto levels");
    autoLevelsButton.setToggleState(calRun, juce::dontSendNotification);

    settingsLearnButton.setButtonText(cachedLearnActive ? "cancel learn"
                                                        : (cachedGuitarCalibrated ? "guitar learned" : "learn guitar"));
    settingsLearnButton.setToggleState(cachedLearnActive || cachedGuitarCalibrated, juce::dontSendNotification);

    const bool bassOn = cachedBassOctEnabled;
    const bool bassAct = bassOn && cachedBassOct.active;
    bassOctButton.setToggleState(bassOn, juce::dontSendNotification);
    bassOctButton.setButtonText(bassAct ? ("sub " + midiToNoteName(cachedBassOct.emittedMidiNote))
                                        : (bassOn ? "bass -1 on" : "bass -1"));
}

void FretMIDIEditor::updateHeaderAndDrawerStyles() {
    settingsButton.setButtonText(showSettings ? "done" : "settings");
    settingsButton.setToggleState(showSettings, juce::dontSendNotification);

    tunerButton.setButtonText(cachedTunerMode ? "tuning" : "tuner");
    tunerButton.setToggleState(cachedTunerMode, juce::dontSendNotification);

    learnLinkButton.setButtonText(cachedLearnActive ? "cancel" : (cachedGuitarCalibrated ? "my guitar" : "learn"));
    learnLinkButton.setToggleState(cachedLearnActive || cachedGuitarCalibrated, juce::dontSendNotification);

    keysToggleButton.setToggleState(showPiano, juce::dontSendNotification);
    fretToggleButton.setToggleState(showFretboard, juce::dontSendNotification);

    recButton.setActiveState(cachedMidiRecording, cachedRecNoteCount);
    const bool hasTake = (cachedRecNoteCount > 0);
    saveMidiButton.setActiveState(hasTake && !cachedMidiRecording, cachedRecNoteCount);
    saveMidiButton.setVisible(hasTake);

    const bool showKey = hasDetectedKey && !cachedLearnActive && !cachedTunerMode;
    detectedKeyButton.setVisible(showKey);
    if (showKey) {
        detectedKeyButton.setButtonText(juce::String(kKeyNames[detectedKeyRoot]) + (detectedKeyMinor ? " min" : " maj"));
    }

    learnSkipButton.setVisible(cachedLearnActive);
    learnResetButton.setVisible(cachedLearnActive);
}

void FretMIDIEditor::updateStringMatrixStyles() {
    static constexpr const char* kModeTags[4] = {"0", "-1", "+1", "X"};
    const int tIdx = std::clamp(cachedTuningIdx, 0, 3);
    for (int s = 0; s < 6; ++s) {
        auto& btn = stringModeCells[static_cast<size_t>(s)];
        const int m = std::clamp(cachedStrModes[static_cast<size_t>(s)], 0, 3);
        btn.setButtonText(juce::String(kTuningStringNames[tIdx][s]) + " " + kModeTags[m]);
        btn.setToggleState(m != 0, juce::dontSendNotification);
        btn.getProperties().set("warnAccent", m == 3);
    }

    const bool isSplit = (cachedStrModes[0] == 1 && cachedStrModes[1] == 1 &&
                          cachedStrModes[2] == 0 && cachedStrModes[3] == 0 &&
                          cachedStrModes[4] == 0 && cachedStrModes[5] == 0);
    bassPadSplitButton.setToggleState(isSplit, juce::dontSendNotification);
    bassPadSplitButton.setButtonText(isSplit ? "All Norm" : "Bass/Pad");
}

void FretMIDIEditor::updateAutoKeyDetector() {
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
        if (changed) updateHeaderAndDrawerStyles();
    }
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

void FretMIDIEditor::setSnapshotView(bool isDark, bool pianoOpen, bool fretboardOpen, bool settingsOpen) {
    darkMode = isDark;
    showPiano = pianoOpen;
    showFretboard = fretboardOpen;
    showSettings = settingsOpen;
    activePresetIdx = std::clamp(proc.getCurrentProgram(), 0, 4);
    presetBar.setPresetIndex(activePresetIdx);
    applyTheme();
    updateWindowGeometry();
}

void FretMIDIEditor::syncForSnapshot(bool expandAdvanced) {
    showSettings = expandAdvanced;
    activePresetIdx = std::clamp(proc.getCurrentProgram(), 0, 4);
    presetBar.setPresetIndex(activePresetIdx);
    updateWindowGeometry();
    timerCallback();

    bool anyVoice = false;
    for (const auto& v : cachedVoices) {
        if (v.active) { anyVoice = true; break; }
    }
    if (anyVoice && ribbonCount < 110) {
        for (int k = 0; k < 120; ++k) {
            updateAutoKeyDetector();
            pushRibbonFrame();
        }
        updateHeaderAndDrawerStyles();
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

    // Pull live lock-free audio oscilloscope frames (guitar input & wet synth output)
    proc.copyInputScope(inputScopeBuf.data(), FretMIDIProcessor::kScopeSize);
    proc.copySynthScope(synthScopeBuf.data(), FretMIDIProcessor::kScopeSize);

    if (fretmidi::standalone::isAvailable()) {
        const int buf = fretmidi::standalone::getCurrentBufferSize();
        if (buf > 0 && buf != cachedStandaloneBuf) {
            cachedStandaloneBuf = buf;
            audioSetupButton.setButtonText(juce::String(buf) + " smp");
        }
    }

    const int curProg = std::clamp(proc.getCurrentProgram(), 0, 4);
    if (curProg != activePresetIdx) {
        activePresetIdx = curProg;
        presetBar.setPresetIndex(curProg);
    }

    const bool tunerOn = proc.isTunerMode();
    if (tunerOn != cachedTunerMode) {
        cachedTunerMode = tunerOn;
        updateHeaderAndDrawerStyles();
    }
    const bool studioOn = proc.isStudioMode();
    if (studioOn != cachedStudioMode) {
        cachedStudioMode = studioOn;
        updateSettingsControlStyles();
    }
    if (proc.pollAndPersistCompletedGuitarProfile()) {
        calSummaryToast = "guitar learned and saved";
        calToastTicksRemaining = 320;
    }
    cachedLearn = proc.getLearnGuitarSnapshot();
    const bool learnActiveNow = proc.isLearnGuitarActive();
    const bool guitarCalNow   = proc.isGuitarProfileCalibrated();
    if (learnActiveNow != cachedLearnActive || guitarCalNow != cachedGuitarCalibrated) {
        cachedLearnActive = learnActiveNow;
        cachedGuitarCalibrated = guitarCalNow;
        updateHeaderAndDrawerStyles();
        updateSettingsControlStyles();
    }

    const bool recNow = proc.isMidiRecording();
    const int recNotesNow = proc.getRecordedNoteCount();
    if (recNow != cachedMidiRecording || recNotesNow != cachedRecNoteCount) {
        cachedMidiRecording = recNow;
        cachedRecNoteCount = recNotesNow;
        updateHeaderAndDrawerStyles();
    }

    if (cachedTunerMode && cachedTuner.detected && std::abs(cachedTuner.cents) > 3.0f) {
        strobePhase += std::clamp(cachedTuner.cents * 0.025f, -0.9f, 0.9f);
        if (strobePhase > 100.0f) strobePhase -= 100.0f;
        if (strobePhase < -100.0f) strobePhase += 100.0f;
    }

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
        if (doneRes.signalDetected) {
            calSummaryToast = juce::String::formatted("gain %+.1f dB / gate %.0f dB",
                                                      doneRes.recommendedGainDb, doneRes.recommendedGateDb);
        } else {
            calSummaryToast = juce::String::formatted("gate set %.0f dB", doneRes.recommendedGateDb);
        }
        calToastTicksRemaining = 300;
        proc.acknowledgeCalibrationIdle();
        cachedCal = proc.getCalibrationTelemetry();
    }
    if (cachedCal.phase != prevPhase) updateSettingsControlStyles();
    if (calToastTicksRemaining > 0) --calToastTicksRemaining;

    // Sync APVTS state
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
        updateVoiceAndHarmStyles();
    }

    const bool spkSafeNow = (*apvts.getRawParameterValue("speakerSafe") > 0.5f);
    const bool dryNow = (*apvts.getRawParameterValue("dryThru") > 0.5f);
    const float erleNow = proc.getBleedErleDb();
    const bool lockedNow = proc.isBleedDelayLocked();
    const bool sustNow = proc.isSustainActive();
    if (spkSafeNow != cachedSpeakerSafe || dryNow != cachedDryThru || sustNow != cachedSustainActive ||
        std::abs(erleNow - cachedBleedErleDb) >= 0.8f || lockedNow != cachedBleedLocked) {
        cachedSpeakerSafe = spkSafeNow;
        cachedDryThru = dryNow;
        cachedSustainActive = sustNow;
        cachedBleedErleDb = erleNow;
        cachedBleedLocked = lockedNow;
        updateMonitoringStyles();
        updateSettingsControlStyles();
    }

    const int octIdx  = std::clamp(static_cast<int>(*apvts.getRawParameterValue("octaveShift")), 0, 4);
    const int velIdx  = std::clamp(static_cast<int>(*apvts.getRawParameterValue("velocityMode")), 0, 3);
    const int profIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("inputProfile")), 0, 2);
    const bool bassEn = (*apvts.getRawParameterValue("bassOctave") > 0.5f);
    if (octIdx != cachedOctaveIdx || velIdx != cachedVelocityIdx || profIdx != cachedProfileIdx ||
        bassEn != cachedBassOctEnabled || prevBass.active != cachedBassOct.active ||
        prevBass.emittedMidiNote != cachedBassOct.emittedMidiNote) {
        cachedOctaveIdx = octIdx;
        cachedVelocityIdx = velIdx;
        cachedProfileIdx = profIdx;
        cachedBassOctEnabled = bassEn;
        updateSettingsControlStyles();
    }

    const int tuningIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 3);
    cachedScaleType = std::clamp(static_cast<int>(*apvts.getRawParameterValue("scaleType")), 0, 7);
    cachedScaleRoot = std::clamp(static_cast<int>(*apvts.getRawParameterValue("scaleRoot")), 0, 11);
    bool strDirty = (tuningIdx != cachedTuningIdx);
    cachedTuningIdx = tuningIdx;
    for (int s = 0; s < 6; ++s) {
        const int m = std::clamp(static_cast<int>(*apvts.getRawParameterValue("strMode" + juce::String(s))), 0, 3);
        if (m != cachedStrModes[static_cast<size_t>(s)]) {
            cachedStrModes[static_cast<size_t>(s)] = m;
            strDirty = true;
        }
    }
    if (strDirty) updateStringMatrixStyles();

    smoothedPeakHold = std::max(cachedPeak, smoothedPeakHold * 0.96f);
    pulsePhase += 0.055f;
    if (pulsePhase > 6.283185f) pulsePhase -= 6.283185f;

    // Feed subtle live animation & signal levels into the 6 generative art pads
    const float db = (cachedRms > 1e-6f) ? 20.0f * std::log10(cachedRms) : -60.0f;
    const float normLvl = std::clamp((db + 60.0f) / 60.0f, 0.0f, 1.0f);
    feelPad.setAnimPhase(pulsePhase);
    shimmerPad.setAnimPhase(pulsePhase);
    gatePad.setAnimPhase(pulsePhase);
    gatePad.setLiveMeterLevel(normLvl);
    spacePad.setAnimPhase(pulsePhase);

    // String pluck vibration envelope
    const bool preferHex = (*apvts.getRawParameterValue("hexStringMpe") > 0.5f) || (proc.getEngineArchVersion() >= 6);
    auto placedNow = solveSixStringFingering(cachedVoices, kTuningOpenMidi[tuningIdx], 22, preferHex);
    std::array<int, 6> curStrMidi{-1, -1, -1, -1, -1, -1};
    std::array<float, 6> curStrVel{};
    for (const auto& pn : placedNow) {
        curStrMidi[static_cast<size_t>(pn.strIdx)] = pn.voice.midiNote;
        curStrVel[static_cast<size_t>(pn.strIdx)]  = pn.voice.velocity;
    }
    for (int s = 0; s < 6; ++s) {
        const size_t su = static_cast<size_t>(s);
        if (curStrMidi[su] >= 0 && curStrMidi[su] != prevStringMidi[su]) {
            stringPluckEnv[su] = std::max(0.55f, std::clamp(curStrVel[su], 0.0f, 1.0f));
        } else if (curStrMidi[su] >= 0) {
            stringPluckEnv[su] *= 0.95f;
        } else {
            stringPluckEnv[su] *= 0.90f;
        }
        if (stringPluckEnv[su] < 0.02f) stringPluckEnv[su] = 0.0f;
        prevStringMidi[su] = curStrMidi[su];
    }

    updateAutoKeyDetector();
    pushRibbonFrame();
    repaint();
}

void FretMIDIEditor::mouseUp(const juce::MouseEvent& e) {
    if (showFretboard && fretLearnClickRect.contains(e.getPosition())) {
        learnLinkButton.triggerClick();
    }
}

juce::String FretMIDIEditor::midiToNoteName(int midiNote) {
    static const char* names[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    if (midiNote < 0 || midiNote > 127) return "--";
    const int oct = (midiNote / 12) - 1;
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
        if ((pcMask & (1u << ((bassPc + 7) % 12))) != 0u) return juce::String(pcNames[bassPc]) + "5";
        return {};
    }
    if (uniquePcs < 3) return {};

    struct ChordTpl { const char* suffix; uint16_t reqMask; uint16_t allowMask; int priority; };
    constexpr auto B = [](int iv) constexpr -> uint16_t { return static_cast<uint16_t>(1u << iv); };
    static constexpr ChordTpl kTemplates[] = {
        {"13(b9)", B(0)|B(4)|B(10)|B(9)|B(1), B(0)|B(4)|B(7)|B(10)|B(9)|B(1), 11},
        {"maj13",  B(0)|B(4)|B(11)|B(9),      B(0)|B(4)|B(7)|B(11)|B(2)|B(9), 10},
        {"13",     B(0)|B(4)|B(10)|B(9),      B(0)|B(4)|B(7)|B(10)|B(2)|B(9), 10},
        {"m11",    B(0)|B(3)|B(10)|B(5),      B(0)|B(3)|B(7)|B(10)|B(2)|B(5), 10},
        {"11",     B(0)|B(10)|B(2)|B(5),      B(0)|B(4)|B(7)|B(10)|B(2)|B(5),  9},
        {"11",     B(0)|B(4)|B(10)|B(5),      B(0)|B(4)|B(7)|B(10)|B(2)|B(5),  8},
        {"maj9",   B(0)|B(4)|B(11)|B(2),      B(0)|B(4)|B(7)|B(11)|B(2),      10},
        {"m9",     B(0)|B(3)|B(10)|B(2),      B(0)|B(3)|B(7)|B(10)|B(2),      10},
        {"9sus4",  B(0)|B(5)|B(10)|B(2),      B(0)|B(5)|B(7)|B(10)|B(2),      10},
        {"9",      B(0)|B(4)|B(10)|B(2),      B(0)|B(4)|B(7)|B(10)|B(2),      10},
        {"7#9",    B(0)|B(4)|B(10)|B(3),      B(0)|B(4)|B(7)|B(10)|B(3),      10},
        {"7b9",    B(0)|B(4)|B(10)|B(1),      B(0)|B(4)|B(7)|B(10)|B(1),      10},
        {"6/9",    B(0)|B(4)|B(9)|B(2),       B(0)|B(4)|B(7)|B(9)|B(2),        9},
        {"add9",   B(0)|B(4)|B(7)|B(2),       B(0)|B(4)|B(7)|B(2),             8},
        {"madd9",  B(0)|B(3)|B(7)|B(2),       B(0)|B(3)|B(7)|B(2),             8},
        {"6",      B(0)|B(4)|B(7)|B(9),       B(0)|B(4)|B(7)|B(9),             7},
        {"m6",     B(0)|B(3)|B(7)|B(9),       B(0)|B(3)|B(7)|B(9),             7},
        {"mMaj7",  B(0)|B(3)|B(11),           B(0)|B(3)|B(7)|B(11),            9},
        {"maj7",   B(0)|B(4)|B(11),           B(0)|B(4)|B(7)|B(11),            9},
        {"m7b5",   B(0)|B(3)|B(6)|B(10),      B(0)|B(3)|B(6)|B(10),            9},
        {"dim7",   B(0)|B(3)|B(6)|B(9),       B(0)|B(3)|B(6)|B(9),             8},
        {"7sus4",  B(0)|B(5)|B(10),           B(0)|B(5)|B(7)|B(10),            8},
        {"m7",     B(0)|B(3)|B(10),           B(0)|B(3)|B(7)|B(10),            9},
        {"7",      B(0)|B(4)|B(10),           B(0)|B(4)|B(7)|B(10),            9},
        {"maj",    B(0)|B(4)|B(7),            B(0)|B(4)|B(7),                  9},
        {"m",      B(0)|B(3)|B(7),            B(0)|B(3)|B(7),                  9},
        {"sus4",   B(0)|B(5)|B(7),            B(0)|B(5)|B(7),                  7},
        {"sus2",   B(0)|B(2)|B(7),            B(0)|B(2)|B(7),                  7},
        {"dim",    B(0)|B(3)|B(6),            B(0)|B(3)|B(6),                  7},
        {"aug",    B(0)|B(4)|B(8),            B(0)|B(4)|B(8),                  6},
    };

    int bestScore = -10000;
    int bestRoot = -1;
    const char* bestSuffix = "";
    for (int r = 0; r < 12; ++r) {
        if ((pcMask & (1u << r)) == 0u) continue;
        uint16_t ivMask = 0u;
        for (int b = 0; b < 12; ++b) {
            if ((pcMask & (1u << ((r + b) % 12))) != 0u) ivMask |= static_cast<uint16_t>(1u << b);
        }
        for (const auto& tpl : kTemplates) {
            if ((ivMask & tpl.reqMask) != tpl.reqMask) continue;
            const int extraCnt = popcnt12(static_cast<uint16_t>(ivMask & ~tpl.allowMask));
            if (extraCnt > 1) continue;
            const int matchedCnt = popcnt12(static_cast<uint16_t>(ivMask & tpl.allowMask));
            int score = matchedCnt * 12 + tpl.priority + (extraCnt == 0 ? 16 : -18);
            if (r == bassPc) score += 11;
            if ((ivMask & B(7)) != 0u && (tpl.allowMask & B(7)) != 0u) score += 2;
            if (score > bestScore) {
                bestScore = score;
                bestRoot = r;
                bestSuffix = tpl.suffix;
            }
        }
    }
    if (bestRoot < 0 || bestScore < 20) return {};
    juce::String sym = juce::String(pcNames[bestRoot]) + juce::String(bestSuffix);
    if (bestRoot != bassPc) sym += "/" + juce::String(pcNames[bassPc]);
    return sym;
}

// ============================================================================
// Paint & Drawing Methods
// ============================================================================
void FretMIDIEditor::paint(juce::Graphics& g) {
    // Warm archival gallery paper (or Ink Dark)
    g.fillAll(theme.bg);

    drawHeader(g);

    // Dial micro-labels above Hero dials
    g.setColour(theme.inkMuted);
    g.setFont(editorialSans(10.0f, false));
    g.drawText("input", 24, 72, 76, 14, juce::Justification::centred);
    g.drawText("mix",   656, 72, 72, 14, juce::Justification::centred);
    g.drawText("harm",  744, 72, 72, 14, juce::Justification::centred);

    // Quiet slash between `synth / blend`
    g.setColour(theme.grid);
    g.setFont(editorialSans(10.0f, false));
    g.drawText("/", 731, 178, 10, 18, juce::Justification::centred);

    drawSweetSpotMeter(g, sweetMeterRect);

    // Center Hero Canvas (Waveform & Pitch, or Tuner, or Learn Guitar)
    if (cachedLearnActive) {
        drawLearnGuitarWizard(g, heroCanvasRect);
    } else if (cachedTunerMode) {
        drawProTuner(g, heroCanvasRect);
    } else {
        drawHeroWaveformAndPitch(g, heroCanvasRect);
    }

    // Optional Flush Architectural 4-Octave Piano Keyboard (toggled via `keys`)
    if (showPiano) {
        drawMiniPianoKeyboard(g, pianoRect);
    }

    // Quiet status line on right of `keys / fret` micro-strip beneath center canvas
    const int stripY = (showPiano ? pianoRect.getBottom() : heroCanvasRect.getBottom()) + 4;
    if (calToastTicksRemaining > 0 && calSummaryToast.isNotEmpty()) {
        g.setColour(theme.sage);
        g.setFont(editorialSerif(10.0f, false, true));
        g.drawText(calSummaryToast, heroCanvasRect.getX() + 90, stripY,
                   heroCanvasRect.getWidth() - 90, 16, juce::Justification::centredRight);
    } else if (cachedSpeakerSafe) {
        juce::String sf = (cachedBleedErleDb >= 1.5f)
            ? ("speaker-safe -" + juce::String(static_cast<int>(std::lround(cachedBleedErleDb))) + " dB")
            : "speaker-safe";
        g.setColour(theme.sage);
        g.setFont(editorialSans(9.5f, true));
        g.drawText(sf, heroCanvasRect.getX() + 90, stripY,
                   heroCanvasRect.getWidth() - 90, 16, juce::Justification::centredRight);
    } else if (cachedStudioMode) {
        g.setColour(theme.inkMuted);
        g.setFont(editorialSans(9.2f, false));
        g.drawText("studio +12ms", heroCanvasRect.getX() + 90, stripY,
                   heroCanvasRect.getWidth() - 90, 16, juce::Justification::centredRight);
    }

    // Optional Expandable Gallery 6-String Fretboard Drawer (toggled via `fret`)
    if (showFretboard) {
        g.setColour(theme.hairline.withAlpha(0.35f));
        g.drawHorizontalLine(fretboardRect.getY() - 22, 24.0f, static_cast<float>(getWidth() - 24));
        drawFretboard(g, fretboardRect);
    }

    // Main Crisp 1px Architectural Horizontal Divider between Upper & Lower Stage
    g.setColour(theme.hairline);
    g.drawHorizontalLine(lowerDividerY, 24.0f, static_cast<float>(getWidth() - 24));

    if (!showSettings) {
        // Lower-Left Header: `voices`
        g.setColour(theme.inkMuted);
        g.setFont(editorialSans(10.5f, false));
        g.drawText("voices", 24, lowerTopY, 64, 18, juce::Justification::centredLeft);

        // Prominent Real-Time Botanical-Sage Synth Waveform & Harmonic Contour Box
        drawVoicesWaveformCanvas(g, voicesCanvasRect);

        // Lower-Left Compact `harmonizer` header
        const int harmTop = voicesCanvasRect.getBottom() + 12;
        g.setColour(theme.inkMuted);
        g.setFont(editorialSans(10.5f, false));
        g.drawText("harmonizer", 24, harmTop, 74, 22, juce::Justification::centredLeft);

        g.setColour(theme.inkMuted.withAlpha(0.75f));
        g.setFont(editorialSans(8.5f, false));
        g.drawText("click intervals to stack custom voicings", 24, harmTop + 72, 260, 12,
                   juce::Justification::centredLeft);

        // Delicate vertical grid divider between Left (Waveform/Harm) & Right (2x3 Art Pads)
        g.setColour(theme.grid);
        g.drawVerticalLine(430, static_cast<float>(lowerTopY), static_cast<float>(getHeight() - 20));
    } else {
        drawSettingsBackdrop(g, settingsAreaRect);
    }
}

void FretMIDIEditor::drawHeader(juce::Graphics& g) {
    // Editorial Bold Baskerville Wordmark — serene, zero badges, zero clutter
    g.setColour(theme.ink);
    g.setFont(editorialSerif(25.0f, true, false));
    g.drawText("FretMIDI", 24, 8, 160, 34, juce::Justification::centredLeft);
}

void FretMIDIEditor::drawSweetSpotMeter(juce::Graphics& g, juce::Rectangle<int> area) {
    const float db     = (cachedRms > 1e-6f) ? 20.0f * std::log10(cachedRms) : -60.0f;
    const float peakDb = (smoothedPeakHold > 1e-6f) ? 20.0f * std::log10(smoothedPeakHold) : -60.0f;
    const float gateDb = *apvts.getRawParameterValue("noiseGateDb");
    const bool clip    = peakDb > -2.0f;

    auto tube = juce::Rectangle<float>(static_cast<float>(area.getX() + 4),
                                       static_cast<float>(area.getY() + 4),
                                       10.0f, static_cast<float>(area.getHeight() - 20));
    g.setColour(theme.panel);
    g.fillRect(tube);

    auto dbToY = [&](float d) -> float {
        const float n = std::clamp((d + 60.0f) / 60.0f, 0.0f, 1.0f);
        return tube.getBottom() - 1.0f - n * (tube.getHeight() - 2.0f);
    };

    // Subtle botanical-sage sweet-spot wash inside tube (-28..-6 dBFS)
    const float sweetTop = dbToY(-6.0f);
    const float sweetBot = dbToY(-28.0f);
    g.setColour(theme.sageWash.withAlpha(theme.dark ? 0.65f : 0.90f));
    g.fillRect(tube.getX() + 1.0f, sweetTop, tube.getWidth() - 2.0f, sweetBot - sweetTop);

    // Rising live level bar
    const float lvlY = dbToY(db);
    const float fillH = tube.getBottom() - 1.0f - lvlY;
    if (fillH > 0.5f) {
        g.setColour(clip ? theme.terracotta : theme.sage);
        g.fillRect(tube.getX() + 1.5f, lvlY, tube.getWidth() - 3.0f, fillH);
    }

    // Crisp peak hairline
    if (peakDb > -58.0f) {
        const float pkY = dbToY(peakDb);
        g.setColour(clip ? theme.terracotta : theme.ink);
        g.drawLine(tube.getX() + 1.0f, pkY, tube.getRight() - 1.0f, pkY, 1.2f);
    }

    // Crisp 1px ink outline on vertical meter capsule
    g.setColour(theme.hairline);
    g.drawRect(tube, 1.0f);

    // Delicate noise-gate threshold tick across left/right of tube
    const float gateY = dbToY(gateDb);
    g.setColour(theme.terracotta);
    g.drawLine(tube.getX() - 2.5f, gateY, tube.getRight() + 2.5f, gateY, 1.25f);

    // Fine 1px editorial bracket pointing to italic serif "sweet spot"
    const float bx = tube.getRight() + 4.0f;
    g.setColour(theme.inkMuted);
    g.drawLine(bx, sweetTop, bx + 4.0f, sweetTop, 0.85f);
    g.drawLine(bx + 4.0f, sweetTop, bx + 4.0f, sweetBot, 0.85f);
    g.drawLine(bx, sweetBot, bx + 4.0f, sweetBot, 0.85f);

    const float midY = 0.5f * (sweetTop + sweetBot);
    g.setColour(theme.inkMuted);
    g.setFont(editorialSerif(9.8f, false, true));
    g.drawText("sweet", static_cast<int>(bx + 7.0f), static_cast<int>(midY - 11.0f), 36, 12, juce::Justification::centredLeft);
    g.drawText("spot",  static_cast<int>(bx + 7.0f), static_cast<int>(midY - 1.0f),  36, 12, juce::Justification::centredLeft);

    // Subtle live dB readout at bottom
    g.setColour(clip ? theme.terracotta : theme.inkMuted);
    g.setFont(editorialSans(8.5f, false));
    const juce::String dbStr = (db <= -59.5f) ? "-inf" : juce::String::formatted("%.0f dB", db);
    g.drawText(dbStr, area.getX(), area.getBottom() - 13, area.getWidth(), 12, juce::Justification::centredLeft);
}

void FretMIDIEditor::drawHeroWaveformAndPitch(juce::Graphics& g, juce::Rectangle<int> area) {
    auto frame = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(frame);

    const float axisRight = frame.getX() + 26.0f;
    const float nowX      = frame.getRight() - 48.0f;
    const float plotTop   = frame.getY() + 10.0f;
    const float plotBot   = frame.getBottom() - 10.0f;
    const float plotH     = plotBot - plotTop;
    const float plotW     = nowX - axisRight;

    constexpr float kMinMidi = 35.5f;
    constexpr float kMaxMidi = 88.5f;
    auto midiToY = [&](float m) -> float {
        const float n = std::clamp((m - kMinMidi) / (kMaxMidi - kMinMidi), 0.0f, 1.0f);
        return plotBot - n * plotH;
    };

    // Ultra-faint horizontal pitch guidelines + left gutter pitch anchors
    struct GridLine { int midi; const char* name; bool major; };
    static constexpr GridLine kGrid[] = {
        {40, "E2", true},  {45, "A2", false}, {50, "D3", false},
        {55, "G3", false}, {59, "B3", false}, {64, "E4", true},
        {69, "A4", false}, {76, "E5", true},  {88, "E6", true},
    };
    for (const auto& gl : kGrid) {
        const float gy = midiToY(static_cast<float>(gl.midi));
        g.setColour(gl.major ? theme.grid : theme.gridLight);
        g.drawHorizontalLine(static_cast<int>(std::lround(gy)), axisRight, frame.getRight() - 2.0f);

        g.setColour(theme.inkMuted.withAlpha(gl.major ? 0.85f : 0.48f));
        g.setFont(editorialSans(7.6f, gl.major));
        g.drawText(gl.name, static_cast<int>(frame.getX() + 2.0f), static_cast<int>(gy) - 5,
                   21, 10, juce::Justification::centredRight);
    }

    int activeVoices = 0;
    for (const auto& v : cachedVoices) {
        if (v.active) ++activeVoices;
    }

    // 1. REAL-TIME LIVE GUITAR AUDIO OSCILLOSCOPE WAVEFORM across the Hero Canvas!
    {
        juce::Graphics::ScopedSaveState ss(g);
        g.reduceClipRegion(juce::Rectangle<float>(axisRight, frame.getY() + 2.0f,
                                                  frame.getRight() - axisRight - 2.0f, frame.getHeight() - 4.0f).toNearestInt());

        float maxAbs = 0.0f;
        for (float s : inputScopeBuf) maxAbs = std::max(maxAbs, std::abs(s));

        const float midY = frame.getCentreY();
        const float scopeLeft = axisRight + 2.0f;
        const float scopeW    = frame.getRight() - axisRight - 6.0f;

        if (maxAbs > 0.002f) {
            // Lock onto rising zero-crossing for silky jitter-free oscilloscope waveform
            int trig = 0;
            for (int i = 1; i < 160; ++i) {
                if (inputScopeBuf[static_cast<size_t>(i - 1)] <= 0.0f &&
                    inputScopeBuf[static_cast<size_t>(i)] > 0.0f) {
                    trig = i;
                    break;
                }
            }
            const int drawLen = std::min(320, FretMIDIProcessor::kScopeSize - trig);
            const float gain = std::min(1.0f / std::max(0.03f, maxAbs), 16.0f) * (plotH * 0.36f);

            juce::Path wave;
            juce::Path fill;
            for (int i = 0; i < drawLen; ++i) {
                const float u  = static_cast<float>(i) / static_cast<float>(drawLen - 1);
                const float px = scopeLeft + u * scopeW;
                const float py = midY - std::clamp(inputScopeBuf[static_cast<size_t>(trig + i)] * gain,
                                                   -plotH * 0.44f, plotH * 0.44f);
                if (i == 0) {
                    wave.startNewSubPath(px, py);
                    fill.startNewSubPath(px, midY);
                    fill.lineTo(px, py);
                } else {
                    wave.lineTo(px, py);
                    fill.lineTo(px, py);
                }
            }
            fill.lineTo(scopeLeft + scopeW, midY);
            fill.closeSubPath();

            g.setColour(theme.sage.withAlpha(theme.dark ? 0.14f : 0.11f));
            g.fillPath(fill);
            g.setColour(theme.sage.withAlpha(theme.dark ? 0.50f : 0.42f));
            g.strokePath(wave, juce::PathStrokeType(1.15f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        } else if (activeVoices == 0) {
            // Serene whisper-faint breathing resting baseline when silent
            juce::Path rest;
            const int segs = 64;
            for (int s = 0; s <= segs; ++s) {
                const float u = static_cast<float>(s) / static_cast<float>(segs);
                const float env = std::sin(u * juce::MathConstants<float>::pi);
                const float px = scopeLeft + u * scopeW;
                const float py = midY + env * 2.2f * std::sin(u * 12.56f + pulsePhase * 0.45f);
                if (s == 0) rest.startNewSubPath(px, py);
                else rest.lineTo(px, py);
            }
            g.setColour(theme.grid);
            g.strokePath(rest, juce::PathStrokeType(0.9f));
        }

        // 2. Real-time scrolling Pitch & Harmony Contours (botanical sage + soft iris)
        const float stepX = plotW / static_cast<float>(kRibbonFrames - 1);
        const int nFrames = ribbonCount;
        bool anyRibbonDrawn = false;

        if (nFrames >= 2) {
            // Harmony trails behind guitar trails
            for (int f = 1; f < nFrames; ++f) {
                const int idxPrev = (ribbonHead - nFrames + f - 1 + kRibbonFrames) % kRibbonFrames;
                const int idxCurr = (ribbonHead - nFrames + f + kRibbonFrames) % kRibbonFrames;
                const auto& frPrev = ribbonRing[static_cast<size_t>(idxPrev)];
                const auto& frCurr = ribbonRing[static_cast<size_t>(idxCurr)];
                if (frPrev.harmCount == 0 || frCurr.harmCount == 0) continue;

                const float x0 = nowX - static_cast<float>(nFrames - f) * stepX;
                const float x1 = nowX - static_cast<float>(nFrames - 1 - f) * stepX;
                const float fade = std::clamp(static_cast<float>(f) / 30.0f, 0.0f, 1.0f);

                for (int h = 0; h < frCurr.harmCount; ++h) {
                    const int note = frCurr.harmNotes[static_cast<size_t>(h)];
                    bool existedPrev = false;
                    for (int p = 0; p < frPrev.harmCount; ++p) {
                        if (frPrev.harmNotes[static_cast<size_t>(p)] == note) { existedPrev = true; break; }
                    }
                    if (!existedPrev) continue;
                    const float y = midiToY(static_cast<float>(note));
                    g.setColour(theme.iris.withAlpha(0.14f * fade));
                    g.drawLine(x0, y, x1, y, 5.0f);
                    g.setColour(theme.iris.withAlpha(0.72f * fade));
                    g.drawLine(x0, y, x1, y, 1.5f);
                    anyRibbonDrawn = true;
                }
            }

            // Guitar voice contours (botanical sage, warming gently to terracotta on deep bends)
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
                    const float fade = std::clamp(static_cast<float>(f) / 30.0f, 0.0f, 1.0f);
                    const float velScale = 0.60f + 0.40f * std::clamp(s1.velocity, 0.0f, 1.0f);

                    const float bendAmt = std::clamp(std::abs(s1.bendSemis) / 1.5f, 0.0f, 1.0f);
                    const juce::Colour col = s1.latched
                        ? theme.iris
                        : ((std::abs(s1.bendSemis) > 0.16f)
                               ? theme.sage.interpolatedWith(theme.terracotta, bendAmt)
                               : theme.sage);

                    g.setColour(col.withAlpha(0.14f * fade * velScale));
                    g.drawLine(x0, y0, x1, y1, 6.0f * velScale);
                    g.setColour(col.withAlpha(0.92f * fade));
                    g.drawLine(x0, y0, x1, y1, 2.0f);
                    anyRibbonDrawn = true;
                }
            }
        }

        // Serene pure-ASCII italic serif idle prompt with clean paper matte so gridlines part cleanly
        if (!anyRibbonDrawn && activeVoices == 0) {
            auto promptRect = juce::Rectangle<float>(axisRight + (scopeW - 116.0f) * 0.5f,
                                                     midY - 21.0f, 116.0f, 22.0f);
            g.setColour(theme.panel.withAlpha(0.92f));
            g.fillRect(promptRect);
            g.setColour(theme.inkMuted.withAlpha(0.75f));
            g.setFont(editorialSerif(14.5f, false, true));
            g.drawText("play a note...", promptRect.toNearestInt(), juce::Justification::centred);
        }
    }

    // 3. Minimal right-edge note tags (collision-free hairline paper labels)
    struct LiveTag { float trueY; float tagY; int midi; juce::Colour col; bool isHarm; };
    std::vector<LiveTag> tags;
    tags.reserve(10);
    for (const auto& v : cachedVoices) {
        if (!v.active) continue;
        const int n = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
        const float y = midiToY(static_cast<float>(n) + v.bendSemitones);
        const float bendAmt = std::clamp(std::abs(v.bendSemitones) / 1.5f, 0.0f, 1.0f);
        const juce::Colour col = v.latched ? theme.iris
                                           : (std::abs(v.bendSemitones) > 0.16f
                                                  ? theme.sage.interpolatedWith(theme.terracotta, bendAmt)
                                                  : theme.sage);
        tags.push_back({y, y, n, col, false});
    }
    int addedH = 0;
    for (int h = 0; h < cachedHarmCount && addedH < 3 && tags.size() < 8; ++h) {
        const int hn = cachedHarmNotes[static_cast<size_t>(h)];
        bool dup = false;
        for (const auto& t : tags) if (t.midi == hn) { dup = true; break; }
        if (dup) continue;
        tags.push_back({midiToY(static_cast<float>(hn)), midiToY(static_cast<float>(hn)), hn, theme.iris, true});
        ++addedH;
    }

    if (!tags.empty()) {
        std::sort(tags.begin(), tags.end(), [](const LiveTag& a, const LiveTag& b) { return a.trueY < b.trueY; });
        constexpr float kGap = 13.8f;
        const float loY = plotTop + 34.0f;
        const float hiY = plotBot - 6.0f;
        for (int pass = 0; pass < 4; ++pass) {
            for (size_t i = 1; i < tags.size(); ++i) {
                if (tags[i].tagY - tags[i - 1].tagY < kGap) {
                    const float mid = 0.5f * (tags[i].tagY + tags[i - 1].tagY);
                    tags[i - 1].tagY = mid - 0.5f * kGap;
                    tags[i].tagY     = mid + 0.5f * kGap;
                }
            }
            for (auto& t : tags) t.tagY = std::clamp(t.tagY, loY, hiY);
            for (size_t i = 1; i < tags.size(); ++i)
                if (tags[i].tagY < tags[i - 1].tagY + kGap) tags[i].tagY = std::min(hiY, tags[i - 1].tagY + kGap);
            for (size_t i = tags.size() - 1; i > 0; --i)
                if (tags[i - 1].tagY > tags[i].tagY - kGap) tags[i - 1].tagY = std::max(loY, tags[i].tagY - kGap);
        }

        for (const auto& t : tags) {
            const float r = t.isHarm ? 2.6f : 3.2f;
            g.setColour(t.col);
            g.fillEllipse(nowX - r, t.trueY - r, r * 2.0f, r * 2.0f);

            const float tx = nowX + 7.0f;
            g.setColour(t.col.withAlpha(0.45f));
            g.drawLine(nowX + r, t.trueY, tx, t.tagY, 0.85f);

            auto tr = juce::Rectangle<float>(tx, t.tagY - 6.0f, 34.0f, 12.0f);
            g.setColour(theme.panel);
            g.fillRect(tr);
            g.setColour(t.col.withAlpha(0.85f));
            g.drawRect(tr, 0.9f);
            g.setColour(theme.ink);
            g.setFont(editorialSans(8.0f, !t.isHarm));
            g.drawText(midiToNoteName(t.midi), tr.toNearestInt(), juce::Justification::centred);
        }
    }

    // Top-right editorial Baskerville serif ChordLab readout
    const juce::String chordStr = detectChordLabel(cachedVoices);
    if (chordStr.isNotEmpty()) {
        g.setColour(theme.ink);
        g.setFont(editorialSerif(20.0f, true, false));
        g.drawText(chordStr, area.getRight() - 134, area.getY() + 6, 124, 24, juce::Justification::centredRight);
        g.setColour(theme.periwinkle);
        g.drawLine(static_cast<float>(area.getRight() - 48), static_cast<float>(area.getY() + 30),
                   static_cast<float>(area.getRight() - 10), static_cast<float>(area.getY() + 30), 1.4f);
    }

    // Subtle top-left legend (only when active notes or harmonizer engaged, using vector circles)
    if (activeVoices > 0 || cachedHarmMode != 0) {
        const float lx = axisRight + 8.0f;
        const float ly = frame.getY() + 8.0f;
        g.setColour(theme.sage);
        g.fillEllipse(lx, ly + 2.5f, 5.0f, 5.0f);
        g.setColour(theme.inkMuted);
        g.setFont(editorialSans(8.4f, false));
        g.drawText("guitar", static_cast<int>(lx + 8.0f), static_cast<int>(ly), 34, 10, juce::Justification::centredLeft);

        if (cachedHarmMode != 0 || cachedHarmCount > 0) {
            g.setColour(theme.iris);
            g.fillEllipse(lx + 44.0f, ly + 2.5f, 5.0f, 5.0f);
            g.setColour(theme.inkMuted);
            g.drawText("harm", static_cast<int>(lx + 52.0f), static_cast<int>(ly), 34, 10, juce::Justification::centredLeft);
        }
    }

    // Optional Auto-Calibrate banner cleanly framed inside bottom of hero canvas
    if (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
        cachedCal.phase == fretmidi::AutoCalibrator::Phase::PlayPrompt) {
        drawCalibrationBanner(g, area.withTrimmedTop(area.getHeight() - 42).reduced(8, 5));
    }

    // Crisp 1px architectural ink frame
    g.setColour(theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.0f);
}

void FretMIDIEditor::drawMiniPianoKeyboard(juce::Graphics& g, juce::Rectangle<int> area) {
    // Architectural 4-Octave Piano Keyboard (E2 MIDI 40 .. E6 MIDI 88 = 29 white + 20 black keys)
    // ZERO gaps between white keys, exact flush 1px ink hairlines!
    constexpr int kFirstMidi = 40;  // E2
    constexpr int kLastMidi  = 88;  // E6
    constexpr int kNumWhite  = 29;
    static constexpr bool kIsBlack[12] = {
        false, true, false, true, false, false, true, false, true, false, true, false
    };

    std::array<float, 128> guitarVel{};
    std::array<bool, 128>  guitarLatch{};
    std::array<bool, 128>  harmActive{};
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

    auto frame = area.toFloat();
    g.setColour(theme.keyWhite);
    g.fillRect(frame);

    const float x0     = frame.getX() + 1.0f;
    const float y0     = frame.getY() + 1.0f;
    const float totalW = frame.getWidth() - 2.0f;
    const float keyH   = frame.getHeight() - 2.0f;
    const float wkW    = totalW / static_cast<float>(kNumWhite);

    // Pass 1: White key fills (100% flush edge-to-edge, ZERO gaps!) + octave anchor labels
    int wIdx = 0;
    for (int m = kFirstMidi; m <= kLastMidi; ++m) {
        if (kIsBlack[m % 12]) continue;
        const float kx0 = x0 + static_cast<float>(wIdx) * wkW;
        const float kx1 = x0 + static_cast<float>(wIdx + 1) * wkW;
        juce::Rectangle<float> kr(kx0, y0, kx1 - kx0, keyH);

        const float vel = guitarVel[static_cast<size_t>(m)];
        const bool isGtr = (vel > 0.0f);
        const bool isHrm = !isGtr && harmActive[static_cast<size_t>(m)];

        if (isGtr) {
            const juce::Colour col = guitarLatch[static_cast<size_t>(m)] ? theme.iris : theme.sage;
            g.setColour(col.withAlpha(theme.dark ? 0.42f : 0.26f));
            g.fillRect(kr);
            const float pulseH = std::max(4.0f, keyH * (0.20f + 0.35f * vel));
            g.setColour(col);
            g.fillRect(kr.getX(), kr.getBottom() - pulseH, kr.getWidth(), pulseH);
        } else if (isHrm) {
            g.setColour(theme.iris.withAlpha(theme.dark ? 0.38f : 0.24f));
            g.fillRect(kr);
            g.setColour(theme.iris);
            g.fillRect(kr.getX(), kr.getBottom() - 4.0f, kr.getWidth(), 4.0f);
        }

        if (m == 40 || m == 48 || m == 60 || m == 72 || m == 88) {
            g.setColour(isGtr ? theme.bg : (isHrm ? theme.ink : theme.inkMuted.withAlpha(0.78f)));
            g.setFont(editorialSans(7.3f, m == 60 || isGtr));
            g.drawText(midiToNoteName(m), kr.toNearestInt().withTrimmedTop(static_cast<int>(keyH) - 11),
                       juce::Justification::centred, false);
        }
        ++wIdx;
    }

    // Pass 1b: Exact 1px vertical ink hairline dividers between every adjacent white key
    g.setColour(theme.keyDivider.withAlpha(0.75f));
    for (int i = 1; i < kNumWhite; ++i) {
        const float vx = std::round(x0 + static_cast<float>(i) * wkW) + 0.5f;
        g.drawLine(vx, y0, vx, y0 + keyH, 0.85f);
    }

    // Pass 2: Accurately positioned Black keys centered on exact C#/D#/F#/G#/A# boundaries
    const float bkW = wkW * 0.62f;
    const float bkH = keyH * 0.60f;
    wIdx = 0;
    for (int m = kFirstMidi; m <= kLastMidi; ++m) {
        if (!kIsBlack[m % 12]) {
            ++wIdx;
            continue;
        }
        const float boundaryX = x0 + static_cast<float>(wIdx) * wkW;
        juce::Rectangle<float> br(boundaryX - bkW * 0.5f, y0, bkW, bkH);

        const float vel = guitarVel[static_cast<size_t>(m)];
        const bool isGtr = (vel > 0.0f);
        const bool isHrm = !isGtr && harmActive[static_cast<size_t>(m)];

        if (isGtr) {
            const juce::Colour col = guitarLatch[static_cast<size_t>(m)] ? theme.iris : theme.sage;
            g.setColour(col);
            g.fillRect(br);
            g.setColour(theme.hairline);
            g.drawRect(br, 0.8f);
        } else if (isHrm) {
            g.setColour(theme.iris);
            g.fillRect(br);
            g.setColour(theme.hairline);
            g.drawRect(br, 0.8f);
        } else {
            g.setColour(theme.keyBlack);
            g.fillRect(br);
            if (theme.dark) {
                g.setColour(theme.hairline);
                g.drawRect(br, 0.7f);
            }
        }
    }

    // Single outer crisp 1px architectural hairline frame
    g.setColour(theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.0f);
}

void FretMIDIEditor::drawVoicesWaveformCanvas(juce::Graphics& g, juce::Rectangle<int> area) {
    auto frame = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(frame);

    const float tone    = *apvts.getRawParameterValue("synthTone");
    const float shimmer = *apvts.getRawParameterValue("synthShimmer");
    const float drive   = *apvts.getRawParameterValue("synthDrive");
    const float space   = *apvts.getRawParameterValue("synthSpace");

    const bool hasTape  = (cachedSynthMask & (1u << 0)) != 0u;
    const bool hasBowed = (cachedSynthMask & (1u << 1)) != 0u;
    const bool hasOrgan = (cachedSynthMask & (1u << 2)) != 0u;
    const bool hasBrass = (cachedSynthMask & (1u << 3)) != 0u;
    const bool hasGlass = (cachedSynthMask & (1u << 4)) != 0u;

    {
        juce::Graphics::ScopedSaveState ss(g);
        g.reduceClipRegion(frame.reduced(2.0f).toNearestInt());

        const float x0   = frame.getX() + 10.0f;
        const float w    = frame.getWidth() - 20.0f;
        const float midY = frame.getCentreY();
        const float ampH = frame.getHeight() * 0.36f;

        // Ultra-faint horizon gridline
        g.setColour(theme.gridLight);
        g.drawHorizontalLine(static_cast<int>(std::lround(midY)), frame.getX() + 2.0f, frame.getRight() - 2.0f);

        // Measure live wet-synth oscilloscope signal
        float synthPeak = 0.0f;
        for (float s : synthScopeBuf) synthPeak = std::max(synthPeak, std::abs(s));

        // 1. Subtle pale harmonic shadow contours (gives Guitarcatcher's sculptural multi-curve depth!)
        for (int shadow = 0; shadow < 2; ++shadow) {
            juce::Path gp;
            const int segs = 120;
            const float phaseOff = (shadow == 0) ? 0.55f : -0.70f;
            const float freqMul  = (shadow == 0) ? (hasGlass ? 3.0f : 2.0f) : (hasOrgan ? 1.0f : 1.5f);
            for (int i = 0; i <= segs; ++i) {
                const float u   = static_cast<float>(i) / static_cast<float>(segs);
                const float env = std::sin(u * juce::MathConstants<float>::pi);
                const float ph  = u * juce::MathConstants<float>::twoPi * freqMul + pulsePhase * 0.35f + phaseOff;
                float yv = std::sin(ph) * (0.28f + 0.25f * space)
                         + std::sin(ph * 2.0f + 0.4f) * (0.12f + 0.22f * shimmer);
                yv *= env * ampH;
                const float px = x0 + u * w;
                const float py = midY - yv;
                if (i == 0) gp.startNewSubPath(px, py);
                else gp.lineTo(px, py);
            }
            const juce::Colour shCol = (shadow == 0 && (hasGlass || shimmer > 0.45f))
                ? theme.iris.withAlpha(theme.dark ? 0.24f : 0.20f)
                : theme.sage.withAlpha(theme.dark ? 0.22f : 0.18f);
            g.setColour(shCol);
            g.strokePath(gp, juce::PathStrokeType(1.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }

        // 2. Primary Botanical-Sage Waveform: LIVE wet synth audio when playing, or living voice-stack harmonic wave!
        juce::Path mainWave;
        juce::Path mainFill;
        if (synthPeak > 0.003f) {
            int trig = 0;
            for (int i = 1; i < 160; ++i) {
                if (synthScopeBuf[static_cast<size_t>(i - 1)] <= 0.0f &&
                    synthScopeBuf[static_cast<size_t>(i)] > 0.0f) {
                    trig = i;
                    break;
                }
            }
            const int drawLen = std::min(300, FretMIDIProcessor::kScopeSize - trig);
            const float scale = std::min(1.0f / std::max(0.04f, synthPeak), 12.0f) * ampH * 0.96f;

            for (int i = 0; i < drawLen; ++i) {
                const float u  = static_cast<float>(i) / static_cast<float>(drawLen - 1);
                // Smooth tapered window at very edges so wave emerges gracefully from paper
                const float win = std::min(1.0f, std::min(u, 1.0f - u) * 10.0f);
                const float px  = x0 + u * w;
                const float sVal = synthScopeBuf[static_cast<size_t>(trig + i)] * scale * win;
                const float py  = midY - std::clamp(sVal, -ampH * 1.15f, ampH * 1.15f);
                if (i == 0) {
                    mainWave.startNewSubPath(px, py);
                    mainFill.startNewSubPath(px, midY);
                    mainFill.lineTo(px, py);
                } else {
                    mainWave.lineTo(px, py);
                    mainFill.lineTo(px, py);
                }
            }
            mainFill.lineTo(x0 + w, midY);
            mainFill.closeSubPath();
        } else {
            // Iconic living resting harmonic contour shaped directly by active voice stack + Tone/Drive/Shimmer!
            const int segs = 160;
            const float drift = pulsePhase * 0.42f;
            for (int i = 0; i <= segs; ++i) {
                const float u   = static_cast<float>(i) / static_cast<float>(segs);
                const float env = std::pow(std::sin(u * juce::MathConstants<float>::pi), 0.72f);
                const float t   = u * juce::MathConstants<float>::twoPi;
                float v = 0.0f;
                int cnt = 0;
                if (hasTape)  { v += 0.65f * std::sin(t * 1.5f + drift) + 0.25f * std::sin(t * 3.0f - drift * 0.5f); ++cnt; }
                if (hasBowed) { v += 0.55f * std::sin(t * 2.0f + drift * 0.7f) + 0.30f * std::cos(t * 4.0f + 0.4f); ++cnt; }
                if (hasOrgan) { v += 0.75f * std::sin(t * 1.0f + drift * 0.4f) + 0.22f * std::sin(t * 2.0f); ++cnt; }
                if (hasBrass) { v += 0.50f * std::sin(t * 2.0f + drift) + 0.28f * std::sin(t * 4.0f + drift) + 0.16f * std::sin(t * 6.0f); ++cnt; }
                if (hasGlass) { v += 0.42f * std::sin(t * 3.0f + drift * 1.2f) + 0.26f * std::sin(t * 5.0f - drift) + 0.18f * std::sin(t * 7.0f); ++cnt; }
                if (cnt == 0) {
                    v = 0.22f * std::sin(t * 1.5f + drift);
                } else {
                    v /= std::sqrt(static_cast<float>(cnt));
                }
                // Apply subtle visual response to Tone, Tape drive & Shimmer
                if (drive > 0.05f) v = std::tanh(v * (1.0f + 1.4f * drive)) / std::tanh(1.0f + 1.4f * drive);
                v += (0.14f * shimmer * tone) * std::sin(t * 6.0f + drift * 1.5f);
                const float px = x0 + u * w;
                const float py = midY - v * env * ampH * (0.55f + 0.35f * tone);
                if (i == 0) {
                    mainWave.startNewSubPath(px, py);
                    mainFill.startNewSubPath(px, midY);
                    mainFill.lineTo(px, py);
                } else {
                    mainWave.lineTo(px, py);
                    mainFill.lineTo(px, py);
                }
            }
            mainFill.lineTo(x0 + w, midY);
            mainFill.closeSubPath();
        }

        g.setColour(theme.sage.withAlpha(theme.dark ? 0.14f : 0.10f));
        g.fillPath(mainFill);
        g.setColour(theme.sage);
        g.strokePath(mainWave, juce::PathStrokeType(1.75f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    // Whisper-quiet bottom-right italic Baskerville active voice stack signature
    juce::String stackLabel;
    for (int i = 0; i < 5; ++i) {
        if ((cachedSynthMask & (1u << static_cast<unsigned>(i))) != 0u) {
            if (stackLabel.isNotEmpty()) stackLabel += " + ";
            stackLabel += kVoiceLabels[i];
        }
    }
    if (stackLabel.isEmpty()) stackLabel = "midi only";
    g.setColour(theme.inkMuted.withAlpha(0.75f));
    g.setFont(editorialSerif(10.0f, false, true));
    g.drawText(stackLabel, area.getX() + 10, area.getBottom() - 18, area.getWidth() - 18, 14,
               juce::Justification::centredRight);

    // Crisp 1px architectural hairline frame
    g.setColour(theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.0f);
}

void FretMIDIEditor::drawFretboard(juce::Graphics& g, juce::Rectangle<int> area) {
    const int hdrY = area.getY() - 18;
    g.setColour(theme.inkMuted);
    g.setFont(editorialSans(10.0f, false));
    g.drawText("fretboard", area.getX(), hdrY, 64, 15, juce::Justification::centredLeft);

    const int tuningIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 3);
    juce::String tuneStr;
    for (int s = 0; s < 6; ++s) {
        if (s > 0) tuneStr += " ";
        tuneStr += kTuningStringNames[tuningIdx][s];
    }
    g.setColour(theme.inkMuted.withAlpha(0.65f));
    g.setFont(editorialSans(9.0f, false));
    g.drawText(tuneStr, area.getX() + 68, hdrY, 150, 15, juce::Justification::centredLeft);

    // Right side: hex indicator + clickable `learn guitar` shortcut
    fretLearnClickRect = juce::Rectangle<int>(area.getRight() - 110, hdrY, 110, 15);
    g.setColour(cachedGuitarCalibrated ? theme.sage : theme.inkMuted);
    g.setFont(editorialSans(9.5f, cachedGuitarCalibrated));
    g.drawText(cachedGuitarCalibrated ? "guitar calibrated" : "learn my guitar (5s)",
               fretLearnClickRect, juce::Justification::centredRight);

    if (*apvts.getRawParameterValue("hexStringMpe") > 0.5f) {
        g.setColour(theme.inkMuted.withAlpha(0.70f));
        g.setFont(editorialSans(8.8f, false));
        g.drawText("hex ch 2-7", area.getRight() - 184, hdrY, 68, 15, juce::Justification::centredRight);
    }

    // Crisp pure-paper architectural 6-string fretboard frame
    auto frame = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(frame);

    const int nutX     = area.getX() + 34;
    const int rightX   = area.getRight() - 10;
    const int numFrets = 22;
    const int boardTop = area.getY() + 8;
    const int boardBot = area.getBottom() - 16;
    const int boardH   = boardBot - boardTop;
    const float fretW  = static_cast<float>(rightX - nutX) / static_cast<float>(numFrets);

    // Subtle recessed fretboard interior + frets
    g.setColour(theme.recessed.withAlpha(0.35f));
    g.fillRect(static_cast<float>(nutX), static_cast<float>(boardTop),
               static_cast<float>(rightX - nutX), static_cast<float>(boardH));

    for (int f = 0; f <= numFrets; ++f) {
        const float x = static_cast<float>(nutX) + static_cast<float>(f) * fretW;
        if (f == 0) {
            g.setColour(theme.ink);
            g.fillRect(x - 1.5f, static_cast<float>(boardTop), 3.0f, static_cast<float>(boardH));
        } else {
            g.setColour(theme.grid);
            g.drawLine(x, static_cast<float>(boardTop), x, static_cast<float>(boardBot), 0.9f);
        }
    }

    // Minimalist hollow architectural circle inlays + fret numbers
    static constexpr int kInlays[] = {3, 5, 7, 9, 12, 15, 17, 19, 21};
    for (int f : kInlays) {
        const float cx = static_cast<float>(nutX) + (static_cast<float>(f) - 0.5f) * fretW;
        const float cy = static_cast<float>(boardTop) + static_cast<float>(boardH) * 0.5f;
        g.setColour(theme.inkMuted.withAlpha(0.42f));
        if (f == 12) {
            g.drawEllipse(cx - 2.3f, cy - 13.0f, 4.6f, 4.6f, 0.9f);
            g.drawEllipse(cx - 2.3f, cy + 8.4f,  4.6f, 4.6f, 0.9f);
        } else {
            g.drawEllipse(cx - 2.3f, cy - 2.3f, 4.6f, 4.6f, 0.9f);
        }
        g.setColour(theme.inkMuted.withAlpha(0.75f));
        g.setFont(editorialSans(8.0f, false));
        g.drawText(juce::String(f), static_cast<int>(cx - 9.0f), boardBot + 1, 18, 12, juce::Justification::centred);
    }

    const bool preferHex = (*apvts.getRawParameterValue("hexStringMpe") > 0.5f) || (proc.getEngineArchVersion() >= 6);
    auto placed = solveSixStringFingering(cachedVoices, kTuningOpenMidi[tuningIdx], numFrets, preferHex);
    std::array<const PlacedFretNote*, 6> stringVoice{};
    for (const auto& pn : placed) stringVoice[static_cast<size_t>(pn.strIdx)] = &pn;

    float stringY[6];
    for (int s = 0; s < 6; ++s) {
        const int row = 5 - s;
        const float y = static_cast<float>(boardTop) + 6.5f +
                        static_cast<float>(row) * (static_cast<float>(boardH - 13) / 5.0f);
        stringY[s] = y;
        const auto* pn = stringVoice[static_cast<size_t>(s)];
        const bool lit = (pn != nullptr);

        g.setColour(lit ? theme.sage : theme.inkMuted);
        g.setFont(editorialSans(8.2f, lit));
        g.drawText(kTuningStringNames[tuningIdx][s], area.getX() + 4, static_cast<int>(y) - 5,
                   24, 10, juce::Justification::centredRight);

        const float thick = 0.70f + static_cast<float>(5 - s) * 0.19f;
        const float x0 = static_cast<float>(nutX);
        const float x1 = static_cast<float>(rightX);

        if (lit && !pn->voice.latched && std::abs(pn->voice.bendSemitones) > 0.12f) {
            const float fretX = (pn->fret == 0) ? (x0 + 4.0f) : (x0 + (static_cast<float>(pn->fret) - 0.5f) * fretW);
            const float dir = (s <= 1) ? 1.0f : -1.0f;
            const float dy  = dir * std::clamp(pn->voice.bendSemitones, -2.5f, 2.5f) * 3.0f;
            const float by  = std::clamp(y + dy, static_cast<float>(boardTop + 3), static_cast<float>(boardBot - 3));
            juce::Path p;
            p.startNewSubPath(x0, y);
            p.lineTo(std::max(x0, fretX - fretW * 0.45f), y + dy * 0.15f);
            p.quadraticTo(fretX, by, std::min(x1, fretX + fretW * 0.75f), by * 0.75f + y * 0.25f);
            p.lineTo(x1, y);
            g.setColour(theme.terracotta);
            g.strokePath(p, juce::PathStrokeType(thick + 0.35f));
        } else {
            g.setColour(lit ? (pn->voice.latched ? theme.iris : theme.sage) : theme.inkMuted.withAlpha(0.45f));
            g.drawLine(x0, y, x1, y, lit ? (thick + 0.35f) : thick);
        }
    }

    // Crisp editorial note capsules on active frets
    for (const auto& pn : placed) {
        const auto& v = pn.voice;
        const float cx = (pn.fret == 0) ? (static_cast<float>(nutX) + 12.0f)
                                        : (static_cast<float>(nutX) + (static_cast<float>(pn.fret) - 0.5f) * fretW);
        float cy = stringY[pn.strIdx];
        if (!v.latched && std::abs(v.bendSemitones) > 0.12f) {
            const float dir = (pn.strIdx <= 1) ? 1.0f : -1.0f;
            cy = std::clamp(cy + dir * std::clamp(v.bendSemitones, -2.5f, 2.5f) * 3.0f,
                            static_cast<float>(boardTop + 6), static_cast<float>(boardBot - 6));
        }
        const juce::Colour col = v.latched ? theme.iris
                                           : (std::abs(v.bendSemitones) > 0.16f ? theme.terracotta : theme.sage);
        auto cap = juce::Rectangle<float>(cx - 12.0f, cy - 6.0f, 24.0f, 12.0f);
        g.setColour(col);
        g.fillRoundedRectangle(cap, 6.0f);
        g.setColour(theme.bg);
        g.setFont(editorialSans(7.8f, true));
        g.drawText(midiToNoteName(v.midiNote), cap.toNearestInt(), juce::Justification::centred);
    }

    g.setColour(theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.0f);
}

void FretMIDIEditor::drawProTuner(juce::Graphics& g, juce::Rectangle<int> area) {
    const bool det    = cachedTuner.detected;
    const float cents = cachedTuner.cents;
    const bool inTune = det && (std::abs(cents) <= 3.0f);
    const juce::Colour col = !det ? theme.inkMuted : (inTune ? theme.sage : theme.terracotta);

    auto frame = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(frame);

    // Quiet top bar
    g.setColour(theme.inkMuted);
    g.setFont(editorialSans(9.2f, false));
    g.drawText("chromatic tuner  A4 = 440 Hz", area.getX() + 12, area.getY() + 7, 190, 14, juce::Justification::centredLeft);

    g.setColour(theme.terracotta);
    g.setFont(editorialSerif(9.5f, false, true));
    g.drawText("midi muted", area.getRight() - 90, area.getY() + 7, 78, 14, juce::Justification::centredRight);

    // Large editorial Baskerville serif note readout in center
    const int cx = area.getCentreX();
    g.setColour(det ? (inTune ? theme.sage : theme.ink) : theme.inkMuted.withAlpha(0.45f));
    g.setFont(editorialSerif(42.0f, true, false));
    g.drawText(det ? midiToNoteName(cachedTuner.midiNote) : "--",
               cx - 65, area.getY() + 26, 130, 48, juce::Justification::centred);

    if (det) {
        const juce::String info = juce::String::formatted("%.1f Hz   ", cachedTuner.freqHz)
                                + (inTune ? "in tune" : juce::String::formatted("%+.1f ct", cents));
        g.setColour(col);
        g.setFont(editorialSans(10.0f, inTune));
        g.drawText(info, cx - 100, area.getY() + 74, 200, 15, juce::Justification::centred);
    } else {
        g.setColour(theme.inkMuted.withAlpha(0.75f));
        g.setFont(editorialSerif(12.0f, false, true));
        g.drawText("pluck any open string...", cx - 100, area.getY() + 74, 200, 16, juce::Justification::centred);
    }

    // Minimal editorial horizontal cents hairline scale with sage sweet spot center
    const float sx0 = static_cast<float>(area.getX() + 34);
    const float sx1 = static_cast<float>(area.getRight() - 34);
    const float sw  = sx1 - sx0;
    const float smid = 0.5f * (sx0 + sx1);
    const float sy  = static_cast<float>(area.getY() + 106);

    const float sweetHalf = (3.5f / 50.0f) * (sw * 0.5f);
    g.setColour(theme.sageWash.withAlpha(inTune ? 0.95f : 0.65f));
    g.fillRect(smid - sweetHalf, sy - 7.0f, sweetHalf * 2.0f, 14.0f);

    g.setColour(theme.hairline);
    g.drawLine(sx0, sy, sx1, sy, 1.0f);

    static constexpr int kTicks[7] = {-50, -25, -10, 0, 10, 25, 50};
    for (int tv : kTicks) {
        const float tx = smid + (static_cast<float>(tv) / 50.0f) * (sw * 0.5f);
        g.setColour(tv == 0 ? theme.sage : theme.inkMuted.withAlpha(0.55f));
        g.drawLine(tx, sy - (tv == 0 ? 7.0f : 4.0f), tx, sy + (tv == 0 ? 7.0f : 4.0f), tv == 0 ? 1.5f : 0.9f);
        g.setFont(editorialSans(8.0f, tv == 0));
        const juce::String lbl = (tv == 0) ? "0" : ((tv > 0 ? "+" : "") + juce::String(tv));
        g.drawText(lbl, static_cast<int>(tx - 14.0f), static_cast<int>(sy + 8.0f), 28, 11, juce::Justification::centred);
    }

    if (det) {
        const float nx = smid + std::clamp(cents / 50.0f, -1.0f, 1.0f) * (sw * 0.5f);
        juce::Path needle;
        needle.startNewSubPath(nx, sy - 9.0f);
        needle.lineTo(nx + 5.0f, sy);
        needle.lineTo(nx, sy + 9.0f);
        needle.lineTo(nx - 5.0f, sy);
        needle.closeSubPath();
        g.setColour(col);
        g.fillPath(needle);
    }

    // 6 Minimal open-string reference boxes along bottom
    const int tIdx = std::clamp(cachedTuningIdx, 0, 3);
    int nearestStr = -1;
    if (det) {
        int bestD = 999;
        for (int s = 0; s < 6; ++s) {
            const int d = std::abs(cachedTuner.midiNote - kTuningOpenMidi[tIdx][s]);
            if (d < bestD) { bestD = d; nearestStr = s; }
        }
        if (bestD > 2) nearestStr = -1;
    }
    const int cellW = 54;
    const int rowX = cx - (6 * cellW) / 2;
    const int rowY = area.getBottom() - 30;
    for (int s = 0; s < 6; ++s) {
        auto cr = juce::Rectangle<float>(static_cast<float>(rowX + s * cellW), static_cast<float>(rowY),
                                         static_cast<float>(cellW + (s < 5 ? 1 : 0)), 21.0f);
        const bool isT = (s == nearestStr);
        g.setColour(isT ? (inTune ? theme.sage : theme.ink) : theme.panel);
        g.fillRect(cr);
        g.setColour(theme.hairline);
        g.drawRect(cr.reduced(0.5f), 1.0f);
        g.setColour(isT ? theme.bg : theme.inkMuted);
        g.setFont(editorialSans(9.5f, isT));
        g.drawText(kTuningStringNames[tIdx][s], cr.toNearestInt(), juce::Justification::centred);
    }

    g.setColour(inTune ? theme.sage : theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.0f);
}

void FretMIDIEditor::drawLearnGuitarWizard(juce::Graphics& g, juce::Rectangle<int> area) {
    const int curStr     = std::clamp(cachedLearn.currentString, 0, 5);
    const bool capturing = (cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::Capturing);
    const bool cooldown  = (cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::NextCooldown);

    auto frame = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(frame);

    g.setColour(theme.ink);
    g.setFont(editorialSerif(12.5f, true, false));
    g.drawText("learn my guitar", area.getX() + 14, area.getY() + 8, 160, 16, juce::Justification::centredLeft);

    g.setColour(theme.inkMuted);
    g.setFont(editorialSans(9.0f, false));
    g.drawText("5-second pickup fingerprint (midi muted)", area.getX() + 124, area.getY() + 9, 210, 14,
               juce::Justification::centredLeft);

    static constexpr const char* kStrNames[6] = {"E2", "A2", "D3", "G3", "B3", "E4"};
    const int gap = 8;
    const int cardW = (area.getWidth() - 28 - 5 * gap) / 6;
    const int cardY = area.getY() + 34;
    const int cardH = 74;

    for (int s = 0; s < 6; ++s) {
        const bool done  = ((cachedLearn.capturedMask & (1 << s)) != 0);
        const bool isCur = (s == curStr) && !done;
        auto cr = juce::Rectangle<float>(static_cast<float>(area.getX() + 14 + s * (cardW + gap)),
                                         static_cast<float>(cardY),
                                         static_cast<float>(cardW), static_cast<float>(cardH));
        g.setColour(done ? theme.sageWash : (isCur ? theme.recessed : theme.panel));
        g.fillRect(cr);
        g.setColour(done ? theme.sage : (isCur ? theme.ink : theme.grid));
        g.drawRect(cr, isCur ? 1.3f : 1.0f);

        g.setColour(done ? theme.sage : (isCur ? theme.ink : theme.inkMuted));
        g.setFont(editorialSerif(19.0f, true, false));
        g.drawText(kStrNames[s], cr.toNearestInt().withHeight(36).translated(0, 8), juce::Justification::centred);

        auto bar = juce::Rectangle<float>(cr.getX() + 8.0f, cr.getBottom() - 16.0f, cr.getWidth() - 16.0f, 6.0f);
        if (done) {
            g.setColour(theme.sage);
            g.setFont(editorialSans(8.5f, true));
            g.drawText("done", cr.toNearestInt().withTrimmedTop(46), juce::Justification::centred);
        } else if (isCur) {
            g.setColour(theme.grid);
            g.fillRect(bar);
            const float frac = capturing ? std::clamp(cachedLearn.progress, 0.08f, 1.0f)
                                         : (0.14f + 0.08f * (0.5f + 0.5f * std::sin(pulsePhase * 2.5f)));
            g.setColour(theme.sage);
            g.fillRect(bar.withWidth(bar.getWidth() * frac));
        } else {
            g.setColour(theme.inkMuted.withAlpha(0.5f));
            g.setFont(editorialSans(8.2f, false));
            g.drawText("wait", cr.toNearestInt().withTrimmedTop(46), juce::Justification::centred);
        }
    }

    juce::String prompt = cooldown
        ? "let the string quiet slightly, then pluck the next string..."
        : (capturing
               ? ("hold open " + juce::String(kStrNames[curStr]) + " ringing cleanly...")
               : ("step " + juce::String(curStr + 1) + " of 6: pluck open " + juce::String(kStrNames[curStr]) + " once"));

    g.setColour(theme.ink);
    g.setFont(editorialSerif(12.0f, false, true));
    g.drawText(prompt, area.getX() + 14, area.getBottom() - 44, area.getWidth() - 120, 18,
               juce::Justification::centredLeft);

    const juce::String sub = cachedLearn.hasDetectedPitch
        ? ("hearing " + midiToNoteName(cachedLearn.detectedMidi))
        : "saved automatically across sessions";
    g.setColour(theme.inkMuted);
    g.setFont(editorialSans(9.2f, false));
    g.drawText(sub, area.getX() + 14, area.getBottom() - 24, area.getWidth() - 120, 14,
               juce::Justification::centredLeft);

    g.setColour(theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.0f);
}

void FretMIDIEditor::drawCalibrationBanner(juce::Graphics& g, juce::Rectangle<int> area) {
    const bool phaseA = (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor);
    const juce::Colour col = phaseA ? theme.sage : theme.terracotta;
    auto r = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(r);
    g.setColour(col);
    g.drawRect(r, 1.0f);

    g.setFont(editorialSans(9.0f, true));
    g.drawText(phaseA ? "levels 1/2: hands off strings (hum floor)"
                      : "levels 2/2: play a firm chord and a soft note",
               area.getX() + 8, area.getY() + 3, area.getWidth() - 72, 13, juce::Justification::centredLeft);
    g.setColour(theme.ink);
    g.drawText(juce::String::formatted("%.1f dB", cachedCal.liveRawDb),
               area.getRight() - 62, area.getY() + 3, 54, 13, juce::Justification::centredRight);

    auto bar = juce::Rectangle<float>(r.getX() + 8.0f, r.getBottom() - 10.0f, r.getWidth() - 16.0f, 5.0f);
    g.setColour(theme.grid);
    g.fillRect(bar);
    g.setColour(col);
    g.fillRect(bar.withWidth(bar.getWidth() * std::clamp(cachedCal.totalProgress, 0.03f, 1.0f)));
}

void FretMIDIEditor::drawSettingsBackdrop(juce::Graphics& g, juce::Rectangle<int> area) {
    // Crisp 3-column architectural settings grid inside Lower Stage
    const int y0 = area.getY();
    const int y1 = area.getBottom();

    g.setColour(theme.grid);
    g.drawVerticalLine(280, static_cast<float>(y0), static_cast<float>(y1));
    g.drawVerticalLine(552, static_cast<float>(y0), static_cast<float>(y1));

    auto drawHeading = [&](int x, int y, int w, const char* txt) {
        g.setColour(theme.inkMuted);
        g.setFont(editorialSans(9.2f, true));
        g.drawText(txt, x, y, w, 13, juce::Justification::centredLeft);
    };

    // Col 1 (x = 24..268)
    drawHeading(24, y0,       120, "input profile");
    drawHeading(24, y0 + 50,  120, "acoustic safety");
    drawHeading(24, y0 + 100, 120, "engine latency");
    drawHeading(24, y0 + 150, 120, "octave transpose");
    drawHeading(24, y0 + 200, 120, "velocity curve");
    drawHeading(24, y0 + 248, 120, "utilities");

    // Col 2 (x = 294..538)
    drawHeading(294, y0,       116, "play mode");
    drawHeading(418, y0,       116, "lowest note");
    drawHeading(294, y0 + 50,  116, "neck split");
    drawHeading(418, y0 + 50,  116, "bend style");
    drawHeading(294, y0 + 100, 116, "bend range");
    drawHeading(418, y0 + 100, 116, "pitch stability");
    drawHeading(294, y0 + 150, 116, "scale lock");
    drawHeading(418, y0 + 150, 116, "scale key");
    drawHeading(294, y0 + 200, 116, "mpe pressure");
    drawHeading(418, y0 + 200, 116, "sub-bass");

    // Col 3 (x = 566..816)
    drawHeading(566, y0,       116, "midi channel");
    drawHeading(566, y0 + 56,  180, "mpe & expression");
    drawHeading(566, y0 + 144, 180, "virtual hex string matrix");

    // Bottom right live status whisper line
    const bool mpeLive = proc.isVirtualMidiActive();
    const juce::String status = (mpeLive ? "CoreMIDI MPE Out active" : "VST3 MIDI")
                              + juce::String::formatted("  |  %.0f%% CPU", cachedCpu);
    g.setColour(theme.inkMuted);
    g.setFont(editorialSans(8.8f, false));
    g.drawText(status, 566, y1 - 14, 250, 13, juce::Justification::centredLeft);
}

// ============================================================================
// Responsive Layout (Zero Overlaps, Clean Symmetric 24px Gallery Margins)
// ============================================================================
void FretMIDIEditor::resized() {
    // Header (y = 0..48)
    presetBar.setBounds(232, 10, 336, 28);
    recButton.setBounds(574, 10, 28, 28);
    saveMidiButton.setBounds(606, 10, 28, 28);
    themeButton.setBounds(722, 12, 24, 24);
    settingsButton.setBounds(752, 10, 64, 28);

    // Upper Hero Stage (y = 58..248)
    inputDial.setBounds(26, 90, 72, 72);
    tunerButton.setBounds(28, 172, 68, 20);
    learnLinkButton.setBounds(28, 196, 68, 18);

    sweetMeterRect = juce::Rectangle<int>(108, 62, 62, 182);
    heroCanvasRect = juce::Rectangle<int>(178, 62, 464, 168);

    // Clickable Auto-Detected Key cleanly tucked to the left of ChordLab label (ZERO overlap with right note tags!)
    detectedKeyButton.setBounds(heroCanvasRect.getRight() - 156, heroCanvasRect.getY() + 11, 56, 17);

    // Learn Guitar inline wizard actions inside bottom-right of hero canvas
    learnSkipButton.setBounds(heroCanvasRect.getRight() - 102, heroCanvasRect.getBottom() - 32, 42, 20);
    learnResetButton.setBounds(heroCanvasRect.getRight() - 54, heroCanvasRect.getBottom() - 32, 44, 20);

    // Optional Flush Piano Keyboard directly sharing Hero Canvas bottom 1px hairline
    int canvasBottom = heroCanvasRect.getBottom();
    if (showPiano) {
        pianoRect = juce::Rectangle<int>(heroCanvasRect.getX(), heroCanvasRect.getBottom() - 1,
                                         heroCanvasRect.getWidth(), 39);
        canvasBottom = pianoRect.getBottom();
    } else {
        pianoRect = {};
    }

    // Whisper-quiet `keys` and `fret` links directly under center canvas
    const int microY = canvasBottom + 4;
    keysToggleButton.setBounds(heroCanvasRect.getX(), microY, 34, 17);
    fretToggleButton.setBounds(heroCanvasRect.getX() + 42, microY, 32, 17);

    // Right Hero Column: `mix` and `harm` circular hairline dials + `synth / blend` + `hold`
    mixDial.setBounds(656, 90, 72, 72);
    harmDial.setBounds(744, 90, 72, 72);
    monitorSynthButton.setBounds(686, 178, 44, 19);
    monitorBlendButton.setBounds(742, 178, 44, 19);
    holdButton.setBounds(700, 202, 72, 18);

    int cursorY = microY + 28;  // 262 in default clean view

    // Optional Expandable Gallery 6-String Fretboard Drawer
    if (showFretboard) {
        fretboardRect = juce::Rectangle<int>(24, cursorY + 22, getWidth() - 48, 98);
        cursorY = fretboardRect.getBottom() + 12;
    } else {
        fretboardRect = {};
    }

    lowerDividerY = cursorY;
    lowerTopY     = lowerDividerY + 14;

    if (!showSettings) {
        // Lower-Left: 5 Inline Stackable Voice Toggles + Prominent Real-Time Waveform Canvas
        const int vWidths[5] = {46, 52, 50, 48, 46};
        int vx = 414;
        for (int i = 4; i >= 0; --i) {
            vx -= vWidths[i];
            voiceToggles[static_cast<size_t>(i)].setBounds(vx, lowerTopY - 2, vWidths[i], 22);
            vx -= 6;
        }

        voicesCanvasRect = juce::Rectangle<int>(24, lowerTopY + 24, 390, 166);

        // Lower-Left Compact Harmonizer Strip
        const int harmTop = voicesCanvasRect.getBottom() + 12;
        harmModeBox.setBounds(102, harmTop, 114, 22);
        harmKeyBox.setBounds(222, harmTop, 50, 22);
        harmScaleBox.setBounds(278, harmTop, 84, 22);
        harmSnapButton.setBounds(368, harmTop, 46, 22);

        // Seamless 8-Cell Architectural Hairline Interval Grid (zero gaps!)
        const int cellY = harmTop + 30;
        const int cellH = 38;
        const int totalW = 390;
        for (int i = 0; i < 8; ++i) {
            const int x0 = 24 + (i * totalW) / 8;
            const int x1 = 24 + ((i + 1) * totalW) / 8;
            // Overlap adjacent 1px borders by 1px so dividers stay razor-crisp 1px!
            harmIntervalCells[static_cast<size_t>(i)].setBounds(x0, cellY, (x1 - x0) + (i < 7 ? 1 : 0), cellH);
        }

        // Lower-Right: 2x3 PERFECT 114x114 SQUARE Generative Graphic-Art Pads
        const int padX[3] = {446, 574, 702};
        const int padY[2] = {lowerTopY, lowerTopY + 150};
        const int padW = 114;
        const int padH = 132;  // 18px header + 114px exact square art frame!

        feelPad.setBounds(padX[0], padY[0], padW, padH);
        tonePad.setBounds(padX[1], padY[0], padW, padH);
        shimmerPad.setBounds(padX[2], padY[0], padW, padH);

        tapePad.setBounds(padX[0], padY[1], padW, padH);
        gatePad.setBounds(padX[1], padY[1], padW, padH);
        spacePad.setBounds(padX[2], padY[1], padW, padH);
    } else {
        // Clean 3-Column Architectural Settings Panel (replaces lower stage in-place)
        settingsAreaRect = juce::Rectangle<int>(24, lowerTopY, getWidth() - 48, 286);
        const int y0 = settingsAreaRect.getY();

        auto placeJoinedBar = [](auto& arr, int count, int x, int y, int totalW, int h) {
            for (int i = 0; i < count; ++i) {
                const int cx0 = x + (i * totalW) / count;
                const int cx1 = x + ((i + 1) * totalW) / count;
                arr[static_cast<size_t>(i)].setBounds(cx0, y, (cx1 - cx0) + (i < count - 1 ? 1 : 0), h);
            }
        };

        // Col 1 (x = 24..266, w = 242)
        placeJoinedBar(profileCells, 3, 24, y0 + 16, 242, 24);
        speakerSafeButton.setBounds(24, y0 + 66, 242, 24);
        liveModeButton.setBounds(24, y0 + 116, 122, 24);
        studioModeButton.setBounds(145, y0 + 116, 121, 24);
        placeJoinedBar(octaveCells, 5, 24, y0 + 166, 242, 24);
        placeJoinedBar(velocityCells, 4, 24, y0 + 216, 242, 24);

        const bool hasAudioBtn = fretmidi::standalone::isAvailable();
        if (hasAudioBtn) {
            settingsLearnButton.setBounds(24,  y0 + 263, 74, 23);
            autoLevelsButton.setBounds(102,    y0 + 263, 66, 23);
            audioSetupButton.setBounds(172,    y0 + 263, 46, 23);
            panicButton.setBounds(222,         y0 + 263, 44, 23);
        } else {
            settingsLearnButton.setBounds(24,  y0 + 263, 84, 23);
            autoLevelsButton.setBounds(112,    y0 + 263, 82, 23);
            panicButton.setBounds(198,         y0 + 263, 68, 23);
        }

        // Col 2 (x = 294..538, two columns of 116px + 8px gap = 240px)
        modeBox.setBounds(294, y0 + 16, 116, 24);
        tuningBox.setBounds(418, y0 + 16, 116, 24);
        splitZoneBox.setBounds(294, y0 + 66, 116, 24);
        bendModeBox.setBounds(418, y0 + 66, 116, 24);
        bendRangeBox.setBounds(294, y0 + 116, 116, 24);
        deadzoneBox.setBounds(418, y0 + 116, 116, 24);
        scaleTypeBox.setBounds(294, y0 + 166, 116, 24);
        scaleRootBox.setBounds(418, y0 + 166, 116, 24);
        pressureModeBox.setBounds(294, y0 + 216, 116, 24);
        bassOctButton.setBounds(418, y0 + 216, 116, 24);

        // Col 3 (x = 566..816, w = 250)
        midiChannelBox.setBounds(566, y0 + 16, 116, 24);
        timbreButton.setBounds(566, y0 + 73, 120, 22);
        hexMpeButton.setBounds(692, y0 + 73, 120, 22);
        virtualMpeButton.setBounds(566, y0 + 101, 160, 22);

        // 2x3 Virtual Hex String Matrix + Bass/Pad Split button
        for (int s = 0; s < 6; ++s) {
            const int col = s % 3;
            const int row = s / 3;
            const int sx0 = 566 + (col * 250) / 3;
            const int sx1 = 566 + ((col + 1) * 250) / 3;
            stringModeCells[static_cast<size_t>(s)].setBounds(
                sx0, y0 + 162 + row * 25, (sx1 - sx0) + (col < 2 ? 1 : 0), 26);
        }
        bassPadSplitButton.setBounds(566, y0 + 220, 120, 24);
    }
}

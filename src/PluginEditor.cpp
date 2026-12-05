#include "PluginEditor.h"
#include "StandaloneBridge.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

// Guaranteed installed macOS Swiss/Industrial hardware typography (Helvetica Neue + Menlo tabular monospace)
juce::Font teSans(float pt, bool bold = false) {
    auto opts = juce::FontOptions("Helvetica Neue", pt, juce::Font::plain);
    opts = opts.withStyle(bold ? "Bold" : "Regular");
    return juce::Font(opts);
}

juce::Font teMedium(float pt) {
    auto opts = juce::FontOptions("Helvetica Neue", pt, juce::Font::plain).withStyle("Medium");
    return juce::Font(opts);
}

juce::Font teMono(float pt, bool bold = false) {
    auto opts = juce::FontOptions("Menlo", pt, juce::Font::plain);
    opts = opts.withStyle(bold ? "Bold" : "Regular");
    return juce::Font(opts);
}

float measureTextWidth(const juce::Font& f, const juce::String& text) {
    juce::GlyphArrangement ga;
    ga.addLineOfText(f, text, 0.0f, 0.0f);
    return ga.getBoundingBox(0, -1, true).getWidth();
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

constexpr int kNumPresets = 8;
const char* kPresetNames[kNumPresets] = {
    "tape deck",
    "still water",
    "warm organ",
    "velvet ninth",
    "brass horizon",
    "open air",
    "vocal choir",
    "vocal bloom"
};

const char* kSynthParamIds[5] = {
    "synthMkgee", "synthSigur", "synthSubOrgan", "synthVangelis", "synthGlassChoir"
};

const char* kVoiceLabels[5] = {
    "tape", "bowed", "organ", "brass", "glass"
};

const char* kVoiceTips[5] = {
    "tape: warm woody transient decaying into a sustaining cassette tape electric bed.",
    "bowed: expressive 3-voice chamber string ensemble, soft rosin breath, and octave swell.",
    "organ: full-sustain locked sub-octave foundation with warm filtered drawbar harmonics.",
    "brass: detuned three-oscillator analog poly swell with resonant filter contour and drift.",
    "glass: bandlimited sustaining 3-formant human choir paired with crystalline glass bells."
};

// 10 front-panel harmony interval buttons mapped to MidiHarmonizer's 10-bit bitmask
const char* kHarmIntervalLabels[10] = {"-12", "-7", "-6", "-5", "-3", "+3", "+5", "+7", "+12", "+14"};
constexpr uint16_t kHarmIntervalBits[10] = {
    fretmidi::MidiHarmonizer::IntervalSubOct,
    fretmidi::MidiHarmonizer::IntervalSub5th,
    fretmidi::MidiHarmonizer::IntervalSub6th,
    fretmidi::MidiHarmonizer::IntervalSub4th,
    fretmidi::MidiHarmonizer::IntervalSub3rd,
    fretmidi::MidiHarmonizer::IntervalThird,
    fretmidi::MidiHarmonizer::IntervalFourth,
    fretmidi::MidiHarmonizer::IntervalFifth,
    fretmidi::MidiHarmonizer::IntervalOctUp,
    fretmidi::MidiHarmonizer::IntervalNinth
};
const char* kHarmIntervalTips[10] = {
    "Sub-octave (-12 st): deep foundation one octave below every played or sung note.",
    "Lower fifth (-7 st / diatonic): warm baritone fifth below.",
    "Lower sixth (-6th in key): rich close vocal choir harmony below lead.",
    "Lower fourth (-5 st / diatonic): inverted fourth anchor below.",
    "Lower third (-3rd in key): warm close harmony third below your lead melody.",
    "Upper third (+3rd in key): lush diatonic harmony third above.",
    "Upper fourth (+4th in key): open ambient suspended fourth above.",
    "Upper fifth (+5th in key): soaring open fifth above.",
    "Octave halo (+12 st): radiant octave-up crystalline shimmer.",
    "Velvet ninth (+14 st / oct+2nd in key): airy ambient ninth extension."
};

const char* kOctaveLabels[5]   = {"-2", "-1", "0", "+1", "+2"};
const char* kVelocityLabels[4] = {"Natural", "Express", "Punchy", "Fixed"};
const char* kProfileLabels[3]  = {"Electric", "Drive", "Acoustic"};
const char* kKeyNames[12]      = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};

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
constexpr int kBaseHeight  = 494;

}  // namespace

// ============================================================================
// EditorialTheme: Teenage Engineering Field Bone x Archival Press (+ Field Black)
// ============================================================================
EditorialTheme EditorialTheme::make(bool darkMode) {
    EditorialTheme t{};
    t.dark = darkMode;
    if (!darkMode) {
        t.bg            = juce::Colour(0xfff3f2ed);  // Matte bone aluminum chassis
        t.bay           = juce::Colour(0xffe9e7e0);  // Machined recessed control bay
        t.panel         = juce::Colour(0xffffffff);  // Crisp recessed e-ink instrument screen
        t.recessed      = juce::Colour(0xffeceae3);
        t.ink           = juce::Colour(0xff1a1917);  // Matte carbon silkscreen
        t.inkMuted      = juce::Colour(0xff6b6962);  // Technical graphite
        t.hairline      = juce::Colour(0xff1e1d1b);  // Crisp hardware bezel
        t.grid          = juce::Colour(0xffdcdbd4);
        t.gridLight     = juce::Colour(0xffebeae4);

        t.sage          = juce::Colour(0xff2a8c62);  // Field Sage
        t.sageWash      = juce::Colour(0xffd6ede2);
        t.cobalt        = juce::Colour(0xff3562dc);  // Signal Cobalt
        t.cobaltWash    = juce::Colour(0xffdce5fc);
        t.ochre         = juce::Colour(0xffd49428);  // Ochre Amber
        t.ochreWash     = juce::Colour(0xfffceccc);
        t.vermilion     = juce::Colour(0xffe8502a);  // TE Vermilion Orange
        t.vermilionWash = juce::Colour(0xfffce4dc);
        t.iris          = juce::Colour(0xff7c64c8);  // Soft Iris
        t.irisWash      = juce::Colour(0xffe8e2fa);

        t.keyWhite      = juce::Colour(0xffffffff);
        t.keyBlack      = juce::Colour(0xff1e1d1b);
        t.keyDivider    = juce::Colour(0xff1e1d1b);
    } else {
        t.bg            = juce::Colour(0xff111110);  // Field Black anodized chassis
        t.bay           = juce::Colour(0xff1a1a18);  // Machined dark bay
        t.panel         = juce::Colour(0xff151513);  // Dark OLED screen interior
        t.recessed      = juce::Colour(0xff21211e);
        t.ink           = juce::Colour(0xfff2f0ea);
        t.inkMuted      = juce::Colour(0xff8c897f);
        t.hairline      = juce::Colour(0xff3f3e38);
        t.grid          = juce::Colour(0xff292824);
        t.gridLight     = juce::Colour(0xff1f1e1b);

        t.sage          = juce::Colour(0xff49b584);
        t.sageWash      = juce::Colour(0xff1b3529);
        t.cobalt        = juce::Colour(0xff5c85f2);
        t.cobaltWash    = juce::Colour(0xff1d2742);
        t.ochre         = juce::Colour(0xffe8af4a);
        t.ochreWash     = juce::Colour(0xff382c18);
        t.vermilion     = juce::Colour(0xfff26542);
        t.vermilionWash = juce::Colour(0xff3a2019);
        t.iris          = juce::Colour(0xffa18ce0);
        t.irisWash      = juce::Colour(0xff29233b);

        t.keyWhite      = juce::Colour(0xff1d1c1a);
        t.keyBlack      = juce::Colour(0xff0b0b0a);
        t.keyDivider    = juce::Colour(0xff3f3e38);
    }
    return t;
}

// ============================================================================
// FretMIDILookAndFeel (TE Industrial Hairline Hardware Controls)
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

void FretMIDILookAndFeel::drawLinearSlider(juce::Graphics& g, int /*x*/, int /*y*/, int /*width*/, int /*height*/,
                                           float /*sliderPos*/, float /*minSliderPos*/, float /*maxSliderPos*/,
                                           juce::Slider::SliderStyle /*style*/, juce::Slider& slider) {
    auto b = slider.getLocalBounds().toFloat().reduced(0.5f, 1.5f);
    const bool hover = slider.isMouseOverOrDragging();
    const float frac = static_cast<float>(std::clamp(slider.valueToProportionOfLength(slider.getValue()), 0.0, 1.0));

    g.setColour(theme.panel);
    g.fillRect(b);

    const float fillW = (b.getWidth() - 2.0f) * frac;
    if (fillW > 1.0f) {
        g.setColour(theme.sageWash);
        g.fillRect(b.getX() + 1.0f, b.getY() + 1.0f, fillW, b.getHeight() - 2.0f);
        g.setColour(theme.sage);
        g.fillRect(b.getX() + 1.0f, b.getBottom() - 3.0f, fillW, 2.0f);
    }

    // Precision TE thumb hairline
    const float tx = b.getX() + 1.0f + fillW;
    g.setColour(theme.ink);
    g.drawLine(tx, b.getY() + 2.0f, tx, b.getBottom() - 2.0f, 1.8f);

    g.setColour(hover ? theme.ink : theme.hairline);
    g.drawRect(b, 1.0f);
}

void FretMIDILookAndFeel::drawComboBox(juce::Graphics& g, int width, int height, bool isButtonDown,
                                       int /*buttonX*/, int /*buttonY*/, int /*buttonW*/, int /*buttonH*/,
                                       juce::ComboBox& box) {
    auto bounds = juce::Rectangle<float>(0.5f, 0.5f, static_cast<float>(width) - 1.0f,
                                         static_cast<float>(height) - 1.0f);
    const bool hover = box.isMouseOver() || isButtonDown;
    g.setColour(hover ? theme.recessed : theme.panel);
    g.fillRect(bounds);
    g.setColour(hover ? theme.ink : theme.hairline.withAlpha(0.85f));
    g.drawRect(bounds, 1.0f);

    juce::Path chev;
    const float cx = static_cast<float>(width) - 9.5f;
    const float cy = static_cast<float>(height) * 0.5f;
    chev.startNewSubPath(cx - 2.6f, cy - 1.2f);
    chev.lineTo(cx, cy + 1.7f);
    chev.lineTo(cx + 2.6f, cy - 1.2f);
    g.setColour(hover ? theme.ink : theme.inkMuted);
    g.strokePath(chev, juce::PathStrokeType(1.15f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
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
        g.setColour(theme.vermilion);
        g.fillEllipse(static_cast<float>(area.getX() + 8), static_cast<float>(area.getCentreY()) - 2.5f, 5.0f, 5.0f);
    }
    g.setColour(isActive ? theme.ink : theme.inkMuted);
    g.setFont(teSans(10.8f, isTicked));
    g.drawText(text, area.withTrimmedLeft(20).withTrimmedRight(8), juce::Justification::centredLeft, true);
}

void FretMIDILookAndFeel::drawToggleButton(juce::Graphics& g, juce::ToggleButton& button,
                                           bool shouldDrawButtonAsHighlighted,
                                           bool /*shouldDrawButtonAsDown*/) {
    const bool on = button.isEnabled() && button.getToggleState();
    const float h = static_cast<float>(button.getHeight());
    const float boxS = 11.5f;
    const float boxX = 2.0f;
    const float boxY = (h - boxS) * 0.5f;

    auto boxRect = juce::Rectangle<float>(boxX, boxY, boxS, boxS);
    g.setColour(on ? theme.ink : theme.panel);
    g.fillRect(boxRect);
    g.setColour(shouldDrawButtonAsHighlighted ? theme.ink : theme.hairline);
    g.drawRect(boxRect, 1.0f);

    if (on) {
        g.setColour(theme.vermilion);
        g.fillRect(boxRect.reduced(3.0f));
    }

    g.setColour(button.isEnabled() ? (on ? theme.ink : theme.inkMuted) : theme.inkMuted.withAlpha(0.45f));
    g.setFont(teSans(10.2f, on));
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
            const juce::Colour cols[5] = {theme.vermilion, theme.sage, theme.ochre, theme.cobalt, theme.iris};
            const juce::Colour acc = cols[std::clamp(accentIdx, 0, 4)];
            const float cx = bounds.getCentreX();
            const float tw = std::min(bounds.getWidth() - 4.0f,
                                      measureTextWidth(teSans(10.2f, true), button.getButtonText()) + 6.0f);
            g.setColour(acc);
            g.fillEllipse(cx - 2.2f, bounds.getY() + 1.0f, 4.4f, 4.4f);
            g.drawLine(cx - tw * 0.5f, bounds.getBottom() - 1.0f,
                       cx + tw * 0.5f, bounds.getBottom() - 1.0f, 1.5f);
        } else if (style == "textLink" && (on || (shouldDrawButtonAsHighlighted && button.isEnabled()))) {
            const bool rightAlign = static_cast<bool>(button.getProperties().getWithDefault("rightAlign", false));
            const bool leftAlign  = static_cast<bool>(button.getProperties().getWithDefault("leftAlign", false));
            const bool useSage    = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
            const bool useIris    = static_cast<bool>(button.getProperties().getWithDefault("irisAccent", false));
            const bool useVerm    = static_cast<bool>(button.getProperties().getWithDefault("vermAccent", false));
            const bool monoLink   = static_cast<bool>(button.getProperties().getWithDefault("monoLink", false));
            const float pt        = static_cast<float>(button.getProperties().getWithDefault("fontPt", 10.2));
            const juce::Font f    = monoLink ? teMono(pt, on) : teSans(pt, on);
            const float tw        = std::min(bounds.getWidth() - 4.0f, measureTextWidth(f, button.getButtonText()) + 4.0f);
            float lx0 = bounds.getCentreX() - tw * 0.5f;
            if (leftAlign)       lx0 = bounds.getX() + 2.0f;
            else if (rightAlign) lx0 = bounds.getRight() - 2.0f - tw;
            const juce::Colour col = on ? (useVerm ? theme.vermilion : (useSage ? theme.sage : (useIris ? theme.iris : theme.ink)))
                                        : theme.grid;
            g.setColour(col);
            g.drawLine(lx0, bounds.getBottom() - 1.5f, lx0 + tw, bounds.getBottom() - 1.5f, on ? 1.4f : 1.0f);
        }
        return;
    }

    if (style == "gridCell") {
        auto r = bounds.reduced(0.5f);
        if (on) {
            const bool warnAccent = static_cast<bool>(button.getProperties().getWithDefault("warnAccent", false));
            const bool irisDot    = static_cast<bool>(button.getProperties().getWithDefault("irisDot", false));
            g.setColour(warnAccent ? theme.vermilion : theme.ink);
            g.fillRect(r);
            if (irisDot) {
                g.setColour(theme.iris);
                g.fillEllipse(r.getRight() - 6.5f, r.getY() + 3.0f, 3.8f, 3.8f);
            }
        } else {
            g.setColour(shouldDrawButtonAsDown ? theme.grid : (shouldDrawButtonAsHighlighted ? theme.recessed : theme.panel));
            g.fillRect(r);
        }
        g.setColour(theme.hairline);
        g.drawRect(r, 1.0f);
        return;
    }

    // Crisp TE rectangular hardware key
    auto r = bounds.reduced(0.5f);
    const bool sageBtn = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
    const bool warnBtn = static_cast<bool>(button.getProperties().getWithDefault("warnAccent", false));
    if (on) {
        g.setColour(sageBtn ? theme.sageWash : (warnBtn ? theme.vermilionWash : theme.ink));
        g.fillRect(r);
        g.setColour(sageBtn ? theme.sage : (warnBtn ? theme.vermilion : theme.ink));
        g.drawRect(r, 1.0f);
    } else {
        g.setColour(shouldDrawButtonAsDown ? theme.grid : (shouldDrawButtonAsHighlighted ? theme.recessed : theme.panel));
        g.fillRect(r);
        g.setColour(warnBtn ? theme.vermilion.withAlpha(0.8f)
                            : (shouldDrawButtonAsHighlighted ? theme.ink : theme.hairline.withAlpha(0.85f)));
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
    juce::Font font = teSans(10.2f, on);
    juce::Justification just = juce::Justification::centred;

    if (style == "textLink") {
        const bool rightAlign = static_cast<bool>(button.getProperties().getWithDefault("rightAlign", false));
        const bool leftAlign  = static_cast<bool>(button.getProperties().getWithDefault("leftAlign", false));
        const bool useSage    = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
        const bool useIris    = static_cast<bool>(button.getProperties().getWithDefault("irisAccent", false));
        const bool useVerm    = static_cast<bool>(button.getProperties().getWithDefault("vermAccent", false));
        const bool monoLink   = static_cast<bool>(button.getProperties().getWithDefault("monoLink", false));
        const float pt        = static_cast<float>(button.getProperties().getWithDefault("fontPt", 10.2));
        just = rightAlign ? juce::Justification::centredRight
                          : (leftAlign ? juce::Justification::centredLeft : juce::Justification::centred);
        font = monoLink ? teMono(pt, on) : teSans(pt, on);
        if (!enabled) {
            textCol = theme.inkMuted.withAlpha(0.35f);
        } else if (on) {
            textCol = useVerm ? theme.vermilion : (useSage ? theme.sage : (useIris ? theme.iris : theme.ink));
        } else {
            textCol = shouldDrawButtonAsHighlighted ? theme.ink : theme.inkMuted;
        }
    } else if (style == "voiceLink") {
        font = teSans(10.2f, on);
        textCol = on ? theme.ink : (shouldDrawButtonAsHighlighted ? theme.ink : theme.inkMuted);
        g.setColour(textCol);
        g.setFont(font);
        g.drawText(button.getButtonText(), button.getLocalBounds().withTrimmedTop(4), juce::Justification::centred, true);
        return;
    } else if (style == "gridCell") {
        const bool monoCell = static_cast<bool>(button.getProperties().getWithDefault("monoCell", false));
        font = monoCell ? teMono(9.6f, on) : teSans(button.getHeight() <= 23 ? 9.4f : 10.2f, on);
        textCol = on ? theme.bg : (shouldDrawButtonAsHighlighted ? theme.ink : theme.inkMuted);
    } else {
        const bool sageBtn = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
        const bool warnBtn = static_cast<bool>(button.getProperties().getWithDefault("warnAccent", false));
        font = teSans(9.8f, on);
        if (on) {
            textCol = sageBtn ? theme.sage : (warnBtn ? theme.vermilion : theme.bg);
        } else {
            textCol = warnBtn ? theme.vermilion : theme.ink;
        }
    }

    g.setColour(textCol);
    g.setFont(font);
    g.drawText(button.getButtonText(), button.getLocalBounds().reduced(2, 0), just, true);
}

juce::Font FretMIDILookAndFeel::getTextButtonFont(juce::TextButton&, int buttonHeight) {
    return teSans(buttonHeight <= 22 ? 9.4f : 10.2f, false);
}

juce::Font FretMIDILookAndFeel::getComboBoxFont(juce::ComboBox&) {
    return teSans(10.0f, false);
}

// ============================================================================
// HairlineRotaryDial (Machined TE Color-Coded Rotary Encoder + Tabular Mono)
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
    const float r  = std::min(b.getWidth(), b.getHeight()) * 0.5f - 5.0f;

    const float norm = static_cast<float>(std::clamp(valueToProportionOfLength(getValue()), 0.0, 1.0));
    const bool hover = isMouseOverOrDragging();
    const juce::Colour accent = theme.*accentField;

    constexpr float kStartA = -2.3561945f;
    constexpr float kEndA   =  2.3561945f;
    const float curA = kStartA + norm * (kEndA - kStartA);

    // Subtle machined outer recess halo
    g.setColour(theme.bay);
    g.fillEllipse(cx - (r + 2.2f), cy - (r + 2.2f), (r + 2.2f) * 2.0f, (r + 2.2f) * 2.0f);

    // 17 precision TE perimeter scale ticks (shown only when enabled — hidden on MIX & HARM for sleek simplicity)
    if (showTicks) {
        g.setColour(theme.inkMuted.withAlpha(0.38f));
        for (int i = 0; i <= 16; ++i) {
            const float a = kStartA + (static_cast<float>(i) / 16.0f) * (kEndA - kStartA);
            const float rIn  = r + 1.5f;
            const float rOut = r + ((i % 4 == 0) ? 4.2f : 2.8f);
            g.drawLine(cx + rIn * std::sin(a), cy - rIn * std::cos(a),
                       cx + rOut * std::sin(a), cy - rOut * std::cos(a), (i % 4 == 0) ? 0.95f : 0.7f);
        }
    }

    // Tactile anodized matte encoder cap
    g.setColour(hover ? theme.recessed : theme.panel);
    g.fillEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f);

    // Inner subtle machined lathe ring
    g.setColour(theme.grid);
    g.drawEllipse(cx - (r - 4.5f), cy - (r - 4.5f), (r - 4.5f) * 2.0f, (r - 4.5f) * 2.0f, 0.75f);

    // Crisp outer encoder bezel
    g.setColour(hover ? theme.ink : theme.hairline);
    g.drawEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f, 1.15f);

    // Signature TE color-coded active arc on encoder collar
    if (norm > 0.005f) {
        juce::Path arc;
        arc.addCentredArc(cx, cy, r, r, 0.0f, kStartA, curA, true);
        g.setColour(accent);
        g.strokePath(arc, juce::PathStrokeType(2.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    // Color-coded physical pointer notch on cap rim
    const float ix0 = cx + (r - 7.5f) * std::sin(curA);
    const float iy0 = cy - (r - 7.5f) * std::cos(curA);
    const float ix1 = cx + (r - 1.0f) * std::sin(curA);
    const float iy1 = cy - (r - 1.0f) * std::cos(curA);
    g.setColour(accent);
    g.drawLine(ix0, iy0, ix1, iy1, 2.2f);

    // Crisp tabular monospace readout centered inside cap
    const juce::String txt = valueFmt ? valueFmt(getValue()) : juce::String(getValue(), 1);
    g.setColour(theme.ink);
    g.setFont(teMono(10.5f, true));
    g.drawText(txt, b.toNearestInt().reduced(5, 0), juce::Justification::centred, false);
}

// ============================================================================
// GraphicArtPad (TRUE 2D XY TE Micro-Instrument FX Screens — 100% STILL AT REST)
// ============================================================================
GraphicArtPad::GraphicArtPad(const EditorialTheme& themeRef,
                             ArtKind kind,
                             const juce::String& titleText,
                             std::function<juce::String(double)> formatter)
    : theme(themeRef), artKind(kind), labelText(titleText), valueFmt(std::move(formatter)) {
    setSliderStyle(juce::Slider::LinearHorizontal);
    setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
    setScrollWheelEnabled(true);
    setMouseCursor(juce::MouseCursor::CrosshairCursor);
}

juce::Rectangle<float> GraphicArtPad::getArtRect() const {
    const float w = static_cast<float>(getWidth());
    const float h = static_cast<float>(getHeight());
    const float topPad = 16.0f;
    return juce::Rectangle<float>(0.0f, topPad, w, std::max(10.0f, h - topPad));
}

void GraphicArtPad::syncXYFromParamIfExternal(float norm) {
    if (!hasUserXY || std::abs(norm - lastSetNorm) > 0.015f) {
        hasUserXY = false;
        lastSetNorm = norm;
        if (isPrimaryX()) {
            xNorm = norm;
        } else {
            yNorm = norm;
        }
    }
}

void GraphicArtPad::applyPointerToValue(const juce::MouseEvent& e) {
    auto art = getArtRect().reduced(5.0f);
    if (art.getWidth() <= 1.0f || art.getHeight() <= 1.0f) return;

    const float ux = std::clamp((e.position.x - art.getX()) / art.getWidth(), 0.0f, 1.0f);
    const float uy = std::clamp(1.0f - (e.position.y - art.getY()) / art.getHeight(), 0.0f, 1.0f);

    xNorm = ux;
    yNorm = uy;
    hasUserXY = true;

    const float primaryNorm   = isPrimaryX() ? ux : uy;
    const float secondaryNorm = isPrimaryX() ? uy : ux;

    lastSetNorm = primaryNorm;
    setValue(proportionOfLengthToValue(static_cast<double>(primaryNorm)), juce::sendNotificationSync);
    if (onSecondaryChanged) {
        onSecondaryChanged(secondaryNorm);
    }
    repaint();
}

void GraphicArtPad::mouseDown(const juce::MouseEvent& e) {
    if (e.mods.isRightButtonDown()) return;
    draggingPad = true;
    startedDragging();
    if (onSecondaryGestureStart) onSecondaryGestureStart();
    applyPointerToValue(e);
}

void GraphicArtPad::mouseDrag(const juce::MouseEvent& e) {
    if (e.mods.isRightButtonDown()) return;
    applyPointerToValue(e);
}

void GraphicArtPad::mouseUp(const juce::MouseEvent&) {
    if (draggingPad) {
        draggingPad = false;
        if (onSecondaryGestureEnd) onSecondaryGestureEnd();
        stoppedDragging();
    }
}

void GraphicArtPad::mouseDoubleClick(const juce::MouseEvent&) {
    if (isDoubleClickReturnEnabled()) {
        hasUserXY = false;
        startedDragging();
        if (onSecondaryGestureStart) onSecondaryGestureStart();
        setValue(getDoubleClickReturnValue(), juce::sendNotificationSync);
        if (isPrimaryX()) yNorm = secondaryDefault;
        else xNorm = secondaryDefault;
        if (onSecondaryChanged) {
            onSecondaryChanged(secondaryDefault);
        }
        if (onSecondaryGestureEnd) onSecondaryGestureEnd();
        stoppedDragging();
        repaint();
    }
}

void GraphicArtPad::paint(juce::Graphics& g) {
    const float norm = static_cast<float>(std::clamp(valueToProportionOfLength(getValue()), 0.0, 1.0));
    syncXYFromParamIfExternal(norm);
    const bool hover = isMouseOverOrDragging();
    auto art = getArtRect();

    // Accent color per TE micro-instrument module
    juce::Colour accent = theme.sage;
    switch (artKind) {
        case ArtKind::Warp:    accent = theme.sage;      break;
        case ArtKind::Filter:  accent = theme.cobalt;    break;
        case ArtKind::Shimmer: accent = theme.ochre;     break;
        case ArtKind::Drive:   accent = theme.vermilion; break;
        case ArtKind::Delay:   accent = theme.ochre;     break;
        case ArtKind::Reverb:  accent = theme.iris;      break;
    }

    // Top TE monospace micro-header: color dot + uppercase module name left, tabular % right
    g.setColour(accent);
    g.fillEllipse(1.0f, 5.2f, 4.6f, 4.6f);
    g.setColour(hover ? theme.ink : theme.inkMuted);
    g.setFont(teMono(8.6f, hover));
    g.drawText(labelText.toUpperCase(), 9, 0, getWidth() / 2 + 12, 15, juce::Justification::centredLeft, false);

    const juce::String valStr = valueFmt ? valueFmt(getValue())
                                         : (juce::String(static_cast<int>(std::lround(norm * 100.0f))) + "%");
    g.setColour(theme.ink);
    g.setFont(teMono(8.8f, false));
    g.drawText(valStr, getWidth() / 2 - 4, 0, getWidth() / 2 + 4, 15, juce::Justification::centredRight, false);

    // Recessed TE micro-instrument screen
    g.setColour(theme.panel);
    g.fillRect(art);

    // Helper: crisp TE 2D target reticle
    auto drawReticle = [&](float rx, float ry, juce::Colour col) {
        g.setColour(theme.panel);
        g.fillEllipse(rx - 4.4f, ry - 4.4f, 8.8f, 8.8f);
        g.setColour(theme.ink);
        g.drawEllipse(rx - 4.4f, ry - 4.4f, 8.8f, 8.8f, 1.25f);
        g.setColour(col);
        g.fillEllipse(rx - 1.9f, ry - 1.9f, 3.8f, 3.8f);
    };

    // Helper: faint 2-axis XY crosshair hairlines through active reticle
    auto drawXYGuides = [&](float rx, float ry, juce::Colour col) {
        g.setColour(col.withAlpha(hover ? 0.24f : 0.13f));
        g.drawLine(art.getX() + 1.0f, ry, art.getRight() - 1.0f, ry, 0.7f);
        g.drawLine(rx, art.getY() + 1.0f, rx, art.getBottom() - 1.0f, 0.7f);
    };

    {
        juce::Graphics::ScopedSaveState ss(g);
        g.reduceClipRegion(art.reduced(1.0f).toNearestInt());

        const float x0 = art.getX() + 6.0f;
        const float y0 = art.getY() + 6.0f;
        const float w  = art.getWidth() - 12.0f;
        const float h  = art.getHeight() - 12.0f;
        const float cx = art.getCentreX();
        const float cy = art.getCentreY();

        const float dotX = x0 + xNorm * w;
        const float dotY = y0 + (1.0f - yNorm) * h;

        // Subtle TE 2-axis border midpoint tick marks (N / S / E / W) signaling true XY pad
        g.setColour(theme.grid);
        g.drawLine(cx, art.getY() + 1.0f, cx, art.getY() + 3.5f, 0.8f);
        g.drawLine(cx, art.getBottom() - 3.5f, cx, art.getBottom() - 1.0f, 0.8f);
        g.drawLine(art.getX() + 1.0f, cy, art.getX() + 3.5f, cy, 0.8f);
        g.drawLine(art.getRight() - 3.5f, cy, art.getRight() - 1.0f, cy, 0.8f);

        if (artKind == ArtKind::Warp) {
            // TRUE 2-AXIS WARP: X = stereo chorus width/drift, Y = modulation/tape LFO rate (0.35x..3.8x)
            const float width = xNorm;
            const float rate  = yNorm;
            g.setColour(theme.gridLight);
            g.drawLine(art.getX() + 4.0f, cy, art.getRight() - 4.0f, cy, 0.75f);

            const float amp = h * 0.28f;
            const float cycles = 1.25f + 2.25f * rate;       // Y directly scales visible wave speed/cycles!
            const float phaseSplit = width * 1.65f;          // X directly widens L/R phase split!
            const float detuneMul  = 1.0f + width * 0.16f;

            juce::Path waveL, waveR;
            const int segs = 68;
            for (int s = 0; s <= segs; ++s) {
                const float u  = static_cast<float>(s) / static_cast<float>(segs);
                const float px = x0 + u * w;
                const float t  = u * juce::MathConstants<float>::twoPi * cycles;
                const float wobbleL = width * 0.28f * std::sin(u * juce::MathConstants<float>::pi);
                const float yL = cy - amp * std::sin(t + wobbleL);
                const float yR = cy - amp * std::sin(t * detuneMul + phaseSplit);
                if (s == 0) {
                    waveL.startNewSubPath(px, yL);
                    waveR.startNewSubPath(px, yR);
                } else {
                    waveL.lineTo(px, yL);
                    waveR.lineTo(px, yR);
                }
            }

            if (width > 0.01f) {
                g.setColour(theme.sage.withAlpha(theme.dark ? 0.56f : 0.46f));
                g.strokePath(waveR, juce::PathStrokeType(1.45f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
            }
            g.setColour(theme.sage);
            g.strokePath(waveL, juce::PathStrokeType(1.70f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

            g.setColour(theme.inkMuted.withAlpha(0.72f));
            g.setFont(teMono(6.6f, false));
            g.drawText(rate > 0.55f ? "FAST" : "SLOW", static_cast<int>(x0), static_cast<int>(art.getY() + 2.0f),
                       26, 9, juce::Justification::centredLeft);
            g.drawText(width < 0.08f ? "MONO" : "WIDE", static_cast<int>(art.getRight() - 34.0f),
                       static_cast<int>(art.getBottom() - 12.0f), 28, 9, juce::Justification::centredRight);

            drawXYGuides(dotX, dotY, theme.sage);
            drawReticle(dotX, dotY, theme.sage);

        } else if (artKind == ArtKind::Filter) {
            // TRUE 2-AXIS FILTER: X = Cutoff (120Hz..18kHz), Y = Resonance (Q 0.71..5.2), 1:1 reticle right on the knee!
            const float cutX    = dotX;
            const float baseY   = art.getBottom() - 12.0f;
            const float passY   = baseY - 9.0f;
            const float peakY   = std::clamp(dotY, art.getY() + 6.0f, passY);
            const float resPeak = std::max(0.0f, passY - peakY);

            g.setColour(theme.gridLight);
            for (int q = 1; q <= 3; ++q) {
                const float gx = x0 + (static_cast<float>(q) * 0.25f) * w;
                g.drawLine(gx, art.getY() + 7.0f, gx, baseY, 0.7f);
            }
            g.setColour(theme.grid);
            g.drawLine(art.getX() + 4.0f, baseY, art.getRight() - 4.0f, baseY, 0.85f);

            juce::Path curve;
            const int segs = 48;
            for (int s = 0; s <= segs; ++s) {
                const float u  = static_cast<float>(s) / static_cast<float>(segs);
                const float px = art.getX() + 1.0f + u * (art.getWidth() - 2.0f);
                const float dx = (px - cutX) / std::max(9.0f, w * 0.20f);
                float py = passY;
                if (dx < 0.0f) {
                    const float res = std::exp(-dx * dx * 2.2f) * resPeak;
                    py = std::clamp(passY - res, art.getY() + 6.0f, passY);
                } else {
                    const float drop = 1.0f - 1.0f / (1.0f + dx * dx * 2.1f);
                    py = peakY + drop * (baseY - peakY);
                }
                if (s == 0) curve.startNewSubPath(px, py);
                else curve.lineTo(px, py);
            }

            juce::Path fillPath = curve;
            fillPath.lineTo(art.getRight() - 1.0f, baseY);
            fillPath.lineTo(art.getX() + 1.0f, baseY);
            fillPath.closeSubPath();

            g.setColour(theme.cobaltWash.withAlpha(theme.dark ? 0.65f : 0.88f));
            g.fillPath(fillPath);

            g.setColour(theme.cobalt);
            g.strokePath(curve, juce::PathStrokeType(1.6f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

            g.setColour(theme.cobalt.withAlpha(0.32f));
            g.drawLine(cutX, peakY, cutX, baseY, 0.8f);

            g.setColour(theme.inkMuted.withAlpha(0.75f));
            g.setFont(teMono(6.6f, false));
            g.drawText("Q", static_cast<int>(x0), static_cast<int>(art.getY() + 2.0f), 14, 9, juce::Justification::centredLeft);
            g.drawText("LO", static_cast<int>(x0), static_cast<int>(baseY + 2.0f), 18, 10, juce::Justification::centredLeft);
            g.drawText("HI", static_cast<int>(art.getRight() - 24.0f), static_cast<int>(baseY + 2.0f), 18, 10, juce::Justification::centredRight);

            drawXYGuides(dotX, dotY, theme.cobalt);
            drawReticle(dotX, dotY, theme.cobalt);

        } else if (artKind == ArtKind::Shimmer) {
            // TRUE 2-AXIS SHIMMER: Y = shimmer level/feedback, X = octave color (+1 warm left -> +2 bright crystal right)
            const float amt   = yNorm;
            const float color = xNorm;
            const float yDry  = art.getBottom() - 12.0f;
            const float yOct1 = art.getCentreY();
            const float yOct2 = art.getY() + 12.0f;
            const float lineL = x0 + 22.0f;
            const float lineR = art.getRight() - 6.0f;
            const float starX = std::clamp(dotX, lineL + 2.0f, lineR - 2.0f);
            const float reachY = std::clamp(dotY, yOct2, yDry);

            const float staveY[3] = {yDry, yOct1, yOct2};
            static constexpr const char* kStaveNames[3] = {"DRY", "+1", "+2"};
            for (int i = 0; i < 3; ++i) {
                g.setColour(i == 0 ? theme.grid : theme.gridLight);
                g.drawLine(lineL, staveY[i], lineR, staveY[i], i == 0 ? 1.0f : 0.8f);
                const bool lit = (i == 0) || (i == 1 && amt > 0.04f) || (i == 2 && amt > 0.14f && color > 0.25f);
                g.setColour(i == 0 ? theme.ink : (lit ? theme.ochre : theme.inkMuted.withAlpha(0.55f)));
                g.setFont(teMono(6.8f, lit));
                g.drawText(kStaveNames[i], static_cast<int>(x0), static_cast<int>(staveY[i]) - 5,
                           21, 10, juce::Justification::centredLeft);
            }

            if (amt > 0.02f) {
                g.setColour(theme.ochre.withAlpha(0.52f));
                const float dash[2] = {2.5f, 2.5f};
                g.drawDashedLine(juce::Line<float>(starX, yDry - 3.5f, starX, reachY), dash, 2, 1.05f);
            }

            auto drawStar = [&](float sx, float sy, float r, float alpha) {
                if (r < 1.2f || alpha <= 0.02f) return;
                juce::Path st;
                const float ri = r * 0.28f;
                for (int k = 0; k < 8; ++k) {
                    const float ang = static_cast<float>(k) * (juce::MathConstants<float>::pi * 0.25f);
                    const float rad = (k % 2 == 0) ? r : ri;
                    const float px = sx + rad * std::cos(ang);
                    const float py = sy + rad * std::sin(ang);
                    if (k == 0) st.startNewSubPath(px, py);
                    else st.lineTo(px, py);
                }
                st.closeSubPath();
                g.setColour(theme.ochre.withAlpha(alpha));
                g.fillPath(st);
            };

            // DRY root anchor moves horizontally with shimmer voice placement
            g.setColour(theme.ink);
            g.fillEllipse(starX - 2.8f, yDry - 2.8f, 5.6f, 5.6f);

            // +1 OCT warm stars (stronger on left/center)
            if (amt > 0.03f) {
                const float warmW = 1.10f - 0.35f * color;
                const float a1 = std::clamp(amt * warmW, 0.0f, 1.0f);
                drawStar(starX, yOct1, 2.8f + 4.8f * amt * warmW, a1);
                drawStar(std::max(lineL + 3.0f, starX - 16.0f), yOct1, 1.8f + 2.8f * amt * warmW, a1 * 0.60f);
            }
            // +2 OCT crystalline air stars (bloom dramatically as X moves right!)
            if (amt > 0.06f) {
                const float airW = 0.22f + 0.95f * color;
                const float a2 = std::clamp(amt * airW, 0.0f, 1.0f);
                drawStar(starX, yOct2, 2.0f + 5.6f * amt * airW, a2);
                drawStar(std::min(lineR - 3.0f, starX + 15.0f), yOct2, 1.5f + 3.2f * amt * airW, a2 * 0.70f);
            }

            g.setColour(theme.inkMuted.withAlpha(0.72f));
            g.setFont(teMono(6.6f, false));
            g.drawText(color < 0.45f ? "WARM" : "AIR", static_cast<int>(art.getRight() - 32.0f),
                       static_cast<int>(art.getBottom() - 12.0f), 26, 9, juce::Justification::centredRight);

            drawXYGuides(dotX, dotY, theme.ochre);
            drawReticle(dotX, dotY, theme.ochre);

        } else if (artKind == ArtKind::Drive) {
            // TRUE 2-AXIS DRIVE: Y = saturation gain, X = character (0 = warm asymmetric TUBE -> 1 = tight symmetric CRISP)
            const float amt  = yNorm;
            const float bias = xNorm;
            const float railHalf = h * 0.27f;
            const float topRailY = cy - railHalf;
            const float botRailY = cy + railHalf;

            g.setColour(theme.gridLight);
            g.drawLine(art.getX() + 4.0f, cy, art.getRight() - 4.0f, cy, 0.7f);

            g.setColour(theme.vermilion.withAlpha(0.66f));
            const float dashLen = 4.0f;
            for (float dx = x0; dx < x0 + w; dx += dashLen * 2.0f) {
                const float xEnd = std::min(x0 + w, dx + dashLen);
                g.drawLine(dx, topRailY, xEnd, topRailY, 0.95f);
                g.drawLine(dx, botRailY, xEnd, botRailY, 0.95f);
            }

            // Mirrors exact PreviewSynth DSP: left = even-harmonic asymmetric tube curve, right = tight symmetric crunch!
            const float preGain = 0.60f + (2.4f + 3.2f * bias) * std::pow(amt, 1.05f);
            const float asym    = (1.0f - bias) * 0.42f * amt;

            juce::Path wave;
            juce::Path clipFill;
            const int segs = 80;
            for (int s = 0; s <= segs; ++s) {
                const float u  = static_cast<float>(s) / static_cast<float>(segs);
                const float px = x0 + u * w;
                const float raw = std::sin(u * juce::MathConstants<float>::twoPi * 2.0f) * preGain;
                const float shaped = raw + asym * (raw * raw) - asym * 0.35f;
                const float sat = (amt < 0.01f) ? raw : std::tanh(shaped);
                const float py  = cy - std::clamp(sat, -1.0f, 1.0f) * railHalf;
                if (s == 0) {
                    wave.startNewSubPath(px, py);
                    clipFill.startNewSubPath(px, cy);
                    clipFill.lineTo(px, py);
                } else {
                    wave.lineTo(px, py);
                    clipFill.lineTo(px, py);
                }
            }
            clipFill.lineTo(x0 + w, cy);
            clipFill.closeSubPath();

            if (amt > 0.03f) {
                g.setColour(theme.vermilionWash.withAlpha(theme.dark ? (0.30f + 0.35f * amt) : (0.45f + 0.42f * amt)));
                g.fillPath(clipFill);
            }
            g.setColour(amt < 0.05f ? theme.ink : theme.vermilion);
            g.strokePath(wave, juce::PathStrokeType(1.75f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

            g.setColour(theme.inkMuted.withAlpha(bias < 0.5f ? 0.90f : 0.52f));
            g.setFont(teMono(6.6f, false));
            g.drawText("TUBE", static_cast<int>(x0), static_cast<int>(art.getBottom() - 12.0f),
                       26, 9, juce::Justification::centredLeft);
            g.setColour(theme.inkMuted.withAlpha(bias >= 0.5f ? 0.90f : 0.52f));
            g.drawText("CRISP", static_cast<int>(art.getRight() - 34.0f), static_cast<int>(art.getBottom() - 12.0f),
                       28, 9, juce::Justification::centredRight);

            drawXYGuides(dotX, dotY, theme.vermilion);
            drawReticle(dotX, dotY, theme.vermilion);

        } else if (artKind == ArtKind::Delay) {
            // TRUE 2-AXIS DELAY: Y = echo level & feedback, X = echo time (90 ms slapback -> 420 ms L / 630 ms R!)
            const float amt     = yNorm;
            const float timeN   = xNorm;
            const float baseY   = art.getBottom() - 14.0f;
            const float topY    = art.getY() + 9.0f;
            const float maxBarH = baseY - topY;

            g.setColour(theme.grid);
            g.drawLine(x0, baseY, x0 + w, baseY, 0.9f);

            // Tap 0: DRY reference impulse on far left
            const float dryX = x0 + 5.0f;
            const float dryH = maxBarH * 0.86f;
            g.setColour(theme.ink);
            g.drawLine(dryX, baseY, dryX, baseY - dryH, 2.1f);
            g.fillEllipse(dryX - 2.0f, baseY - dryH - 2.0f, 4.0f, 4.0f);

            g.setColour(theme.ink);
            g.setFont(teMono(6.6f, true));
            g.drawText("DRY", static_cast<int>(dryX - 3.0f), static_cast<int>(baseY + 2.0f), 22, 10, juce::Justification::centredLeft);

            // X physically spreads echo bars apart across time; Y physically scales bar height & decay tail!
            const float availW = std::max(24.0f, (x0 + w - 4.0f) - dryX);
            const float tapStep = availW * (0.11f + 0.17f * timeN);
            const int nTaps = (amt < 0.02f) ? 0 : std::clamp(static_cast<int>(std::floor(availW / tapStep)), 2, 6);

            if (nTaps > 0) {
                juce::Path envCurve;
                const float spanW = std::min(availW, static_cast<float>(nTaps) * tapStep);
                for (int s = 0; s <= 28; ++s) {
                    const float u  = static_cast<float>(s) / 28.0f;
                    const float ex = dryX + u * spanW;
                    const float tVal = u * static_cast<float>(nTaps);
                    const float dec  = std::pow(0.46f + 0.44f * amt, tVal);
                    const float eh   = maxBarH * (0.14f + 0.78f * amt) * dec;
                    const float ey   = baseY - eh;
                    if (s == 0) envCurve.startNewSubPath(ex, ey);
                    else envCurve.lineTo(ex, ey);
                }
                const float dashPattern[2] = {2.5f, 2.5f};
                juce::Path dashedEnv;
                juce::PathStrokeType(0.9f).createDashedStroke(dashedEnv, envCurve, dashPattern, 2);
                g.setColour(theme.ochre.withAlpha(0.55f));
                g.fillPath(dashedEnv);

                for (int t = 1; t <= nTaps; ++t) {
                    const float bx    = dryX + static_cast<float>(t) * tapStep;
                    if (bx > x0 + w - 2.0f) break;
                    const float tf    = static_cast<float>(t) / static_cast<float>(nTaps);
                    const float decay = std::pow(0.46f + 0.44f * amt, static_cast<float>(t));
                    const float bh    = std::max(3.0f, maxBarH * (0.14f + 0.78f * amt) * decay);
                    g.setColour(theme.ochre.withAlpha(0.40f + 0.60f * (1.0f - tf * 0.42f)));
                    g.drawLine(bx, baseY, bx, baseY - bh, 1.9f);
                    g.fillEllipse(bx - 2.0f, baseY - bh - 2.0f, 4.0f, 4.0f);
                }
            }

            // Live real millisecond readout for X-axis delay time (90ms..420ms)
            const int delayMs = static_cast<int>(std::lround(90.0f + 330.0f * timeN));
            g.setColour(theme.ochre);
            g.setFont(teMono(6.6f, false));
            g.drawText(juce::String(delayMs) + "ms", static_cast<int>(art.getRight() - 38.0f),
                       static_cast<int>(baseY + 2.0f), 32, 10, juce::Justification::centredRight);

            drawXYGuides(dotX, dotY, theme.ochre);
            drawReticle(dotX, dotY, theme.ochre);

        } else if (artKind == ArtKind::Reverb) {
            // TRUE 2-AXIS REVERB: Y = room size/depth (ROOM -> HALL), X = FDN tone damping (DARK 1.2kHz -> BRIGHT 9.8kHz)
            const float depth = yNorm;
            const float tone  = xNorm;
            const auto outer = art.reduced(5.0f);
            const float innerScale = 0.78f - 0.64f * depth;
            const float innerW = outer.getWidth() * innerScale;
            const float innerH = outer.getHeight() * innerScale;

            const float minVx = outer.getX() + innerW * 0.5f + 3.0f;
            const float maxVx = outer.getRight() - innerW * 0.5f - 3.0f;
            const float minVy = outer.getY() + innerH * 0.5f + 3.0f;
            const float maxVy = outer.getBottom() - innerH * 0.5f - 3.0f;
            const float vx = std::clamp(dotX, std::min(minVx, cx), std::max(maxVx, cx));
            const float vy = std::clamp(dotY, std::min(minVy, cy), std::max(maxVy, cy));

            const juce::Rectangle<float> backWall(vx - innerW * 0.5f, vy - innerH * 0.5f, innerW, innerH);

            // Back wall luminance reflects real FDN damping brightness (X-axis: DARK felt -> BRIGHT glass)
            const float wallAlpha = theme.dark ? (0.35f + 0.55f * tone) : (0.40f + 0.55f * tone);
            g.setColour(theme.irisWash.withAlpha(wallAlpha));
            g.fillRect(backWall);

            g.setColour(theme.iris.withAlpha(0.32f + 0.35f * tone));
            g.drawLine(outer.getX(),     outer.getY(),      backWall.getX(),     backWall.getY(),      0.8f);
            g.drawLine(outer.getRight(), outer.getY(),      backWall.getRight(), backWall.getY(),      0.8f);
            g.drawLine(outer.getX(),     outer.getBottom(), backWall.getX(),     backWall.getBottom(), 0.8f);
            g.drawLine(outer.getRight(), outer.getBottom(), backWall.getRight(), backWall.getBottom(), 0.8f);

            const int layers = 8;
            for (int i = 0; i < layers; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(layers - 1);
                const float lx = outer.getX()      + t * (backWall.getX()      - outer.getX());
                const float ly = outer.getY()      + t * (backWall.getY()      - outer.getY());
                const float lw = outer.getWidth()  + t * (backWall.getWidth()  - outer.getWidth());
                const float lh = outer.getHeight() + t * (backWall.getHeight() - outer.getHeight());
                const float frameAlpha = (0.22f + 0.68f * t) * (0.65f + 0.35f * tone);
                g.setColour(theme.iris.withAlpha(std::min(1.0f, frameAlpha)));
                g.drawRect(lx, ly, lw, lh, (i == layers - 1) ? (1.15f + 0.55f * tone) : 0.85f);
            }

            g.setColour(theme.inkMuted.withAlpha(0.75f));
            g.setFont(teMono(6.6f, false));
            g.drawText(depth < 0.45f ? "ROOM" : "HALL", static_cast<int>(outer.getX() + 2.0f),
                       static_cast<int>(outer.getBottom() - 10.0f), 28, 9, juce::Justification::centredLeft);
            g.drawText(tone < 0.45f ? "DARK" : "BRIGHT", static_cast<int>(outer.getRight() - 34.0f),
                       static_cast<int>(outer.getBottom() - 10.0f), 32, 9, juce::Justification::centredRight);

            drawXYGuides(dotX, dotY, theme.iris);
            drawReticle(dotX, dotY, theme.iris);
        }
    }

    // Crisp TE 1px instrument screen bezel
    g.setColour(hover ? theme.ink : theme.hairline);
    g.drawRect(art.reduced(0.5f), 1.05f);
}

// ============================================================================
// PresetBarComponent ([ <-   01  tape deck tone   -> ])
// ============================================================================
PresetBarComponent::PresetBarComponent(const EditorialTheme& themeRef,
                                       std::function<void(int)> onSelectPreset)
    : theme(themeRef), onSelect(std::move(onSelectPreset)) {
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}

void PresetBarComponent::setPresetIndex(int idx) {
    currentIdx = std::clamp(idx, 0, kNumPresets - 1);
    repaint();
}

void PresetBarComponent::setDirty(bool dirty) {
    if (dirty != isDirty) {
        isDirty = dirty;
        repaint();
    }
}

void PresetBarComponent::setOverrideLabel(const juce::String& lbl) {
    if (lbl != overrideLabel) {
        overrideLabel = lbl;
        repaint();
    }
}

void PresetBarComponent::paint(juce::Graphics& g) {
    auto b = getLocalBounds().toFloat().reduced(0.5f);
    const float arrowW = 30.0f;

    g.setColour(theme.panel);
    g.fillRect(b);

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

    g.setColour(theme.hairline);
    g.drawRect(b, 1.0f);

    g.setColour(theme.grid);
    g.drawLine(b.getX() + arrowW, b.getY() + 4.0f, b.getX() + arrowW, b.getBottom() - 4.0f, 0.8f);
    g.drawLine(b.getRight() - arrowW, b.getY() + 4.0f, b.getRight() - arrowW, b.getBottom() - 4.0f, 0.8f);

    const float cy = b.getCentreY();
    auto drawArrow = [&](float cx, bool left) {
        const float dir = left ? -1.0f : 1.0f;
        juce::Path p;
        p.startNewSubPath(cx - dir * 4.5f, cy);
        p.lineTo(cx + dir * 4.5f, cy);
        p.startNewSubPath(cx + dir * 1.2f, cy - 3.0f);
        p.lineTo(cx + dir * 4.5f, cy);
        p.lineTo(cx + dir * 1.2f, cy + 3.0f);
        g.setColour((left ? hoverZone == 1 : hoverZone == 3) ? theme.ink : theme.inkMuted);
        g.strokePath(p, juce::PathStrokeType(1.1f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
    };
    drawArrow(b.getX() + arrowW * 0.5f, true);
    drawArrow(b.getRight() - arrowW * 0.5f, false);

    // TE monospace patch index `01..08` (or `--` in VST3 MIDI-only boot) + crisp sans preset name
    const bool useOverride = overrideLabel.isNotEmpty();
    const juce::String idxStr = useOverride ? "--" : juce::String::formatted("%02d", currentIdx + 1);
    g.setColour(useOverride ? theme.inkMuted : (currentIdx >= 6 ? theme.cobalt : theme.vermilion));
    g.setFont(teMono(9.2f, true));
    g.drawText(idxStr, static_cast<int>(b.getX() + arrowW + 9.0f), static_cast<int>(b.getY()),
               24, static_cast<int>(b.getHeight()), juce::Justification::centredLeft, false);

    const juce::String displayName = useOverride
        ? overrideLabel
        : (juce::String(kPresetNames[currentIdx]) + (isDirty ? " *" : ""));
    g.setColour(theme.ink);
    g.setFont(teMedium(12.2f));
    g.drawText(displayName,
               static_cast<int>(b.getX() + arrowW + 24.0f), static_cast<int>(b.getY()),
               static_cast<int>(b.getWidth() - 2.0f * arrowW - 48.0f), static_cast<int>(b.getHeight()),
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
        const int next = (currentIdx + kNumPresets - 1) % kNumPresets;
        currentIdx = next;
        isDirty = false;
        overrideLabel.clear();
        if (onSelect) onSelect(next);
        repaint();
    } else if (x > static_cast<float>(getWidth()) - 30.0f) {
        const int next = (currentIdx + 1) % kNumPresets;
        currentIdx = next;
        isDirty = false;
        overrideLabel.clear();
        if (onSelect) onSelect(next);
        repaint();
    } else {
        juce::PopupMenu menu;
        menu.addSectionHeader("GUITAR");
        for (int i = 0; i < 6; ++i) {
            menu.addItem(i + 1, juce::String::formatted("%02d  ", i + 1) + kPresetNames[i], true,
                         overrideLabel.isEmpty() && i == currentIdx);
        }
        menu.addSeparator();
        menu.addSectionHeader("VOCAL");
        for (int i = 6; i < kNumPresets; ++i) {
            menu.addItem(i + 1, juce::String::formatted("%02d  ", i + 1) + kPresetNames[i], true,
                         overrideLabel.isEmpty() && i == currentIdx);
        }
        juce::Component::SafePointer<PresetBarComponent> safeThis(this);
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(this),
                           [safeThis](int chosen) {
                               if (!safeThis) return;
                               if (chosen >= 1 && chosen <= kNumPresets) {
                                   safeThis->currentIdx = chosen - 1;
                                   safeThis->isDirty = false;
                                   safeThis->overrideLabel.clear();
                                   if (safeThis->onSelect) safeThis->onSelect(safeThis->currentIdx);
                                   safeThis->repaint();
                               }
                           });
    }
}

// ============================================================================
// VectorIconButton (Rec LED, Save .mid Tray Arrow, Theme Half-Moon)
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

void VectorIconButton::mouseDrag(const juce::MouseEvent& e) {
    if (iconKind == Kind::SaveMidi && onDragOut && activeFlag &&
        !dragStarted && e.getDistanceFromDragStart() >= 6) {
        dragStarted = true;
        onDragOut();
        dragStarted = false;
        return;
    }
    juce::Button::mouseDrag(e);
}

void VectorIconButton::paintButton(juce::Graphics& g, bool isHighlighted, bool isDown) {
    auto b = getLocalBounds().toFloat().reduced(0.5f);
    const float cx = b.getCentreX();
    const float cy = b.getCentreY();

    if (iconKind == Kind::ThemeHalfMoon) {
        const float r = 6.2f;
        g.setColour(isHighlighted ? theme.ink : theme.inkMuted);
        g.drawEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f, 1.15f);
        juce::Path half;
        half.addCentredArc(cx, cy, r, r, 0.0f, 0.0f, juce::MathConstants<float>::pi, true);
        half.closeSubPath();
        g.fillPath(half);
        return;
    }

    g.setColour(isDown ? theme.grid : (isHighlighted ? theme.recessed : theme.panel));
    g.fillRect(b);
    g.setColour((iconKind == Kind::RecDot && activeFlag) ? theme.vermilion : theme.hairline);
    g.drawRect(b, 1.0f);

    if (iconKind == Kind::RecDot) {
        if (activeFlag) {
            g.setColour(theme.vermilion);
            g.fillEllipse(cx - 4.4f, cy - 4.4f, 8.8f, 8.8f);
        } else {
            g.setColour(theme.vermilion.withAlpha(isHighlighted ? 1.0f : 0.85f));
            g.drawEllipse(cx - 4.0f, cy - 4.0f, 8.0f, 8.0f, 1.3f);
            g.fillEllipse(cx - 1.8f, cy - 1.8f, 3.6f, 3.6f);
        }
    } else if (iconKind == Kind::SaveMidi) {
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
// FretMIDIEditor — "Felt" (TE OP-1 Field x Archival Studio Instrument)
// ============================================================================
FretMIDIEditor::FretMIDIEditor(FretMIDIProcessor& p)
    : AudioProcessorEditor(&p),
      proc(p),
      apvts(p.getAPVTS()),
      theme(EditorialTheme::make(false)),
      presetBar(theme, [this](int idx) {
          activePresetIdx = idx;
          presetDirty = false;
          presetBar.setDirty(false);
          presetBar.setOverrideLabel({});
          proc.applyPreset(idx);
          presetBaselineMask = 0u;
          for (int i = 0; i < 5; ++i) {
              if (*apvts.getRawParameterValue(kSynthParamIds[i]) > 0.5f) {
                  presetBaselineMask |= (1u << static_cast<unsigned>(i));
              }
          }
          presetBaselineHarm = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 10);
      }),
      recButton(theme, VectorIconButton::Kind::RecDot, "rec"),
      saveMidiButton(theme, VectorIconButton::Kind::SaveMidi, "save"),
      themeButton(theme, VectorIconButton::Kind::ThemeHalfMoon, "theme"),
      inputDial(theme, &EditorialTheme::sage, [](double v) {
          return juce::String::formatted("%+.1f dB", v);
      }),
      mixDial(theme, &EditorialTheme::cobalt, [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      harmDial(theme, &EditorialTheme::iris, [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      warpPad(theme, GraphicArtPad::ArtKind::Warp, "warp", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      filterPad(theme, GraphicArtPad::ArtKind::Filter, "filter", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      shimmerPad(theme, GraphicArtPad::ArtKind::Shimmer, "shimmer", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      drivePad(theme, GraphicArtPad::ArtKind::Drive, "drive", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      delayPad(theme, GraphicArtPad::ArtKind::Delay, "delay", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      reverbPad(theme, GraphicArtPad::ArtKind::Reverb, "reverb", [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }) {
    setName("Felt");
    setLookAndFeel(&lnf);
    setResizable(false, false);
    activePresetIdx = std::clamp(proc.getCurrentProgram(), 0, kNumPresets - 1);
    presetBar.setPresetIndex(activePresetIdx);

    auto markTextLink = [](juce::TextButton& b, double fontPt = 10.2, bool leftAlign = false, bool rightAlign = false) {
        b.getProperties().set("style", "textLink");
        b.getProperties().set("fontPt", fontPt);
        b.getProperties().set("leftAlign", leftAlign);
        b.getProperties().set("rightAlign", rightAlign);
        b.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    };

    // Header: Explicit front-panel `guitar | vocal` mode switch
    inputGuitarButton.getProperties().set("style", "gridCell");
    inputGuitarButton.getProperties().set("monoCell", true);
    inputGuitarButton.setTooltip("Guitar mode: 6-string polyphonic neural MPE engine (E2..E6 / Drop D / Drop C).");
    inputGuitarButton.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    inputGuitarButton.onClick = [this]() {
        if (auto* pMode = apvts.getParameter("inputMode")) pMode->setValueNotifyingHost(0.0f);
        if (auto* pTrk  = apvts.getParameter("trackingMode")) pTrk->setValueNotifyingHost(0.0f);
        cachedVocalMode = false;
        updateHeaderAndDrawerStyles();
        repaint();
    };
    addAndMakeVisible(inputGuitarButton);

    inputVocalButton.getProperties().set("style", "gridCell");
    inputVocalButton.getProperties().set("monoCell", true);
    inputVocalButton.setTooltip("Vocal mode: dedicated singing pitch tracker (C2..C6, vibrato-proof, sibilant/plosive immune, vocal choir harmonies).");
    inputVocalButton.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    inputVocalButton.onClick = [this]() {
        if (auto* pMode = apvts.getParameter("inputMode")) pMode->setValueNotifyingHost(1.0f);
        if (auto* pTrk  = apvts.getParameter("trackingMode")) pTrk->setValueNotifyingHost(1.0f);
        if (proc.isLearnGuitarActive()) {
            proc.cancelLearnGuitar();
            cachedLearnActive = false;
        }
        cachedVocalMode = true;
        updateHeaderAndDrawerStyles();
        repaint();
    };
    addAndMakeVisible(inputVocalButton);

    // Header: Preset Bar + Rec / Save-or-Drag .mid + Theme + Setup
    presetBar.setTooltip("Cycle or choose one of 8 studio presets (6 guitar + 2 vocal choir soundscapes).");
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

    saveMidiButton.setTooltip("Click to save recorded .mid to Desktop, or drag straight into your DAW!");
    saveMidiButton.onDragOut = [this]() {
        if (proc.getRecordedNoteCount() <= 0) return;
        const auto now = juce::Time::getCurrentTime();
        const juce::String fname = "Felt_Take_" + now.formatted("%Y%m%d_%H%M%S") + ".mid";
        const auto tmpFile = juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile(fname);
        if (proc.exportRecordedMidiToFile(tmpFile)) {
            cachedMidiRecording = false;
            calSummaryToast = "dragging " + fname;
            calToastTicksRemaining = 180;
            updateHeaderAndDrawerStyles();
            repaint();
            juce::DragAndDropContainer::performExternalDragDropOfFiles({tmpFile.getFullPathName()}, false, this);
        }
    };
    saveMidiButton.onClick = [this]() {
        if (proc.getRecordedNoteCount() <= 0) {
            calSummaryToast = "nothing recorded yet - click rec";
            calToastTicksRemaining = 220;
            repaint();
            return;
        }
        const auto now = juce::Time::getCurrentTime();
        const juce::String fname = "Felt_Take_" + now.formatted("%Y%m%d_%H%M%S") + ".mid";
        const auto outFile = juce::File::getSpecialLocation(juce::File::userDesktopDirectory).getChildFile(fname);
        if (proc.exportRecordedMidiToFile(outFile)) {
            cachedMidiRecording = false;
            calSummaryToast = "saved Desktop/" + fname;
            calToastTicksRemaining = 280;
        } else {
            calSummaryToast = "failed to save .mid to Desktop";
            calToastTicksRemaining = 260;
        }
        updateHeaderAndDrawerStyles();
        repaint();
    };
    addChildComponent(saveMidiButton);

    themeButton.setTooltip("Switch between Field Bone Light and Field Black Dark theme.");
    themeButton.onClick = [this]() {
        darkMode = !darkMode;
        applyTheme();
    };
    addAndMakeVisible(themeButton);

    markTextLink(settingsButton, 10.6, false, true);
    settingsButton.setTooltip("Open studio setup: sensitivity, speaker-safe, audio/mic device, octave, velocity, scale lock, MPE, and hex matrix.");
    settingsButton.onClick = [this]() {
        showSettings = !showSettings;
        updateWindowGeometry();
    };
    addAndMakeVisible(settingsButton);

    // Machined TE Rotary Encoders
    inputDial.setDoubleClickReturnValue(true, 0.0);
    inputDial.setTooltip("Input gain (dB): aim for the sage sweet spot on the vertical meter. Double-click resets to 0.0 dB.");
    addAndMakeVisible(inputDial);

    mixDial.setDoubleClickReturnValue(true, 1.0);
    mixDial.setShowTicks(false);
    mixDial.setTooltip("Synth mix: master output level of stacked voices. Double-click resets to 100%.");
    addAndMakeVisible(mixDial);

    harmDial.setDoubleClickReturnValue(true, 0.72);
    harmDial.setShowTicks(false);
    harmDial.setTooltip("Harmonizer mix: relative velocity and level of harmony voices.");
    addAndMakeVisible(harmDial);

    // Inline Utility Strip right beneath top screen: `fret`  `keys`  `learn guitar`  `tuner`
    markTextLink(fretToggleButton, 9.8, true, false);
    fretToggleButton.setTooltip("Show or hide the 6-string fretboard visualizer.");
    fretToggleButton.onClick = [this]() {
        showFretboard = !showFretboard;
        updateWindowGeometry();
    };
    addAndMakeVisible(fretToggleButton);

    markTextLink(keysToggleButton, 9.8, true, false);
    keysToggleButton.setTooltip("Show or hide the piano keyboard (C2-E6).");
    keysToggleButton.onClick = [this]() {
        showPiano = !showPiano;
        updateWindowGeometry();
    };
    addAndMakeVisible(keysToggleButton);

    markTextLink(learnLinkButton, 9.8, true, false);
    learnLinkButton.getProperties().set("sageAccent", true);
    learnLinkButton.setTooltip("5-second pickup calibration: pluck open strings E2..E4 so Felt learns your exact pickups.");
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

    markTextLink(tunerButton, 9.8, true, false);
    tunerButton.getProperties().set("vermAccent", true);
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

    markTextLink(monitorSynthButton, 10.0);
    monitorSynthButton.setTooltip("Synth only: hear pure built-in synth voices without dry guitar.");
    monitorSynthButton.onClick = [this]() {
        if (auto* pDry = apvts.getParameter("dryThru")) pDry->setValueNotifyingHost(0.0f);
        cachedDryThru = false;
        updateMonitoringStyles();
    };
    addAndMakeVisible(monitorSynthButton);

    markTextLink(monitorBlendButton, 10.0);
    monitorBlendButton.setTooltip("Blend: mix dry guitar together with synth voices (disabled when speaker-safe is on).");
    monitorBlendButton.onClick = [this]() {
        if (cachedSpeakerSafe) return;
        if (auto* pDry = apvts.getParameter("dryThru")) pDry->setValueNotifyingHost(1.0f);
        cachedDryThru = true;
        updateMonitoringStyles();
    };
    addAndMakeVisible(monitorBlendButton);

    markTextLink(holdButton, 9.6);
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

    markTextLink(frontSpeakerSafeButton, 9.4);
    frontSpeakerSafeButton.getProperties().set("sageAccent", true);
    frontSpeakerSafeButton.setTooltip("Speaker-Safe Anti-Feedback (ON by default): cancels laptop/room speaker synth bleed so mics never feed back.");
    frontSpeakerSafeButton.onClick = [this]() {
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
    addAndMakeVisible(frontSpeakerSafeButton);

    markTextLink(frontSilenceButton, 9.4);
    frontSilenceButton.getProperties().set("vermAccent", true);
    frontSilenceButton.setTooltip("Silence all ringing notes, held chords, and synth tails immediately.");
    frontSilenceButton.onClick = [this]() {
        if (auto* hp = apvts.getParameter("sustainHold")) hp->setValueNotifyingHost(0.0f);
        proc.triggerPanic();
        calSummaryToast = "silenced";
        calToastTicksRemaining = 110;
        repaint();
    };
    addAndMakeVisible(frontSilenceButton);

    markTextLink(detectedKeyButton, 8.6, true, false);
    detectedKeyButton.getProperties().set("monoLink", true);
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
    fillCombo(harmModeBox, {"Off", "3rd", "5th", "Oct Halo", "Power 5th", "Triad", "Open Fifths",
                            "Velvet 9th", "Custom", "Choir Below", "Close Choir"});
    fillCombo(harmKeyBox, {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"});
    fillCombo(harmScaleBox, {"Major", "Minor", "Lydian", "Dorian", "Mixolydian", "Pent Maj", "Pent Min"});
    harmModeBox.setTooltip("Choose a guitar or vocal choir harmonizer preset, or click intervals below to build custom voicings.");
    harmKeyBox.setTooltip("Musical key root for in-key harmonizer intervals.");
    harmScaleBox.setTooltip("Scale mode for diatonic harmonizer intervals.");
    addAndMakeVisible(harmModeBox);
    addAndMakeVisible(harmKeyBox);
    addAndMakeVisible(harmScaleBox);

    markTextLink(harmSnapButton, 9.4, false, true);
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

    for (int i = 0; i < 10; ++i) {
        auto& cell = harmIntervalCells[static_cast<size_t>(i)];
        cell.setButtonText(kHarmIntervalLabels[i]);
        cell.setTooltip(kHarmIntervalTips[i]);
        cell.getProperties().set("style", "gridCell");
        cell.getProperties().set("monoCell", true);
        cell.getProperties().set("irisDot", true);
        cell.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        cell.onClick = [this, i]() {
            const int curMode = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 10);
            uint16_t curMask = static_cast<uint16_t>(
                std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("harmIntervals"))), 0, 1023));
            if (curMode != static_cast<int>(fretmidi::MidiHarmonizer::Mode::Custom)) {
                curMask = fretmidi::MidiHarmonizer::presetToIntervals(
                    static_cast<fretmidi::MidiHarmonizer::Mode>(curMode));
            }
            const uint16_t bit = kHarmIntervalBits[i];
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

    // Lower Right: 2x3 True 2-Axis (X + Y) Real-DSP TE FX Screens (100% still at rest)
    auto bindSecondary = [this](GraphicArtPad& pad, const char* paramId, float defaultVal) {
        pad.setSecondaryDefault(defaultVal);
        if (auto* raw = apvts.getRawParameterValue(paramId)) {
            pad.setSecondaryNorm(raw->load(std::memory_order_relaxed));
        }
        pad.onSecondaryGestureStart = [this, paramId]() {
            if (auto* param = apvts.getParameter(paramId)) {
                param->beginChangeGesture();
            }
        };
        pad.onSecondaryGestureEnd = [this, paramId]() {
            if (auto* param = apvts.getParameter(paramId)) {
                param->endChangeGesture();
            }
        };
        pad.onSecondaryChanged = [this, paramId](float v) {
            if (auto* param = apvts.getParameter(paramId)) {
                param->setValueNotifyingHost(param->convertTo0to1(std::clamp(v, 0.0f, 1.0f)));
            }
        };
    };

    warpPad.setDoubleClickReturnValue(true, 0.45);
    bindSecondary(warpPad, "synthWarpRate", 0.42f);
    warpPad.setTooltip("WARP (2D XY): X = stereo chorus width & drift, Y = chorus & tape wobble rate.");

    filterPad.setDoubleClickReturnValue(true, 0.72);
    bindSecondary(filterPad, "synthRes", 0.18f);
    filterPad.setTooltip("FILTER (2D XY): X = lowpass cutoff (120Hz-18kHz), Y = resonant peak (Q).");

    shimmerPad.setDoubleClickReturnValue(true, 0.45);
    bindSecondary(shimmerPad, "synthShimmerColor", 0.55f);
    shimmerPad.setTooltip("SHIMMER (2D XY): Y = octave halo amount, X = +1 warm to +2 crystal air.");

    drivePad.setDoubleClickReturnValue(true, 0.30);
    bindSecondary(drivePad, "synthDriveBias", 0.35f);
    drivePad.setTooltip("DRIVE (2D XY): Y = saturation gain, X = asymmetric tube warmth to crisp crunch.");

    delayPad.setDoubleClickReturnValue(true, 0.32);
    bindSecondary(delayPad, "synthDelayTime", 0.45f);
    delayPad.setTooltip("DELAY (2D XY): Y = echo level & feedback, X = tape echo time (90ms-420ms).");

    reverbPad.setDoubleClickReturnValue(true, 0.58);
    bindSecondary(reverbPad, "synthReverbTone", 0.52f);
    reverbPad.setTooltip("REVERB (2D XY): Y = room depth & size, X = dark felt to bright glass damping.");

    addAndMakeVisible(warpPad);
    addAndMakeVisible(filterPad);
    addAndMakeVisible(shimmerPad);
    addAndMakeVisible(drivePad);
    addAndMakeVisible(delayPad);
    addAndMakeVisible(reverbPad);

    // Architectural Settings Drawer Controls (includes clean hairline `sensitivity` slider)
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

    sensitivitySlider.setSliderStyle(juce::Slider::LinearHorizontal);
    sensitivitySlider.setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
    sensitivitySlider.setDoubleClickReturnValue(true, 0.50);
    sensitivitySlider.setTooltip("Tracking sensitivity: left = stricter and cleaner; right = catches softer fingerstyle and hammer-ons.");
    addChildComponent(sensitivitySlider);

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

    audioSetupButton.getProperties().set("style", "textLink");
    audioSetupButton.getProperties().set("fontPt", 9.0);
    audioSetupButton.getProperties().set("monoLink", true);
    audioSetupButton.setButtonText("audio");
    audioSetupButton.setTooltip("Open macOS Audio & Microphone Device Settings (Built-in Mic, Wireless Mic, USB Audio Interface).");
    audioSetupButton.onClick = []() { fretmidi::standalone::openAudioSettings(); };
    addChildComponent(audioSetupButton);
    audioSetupButton.setVisible(fretmidi::standalone::isAvailable());

    setupAudioDeviceButton.getProperties().set("style", "hairlineBtn");
    setupAudioDeviceButton.setButtonText("audio / mic");
    setupAudioDeviceButton.setTooltip("Choose macOS Microphone, Wireless Mic, or USB Audio Interface and buffer size.");
    setupAudioDeviceButton.onClick = []() { fretmidi::standalone::openAudioSettings(); };
    addChildComponent(setupAudioDeviceButton);

    for (int i = 0; i < 5; ++i) {
        auto& b = octaveCells[static_cast<size_t>(i)];
        b.setButtonText(kOctaveLabels[i]);
        b.getProperties().set("style", "gridCell");
        b.getProperties().set("monoCell", true);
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
    addSettingsCombo(bendModeBox, {"Off (Quantized)", "Standard MIDI", "MPE (Polyphonic)"});
    addSettingsCombo(bendRangeBox, {"+/- 2 st", "+/- 12 st", "+/- 48 st (MPE)"});
    addSettingsCombo(deadzoneBox, {"Off (Raw)", "Tight (12 ct)", "Smart (18 ct)", "Firm (25 ct)"});
    addSettingsCombo(scaleTypeBox, {"Off (Chromatic)", "Major", "Minor", "Pent Maj", "Pent Min", "Blues", "Dorian", "Mixolydian"});
    addSettingsCombo(scaleRootBox, {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"});
    addSettingsCombo(pressureModeBox, {"Off", "Dynamics", "Bow Swell"});

    juce::StringArray chItems;
    for (int ch = 1; ch <= 16; ++ch) chItems.add("Ch " + juce::String(ch));
    addSettingsCombo(midiChannelBox, chItems);
    addSettingsCombo(inputChannelBox, {"Auto", "L + R", "Ch 1", "Ch 2"});
    inputChannelBox.setTooltip("Input channel routing: Auto avoids -6 dB loss on 1-channel USB interfaces (e.g. Ch 1 or Ch 2).");

    addChildComponent(timbreButton);
    addChildComponent(hexMpeButton);
    addChildComponent(virtualMpeButton);

    for (int s = 0; s < 6; ++s) {
        auto& btn = stringModeCells[static_cast<size_t>(s)];
        btn.getProperties().set("style", "gridCell");
        btn.getProperties().set("monoCell", true);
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

    // APVTS Attachments (100% compatible with DAW state)
    gainAtt        = std::make_unique<SliderAtt>(apvts, "inputGainDb", inputDial);
    mixAtt         = std::make_unique<SliderAtt>(apvts, "synthMix", mixDial);
    harmMixAtt     = std::make_unique<SliderAtt>(apvts, "harmMix", harmDial);

    warpAtt        = std::make_unique<SliderAtt>(apvts, "synthWarp", warpPad);
    filterAtt      = std::make_unique<SliderAtt>(apvts, "synthTone", filterPad);
    shimmerAtt     = std::make_unique<SliderAtt>(apvts, "synthShimmer", shimmerPad);
    driveAtt       = std::make_unique<SliderAtt>(apvts, "synthDrive", drivePad);
    delayAtt       = std::make_unique<SliderAtt>(apvts, "synthDelay", delayPad);
    reverbAtt      = std::make_unique<SliderAtt>(apvts, "synthSpace", reverbPad);
    sensitivityAtt = std::make_unique<SliderAtt>(apvts, "sensitivity", sensitivitySlider);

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
    inputChannelAtt = std::make_unique<ComboAtt>(apvts, "inputChannelMode", inputChannelBox);

    timbreAtt     = std::make_unique<ButtonAtt>(apvts, "emitTimbre", timbreButton);
    hexMpeAtt     = std::make_unique<ButtonAtt>(apvts, "hexStringMpe", hexMpeButton);
    virtualMpeAtt = std::make_unique<ButtonAtt>(apvts, "virtualMpeOut", virtualMpeButton);

    // Sync initial cached UI state
    cachedVocalMode        = (*apvts.getRawParameterValue("inputMode") > 0.5f);
    cachedOctaveIdx        = std::clamp(static_cast<int>(*apvts.getRawParameterValue("octaveShift")), 0, 4);
    cachedVelocityIdx      = std::clamp(static_cast<int>(*apvts.getRawParameterValue("velocityMode")), 0, 3);
    cachedProfileIdx       = std::clamp(static_cast<int>(*apvts.getRawParameterValue("inputProfile")), 0, 2);
    cachedBassOctEnabled   = (*apvts.getRawParameterValue("bassOctave") > 0.5f);
    cachedSpeakerSafe      = (*apvts.getRawParameterValue("speakerSafe") > 0.5f);
    cachedDryThru          = (*apvts.getRawParameterValue("dryThru") > 0.5f);
    cachedHarmMode         = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 10);
    cachedHarmIntervals    = static_cast<uint16_t>(
        std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("harmIntervals"))), 0, 1023));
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
    presetBaselineMask = cachedSynthMask;
    presetBaselineHarm = cachedHarmMode;
    if (!proc.isStandaloneApp() && cachedSynthMask == 0u) {
        presetBar.setOverrideLabel("midi only");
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

void FretMIDIEditor::parentHierarchyChanged() {
    if (!fretmidi::standalone::isAvailable()) return;
    if (auto* top = getTopLevelComponent()) {
        if (top != this) top->setName("Felt");
    }
}

void FretMIDIEditor::applyTheme() {
    theme = EditorialTheme::make(darkMode);
    lnf.setTheme(theme);
    sendLookAndFeelChange();
    repaint();
}

void FretMIDIEditor::updateWindowGeometry() {
    const int pianoExtra    = showPiano ? 40 : 0;
    const int fretExtra     = showFretboard ? 132 : 0;
    const int settingsExtra = showSettings ? 86 : 0;
    const int totalH        = kBaseHeight + pianoExtra + fretExtra + settingsExtra;

    const bool instVisible = !showSettings;
    for (auto& vb : voiceToggles) vb.setVisible(instVisible);
    harmModeBox.setVisible(instVisible);
    harmKeyBox.setVisible(instVisible);
    harmScaleBox.setVisible(instVisible);
    harmSnapButton.setVisible(instVisible);
    for (auto& ic : harmIntervalCells) ic.setVisible(instVisible);
    warpPad.setVisible(instVisible);
    filterPad.setVisible(instVisible);
    shimmerPad.setVisible(instVisible);
    drivePad.setVisible(instVisible);
    delayPad.setVisible(instVisible);
    reverbPad.setVisible(instVisible);

    const bool setVis = showSettings;
    for (auto& c : profileCells) c.setVisible(setVis);
    sensitivitySlider.setVisible(setVis);
    speakerSafeButton.setVisible(setVis);
    liveModeButton.setVisible(setVis);
    studioModeButton.setVisible(setVis);
    autoLevelsButton.setVisible(setVis);
    settingsLearnButton.setVisible(setVis);
    panicButton.setVisible(setVis);
    audioSetupButton.setVisible(fretmidi::standalone::isAvailable());
    setupAudioDeviceButton.setVisible(setVis && fretmidi::standalone::isAvailable());
    for (auto& c : octaveCells) c.setVisible(setVis);
    for (auto& c : velocityCells) c.setVisible(setVis);
    bassOctButton.setVisible(setVis);
    for (juce::Component* c : std::initializer_list<juce::Component*>{
             &modeBox, &tuningBox, &splitZoneBox, &bendModeBox, &bendRangeBox, &deadzoneBox,
             &scaleTypeBox, &scaleRootBox, &pressureModeBox, &midiChannelBox, &inputChannelBox,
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

    for (int i = 0; i < 10; ++i) {
        const bool active = (effectiveMask & kHarmIntervalBits[i]) != 0u;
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
    holdButton.setButtonText(holdOn ? "hold*" : "hold");

    frontSpeakerSafeButton.setToggleState(cachedSpeakerSafe, juce::dontSendNotification);
    frontSpeakerSafeButton.setButtonText("speaker-safe");
    frontSilenceButton.setToggleState(false, juce::dontSendNotification);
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

    settingsLearnButton.setButtonText(cachedLearnActive ? "cancel"
                                                        : (cachedGuitarCalibrated ? "calibrated" : "calibrate"));
    settingsLearnButton.setToggleState(cachedLearnActive || cachedGuitarCalibrated, juce::dontSendNotification);

    const bool bassOn = cachedBassOctEnabled;
    const bool bassAct = bassOn && cachedBassOct.active;
    bassOctButton.setToggleState(bassOn, juce::dontSendNotification);
    bassOctButton.setButtonText(bassAct ? ("sub " + midiToNoteName(cachedBassOct.emittedMidiNote))
                                        : (bassOn ? "bass -1 on" : "bass -1"));
}

void FretMIDIEditor::updateHeaderAndDrawerStyles() {
    inputGuitarButton.setToggleState(!cachedVocalMode, juce::dontSendNotification);
    inputVocalButton.setToggleState(cachedVocalMode, juce::dontSendNotification);

    settingsButton.setButtonText(showSettings ? "done" : "setup");
    settingsButton.setToggleState(showSettings, juce::dontSendNotification);

    tunerButton.setButtonText(cachedTunerMode ? "tuning" : "tuner");
    tunerButton.setToggleState(cachedTunerMode, juce::dontSendNotification);

    learnLinkButton.setButtonText(cachedLearnActive ? "cancel cal"
                                                    : (cachedGuitarCalibrated ? "calibrated" : "calibrate"));
    learnLinkButton.setToggleState(!cachedVocalMode && (cachedLearnActive || cachedGuitarCalibrated),
                                   juce::dontSendNotification);
    learnLinkButton.setEnabled(!cachedVocalMode);

    fretToggleButton.setToggleState(showFretboard, juce::dontSendNotification);
    keysToggleButton.setToggleState(showPiano, juce::dontSendNotification);

    recButton.setActiveState(cachedMidiRecording, cachedRecNoteCount);
    const bool hasTake = (cachedRecNoteCount > 0);
    saveMidiButton.setActiveState(hasTake && !cachedMidiRecording, cachedRecNoteCount);
    saveMidiButton.setVisible(hasTake);

    const bool showKey = hasDetectedKey && !cachedLearnActive && !cachedTunerMode;
    detectedKeyButton.setVisible(showKey);
    if (showKey) {
        detectedKeyButton.setButtonText(juce::String(kKeyNames[detectedKeyRoot]) + (detectedKeyMinor ? " MIN" : " MAJ"));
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
    activePresetIdx = std::clamp(proc.getCurrentProgram(), 0, kNumPresets - 1);
    presetBar.setPresetIndex(activePresetIdx);
    applyTheme();
    updateWindowGeometry();
}

void FretMIDIEditor::syncForSnapshot(bool expandAdvanced) {
    showSettings = expandAdvanced;
    updateWindowGeometry();
    timerCallback();
    // Snap calm VU ballistics to true live RMS for headless static snapshots
    const float snapRawDb = (cachedRms > 1e-6f) ? std::max(-75.0f, 20.0f * std::log10(cachedRms)) : -75.0f;
    smoothMeterDb = snapRawDb;
    shownMeterDb  = snapRawDb;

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
    proc.applyPendingLatencyOnMessageThread();
    bool uiChanged = false;
    const int inChNow = proc.getActiveInputChannels();
    if (inChNow != cachedActiveInputCh) {
        cachedActiveInputCh = inChNow;
        uiChanged = true;
    }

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

    // Real hardware peak-hold clip LED (~800ms hold whenever sample peak hits >= 0.96)
    if (cachedPeak >= 0.96f) {
        clipHoldTicks = 48;
        uiChanged = true;
    } else if (clipHoldTicks > 0) {
        --clipHoldTicks;
        uiChanged = true;
    }

    // Pull live lock-free wet-synth oscilloscope ring buffer (honest real audio only!)
    proc.copySynthScope(synthScopeBuf.data(), FretMIDIProcessor::kScopeSize);

    if (fretmidi::standalone::isAvailable()) {
        const int buf = fretmidi::standalone::getCurrentBufferSize();
        if (buf > 0 && buf != cachedStandaloneBuf) {
            cachedStandaloneBuf = buf;
            audioSetupButton.setButtonText("audio");
            audioSetupButton.setTooltip("Audio & Mic Settings (" + juce::String(buf) + " smp) - Click to select MacBook Mic or Interface");
        }
    }

    const int curProg = std::clamp(proc.getCurrentProgram(), 0, kNumPresets - 1);
    bool presetJustSwitched = false;
    if (curProg != activePresetIdx) {
        activePresetIdx = curProg;
        presetJustSwitched = true;
        presetBar.setPresetIndex(curProg);
        presetDirty = false;
        presetBar.setDirty(false);
        presetBar.setOverrideLabel({});
    }
    const bool vocalNow = (*apvts.getRawParameterValue("inputMode") > 0.5f);
    if (vocalNow != cachedVocalMode) {
        cachedVocalMode = vocalNow;
        // Clear pitch ribbon when axis geometry switches between Guitar (E2..E4) and Vocal (C2..C6)
        ribbonCount = 0;
        ribbonHead = 0;
        updateHeaderAndDrawerStyles();
        uiChanged = true;
    }

    // Keep all 6 FX pads' secondary 2D axis synced with preset changes & DAW automation
    auto syncPadSec = [this](GraphicArtPad& pad, const char* paramId) {
        if (auto* raw = apvts.getRawParameterValue(paramId)) {
            const float v = raw->load(std::memory_order_relaxed);
            if (std::abs(pad.getSecondaryNorm() - v) > 0.005f) {
                pad.setSecondaryNorm(v);
            }
        }
    };
    syncPadSec(warpPad,    "synthWarpRate");
    syncPadSec(filterPad,  "synthRes");
    syncPadSec(shimmerPad, "synthShimmerColor");
    syncPadSec(drivePad,   "synthDriveBias");
    syncPadSec(delayPad,   "synthDelayTime");
    syncPadSec(reverbPad,  "synthReverbTone");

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

    uint32_t synMaskNow = 0u;
    for (int i = 0; i < 5; ++i) {
        if (*apvts.getRawParameterValue(kSynthParamIds[i]) > 0.5f) {
            synMaskNow |= (1u << static_cast<unsigned>(i));
        }
    }
    const int hModeNow = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 10);
    const uint16_t hMaskNow = static_cast<uint16_t>(
        std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("harmIntervals"))), 0, 1023));
    const bool hSnapNow = (*apvts.getRawParameterValue("harmSnap") > 0.5f);
    if (presetJustSwitched) {
        presetBaselineMask = synMaskNow;
        presetBaselineHarm = hModeNow;
    }
    if (synMaskNow != cachedSynthMask || hModeNow != cachedHarmMode ||
        hMaskNow != cachedHarmIntervals || hSnapNow != cachedHarmSnap) {
        cachedSynthMask = synMaskNow;
        cachedHarmMode = hModeNow;
        cachedHarmIntervals = hMaskNow;
        cachedHarmSnap = hSnapNow;
        if (synMaskNow != 0u) presetBar.setOverrideLabel({});
        const bool dirtyNow = (synMaskNow != presetBaselineMask) || (hModeNow != presetBaselineHarm);
        if (dirtyNow != presetDirty) {
            presetDirty = dirtyNow;
            presetBar.setDirty(presetDirty);
        }
        updateVoiceAndHarmStyles();
    }

    const bool spkSafeNow = (*apvts.getRawParameterValue("speakerSafe") > 0.5f);
    const bool dryNow     = (*apvts.getRawParameterValue("dryThru") > 0.5f);
    const float erleNow   = proc.getBleedErleDb();
    const bool lockedNow  = proc.isBleedDelayLocked();
    const bool sustNow    = proc.isSustainActive();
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

    // Calm studio VU/PPM ballistics on RMS (silky ~300ms release glide, zero jitter/flutter!)
    const float rawDb = (cachedRms > 1e-6f) ? std::max(-75.0f, 20.0f * std::log10(cachedRms)) : -75.0f;
    const float prevSmooth = smoothMeterDb;
    if (rawDb > smoothMeterDb) {
        smoothMeterDb += 0.22f * (rawDb - smoothMeterDb);
    } else {
        smoothMeterDb += 0.055f * (rawDb - smoothMeterDb);
    }
    if (++meterTextTick >= 10) {
        meterTextTick = 0;
        shownMeterDb = shownMeterDb * 0.60f + smoothMeterDb * 0.40f;
    }

    bool anyVoiceNow = (cachedHarmCount > 0);
    if (!anyVoiceNow) {
        for (const auto& v : cachedVoices) {
            if (v.active) { anyVoiceNow = true; break; }
        }
    }
    if (anyVoiceNow) {
        ribbonActiveTail = kRibbonFrames + 4;
    } else if (ribbonActiveTail > 0) {
        --ribbonActiveTail;
    }

    float scopePeakNow = 0.0f;
    for (int i = 0; i < FretMIDIProcessor::kScopeSize; i += 4) {
        scopePeakNow = std::max(scopePeakNow, std::abs(synthScopeBuf[static_cast<size_t>(i)]));
    }

    const bool activeVisual = anyVoiceNow || (ribbonActiveTail > 0) || (scopePeakNow >= 0.0012f) ||
                              (std::abs(smoothMeterDb - prevSmooth) > 0.12f) || (cachedRms >= 0.0005f) ||
                              (clipHoldTicks > 0) || (calToastTicksRemaining > 0) ||
                              cachedLearnActive || cachedTunerMode || draggingGate || uiChanged ||
                              (cachedCal.phase != fretmidi::AutoCalibrator::Phase::Idle);

    if (anyVoiceNow || ribbonActiveTail > 0) {
        updateAutoKeyDetector();
        pushRibbonFrame();
    }

    if (activeVisual) {
        idleRepaintDiv = 0;
        repaint();
    } else if (++idleRepaintDiv >= 10) {
        idleRepaintDiv = 0;
        repaint();
    }
}

// ============================================================================
// Direct Vertical Gate Drag on the Sweet-Spot Meter (-75..-20 dB)
// ============================================================================
void FretMIDIEditor::applyGateFromMeterY(float mouseY) {
    if (sweetTubeRect.getHeight() <= 4.0f) return;
    const float norm = std::clamp(1.0f - (mouseY - (sweetTubeRect.getY() + 1.0f)) / (sweetTubeRect.getHeight() - 2.0f),
                                  0.0f, 1.0f);
    // Tube maps -75 dB (bottom) to 0 dB (top); clamp draggable gate to [-75, -20] dB in 0.5 dB steps
    const float rawDb = -75.0f + norm * 75.0f;
    const float gateDb = std::round(std::clamp(rawDb, -75.0f, -20.0f) * 2.0f) * 0.5f;
    if (auto* p = apvts.getParameter("noiseGateDb")) {
        p->setValueNotifyingHost(p->convertTo0to1(gateDb));
    }
    repaint();
}

void FretMIDIEditor::mouseMove(const juce::MouseEvent& e) {
    const bool overGate = sweetMeterRect.expanded(4, 2).contains(e.getPosition());
    if (overGate != hoveringGate) {
        hoveringGate = overGate;
        setMouseCursor(overGate ? juce::MouseCursor::UpDownResizeCursor : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void FretMIDIEditor::mouseDown(const juce::MouseEvent& e) {
    if (sweetMeterRect.expanded(4, 2).contains(e.getPosition())) {
        draggingGate = true;
        if (auto* p = apvts.getParameter("noiseGateDb")) {
            p->beginChangeGesture();
        }
        applyGateFromMeterY(e.position.y);
    }
}

void FretMIDIEditor::mouseDrag(const juce::MouseEvent& e) {
    if (draggingGate) {
        applyGateFromMeterY(e.position.y);
    }
}

void FretMIDIEditor::mouseUp(const juce::MouseEvent& e) {
    if (draggingGate) {
        draggingGate = false;
        if (auto* p = apvts.getParameter("noiseGateDb")) {
            p->endChangeGesture();
        }
        repaint();
        return;
    }
    if (showFretboard && fretLearnClickRect.contains(e.getPosition())) {
        learnLinkButton.triggerClick();
    }
}

void FretMIDIEditor::mouseDoubleClick(const juce::MouseEvent& e) {
    if (sweetMeterRect.expanded(4, 2).contains(e.getPosition())) {
        if (auto* p = apvts.getParameter("noiseGateDb")) {
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(-64.0f));
            p->endChangeGesture();
        }
        repaint();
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
    // Matte bone-aluminum / Field Black chassis
    g.fillAll(theme.bg);

    drawHeader(g);

    // Subtle TE machined encoder bays behind Input (left) and Mix/Harm (right)
    auto drawBay = [&](juce::Rectangle<float> r) {
        g.setColour(theme.bay);
        g.fillRoundedRectangle(r, 4.0f);
        g.setColour(theme.grid);
        g.drawRoundedRectangle(r.reduced(0.5f), 4.0f, 0.9f);
    };
    drawBay(juce::Rectangle<float>(20.0f, 62.0f, 82.0f, 168.0f));
    drawBay(juce::Rectangle<float>(652.0f, 62.0f, 168.0f, 168.0f));

    // Color-coded TE uppercase encoder labels
    auto drawEncoderLabel = [&](int cx, int y, const char* txt, juce::Colour dotCol) {
        const juce::Font f = teMono(8.6f, true);
        const float tw = measureTextWidth(f, txt);
        const float startX = static_cast<float>(cx) - (tw + 8.0f) * 0.5f;
        g.setColour(dotCol);
        g.fillEllipse(startX, static_cast<float>(y) + 4.5f, 4.5f, 4.5f);
        g.setColour(theme.inkMuted);
        g.setFont(f);
        g.drawText(txt, static_cast<int>(startX + 7.0f), y, static_cast<int>(tw + 4.0f), 14,
                   juce::Justification::centredLeft);
    };
    drawEncoderLabel(61,  72, "INPUT", theme.sage);
    drawEncoderLabel(694, 72, "MIX",   theme.cobalt);
    drawEncoderLabel(778, 72, "HARM",  theme.iris);

    // Quiet slashes inside right encoder bay (`synth / blend / hold` and `speaker-safe / silence`)
    g.setColour(theme.grid);
    g.setFont(teMono(9.0f, false));
    g.drawText("/", 701, 174, 9, 18, juce::Justification::centred);
    g.drawText("/", 751, 174, 9, 18, juce::Justification::centred);
    g.drawText("/", 748, 198, 9, 19, juce::Justification::centred);

    // Subtle sage LED dot beside `speaker-safe` when active
    if (cachedSpeakerSafe) {
        g.setColour(theme.sage);
        g.fillEllipse(658.0f, 205.5f, 4.4f, 4.4f);
    }

    // Quiet technical micro-tag under Input encoder (hidden when Standalone `audio` link sits there)
    if (!fretmidi::standalone::isAvailable()) {
        g.setColour(theme.inkMuted.withAlpha(0.75f));
        g.setFont(teMono(7.8f, false));
        g.drawText("DRAG BAR", 22, 186, 78, 12, juce::Justification::centred);
        g.drawText("FOR GATE", 22, 198, 78, 12, juce::Justification::centred);
    }

    drawSweetSpotMeter(g, sweetMeterRect);

    // Center Hero Screen (PURE Pitch & Chord, or Tuner, or Learn Guitar)
    if (cachedLearnActive) {
        drawLearnGuitarWizard(g, heroCanvasRect);
    } else if (cachedTunerMode) {
        drawProTuner(g, heroCanvasRect);
    } else {
        drawHeroWaveformAndPitch(g, heroCanvasRect);
    }

    // Auto-Levels Calibration banner stays visible even if Tuner or Calibrate Pickup is open
    if (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
        cachedCal.phase == fretmidi::AutoCalibrator::Phase::PlayPrompt) {
        drawCalibrationBanner(g, heroCanvasRect.withTrimmedTop(heroCanvasRect.getHeight() - 42).reduced(8, 5));
    }

    // Optional Flush Architectural 4-Octave Piano Keyboard (toggled via `keys`)
    if (showPiano) {
        drawMiniPianoKeyboard(g, pianoRect);
    }

    // Quiet right-side status whisper on the `fret  keys  calibrate  tuner` strip
    const int stripY = (showPiano ? pianoRect.getBottom() : heroCanvasRect.getBottom()) + 4;
    if (calToastTicksRemaining > 0 && calSummaryToast.isNotEmpty()) {
        g.setColour(theme.sage);
        g.setFont(teMono(8.8f, false));
        g.drawText(calSummaryToast, heroCanvasRect.getX() + 226, stripY,
                   heroCanvasRect.getWidth() - 226, 17, juce::Justification::centredRight);
    } else if (cachedSpeakerSafe) {
        const bool hasErle = (cachedBleedErleDb >= 1.5f);
        juce::String sf = hasErle
            ? ("SAFE -" + juce::String(static_cast<int>(std::lround(cachedBleedErleDb))) + "dB")
            : "SPEAKER-SAFE";
        const int barW = hasErle ? 34 : 0;
        const int txtRight = heroCanvasRect.getRight() - (hasErle ? (barW + 6) : 0);
        g.setColour(theme.sage);
        g.setFont(teMono(8.5f, true));
        g.drawText(sf, heroCanvasRect.getX() + 210, stripY,
                   txtRight - (heroCanvasRect.getX() + 210), 17, juce::Justification::centredRight);
        if (hasErle) {
            auto erleBar = juce::Rectangle<float>(static_cast<float>(heroCanvasRect.getRight() - barW),
                                                  static_cast<float>(stripY + 6),
                                                  static_cast<float>(barW), 5.0f);
            g.setColour(theme.grid);
            g.fillRect(erleBar);
            const float erleFrac = std::clamp(cachedBleedErleDb / 30.0f, 0.0f, 1.0f);
            g.setColour(theme.sage);
            g.fillRect(erleBar.withWidth(std::max(2.0f, erleBar.getWidth() * erleFrac)));
        }
    } else if (cachedStudioMode) {
        g.setColour(theme.inkMuted);
        g.setFont(teMono(8.4f, false));
        g.drawText("STUDIO +12ms", heroCanvasRect.getX() + 226, stripY,
                   heroCanvasRect.getWidth() - 226, 17, juce::Justification::centredRight);
    }

    // Optional Expandable Gallery 6-String Fretboard Drawer (toggled via `fret`)
    if (showFretboard) {
        g.setColour(theme.grid);
        g.drawHorizontalLine(fretboardRect.getY() - 22, 24.0f, static_cast<float>(getWidth() - 24));
        drawFretboard(g, fretboardRect);
    }

    // Crisp 1px hardware seam divider between Upper & Lower Chassis
    g.setColour(theme.hairline);
    g.drawHorizontalLine(lowerDividerY, 24.0f, static_cast<float>(getWidth() - 24));

    if (!showSettings) {
        g.setColour(theme.inkMuted);
        g.setFont(teMono(8.8f, true));
        g.drawText("VOICES", 24, lowerTopY + 1, 64, 18, juce::Justification::centredLeft);

        // ONE honest live wet-synth oscilloscope (dead-flat hairline when silent!)
        drawVoicesWaveformCanvas(g, voicesCanvasRect);

        // Lower-Left Compact Harmonizer header
        const int harmTop = voicesCanvasRect.getBottom() + 12;
        g.setColour(theme.inkMuted);
        g.setFont(teMono(8.8f, true));
        g.drawText("HARMONY", 24, harmTop, 74, 22, juce::Justification::centredLeft);

        g.setColour(theme.grid);
        g.drawVerticalLine(430, static_cast<float>(lowerTopY), static_cast<float>(getHeight() - 20));
    } else {
        drawSettingsBackdrop(g, settingsAreaRect);
    }
}

void FretMIDIEditor::drawHeader(juce::Graphics& g) {
    // Pure geometric Teenage Engineering wordmark: `Felt` + single Vermilion hardware dot
    g.setColour(theme.ink);
    g.setFont(teSans(26.0f, true));
    g.drawText("Felt", 24, 8, 60, 34, juce::Justification::centredLeft);

    g.setColour(theme.vermilion);
    g.fillEllipse(78.0f, 16.0f, 6.2f, 6.2f);
}

void FretMIDIEditor::drawSweetSpotMeter(juce::Graphics& g, juce::Rectangle<int> area) {
    // Driven purely from calm VU/PPM-smoothed RMS + true peak-hold clip LED (ZERO jittery fluttering!)
    const float db     = smoothMeterDb;
    const float gateDb = *apvts.getRawParameterValue("noiseGateDb");
    const bool clip    = (clipHoldTicks > 0) || (db > -2.5f);

    auto tube = juce::Rectangle<float>(static_cast<float>(area.getX() + 6),
                                       static_cast<float>(area.getY() + 2),
                                       11.0f, static_cast<float>(area.getHeight() - 20));
    sweetTubeRect = tube;

    g.setColour(theme.panel);
    g.fillRect(tube);

    auto dbToY = [&](float d) -> float {
        const float n = std::clamp((d + 75.0f) / 75.0f, 0.0f, 1.0f);
        return tube.getBottom() - 1.0f - n * (tube.getHeight() - 2.0f);
    };

    // Shaded sweet-spot target band (-28..-6 dBFS)
    const float sweetTop = dbToY(-6.0f);
    const float sweetBot = dbToY(-28.0f);
    g.setColour(theme.sageWash.withAlpha(theme.dark ? 0.65f : 0.92f));
    g.fillRect(tube.getX() + 1.0f, sweetTop, tube.getWidth() - 2.0f, sweetBot - sweetTop);

    // Rising calm VU level bar
    const float lvlY  = dbToY(db);
    const float fillH = tube.getBottom() - 1.0f - lvlY;
    if (fillH > 0.5f) {
        g.setColour(clip ? theme.vermilion : theme.sage);
        g.fillRect(tube.getX() + 1.5f, lvlY, tube.getWidth() - 3.0f, fillH);
    }
    // Crisp top-of-tube hardware peak-hold clip LED (lights for 800ms whenever sample peak >= 0.96)
    if (clipHoldTicks > 0) {
        g.setColour(theme.vermilion);
        g.fillRect(tube.getX() + 1.0f, tube.getY() + 1.0f, tube.getWidth() - 2.0f, 4.0f);
    }

    // Crisp hardware tube frame
    g.setColour(draggingGate ? theme.vermilion : theme.hairline);
    g.drawRect(tube, 1.0f);

    // DRAGGABLE Vermilion Noise Gate threshold bar + left/right tactile tick chevrons
    const float gateY = dbToY(gateDb);
    const bool activeGate = draggingGate || hoveringGate;
    g.setColour(theme.vermilion);
    g.drawLine(tube.getX() - 4.0f, gateY, tube.getRight() + 4.0f, gateY, activeGate ? 2.0f : 1.5f);

    juce::Path lTick, rTick;
    lTick.startNewSubPath(tube.getX() - 5.5f, gateY - 2.8f);
    lTick.lineTo(tube.getX() - 1.5f, gateY);
    lTick.lineTo(tube.getX() - 5.5f, gateY + 2.8f);
    lTick.closeSubPath();
    rTick.startNewSubPath(tube.getRight() + 5.5f, gateY - 2.8f);
    rTick.lineTo(tube.getRight() + 1.5f, gateY);
    rTick.lineTo(tube.getRight() + 5.5f, gateY + 2.8f);
    rTick.closeSubPath();
    g.fillPath(lTick);
    g.fillPath(rTick);

    // Crisp TE bracket + monospace `SWEET` / `SPOT`
    const float bx = tube.getRight() + 4.0f;
    g.setColour(theme.inkMuted);
    g.drawLine(bx, sweetTop, bx + 4.0f, sweetTop, 0.85f);
    g.drawLine(bx + 4.0f, sweetTop, bx + 4.0f, sweetBot, 0.85f);
    g.drawLine(bx, sweetBot, bx + 4.0f, sweetBot, 0.85f);

    const float midY = 0.5f * (sweetTop + sweetBot);
    g.setColour(theme.inkMuted);
    g.setFont(teMono(7.5f, false));
    g.drawText("SWEET", static_cast<int>(bx + 7.0f), static_cast<int>(midY - 10.0f), 36, 10, juce::Justification::centredLeft);
    g.drawText("SPOT",  static_cast<int>(bx + 7.0f), static_cast<int>(midY + 0.0f),  36, 10, juce::Justification::centredLeft);

    // Calm throttled (~6 Hz) numeric readout directly below tube (zero flicker!)
    const bool showGateTxt = draggingGate || hoveringGate;
    g.setColour(draggingGate ? theme.vermilion : (clip ? theme.vermilion : theme.inkMuted));
    g.setFont(teMono(7.8f, draggingGate));
    juce::String botStr;
    if (showGateTxt) {
        botStr = juce::String::formatted("G %.0f", gateDb);
    } else if (shownMeterDb < -68.0f) {
        botStr = "--";
    } else {
        botStr = juce::String::formatted("%.0f dB", shownMeterDb);
    }
    g.drawText(botStr, area.getX(), area.getBottom() - 14, area.getWidth(), 13, juce::Justification::centredLeft);
}

void FretMIDIEditor::drawHeroWaveformAndPitch(juce::Graphics& g, juce::Rectangle<int> area) {
    // PURE, CALM Real-Time Pitch & Chord Screen (NO competing input wave, ZERO idle wiggle, NO cluttered right-edge boxes!)
    auto frame = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(frame);

    const float axisRight = frame.getX() + 26.0f;
    const float nowX      = frame.getRight() - 14.0f;
    const float plotTop   = frame.getY() + 18.0f;
    const float plotBot   = frame.getBottom() - 14.0f;
    const float plotH     = plotBot - plotTop;
    const float plotW     = nowX - axisRight;

    // Adaptive axis: 6 evenly spaced open guitar strings in Guitar Mode,
    // or 5 evenly spaced linear octaves (C2..C6) in Vocal Mode!
    const int tuningIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 3);
    const auto& openStr = kTuningOpenMidi[tuningIdx];
    const float e4TopY  = plotTop + plotH * 0.14f;  // clean headroom above high E4 / C6
    const float e2BotY  = plotBot;
    const float strSpan = (e2BotY - e4TopY) / 5.0f; // exact equal spacing between all 6 guitar strings
    const float vocSpan = (e2BotY - e4TopY) / 4.0f; // exact equal spacing across C2, C3, C4, C5, C6

    auto midiToY = [&](float m) -> float {
        if (cachedVocalMode) {
            constexpr float vLo = 36.0f;  // C2
            constexpr float vHi = 84.0f;  // C6
            if (m <= vLo) {
                return std::min(plotBot + 6.0f, e2BotY + (vLo - m) * (vocSpan / 12.0f));
            }
            if (m >= vHi) {
                const float nHi = std::clamp((m - vHi) / 12.0f, 0.0f, 1.0f);
                return e4TopY - nHi * (e4TopY - (frame.getY() + 8.0f));
            }
            return e2BotY - ((m - vLo) / (vHi - vLo)) * (e2BotY - e4TopY);
        }
        const float lo = static_cast<float>(openStr[0]);
        const float hi = static_cast<float>(openStr[5]);
        if (m <= lo) {
            return std::min(plotBot + 6.0f, e2BotY + (lo - m) * (strSpan / 5.0f));
        }
        if (m >= hi) {
            const float nHi = std::clamp((m - hi) / 24.0f, 0.0f, 1.0f);
            return e4TopY - nHi * (e4TopY - (frame.getY() + 8.0f));
        }
        for (int s = 0; s < 5; ++s) {
            const float a = static_cast<float>(openStr[s]);
            const float b = static_cast<float>(openStr[s + 1]);
            if (m <= b) {
                const float frac = (b > a) ? ((m - a) / (b - a)) : 0.0f;
                const float yA = e2BotY - static_cast<float>(s) * strSpan;
                const float yB = e2BotY - static_cast<float>(s + 1) * strSpan;
                return yA + frac * (yB - yA);
            }
        }
        return e4TopY;
    };

    if (cachedVocalMode) {
        static constexpr const char* kVocalOctNames[5] = {"C2", "C3", "C4", "C5", "C6"};
        for (int o = 0; o < 5; ++o) {
            const float gy = e2BotY - static_cast<float>(o) * vocSpan;
            g.setColour(theme.gridLight);
            g.drawHorizontalLine(static_cast<int>(std::lround(gy)), axisRight, frame.getRight() - 4.0f);

            g.setColour(theme.inkMuted.withAlpha(0.84f));
            g.setFont(teMono(7.6f, false));
            g.drawText(kVocalOctNames[o], static_cast<int>(frame.getX() + 3.0f), static_cast<int>(std::lround(gy)) - 5,
                       20, 10, juce::Justification::centredRight);
        }
    } else {
        for (int s = 0; s < 6; ++s) {
            const float gy = e2BotY - static_cast<float>(s) * strSpan;
            g.setColour(theme.gridLight);
            g.drawHorizontalLine(static_cast<int>(std::lround(gy)), axisRight, frame.getRight() - 4.0f);

            g.setColour(theme.inkMuted.withAlpha(0.84f));
            g.setFont(teMono(7.6f, false));
            g.drawText(kTuningStringNames[tuningIdx][s], static_cast<int>(frame.getX() + 3.0f), static_cast<int>(std::lround(gy)) - 5,
                       20, 10, juce::Justification::centredRight);
        }
    }

    int activeVoices = 0;
    for (const auto& v : cachedVoices) {
        if (v.active) ++activeVoices;
    }

    // Minimal clean screen corner stamp
    g.setColour(theme.inkMuted.withAlpha(0.60f));
    g.setFont(teMono(7.5f, false));
    g.drawText(cachedVocalMode ? "VOCAL PITCH" : "PITCH",
               static_cast<int>(axisRight + 6.0f), area.getY() + 6, 78, 10, juce::Justification::centredLeft);

    // Subtle vertical playhead hairline on right
    g.setColour(theme.grid);
    g.drawVerticalLine(static_cast<int>(nowX), frame.getY() + 6.0f, frame.getBottom() - 6.0f);

    // Draw clean scrolling pitch & harmony contour lines (ONLY when active notes exist!)
    {
        juce::Graphics::ScopedSaveState ss(g);
        g.reduceClipRegion(juce::Rectangle<float>(axisRight, frame.getY() + 2.0f,
                                                  nowX - axisRight + 2.0f, frame.getHeight() - 4.0f).toNearestInt());

        const float stepX = plotW / static_cast<float>(kRibbonFrames - 1);
        const int nFrames = ribbonCount;
        bool anyRibbonDrawn = false;

        if (nFrames >= 2) {
            // Harmony trails (Soft Iris)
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
                    g.setColour(theme.iris.withAlpha(0.75f * fade));
                    g.drawLine(x0, y, x1, y, 1.6f);
                    anyRibbonDrawn = true;
                }
            }

            // Guitar voice pitch trails (Field Sage, warming to Vermilion on pitch bends)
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
                    const float velScale = 0.62f + 0.38f * std::clamp(s1.velocity, 0.0f, 1.0f);

                    const float bendAmt = std::clamp(std::abs(s1.bendSemis) / 1.5f, 0.0f, 1.0f);
                    const juce::Colour col = s1.latched
                        ? theme.iris
                        : ((std::abs(s1.bendSemis) > 0.16f)
                               ? theme.sage.interpolatedWith(theme.vermilion, bendAmt)
                               : theme.sage);

                    g.setColour(col.withAlpha(0.14f * fade * velScale));
                    g.drawLine(x0, y0, x1, y1, 6.2f * velScale);
                    g.setColour(col.withAlpha(0.95f * fade));
                    g.drawLine(x0, y0, x1, y1, 2.2f);
                    anyRibbonDrawn = true;
                }
            }
        }

        // Completely calm, still idle state (ZERO wiggling!)
        if (!anyRibbonDrawn && activeVoices == 0) {
            const float midY = frame.getCentreY();
            const bool noMic = fretmidi::standalone::isAvailable() && (cachedActiveInputCh == 0);
            const float promptW = noMic ? 220.0f : 114.0f;
            auto promptRect = juce::Rectangle<float>(axisRight + (plotW - promptW) * 0.5f,
                                                     midY - 11.0f, promptW, 22.0f);
            g.setColour(theme.panel);
            g.fillRect(promptRect);
            g.setColour(noMic ? theme.vermilion : theme.inkMuted.withAlpha(0.70f));
            g.setFont(noMic ? teMono(9.6f, true) : teSans(12.5f, false));
            g.drawText(noMic ? "no mic input - click audio"
                             : (cachedVocalMode ? "sing a note..." : "play a note..."),
                       promptRect.toNearestInt(), juce::Justification::centred);
        }
    }

    // Crisp clean playhead dots (ZERO redundant E2/B2/E3/G#3/B3/E4 boxes cluttering the right edge!)
    for (int h = 0; h < cachedHarmCount; ++h) {
        const float hy = midiToY(static_cast<float>(cachedHarmNotes[static_cast<size_t>(h)]));
        g.setColour(theme.iris);
        g.fillEllipse(nowX - 2.6f, hy - 2.6f, 5.2f, 5.2f);
    }
    const FretMIDIProcessor::VoiceUI* primaryVocalVoice = nullptr;
    for (const auto& v : cachedVoices) {
        if (!v.active) continue;
        if (!primaryVocalVoice) primaryVocalVoice = &v;
        const int n = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
        const float vy = midiToY(static_cast<float>(n) + v.bendSemitones);
        const float bendAmt = std::clamp(std::abs(v.bendSemitones) / 1.5f, 0.0f, 1.0f);
        const juce::Colour col = v.latched ? theme.iris
                                           : (std::abs(v.bendSemitones) > 0.16f
                                                  ? theme.sage.interpolatedWith(theme.vermilion, bendAmt)
                                                  : theme.sage);
        g.setColour(col);
        g.fillEllipse(nowX - 3.6f, vy - 3.6f, 7.2f, 7.2f);
        g.setColour(theme.panel);
        g.fillEllipse(nowX - 1.3f, vy - 1.3f, 2.6f, 2.6f);
    }

    // Bold clean geometric live ChordLab chord readout top-right (or live sung note + cents in Vocal Mode)
    const juce::String chordStr = detectChordLabel(cachedVoices);
    if (chordStr.isNotEmpty()) {
        g.setColour(theme.ink);
        g.setFont(teSans(20.0f, true));
        g.drawText(chordStr, area.getRight() - 124, area.getY() + 6, 112, 24, juce::Justification::centredRight);
        g.setColour(theme.cobalt);
        g.fillRect(static_cast<float>(area.getRight() - 48), static_cast<float>(area.getY() + 30), 36.0f, 2.0f);
    } else if (cachedVocalMode && primaryVocalVoice != nullptr) {
        const int vn = (primaryVocalVoice->emittedMidiNote > 0) ? primaryVocalVoice->emittedMidiNote : primaryVocalVoice->midiNote;
        const int cts = static_cast<int>(std::lround(primaryVocalVoice->bendSemitones * 100.0f));
        g.setColour(theme.ink);
        g.setFont(teSans(19.0f, true));
        g.drawText(midiToNoteName(vn), area.getRight() - 96, area.getY() + 5, 84, 22, juce::Justification::centredRight);
        g.setColour(std::abs(cts) <= 10 ? theme.sage : theme.vermilion);
        g.setFont(teMono(8.0f, true));
        g.drawText(juce::String::formatted("%+d ct", cts), area.getRight() - 96, area.getY() + 26, 84, 12,
                   juce::Justification::centredRight);
    }

    // Crisp TE 1.1px instrument screen bezel
    g.setColour(theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.1f);
}

void FretMIDIEditor::drawMiniPianoKeyboard(juce::Graphics& g, juce::Rectangle<int> area) {
    constexpr int kFirstMidi = 36;  // C2 (covers Drop C & Drop D!)
    constexpr int kLastMidi  = 88;  // E6
    constexpr int kNumWhite  = 31;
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

        if (m == 36 || m == 48 || m == 60 || m == 72 || m == 88) {
            g.setColour(isGtr ? theme.bg : (isHrm ? theme.ink : theme.inkMuted.withAlpha(0.78f)));
            g.setFont(teMono(7.0f, m == 60 || isGtr));
            g.drawText(midiToNoteName(m), kr.toNearestInt().withTrimmedTop(static_cast<int>(keyH) - 11),
                       juce::Justification::centred, false);
        }
        ++wIdx;
    }

    g.setColour(theme.keyDivider.withAlpha(0.75f));
    for (int i = 1; i < kNumWhite; ++i) {
        const float vx = std::round(x0 + static_cast<float>(i) * wkW) + 0.5f;
        g.drawLine(vx, y0, vx, y0 + keyH, 0.85f);
    }

    const float bkW = wkW * 0.62f;
    const float bkH = keyH * 0.60f;
    wIdx = 0;
    for (int m = kFirstMidi; m <= kLastMidi; ++m) {
        if (!kIsBlack[m % 12]) { ++wIdx; continue; }
        const float boundaryX = x0 + static_cast<float>(wIdx) * wkW;
        juce::Rectangle<float> br(boundaryX - bkW * 0.5f, y0, bkW, bkH);

        const float vel = guitarVel[static_cast<size_t>(m)];
        const bool isGtr = (vel > 0.0f);
        const bool isHrm = !isGtr && harmActive[static_cast<size_t>(m)];

        if (isGtr) {
            g.setColour(guitarLatch[static_cast<size_t>(m)] ? theme.iris : theme.sage);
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

    g.setColour(theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.0f);
}

void FretMIDIEditor::drawVoicesWaveformCanvas(juce::Graphics& g, juce::Rectangle<int> area) {
    // ONE HONEST Real-Time Wet-Synth Oscilloscope:
    // DEAD-FLAT still horizontal hairline when silent; real live audio waveform ONLY when playing!
    auto frame = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(frame);

    const float midY = frame.getCentreY();
    const float x0   = frame.getX() + 10.0f;
    const float w    = frame.getWidth() - 20.0f;
    const float ampH = frame.getHeight() * 0.40f;

    // Subtle TE oscilloscope graticule marks (zero idle animation!)
    g.setColour(theme.gridLight);
    for (int q = 1; q <= 3; ++q) {
        const float gx = frame.getX() + frame.getWidth() * (static_cast<float>(q) * 0.25f);
        g.drawVerticalLine(static_cast<int>(gx), frame.getY() + 6.0f, frame.getBottom() - 6.0f);
    }
    g.drawHorizontalLine(static_cast<int>(std::lround(midY)), frame.getX() + 2.0f, frame.getRight() - 2.0f);

    // Subtle TE micro-stamps inside screen corners
    g.setColour(theme.inkMuted.withAlpha(0.55f));
    g.setFont(teMono(7.5f, false));
    g.drawText("SCOPE", area.getX() + 8, area.getY() + 6, 56, 10, juce::Justification::centredLeft);

    // Measure REAL wet-synth audio buffer
    float synthPeak = 0.0f;
    for (float s : synthScopeBuf) synthPeak = std::max(synthPeak, std::abs(s));

    {
        juce::Graphics::ScopedSaveState ss(g);
        g.reduceClipRegion(frame.reduced(2.0f).toNearestInt());

        if (synthPeak >= 0.0015f) {
            // Lock onto rising zero-crossing for crisp jitter-free hardware oscilloscope waveform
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

            juce::Path mainWave;
            juce::Path mainFill;
            for (int i = 0; i < drawLen; ++i) {
                const float u   = static_cast<float>(i) / static_cast<float>(drawLen - 1);
                const float win = std::min(1.0f, std::min(u, 1.0f - u) * 14.0f);
                const float px  = x0 + u * w;
                const float py  = midY - std::clamp(synthScopeBuf[static_cast<size_t>(trig + i)] * scale * win,
                                                    -ampH * 1.10f, ampH * 1.10f);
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

            g.setColour(theme.sage.withAlpha(theme.dark ? 0.16f : 0.12f));
            g.fillPath(mainFill);
            g.setColour(theme.sage);
            g.strokePath(mainWave, juce::PathStrokeType(1.85f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        } else {
            // HONEST SILENT STATE: crisp, calm, dead-flat horizontal hairline (ZERO fake wiggle!)
            g.setColour(theme.sage.withAlpha(0.60f));
            g.drawLine(x0, midY, x0 + w, midY, 1.25f);
        }
    }

    // Bottom-right monospace active voice stack stamp
    juce::String stackLabel;
    for (int i = 0; i < 5; ++i) {
        if ((cachedSynthMask & (1u << static_cast<unsigned>(i))) != 0u) {
            if (stackLabel.isNotEmpty()) stackLabel += " + ";
            stackLabel += juce::String(kVoiceLabels[i]).toUpperCase();
        }
    }
    if (stackLabel.isEmpty()) stackLabel = "MIDI ONLY";
    g.setColour(theme.inkMuted.withAlpha(0.72f));
    g.setFont(teMono(8.2f, false));
    g.drawText(stackLabel, area.getX() + 10, area.getBottom() - 17, area.getWidth() - 18, 12,
               juce::Justification::centredRight);

    g.setColour(theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.1f);
}

void FretMIDIEditor::drawFretboard(juce::Graphics& g, juce::Rectangle<int> area) {
    const int hdrY = area.getY() - 18;
    g.setColour(theme.inkMuted);
    g.setFont(teMono(8.8f, true));
    g.drawText("FRETBOARD", area.getX(), hdrY, 74, 15, juce::Justification::centredLeft);
    fretLearnClickRect = {};

    const int tuningIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 3);

    auto frame = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(frame);

    const int nutX     = area.getX() + 12;
    const int rightX   = area.getRight() - 10;
    const int numFrets = 22;
    const int boardTop = area.getY() + 8;
    const int boardBot = area.getBottom() - 16;
    const int boardH   = boardBot - boardTop;
    const float fretW  = static_cast<float>(rightX - nutX) / static_cast<float>(numFrets);

    g.setColour(theme.bay.withAlpha(0.45f));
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
        g.setFont(teMono(7.6f, false));
        g.drawText(juce::String(f), static_cast<int>(cx - 9.0f), boardBot + 1, 18, 12, juce::Justification::centred);
    }

    const bool preferHex = (*apvts.getRawParameterValue("hexStringMpe") > 0.5f);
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
            g.setColour(theme.vermilion);
            g.strokePath(p, juce::PathStrokeType(thick + 0.35f));
        } else {
            g.setColour(lit ? (pn->voice.latched ? theme.iris : theme.sage) : theme.inkMuted.withAlpha(0.45f));
            g.drawLine(x0, y, x1, y, lit ? (thick + 0.35f) : thick);
        }
    }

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
                                           : (std::abs(v.bendSemitones) > 0.16f ? theme.vermilion : theme.sage);
        auto cap = juce::Rectangle<float>(cx - 12.0f, cy - 6.0f, 24.0f, 12.0f);
        g.setColour(col);
        g.fillRoundedRectangle(cap, 6.0f);
        g.setColour(theme.bg);
        g.setFont(teMono(7.4f, true));
        g.drawText(midiToNoteName(v.midiNote), cap.toNearestInt(), juce::Justification::centred);
    }

    g.setColour(theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.0f);
}

void FretMIDIEditor::drawProTuner(juce::Graphics& g, juce::Rectangle<int> area) {
    const bool det    = cachedTuner.detected;
    const float cents = cachedTuner.cents;
    const bool inTune = det && (std::abs(cents) <= 3.0f);
    const juce::Colour col = !det ? theme.inkMuted : (inTune ? theme.sage : theme.vermilion);

    auto frame = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(frame);

    g.setColour(theme.inkMuted);
    g.setFont(teMono(8.2f, false));
    g.drawText("TUNER / A4 = 440 HZ", area.getX() + 12, area.getY() + 7, 170, 14, juce::Justification::centredLeft);

    g.setColour(theme.vermilion);
    g.setFont(teMono(8.2f, true));
    g.drawText("MIDI MUTED", area.getRight() - 90, area.getY() + 7, 78, 14, juce::Justification::centredRight);

    const int cx = area.getCentreX();
    g.setColour(det ? (inTune ? theme.sage : theme.ink) : theme.inkMuted.withAlpha(0.45f));
    g.setFont(teSans(40.0f, true));
    g.drawText(det ? midiToNoteName(cachedTuner.midiNote) : "--",
               cx - 65, area.getY() + 26, 130, 46, juce::Justification::centred);

    if (det) {
        const juce::String info = juce::String::formatted("%.1f HZ  ", cachedTuner.freqHz)
                                + (inTune ? "IN TUNE" : juce::String::formatted("%+.1f CT", cents));
        g.setColour(col);
        g.setFont(teMono(9.2f, inTune));
        g.drawText(info, cx - 100, area.getY() + 73, 200, 15, juce::Justification::centred);
    } else {
        g.setColour(theme.inkMuted.withAlpha(0.75f));
        g.setFont(teSans(11.5f, false));
        g.drawText(cachedVocalMode ? "sing a steady note..." : "pluck any open string...",
                   cx - 100, area.getY() + 73, 200, 16, juce::Justification::centred);
    }

    const float sx0 = static_cast<float>(area.getX() + 34);
    const float sx1 = static_cast<float>(area.getRight() - 34);
    const float sw  = sx1 - sx0;
    const float smid = 0.5f * (sx0 + sx1);
    const float sy  = static_cast<float>(area.getY() + 105);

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
        g.setFont(teMono(7.6f, tv == 0));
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

    const int rowY = area.getBottom() - 30;
    if (cachedVocalMode) {
        static constexpr const char* kVocalOctNames[5] = {"C2", "C3", "C4", "C5", "C6"};
        const int activeOct = det ? std::clamp((cachedTuner.midiNote - 36) / 12, 0, 4) : -1;
        const int cellW = 64;
        const int rowX = cx - (5 * cellW) / 2;
        for (int o = 0; o < 5; ++o) {
            auto cr = juce::Rectangle<float>(static_cast<float>(rowX + o * cellW), static_cast<float>(rowY),
                                             static_cast<float>(cellW + (o < 4 ? 1 : 0)), 21.0f);
            const bool isT = (o == activeOct);
            g.setColour(isT ? (inTune ? theme.sage : theme.ink) : theme.panel);
            g.fillRect(cr);
            g.setColour(theme.hairline);
            g.drawRect(cr.reduced(0.5f), 1.0f);
            g.setColour(isT ? theme.bg : theme.inkMuted);
            g.setFont(teMono(8.8f, isT));
            g.drawText(kVocalOctNames[o], cr.toNearestInt(), juce::Justification::centred);
        }
    } else {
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
        for (int s = 0; s < 6; ++s) {
            auto cr = juce::Rectangle<float>(static_cast<float>(rowX + s * cellW), static_cast<float>(rowY),
                                             static_cast<float>(cellW + (s < 5 ? 1 : 0)), 21.0f);
            const bool isT = (s == nearestStr);
            g.setColour(isT ? (inTune ? theme.sage : theme.ink) : theme.panel);
            g.fillRect(cr);
            g.setColour(theme.hairline);
            g.drawRect(cr.reduced(0.5f), 1.0f);
            g.setColour(isT ? theme.bg : theme.inkMuted);
            g.setFont(teMono(8.8f, isT));
            g.drawText(kTuningStringNames[tIdx][s], cr.toNearestInt(), juce::Justification::centred);
        }
    }

    g.setColour(inTune ? theme.sage : theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.1f);
}

void FretMIDIEditor::drawLearnGuitarWizard(juce::Graphics& g, juce::Rectangle<int> area) {
    const int curStr     = std::clamp(cachedLearn.currentString, 0, 5);
    const bool capturing = (cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::Capturing);
    const bool cooldown  = (cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::NextCooldown);

    auto frame = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(frame);

    g.setColour(theme.ink);
    g.setFont(teMono(9.2f, true));
    g.drawText("CALIBRATE PICKUP", area.getX() + 14, area.getY() + 8, 130, 15, juce::Justification::centredLeft);

    g.setColour(theme.inkMuted);
    g.setFont(teMono(8.0f, false));
    g.drawText("5S PICKUP PROFILE / MIDI MUTED", area.getX() + 144, area.getY() + 9, 240, 14,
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
        g.setColour(done ? theme.sageWash : (isCur ? theme.bay : theme.panel));
        g.fillRect(cr);
        g.setColour(done ? theme.sage : (isCur ? theme.ink : theme.grid));
        g.drawRect(cr, isCur ? 1.3f : 1.0f);

        g.setColour(done ? theme.sage : (isCur ? theme.ink : theme.inkMuted));
        g.setFont(teSans(18.0f, true));
        g.drawText(kStrNames[s], cr.toNearestInt().withHeight(36).translated(0, 8), juce::Justification::centred);

        auto bar = juce::Rectangle<float>(cr.getX() + 8.0f, cr.getBottom() - 16.0f, cr.getWidth() - 16.0f, 6.0f);
        if (done) {
            g.setColour(theme.sage);
            g.setFont(teMono(8.0f, true));
            g.drawText("DONE", cr.toNearestInt().withTrimmedTop(46), juce::Justification::centred);
        } else if (isCur) {
            g.setColour(theme.grid);
            g.fillRect(bar);
            if (capturing && cachedLearn.progress > 0.0f) {
                const float frac = std::clamp(cachedLearn.progress, 0.0f, 1.0f);
                g.setColour(theme.sage);
                g.fillRect(bar.withWidth(bar.getWidth() * frac));
            }
        } else {
            g.setColour(theme.inkMuted.withAlpha(0.5f));
            g.setFont(teMono(7.8f, false));
            g.drawText("WAIT", cr.toNearestInt().withTrimmedTop(46), juce::Justification::centred);
        }
    }

    juce::String prompt = cooldown
        ? "let the string quiet slightly, then pluck the next string..."
        : (capturing
               ? ("hold open " + juce::String(kStrNames[curStr]) + " ringing cleanly...")
               : ("step " + juce::String(curStr + 1) + " of 6: pluck open " + juce::String(kStrNames[curStr]) + " once"));

    g.setColour(theme.ink);
    g.setFont(teMedium(11.5f));
    g.drawText(prompt, area.getX() + 14, area.getBottom() - 44, area.getWidth() - 120, 18,
               juce::Justification::centredLeft);

    const juce::String sub = cachedLearn.hasDetectedPitch
        ? ("HEARING " + midiToNoteName(cachedLearn.detectedMidi))
        : "SAVED AUTOMATICALLY ACROSS SESSIONS";
    g.setColour(theme.inkMuted);
    g.setFont(teMono(8.0f, false));
    g.drawText(sub, area.getX() + 14, area.getBottom() - 24, area.getWidth() - 120, 14,
               juce::Justification::centredLeft);

    g.setColour(theme.hairline);
    g.drawRect(frame.reduced(0.5f), 1.1f);
}

void FretMIDIEditor::drawCalibrationBanner(juce::Graphics& g, juce::Rectangle<int> area) {
    const bool phaseA = (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor);
    const juce::Colour col = phaseA ? theme.sage : theme.vermilion;
    auto r = area.toFloat();
    g.setColour(theme.panel);
    g.fillRect(r);
    g.setColour(col);
    g.drawRect(r, 1.0f);

    g.setFont(teMono(8.2f, true));
    g.drawText(phaseA ? "LEVELS 1/2: HANDS OFF STRINGS"
                      : "LEVELS 2/2: PLAY A FIRM CHORD & SOFT NOTE",
               area.getX() + 8, area.getY() + 3, area.getWidth() - 72, 13, juce::Justification::centredLeft);
    g.setColour(theme.ink);
    g.drawText(juce::String::formatted("%.1f dB", cachedCal.liveRawDb),
               area.getRight() - 62, area.getY() + 3, 54, 13, juce::Justification::centredRight);

    auto bar = juce::Rectangle<float>(r.getX() + 8.0f, r.getBottom() - 10.0f, r.getWidth() - 16.0f, 5.0f);
    g.setColour(theme.grid);
    g.fillRect(bar);
    const float prog = std::clamp(cachedCal.totalProgress, 0.0f, 1.0f);
    if (prog > 0.0f) {
        g.setColour(col);
        g.fillRect(bar.withWidth(bar.getWidth() * prog));
    }
}

void FretMIDIEditor::drawSettingsBackdrop(juce::Graphics& g, juce::Rectangle<int> area) {
    const int y0 = area.getY();
    const int y1 = area.getBottom();

    g.setColour(theme.grid);
    g.drawVerticalLine(280, static_cast<float>(y0), static_cast<float>(y1));
    g.drawVerticalLine(552, static_cast<float>(y0), static_cast<float>(y1));

    auto drawHeading = [&](int x, int y, int w, const char* txt) {
        g.setColour(theme.inkMuted);
        g.setFont(teMono(8.2f, true));
        g.drawText(txt, x, y, w, 13, juce::Justification::centredLeft);
    };

    // Col 1 (x = 24..266)
    drawHeading(24, y0,       120, "INPUT PROFILE");
    drawHeading(24, y0 + 44,  120, "SENSITIVITY");
    const int sensPct = static_cast<int>(std::lround(*apvts.getRawParameterValue("sensitivity") * 100.0f));
    g.setColour(theme.ink);
    g.setFont(teMono(8.4f, false));
    g.drawText(juce::String(sensPct) + "%", 210, y0 + 44, 56, 13, juce::Justification::centredRight);

    drawHeading(24, y0 + 86,  140, "ACOUSTIC SAFETY");
    drawHeading(24, y0 + 130, 140, "ENGINE LATENCY");
    drawHeading(24, y0 + 174, 140, "OCTAVE TRANSPOSE");
    drawHeading(24, y0 + 218, 140, "VELOCITY CURVE");

    // Col 2 (x = 294..538)
    drawHeading(294, y0,       116, "PLAY MODE");
    drawHeading(418, y0,       116, "LOWEST NOTE");
    drawHeading(294, y0 + 50,  116, "NECK SPLIT");
    drawHeading(418, y0 + 50,  116, "BEND STYLE");
    drawHeading(294, y0 + 100, 116, "BEND RANGE");
    drawHeading(418, y0 + 100, 116, "PITCH STABILITY");
    drawHeading(294, y0 + 150, 116, "SCALE LOCK");
    drawHeading(418, y0 + 150, 116, "SCALE KEY");
    drawHeading(294, y0 + 200, 116, "MPE PRESSURE");
    drawHeading(418, y0 + 200, 116, "SUB-BASS");

    // Col 3 (x = 566..816)
    if (fretmidi::standalone::isAvailable()) {
        drawHeading(566, y0, 78, "MIDI CH");
        drawHeading(650, y0, 76, "INPUT CH");
    } else {
        drawHeading(566, y0, 116, "MIDI CHANNEL");
        drawHeading(690, y0, 126, "INPUT CHANNEL");
    }
    drawHeading(566, y0 + 56,  180, "MPE & EXPRESSION");
    drawHeading(566, y0 + 144, 180, "VIRTUAL HEX STRING MATRIX");

    const bool mpeLive = proc.isVirtualMidiActive();
    const juce::String status = (mpeLive ? "COREMIDI MPE OUT" : "VST3 MIDI")
                              + juce::String::formatted("  |  %.0f%% CPU", cachedCpu);
    g.setColour(theme.inkMuted);
    g.setFont(teMono(8.0f, false));
    g.drawText(status, 566, y1 - 14, 250, 13, juce::Justification::centredLeft);
}

// ============================================================================
// Responsive Layout (Zero Overlaps, Clean Symmetric TE Hardware Grid)
// ============================================================================
void FretMIDIEditor::resized() {
    // Header (y = 0..48): Felt.  [guitar|vocal]  [presetBar]  [rec][save]  [theme][setup]
    inputGuitarButton.setBounds(96, 11, 61, 26);
    inputVocalButton.setBounds(156, 11, 61, 26);
    presetBar.setBounds(232, 10, 336, 28);
    recButton.setBounds(574, 10, 28, 28);
    saveMidiButton.setBounds(606, 10, 28, 28);
    themeButton.setBounds(722, 12, 24, 24);
    settingsButton.setBounds(752, 10, 64, 28);

    // Upper Hero Stage: Left Encoder Bay, Draggable Gate/Sweet-Spot Meter, Center Screen, Right Encoder Bay
    inputDial.setBounds(25, 92, 72, 72);
    audioSetupButton.setBounds(24, 186, 74, 22);

    sweetMeterRect = juce::Rectangle<int>(108, 62, 62, 182);
    heroCanvasRect = juce::Rectangle<int>(178, 62, 464, 168);

    // Auto-detected key link top-left beside PITCH / VOCAL PITCH stamp (ZERO collision!)
    detectedKeyButton.setBounds(heroCanvasRect.getX() + 96, heroCanvasRect.getY() + 3, 62, 16);

    // Learn Guitar inline wizard buttons inside bottom-right of hero canvas
    learnSkipButton.setBounds(heroCanvasRect.getRight() - 102, heroCanvasRect.getBottom() - 32, 42, 20);
    learnResetButton.setBounds(heroCanvasRect.getRight() - 54, heroCanvasRect.getBottom() - 32, 44, 20);

    // Optional Flush Architectural Piano Keyboard (C2-E6)
    int canvasBottom = heroCanvasRect.getBottom();
    if (showPiano) {
        pianoRect = juce::Rectangle<int>(heroCanvasRect.getX(), heroCanvasRect.getBottom() - 1,
                                         heroCanvasRect.getWidth(), 39);
        canvasBottom = pianoRect.getBottom();
    } else {
        pianoRect = {};
    }

    // Inline Utility Strip directly below Hero Screen: `fret`  `keys`  `calibrate`  `tuner` (equal visual gaps!)
    const int microY = canvasBottom + 4;
    fretToggleButton.setBounds(heroCanvasRect.getX(),       microY, 28, 18);
    keysToggleButton.setBounds(heroCanvasRect.getX() + 38,  microY, 32, 18);
    learnLinkButton.setBounds(heroCanvasRect.getX() + 80,   microY, 58, 18);
    tunerButton.setBounds(heroCanvasRect.getX() + 144,      microY, 44, 18);

    // Right Machined Encoder Bay: `MIX` + `HARM` dials + `synth / blend / hold` + `speaker-safe / silence`
    mixDial.setBounds(658, 92, 72, 72);
    harmDial.setBounds(742, 92, 72, 72);
    monitorSynthButton.setBounds(660, 174, 40, 18);
    monitorBlendButton.setBounds(710, 174, 40, 18);
    holdButton.setBounds(760, 174, 46, 18);
    frontSpeakerSafeButton.setBounds(664, 198, 82, 19);
    frontSilenceButton.setBounds(758, 198, 52, 19);

    int cursorY = microY + 28;  // 262 in default clean view

    if (showFretboard) {
        fretboardRect = juce::Rectangle<int>(24, cursorY + 22, getWidth() - 48, 98);
        cursorY = fretboardRect.getBottom() + 12;
    } else {
        fretboardRect = {};
    }

    lowerDividerY = cursorY;
    lowerTopY     = lowerDividerY + 11;

    if (!showSettings) {
        const int vWidths[5] = {46, 52, 50, 48, 46};
        int vx = 414;
        for (int i = 4; i >= 0; --i) {
            vx -= vWidths[i];
            voiceToggles[static_cast<size_t>(i)].setBounds(vx, lowerTopY - 2, vWidths[i], 20);
            vx -= 6;
        }

        // Compact sleek lower section (~86px tighter!)
        voicesCanvasRect = juce::Rectangle<int>(24, lowerTopY + 21, 390, 108);

        const int harmTop = voicesCanvasRect.getBottom() + 10;
        harmModeBox.setBounds(102, harmTop, 114, 21);
        harmKeyBox.setBounds(222, harmTop, 50, 21);
        harmScaleBox.setBounds(278, harmTop, 84, 21);
        harmSnapButton.setBounds(368, harmTop, 46, 21);

        const int cellY = harmTop + 26;
        const int cellH = 30;
        const int totalW = 390;
        for (int i = 0; i < 10; ++i) {
            const int x0 = 24 + (i * totalW) / 10;
            const int x1 = 24 + ((i + 1) * totalW) / 10;
            harmIntervalCells[static_cast<size_t>(i)].setBounds(x0, cellY, (x1 - x0) + (i < 9 ? 1 : 0), cellH);
        }

        // 2x3 Compact TE Landscape Micro-Instrument FX Screens (114x78 sleek OLED proportion!)
        const int padX[3] = {446, 574, 702};
        const int padY[2] = {lowerTopY, lowerTopY + 102};
        const int padW = 114;
        const int padH = 94;

        warpPad.setBounds(padX[0], padY[0], padW, padH);
        filterPad.setBounds(padX[1], padY[0], padW, padH);
        shimmerPad.setBounds(padX[2], padY[0], padW, padH);

        drivePad.setBounds(padX[0], padY[1], padW, padH);
        delayPad.setBounds(padX[1], padY[1], padW, padH);
        reverbPad.setBounds(padX[2], padY[1], padW, padH);
    } else {
        settingsAreaRect = juce::Rectangle<int>(24, lowerTopY, getWidth() - 48, 286);
        const int y0 = settingsAreaRect.getY();

        auto placeJoinedBar = [](auto& arr, int count, int x, int y, int totalW, int h) {
            for (int i = 0; i < count; ++i) {
                const int cx0 = x + (i * totalW) / count;
                const int cx1 = x + ((i + 1) * totalW) / count;
                arr[static_cast<size_t>(i)].setBounds(cx0, y, (cx1 - cx0) + (i < count - 1 ? 1 : 0), h);
            }
        };

        // Col 1 (x = 24..266, w = 242) — includes minimalist `sensitivity` hairline slider!
        placeJoinedBar(profileCells, 3, 24, y0 + 16, 242, 22);
        sensitivitySlider.setBounds(24, y0 + 59, 242, 20);
        speakerSafeButton.setBounds(24, y0 + 101, 242, 22);
        liveModeButton.setBounds(24, y0 + 145, 122, 22);
        studioModeButton.setBounds(145, y0 + 145, 121, 22);
        placeJoinedBar(octaveCells, 5, 24, y0 + 189, 242, 22);
        placeJoinedBar(velocityCells, 4, 24, y0 + 233, 242, 22);

        settingsLearnButton.setBounds(24,  y0 + 263, 84, 22);
        autoLevelsButton.setBounds(112,    y0 + 263, 82, 22);
        panicButton.setBounds(198,         y0 + 263, 68, 22);

        // Col 2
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

        // Col 3
        if (fretmidi::standalone::isAvailable()) {
            midiChannelBox.setBounds(566, y0 + 16, 78, 24);
            inputChannelBox.setBounds(650, y0 + 16, 76, 24);
            setupAudioDeviceButton.setBounds(732, y0 + 16, 84, 24);
        } else {
            midiChannelBox.setBounds(566, y0 + 16, 116, 24);
            inputChannelBox.setBounds(690, y0 + 16, 126, 24);
            setupAudioDeviceButton.setBounds(0, 0, 0, 0);
        }
        timbreButton.setBounds(566, y0 + 73, 120, 22);
        hexMpeButton.setBounds(692, y0 + 73, 120, 22);
        virtualMpeButton.setBounds(566, y0 + 101, 160, 22);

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

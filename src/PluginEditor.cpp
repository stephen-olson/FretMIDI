#include "PluginEditor.h"
#include "StandaloneBridge.h"
#include "BinaryData.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

const juce::Typeface::Ptr& spaceGroteskRegular() {
    static juce::Typeface::Ptr tf = juce::Typeface::createSystemTypefaceFor(
        BinaryData::SpaceGroteskRegular_ttf, BinaryData::SpaceGroteskRegular_ttfSize);
    return tf;
}

const juce::Typeface::Ptr& spaceGroteskMedium() {
    static juce::Typeface::Ptr tf = juce::Typeface::createSystemTypefaceFor(
        BinaryData::SpaceGroteskMedium_ttf, BinaryData::SpaceGroteskMedium_ttfSize);
    return tf;
}

const juce::Typeface::Ptr& spaceGroteskSemiBold() {
    static juce::Typeface::Ptr tf = juce::Typeface::createSystemTypefaceFor(
        BinaryData::SpaceGroteskSemiBold_ttf, BinaryData::SpaceGroteskSemiBold_ttfSize);
    return tf;
}

juce::Font makeSpaceGrotesk(const juce::Typeface::Ptr& tf, float pt) {
    auto opts = juce::FontOptions(tf)
        .withHeight(pt)
        .withFeatureEnabled(juce::FontFeatureTag("tnum"));
    return juce::Font(opts);
}

juce::Font teSans(float pt, bool bold = false) {
    return makeSpaceGrotesk(bold ? spaceGroteskSemiBold() : spaceGroteskRegular(), pt);
}

juce::Font teMedium(float pt) {
    return makeSpaceGrotesk(spaceGroteskMedium(), pt);
}

juce::Font teMono(float pt, bool bold = false) {
    const float cleanPt = pt + 1.35f;
    return makeSpaceGrotesk(bold ? spaceGroteskMedium() : spaceGroteskRegular(), cleanPt);
}

float measureTextWidth(const juce::Font& f, const juce::String& text) {
    juce::GlyphArrangement ga;
    ga.addLineOfText(f, text, 0.0f, 0.0f);
    return ga.getBoundingBox(0, -1, true).getWidth();
}

constexpr int kNumTuningPresets = 9;
constexpr int kTuningOpenMidi[kNumTuningPresets][6] = {
    {40, 45, 50, 55, 59, 64},  // 0: Standard (E2 A2 D3 G3 B3 E4)
    {38, 45, 50, 55, 59, 64},  // 1: Drop D
    {39, 44, 49, 54, 58, 63},  // 2: Eb Standard
    {38, 43, 48, 53, 57, 62},  // 3: D Standard
    {36, 43, 48, 53, 57, 62},  // 4: Drop C
    {38, 45, 50, 55, 57, 62},  // 5: DADGAD
    {38, 45, 50, 54, 57, 62},  // 6: Open D
    {38, 43, 50, 55, 59, 62},  // 7: Open G
    {41, 45, 48, 55, 60, 64},  // 8: FACGCE
};

const char* kTuningPillLabels[10] = {
    "standard", "drop d", "eb std", "d std", "drop c",
    "dadgad", "open d", "open g", "facgce", "custom"
};

const char* kTuningMenuLabels[kNumTuningPresets] = {
    "Standard (E A D G B E)",
    "Drop D (D A D G B E)",
    "Eb Standard (Eb Ab Db Gb Bb Eb)",
    "D Standard (D G C F A D)",
    "Drop C (C G C F A D)",
    "DADGAD (D A D G A D)",
    "Open D (D A D F# A D)",
    "Open G (D G D G B D)",
    "FACGCE (F A C G C E)"
};

constexpr int kNumPresets = 8;
const char* kPresetNames[kNumPresets] = {
    "Tape Deck",
    "Still Water",
    "Warm Organ",
    "Velvet Ninth",
    "Brass Horizon",
    "Open Air",
    "Vocal Choir",
    "Vocal Bloom"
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

const char* kQuantLabels[3] = {"off", "soft", "lock"};
const char* kQuantTips[3] = {
    "Natural continuous MPE pitch expression with zero artificial rounding.",
    "Soft magnetic pitch wells: pulls slight chord drift into tune while keeping vibrato and bends fluid.",
    "Hard chromatic pitch lock: snaps every string cleanly to exact concert semitones."
};

const char* kFxParamIds[7] = {
    "synthWarp", "synthTone", "synthShimmer", "synthDrive", "synthDelay", "synthSpace", "synthSplicer"
};

const char* kFxLabels[7] = {
    "warp", "filter", "shimmer", "drive", "delay", "reverb", "splicer"
};

const char* kFxTips[7] = {
    "Click to toggle stereo tape chorus / drift on or off.",
    "Click to toggle resonant lowpass filter vs wide-open bypass.",
    "Click to toggle octave shimmer halo on or off.",
    "Click to toggle warm analog harmonic drive on or off.",
    "Click to toggle stereo ping-pong echo on or off.",
    "Click to toggle acoustic room / hall diffusion on or off.",
    "Click to toggle rhythmic stereo gate splicer on or off."
};

const char* kPulseLabels[5] = {"trance", "techno", "slicer", "phaser", "arp"};
const char* kPulseTips[5] = {
    "32-step euphoric trance gate (3+3+3+3+2+2 + stereo ghost ticks + 32nd/48th rolls).",
    "32-step polymetric acid-techno gate (5-against-16 + off-beat pump + resonant bark + sub drop).",
    "Multi-subdivision hardware slicer (dotted-16th + 1/24 triplet roll + L/R stereo hocket + 1/64 zipper).",
    "4-stage resonant stereo jet-phaser + reverse-suction swells + triplet rotary chops.",
    "32-step polyrhythmic harmonic pitch slicer (-12 sub, 0, +7, +12, +19 + 32nd crystal ratchets)."
};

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
const char* kVelocityLabels[4] = {"Nat", "Expr", "Punch", "Fixed"};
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

// Compact Pocket Monolith Dimensions (matches Web PWA symmetrical 50/50 chassis)
constexpr int kEditorWidth = 680;
constexpr int kBaseHeight  = 518;

}  // namespace

// ============================================================================
// EditorialTheme: Warm Alabaster (Default) & Carbon Dark Minimalist Palette
// ============================================================================
EditorialTheme EditorialTheme::make(bool darkMode) {
    EditorialTheme t{};
    t.dark = darkMode;

    if (darkMode) {
        // Carbon Dark Minimalist Palette
        t.bg            = juce::Colour(0xff181816);
        t.bay           = juce::Colour(0xff1e1d1b);
        t.panel         = juce::Colour(0xff141412);
        t.recessed      = juce::Colour(0xff252420);
        t.ink           = juce::Colour(0xfff2efe8);
        t.inkMuted      = juce::Colour(0xff868278);
        t.hairline      = juce::Colour(0xff35332e);
        t.grid          = juce::Colour(0xff292723);
        t.gridLight     = juce::Colour(0xff21201c);

        t.oledBg        = juce::Colour(0xff141412);
        t.oledWell      = juce::Colour(0xff1e1d1b);
        t.oledBorder    = juce::Colour(0xff2c2a26);
        t.oledGrid      = juce::Colour(0xff22211d);
        t.oledInk       = juce::Colour(0xfff2efe8);
        t.oledMuted     = juce::Colour(0xff868278);

        t.sage          = juce::Colour(0xff3ba38b);  // Deep Pine (dark contrast)
        t.sageWash      = juce::Colour(0xff182e29);
        t.cobalt        = juce::Colour(0xff3ba38b);
        t.cobaltWash    = juce::Colour(0xff182e29);
        t.ochre         = juce::Colour(0xffe85d37);  // Persimmon
        t.ochreWash     = juce::Colour(0xff331f19);
        t.vermilion     = juce::Colour(0xffe85d37);
        t.vermilionWash = juce::Colour(0xff331f19);
        t.iris          = juce::Colour(0xffe85d37);
        t.irisWash      = juce::Colour(0xff331f19);

        t.keyWhite      = juce::Colour(0xff1e1d1b);
        t.keyBlack      = juce::Colour(0xff0b0b0a);
        t.keyDivider    = juce::Colour(0xff292723);
    } else {
        // Default: Soft Celadon Light-Green, Carbon Ink, Persimmon & Deep Pine
        t.bg            = juce::Colour(0xffeef7f0);
        t.bay           = juce::Colour(0xffe5f1e8);
        t.panel         = juce::Colour(0xfff7fcf8);
        t.recessed      = juce::Colour(0xffd9e9de);
        t.ink           = juce::Colour(0xff151a16);
        t.inkMuted      = juce::Colour(0xff5f6e63);
        t.hairline      = juce::Colour(0xffb5c8ba);
        t.grid          = juce::Colour(0xffcfe0d3);
        t.gridLight     = juce::Colour(0xffdfece2);

        t.oledBg        = juce::Colour(0xfff7fcf8);
        t.oledWell      = juce::Colour(0xffe8f3eb);
        t.oledBorder    = juce::Colour(0xffcfe0d3);
        t.oledGrid      = juce::Colour(0xffdce9e0);
        t.oledInk       = juce::Colour(0xff151a16);
        t.oledMuted     = juce::Colour(0xff5f6e63);

        t.sage          = juce::Colour(0xff1f6e5c);  // Deep Pine
        t.sageWash      = juce::Colour(0xffd6ebe2);
        t.cobalt        = juce::Colour(0xff1f6e5c);
        t.cobaltWash    = juce::Colour(0xffd6ebe2);
        t.ochre         = juce::Colour(0xffd94e28);  // Persimmon
        t.ochreWash     = juce::Colour(0xfff5e3dc);
        t.vermilion     = juce::Colour(0xffd94e28);
        t.vermilionWash = juce::Colour(0xfff5e3dc);
        t.iris          = juce::Colour(0xffd94e28);
        t.irisWash      = juce::Colour(0xfff5e3dc);

        t.keyWhite      = juce::Colour(0xfff7fcf8);
        t.keyBlack      = juce::Colour(0xff151a16);
        t.keyDivider    = juce::Colour(0xffcfe0d3);
    }
    return t;
}

// ============================================================================
// FretMIDILookAndFeel (Crisp Minimalist Architectural Controls)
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
    auto b = slider.getLocalBounds().toFloat().reduced(5.0f, 0.0f);
    const bool hover = slider.isMouseOverOrDragging();
    const float frac = static_cast<float>(std::clamp(slider.valueToProportionOfLength(slider.getValue()), 0.0, 1.0));
    const float cy   = b.getCentreY();

    g.setColour(theme.grid);
    g.fillRoundedRectangle(b.getX(), cy - 0.8f, b.getWidth(), 1.6f, 0.8f);

    const float fillW = b.getWidth() * frac;
    if (fillW > 0.5f) {
        g.setColour(theme.ink);
        g.fillRoundedRectangle(b.getX(), cy - 0.8f, fillW, 1.6f, 0.8f);
    }

    const float tx = b.getX() + fillW;
    const juce::Colour capCol = theme.dark ? juce::Colour(0xff22211e) : juce::Colour(0xffffffff);
    g.setColour(capCol);
    g.fillEllipse(tx - 4.2f, cy - 4.2f, 8.4f, 8.4f);
    g.setColour(hover ? theme.vermilion : theme.ink);
    g.drawEllipse(tx - 4.2f, cy - 4.2f, 8.4f, 8.4f, 1.35f);
}

void FretMIDILookAndFeel::drawComboBox(juce::Graphics& g, int width, int height, bool isButtonDown,
                                       int /*buttonX*/, int /*buttonY*/, int /*buttonW*/, int /*buttonH*/,
                                       juce::ComboBox& box) {
    auto bounds = juce::Rectangle<float>(0.5f, 0.5f, static_cast<float>(width) - 1.0f,
                                         static_cast<float>(height) - 1.0f);
    const bool hover = box.isMouseOver() || isButtonDown;
    g.setColour(hover ? theme.recessed : theme.panel);
    g.fillRoundedRectangle(bounds, 3.0f);
    g.setColour(hover ? theme.inkMuted : theme.hairline);
    g.drawRoundedRectangle(bounds, 3.0f, 1.0f);

    juce::Path chev;
    const float cx = static_cast<float>(width) - 7.5f;
    const float cy = static_cast<float>(height) * 0.5f;
    chev.startNewSubPath(cx - 2.3f, cy - 1.1f);
    chev.lineTo(cx, cy + 1.5f);
    chev.lineTo(cx + 2.3f, cy - 1.1f);
    g.setColour(hover ? theme.ink : theme.inkMuted);
    g.strokePath(chev, juce::PathStrokeType(1.15f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
}

void FretMIDILookAndFeel::positionComboBoxText(juce::ComboBox& box, juce::Label& label) {
    label.setBounds(4, 1, std::max(8, box.getWidth() - 17), box.getHeight() - 2);
    label.setBorderSize(juce::BorderSize<int>(0, 2, 0, 1));
    label.setFont(getComboBoxFont(box));
}

void FretMIDILookAndFeel::drawPopupMenuBackground(juce::Graphics& g, int width, int height) {
    auto b = juce::Rectangle<float>(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
    g.setColour(theme.panel);
    g.fillRoundedRectangle(b, 4.0f);
    g.setColour(theme.hairline);
    g.drawRoundedRectangle(b.reduced(0.5f), 4.0f, 1.0f);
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
        g.fillRoundedRectangle(area.reduced(3, 1).toFloat(), 3.0f);
    }
    if (isTicked) {
        g.setColour(theme.vermilion);
        g.fillEllipse(static_cast<float>(area.getX() + 7), static_cast<float>(area.getCentreY()) - 2.2f, 4.4f, 4.4f);
    }
    g.setColour(isActive ? theme.ink : theme.inkMuted);
    g.setFont(teSans(10.4f, isTicked));
    g.drawText(text, area.withTrimmedLeft(18).withTrimmedRight(8), juce::Justification::centredLeft, true);
}

void FretMIDILookAndFeel::drawToggleButton(juce::Graphics& g, juce::ToggleButton& button,
                                           bool shouldDrawButtonAsHighlighted,
                                           bool /*shouldDrawButtonAsDown*/) {
    const bool on = button.isEnabled() && button.getToggleState();
    const float h = static_cast<float>(button.getHeight());
    const float boxS = 11.0f;
    const float boxX = 1.0f;
    const float boxY = (h - boxS) * 0.5f;

    auto boxRect = juce::Rectangle<float>(boxX, boxY, boxS, boxS);
    g.setColour(on ? theme.ink : theme.panel);
    g.fillRoundedRectangle(boxRect, 2.5f);
    g.setColour(on ? theme.ink : (shouldDrawButtonAsHighlighted ? theme.inkMuted : theme.hairline));
    g.drawRoundedRectangle(boxRect, 2.5f, 1.0f);

    if (on) {
        g.setColour(theme.panel);
        g.fillRoundedRectangle(boxRect.reduced(3.0f), 1.2f);
    }

    g.setColour(button.isEnabled() ? (on ? theme.ink : theme.inkMuted) : theme.inkMuted.withAlpha(0.45f));
    g.setFont(teMono(8.2f, on));
    g.drawText(button.getButtonText(), static_cast<int>(boxX + boxS + 5.0f), 0,
               button.getWidth() - static_cast<int>(boxX + boxS + 5.0f), button.getHeight(),
               juce::Justification::centredLeft, true);
}

void FretMIDILookAndFeel::drawButtonBackground(juce::Graphics& g, juce::Button& button,
                                               const juce::Colour& /*backgroundColour*/,
                                               bool shouldDrawButtonAsHighlighted,
                                               bool shouldDrawButtonAsDown) {
    const juce::String style = button.getProperties().getWithDefault("style", "hairlineBtn").toString();
    const bool on = button.getToggleState();
    auto bounds = button.getLocalBounds().toFloat();

    // 1. Compact Horizontal Mono Voice Button (tape, bowed, organ, brass, glass)
    if (style == "voiceLink") {
        auto r = bounds.reduced(0.5f);
        if (on) {
            g.setColour(theme.ink);
            g.fillRoundedRectangle(r, 3.0f);
        } else {
            g.setColour(shouldDrawButtonAsDown ? theme.grid : (shouldDrawButtonAsHighlighted ? theme.recessed : theme.panel));
            g.fillRoundedRectangle(r, 3.0f);
            g.setColour(shouldDrawButtonAsHighlighted ? theme.inkMuted : theme.hairline);
            g.drawRoundedRectangle(r, 3.0f, 1.0f);
        }
        return;
    }

    // 2. Minimalist 1-Click Effect Toggle Pill with LED Dot
    if (style == "fxToggle") {
        auto r = bounds.reduced(0.5f);
        const bool vermLed = static_cast<bool>(button.getProperties().getWithDefault("vermLed", false));
        const juce::Colour ledCol = vermLed ? theme.vermilion : theme.sage;

        g.setColour(on ? (shouldDrawButtonAsHighlighted ? theme.recessed : theme.panel)
                       : (shouldDrawButtonAsHighlighted ? theme.bay : theme.bg.interpolatedWith(theme.bay, 0.55f)));
        g.fillRoundedRectangle(r, 3.0f);
        g.setColour(on ? (shouldDrawButtonAsHighlighted ? theme.inkMuted : theme.hairline) : theme.grid);
        g.drawRoundedRectangle(r, 3.0f, 1.0f);

        const float cy = r.getCentreY();
        g.setColour(on ? ledCol : theme.hairline);
        g.fillEllipse(r.getX() + 5.5f, cy - 2.1f, 4.2f, 4.2f);
        return;
    }

    // 3. Joined Segmented Control / Matrix Cell (guitar|vocal, quantize, pulse, 5x2 harm matrix)
    if (style == "segCell") {
        const bool cTL = static_cast<bool>(button.getProperties().getWithDefault("cTL", false));
        const bool cTR = static_cast<bool>(button.getProperties().getWithDefault("cTR", false));
        const bool cBL = static_cast<bool>(button.getProperties().getWithDefault("cBL", false));
        const bool cBR = static_cast<bool>(button.getProperties().getWithDefault("cBR", false));
        const juce::String segMode = button.getProperties().getWithDefault("segMode", "ink").toString();

        auto r = bounds.reduced(0.25f);
        juce::Path p;
        p.addRoundedRectangle(r.getX(), r.getY(), r.getWidth(), r.getHeight(), 3.0f, 3.0f, cTL, cTR, cBL, cBR);

        if (on) {
            const juce::Colour fillCol = (segMode == "pine")      ? theme.sage
                                       : (segMode == "persimmon") ? theme.vermilion
                                       : (segMode == "muted")     ? theme.inkMuted
                                                                  : theme.ink;
            g.setColour(fillCol);
            g.fillPath(p);
        } else {
            g.setColour(shouldDrawButtonAsDown ? theme.grid : (shouldDrawButtonAsHighlighted ? theme.recessed : theme.panel));
            g.fillPath(p);
            g.setColour(theme.hairline.withAlpha(0.82f));
            g.strokePath(p, juce::PathStrokeType(0.9f));
        }
        return;
    }

    // 4. Inline Utility Strip Link (fret, keys, cal, tuner, hold, safe, silence)
    if (style == "utilLink") {
        auto r = bounds.reduced(0.5f, 1.0f);
        const bool hasDot  = static_cast<bool>(button.getProperties().getWithDefault("hasDot", false));
        const bool useSage = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
        const bool useVerm = static_cast<bool>(button.getProperties().getWithDefault("vermAccent", false));
        const juce::Colour acc = useVerm ? theme.vermilion : (useSage ? theme.sage : theme.ink);

        if (on) {
            g.setColour(acc.withAlpha(theme.dark ? 0.18f : 0.12f));
            g.fillRoundedRectangle(r, 3.0f);
            g.setColour(acc.withAlpha(0.65f));
            g.drawRoundedRectangle(r, 3.0f, 0.9f);
        } else if (shouldDrawButtonAsHighlighted && button.isEnabled()) {
            g.setColour(theme.recessed);
            g.fillRoundedRectangle(r, 3.0f);
        }

        if (hasDot) {
            const juce::Font f = teMono(8.1f, on);
            const float tw = measureTextWidth(f, button.getButtonText());
            const float totalW = 4.0f + 4.5f + tw;
            const float startX = bounds.getCentreX() - totalW * 0.5f;
            const float cy = r.getCentreY();
            g.setColour(on ? theme.sage : theme.hairline);
            g.fillEllipse(startX, cy - 2.0f, 4.0f, 4.0f);
        }
        return;
    }

    // 5. Crisp Architectural Action / Pill Button (setup, in-key, key sync, audio, dry)
    if (style == "textLink") {
        auto r = bounds.reduced(0.5f);
        const bool useSage = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
        const bool useVerm = static_cast<bool>(button.getProperties().getWithDefault("vermAccent", false));
        const bool alwaysOutlined = static_cast<bool>(button.getProperties().getWithDefault("alwaysOutlined", false));
        const juce::Colour acc = useVerm ? theme.vermilion : (useSage ? theme.sage : theme.ink);

        if (on || alwaysOutlined) {
            if (useSage || useVerm) {
                g.setColour(useVerm ? theme.vermilionWash : theme.sageWash);
                g.fillRoundedRectangle(r, 3.0f);
                g.setColour(acc);
                g.drawRoundedRectangle(r, 3.0f, 1.05f);
            } else {
                g.setColour(theme.ink);
                g.fillRoundedRectangle(r, 3.0f);
            }
        } else {
            g.setColour(shouldDrawButtonAsHighlighted && button.isEnabled() ? theme.recessed : theme.panel);
            g.fillRoundedRectangle(r, 3.0f);
            g.setColour(shouldDrawButtonAsHighlighted && button.isEnabled() ? theme.inkMuted : theme.hairline);
            g.drawRoundedRectangle(r, 3.0f, 1.0f);
        }
        return;
    }

    // 6. Standard Grid / Setup Button
    auto r = bounds.reduced(0.5f);
    const bool warnAccent = static_cast<bool>(button.getProperties().getWithDefault("warnAccent", false));
    const bool sageBtn    = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
    const juce::Colour acc = warnAccent ? theme.vermilion : (sageBtn ? theme.sage : theme.ink);
    if (on) {
        if (warnAccent || sageBtn) {
            g.setColour(warnAccent ? theme.vermilionWash : theme.sageWash);
            g.fillRoundedRectangle(r, 3.0f);
            g.setColour(acc);
            g.drawRoundedRectangle(r, 3.0f, 1.05f);
        } else {
            g.setColour(theme.ink);
            g.fillRoundedRectangle(r, 3.0f);
        }
    } else {
        g.setColour(shouldDrawButtonAsDown ? theme.grid : (shouldDrawButtonAsHighlighted ? theme.recessed : theme.panel));
        g.fillRoundedRectangle(r, 3.0f);
        g.setColour(warnAccent ? theme.vermilion.withAlpha(0.75f)
                               : (shouldDrawButtonAsHighlighted ? theme.inkMuted : theme.hairline));
        g.drawRoundedRectangle(r, 3.0f, 1.0f);
    }
}

void FretMIDILookAndFeel::drawButtonText(juce::Graphics& g, juce::TextButton& button,
                                         bool shouldDrawButtonAsHighlighted,
                                         bool /*shouldDrawButtonAsDown*/) {
    const juce::String style = button.getProperties().getWithDefault("style", "hairlineBtn").toString();
    const bool on = button.getToggleState();
    const bool enabled = button.isEnabled();

    if (style == "voiceLink") {
        g.setColour(on ? theme.panel : theme.ink);
        g.setFont(teMono(8.3f, on));
        g.drawText(button.getButtonText(), button.getLocalBounds(), juce::Justification::centred, false);
        return;
    }

    if (style == "fxToggle") {
        g.setColour(on ? theme.ink : (shouldDrawButtonAsHighlighted ? theme.ink : theme.inkMuted));
        g.setFont(teMono(8.0f, on));
        g.drawText(button.getButtonText(),
                   button.getLocalBounds().withTrimmedLeft(13).withTrimmedRight(2),
                   juce::Justification::centredLeft, false);
        return;
    }

    if (style == "segCell") {
        const juce::String segMode = button.getProperties().getWithDefault("segMode", "ink").toString();
        const bool monoCell = static_cast<bool>(button.getProperties().getWithDefault("monoCell", true));
        const float pt = static_cast<float>(button.getProperties().getWithDefault("fontPt", 8.2));
        g.setFont(monoCell ? teMono(pt, on) : teSans(pt + 0.8f, on));
        if (on) {
            const bool whiteText = (segMode == "pine" || segMode == "persimmon");
            g.setColour(whiteText ? juce::Colour(0xffffffff) : theme.panel);
        } else {
            g.setColour(shouldDrawButtonAsHighlighted ? theme.ink : theme.inkMuted);
        }
        g.drawText(button.getButtonText(), button.getLocalBounds(), juce::Justification::centred, false);
        return;
    }

    if (style == "utilLink") {
        const bool hasDot  = static_cast<bool>(button.getProperties().getWithDefault("hasDot", false));
        const bool useSage = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
        const bool useVerm = static_cast<bool>(button.getProperties().getWithDefault("vermAccent", false));
        const juce::Colour acc = useVerm ? theme.vermilion : (useSage ? theme.sage : theme.ink);
        g.setFont(teMono(8.1f, on));
        if (!enabled) {
            g.setColour(theme.inkMuted.withAlpha(0.38f));
        } else if (on) {
            g.setColour(acc);
        } else {
            g.setColour(shouldDrawButtonAsHighlighted ? theme.ink : theme.inkMuted);
        }
        auto tb = button.getLocalBounds();
        if (hasDot) {
            const juce::Font f = teMono(8.1f, on);
            const float tw = measureTextWidth(f, button.getButtonText());
            const float totalW = 4.0f + 4.5f + tw;
            const float startX = static_cast<float>(button.getWidth()) * 0.5f - totalW * 0.5f;
            g.drawText(button.getButtonText(),
                       static_cast<int>(std::round(startX + 8.5f)), 0,
                       static_cast<int>(std::ceil(tw)) + 6, button.getHeight(),
                       juce::Justification::centredLeft, false);
        } else {
            g.drawText(button.getButtonText(), tb, juce::Justification::centred, false);
        }
        return;
    }

    if (style == "textLink") {
        const bool useSage = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
        const bool useVerm = static_cast<bool>(button.getProperties().getWithDefault("vermAccent", false));
        const bool alwaysOutlined = static_cast<bool>(button.getProperties().getWithDefault("alwaysOutlined", false));
        const float pt = static_cast<float>(button.getProperties().getWithDefault("fontPt", 8.3));
        g.setFont(teMono(pt, on || alwaysOutlined));
        if (!enabled) {
            g.setColour(theme.inkMuted.withAlpha(0.38f));
        } else if (on || alwaysOutlined) {
            g.setColour(useVerm ? theme.vermilion : (useSage ? theme.sage : theme.panel));
        } else {
            g.setColour(theme.ink);
        }
        g.drawText(button.getButtonText(), button.getLocalBounds().reduced(2, 0), juce::Justification::centred, false);
        return;
    }

    const bool warnBtn = static_cast<bool>(button.getProperties().getWithDefault("warnAccent", false));
    const bool sageBtn = static_cast<bool>(button.getProperties().getWithDefault("sageAccent", false));
    g.setFont(teMono(8.1f, on));
    if (on) {
        g.setColour(warnBtn ? theme.vermilion : (sageBtn ? theme.sage : theme.panel));
    } else {
        g.setColour(warnBtn ? theme.vermilion : theme.ink);
    }
    g.drawText(button.getButtonText(), button.getLocalBounds().reduced(2, 0), juce::Justification::centred, true);
}

juce::Font FretMIDILookAndFeel::getTextButtonFont(juce::TextButton&, int buttonHeight) {
    return teMono(buttonHeight <= 20 ? 8.0f : 8.4f, false);
}

juce::Font FretMIDILookAndFeel::getComboBoxFont(juce::ComboBox&) {
    return teSans(9.4f, false);
}

// ============================================================================
// StudioRibbonFader (Slim Minimalist Precision Line Slider)
// ============================================================================
StudioRibbonFader::StudioRibbonFader(const EditorialTheme& themeRef,
                                     const juce::String& labelTitle,
                                     juce::Colour EditorialTheme::* accentMember,
                                     std::function<juce::String(double)> formatter,
                                     bool bipolarCenter,
                                     double bipolarZeroVal,
                                     bool bypassAtMax)
    : theme(themeRef),
      titleText(labelTitle),
      accentField(accentMember),
      valueFmt(std::move(formatter)),
      isBipolar(bipolarCenter),
      zeroVal(bipolarZeroVal),
      maxIsBypass(bypassAtMax) {
    setSliderStyle(juce::Slider::LinearHorizontal);
    setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
    setScrollWheelEnabled(true);
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}

juce::Rectangle<float> StudioRibbonFader::getTrackBounds() const {
    const float w = static_cast<float>(getWidth());
    const float h = static_cast<float>(getHeight());
    const float lblW = titleText.isEmpty() ? 0.0f : 36.0f;
    const float valW = 42.0f;
    const float x0 = lblW + (lblW > 0.0f ? 4.0f : 5.0f);
    const float tw = std::max(20.0f, w - x0 - valW - 6.0f);
    return juce::Rectangle<float>(x0, h * 0.5f - 1.0f, tw, 2.0f);
}

void StudioRibbonFader::applyMouseX(float mx) {
    const auto tr = getTrackBounds();
    if (tr.getWidth() <= 2.0f) return;
    const double norm = std::clamp(static_cast<double>((mx - tr.getX()) / tr.getWidth()), 0.0, 1.0);
    setValue(proportionOfLengthToValue(norm), juce::sendNotificationSync);
}

void StudioRibbonFader::mouseDown(const juce::MouseEvent& e) {
    if (e.mods.isRightButtonDown()) return;
    draggingTrack = true;
    startedDragging();
    applyMouseX(e.position.x);
}

void StudioRibbonFader::mouseDrag(const juce::MouseEvent& e) {
    if (!draggingTrack || e.mods.isRightButtonDown()) return;
    applyMouseX(e.position.x);
}

void StudioRibbonFader::mouseUp(const juce::MouseEvent&) {
    if (draggingTrack) {
        draggingTrack = false;
        stoppedDragging();
    }
}

void StudioRibbonFader::paint(juce::Graphics& g) {
    const bool hover = isMouseOverOrDragging();
    const juce::Colour accent = theme.*accentField;
    const float norm = static_cast<float>(std::clamp(valueToProportionOfLength(getValue()), 0.0, 1.0));
    const bool isBypassed = !isBipolar && (maxIsBypass ? (norm >= 0.995f) : (norm <= 0.005f));

    if (titleText.isNotEmpty()) {
        g.setColour(hover ? theme.ink : theme.inkMuted);
        g.setFont(teMono(8.0f, false));
        g.drawText(titleText, 0, 0, 35, getHeight(), juce::Justification::centredLeft, false);
    }

    const juce::String txt = valueFmt ? valueFmt(getValue()) : juce::String(getValue(), 1);
    const bool safeTxt = (txt == "safe");
    const bool mutedTxt = (txt == "off" || txt == "open");
    g.setColour(safeTxt ? theme.sage : (mutedTxt ? theme.inkMuted : theme.ink));
    g.setFont(teMono(8.1f, !mutedTxt));
    g.drawText(txt, getWidth() - 42, 0, 42, getHeight(), juce::Justification::centredRight, false);

    const auto tr = getTrackBounds();
    const float cy = static_cast<float>(getHeight()) * 0.5f;

    // Hairline track
    g.setColour(isBypassed ? theme.grid.withAlpha(0.75f) : theme.grid);
    g.fillRoundedRectangle(tr.getX(), cy - 0.8f, tr.getWidth(), 1.6f, 0.8f);

    const float cx = tr.getX() + norm * tr.getWidth();
    if (isBipolar) {
        const float zeroN = static_cast<float>(std::clamp(valueToProportionOfLength(zeroVal), 0.0, 1.0));
        const float zx = tr.getX() + zeroN * tr.getWidth();
        g.setColour(theme.hairline);
        g.drawLine(zx, cy - 3.0f, zx, cy + 3.0f, 1.0f);
        const float x0 = std::min(zx, cx);
        const float fw = std::abs(cx - zx);
        if (fw > 0.6f) {
            g.setColour(accent);
            g.fillRoundedRectangle(x0, cy - 0.85f, fw, 1.7f, 0.85f);
        }
    } else if (!isBypassed && norm > 0.005f) {
        const float fw = cx - tr.getX();
        if (fw > 0.6f) {
            g.setColour(accent);
            g.fillRoundedRectangle(tr.getX(), cy - 0.85f, fw, 1.7f, 0.85f);
        }
    }

    // Crisp circular thumb cap
    const juce::Colour capCol = theme.dark ? juce::Colour(0xff22211e) : juce::Colour(0xffffffff);
    g.setColour(capCol);
    g.fillEllipse(cx - 4.1f, cy - 4.1f, 8.2f, 8.2f);
    g.setColour(isBypassed ? theme.hairline : (hover ? accent : theme.ink));
    g.drawEllipse(cx - 4.1f, cy - 4.1f, 8.2f, 8.2f, 1.35f);
}

// ============================================================================
// PresetBarComponent -- Minimalist Architectural Patch Bar [ < | 01 Tape Deck | > ]
// ============================================================================
PresetBarComponent::PresetBarComponent(const EditorialTheme& themeRef,
                                       FretMIDIProcessor& procRef,
                                       std::function<void(int)> onSelectPreset,
                                       std::function<void(int)> onSelectUserPreset,
                                       std::function<void()> onSaveUserPreset,
                                       std::function<void(int)> onDeleteUserPreset)
    : theme(themeRef),
      proc(procRef),
      onSelect(std::move(onSelectPreset)),
      onSelectUser(std::move(onSelectUserPreset)),
      onSaveUser(std::move(onSaveUserPreset)),
      onDeleteUser(std::move(onDeleteUserPreset)) {
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}

void PresetBarComponent::setPresetIndex(int idx) {
    currentIdx = std::clamp(idx, 0, kNumPresets - 1);
    repaint();
}

void PresetBarComponent::setActiveUserIndex(int userIdx) {
    if (userIdx != activeUserIdx) {
        activeUserIdx = userIdx;
        repaint();
    }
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
    const float arrowW = 22.0f;

    g.setColour(theme.panel);
    g.fillRoundedRectangle(b, 3.0f);

    if (hoverZone == 1) {
        g.setColour(theme.recessed);
        g.fillRoundedRectangle(b.getX() + 0.5f, b.getY() + 0.5f, arrowW, b.getHeight() - 1.0f, 2.5f);
    } else if (hoverZone == 3) {
        g.setColour(theme.recessed);
        g.fillRoundedRectangle(b.getRight() - arrowW - 0.5f, b.getY() + 0.5f, arrowW, b.getHeight() - 1.0f, 2.5f);
    } else if (hoverZone == 2) {
        g.setColour(theme.recessed.withAlpha(0.55f));
        g.fillRect(b.getX() + arrowW, b.getY() + 0.5f, b.getWidth() - arrowW * 2.0f, b.getHeight() - 1.0f);
    }

    g.setColour(theme.grid);
    g.drawLine(b.getX() + arrowW, b.getY() + 1.0f, b.getX() + arrowW, b.getBottom() - 1.0f, 1.0f);
    g.drawLine(b.getRight() - arrowW, b.getY() + 1.0f, b.getRight() - arrowW, b.getBottom() - 1.0f, 1.0f);

    g.setColour(hoverZone != 0 ? theme.inkMuted : theme.hairline);
    g.drawRoundedRectangle(b, 3.0f, 1.0f);

    const float cy = b.getCentreY();
    auto drawChev = [&](float cx, bool left) {
        const float d = left ? -1.0f : 1.0f;
        juce::Path p;
        p.startNewSubPath(cx - d * 1.4f, cy - 3.0f);
        p.lineTo(cx + d * 1.8f, cy);
        p.lineTo(cx - d * 1.4f, cy + 3.0f);
        g.setColour((left ? hoverZone == 1 : hoverZone == 3) ? theme.ink : theme.inkMuted);
        g.strokePath(p, juce::PathStrokeType(1.2f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
    };
    drawChev(b.getX() + arrowW * 0.5f, true);
    drawChev(b.getRight() - arrowW * 0.5f, false);

    const auto& userList = proc.getUserPresets();
    const bool hasActiveUser = (overrideLabel.isEmpty() && activeUserIdx >= 0
                                && activeUserIdx < static_cast<int>(userList.size()));
    const bool useOverride = overrideLabel.isNotEmpty();
    const bool isRandLabel = (overrideLabel == "Random");

    juce::Colour idxCol;
    juce::String idxStr;
    juce::String displayName;
    if (hasActiveUser) {
        const auto& up = userList[static_cast<size_t>(activeUserIdx)];
        idxCol = up.vocal ? theme.sage : theme.vermilion;
        idxStr = up.code;
        displayName = up.name + (isDirty ? "*" : "");
    } else {
        idxCol = isRandLabel
            ? (currentIdx >= 6 ? theme.sage : theme.vermilion)
            : (useOverride ? theme.inkMuted : (currentIdx >= 6 ? theme.sage : theme.vermilion));
        idxStr = isRandLabel
            ? "RN"
            : (useOverride ? "--" : juce::String::formatted("%02d", currentIdx + 1));
        displayName = useOverride
            ? (overrideLabel + (isDirty ? "*" : ""))
            : (juce::String(kPresetNames[currentIdx]) + (isDirty ? "*" : ""));
    }

    const juce::Font fIdx = teMono(8.4f, true);
    const juce::Font fNam = teMedium(10.6f);
    const float wIdx = measureTextWidth(fIdx, idxStr);
    const float wNam = measureTextWidth(fNam, displayName);
    const float totalW = wIdx + 6.0f + wNam;
    const float startX = b.getCentreX() - totalW * 0.5f;

    g.setColour(idxCol);
    g.setFont(fIdx);
    g.drawText(idxStr, static_cast<int>(std::floor(startX)), 0, static_cast<int>(std::ceil(wIdx)) + 4,
               getHeight(), juce::Justification::centredLeft, false);

    g.setColour(theme.ink);
    g.setFont(fNam);
    g.drawText(displayName, static_cast<int>(std::floor(startX + wIdx + 6.0f)), 0,
               static_cast<int>(std::ceil(wNam)) + 8, getHeight(), juce::Justification::centredLeft, true);
}

void PresetBarComponent::mouseMove(const juce::MouseEvent& e) {
    const float x = e.position.x;
    const int z = (x < 22.0f) ? 1 : ((x > static_cast<float>(getWidth()) - 22.0f) ? 3 : 2);
    if (z != hoverZone) { hoverZone = z; repaint(); }
}

void PresetBarComponent::mouseExit(const juce::MouseEvent&) {
    if (hoverZone != 0) { hoverZone = 0; repaint(); }
}

void PresetBarComponent::mouseUp(const juce::MouseEvent& e) {
    if (!getLocalBounds().contains(e.getPosition())) return;
    const float x = e.position.x;
    const auto& userList = proc.getUserPresets();
    const int userCnt = static_cast<int>(userList.size());
    const int totalCnt = kNumPresets + userCnt;
    auto stepUnified = [&](int delta) {
        const int curPos = (activeUserIdx >= 0 && activeUserIdx < userCnt)
            ? (kNumPresets + activeUserIdx)
            : currentIdx;
        const int nextPos = (overrideLabel == "Random" && delta < 0)
            ? curPos
            : ((curPos + delta + totalCnt) % totalCnt);
        isDirty = false;
        overrideLabel.clear();
        if (nextPos < kNumPresets) {
            activeUserIdx = -1;
            currentIdx = nextPos;
            if (onSelect) onSelect(nextPos);
        } else {
            activeUserIdx = nextPos - kNumPresets;
            if (onSelectUser) onSelectUser(activeUserIdx);
        }
        repaint();
    };

    if (x < 22.0f) {
        stepUnified(-1);
    } else if (x > static_cast<float>(getWidth()) - 22.0f) {
        stepUnified(1);
    } else {
        juce::PopupMenu menu;
        menu.addItem(500, "+ Save Current Patch (" + juce::String(userCnt) + "/8)");
        if (userCnt > 0) {
            menu.addSeparator();
            menu.addSectionHeader("SAVED PATCHES");
            for (int u = 0; u < userCnt; ++u) {
                const auto& up = userList[static_cast<size_t>(u)];
                menu.addItem(100 + u, up.code + "  " + up.name, true,
                             overrideLabel.isEmpty() && activeUserIdx == u);
            }
            juce::PopupMenu delSub;
            for (int u = 0; u < userCnt; ++u) {
                const auto& up = userList[static_cast<size_t>(u)];
                delSub.addItem(200 + u, "Delete " + up.code + "  " + up.name);
            }
            menu.addSubMenu("Delete Saved Patch", delSub);
        }
        menu.addSeparator();
        menu.addSectionHeader("GUITAR PATCHES");
        for (int i = 0; i < 6; ++i) {
            menu.addItem(i + 1, juce::String::formatted("%02d  ", i + 1) + kPresetNames[i], true,
                         overrideLabel.isEmpty() && activeUserIdx < 0 && i == currentIdx);
        }
        menu.addSeparator();
        menu.addSectionHeader("VOCAL PATCHES");
        for (int i = 6; i < kNumPresets; ++i) {
            menu.addItem(i + 1, juce::String::formatted("%02d  ", i + 1) + kPresetNames[i], true,
                         overrideLabel.isEmpty() && activeUserIdx < 0 && i == currentIdx);
        }
        juce::Component::SafePointer<PresetBarComponent> safeThis(this);
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(this),
                           [safeThis](int chosen) {
                               if (!safeThis) return;
                               if (chosen == 500) {
                                   if (safeThis->onSaveUser) safeThis->onSaveUser();
                                   safeThis->repaint();
                               } else if (chosen >= 100 && chosen < 108) {
                                   const int u = chosen - 100;
                                   safeThis->activeUserIdx = u;
                                   safeThis->isDirty = false;
                                   safeThis->overrideLabel.clear();
                                   if (safeThis->onSelectUser) safeThis->onSelectUser(u);
                                   safeThis->repaint();
                               } else if (chosen >= 200 && chosen < 208) {
                                   const int u = chosen - 200;
                                   if (safeThis->onDeleteUser) safeThis->onDeleteUser(u);
                                   safeThis->repaint();
                               } else if (chosen >= 1 && chosen <= kNumPresets) {
                                   safeThis->activeUserIdx = -1;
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
// VectorIconButton -- Compact Icon Buttons (rec, .mid, half-moon theme toggle)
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
        g.setColour(isDown ? theme.grid : (isHighlighted ? theme.recessed : theme.panel));
        g.fillRoundedRectangle(b, 3.0f);
        g.setColour(isHighlighted ? theme.inkMuted : theme.hairline);
        g.drawRoundedRectangle(b, 3.0f, 1.0f);

        const float r = 4.6f;
        g.setColour(isHighlighted ? theme.ink : theme.inkMuted);
        g.drawEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f, 1.15f);
        juce::Path half;
        half.addPieSegment(cx - r, cy - r, r * 2.0f, r * 2.0f,
                           juce::MathConstants<float>::pi, juce::MathConstants<float>::twoPi, 0.0f);
        g.fillPath(half);
        return;
    }

    const bool isRec = (iconKind == Kind::RecDot);
    const juce::Colour acc = isRec ? theme.vermilion : theme.sage;
    g.setColour((isRec && activeFlag) ? theme.vermilionWash
                                      : (isDown ? theme.grid : (isHighlighted ? theme.recessed : theme.panel)));
    g.fillRoundedRectangle(b, 3.0f);
    g.setColour((activeFlag || isHighlighted) ? acc : theme.hairline);
    g.drawRoundedRectangle(b, 3.0f, 1.0f);

    if (isRec) {
        const juce::Font f = teMono(7.8f, activeFlag);
        const float tw = measureTextWidth(f, "rec");
        const float totalW = 4.6f + 4.2f + tw;
        const float startX = b.getCentreX() - totalW * 0.5f;
        g.setColour(theme.vermilion);
        g.fillEllipse(startX, cy - 2.3f, 4.6f, 4.6f);
        g.setColour(activeFlag ? theme.vermilion : theme.ink);
        g.setFont(f);
        g.drawText("rec", static_cast<int>(std::round(startX + 8.8f)), 0,
                   static_cast<int>(std::ceil(tw)) + 6, getHeight(),
                   juce::Justification::centredLeft, false);
    } else {
        g.setColour(activeFlag ? theme.sage : theme.inkMuted);
        g.setFont(teMono(7.8f, true));
        g.drawText(".mid", b.toNearestInt(), juce::Justification::centred, false);
    }
}

// ============================================================================
// FretMIDIEditor -- "Felt" Minimalist Pocket Studio Monolith (680 x 404)
// ============================================================================
bool FretMIDIEditor::isFxParamActive(int fxIdx, float val) {
    return (fxIdx == 1) ? (val < 0.995f) : (val > 0.005f);
}

FretMIDIEditor::FretMIDIEditor(FretMIDIProcessor& p)
    : AudioProcessorEditor(&p),
      proc(p),
      apvts(p.getAPVTS()),
      theme(EditorialTheme::make(false)),
      presetBar(theme, proc,
          [this](int idx) {
              activePresetIdx = idx;
              activeUserPresetIdx = -1;
              isRandomPatch = false;
              presetDirty = false;
              presetBar.setActiveUserIndex(-1);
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
              updateVoiceAndHarmStyles();
              updateEffectsStyles();
              updateMonitoringStyles();
          },
          [this](int uIdx) {
              if (!proc.applyUserPreset(uIdx)) return;
              activeUserPresetIdx = uIdx;
              isRandomPatch = false;
              presetDirty = false;
              presetBar.setActiveUserIndex(uIdx);
              presetBar.setDirty(false);
              presetBar.setOverrideLabel({});
              presetBaselineMask = 0u;
              for (int i = 0; i < 5; ++i) {
                  if (*apvts.getRawParameterValue(kSynthParamIds[i]) > 0.5f) {
                      presetBaselineMask |= (1u << static_cast<unsigned>(i));
                  }
              }
              presetBaselineHarm = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 10);
              cachedVocalMode = (*apvts.getRawParameterValue("inputMode") > 0.5f);
              cachedMonoMode  = (static_cast<int>(*apvts.getRawParameterValue("trackingMode")) == 1);
              cachedBassSplit = (*apvts.getRawParameterValue("bassSplit") > 0.5f);
              cachedPadFreeze = false;
              cachedBpm       = std::clamp(juce::roundToInt(apvts.getRawParameterValue("synthBpm")->load()), 60, 180);
              updateHeaderAndDrawerStyles();
              updateVoiceAndHarmStyles();
              updateEffectsStyles();
              updateMonitoringStyles();
              repaint();
          },
          [this]() {
              const int slot = proc.saveCurrentAsUserPreset();
              if (slot >= 0) {
                  activeUserPresetIdx = slot;
                  isRandomPatch = false;
                  presetDirty = false;
                  presetBar.setActiveUserIndex(slot);
                  presetBar.setDirty(false);
                  presetBar.setOverrideLabel({});
                  presetBaselineMask = cachedSynthMask;
                  presetBaselineHarm = cachedHarmMode;
                  const auto& up = proc.getUserPresets()[static_cast<size_t>(slot)];
                  calSummaryToast = "saved " + up.code + " " + up.name;
                  calToastTicksRemaining = 200;
                  repaint();
              }
          },
          [this](int delIdx) {
              proc.deleteUserPreset(delIdx);
              activeUserPresetIdx = proc.getActiveUserPresetIndex();
              presetBar.setActiveUserIndex(activeUserPresetIdx);
              if (activeUserPresetIdx < 0) {
                  presetDirty = true;
                  presetBar.setDirty(true);
              }
              repaint();
          }),
      recButton(theme, VectorIconButton::Kind::RecDot, "rec"),
      saveMidiButton(theme, VectorIconButton::Kind::SaveMidi, "save"),
      themeButton(theme, VectorIconButton::Kind::ThemeHalfMoon, "theme"),
      inputDial(theme, "", &EditorialTheme::sage, [](double v) {
          if (std::abs(v) < 0.05) return juce::String("0.0 dB");
          return juce::String::formatted("%+.1f dB", v);
      }, true, 0.0),
      dryDial(theme, "", &EditorialTheme::sage, [this](double v) {
          if (cachedSpeakerSafe) return juce::String("safe");
          const int pct = static_cast<int>(std::lround(v * 100.0));
          return pct <= 0 ? juce::String("off") : (juce::String(pct) + "%");
      }),
      mixDial(theme, "", &EditorialTheme::ink, [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      harmDial(theme, "", &EditorialTheme::vermilion, [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      swellSlider(theme, "", &EditorialTheme::sage, [](double v) {
          const int pct = static_cast<int>(std::lround(v * 100.0));
          return pct <= 0 ? juce::String("off") : (juce::String(pct) + "%");
      }),
      glideSlider(theme, "", &EditorialTheme::vermilion, [](double v) {
          const int pct = static_cast<int>(std::lround(v * 100.0));
          return pct <= 0 ? juce::String("off") : (juce::String(pct) + "%");
      }),
      frontSensSlider(theme, "", &EditorialTheme::ink, [](double v) {
          return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
      }),
      warpSlider(theme, "", &EditorialTheme::sage, [](double v) {
          const int pct = static_cast<int>(std::lround(v * 100.0));
          return pct <= 0 ? juce::String("off") : (juce::String(pct) + "%");
      }),
      filterSlider(theme, "", &EditorialTheme::ink, [](double v) {
          const int pct = static_cast<int>(std::lround(v * 100.0));
          return pct >= 100 ? juce::String("open") : (juce::String(pct) + "%");
      }, false, 0.0, true),
      shimmerSlider(theme, "", &EditorialTheme::sage, [](double v) {
          const int pct = static_cast<int>(std::lround(v * 100.0));
          return pct <= 0 ? juce::String("off") : (juce::String(pct) + "%");
      }),
      driveSlider(theme, "", &EditorialTheme::vermilion, [](double v) {
          const int pct = static_cast<int>(std::lround(v * 100.0));
          return pct <= 0 ? juce::String("off") : (juce::String(pct) + "%");
      }),
      delaySlider(theme, "", &EditorialTheme::ink, [](double v) {
          const int pct = static_cast<int>(std::lround(v * 100.0));
          return pct <= 0 ? juce::String("off") : (juce::String(pct) + "%");
      }),
      reverbSlider(theme, "", &EditorialTheme::sage, [](double v) {
          const int pct = static_cast<int>(std::lround(v * 100.0));
          return pct <= 0 ? juce::String("off") : (juce::String(pct) + "%");
      }),
      splicerSlider(theme, "", &EditorialTheme::vermilion, [](double v) {
          const int pct = static_cast<int>(std::lround(v * 100.0));
          return pct <= 0 ? juce::String("off") : (juce::String(pct) + "%");
      }) {
    setName("Felt");
    setLookAndFeel(&lnf);
    setResizable(false, false);
    activePresetIdx = std::clamp(proc.getCurrentProgram(), 0, kNumPresets - 1);
    presetBar.setPresetIndex(activePresetIdx);

    auto markTextBtn = [](juce::TextButton& b, double fontPt = 8.3) {
        b.getProperties().set("style", "textLink");
        b.getProperties().set("fontPt", fontPt);
        b.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    };

    auto markUtilBtn = [](juce::TextButton& b) {
        b.getProperties().set("style", "utilLink");
        b.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    };

    // Header: Joined `guitar | vocal` Mode Switch
    inputGuitarButton.getProperties().set("style", "segCell");
    inputGuitarButton.getProperties().set("monoCell", true);
    inputGuitarButton.getProperties().set("fontPt", 8.3);
    inputGuitarButton.getProperties().set("cTL", true);
    inputGuitarButton.getProperties().set("cBL", true);
    inputGuitarButton.setTooltip("Guitar mode: 6-string polyphonic neural MPE engine (E2..E6 / Drop D / Drop C).");
    inputGuitarButton.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    inputGuitarButton.onClick = [this]() {
        if (auto* pMode = apvts.getParameter("inputMode")) pMode->setValueNotifyingHost(0.0f);
        if (auto* pTrk  = apvts.getParameter("trackingMode")) pTrk->setValueNotifyingHost(0.0f);
        if (auto* pFrz  = apvts.getParameter("padFreeze")) pFrz->setValueNotifyingHost(0.0f);
        cachedVocalMode = false;
        cachedPadFreeze = false;
        updateHeaderAndDrawerStyles();
        updateMonitoringStyles();
        repaint();
    };
    addAndMakeVisible(inputGuitarButton);

    inputVocalButton.getProperties().set("style", "segCell");
    inputVocalButton.getProperties().set("monoCell", true);
    inputVocalButton.getProperties().set("fontPt", 8.3);
    inputVocalButton.getProperties().set("cTR", true);
    inputVocalButton.getProperties().set("cBR", true);
    inputVocalButton.setTooltip("Vocal mode: causal pYIN singing pitch tracker (C2..C6, vocal choir harmonies).");
    inputVocalButton.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    inputVocalButton.onClick = [this]() {
        if (auto* pMode = apvts.getParameter("inputMode")) pMode->setValueNotifyingHost(1.0f);
        if (auto* pTrk  = apvts.getParameter("trackingMode")) pTrk->setValueNotifyingHost(1.0f);
        if (auto* pSpl  = apvts.getParameter("bassSplit")) pSpl->setValueNotifyingHost(0.0f);
        if (auto* pFrz  = apvts.getParameter("padFreeze")) pFrz->setValueNotifyingHost(0.0f);
        if (proc.isLearnGuitarActive()) {
            proc.cancelLearnGuitar();
            cachedLearnActive = false;
        }
        cachedVocalMode = true;
        cachedBassSplit = false;
        cachedPadFreeze = false;
        updateHeaderAndDrawerStyles();
        updateMonitoringStyles();
        repaint();
    };
    addAndMakeVisible(inputVocalButton);

    presetBar.setTooltip("Cycle or choose one of 8 studio patches (6 guitar + 2 vocal choir soundscapes).");
    addAndMakeVisible(presetBar);

    markTextBtn(randomButton, 8.1);
    randomButton.setTooltip("Randomize voices, quantize, harmonizer, effects, and splicer into a fresh musical patch.");
    randomButton.onClick = [this]() { randomizeSoundscape(); };
    addAndMakeVisible(randomButton);

    recButton.setTooltip("Record live MPE MIDI take (includes active harmonizer voices).");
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

    saveMidiButton.setTooltip("Click to save recorded .mid to Desktop, or drag straight into your DAW.");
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

    themeButton.setTooltip("Toggle Warm Alabaster and Carbon Dark minimalist finish.");
    themeButton.onClick = [this]() {
        darkMode = !darkMode;
        applyTheme();
    };
    addAndMakeVisible(themeButton);

    markTextBtn(settingsButton, 8.3);
    settingsButton.setTooltip("Open studio setup: sensitivity, speaker-safe, audio/mic device, octave, velocity, scale lock, MPE, and hex matrix.");
    settingsButton.onClick = [this]() {
        showSettings = !showSettings;
        updateWindowGeometry();
    };
    addAndMakeVisible(settingsButton);

    // LEVELS Precision Line Sliders (Input, * Dry, Synth, Harmony)
    inputDial.setDoubleClickReturnValue(true, 0.0);
    inputDial.setTooltip("Input trim (dB). Double-click resets to 0.0 dB.");
    addAndMakeVisible(inputDial);

    dryToggleButton.getProperties().set("style", "fxToggle");
    dryToggleButton.setTooltip("Toggle clean direct guitar or vocal monitor (automatically muted when Speaker-Safe is on).");
    dryToggleButton.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    dryToggleButton.onClick = [this]() {
        if (cachedSpeakerSafe) return;
        auto* pLvl = apvts.getParameter("dryLevel");
        if (!pLvl) return;
        const float cur = *apvts.getRawParameterValue("dryLevel");
        if (cur > 0.008f) {
            if (cur > 0.04f) drySavedValue = cur;
            pLvl->setValueNotifyingHost(0.0f);
            if (auto* pDry = apvts.getParameter("dryThru")) pDry->setValueNotifyingHost(0.0f);
            cachedDryLevel = 0.0f;
            cachedDryThru = false;
        } else {
            const float restore = std::clamp(drySavedValue, 0.10f, 1.0f);
            pLvl->setValueNotifyingHost(pLvl->convertTo0to1(restore));
            if (auto* pDry = apvts.getParameter("dryThru")) pDry->setValueNotifyingHost(1.0f);
            cachedDryLevel = restore;
            cachedDryThru = true;
        }
        updateMonitoringStyles();
        repaint();
    };
    addAndMakeVisible(dryToggleButton);

    dryDial.setDoubleClickReturnValue(true, 0.0);
    dryDial.setTooltip("Clean direct guitar or mic level (0-100%, muted when Speaker-Safe is on).");
    addAndMakeVisible(dryDial);

    mixDial.setDoubleClickReturnValue(true, 1.0);
    mixDial.setTooltip("Synth mix: master output level of stacked voices. Double-click resets to 100%.");
    addAndMakeVisible(mixDial);

    harmDial.setDoubleClickReturnValue(true, 0.72);
    harmDial.setTooltip("Harmony level: relative velocity and blend of harmonizer voices.");
    addAndMakeVisible(harmDial);

    // PLAY Controls (mode [poly 6 | split | mono], * swell, * glide, sensitivity)
    static constexpr const char* kPlayModeLabels[3] = {"poly 6", "split", "mono"};
    static constexpr const char* kPlayModeTips[3] = {
        "6-voice polyphonic chord and fingerpicking tracking.",
        "Bass split: low E and A strings play -1 oct sub-organ bass while upper strings play selected voices and harmonizer.",
        "Single-voice monophonic lead synth tracking (zero cross-string bleed)."
    };
    for (int m = 0; m < 3; ++m) {
        auto& mb = playModeCells[static_cast<size_t>(m)];
        mb.setButtonText(kPlayModeLabels[m]);
        mb.setTooltip(kPlayModeTips[m]);
        mb.getProperties().set("style", "segCell");
        mb.getProperties().set("monoCell", true);
        mb.getProperties().set("fontPt", 7.8);
        mb.getProperties().set("cTL", m == 0);
        mb.getProperties().set("cBL", m == 0);
        mb.getProperties().set("cTR", m == 2);
        mb.getProperties().set("cBR", m == 2);
        mb.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        mb.onClick = [this, m]() {
            if (cachedVocalMode && m != 2) return;
            const bool wantMono  = (m == 2);
            const bool wantSplit = (m == 1);
            if (auto* pTrk = apvts.getParameter("trackingMode")) {
                pTrk->setValueNotifyingHost(pTrk->convertTo0to1(wantMono ? 1.0f : 0.0f));
            }
            if (auto* pSpl = apvts.getParameter("bassSplit")) {
                pSpl->setValueNotifyingHost(wantSplit ? 1.0f : 0.0f);
            }
            cachedMonoMode  = wantMono;
            cachedBassSplit = wantSplit;
            updateVoiceAndHarmStyles();
            repaint();
        };
        addAndMakeVisible(mb);
    }

    swellToggleButton.getProperties().set("style", "fxToggle");
    swellToggleButton.setTooltip("Toggle volume-swell attack morph (ducks pick transient into bowed pad bloom).");
    swellToggleButton.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    swellToggleButton.onClick = [this]() {
        auto* prm = apvts.getParameter("synthSwell");
        if (!prm) return;
        const float cur = *apvts.getRawParameterValue("synthSwell");
        if (cur > 0.008f) {
            if (cur > 0.04f) swellSavedValue = cur;
            prm->setValueNotifyingHost(0.0f);
        } else {
            prm->setValueNotifyingHost(prm->convertTo0to1(std::clamp(swellSavedValue, 0.10f, 1.0f)));
        }
        updateEffectsStyles();
        repaint();
    };
    addAndMakeVisible(swellToggleButton);

    swellSlider.setDoubleClickReturnValue(true, 0.0);
    swellSlider.setTooltip("Attack swell time: ducks pick transient into slow bowed pad bloom.");
    addAndMakeVisible(swellSlider);

    glideToggleButton.getProperties().set("style", "fxToggle");
    glideToggleButton.setTooltip("Toggle analog portamento pitch glide between consecutive notes.");
    glideToggleButton.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    glideToggleButton.onClick = [this]() {
        auto* prm = apvts.getParameter("synthGlide");
        if (!prm) return;
        const float cur = *apvts.getRawParameterValue("synthGlide");
        if (cur > 0.008f) {
            if (cur > 0.04f) glideSavedValue = cur;
            prm->setValueNotifyingHost(0.0f);
        } else {
            prm->setValueNotifyingHost(prm->convertTo0to1(std::clamp(glideSavedValue, 0.10f, 1.0f)));
        }
        updateEffectsStyles();
        repaint();
    };
    addAndMakeVisible(glideToggleButton);

    glideSlider.setDoubleClickReturnValue(true, 0.0);
    glideSlider.setTooltip("Portamento pitch glide speed between notes.");
    addAndMakeVisible(glideSlider);

    frontSensSlider.setDoubleClickReturnValue(true, 0.50);
    frontSensSlider.setTooltip("Note trigger sensitivity for light touch, tapping, and soft vocals.");
    addAndMakeVisible(frontSensSlider);

    // Inline Utility Strip Toggles
    markUtilBtn(fretToggleButton);
    fretToggleButton.setTooltip("Show or hide the 6-string fretboard visualizer.");
    fretToggleButton.onClick = [this]() {
        showFretboard = !showFretboard;
        updateWindowGeometry();
    };
    addAndMakeVisible(fretToggleButton);

    markUtilBtn(keysToggleButton);
    keysToggleButton.setTooltip("Show or hide the piano keyboard (C2-E6).");
    keysToggleButton.onClick = [this]() {
        showPiano = !showPiano;
        updateWindowGeometry();
    };
    addAndMakeVisible(keysToggleButton);

    markUtilBtn(learnLinkButton);
    learnLinkButton.getProperties().set("sageAccent", true);
    learnLinkButton.setTooltip("5-second pickup calibration: pluck open strings E2..E4 so Felt learns your pickups.");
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

    markUtilBtn(tunerButton);
    tunerButton.getProperties().set("vermAccent", true);
    tunerButton.setTooltip("Mute chromatic strobe tuner: silences MIDI notes while tuning.");
    tunerButton.onClick = [this]() {
        const bool next = !proc.isTunerMode();
        if (next && proc.isLearnGuitarActive()) {
            proc.cancelLearnGuitar();
            cachedLearnActive = false;
        }
        if (next) {
            if (auto* pFrz = apvts.getParameter("padFreeze")) pFrz->setValueNotifyingHost(0.0f);
            cachedPadFreeze = false;
        }
        proc.setTunerMode(next);
        cachedTunerMode = next;
        updateHeaderAndDrawerStyles();
        updateMonitoringStyles();
        repaint();
    };
    addAndMakeVisible(tunerButton);

    markTextBtn(monitorSynthButton, 7.6);
    monitorSynthButton.onClick = [this]() {
        if (auto* pDry = apvts.getParameter("dryThru")) pDry->setValueNotifyingHost(0.0f);
        cachedDryThru = false;
        updateMonitoringStyles();
    };
    addChildComponent(monitorSynthButton);

    markTextBtn(monitorBlendButton, 7.6);
    monitorBlendButton.getProperties().set("sageAccent", true);
    monitorBlendButton.setTooltip("Dry thru: mix clean input audio with synth voices (disabled when Safe is on).");
    monitorBlendButton.onClick = [this]() { dryToggleButton.triggerClick(); };
    addChildComponent(monitorBlendButton);

    markUtilBtn(holdButton);
    holdButton.getProperties().set("vermAccent", true);
    holdButton.setTooltip("Infinite pad freeze: latch active chord into an ambient background pad while soloing freely over top.");
    holdButton.onClick = [this]() {
        if (auto* param = apvts.getParameter("padFreeze")) {
            const bool cur = param->getValue() > 0.5f;
            param->setValueNotifyingHost(cur ? 0.0f : 1.0f);
            cachedPadFreeze = !cur;
        }
        updateMonitoringStyles();
        repaint();
    };
    addAndMakeVisible(holdButton);

    markUtilBtn(frontSpeakerSafeButton);
    frontSpeakerSafeButton.getProperties().set("hasDot", true);
    frontSpeakerSafeButton.getProperties().set("sageAccent", true);
    frontSpeakerSafeButton.setTooltip("Speaker-Safe Room Echo Canceller (MDF + Hammerstein): cancels speaker synth bleed up to 280 ms.");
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

    markUtilBtn(frontSilenceButton);
    frontSilenceButton.getProperties().set("vermAccent", true);
    frontSilenceButton.setTooltip("Silence all ringing notes, held chords, and synth tails immediately.");
    frontSilenceButton.onClick = [this]() {
        if (auto* hp = apvts.getParameter("sustainHold")) hp->setValueNotifyingHost(0.0f);
        if (auto* fp = apvts.getParameter("padFreeze")) fp->setValueNotifyingHost(0.0f);
        cachedPadFreeze = false;
        proc.triggerPanic();
        calSummaryToast = "silenced";
        calToastTicksRemaining = 110;
        updateMonitoringStyles();
        repaint();
    };
    addAndMakeVisible(frontSilenceButton);

    markTextBtn(detectedKeyButton, 7.6);
    detectedKeyButton.getProperties().set("vermAccent", true);
    detectedKeyButton.getProperties().set("alwaysOutlined", true);
    detectedKeyButton.setTooltip("Auto-detected musical key. Click to sync Harmonizer key and scale.");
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

    markTextBtn(learnSkipButton, 7.6);
    learnSkipButton.setTooltip("Skip this string.");
    learnSkipButton.onClick = [this]() { proc.skipLearnGuitarString(); };
    addChildComponent(learnSkipButton);

    markTextBtn(learnResetButton, 7.6);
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

    // Band 3B: 5 Compact Horizontal Voice Pills + Pitch Quantize [off | soft | lock]
    for (int i = 0; i < 5; ++i) {
        auto& vb = voiceToggles[static_cast<size_t>(i)];
        vb.setButtonText(kVoiceLabels[i]);
        vb.setClickingTogglesState(true);
        vb.setTooltip(juce::String(kVoiceTips[i]) + " Click any combination to stack.");
        vb.getProperties().set("style", "voiceLink");
        vb.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        addAndMakeVisible(vb);
    }

    for (int q = 0; q < 3; ++q) {
        auto& qb = quantCells[static_cast<size_t>(q)];
        qb.setButtonText(kQuantLabels[q]);
        qb.setTooltip(kQuantTips[q]);
        qb.getProperties().set("style", "segCell");
        qb.getProperties().set("monoCell", true);
        qb.getProperties().set("fontPt", 7.9);
        qb.getProperties().set("cTL", q == 0);
        qb.getProperties().set("cBL", q == 0);
        qb.getProperties().set("cTR", q == 2);
        qb.getProperties().set("cBR", q == 2);
        qb.getProperties().set("segMode", q == 0 ? "ink" : (q == 1 ? "pine" : "persimmon"));
        qb.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        qb.onClick = [this, q]() {
            if (auto* prm = apvts.getParameter("pitchQuantize")) {
                prm->setValueNotifyingHost(prm->convertTo0to1(static_cast<float>(q)));
            }
            cachedQuantizeIdx = q;
            updateVoiceAndHarmStyles();
        };
        addAndMakeVisible(qb);
    }

    for (int i = 0; i < 5; ++i) {
        auto& ob = frontOctaveCells[static_cast<size_t>(i)];
        ob.setButtonText(kOctaveLabels[i]);
        ob.setTooltip("Transpose tracked synth and MIDI pitch (-2 to +2 octaves).");
        ob.getProperties().set("style", "segCell");
        ob.getProperties().set("monoCell", true);
        ob.getProperties().set("fontPt", 7.8);
        ob.getProperties().set("cTL", i == 0);
        ob.getProperties().set("cBL", i == 0);
        ob.getProperties().set("cTR", i == 4);
        ob.getProperties().set("cBR", i == 4);
        ob.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        ob.onClick = [this, i]() {
            if (auto* param = apvts.getParameter("octaveShift")) {
                param->setValueNotifyingHost(param->convertTo0to1(static_cast<float>(i)));
            }
            cachedOctaveIdx = i;
            updateVoiceAndHarmStyles();
            updateSettingsControlStyles();
            repaint();
        };
        addAndMakeVisible(ob);
    }

    // Band 3C: Compact Harmonizer + Joined 5x2 Interval Matrix
    auto fillCombo = [](juce::ComboBox& cb, const juce::StringArray& items) {
        for (int i = 0; i < items.size(); ++i) cb.addItem(items[i], i + 1);
    };
    fillCombo(harmModeBox, {"Off", "3rd", "5th", "Oct Halo", "Power 5th", "Triad", "Open 5ths",
                            "Velvet 9th", "Custom", "Choir Low", "Close Choir"});
    fillCombo(harmKeyBox, {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"});
    fillCombo(harmScaleBox, {"Major", "Minor", "Lydian", "Dorian", "Mixolyd", "Pent Maj", "Pent Min"});
    harmModeBox.setTooltip("Choose a guitar or vocal choir harmonizer voicing, or click intervals below.");
    harmKeyBox.setTooltip("Musical key root for continuous pedal-steel diatonic harmony.");
    harmScaleBox.setTooltip("Scale mode for diatonic harmony intervals.");
    addAndMakeVisible(harmModeBox);
    addAndMakeVisible(harmKeyBox);
    addAndMakeVisible(harmScaleBox);

    markTextBtn(harmSnapButton, 7.8);
    harmSnapButton.getProperties().set("sageAccent", true);
    harmSnapButton.setTooltip("Snap harmony intervals and bends continuously into Key and Scale.");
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
        cell.getProperties().set("style", "segCell");
        cell.getProperties().set("monoCell", true);
        cell.getProperties().set("fontPt", 7.8);
        cell.getProperties().set("segMode", "pine");
        cell.getProperties().set("cTL", i == 0);
        cell.getProperties().set("cTR", i == 4);
        cell.getProperties().set("cBL", i == 5);
        cell.getProperties().set("cBR", i == 9);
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
            repaint();
        };
        addAndMakeVisible(cell);
    }

    // Band 4: Minimalist 2-Column Effects Toggle + Precision Line-Slider Bank
    for (int i = 0; i < 7; ++i) {
        auto& tb = fxToggleButtons[static_cast<size_t>(i)];
        tb.setButtonText(kFxLabels[i]);
        tb.setTooltip(kFxTips[i]);
        tb.getProperties().set("style", "fxToggle");
        tb.getProperties().set("vermLed", i == 6);
        tb.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        tb.onClick = [this, i]() {
            auto* param = apvts.getParameter(kFxParamIds[i]);
            if (!param) return;
            const float cur = *apvts.getRawParameterValue(kFxParamIds[i]);
            if (isFxParamActive(i, cur)) {
                if (i == 1 ? (cur < 0.96f) : (cur > 0.04f)) {
                    fxSavedValues[static_cast<size_t>(i)] = cur;
                }
                const float bypassVal = (i == 1) ? 1.0f : 0.0f;
                param->setValueNotifyingHost(param->convertTo0to1(bypassVal));
            } else {
                const float restoreVal = std::clamp(fxSavedValues[static_cast<size_t>(i)],
                                                    i == 1 ? 0.05f : 0.08f,
                                                    i == 1 ? 0.92f : 1.0f);
                param->setValueNotifyingHost(param->convertTo0to1(restoreVal));
            }
            updateEffectsStyles();
            repaint();
        };
        addAndMakeVisible(tb);
    }

    warpSlider.setDoubleClickReturnValue(true, 0.58);
    warpSlider.setTooltip("Stereo tape chorus width and slow organic drift.");
    filterSlider.setDoubleClickReturnValue(true, 0.64);
    filterSlider.setTooltip("Cytomic ZDF 2-pole lowpass cutoff (100% = open bypass).");
    shimmerSlider.setDoubleClickReturnValue(true, 0.14);
    shimmerSlider.setTooltip("Crystalline octave-up harmonic halo.");
    driveSlider.setDoubleClickReturnValue(true, 0.56);
    driveSlider.setTooltip("Warm analog asymmetric saturation.");
    delaySlider.setDoubleClickReturnValue(true, 0.30);
    delaySlider.setTooltip("Stereo ping-pong tape echo mix.");
    reverbSlider.setDoubleClickReturnValue(true, 0.44);
    reverbSlider.setTooltip("Acoustic chamber / hall diffusion mix.");
    splicerSlider.setDoubleClickReturnValue(true, 0.0);
    splicerSlider.setTooltip("Click-free rhythmic stereo gate splicer depth.");

    addAndMakeVisible(warpSlider);
    addAndMakeVisible(filterSlider);
    addAndMakeVisible(shimmerSlider);
    addAndMakeVisible(driveSlider);
    addAndMakeVisible(delaySlider);
    addAndMakeVisible(reverbSlider);
    addAndMakeVisible(splicerSlider);

    for (int m = 0; m < 5; ++m) {
        auto& pb = splicerPulseCells[static_cast<size_t>(m)];
        pb.setButtonText(kPulseLabels[m]);
        pb.setTooltip(kPulseTips[m]);
        pb.getProperties().set("style", "segCell");
        pb.getProperties().set("monoCell", true);
        pb.getProperties().set("fontPt", 7.6);
        pb.getProperties().set("cTL", m == 0);
        pb.getProperties().set("cBL", m == 0);
        pb.getProperties().set("cTR", m == 4);
        pb.getProperties().set("cBR", m == 4);
        pb.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        pb.onClick = [this, m]() {
            if (auto* prm = apvts.getParameter("synthSplicerMode")) {
                prm->setValueNotifyingHost(prm->convertTo0to1(static_cast<float>(m)));
            }
            if (*apvts.getRawParameterValue("synthSplicer") <= 0.008f) {
                if (auto* spPrm = apvts.getParameter("synthSplicer")) {
                    const float restore = (fxSavedValues[6] > 0.08f) ? std::clamp(fxSavedValues[6], 0.12f, 1.0f) : 0.82f;
                    spPrm->setValueNotifyingHost(spPrm->convertTo0to1(restore));
                }
            }
            cachedSplicerMode = m;
            updateEffectsStyles();
            repaint();
        };
        addAndMakeVisible(pb);
    }

    // Architectural Settings Drawer Controls (hidden until `setup` is toggled)
    for (int i = 0; i < 3; ++i) {
        auto& b = profileCells[static_cast<size_t>(i)];
        b.setButtonText(kProfileLabels[i]);
        b.getProperties().set("style", "segCell");
        b.getProperties().set("monoCell", false);
        b.getProperties().set("fontPt", 8.0);
        b.getProperties().set("cTL", i == 0);
        b.getProperties().set("cBL", i == 0);
        b.getProperties().set("cTR", i == 2);
        b.getProperties().set("cBR", i == 2);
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
    sensitivitySlider.setTooltip("Tracking sensitivity: left = stricter; right = catches soft fingerstyle and hammer-ons.");
    addChildComponent(sensitivitySlider);

    speakerSafeButton.getProperties().set("style", "hairlineBtn");
    speakerSafeButton.getProperties().set("sageAccent", true);
    speakerSafeButton.setTooltip("Speaker-Safe Anti-Feedback: cancels speaker synth bleed up to 280 ms and mutes dry thru.");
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

    liveModeButton.getProperties().set("style", "hairlineBtn");
    liveModeButton.setTooltip("Live (<5 ms): instant zero-lookahead response for live playing.");
    liveModeButton.onClick = [this]() {
        proc.setStudioMode(false);
        cachedStudioMode = false;
        updateSettingsControlStyles();
        repaint();
    };
    addChildComponent(liveModeButton);

    studioModeButton.getProperties().set("style", "hairlineBtn");
    studioModeButton.setTooltip("Studio (+12 ms): DAW-compensated lookahead for maximum chord precision.");
    studioModeButton.onClick = [this]() {
        proc.setStudioMode(true);
        cachedStudioMode = true;
        updateSettingsControlStyles();
        repaint();
    };
    addChildComponent(studioModeButton);

    autoLevelsButton.getProperties().set("style", "hairlineBtn");
    autoLevelsButton.setTooltip("1-click Auto-Calibrate: measures hum floor and playing level to set Gate and Gain.");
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
        if (auto* fp = apvts.getParameter("padFreeze")) fp->setValueNotifyingHost(0.0f);
        cachedPadFreeze = false;
        proc.triggerPanic();
        updateMonitoringStyles();
    };
    addChildComponent(panicButton);

    markTextBtn(audioSetupButton, 7.5);
    audioSetupButton.setButtonText("audio");
    audioSetupButton.setTooltip("Open macOS Audio and Microphone Device Settings.");
    audioSetupButton.onClick = []() { fretmidi::standalone::openAudioSettings(); };
    addChildComponent(audioSetupButton);
    audioSetupButton.setVisible(fretmidi::standalone::isAvailable());

    setupAudioDeviceButton.getProperties().set("style", "hairlineBtn");
    setupAudioDeviceButton.setButtonText("Audio");
    setupAudioDeviceButton.setTooltip("Choose macOS Microphone or USB Audio Interface and buffer size.");
    setupAudioDeviceButton.onClick = []() { fretmidi::standalone::openAudioSettings(); };
    addChildComponent(setupAudioDeviceButton);

    for (int i = 0; i < 5; ++i) {
        auto& b = octaveCells[static_cast<size_t>(i)];
        b.setButtonText(kOctaveLabels[i]);
        b.getProperties().set("style", "segCell");
        b.getProperties().set("monoCell", true);
        b.getProperties().set("fontPt", 8.0);
        b.getProperties().set("cTL", i == 0);
        b.getProperties().set("cBL", i == 0);
        b.getProperties().set("cTR", i == 4);
        b.getProperties().set("cBR", i == 4);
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
        b.getProperties().set("style", "segCell");
        b.getProperties().set("monoCell", false);
        b.getProperties().set("fontPt", 7.8);
        b.getProperties().set("cTL", i == 0);
        b.getProperties().set("cBL", i == 0);
        b.getProperties().set("cTR", i == 3);
        b.getProperties().set("cBR", i == 3);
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
    addSettingsCombo(modeBox, {"Poly 6-Str", "Mono Lead"});
    addSettingsCombo(tuningBox, {"Standard", "Drop D", "Eb Std", "D Std", "Drop C",
                                 "DADGAD", "Open D", "Open G", "FACGCE", "Custom"});
    addSettingsCombo(splitZoneBox, {"Full Neck", "Bass <= D3", "Hi >= G3"});
    addSettingsCombo(bendModeBox, {"Quantized", "Std MIDI", "MPE Poly"});
    addSettingsCombo(bendRangeBox, {"+/- 2 st", "+/- 12 st", "+/- 48 st"});
    addSettingsCombo(deadzoneBox, {"Off (Raw)", "Tight 12c", "Smart 18c", "Firm 25c"});
    addSettingsCombo(scaleTypeBox, {"Chromatic", "Major", "Minor", "Pent Maj", "Pent Min", "Blues", "Dorian", "Mixolyd"});
    addSettingsCombo(scaleRootBox, {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"});
    addSettingsCombo(pressureModeBox, {"Off", "Dynamics", "Bow Swell"});

    juce::StringArray chItems;
    for (int ch = 1; ch <= 16; ++ch) chItems.add("Ch " + juce::String(ch));
    addSettingsCombo(midiChannelBox, chItems);
    addSettingsCombo(inputChannelBox, {"Auto", "L+R", "Ch 1", "Ch 2"});
    inputChannelBox.setTooltip("Input channel routing: Auto avoids -6 dB loss on 1-channel USB interfaces.");

    addChildComponent(timbreButton);
    addChildComponent(hexMpeButton);
    addChildComponent(virtualMpeButton);

    for (int s = 0; s < 6; ++s) {
        auto& btn = stringModeCells[static_cast<size_t>(s)];
        btn.getProperties().set("style", "hairlineBtn");
        btn.setTooltip("Cycle string mode: Normal (0) -> Sub (-1) -> High (+1) -> Mute (X).");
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

    // APVTS Attachments (100% compatible with DAW automation and state reload)
    gainAtt        = std::make_unique<SliderAtt>(apvts, "inputGainDb", inputDial);
    dryLevelAtt    = std::make_unique<SliderAtt>(apvts, "dryLevel", dryDial);
    mixAtt         = std::make_unique<SliderAtt>(apvts, "synthMix", mixDial);
    harmMixAtt     = std::make_unique<SliderAtt>(apvts, "harmMix", harmDial);

    swellAtt       = std::make_unique<SliderAtt>(apvts, "synthSwell", swellSlider);
    glideAtt       = std::make_unique<SliderAtt>(apvts, "synthGlide", glideSlider);
    frontSensAtt   = std::make_unique<SliderAtt>(apvts, "sensitivity", frontSensSlider);

    warpAtt        = std::make_unique<SliderAtt>(apvts, "synthWarp", warpSlider);
    filterAtt      = std::make_unique<SliderAtt>(apvts, "synthTone", filterSlider);
    shimmerAtt     = std::make_unique<SliderAtt>(apvts, "synthShimmer", shimmerSlider);
    driveAtt       = std::make_unique<SliderAtt>(apvts, "synthDrive", driveSlider);
    delayAtt       = std::make_unique<SliderAtt>(apvts, "synthDelay", delaySlider);
    reverbAtt      = std::make_unique<SliderAtt>(apvts, "synthSpace", reverbSlider);
    splicerAtt     = std::make_unique<SliderAtt>(apvts, "synthSplicer", splicerSlider);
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

    cachedVocalMode        = (*apvts.getRawParameterValue("inputMode") > 0.5f);
    cachedMonoMode         = (static_cast<int>(*apvts.getRawParameterValue("trackingMode")) == 1);
    cachedBassSplit        = (*apvts.getRawParameterValue("bassSplit") > 0.5f);
    cachedPadFreeze        = (*apvts.getRawParameterValue("padFreeze") > 0.5f);
    cachedBpm              = std::clamp(juce::roundToInt(apvts.getRawParameterValue("synthBpm")->load()), 60, 180);
    activeUserPresetIdx    = proc.getActiveUserPresetIndex();
    presetBar.setActiveUserIndex(activeUserPresetIdx);
    cachedQuantizeIdx      = std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("pitchQuantize"))), 0, 2);
    cachedSplicerMode      = std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("synthSplicerMode"))), 0, 4);
    cachedOctaveIdx        = std::clamp(static_cast<int>(*apvts.getRawParameterValue("octaveShift")), 0, 4);
    cachedVelocityIdx      = std::clamp(static_cast<int>(*apvts.getRawParameterValue("velocityMode")), 0, 3);
    cachedProfileIdx       = std::clamp(static_cast<int>(*apvts.getRawParameterValue("inputProfile")), 0, 2);
    cachedBassOctEnabled   = (*apvts.getRawParameterValue("bassOctave") > 0.5f);
    cachedSpeakerSafe      = (*apvts.getRawParameterValue("speakerSafe") > 0.5f);
    cachedDryThru          = (*apvts.getRawParameterValue("dryThru") > 0.5f);
    cachedDryLevel         = *apvts.getRawParameterValue("dryLevel");
    cachedHarmMode         = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 10);
    cachedHarmIntervals    = static_cast<uint16_t>(
        std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("harmIntervals"))), 0, 1023));
    cachedHarmSnap         = (*apvts.getRawParameterValue("harmSnap") > 0.5f);
    cachedTuningIdx        = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 9);
    cachedOpenMidi         = resolveOpenMidi();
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
        presetBar.setOverrideLabel("MIDI Only");
    }
    for (int s = 0; s < 6; ++s) {
        cachedStrModes[static_cast<size_t>(s)] =
            std::clamp(static_cast<int>(*apvts.getRawParameterValue("strMode" + juce::String(s))), 0, 3);
    }

    applyTheme();
    updateVoiceAndHarmStyles();
    updateEffectsStyles();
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
    const int pianoExtra    = showPiano ? 34 : 0;
    const int fretExtra     = showFretboard ? 96 : 0;
    const int totalH        = kBaseHeight + pianoExtra + fretExtra;

    const bool instVisible = !showSettings;
    inputDial.setVisible(instVisible);
    dryToggleButton.setVisible(instVisible);
    dryDial.setVisible(instVisible);
    mixDial.setVisible(instVisible);
    harmDial.setVisible(instVisible);
    monitorBlendButton.setVisible(false);
    for (auto& mb : playModeCells) mb.setVisible(instVisible);
    swellToggleButton.setVisible(instVisible);
    swellSlider.setVisible(instVisible);
    glideToggleButton.setVisible(instVisible);
    glideSlider.setVisible(instVisible);
    frontSensSlider.setVisible(instVisible);
    for (auto& vb : voiceToggles) vb.setVisible(instVisible);
    for (auto& qb : quantCells) qb.setVisible(instVisible);
    for (auto& ob : frontOctaveCells) ob.setVisible(instVisible);
    harmModeBox.setVisible(instVisible);
    harmKeyBox.setVisible(instVisible);
    harmScaleBox.setVisible(instVisible);
    harmSnapButton.setVisible(instVisible);
    for (auto& ic : harmIntervalCells) ic.setVisible(instVisible);

    for (auto& fb : fxToggleButtons) fb.setVisible(instVisible);
    warpSlider.setVisible(instVisible);
    filterSlider.setVisible(instVisible);
    shimmerSlider.setVisible(instVisible);
    driveSlider.setVisible(instVisible);
    delaySlider.setVisible(instVisible);
    reverbSlider.setVisible(instVisible);
    splicerSlider.setVisible(instVisible);
    for (auto& pb : splicerPulseCells) pb.setVisible(instVisible);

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
    for (int q = 0; q < 3; ++q) {
        quantCells[static_cast<size_t>(q)].setToggleState(q == cachedQuantizeIdx, juce::dontSendNotification);
    }
    for (int o = 0; o < 5; ++o) {
        frontOctaveCells[static_cast<size_t>(o)].setToggleState(o == cachedOctaveIdx, juce::dontSendNotification);
    }
    const bool effMono  = cachedMonoMode || cachedVocalMode;
    const bool effSplit = !effMono && cachedBassSplit;
    playModeCells[0].setToggleState(!effMono && !effSplit, juce::dontSendNotification);
    playModeCells[0].setEnabled(!cachedVocalMode);
    playModeCells[1].setToggleState(effSplit, juce::dontSendNotification);
    playModeCells[1].setEnabled(!cachedVocalMode);
    playModeCells[2].setToggleState(effMono, juce::dontSendNotification);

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

void FretMIDIEditor::updateEffectsStyles() {
    int actCount = 0;
    for (int i = 0; i < 7; ++i) {
        const float val = *apvts.getRawParameterValue(kFxParamIds[i]);
        const bool active = isFxParamActive(i, val);
        if (active) {
            ++actCount;
            if (i == 1 ? (val < 0.96f) : (val > 0.04f)) {
                fxSavedValues[static_cast<size_t>(i)] = val;
            }
        }
        fxToggleButtons[static_cast<size_t>(i)].setToggleState(active, juce::dontSendNotification);
        if (i == 6) cachedSplicerOn = active;
    }
    cachedActiveFxCount = actCount;

    cachedSplicerMode = std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("synthSplicerMode"))), 0, 4);
    for (int m = 0; m < 5; ++m) {
        auto& pb = splicerPulseCells[static_cast<size_t>(m)];
        pb.getProperties().set("segMode", cachedSplicerOn ? "ink" : "muted");
        pb.setToggleState(m == cachedSplicerMode, juce::dontSendNotification);
        pb.repaint();
    }

    const float swVal = *apvts.getRawParameterValue("synthSwell");
    const bool swOn = swVal > 0.008f;
    if (swVal > 0.04f) swellSavedValue = swVal;
    cachedSwellOn = swOn;
    swellToggleButton.setToggleState(swOn, juce::dontSendNotification);

    const float glVal = *apvts.getRawParameterValue("synthGlide");
    const bool glOn = glVal > 0.008f;
    if (glVal > 0.04f) glideSavedValue = glVal;
    cachedGlideOn = glOn;
    glideToggleButton.setToggleState(glOn, juce::dontSendNotification);
}

void FretMIDIEditor::updateMonitoringStyles() {
    const bool blendAllowed = !cachedSpeakerSafe;
    const float rawDry = *apvts.getRawParameterValue("dryLevel");
    if (rawDry > 0.04f) drySavedValue = rawDry;
    const bool blendOn = blendAllowed && (rawDry > 0.008f || cachedDryThru);
    monitorSynthButton.setToggleState(!blendOn, juce::dontSendNotification);
    monitorBlendButton.setToggleState(blendOn, juce::dontSendNotification);
    monitorBlendButton.setEnabled(blendAllowed);
    dryToggleButton.setToggleState(blendOn, juce::dontSendNotification);
    dryToggleButton.setEnabled(blendAllowed);
    dryDial.setEnabled(blendAllowed);
    dryDial.repaint();

    const bool freezeOn = (*apvts.getRawParameterValue("padFreeze") > 0.5f);
    cachedPadFreeze = freezeOn;
    holdButton.setToggleState(freezeOn, juce::dontSendNotification);
    holdButton.setButtonText(freezeOn ? "freeze*" : "freeze");

    frontSpeakerSafeButton.setToggleState(cachedSpeakerSafe, juce::dontSendNotification);
    frontSpeakerSafeButton.setButtonText("safe");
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

    juce::String spkTxt = "Speaker-Safe";
    if (cachedSpeakerSafe) {
        if (cachedBleedErleDb >= 1.5f) {
            spkTxt = "Safe (-" + juce::String(static_cast<int>(std::lround(cachedBleedErleDb))) + " dB)";
        } else {
            spkTxt = "Safe (On)";
        }
    }
    speakerSafeButton.setButtonText(spkTxt);
    speakerSafeButton.setToggleState(cachedSpeakerSafe, juce::dontSendNotification);

    const bool calRun = (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
                         cachedCal.phase == fretmidi::AutoCalibrator::Phase::PlayPrompt);
    autoLevelsButton.setButtonText(calRun ? "Cancel" : "Auto Cal");
    autoLevelsButton.setToggleState(calRun, juce::dontSendNotification);

    settingsLearnButton.setButtonText(cachedLearnActive ? "Stop"
                                                        : (cachedGuitarCalibrated ? "Learned" : "Pickup"));
    settingsLearnButton.setToggleState(cachedLearnActive || cachedGuitarCalibrated, juce::dontSendNotification);

    const bool bassOn = cachedBassOctEnabled;
    const bool bassAct = bassOn && cachedBassOct.active;
    bassOctButton.setToggleState(bassOn, juce::dontSendNotification);
    bassOctButton.setButtonText(bassAct ? ("Sub " + midiToNoteName(cachedBassOct.emittedMidiNote))
                                        : (bassOn ? "Bass -1 On" : "Bass -1"));
}

void FretMIDIEditor::updateHeaderAndDrawerStyles() {
    inputGuitarButton.setToggleState(!cachedVocalMode, juce::dontSendNotification);
    inputVocalButton.setToggleState(cachedVocalMode, juce::dontSendNotification);

    settingsButton.setButtonText(showSettings ? "done" : "setup");
    settingsButton.setToggleState(showSettings, juce::dontSendNotification);

    tunerButton.setButtonText(cachedTunerMode ? "tuning" : "tuner");
    tunerButton.setToggleState(cachedTunerMode, juce::dontSendNotification);

    learnLinkButton.setButtonText(cachedLearnActive ? "stop" : "cal");
    learnLinkButton.setToggleState(!cachedVocalMode && (cachedLearnActive || cachedGuitarCalibrated),
                                   juce::dontSendNotification);
    learnLinkButton.setEnabled(!cachedVocalMode);

    fretToggleButton.setToggleState(showFretboard, juce::dontSendNotification);
    keysToggleButton.setToggleState(showPiano, juce::dontSendNotification);

    const bool normalStage = !cachedLearnActive && !cachedTunerMode;
    recButton.setActiveState(cachedMidiRecording, cachedRecNoteCount);
    recButton.setVisible(normalStage);

    const bool hasTake = normalStage && (cachedRecNoteCount > 0);
    const bool wasVis  = saveMidiButton.isVisible();
    saveMidiButton.setActiveState(hasTake && !cachedMidiRecording, cachedRecNoteCount);
    saveMidiButton.setVisible(hasTake);
    if (wasVis != hasTake && getWidth() > 0) resized();

    const bool showKey = hasDetectedKey && normalStage;
    detectedKeyButton.setVisible(showKey);
    if (showKey) {
        const juce::String rootLow = juce::String(kKeyNames[detectedKeyRoot]).toLowerCase();
        detectedKeyButton.setButtonText(rootLow + (detectedKeyMinor ? " min | sync" : " maj | sync"));
    }

    learnSkipButton.setVisible(cachedLearnActive);
    learnResetButton.setVisible(cachedLearnActive);
}

void FretMIDIEditor::updateStringMatrixStyles() {
    static constexpr const char* kModeTags[4] = {"0", "-1", "+1", "X"};
    for (int s = 0; s < 6; ++s) {
        auto& btn = stringModeCells[static_cast<size_t>(s)];
        const int m = std::clamp(cachedStrModes[static_cast<size_t>(s)], 0, 3);
        btn.setButtonText(midiToNoteName(cachedOpenMidi[static_cast<size_t>(s)]) + " " + kModeTags[m]);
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
    presetBaselineMask = 0u;
    for (int i = 0; i < 5; ++i) {
        if (*apvts.getRawParameterValue(kSynthParamIds[i]) > 0.5f) {
            presetBaselineMask |= (1u << static_cast<unsigned>(i));
        }
    }
    presetBaselineHarm = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 10);
    isRandomPatch = false;
    activeUserPresetIdx = -1;
    presetDirty = false;
    presetBar.setActiveUserIndex(-1);
    presetBar.setDirty(false);
    presetBar.setOverrideLabel({});
    applyTheme();
    updateEffectsStyles();
    updateVoiceAndHarmStyles();
    updateWindowGeometry();
}

void FretMIDIEditor::syncForSnapshot(bool expandAdvanced) {
    showSettings = expandAdvanced;
    updateWindowGeometry();
    timerCallback();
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

    if (cachedPeak >= 0.96f) {
        clipHoldTicks = 48;
        uiChanged = true;
    } else if (clipHoldTicks > 0) {
        --clipHoldTicks;
        uiChanged = true;
    }

    proc.copySynthScope(synthScopeBuf.data(), FretMIDIProcessor::kScopeSize);

    if (fretmidi::standalone::isAvailable()) {
        const int buf = fretmidi::standalone::getCurrentBufferSize();
        if (buf > 0 && buf != cachedStandaloneBuf) {
            cachedStandaloneBuf = buf;
            audioSetupButton.setTooltip("Audio and Mic Settings (" + juce::String(buf) + " smp)");
            uiChanged = true;
        }
    }

    const int curProg = std::clamp(proc.getCurrentProgram(), 0, kNumPresets - 1);
    const int curUserProg = proc.getActiveUserPresetIndex();
    bool presetJustSwitched = false;
    if (curUserProg != activeUserPresetIdx) {
        activeUserPresetIdx = curUserProg;
        presetBar.setActiveUserIndex(curUserProg);
        uiChanged = true;
    }
    if (curProg != activePresetIdx && curUserProg < 0) {
        activePresetIdx = curProg;
        isRandomPatch = false;
        presetJustSwitched = true;
        presetBar.setPresetIndex(curProg);
        presetDirty = false;
        presetBar.setDirty(false);
        presetBar.setOverrideLabel({});
    }
    const bool vocalNow = (*apvts.getRawParameterValue("inputMode") > 0.5f);
    if (vocalNow != cachedVocalMode) {
        cachedVocalMode = vocalNow;
        ribbonCount = 0;
        ribbonHead = 0;
        updateHeaderAndDrawerStyles();
        uiChanged = true;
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
    const int qIdxNow = std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("pitchQuantize"))), 0, 2);
    const int hModeNow = std::clamp(static_cast<int>(*apvts.getRawParameterValue("harmMode")), 0, 10);
    const uint16_t hMaskNow = static_cast<uint16_t>(
        std::clamp(static_cast<int>(std::lround(*apvts.getRawParameterValue("harmIntervals"))), 0, 1023));
    const bool hSnapNow = (*apvts.getRawParameterValue("harmSnap") > 0.5f);
    if (presetJustSwitched) {
        presetBaselineMask = synMaskNow;
        presetBaselineHarm = hModeNow;
    }
    if (synMaskNow != cachedSynthMask || qIdxNow != cachedQuantizeIdx ||
        hModeNow != cachedHarmMode || hMaskNow != cachedHarmIntervals || hSnapNow != cachedHarmSnap) {
        cachedSynthMask = synMaskNow;
        cachedQuantizeIdx = qIdxNow;
        cachedHarmMode = hModeNow;
        cachedHarmIntervals = hMaskNow;
        cachedHarmSnap = hSnapNow;
        if (!isRandomPatch && synMaskNow != 0u) presetBar.setOverrideLabel({});
        const bool dirtyNow = (synMaskNow != presetBaselineMask) || (hModeNow != presetBaselineHarm);
        if (dirtyNow != presetDirty) {
            presetDirty = dirtyNow;
            presetBar.setDirty(presetDirty);
        }
        updateVoiceAndHarmStyles();
        uiChanged = true;
    }

    const int prevFxCount = cachedActiveFxCount;
    const bool prevSplOn  = cachedSplicerOn;
    const int prevSplMode = cachedSplicerMode;
    const bool prevSwOn   = cachedSwellOn;
    const bool prevGlOn   = cachedGlideOn;
    updateEffectsStyles();
    if (cachedActiveFxCount != prevFxCount || cachedSplicerOn != prevSplOn || cachedSplicerMode != prevSplMode ||
        cachedSwellOn != prevSwOn || cachedGlideOn != prevGlOn) {
        uiChanged = true;
    }

    const bool monoNow    = (static_cast<int>(*apvts.getRawParameterValue("trackingMode")) == 1);
    const bool splitNow   = (*apvts.getRawParameterValue("bassSplit") > 0.5f);
    const bool freezeNow  = (*apvts.getRawParameterValue("padFreeze") > 0.5f);
    const int bpmNow      = std::clamp(juce::roundToInt(apvts.getRawParameterValue("synthBpm")->load()), 60, 180);
    if (monoNow != cachedMonoMode || splitNow != cachedBassSplit) {
        cachedMonoMode  = monoNow;
        cachedBassSplit = splitNow;
        updateVoiceAndHarmStyles();
        uiChanged = true;
    }
    if (freezeNow != cachedPadFreeze) {
        cachedPadFreeze = freezeNow;
        updateMonitoringStyles();
        uiChanged = true;
    }
    if (bpmNow != cachedBpm) {
        cachedBpm = bpmNow;
        uiChanged = true;
    }
    if (bpmTapFlashTicks > 0) {
        --bpmTapFlashTicks;
        uiChanged = true;
    }

    const bool spkSafeNow = (*apvts.getRawParameterValue("speakerSafe") > 0.5f);
    const bool dryNow     = (*apvts.getRawParameterValue("dryThru") > 0.5f);
    const float dryLvlNow = *apvts.getRawParameterValue("dryLevel");
    const float erleNow   = proc.getBleedErleDb();
    const bool lockedNow  = proc.isBleedDelayLocked();
    const bool sustNow    = proc.isSustainActive();
    if (spkSafeNow != cachedSpeakerSafe || dryNow != cachedDryThru || std::abs(dryLvlNow - cachedDryLevel) >= 0.005f ||
        sustNow != cachedSustainActive || std::abs(erleNow - cachedBleedErleDb) >= 0.8f || lockedNow != cachedBleedLocked) {
        cachedSpeakerSafe = spkSafeNow;
        cachedDryThru = dryNow;
        cachedDryLevel = dryLvlNow;
        cachedSustainActive = sustNow;
        cachedBleedErleDb = erleNow;
        cachedBleedLocked = lockedNow;
        updateMonitoringStyles();
        updateSettingsControlStyles();
        uiChanged = true;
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
        updateVoiceAndHarmStyles();
        updateSettingsControlStyles();
        uiChanged = true;
    }

    const int tuningIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 9);
    const auto openNow  = resolveOpenMidi();
    cachedScaleType = std::clamp(static_cast<int>(*apvts.getRawParameterValue("scaleType")), 0, 7);
    cachedScaleRoot = std::clamp(static_cast<int>(*apvts.getRawParameterValue("scaleRoot")), 0, 11);
    bool strDirty = (tuningIdx != cachedTuningIdx) || (openNow != cachedOpenMidi);
    cachedTuningIdx = tuningIdx;
    cachedOpenMidi  = openNow;
    if (strDirty) uiChanged = true;
    for (int s = 0; s < 6; ++s) {
        const int m = std::clamp(static_cast<int>(*apvts.getRawParameterValue("strMode" + juce::String(s))), 0, 3);
        if (m != cachedStrModes[static_cast<size_t>(s)]) {
            cachedStrModes[static_cast<size_t>(s)] = m;
            strDirty = true;
        }
    }
    if (strDirty) updateStringMatrixStyles();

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
// Direct Horizontal Gate Drag on Slim Input Bar (-75..-20 dB)
// ============================================================================
void FretMIDIEditor::applyGateFromMeterX(float mouseX) {
    if (sweetTubeRect.getWidth() <= 8.0f) return;
    const float norm = std::clamp((mouseX - sweetTubeRect.getX()) / sweetTubeRect.getWidth(), 0.0f, 1.0f);
    const float rawDb = -75.0f + norm * 75.0f;
    const float gateDb = std::round(std::clamp(rawDb, -75.0f, -20.0f) * 2.0f) * 0.5f;
    if (auto* p = apvts.getParameter("noiseGateDb")) {
        p->setValueNotifyingHost(p->convertTo0to1(gateDb));
    }
    repaint();
}

std::array<int, 6> FretMIDIEditor::resolveOpenMidi() const {
    const int tIdx = std::clamp(static_cast<int>(*apvts.getRawParameterValue("tuningRange")), 0, 9);
    std::array<int, 6> out{};
    if (tIdx < kNumTuningPresets) {
        for (int s = 0; s < 6; ++s) out[static_cast<size_t>(s)] = kTuningOpenMidi[tIdx][s];
    } else {
        for (int s = 0; s < 6; ++s) {
            auto* raw = apvts.getRawParameterValue("openMidi" + juce::String(s));
            out[static_cast<size_t>(s)] = raw
                ? std::clamp(static_cast<int>(std::lround(raw->load())), 36, 76)
                : kTuningOpenMidi[0][s];
        }
    }
    return out;
}

void FretMIDIEditor::applyTuningPreset(int presetIdx) {
    const int pIdx = std::clamp(presetIdx, 0, kNumTuningPresets - 1);
    for (int s = 0; s < 6; ++s) {
        if (auto* pOpen = apvts.getParameter("openMidi" + juce::String(s))) {
            pOpen->setValueNotifyingHost(pOpen->convertTo0to1(static_cast<float>(kTuningOpenMidi[pIdx][s])));
        }
    }
    if (auto* pTun = apvts.getParameter("tuningRange")) {
        pTun->setValueNotifyingHost(pTun->convertTo0to1(static_cast<float>(pIdx)));
    }
    cachedTuningIdx = pIdx;
    cachedOpenMidi  = resolveOpenMidi();
    updateStringMatrixStyles();
    repaint();
}

void FretMIDIEditor::applyCustomOpenString(int strIdx, int newMidi) {
    const int s = std::clamp(strIdx, 0, 5);
    auto next = resolveOpenMidi();
    next[static_cast<size_t>(s)] = std::clamp(newMidi, 36, 76);

    for (int k = 0; k < 6; ++k) {
        if (auto* pOpen = apvts.getParameter("openMidi" + juce::String(k))) {
            pOpen->setValueNotifyingHost(pOpen->convertTo0to1(static_cast<float>(next[static_cast<size_t>(k)])));
        }
    }

    int matchedPreset = 9; // Custom
    for (int p = 0; p < kNumTuningPresets; ++p) {
        bool allSame = true;
        for (int k = 0; k < 6; ++k) {
            if (next[static_cast<size_t>(k)] != kTuningOpenMidi[p][k]) { allSame = false; break; }
        }
        if (allSame) { matchedPreset = p; break; }
    }
    if (auto* pTun = apvts.getParameter("tuningRange")) {
        pTun->setValueNotifyingHost(pTun->convertTo0to1(static_cast<float>(matchedPreset)));
    }
    cachedTuningIdx = matchedPreset;
    cachedOpenMidi  = next;
    updateStringMatrixStyles();
    repaint();
}

void FretMIDIEditor::showStringTuningMenu(int focusStr) {
    if (cachedVocalMode) return;
    const auto cur = resolveOpenMidi();
    juce::PopupMenu menu;

    if (focusStr >= 0 && focusStr < 6) {
        const int curM = cur[static_cast<size_t>(focusStr)];
        const juce::String sTitle = "String " + juce::String(6 - focusStr) + " (" + midiToNoteName(curM) + ")";
        menu.addSectionHeader(sTitle);
        if (curM < 76) menu.addItem(100 + focusStr * 10 + 1, "Tune Up +1 st (" + midiToNoteName(curM + 1) + ")");
        if (curM > 36) menu.addItem(100 + focusStr * 10 + 2, "Tune Down -1 st (" + midiToNoteName(curM - 1) + ")");

        juce::PopupMenu noteSub;
        for (int m = 72; m >= 36; --m) {
            noteSub.addItem(1000 + focusStr * 100 + (m - 36), midiToNoteName(m), true, m == curM);
        }
        menu.addSubMenu("Set Exact Note...", noteSub);
        menu.addSeparator();
    } else {
        menu.addSectionHeader("Per-String Open Notes");
        for (int s = 0; s < 6; ++s) {
            const int curM = cur[static_cast<size_t>(s)];
            juce::PopupMenu noteSub;
            for (int m = 72; m >= 36; --m) {
                noteSub.addItem(1000 + s * 100 + (m - 36), midiToNoteName(m), true, m == curM);
            }
            menu.addSubMenu("String " + juce::String(6 - s) + ": " + midiToNoteName(curM), noteSub);
        }
        menu.addSeparator();
    }

    menu.addSectionHeader("Guitar Tunings");
    for (int p = 0; p < kNumTuningPresets; ++p) {
        menu.addItem(1 + p, kTuningMenuLabels[p], true, cachedTuningIdx == p);
    }

    menu.showMenuAsync(juce::PopupMenu::Options().withParentComponent(this),
                       [this](int res) {
                           if (res <= 0) return;
                           if (res >= 1 && res <= kNumTuningPresets) {
                               applyTuningPreset(res - 1);
                           } else if (res >= 100 && res < 200) {
                               const int s = (res - 100) / 10;
                               const int act = (res - 100) % 10;
                               const auto now = resolveOpenMidi();
                               if (s >= 0 && s < 6) {
                                   applyCustomOpenString(s, now[static_cast<size_t>(s)] + (act == 1 ? 1 : -1));
                               }
                           } else if (res >= 1000 && res < 1700) {
                               const int rem = res - 1000;
                               const int s = rem / 100;
                               const int m = 36 + (rem % 100);
                               applyCustomOpenString(s, m);
                           }
                       });
}

void FretMIDIEditor::mouseMove(const juce::MouseEvent& e) {
    const auto pt = e.getPosition();
    const bool overGate = sweetTubeRect.expanded(4.0f, 9.0f).contains(e.position);
    const bool overBpm  = !showSettings && fxBpmPillRect.contains(pt);
    int overStr = -1;
    bool overPill = false;
    if (!cachedVocalMode && !cachedLearnActive) {
        if (stageTuningPillRect.contains(pt)) overPill = true;
        if (!cachedTunerMode) {
            for (int s = 0; s < 6; ++s) {
                if (stageStringRects[static_cast<size_t>(s)].contains(pt)) { overStr = s; break; }
            }
        } else {
            for (int s = 0; s < 6; ++s) {
                if (tunerStringRects[static_cast<size_t>(s)].contains(pt)) { overStr = s; break; }
            }
        }
    }
    if (overGate != hoveringGate || overStr != hoveredStageString || overPill != hoveringTuningPill || overBpm != hoveringBpmPill) {
        hoveringGate = overGate;
        hoveredStageString = overStr;
        hoveringTuningPill = overPill;
        hoveringBpmPill = overBpm;
        if (overGate) setMouseCursor(juce::MouseCursor::LeftRightResizeCursor);
        else if (overStr >= 0 || overPill || overBpm) setMouseCursor(juce::MouseCursor::PointingHandCursor);
        else setMouseCursor(juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void FretMIDIEditor::mouseDown(const juce::MouseEvent& e) {
    const auto pt = e.getPosition();
    if (!showSettings && fxBpmPillRect.contains(pt)) {
        if (e.mods.isRightButtonDown() || e.mods.isAltDown()) {
            bpmTapTimesMs.clear();
            if (auto* p = apvts.getParameter("synthBpm")) {
                p->beginChangeGesture();
                p->setValueNotifyingHost(p->convertTo0to1(132.0f));
                p->endChangeGesture();
            }
            cachedBpm = 132;
            repaint();
            return;
        }
        draggingBpm = true;
        bpmDragMoved = false;
        bpmDragStartX = e.position.x;
        bpmDragStartVal = cachedBpm;
        if (auto* p = apvts.getParameter("synthBpm")) p->beginChangeGesture();
        return;
    }
    if (sweetTubeRect.expanded(4.0f, 9.0f).contains(e.position)) {
        draggingGate = true;
        if (auto* p = apvts.getParameter("noiseGateDb")) p->beginChangeGesture();
        applyGateFromMeterX(e.position.x);
        return;
    }
    if (!cachedVocalMode && !cachedLearnActive) {
        if (stageTuningPillRect.contains(pt)) {
            showStringTuningMenu(-1);
            return;
        }
        if (!cachedTunerMode) {
            for (int s = 0; s < 6; ++s) {
                if (stageStringRects[static_cast<size_t>(s)].contains(pt)) {
                    if (e.mods.isRightButtonDown()) {
                        applyCustomOpenString(s, cachedOpenMidi[static_cast<size_t>(s)] - 1);
                    } else {
                        showStringTuningMenu(s);
                    }
                    return;
                }
            }
        } else {
            for (int s = 0; s < 6; ++s) {
                if (tunerStringRects[static_cast<size_t>(s)].contains(pt)) {
                    showStringTuningMenu(s);
                    return;
                }
            }
        }
    }
}

void FretMIDIEditor::mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) {
    if (std::abs(wheel.deltaY) < 1e-4f && std::abs(wheel.deltaX) < 1e-4f) return;
    const auto pt = e.getPosition();
    if (!showSettings && fxBpmPillRect.contains(pt)) {
        bpmTapTimesMs.clear();
        const float d = (std::abs(wheel.deltaY) >= std::abs(wheel.deltaX)) ? wheel.deltaY : wheel.deltaX;
        const int nextBpm = std::clamp(cachedBpm + (d > 0.0f ? 1 : -1), 60, 180);
        if (auto* p = apvts.getParameter("synthBpm")) {
            p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(nextBpm)));
        }
        cachedBpm = nextBpm;
        repaint();
        return;
    }
    if (cachedVocalMode || cachedLearnActive || std::abs(wheel.deltaY) < 1e-4f) return;
    for (int s = 0; s < 6; ++s) {
        const auto& r = cachedTunerMode ? tunerStringRects[static_cast<size_t>(s)]
                                        : stageStringRects[static_cast<size_t>(s)];
        if (r.contains(pt)) {
            applyCustomOpenString(s, cachedOpenMidi[static_cast<size_t>(s)] + (wheel.deltaY > 0.0f ? 1 : -1));
            return;
        }
    }
}

void FretMIDIEditor::mouseDrag(const juce::MouseEvent& e) {
    if (draggingBpm) {
        const float dx = e.position.x - bpmDragStartX;
        if (!bpmDragMoved && std::abs(dx) < 4.0f) return;
        bpmDragMoved = true;
        bpmTapTimesMs.clear();
        const int nextBpm = std::clamp(bpmDragStartVal + juce::roundToInt(dx / 2.2f), 60, 180);
        if (nextBpm != cachedBpm) {
            if (auto* p = apvts.getParameter("synthBpm")) {
                p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(nextBpm)));
            }
            cachedBpm = nextBpm;
            repaint();
        }
        return;
    }
    if (draggingGate) applyGateFromMeterX(e.position.x);
}

void FretMIDIEditor::mouseUp(const juce::MouseEvent& e) {
    if (draggingBpm) {
        draggingBpm = false;
        if (auto* p = apvts.getParameter("synthBpm")) {
            if (!bpmDragMoved && fxBpmPillRect.expanded(6).contains(e.getPosition())) {
                const double nowMs = juce::Time::getMillisecondCounterHiRes();
                if (!bpmTapTimesMs.empty() && (nowMs - bpmTapTimesMs.back()) > 1800.0) {
                    bpmTapTimesMs.clear();
                }
                bpmTapTimesMs.push_back(nowMs);
                if (bpmTapTimesMs.size() > 5) bpmTapTimesMs.erase(bpmTapTimesMs.begin());
                bpmTapFlashTicks = 10;
                if (bpmTapTimesMs.size() >= 2) {
                    const double avgMs = (bpmTapTimesMs.back() - bpmTapTimesMs.front())
                                       / static_cast<double>(bpmTapTimesMs.size() - 1);
                    if (avgMs >= 260.0 && avgMs <= 1650.0) {
                        const int tappedBpm = std::clamp(juce::roundToInt(60000.0 / avgMs), 60, 180);
                        p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(tappedBpm)));
                        cachedBpm = tappedBpm;
                    }
                }
            }
            p->endChangeGesture();
        }
        bpmDragMoved = false;
        repaint();
        return;
    }
    if (draggingGate) {
        draggingGate = false;
        if (auto* p = apvts.getParameter("noiseGateDb")) p->endChangeGesture();
        repaint();
        return;
    }
    if (showFretboard && fretLearnClickRect.contains(e.getPosition())) {
        learnLinkButton.triggerClick();
    }
}

void FretMIDIEditor::mouseDoubleClick(const juce::MouseEvent& e) {
    if (sweetTubeRect.expanded(4.0f, 9.0f).contains(e.position)) {
        if (auto* p = apvts.getParameter("noiseGateDb")) {
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(-58.5f));
            p->endChangeGesture();
        }
        repaint();
    }
}

juce::String FretMIDIEditor::midiToNoteName(int midiNote) {
    static const char* names[12] = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};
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
// Paint -- Minimalist Architectural Pocket Monolith
// ============================================================================
void FretMIDIEditor::paint(juce::Graphics& g) {
    g.fillAll(theme.bg);
    drawHeader(g);

    // Band 2: Split Architectural Stage | Wave + Input
    if (cachedLearnActive) {
        drawLearnGuitarWizard(g, heroCanvasRect);
    } else if (cachedTunerMode) {
        drawProTuner(g, heroCanvasRect);
    } else {
        drawHeroWaveformAndPitch(g, heroCanvasRect);
    }

    if (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor ||
        cachedCal.phase == fretmidi::AutoCalibrator::Phase::PlayPrompt) {
        drawCalibrationBanner(g, heroCanvasRect.withTrimmedTop(heroCanvasRect.getHeight() - 38).reduced(12, 4));
    }

    g.setColour(theme.grid);
    g.drawVerticalLine(voicesCanvasRect.getX(), static_cast<float>(stageGlassRect.getY()),
                       static_cast<float>(stageGlassRect.getBottom()));
    g.drawHorizontalLine(sweetMeterRect.getY(), static_cast<float>(voicesCanvasRect.getX()),
                         static_cast<float>(getWidth()));
    g.drawHorizontalLine(stageGlassRect.getBottom(), 0.0f, static_cast<float>(getWidth()));

    drawVoicesWaveformCanvas(g, voicesCanvasRect);
    drawHorizontalGateMeter(g, sweetMeterRect);

    if (showPiano) {
        drawMiniPianoKeyboard(g, pianoRect);
        g.setColour(theme.grid);
        g.drawHorizontalLine(pianoRect.getBottom(), 0.0f, static_cast<float>(getWidth()));
    }

    // Utility & Status Strip
    g.setColour(theme.bay);
    g.fillRect(utilityStripRect);
    g.setColour(theme.grid);
    g.drawHorizontalLine(utilityStripRect.getBottom(), 0.0f, static_cast<float>(getWidth()));

    juce::String statusTxt;
    juce::Colour statusCol = theme.inkMuted;
    if (calToastTicksRemaining > 0 && calSummaryToast.isNotEmpty()) {
        statusTxt = calSummaryToast.toLowerCase();
        statusCol = theme.sage;
    } else if (cachedMidiRecording) {
        statusTxt = "recording midi (" + juce::String(cachedRecNoteCount) + " notes)";
        statusCol = theme.vermilion;
    } else if (cachedSpeakerSafe && cachedBleedErleDb >= 1.5f) {
        statusTxt = "speaker-safe -" + juce::String(static_cast<int>(std::lround(cachedBleedErleDb))) + " dB";
        statusCol = theme.sage;
    } else {
        int activeV = 0;
        for (const auto& v : cachedVoices) if (v.active) ++activeV;
        if (activeV > 0) {
            statusTxt = cachedVocalMode ? "singing" : (juce::String(activeV) + (activeV == 1 ? " voice" : " voices"));
            if (cachedHarmCount > 0) statusTxt += " + " + juce::String(cachedHarmCount) + " harm";
            statusCol = theme.ink;
        } else {
            statusTxt = cachedStudioMode ? "ready (studio +12ms)" : "ready";
        }
    }
    g.setColour(statusCol);
    g.setFont(teMono(8.0f, statusCol != theme.inkMuted));
    g.drawText(statusTxt, 14, utilityStripRect.getY(), 354, utilityStripRect.getHeight(),
               juce::Justification::centredLeft, true);

    if (showFretboard) {
        drawFretboard(g, fretboardRect);
        g.setColour(theme.grid);
        g.drawHorizontalLine(fretboardRect.getBottom(), 0.0f, static_cast<float>(getWidth()));
    }

    if (!showSettings) {
        // Symmetrical 50% / 50% Console Grid (x = 340 center spine aligned with EFFECTS)
        g.setColour(theme.grid);
        g.drawVerticalLine(harmCardRect.getX(), static_cast<float>(lowerTopY),
                           static_cast<float>(levelsCardRect.getBottom()));
        g.drawHorizontalLine(voicesCardRect.getBottom(), 0.0f, static_cast<float>(getWidth()));
        g.drawHorizontalLine(levelsCardRect.getBottom(), 0.0f, static_cast<float>(getWidth()));

        // Row 3A Headers: VOICES (left 50%) | HARMONIZER (right 50%)
        g.setColour(theme.ink);
        g.setFont(teMono(8.0f, true));
        g.drawText("VOICES",     voicesCardRect.getX() + 14, voicesCardRect.getY() + 6, 90,  14, juce::Justification::centredLeft);
        g.drawText("HARMONIZER", harmCardRect.getX() + 14,   harmCardRect.getY() + 6,   110, 14, juce::Justification::centredLeft);

        juce::String voiceStat;
        int voiceCnt = 0;
        for (int i = 0; i < 5; ++i) {
            if ((cachedSynthMask & (1u << static_cast<unsigned>(i))) != 0u) {
                ++voiceCnt;
                if (voiceCnt <= 2) {
                    if (voiceStat.isNotEmpty()) voiceStat += " + ";
                    voiceStat += kVoiceLabels[i];
                }
            }
        }
        if (voiceCnt == 0) voiceStat = "muted";
        else if (voiceCnt > 2) voiceStat = juce::String(voiceCnt) + " voices";
        const int octShift = cachedOctaveIdx - 2;
        if (octShift != 0) {
            voiceStat += " | oct " + (octShift > 0 ? ("+" + juce::String(octShift)) : juce::String(octShift));
        }
        g.setColour(theme.inkMuted);
        g.setFont(teMono(7.7f, false));
        g.drawText(voiceStat, voicesCardRect.getRight() - 164, voicesCardRect.getY() + 6, 150, 14,
                   juce::Justification::centredRight, true);

        g.setColour(theme.inkMuted);
        g.setFont(teMono(7.9f, false));
        g.drawText("quantize", 18, voicesCardRect.getY() + 51, 54, 19, juce::Justification::centredLeft);
        g.drawText("octave",   18, voicesCardRect.getY() + 73, 54, 19, juce::Justification::centredLeft);

        // Harmonizer active status top-right
        const uint16_t effHarm =
            (cachedHarmMode == static_cast<int>(fretmidi::MidiHarmonizer::Mode::Custom))
                ? cachedHarmIntervals
                : fretmidi::MidiHarmonizer::presetToIntervals(
                      static_cast<fretmidi::MidiHarmonizer::Mode>(cachedHarmMode));
        juce::String harmStat;
        if (effHarm == 0u) {
            harmStat = "off";
        } else {
            for (int i = 0; i < 10; ++i) {
                if ((effHarm & kHarmIntervalBits[i]) != 0u) {
                    if (harmStat.isNotEmpty()) harmStat += " ";
                    harmStat += kHarmIntervalLabels[i];
                }
            }
        }
        g.setColour(effHarm == 0u ? theme.inkMuted : theme.sage);
        g.setFont(teMono(7.7f, effHarm != 0u));
        g.drawText(harmStat, harmCardRect.getRight() - 154, harmCardRect.getY() + 6, 140, 14,
                   juce::Justification::centredRight, true);

        // Row 3B Headers & Row Labels: LEVELS (left 50%) | PLAY (right 50%)
        const int lvlY = levelsCardRect.getY();
        const int lvlRow0 = lvlY + 23;
        g.setColour(theme.ink);
        g.setFont(teMono(8.0f, true));
        g.drawText("LEVELS", levelsCardRect.getX() + 14, lvlY + 6, 90, 14, juce::Justification::centredLeft);
        g.drawText("PLAY",   playCardRect.getX() + 14,   lvlY + 6, 90, 14, juce::Justification::centredLeft);

        if (cachedSpeakerSafe) {
            g.setColour(theme.sage);
            g.setFont(teMono(7.7f, false));
            g.drawText("dry muted (safe)", levelsCardRect.getRight() - 144, lvlY + 6, 130, 14,
                       juce::Justification::centredRight, true);
        }

        juce::String playStat = cachedVocalMode
            ? "vocal mono"
            : (cachedMonoMode ? "mono" : (cachedBassSplit ? "split" : "poly 6"));
        if (cachedSwellOn) playStat += " | swell";
        if (cachedGlideOn) playStat += " | glide";
        g.setColour(theme.inkMuted);
        g.setFont(teMono(7.7f, false));
        g.drawText(playStat, playCardRect.getRight() - 174, lvlY + 6, 160, 14,
                   juce::Justification::centredRight, true);

        g.setColour(theme.inkMuted);
        g.setFont(teMono(7.9f, false));
        g.drawText("input",       18,  lvlRow0 + 0 * 21, 56, 18, juce::Justification::centredLeft);
        g.drawText("synth",       18,  lvlRow0 + 2 * 21, 56, 18, juce::Justification::centredLeft);
        g.drawText("harmony",     18,  lvlRow0 + 3 * 21, 56, 18, juce::Justification::centredLeft);
        g.drawText("mode",        358, lvlRow0 + 0 * 21, 56, 18, juce::Justification::centredLeft);
        g.drawText("sensitivity", 356, lvlRow0 + 3 * 21, 60, 18, juce::Justification::centredLeft);

        // Row 4: Symmetrical 2-Column EFFECTS Bank + Quiet [132 bpm] Tap-Tempo Pill
        g.setColour(theme.ink);
        const auto fxHdrFont = teMono(8.0f, true);
        g.setFont(fxHdrFont);
        g.drawText("EFFECTS", 14, fxRackRect.getY() + 6, 62, 14, juce::Justification::centredLeft);

        const juce::String bpmLbl = juce::String(cachedBpm) + " bpm";
        const bool bpmFlash = (bpmTapFlashTicks > 0);
        const bool bpmAlt   = (cachedBpm != 132);
        const auto bpmFont  = teSans(8.8f, bpmAlt || bpmFlash);
        const int bpmPillW  = std::max(46, juce::roundToInt(measureTextWidth(bpmFont, bpmLbl)) + 12);
        const int fxHdrW    = juce::roundToInt(measureTextWidth(fxHdrFont, "EFFECTS"));
        fxBpmPillRect = juce::Rectangle<int>(14 + fxHdrW + 7, fxRackRect.getY() + 5, bpmPillW, 15);
        g.setColour(bpmFlash ? theme.vermilionWash
                             : (bpmAlt ? theme.sageWash : (hoveringBpmPill ? theme.recessed : theme.panel)));
        g.fillRoundedRectangle(fxBpmPillRect.toFloat(), 2.5f);
        g.setColour(bpmFlash ? theme.vermilion
                             : (bpmAlt ? theme.sage : (hoveringBpmPill ? theme.ink : theme.grid)));
        g.drawRoundedRectangle(fxBpmPillRect.toFloat(), 2.5f, 1.0f);
        g.setColour(bpmFlash ? theme.vermilion
                             : (bpmAlt ? theme.sage : (hoveringBpmPill ? theme.ink : theme.inkMuted)));
        g.setFont(bpmFont);
        g.drawText(bpmLbl, fxBpmPillRect, juce::Justification::centred, false);

        g.setColour(theme.inkMuted);
        g.setFont(teMono(7.8f, false));
        g.drawText(juce::String(cachedActiveFxCount) + " active", getWidth() - 94, fxRackRect.getY() + 6, 80, 14,
                   juce::Justification::centredRight);

        const int pulseY = fxRackRect.getY() + 23 + 3 * 21;
        g.setColour(cachedSplicerOn ? theme.inkMuted : theme.inkMuted.withAlpha(0.55f));
        g.setFont(teMono(7.9f, false));
        g.drawText("pulse", 358, pulseY, 54, 18, juce::Justification::centredLeft);
    } else {
        drawSettingsBackdrop(g, settingsAreaRect);
    }

    // Crisp 1px outer architectural frame
    g.setColour(theme.hairline);
    g.drawRect(getLocalBounds(), 1);
}

void FretMIDIEditor::drawHeader(juce::Graphics& g) {
    g.setColour(theme.bay);
    g.fillRect(0, 0, getWidth(), 38);
    g.setColour(theme.grid);
    g.drawHorizontalLine(38, 0.0f, static_cast<float>(getWidth()));

    // Minimalist Persimmon Dot + "Felt" Wordmark
    g.setColour(theme.vermilion);
    g.fillEllipse(14.0f, 15.8f, 6.4f, 6.4f);

    g.setColour(theme.ink);
    g.setFont(teSans(16.2f, true).withExtraKerningFactor(-0.025f));
    g.drawText("Felt", 25, 4, 44, 30, juce::Justification::centredLeft);
}

void FretMIDIEditor::drawHorizontalGateMeter(juce::Graphics& g, juce::Rectangle<int> area) {
    const float db     = smoothMeterDb;
    const float gateDb = *apvts.getRawParameterValue("noiseGateDb");
    const bool clip    = (clipHoldTicks > 0) || (db > -2.5f);

    g.setColour(theme.inkMuted);
    g.setFont(teMono(7.7f, false));
    g.drawText("INPUT", area.getX() + 12, area.getY() + 6, 46, 13, juce::Justification::centredLeft);

    const juce::String lvlStr = (shownMeterDb < -68.0f) ? "--" : juce::String::formatted("%.0f dB", shownMeterDb);
    const juce::String gtStr  = juce::String::formatted("gate %.0f", gateDb);
    const juce::Font fGate = teMono(7.6f, true);
    const float wGate = measureTextWidth(fGate, gtStr);

    g.setColour(theme.vermilion);
    g.setFont(fGate);
    g.drawText(gtStr, area.getRight() - 14 - static_cast<int>(std::ceil(wGate)) - 2, area.getY() + 6,
               static_cast<int>(std::ceil(wGate)) + 2, 13, juce::Justification::centredRight);

    g.setColour(theme.inkMuted);
    g.setFont(teMono(7.6f, false));
    g.drawText(lvlStr, area.getX() + 58, area.getY() + 6,
               area.getWidth() - 78 - static_cast<int>(std::ceil(wGate)), 13, juce::Justification::centredRight);

    // Slim Precision Horizontal Meter + Draggable Persimmon Gate Tick
    auto bar = juce::Rectangle<float>(static_cast<float>(area.getX() + 12),
                                      static_cast<float>(area.getY() + 27),
                                      static_cast<float>(area.getWidth() - 26), 4.0f);
    sweetTubeRect = bar;

    g.setColour(theme.grid);
    g.fillRoundedRectangle(bar, 2.0f);

    const float lvlNorm  = std::clamp((db + 75.0f) / 75.0f, 0.0f, 1.0f);
    const float gateNorm = std::clamp((gateDb + 75.0f) / 75.0f, 0.0f, 1.0f);
    if (lvlNorm > 0.008f) {
        const juce::Colour fillCol = clip ? theme.vermilion
                                          : (lvlNorm >= gateNorm ? theme.sage : theme.inkMuted.withAlpha(0.55f));
        g.setColour(fillCol);
        g.fillRoundedRectangle(bar.getX(), bar.getY(), std::max(3.0f, bar.getWidth() * lvlNorm), bar.getHeight(), 2.0f);
    }

    const float gx = bar.getX() + gateNorm * bar.getWidth();
    const float tickW = (draggingGate || hoveringGate) ? 2.6f : 2.0f;
    g.setColour(theme.vermilion);
    g.fillRoundedRectangle(gx - tickW * 0.5f, bar.getCentreY() - 5.2f, tickW, 10.4f, 1.0f);

    // Bottom Input Source Row
    const int srcY = area.getY() + 44;
    const bool hasIn = (cachedActiveInputCh > 0);
    g.setColour(hasIn ? theme.sage : theme.hairline);
    g.fillEllipse(static_cast<float>(area.getX() + 13), static_cast<float>(srcY + 6), 4.8f, 4.8f);

    juce::String srcLabel;
    if (fretmidi::standalone::isAvailable()) {
        srcLabel = hasIn ? "audio input" : "no mic input";
        if (hasIn && cachedStandaloneBuf > 0) srcLabel += " (" + juce::String(cachedStandaloneBuf) + ")";
    } else {
        srcLabel = "daw bus (" + juce::String(std::max(1, cachedActiveInputCh)) + " ch)";
    }
    const int rightTrim = fretmidi::standalone::isAvailable() ? 60 : 14;
    g.setColour(hasIn ? theme.ink : theme.vermilion);
    g.setFont(teMono(7.8f, !hasIn));
    g.drawText(srcLabel, area.getX() + 23, srcY, area.getWidth() - 23 - rightTrim, 17,
               juce::Justification::centredLeft, true);
}

void FretMIDIEditor::drawHeroWaveformAndPitch(juce::Graphics& g, juce::Rectangle<int> area) {
    juce::Graphics::ScopedSaveState ssClip(g);
    g.reduceClipRegion(area);

    stageTuningPillRect = {};
    for (auto& r : stageStringRects) r = {};

    g.setColour(theme.inkMuted);
    g.setFont(teMono(7.7f, false));
    g.drawText(cachedVocalMode ? "VOCAL STAGE" : "STAGE",
               area.getX() + 14, area.getY() + 6, 80, 13, juce::Justification::centredLeft);

    if (!cachedVocalMode) {
        const int tIdx = std::clamp(cachedTuningIdx, 0, 9);
        const juce::String tLbl = kTuningPillLabels[tIdx];
        const auto pFont = teSans(8.8f, tIdx != 0);
        const int pillW = std::max(44, juce::roundToInt(measureTextWidth(pFont, tLbl)) + 12);
        const int stageW = juce::roundToInt(measureTextWidth(teMono(7.7f, false), "STAGE"));
        stageTuningPillRect = juce::Rectangle<int>(area.getX() + 14 + stageW + 6, area.getY() + 5, pillW, 15);
        const bool isAlt = (tIdx != 0);
        g.setColour(isAlt ? theme.sageWash : (hoveringTuningPill ? theme.recessed : theme.panel));
        g.fillRoundedRectangle(stageTuningPillRect.toFloat(), 2.5f);
        g.setColour(isAlt ? theme.sage : (hoveringTuningPill ? theme.ink : theme.grid));
        g.drawRoundedRectangle(stageTuningPillRect.toFloat(), 2.5f, 1.0f);
        g.setColour(isAlt ? theme.sage : (hoveringTuningPill ? theme.ink : theme.inkMuted));
        g.setFont(pFont);
        g.drawText(tLbl, stageTuningPillRect, juce::Justification::centred, false);
    }

    auto plotBox = juce::Rectangle<float>(static_cast<float>(area.getX() + 30),
                                          static_cast<float>(area.getY() + 25),
                                          static_cast<float>(area.getWidth() - 42),
                                          static_cast<float>(area.getHeight() - 34));
    g.setColour(theme.oledBg);
    g.fillRoundedRectangle(plotBox, 2.5f);
    g.setColour(theme.oledBorder);
    g.drawRoundedRectangle(plotBox, 2.5f, 1.0f);

    const float axisLeft = plotBox.getX() + 4.0f;
    const float nowX     = plotBox.getRight() - 8.0f;
    const float plotTop  = plotBox.getY() + 8.0f;
    const float plotBot  = plotBox.getBottom() - 8.0f;
    const float plotW    = nowX - axisLeft;

    const auto& openStr = cachedOpenMidi;
    const int intervals = cachedVocalMode ? 4 : 5;
    const float axisStep = std::max(8.0f, std::floor((plotBot - plotTop - 2.0f) / static_cast<float>(intervals)));
    const float spanTotal = axisStep * static_cast<float>(intervals);
    const float e4TopY  = std::round(plotBox.getCentreY() - spanTotal * 0.5f) + 0.5f;
    const float e2BotY  = e4TopY + spanTotal;
    const float strSpan = axisStep;
    const float vocSpan = axisStep;

    bool monotonic = true;
    for (int s = 0; s < 5; ++s) {
        if (openStr[static_cast<size_t>(s + 1)] <= openStr[static_cast<size_t>(s)]) { monotonic = false; break; }
    }

    auto midiToY = [&](float m) -> float {
        if (cachedVocalMode) {
            constexpr float vLo = 36.0f;
            constexpr float vHi = 84.0f;
            if (m <= vLo) return std::min(plotBox.getBottom() - 3.0f, e2BotY + (vLo - m) * (vocSpan / 12.0f));
            if (m >= vHi) {
                const float nHi = std::clamp((m - vHi) / 12.0f, 0.0f, 1.0f);
                return e4TopY - nHi * (e4TopY - (plotBox.getY() + 3.0f));
            }
            return e2BotY - ((m - vLo) / (vHi - vLo)) * (e2BotY - e4TopY);
        }
        if (!monotonic) {
            int minM = openStr[0], maxM = openStr[0];
            for (int s = 1; s < 6; ++s) {
                minM = std::min(minM, openStr[static_cast<size_t>(s)]);
                maxM = std::max(maxM, openStr[static_cast<size_t>(s)]);
            }
            const float spanM = static_cast<float>(std::max(12, maxM - minM));
            return std::clamp(e2BotY - ((m - static_cast<float>(minM)) / spanM) * spanTotal,
                              plotBox.getY() + 3.0f, plotBox.getBottom() - 3.0f);
        }
        const float lo = static_cast<float>(openStr[0]);
        const float hi = static_cast<float>(openStr[5]);
        if (m <= lo) return std::min(plotBox.getBottom() - 3.0f, e2BotY + (lo - m) * (strSpan / 5.0f));
        if (m >= hi) {
            const float nHi = std::clamp((m - hi) / 24.0f, 0.0f, 1.0f);
            return e4TopY - nHi * (e4TopY - (plotBox.getY() + 3.0f));
        }
        for (int s = 0; s < 5; ++s) {
            const float a = static_cast<float>(openStr[static_cast<size_t>(s)]);
            const float b = static_cast<float>(openStr[static_cast<size_t>(s + 1)]);
            if (m <= b) {
                const float frac = (b > a) ? ((m - a) / (b - a)) : 0.0f;
                return (e2BotY - static_cast<float>(s) * strSpan) - frac * strSpan;
            }
        }
        return e4TopY;
    };

    if (cachedVocalMode) {
        static constexpr const char* kVocLabels[5] = {"C2", "C3", "C4", "C5", "C6"};
        for (int o = 0; o < 5; ++o) {
            const float y = e2BotY - static_cast<float>(o) * vocSpan;
            g.setColour(theme.oledGrid);
            g.drawLine(axisLeft, y, nowX, y, 0.9f);
            g.setColour(theme.inkMuted);
            g.setFont(teMono(7.3f, false));
            g.drawText(kVocLabels[o], area.getX() + 6, juce::roundToInt(y - 6.0f),
                       21, 12, juce::Justification::centredRight);
        }
    } else {
        for (int s = 0; s < 6; ++s) {
            const float y = e2BotY - static_cast<float>(s) * strSpan;
            g.setColour(theme.oledGrid);
            g.drawLine(axisLeft, y, nowX, y, 0.9f);
            const auto sr = juce::Rectangle<int>(area.getX() + 4, juce::roundToInt(y - 6.0f), 24, 12);
            stageStringRects[static_cast<size_t>(s)] = sr;
            const bool hov = (hoveredStageString == s);
            const bool altNote = (openStr[static_cast<size_t>(s)] != kTuningOpenMidi[0][s]);
            if (hov) {
                g.setColour(theme.recessed);
                g.fillRoundedRectangle(sr.toFloat(), 2.0f);
                g.setColour(theme.hairline);
                g.drawRoundedRectangle(sr.toFloat(), 2.0f, 0.8f);
            }
            g.setColour(hov ? theme.ink : (altNote ? theme.sage : theme.inkMuted));
            g.setFont(teMono(7.3f, hov || altNote));
            g.drawText(midiToNoteName(openStr[static_cast<size_t>(s)]), sr.withTrimmedRight(1),
                       juce::Justification::centredRight);
        }
    }

    int activeVoices = 0;
    for (const auto& v : cachedVoices) if (v.active) ++activeVoices;

    bool anyRibbonDrawn = false;
    {
        juce::Graphics::ScopedSaveState ssPlot(g);
        g.reduceClipRegion(plotBox.reduced(1.0f).toNearestInt());

        if (ribbonCount >= 2) {
            const float dx = plotW / static_cast<float>(kRibbonFrames - 1);
            const int firstOffset = kRibbonFrames - ribbonCount;

            // 1. Deep Pine Harmony Pitch Trails
            for (int f = 1; f < ribbonCount; ++f) {
                const int idx0 = (ribbonHead - ribbonCount + f - 1 + kRibbonFrames * 2) % kRibbonFrames;
                const int idx1 = (ribbonHead - ribbonCount + f + kRibbonFrames * 2) % kRibbonFrames;
                const auto& r0 = ribbonRing[static_cast<size_t>(idx0)];
                const auto& r1 = ribbonRing[static_cast<size_t>(idx1)];
                if (r0.harmCount <= 0 || r1.harmCount <= 0) continue;

                const float x0 = axisLeft + static_cast<float>(firstOffset + f - 1) * dx;
                const float x1 = axisLeft + static_cast<float>(firstOffset + f) * dx;
                const float fade = std::clamp(static_cast<float>(f) / 36.0f, 0.0f, 1.0f);

                for (int h1 = 0; h1 < r1.harmCount; ++h1) {
                    const int hn = r1.harmNotes[static_cast<size_t>(h1)];
                    bool matched = false;
                    for (int h0 = 0; h0 < r0.harmCount; ++h0) {
                        if (r0.harmNotes[static_cast<size_t>(h0)] == hn) { matched = true; break; }
                    }
                    if (matched) {
                        const float hy = midiToY(static_cast<float>(hn));
                        g.setColour(theme.sage.withAlpha(0.55f * fade));
                        g.drawLine(x0, hy, x1, hy, 1.9f);
                        anyRibbonDrawn = true;
                    }
                }
            }

            // 2. Carbon Ink / Persimmon Polyphonic Lead Ribbons
            for (int vIdx = 0; vIdx < fretmidi::MidiStateMachine::MAX_VOICES; ++vIdx) {
                for (int f = 1; f < ribbonCount; ++f) {
                    const int idx0 = (ribbonHead - ribbonCount + f - 1 + kRibbonFrames * 2) % kRibbonFrames;
                    const int idx1 = (ribbonHead - ribbonCount + f + kRibbonFrames * 2) % kRibbonFrames;
                    const auto& s0 = ribbonRing[static_cast<size_t>(idx0)].voices[static_cast<size_t>(vIdx)];
                    const auto& s1 = ribbonRing[static_cast<size_t>(idx1)].voices[static_cast<size_t>(vIdx)];
                    if (!s0.active || !s1.active) continue;
                    if (std::abs(s1.contMidi - s0.contMidi) > 3.2f) continue;

                    const float x0 = axisLeft + static_cast<float>(firstOffset + f - 1) * dx;
                    const float x1 = axisLeft + static_cast<float>(firstOffset + f) * dx;
                    const float y0 = midiToY(s0.contMidi);
                    const float y1 = midiToY(s1.contMidi);
                    const float fade = std::clamp(static_cast<float>(f) / 30.0f, 0.0f, 1.0f);
                    const float bendAmt = std::clamp(std::abs(s1.bendSemis) / 1.2f, 0.0f, 1.0f);
                    const juce::Colour col = s1.latched
                        ? theme.sage
                        : ((std::abs(s1.bendSemis) > 0.14f)
                               ? theme.ink.interpolatedWith(theme.vermilion, bendAmt)
                               : theme.ink);

                    g.setColour(col.withAlpha(0.92f * fade));
                    g.drawLine(x0, y0, x1, y1, 2.0f);
                    anyRibbonDrawn = true;
                }
            }
        }

        if (!anyRibbonDrawn && activeVoices == 0) {
            const bool noMic = fretmidi::standalone::isAvailable() && (cachedActiveInputCh == 0);
            if (noMic) {
                g.setColour(theme.vermilion);
                g.setFont(teMono(8.5f, true));
                g.drawText("no mic input - click setup",
                           plotBox.toNearestInt(), juce::Justification::centred);
            }
        }

        for (int h = 0; h < cachedHarmCount; ++h) {
            const float hy = midiToY(static_cast<float>(cachedHarmNotes[static_cast<size_t>(h)]));
            g.setColour(theme.sage);
            g.fillEllipse(nowX - 2.4f, hy - 2.4f, 4.8f, 4.8f);
        }
        for (const auto& v : cachedVoices) {
            if (!v.active) continue;
            const int n = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
            const float vy = midiToY(static_cast<float>(n) + v.bendSemitones);
            const juce::Colour col = v.latched ? theme.sage : theme.vermilion;
            g.setColour(col);
            g.fillEllipse(nowX - 3.2f, vy - 3.2f, 6.4f, 6.4f);
            g.setColour(theme.oledBg);
            g.fillEllipse(nowX - 1.2f, vy - 1.2f, 2.4f, 2.4f);
        }
    }

    // Inline Live Chord / Vocal Note Badge next to STAGE heading
    const FretMIDIProcessor::VoiceUI* primaryVocalVoice = nullptr;
    for (const auto& v : cachedVoices) {
        if (v.active) { primaryVocalVoice = &v; break; }
    }
    const juce::String chordStr = detectChordLabel(cachedVoices);
    if (chordStr.isNotEmpty()) {
        const juce::Font cf = teMono(8.2f, true);
        const float cw = std::max(34.0f, measureTextWidth(cf, chordStr) + 12.0f);
        const float pillX = !stageTuningPillRect.isEmpty()
            ? static_cast<float>(stageTuningPillRect.getRight() + 6)
            : static_cast<float>(area.getX() + 56);
        auto pill = juce::Rectangle<float>(pillX,
                                           static_cast<float>(area.getY() + 4), cw, 16.0f);
        g.setColour(theme.ink);
        g.fillRoundedRectangle(pill, 3.0f);
        g.setColour(theme.panel);
        g.setFont(cf);
        g.drawText(chordStr, pill.toNearestInt(), juce::Justification::centred);
    } else if (cachedVocalMode && primaryVocalVoice != nullptr) {
        const int vn = (primaryVocalVoice->emittedMidiNote > 0) ? primaryVocalVoice->emittedMidiNote : primaryVocalVoice->midiNote;
        const int cts = static_cast<int>(std::lround(primaryVocalVoice->bendSemitones * 100.0f));
        const juce::String str = midiToNoteName(vn) + juce::String::formatted(" %+dct", cts);
        auto pill = juce::Rectangle<float>(static_cast<float>(area.getX() + 92),
                                           static_cast<float>(area.getY() + 4), 68.0f, 16.0f);
        g.setColour(std::abs(cts) <= 10 ? theme.sageWash : theme.vermilionWash);
        g.fillRoundedRectangle(pill, 3.0f);
        g.setColour(std::abs(cts) <= 10 ? theme.sage : theme.vermilion);
        g.drawRoundedRectangle(pill, 3.0f, 1.0f);
        g.setFont(teMono(7.8f, true));
        g.drawText(str, pill.toNearestInt(), juce::Justification::centred);
    }
}

void FretMIDIEditor::drawVoicesWaveformCanvas(juce::Graphics& g, juce::Rectangle<int> area) {
    juce::Graphics::ScopedSaveState ss(g);
    g.reduceClipRegion(area);

    g.setColour(theme.inkMuted);
    g.setFont(teMono(7.7f, false));
    g.drawText("WAVE", area.getX() + 12, area.getY() + 6, 42, 13, juce::Justification::centredLeft);

    juce::String stackLabel;
    for (int i = 0; i < 5; ++i) {
        if ((cachedSynthMask & (1u << static_cast<unsigned>(i))) != 0u) {
            if (stackLabel.isNotEmpty()) stackLabel += "+";
            stackLabel += kVoiceLabels[i];
        }
    }
    if (stackLabel.isEmpty()) stackLabel = "midi only";
    g.setColour(theme.inkMuted);
    g.setFont(teMono(7.5f, false));
    g.drawText(stackLabel, area.getX() + 56, area.getY() + 6, area.getWidth() - 70, 13,
               juce::Justification::centredRight, true);

    auto scopeBox = juce::Rectangle<float>(static_cast<float>(area.getX() + 12),
                                           static_cast<float>(area.getY() + 23),
                                           static_cast<float>(area.getWidth() - 26),
                                           static_cast<float>(area.getHeight() - 31));
    g.setColour(theme.oledBg);
    g.fillRoundedRectangle(scopeBox, 2.5f);
    g.setColour(theme.oledBorder);
    g.drawRoundedRectangle(scopeBox, 2.5f, 1.0f);

    const float midY = scopeBox.getCentreY();
    const float x0   = scopeBox.getX() + 4.0f;
    const float w    = scopeBox.getWidth() - 8.0f;
    const float ampH = (scopeBox.getHeight() - 6.0f) * 0.45f;

    float synthPeak = 0.0f;
    for (float s : synthScopeBuf) synthPeak = std::max(synthPeak, std::abs(s));

    if (synthPeak >= 0.0015f) {
        int trig = 0;
        for (int i = 1; i < 160; ++i) {
            if (synthScopeBuf[static_cast<size_t>(i - 1)] <= 0.0f &&
                synthScopeBuf[static_cast<size_t>(i)] > 0.0f) {
                trig = i;
                break;
            }
        }
        const int drawLen = std::min(280, FretMIDIProcessor::kScopeSize - trig);
        const float scale = std::min(1.0f / std::max(0.04f, synthPeak), 12.0f) * ampH * 0.94f;

        juce::Path mainWave;
        for (int i = 0; i < drawLen; ++i) {
            const float u   = static_cast<float>(i) / static_cast<float>(drawLen - 1);
            const float win = std::min(1.0f, std::min(u, 1.0f - u) * 12.0f);
            const float px  = x0 + u * w;
            const float py  = midY - std::clamp(synthScopeBuf[static_cast<size_t>(trig + i)] * scale * win,
                                                -ampH, ampH);
            if (i == 0) mainWave.startNewSubPath(px, py);
            else mainWave.lineTo(px, py);
        }
        g.setColour(theme.ink);
        g.strokePath(mainWave, juce::PathStrokeType(1.35f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    } else {
        g.setColour(theme.inkMuted.withAlpha(0.35f));
        g.drawLine(x0, midY, x0 + w, midY, 1.0f);
    }
}

void FretMIDIEditor::drawMiniPianoKeyboard(juce::Graphics& g, juce::Rectangle<int> area) {
    constexpr int kFirstMidi = 36;
    constexpr int kLastMidi  = 88;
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

    const float x0     = frame.getX();
    const float y0     = frame.getY();
    const float totalW = frame.getWidth();
    const float keyH   = frame.getHeight();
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
            const juce::Colour col = guitarLatch[static_cast<size_t>(m)] ? theme.sage : theme.ink;
            g.setColour(col.withAlpha(0.18f));
            g.fillRect(kr);
            const float pulseH = std::max(4.0f, keyH * (0.20f + 0.35f * vel));
            g.setColour(guitarLatch[static_cast<size_t>(m)] ? theme.sage : theme.vermilion);
            g.fillRect(kr.getX(), kr.getBottom() - pulseH, kr.getWidth(), pulseH);
        } else if (isHrm) {
            g.setColour(theme.sage.withAlpha(0.20f));
            g.fillRect(kr);
            g.setColour(theme.sage);
            g.fillRect(kr.getX(), kr.getBottom() - 4.0f, kr.getWidth(), 4.0f);
        }

        if (m == 36 || m == 48 || m == 60 || m == 72 || m == 84) {
            g.setColour(isGtr ? theme.vermilion : theme.inkMuted);
            g.setFont(teMono(6.8f, m == 60 || isGtr));
            g.drawText(midiToNoteName(m), kr.toNearestInt().withTrimmedTop(static_cast<int>(keyH) - 10),
                       juce::Justification::centred, false);
        }
        ++wIdx;
    }

    g.setColour(theme.keyDivider);
    for (int i = 1; i < kNumWhite; ++i) {
        const float vx = std::round(x0 + static_cast<float>(i) * wkW) + 0.5f;
        g.drawLine(vx, y0, vx, y0 + keyH, 0.85f);
    }

    const float bkW = wkW * 0.60f;
    const float bkH = keyH * 0.58f;
    wIdx = 0;
    for (int m = kFirstMidi; m <= kLastMidi; ++m) {
        if (!kIsBlack[m % 12]) { ++wIdx; continue; }
        const float boundaryX = x0 + static_cast<float>(wIdx) * wkW;
        juce::Rectangle<float> br(boundaryX - bkW * 0.5f, y0, bkW, bkH);

        const float vel = guitarVel[static_cast<size_t>(m)];
        const bool isGtr = (vel > 0.0f);
        const bool isHrm = !isGtr && harmActive[static_cast<size_t>(m)];

        if (isGtr) {
            g.setColour(guitarLatch[static_cast<size_t>(m)] ? theme.sage : theme.vermilion);
            g.fillRoundedRectangle(br, 1.5f);
        } else if (isHrm) {
            g.setColour(theme.sage);
            g.fillRoundedRectangle(br, 1.5f);
        } else {
            g.setColour(theme.keyBlack);
            g.fillRoundedRectangle(br, 1.5f);
        }
    }
}

void FretMIDIEditor::drawFretboard(juce::Graphics& g, juce::Rectangle<int> area) {
    fretLearnClickRect = {};

    g.setColour(theme.oledBg);
    g.fillRect(area);

    const int nutX     = area.getX() + 16;
    const int rightX   = area.getRight() - 16;
    const int numFrets = 20;
    const int boardTop = area.getY() + 8;
    const int boardBot = area.getBottom() - 15;
    const int boardH   = boardBot - boardTop;
    const float fretW  = static_cast<float>(rightX - nutX) / static_cast<float>(numFrets);

    for (int f = 0; f <= numFrets; ++f) {
        const float x = static_cast<float>(nutX) + static_cast<float>(f) * fretW;
        if (f == 0) {
            g.setColour(theme.ink);
            g.fillRect(x - 1.2f, static_cast<float>(boardTop), 2.4f, static_cast<float>(boardH));
        } else {
            g.setColour(theme.oledGrid);
            g.drawLine(x, static_cast<float>(boardTop), x, static_cast<float>(boardBot), 0.9f);
        }
    }

    static constexpr int kInlays[] = {3, 5, 7, 9, 12, 15, 17, 19};
    for (int f : kInlays) {
        const float cx = static_cast<float>(nutX) + (static_cast<float>(f) - 0.5f) * fretW;
        const float cy = static_cast<float>(boardTop) + static_cast<float>(boardH) * 0.5f;
        g.setColour(theme.hairline);
        if (f == 12) {
            g.fillEllipse(cx - 2.0f, cy - 11.0f, 4.0f, 4.0f);
            g.fillEllipse(cx - 2.0f, cy + 7.0f,  4.0f, 4.0f);
        } else {
            g.fillEllipse(cx - 2.0f, cy - 2.0f, 4.0f, 4.0f);
        }
        g.setColour(theme.inkMuted);
        g.setFont(teMono(7.2f, false));
        g.drawText(juce::String(f), static_cast<int>(cx - 9.0f), boardBot + 1, 18, 12, juce::Justification::centred);
    }

    const bool preferHex = (*apvts.getRawParameterValue("hexStringMpe") > 0.5f);
    auto placed = solveSixStringFingering(cachedVoices, cachedOpenMidi.data(), numFrets, preferHex);
    std::array<const PlacedFretNote*, 6> stringVoice{};
    for (const auto& pn : placed) stringVoice[static_cast<size_t>(pn.strIdx)] = &pn;

    float stringY[6];
    for (int s = 0; s < 6; ++s) {
        const int row = 5 - s;
        const float y = static_cast<float>(boardTop) + 5.5f +
                        static_cast<float>(row) * (static_cast<float>(boardH - 11) / 5.0f);
        stringY[s] = y;
        const auto* pn = stringVoice[static_cast<size_t>(s)];
        const bool lit = (pn != nullptr);
        const float thick = 0.75f + static_cast<float>(5 - s) * 0.17f;
        g.setColour(lit ? (pn->voice.latched ? theme.sage : theme.vermilion) : theme.ink.withAlpha(0.24f));
        g.drawLine(static_cast<float>(nutX), y, static_cast<float>(rightX), y, lit ? (thick + 0.35f) : thick);
    }

    for (const auto& pn : placed) {
        const auto& v = pn.voice;
        const float cx = (pn.fret == 0) ? (static_cast<float>(nutX) + 11.0f)
                                        : (static_cast<float>(nutX) + (static_cast<float>(pn.fret) - 0.5f) * fretW);
        const float cy = stringY[pn.strIdx];
        auto cap = juce::Rectangle<float>(cx - 11.5f, cy - 6.0f, 23.0f, 12.0f);
        g.setColour(v.latched ? theme.sage : theme.ink);
        g.fillRoundedRectangle(cap, 6.0f);
        g.setColour(v.latched ? theme.sage : theme.vermilion);
        g.drawRoundedRectangle(cap, 6.0f, 1.1f);
        g.setColour(theme.panel);
        g.setFont(teMono(7.1f, true));
        g.drawText(midiToNoteName(v.midiNote), cap.toNearestInt(), juce::Justification::centred);
    }
}

void FretMIDIEditor::drawProTuner(juce::Graphics& g, juce::Rectangle<int> area) {
    const bool det    = cachedTuner.detected;
    const float cents = cachedTuner.cents;
    const bool inTune = det && (std::abs(cents) <= 3.0f);
    const juce::Colour col = !det ? theme.inkMuted : (inTune ? theme.sage : theme.vermilion);

    juce::Graphics::ScopedSaveState ss(g);
    g.reduceClipRegion(area);

    g.setColour(theme.inkMuted);
    g.setFont(teMono(7.7f, true));
    g.drawText("STROBE TUNER  |  A4 = 440 HZ", area.getX() + 14, area.getY() + 6, 190, 13, juce::Justification::centredLeft);

    g.setColour(theme.vermilion);
    g.setFont(teMono(7.7f, true));
    g.drawText("MIDI MUTED", area.getRight() - 94, area.getY() + 6, 80, 13, juce::Justification::centredRight);

    const int cx = area.getCentreX();
    g.setColour(det ? (inTune ? theme.sage : theme.ink) : theme.inkMuted.withAlpha(0.45f));
    g.setFont(teSans(29.0f, true));
    g.drawText(det ? midiToNoteName(cachedTuner.midiNote) : "--",
               cx - 60, area.getY() + 19, 120, 34, juce::Justification::centred);

    if (det) {
        const juce::String info = juce::String::formatted("%.1f HZ  ", cachedTuner.freqHz)
                                + (inTune ? "IN TUNE" : juce::String::formatted("%+.1f CT", cents));
        g.setColour(col);
        g.setFont(teMono(8.2f, true));
        g.drawText(info, cx - 105, area.getY() + 53, 210, 13, juce::Justification::centred);
    } else {
        g.setColour(theme.inkMuted);
        g.setFont(teSans(10.5f, false));
        g.drawText(cachedVocalMode ? "sing a steady note..." : "pluck any open string...",
                   cx - 105, area.getY() + 53, 210, 14, juce::Justification::centred);
    }

    const float sx0 = static_cast<float>(area.getX() + 34);
    const float sx1 = static_cast<float>(area.getRight() - 34);
    const float sw  = sx1 - sx0;
    const float smid = 0.5f * (sx0 + sx1);
    const float sy  = static_cast<float>(area.getY() + 81);

    const float sweetHalf = (3.5f / 50.0f) * (sw * 0.5f);
    g.setColour(theme.sage.withAlpha(inTune ? 0.25f : 0.12f));
    g.fillRoundedRectangle(smid - sweetHalf, sy - 6.0f, sweetHalf * 2.0f, 12.0f, 3.0f);

    g.setColour(theme.hairline);
    g.drawLine(sx0, sy, sx1, sy, 1.0f);

    static constexpr int kTicks[7] = {-50, -25, -10, 0, 10, 25, 50};
    for (int tv : kTicks) {
        const float tx = smid + (static_cast<float>(tv) / 50.0f) * (sw * 0.5f);
        g.setColour(tv == 0 ? theme.sage : theme.inkMuted);
        g.drawLine(tx, sy - (tv == 0 ? 6.0f : 3.5f), tx, sy + (tv == 0 ? 6.0f : 3.5f), tv == 0 ? 1.4f : 0.9f);
        g.setFont(teMono(7.0f, tv == 0));
        const juce::String lbl = (tv == 0) ? "0" : ((tv > 0 ? "+" : "") + juce::String(tv));
        g.drawText(lbl, static_cast<int>(tx - 13.0f), static_cast<int>(sy + 7.0f), 26, 10, juce::Justification::centred);
    }

    if (det) {
        const float nx = smid + std::clamp(cents / 50.0f, -1.0f, 1.0f) * (sw * 0.5f);
        juce::Path needle;
        needle.startNewSubPath(nx, sy - 7.5f);
        needle.lineTo(nx + 4.2f, sy);
        needle.lineTo(nx, sy + 7.5f);
        needle.lineTo(nx - 4.2f, sy);
        needle.closeSubPath();
        g.setColour(col);
        g.fillPath(needle);
    }

    for (auto& r : tunerStringRects) r = {};
    const int rowY = area.getBottom() - 22;
    const int nItems = cachedVocalMode ? 5 : 6;
    static constexpr const char* kVocalOctNames[5] = {"C2", "C3", "C4", "C5", "C6"};
    int nearestIdx = -1;
    if (det) {
        if (cachedVocalMode) {
            nearestIdx = std::clamp((cachedTuner.midiNote - 36) / 12, 0, 4);
        } else {
            int bestD = 999;
            for (int s = 0; s < 6; ++s) {
                const int d = std::abs(cachedTuner.midiNote - cachedOpenMidi[static_cast<size_t>(s)]);
                if (d < bestD) { bestD = d; nearestIdx = s; }
            }
            if (bestD > 2) nearestIdx = -1;
        }
    }
    const int cellW = 44;
    const int gap = 5;
    const int rowX = cx - (nItems * cellW + (nItems - 1) * gap) / 2;
    for (int i = 0; i < nItems; ++i) {
        auto cr = juce::Rectangle<float>(static_cast<float>(rowX + i * (cellW + gap)), static_cast<float>(rowY),
                                         static_cast<float>(cellW), 16.0f);
        if (!cachedVocalMode && i < 6) tunerStringRects[static_cast<size_t>(i)] = cr.toNearestInt();
        const bool isT = (i == nearestIdx);
        const bool hov = (!cachedVocalMode && hoveredStageString == i);
        g.setColour(isT ? (inTune ? theme.sageWash : theme.vermilionWash) : (hov ? theme.recessed : theme.panel));
        g.fillRoundedRectangle(cr, 3.0f);
        g.setColour(isT ? (inTune ? theme.sage : theme.vermilion) : (hov ? theme.ink : theme.hairline));
        g.drawRoundedRectangle(cr, 3.0f, 1.0f);
        g.setColour(isT ? (inTune ? theme.sage : theme.vermilion) : (hov ? theme.ink : theme.inkMuted));
        g.setFont(teMono(7.8f, isT || hov));
        g.drawText(cachedVocalMode ? juce::String(kVocalOctNames[i])
                                   : midiToNoteName(cachedOpenMidi[static_cast<size_t>(i)]),
                   cr.toNearestInt(), juce::Justification::centred);
    }
}

void FretMIDIEditor::drawLearnGuitarWizard(juce::Graphics& g, juce::Rectangle<int> area) {
    const int curStr     = std::clamp(cachedLearn.currentString, 0, 5);
    const bool capturing = (cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::Capturing);
    const bool cooldown  = (cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::NextCooldown);

    juce::Graphics::ScopedSaveState ss(g);
    g.reduceClipRegion(area);

    g.setColour(theme.vermilion);
    g.setFont(teMono(8.0f, true));
    g.drawText("CALIBRATE PICKUP", area.getX() + 14, area.getY() + 6, 120, 14, juce::Justification::centredLeft);

    g.setColour(theme.inkMuted);
    g.setFont(teMono(7.5f, false));
    g.drawText("5S PROFILE  |  MIDI MUTED", area.getX() + 136, area.getY() + 6, 180, 14,
               juce::Justification::centredLeft);

    const int gap = 6;
    const int cardW = (area.getWidth() - 28 - 5 * gap) / 6;
    const int cardY = area.getY() + 26;
    const int cardH = 60;

    for (int s = 0; s < 6; ++s) {
        const bool done  = ((cachedLearn.capturedMask & (1 << s)) != 0);
        const bool isCur = (s == curStr) && !done;
        auto cr = juce::Rectangle<float>(static_cast<float>(area.getX() + 14 + s * (cardW + gap)),
                                         static_cast<float>(cardY),
                                         static_cast<float>(cardW), static_cast<float>(cardH));
        g.setColour(done ? theme.sageWash : (isCur ? theme.vermilionWash : theme.panel));
        g.fillRoundedRectangle(cr, 3.5f);
        g.setColour(done ? theme.sage : (isCur ? theme.vermilion : theme.hairline));
        g.drawRoundedRectangle(cr, 3.5f, isCur ? 1.25f : 1.0f);

        g.setColour(done ? theme.sage : (isCur ? theme.ink : theme.inkMuted));
        g.setFont(teSans(15.0f, true));
        g.drawText(midiToNoteName(cachedOpenMidi[static_cast<size_t>(s)]),
                   cr.toNearestInt().withHeight(30).translated(0, 6), juce::Justification::centred);

        auto bar = juce::Rectangle<float>(cr.getX() + 7.0f, cr.getBottom() - 13.0f, cr.getWidth() - 14.0f, 4.0f);
        if (done) {
            g.setColour(theme.sage);
            g.setFont(teMono(7.3f, true));
            g.drawText("DONE", cr.toNearestInt().withTrimmedTop(38), juce::Justification::centred);
        } else if (isCur) {
            g.setColour(theme.grid);
            g.fillRoundedRectangle(bar, 2.0f);
            if (capturing && cachedLearn.progress > 0.0f) {
                const float frac = std::clamp(cachedLearn.progress, 0.0f, 1.0f);
                g.setColour(theme.vermilion);
                g.fillRoundedRectangle(bar.withWidth(bar.getWidth() * frac), 2.0f);
            }
        } else {
            g.setColour(theme.inkMuted.withAlpha(0.6f));
            g.setFont(teMono(7.1f, false));
            g.drawText("WAIT", cr.toNearestInt().withTrimmedTop(38), juce::Justification::centred);
        }
    }

    const juce::String curStrNote = midiToNoteName(cachedOpenMidi[static_cast<size_t>(curStr)]);
    const juce::String prompt = cooldown
        ? "Let string quiet slightly, then pluck next string..."
        : (capturing
               ? ("Hold open " + curStrNote + " ringing cleanly...")
               : ("Step " + juce::String(curStr + 1) + " of 6: pluck open " + curStrNote + " once"));

    g.setColour(theme.ink);
    g.setFont(teMedium(10.5f));
    g.drawText(prompt, area.getX() + 14, area.getBottom() - 43, area.getWidth() - 28, 16,
               juce::Justification::centredLeft);

    const juce::String sub = cachedLearn.hasDetectedPitch
        ? ("hearing " + midiToNoteName(cachedLearn.detectedMidi))
        : "saved automatically across sessions";
    g.setColour(theme.inkMuted);
    g.setFont(teMono(7.4f, false));
    g.drawText(sub, area.getX() + 14, area.getBottom() - 24, area.getWidth() - 28, 13,
               juce::Justification::centredLeft);
}

void FretMIDIEditor::drawCalibrationBanner(juce::Graphics& g, juce::Rectangle<int> area) {
    const bool phaseA = (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor);
    const juce::Colour col = phaseA ? theme.sage : theme.vermilion;
    auto r = area.toFloat();
    g.setColour(theme.panel);
    g.fillRoundedRectangle(r, 3.5f);
    g.setColour(col);
    g.drawRoundedRectangle(r, 3.5f, 1.0f);

    g.setFont(teMono(7.6f, true));
    g.drawText(phaseA ? "LEVELS 1/2: HANDS OFF STRINGS"
                      : "LEVELS 2/2: PLAY A FIRM CHORD & SOFT NOTE",
               area.getX() + 8, area.getY() + 3, area.getWidth() - 68, 12, juce::Justification::centredLeft);
    g.setColour(theme.ink);
    g.drawText(juce::String::formatted("%.1f dB", cachedCal.liveRawDb),
               area.getRight() - 58, area.getY() + 3, 50, 12, juce::Justification::centredRight);

    auto bar = juce::Rectangle<float>(r.getX() + 8.0f, r.getBottom() - 9.0f, r.getWidth() - 16.0f, 4.0f);
    g.setColour(theme.grid);
    g.fillRoundedRectangle(bar, 2.0f);
    const float prog = std::clamp(cachedCal.totalProgress, 0.0f, 1.0f);
    if (prog > 0.0f) {
        g.setColour(col);
        g.fillRoundedRectangle(bar.withWidth(bar.getWidth() * prog), 2.0f);
    }
}

void FretMIDIEditor::drawSettingsBackdrop(juce::Graphics& g, juce::Rectangle<int> area) {
    const int y0 = area.getY();
    const int y1 = area.getBottom();

    g.setColour(theme.grid);
    g.drawVerticalLine(231, static_cast<float>(lowerTopY), static_cast<float>(getHeight()));
    g.drawVerticalLine(457, static_cast<float>(lowerTopY), static_cast<float>(getHeight()));

    auto drawHeading = [&](int x, int y, int w, const char* txt) {
        g.setColour(theme.inkMuted);
        g.setFont(teMono(7.6f, true));
        g.drawText(txt, x, y, w, 12, juce::Justification::centredLeft);
    };

    // Col 1 (x = 14..222, w = 208)
    drawHeading(14, y0,       120, "INPUT PROFILE");
    drawHeading(14, y0 + 39,  120, "SENSITIVITY");
    const int sensPct = static_cast<int>(std::lround(*apvts.getRawParameterValue("sensitivity") * 100.0f));
    g.setColour(theme.ink);
    g.setFont(teMono(7.8f, true));
    g.drawText(juce::String(sensPct) + "%", 174, y0 + 39, 48, 12, juce::Justification::centredRight);

    drawHeading(14, y0 + 76,  140, "ACOUSTIC SAFETY");
    drawHeading(14, y0 + 115, 140, "ENGINE LATENCY");
    drawHeading(14, y0 + 154, 140, "OCTAVE TRANSPOSE");
    drawHeading(14, y0 + 193, 140, "VELOCITY CURVE");

    // Col 2 (x = 240..448, two 101px columns at 240 and 347)
    drawHeading(240, y0,       100, "PLAY MODE");
    drawHeading(347, y0,       100, "TUNING");
    drawHeading(240, y0 + 45,  100, "NECK SPLIT");
    drawHeading(347, y0 + 45,  100, "BEND STYLE");
    drawHeading(240, y0 + 90,  100, "BEND RANGE");
    drawHeading(347, y0 + 90,  100, "STABILITY");
    drawHeading(240, y0 + 135, 100, "SCALE LOCK");
    drawHeading(347, y0 + 135, 100, "SCALE KEY");
    drawHeading(240, y0 + 180, 100, "MPE PRESSURE");
    drawHeading(347, y0 + 180, 100, "SUB-BASS");

    // Col 3 (x = 466..666, w = 200)
    if (fretmidi::standalone::isAvailable()) {
        drawHeading(466, y0, 58, "MIDI CH");
        drawHeading(530, y0, 62, "IN CH");
        drawHeading(598, y0, 66, "DEVICE");
    } else {
        drawHeading(466, y0, 96, "MIDI CHANNEL");
        drawHeading(569, y0, 96, "INPUT CH");
    }
    drawHeading(466, y0 + 46,  180, "MPE & EXPRESSION");
    drawHeading(466, y0 + 118, 180, "HEX STRING MATRIX");

    const bool mpeLive = proc.isVirtualMidiActive();
    const juce::String status = (mpeLive ? "coremidi mpe out" : "vst3 midi")
                              + juce::String::formatted("  |  %.0f%% cpu", cachedCpu);
    g.setColour(theme.inkMuted);
    g.setFont(teMono(7.5f, false));
    g.drawText(status, 466, y1 - 12, 200, 12, juce::Justification::centredLeft);
}

void FretMIDIEditor::randomizeSoundscape() {
    auto& rng = juce::Random::getSystemRandom();
    auto rr = [&rng](float lo, float hi) -> float {
        const float v = lo + rng.nextFloat() * (hi - lo);
        return std::round(v * 100.0f) * 0.01f;
    };
    auto setPlain = [this](const char* id, float plainVal) {
        if (auto* p = apvts.getParameter(id)) {
            p->setValueNotifyingHost(p->convertTo0to1(plainVal));
        }
    };

    // 1. Stack 1 to 3 distinct studio voices (guaranteed different timbre from previous click)
    std::array<int, 5> order{{0, 1, 2, 3, 4}};
    for (int i = 4; i > 0; --i) {
        const int j = rng.nextInt(i + 1);
        std::swap(order[static_cast<size_t>(i)], order[static_cast<size_t>(j)]);
    }
    const float rCnt = rng.nextFloat();
    const int layerCount = (rCnt < 0.34f) ? 1 : ((rCnt < 0.84f) ? 2 : 3);
    uint32_t nextMask = 0u;
    for (int k = 0; k < layerCount; ++k) {
        nextMask |= (1u << static_cast<unsigned>(order[static_cast<size_t>(k)]));
    }
    if (nextMask == cachedSynthMask) {
        if (layerCount == 1) {
            nextMask = (1u << static_cast<unsigned>(order[1]));
        } else {
            nextMask = (nextMask ^ (1u << static_cast<unsigned>(order[static_cast<size_t>(layerCount)])))
                     | (1u << static_cast<unsigned>(order[0]));
        }
    }
    for (int i = 0; i < 5; ++i) {
        const bool on = (nextMask & (1u << static_cast<unsigned>(i))) != 0u;
        setPlain(kSynthParamIds[i], on ? 1.0f : 0.0f);
    }

    // 2. Musical pitch quantize (mostly off or soft magnetic pull, occasional lock)
    const float qr = rng.nextFloat();
    const int nextQuant = (qr < 0.46f) ? 0 : ((qr < 0.86f) ? 1 : 2);
    setPlain("pitchQuantize", static_cast<float>(nextQuant));

    // 3. Balanced, playable effects + rhythmic stereo splicer
    float warp    = (rng.nextFloat() < 0.78f) ? rr(0.18f, 0.82f) : 0.0f;
    float filter  = (rng.nextFloat() < 0.82f) ? rr(0.36f, 0.90f) : 1.0f;
    float shimmer = (rng.nextFloat() < 0.68f) ? rr(0.12f, 0.74f) : 0.0f;
    float drive   = (rng.nextFloat() < 0.72f) ? rr(0.12f, 0.66f) : 0.0f;
    float delay   = (rng.nextFloat() < 0.70f) ? rr(0.14f, 0.60f) : 0.0f;
    float reverb  = (rng.nextFloat() < 0.86f) ? rr(0.22f, 0.82f) : 0.0f;
    float splicer = (rng.nextFloat() < 0.42f) ? rr(0.62f, 0.94f) : 0.0f;
    const int spMode = rng.nextInt(5);
    float swell   = (splicer <= 0.0f && rng.nextFloat() < 0.36f) ? rr(0.24f, 0.68f) : 0.0f;
    float glide   = (rng.nextFloat() < 0.28f) ? rr(0.20f, 0.58f) : 0.0f;

    const int activeFx = (warp > 0.0f ? 1 : 0) + (filter < 0.99f ? 1 : 0)
                       + (shimmer > 0.0f ? 1 : 0) + (drive > 0.0f ? 1 : 0)
                       + (delay > 0.0f ? 1 : 0) + (reverb > 0.0f ? 1 : 0)
                       + (splicer > 0.0f ? 1 : 0);
    if (activeFx < 2) {
        warp   = rr(0.32f, 0.64f);
        reverb = rr(0.38f, 0.68f);
    }

    setPlain("synthMix",          rr(0.90f, 1.00f));
    setPlain("synthWarp",         warp);
    setPlain("synthWarpRate",     rr(0.20f, 0.78f));
    setPlain("synthTone",         filter);
    setPlain("synthRes",          rr(0.10f, 0.44f));
    setPlain("synthShimmer",      shimmer);
    setPlain("synthShimmerColor", rr(0.25f, 0.85f));
    setPlain("synthDrive",        drive);
    setPlain("synthDriveBias",    rr(0.20f, 0.72f));
    setPlain("synthDelay",        delay);
    setPlain("synthDelayTime",    rr(0.20f, 0.82f));
    setPlain("synthSpace",        reverb);
    setPlain("synthReverbTone",   rr(0.30f, 0.80f));
    setPlain("synthSplicer",      splicer);
    setPlain("synthSplicerMode",  static_cast<float>(spMode));
    setPlain("synthSwell",        swell);
    setPlain("synthGlide",        glide);

    // 4. Consonant in-key harmonizer voicing (preserves current key so live playing stays in tune)
    struct HarmChoice { int mode; uint16_t mask; };
    static constexpr HarmChoice kVocalPool[6] = {
        {0, 0u}, {9, 0u}, {10, 0u}, {3, 0u}, {7, 0u}, {5, 0u}
    };
    static constexpr HarmChoice kGuitarPool[11] = {
        {0, 0u}, {0, 0u}, {1, 0u}, {2, 0u}, {3, 0u}, {4, 0u}, {5, 0u}, {6, 0u}, {7, 0u},
        {8, fretmidi::MidiHarmonizer::IntervalSubOct},
        {8, static_cast<uint16_t>(fretmidi::MidiHarmonizer::IntervalSubOct | fretmidi::MidiHarmonizer::IntervalOctUp)}
    };
    const HarmChoice hc = cachedVocalMode
        ? kVocalPool[static_cast<size_t>(rng.nextInt(6))]
        : kGuitarPool[static_cast<size_t>(rng.nextInt(11))];
    const uint16_t effMask = (hc.mode == 8)
        ? hc.mask
        : fretmidi::MidiHarmonizer::presetToIntervals(static_cast<fretmidi::MidiHarmonizer::Mode>(hc.mode));

    setPlain("harmMode",      static_cast<float>(hc.mode));
    setPlain("harmIntervals", static_cast<float>(effMask));
    setPlain("harmSnap",      1.0f);
    setPlain("harmMix",       rr(0.52f, 0.84f));

    cachedSynthMask     = nextMask;
    cachedQuantizeIdx   = nextQuant;
    cachedHarmMode      = hc.mode;
    cachedHarmIntervals = effMask;
    cachedHarmSnap      = true;
    presetBaselineMask  = nextMask;
    presetBaselineHarm  = hc.mode;
    isRandomPatch       = true;
    activeUserPresetIdx = -1;
    proc.clearActiveUserPresetIndex();
    presetDirty         = false;
    presetBar.setActiveUserIndex(-1);
    presetBar.setDirty(false);
    presetBar.setOverrideLabel("Random");

    updateVoiceAndHarmStyles();
    updateEffectsStyles();
    repaint();
}

// ============================================================================
// Layout -- Compact Pocket Monolith (680 x 404 Base)
// ============================================================================
void FretMIDIEditor::resized() {
    // Band 1: Header (y = 0..38)
    inputGuitarButton.setBounds(68, 8, 46, 22);
    inputVocalButton.setBounds(114, 8, 44, 22);
    presetBar.setBounds(215, 8, 204, 22);
    randomButton.setBounds(423, 8, 42, 22);
    settingsButton.setBounds(590, 8, 48, 22);
    themeButton.setBounds(644, 8, 22, 22);

    // Band 2: Split Stage | Wave + Input (y = 38..176)
    stageGlassRect   = juce::Rectangle<int>(0, 38, kEditorWidth, 138);
    heroCanvasRect   = juce::Rectangle<int>(0, 38, 456, 138);
    voicesCanvasRect = juce::Rectangle<int>(456, 38, 224, 65);
    sweetMeterRect   = juce::Rectangle<int>(456, 103, 224, 73);

    int stageRx = heroCanvasRect.getRight() - 12;
    recButton.setBounds(stageRx - 42, 42, 42, 18);
    stageRx -= 46;
    if (saveMidiButton.isVisible()) {
        saveMidiButton.setBounds(stageRx - 38, 42, 38, 18);
        stageRx -= 42;
    }
    detectedKeyButton.setBounds(stageRx - 78, 42, 78, 18);

    learnSkipButton.setBounds(heroCanvasRect.getRight() - 96, 42, 40, 18);
    learnResetButton.setBounds(heroCanvasRect.getRight() - 52, 42, 40, 18);
    audioSetupButton.setBounds(kEditorWidth - 58, sweetMeterRect.getY() + 44, 44, 17);

    int cursorY = stageGlassRect.getBottom();
    if (showPiano) {
        pianoRect = juce::Rectangle<int>(0, cursorY, kEditorWidth, 34);
        cursorY = pianoRect.getBottom();
    } else {
        pianoRect = {};
    }

    // Utility & Status Strip (height = 24)
    utilityStripRect = juce::Rectangle<int>(0, cursorY, kEditorWidth, 24);
    const int utilY = cursorY + 3;
    fretToggleButton.setBounds(370,       utilY, 34, 18);
    keysToggleButton.setBounds(406,       utilY, 34, 18);
    learnLinkButton.setBounds(442,        utilY, 32, 18);
    tunerButton.setBounds(476,            utilY, 40, 18);
    holdButton.setBounds(518,             utilY, 48, 18);
    frontSpeakerSafeButton.setBounds(569, utilY, 44, 18);
    frontSilenceButton.setBounds(616,     utilY, 50, 18);

    cursorY = utilityStripRect.getBottom();
    if (showFretboard) {
        fretboardRect = juce::Rectangle<int>(0, cursorY, kEditorWidth, 96);
        cursorY = fretboardRect.getBottom();
    } else {
        fretboardRect = {};
    }

    lowerDividerY = cursorY;
    lowerTopY     = cursorY;

    if (!showSettings) {
        // Row 3A: Symmetrical 50% / 50% VOICES (0..340) | HARMONIZER (340..680), height = 98
        voicesCardRect = juce::Rectangle<int>(0,   lowerTopY, 340, 98);
        harmCardRect   = juce::Rectangle<int>(340, lowerTopY, 340, 98);

        for (int i = 0; i < 5; ++i) {
            voiceToggles[static_cast<size_t>(i)].setBounds(14 + i * 63, lowerTopY + 25, 60, 21);
        }
        quantCells[0].setBounds(76,       lowerTopY + 51, 83, 19);
        quantCells[1].setBounds(76 + 83,  lowerTopY + 51, 84, 19);
        quantCells[2].setBounds(76 + 167, lowerTopY + 51, 83, 19);

        for (int o = 0; o < 5; ++o) {
            frontOctaveCells[static_cast<size_t>(o)].setBounds(76 + o * 50, lowerTopY + 73, 50, 19);
        }

        const int hx = harmCardRect.getX() + 14; // 354..666 (width = 312)
        harmModeBox.setBounds(hx,        lowerTopY + 25, 104, 21);
        harmKeyBox.setBounds(hx + 108,   lowerTopY + 25, 48,  21);
        harmScaleBox.setBounds(hx + 160, lowerTopY + 25, 94,  21);
        harmSnapButton.setBounds(hx + 258, lowerTopY + 25, 54, 21);

        static constexpr int kColOffsets[5] = {0, 62, 125, 187, 250};
        static constexpr int kColWidths[5]  = {62, 63, 62, 63, 62};
        for (int i = 0; i < 10; ++i) {
            const int col = i % 5;
            const int row = i / 5;
            harmIntervalCells[static_cast<size_t>(i)].setBounds(hx + kColOffsets[col],
                                                                lowerTopY + 52 + row * 20,
                                                                kColWidths[col], 20);
        }

        // Row 3B: Symmetrical 50% / 50% LEVELS (0..340) | PLAY (340..680), height = 110
        const int lvlTop = voicesCardRect.getBottom();
        levelsCardRect = juce::Rectangle<int>(0,   lvlTop, 340, 110);
        playCardRect   = juce::Rectangle<int>(340, lvlTop, 340, 110);

        const int lvlRow0 = lvlTop + 23;
        const int rowStep = 21;
        inputDial.setBounds(76,       lvlRow0 + 0 * rowStep, 250, 18);
        dryToggleButton.setBounds(14, lvlRow0 + 1 * rowStep, 58,  18);
        dryDial.setBounds(76,         lvlRow0 + 1 * rowStep, 250, 18);
        mixDial.setBounds(76,         lvlRow0 + 2 * rowStep, 250, 18);
        harmDial.setBounds(76,        lvlRow0 + 3 * rowStep, 250, 18);

        playModeCells[0].setBounds(416,       lvlRow0 + 0 * rowStep, 83,  18);
        playModeCells[1].setBounds(416 + 83,  lvlRow0 + 0 * rowStep, 84,  18);
        playModeCells[2].setBounds(416 + 167, lvlRow0 + 0 * rowStep, 83,  18);
        swellToggleButton.setBounds(354,      lvlRow0 + 1 * rowStep, 58,  18);
        swellSlider.setBounds(416,            lvlRow0 + 1 * rowStep, 250, 18);
        glideToggleButton.setBounds(354,      lvlRow0 + 2 * rowStep, 58,  18);
        glideSlider.setBounds(416,            lvlRow0 + 2 * rowStep, 250, 18);
        frontSensSlider.setBounds(416,        lvlRow0 + 3 * rowStep, 250, 18);

        // Row 4: Symmetrical 50% / 50% EFFECTS Bank (height = 110, identical slider geometry!)
        const int rackY = levelsCardRect.getBottom();
        fxRackRect = juce::Rectangle<int>(0, rackY, kEditorWidth, 110);

        const int row0Y = rackY + 23;
        StudioRibbonFader* leftSliders[4]  = {&warpSlider, &filterSlider, &shimmerSlider, &driveSlider};
        StudioRibbonFader* rightSliders[3] = {&delaySlider, &reverbSlider, &splicerSlider};

        for (int r = 0; r < 4; ++r) {
            const int ry = row0Y + r * rowStep;
            fxToggleButtons[static_cast<size_t>(r)].setBounds(14, ry, 58, 18);
            leftSliders[r]->setBounds(76, ry, 250, 18);
        }
        for (int r = 0; r < 3; ++r) {
            const int ry = row0Y + r * rowStep;
            fxToggleButtons[static_cast<size_t>(4 + r)].setBounds(354, ry, 58, 18);
            rightSliders[r]->setBounds(416, ry, 250, 18);
        }
        const int pulseY = row0Y + 3 * rowStep;
        for (int m = 0; m < 5; ++m) {
            splicerPulseCells[static_cast<size_t>(m)].setBounds(416 + m * 50, pulseY, 50, 18);
        }
    } else {
        settingsAreaRect = juce::Rectangle<int>(14, lowerTopY + 8, kEditorWidth - 28, 228);
        const int y0 = settingsAreaRect.getY();

        auto placeJoinedSeg = [](auto& arr, int count, int x, int y, int totalW, int h) {
            int curX = x;
            for (int i = 0; i < count; ++i) {
                const int nextX = x + ((i + 1) * totalW) / count;
                arr[static_cast<size_t>(i)].setBounds(curX, y, nextX - curX, h);
                curX = nextX;
            }
        };

        // Col 1 (x = 14..222, w = 208)
        placeJoinedSeg(profileCells, 3, 14, y0 + 14, 208, 20);
        sensitivitySlider.setBounds(14, y0 + 53, 208, 18);
        speakerSafeButton.setBounds(14, y0 + 90, 136, 20);
        panicButton.setBounds(154, y0 + 90, 68, 20);
        liveModeButton.setBounds(14, y0 + 129, 46, 20);
        studioModeButton.setBounds(63, y0 + 129, 48, 20);
        autoLevelsButton.setBounds(114, y0 + 129, 54, 20);
        settingsLearnButton.setBounds(171, y0 + 129, 51, 20);
        placeJoinedSeg(octaveCells, 5, 14, y0 + 168, 208, 20);
        placeJoinedSeg(velocityCells, 4, 14, y0 + 207, 208, 20);

        // Col 2 (x = 240..448, two 101px columns at 240 and 347)
        modeBox.setBounds(240, y0 + 14, 101, 20);
        tuningBox.setBounds(347, y0 + 14, 101, 20);
        splitZoneBox.setBounds(240, y0 + 59, 101, 20);
        bendModeBox.setBounds(347, y0 + 59, 101, 20);
        bendRangeBox.setBounds(240, y0 + 104, 101, 20);
        deadzoneBox.setBounds(347, y0 + 104, 101, 20);
        scaleTypeBox.setBounds(240, y0 + 149, 101, 20);
        scaleRootBox.setBounds(347, y0 + 149, 101, 20);
        pressureModeBox.setBounds(240, y0 + 194, 101, 20);
        bassOctButton.setBounds(347, y0 + 194, 101, 20);

        // Col 3 (x = 466..666, w = 200)
        if (fretmidi::standalone::isAvailable()) {
            midiChannelBox.setBounds(466, y0 + 14, 60, 20);
            inputChannelBox.setBounds(530, y0 + 14, 64, 20);
            setupAudioDeviceButton.setBounds(598, y0 + 14, 68, 20);
        } else {
            midiChannelBox.setBounds(466, y0 + 14, 97, 20);
            inputChannelBox.setBounds(569, y0 + 14, 97, 20);
        }
        timbreButton.setBounds(466, y0 + 61, 98, 18);
        hexMpeButton.setBounds(568, y0 + 61, 98, 18);
        virtualMpeButton.setBounds(466, y0 + 84, 98, 18);
        bassPadSplitButton.setBounds(568, y0 + 83, 98, 20);

        for (int s = 0; s < 6; ++s) {
            const int col = s % 3;
            const int row = s / 3;
            stringModeCells[static_cast<size_t>(s)].setBounds(466 + col * 68, y0 + 133 + row * 24, 64, 20);
        }
    }
}

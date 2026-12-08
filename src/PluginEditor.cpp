#include "PluginEditor.h"
#include "StandaloneBridge.h"
#include "BinaryData.h"
#include <algorithm>
#include <cmath>

namespace {
using P = fretmidi::ParamId;
constexpr P paramAt(P base, size_t off) noexcept { return static_cast<P>(static_cast<size_t>(base) + off); }
juce::Colour pickCol(bool c, juce::Colour f, juce::Colour t) noexcept { const juce::Colour a[2] = {f, t}; return a[static_cast<size_t>(c)]; }
int voiceMidi(const FretMIDIProcessor::VoiceUI& v) noexcept { const int m[2] = {v.midiNote, v.emittedMidiNote}; return m[static_cast<size_t>(v.emittedMidiNote > 0)]; }

const StyledBtn& asStyled(const juce::Button& btn) {
    static const StyledBtn kDef;
    const auto* sb = dynamic_cast<const StyledBtn*>(&btn);
    const StyledBtn* ptrs[2] = {&kDef, sb};
    return *ptrs[static_cast<size_t>(sb != nullptr)];
}

const juce::Typeface::Ptr& sgTf(int weight) {
    static const juce::Typeface::Ptr tfs[3] = {
        juce::Typeface::createSystemTypefaceFor(BinaryData::SpaceGroteskRegular_ttf, BinaryData::SpaceGroteskRegular_ttfSize),
        juce::Typeface::createSystemTypefaceFor(BinaryData::SpaceGroteskMedium_ttf, BinaryData::SpaceGroteskMedium_ttfSize),
        juce::Typeface::createSystemTypefaceFor(BinaryData::SpaceGroteskSemiBold_ttf, BinaryData::SpaceGroteskSemiBold_ttfSize)};
    return tfs[weight];
}
juce::Font makeSG(int w, float pt) { return juce::Font(juce::FontOptions(sgTf(w)).withHeight(pt).withFeatureEnabled(juce::FontFeatureTag("tnum"))); }
juce::Font teSans(float pt, bool bold = false) { return makeSG(static_cast<int>(bold) * 2, pt); }
juce::Font teMedium(float pt) { return makeSG(1, pt); }
juce::Font teMono(float pt, bool bold = false) { return makeSG(static_cast<int>(bold), pt + 1.35f); }

float textW(const juce::Font& f, const juce::String& s) {
    juce::GlyphArrangement ga; ga.addLineOfText(f, s, 0.0f, 0.0f);
    return ga.getBoundingBox(0, -1, true).getWidth();
}
juce::String midiName(int m) {
    if (static_cast<unsigned>(m) > 127u) return "--";
    char buf[8]{}; fretmidi::formatMidiNote(m, buf); return juce::String(buf);
}
void drawPill(juce::Graphics& g, juce::Rectangle<float> r, const juce::String& txt, const juce::Font& f, const PillStyle& st, float rad = 3.0f) {
    g.setColour(st.bg); g.fillRoundedRectangle(r, rad);
    g.setColour(st.border); g.drawRoundedRectangle(r, rad, 1.0f);
    g.setColour(st.fg); g.setFont(f); g.drawText(txt, r.toNearestInt(), juce::Justification::centred, false);
}
void drawProgBar(juce::Graphics& g, juce::Rectangle<float> bar, float frac, juce::Colour bg, juce::Colour fg) {
    g.setColour(bg); g.fillRoundedRectangle(bar, 2.0f);
    if (frac > 0.0f) { g.setColour(fg); g.fillRoundedRectangle(bar.withWidth(bar.getWidth() * std::clamp(frac, 0.0f, 1.0f)), 2.0f); }
}

constexpr int kEditorWidth = 680, kBaseHeight = 518;
constexpr int kNumPresets = static_cast<int>(fretmidi::kSoundscapes.size()), kNumTunings = static_cast<int>(fretmidi::kTunings.size());
constexpr const char* kPresetTitles[8]  = {"Tape Deck", "Still Water", "Warm Organ", "Velvet Ninth", "Brass Horizon", "Open Air", "Vocal Choir", "Vocal Bloom"};
constexpr const char* kTuningPills[10]  = {"standard", "drop d", "eb std", "d std", "drop c", "dadgad", "open d", "open g", "facgce", "custom"};
constexpr const char* kVoiceLabels[5]   = {"tape", "bowed", "organ", "brass", "glass"};
constexpr const char* kQuantLabels[3]   = {"off", "soft", "lock"};
constexpr const char* kPlayLabels[3]    = {"poly 6", "split", "mono"};
constexpr const char* kFxLabels[7]      = {"warp", "filter", "shimmer", "drive", "delay", "reverb", "splicer"};
constexpr P kFxParams[7]                = {P::SynthWarp, P::SynthTone, P::SynthShimmer, P::SynthDrive, P::SynthDelay, P::SynthSpace, P::SynthSplicer};
constexpr const char* kPulseLabels[5]   = {"trance", "techno", "slicer", "phaser", "arp"};
constexpr const char* kOctLabels[5]     = {"-2", "-1", "0", "+1", "+2"};
constexpr const char* kVelLabels[4]     = {"Nat", "Expr", "Punch", "Fixed"};
constexpr const char* kProfLabels[3]    = {"Electric", "Drive", "Acoustic"};
constexpr const char* kVocOcts[5]       = {"C2", "C3", "C4", "C5", "C6"};
constexpr const char* kHarmIvLabels[10] = {"-12", "-7", "-6", "-5", "-3", "+3", "+5", "+7", "+12", "+14"};
constexpr uint16_t kHarmIvBits[10] = {
    fretmidi::MidiHarmonizer::IntervalSubOct, fretmidi::MidiHarmonizer::IntervalSub5th, fretmidi::MidiHarmonizer::IntervalSub6th,
    fretmidi::MidiHarmonizer::IntervalSub4th, fretmidi::MidiHarmonizer::IntervalSub3rd, fretmidi::MidiHarmonizer::IntervalThird,
    fretmidi::MidiHarmonizer::IntervalFourth, fretmidi::MidiHarmonizer::IntervalFifth,  fretmidi::MidiHarmonizer::IntervalOctUp,
    fretmidi::MidiHarmonizer::IntervalNinth};

juce::StringArray activeVoiceNames(uint32_t mask) {
    juce::StringArray out;
    for (int i = 0; i < 5; ++i) if ((mask >> i) & 1u) out.add(kVoiceLabels[i]);
    return out;
}

struct FaderDesc { P id; BtnAcc acc; StudioRibbonFader::Fmt fmt; double defVal; bool bipolar, bypassMax; };
constexpr std::array<FaderDesc, 14> kFaderDescs{{
    {P::InputGainDb,  BtnAcc::Sage,      StudioRibbonFader::Fmt::GainDb,     0.00, true,  false},
    {P::DryLevel,     BtnAcc::Sage,      StudioRibbonFader::Fmt::DrySafePct, 0.00, false, false},
    {P::SynthMix,     BtnAcc::Ink,       StudioRibbonFader::Fmt::Pct,        1.00, false, false},
    {P::HarmMix,      BtnAcc::Vermilion, StudioRibbonFader::Fmt::Pct,        0.72, false, false},
    {P::SynthSwell,   BtnAcc::Sage,      StudioRibbonFader::Fmt::PctOff,     0.00, false, false},
    {P::SynthGlide,   BtnAcc::Vermilion, StudioRibbonFader::Fmt::PctOff,     0.00, false, false},
    {P::Sensitivity,  BtnAcc::Ink,       StudioRibbonFader::Fmt::Pct,        0.50, false, false},
    {P::SynthWarp,    BtnAcc::Sage,      StudioRibbonFader::Fmt::PctOff,     0.58, false, false},
    {P::SynthTone,    BtnAcc::Ink,       StudioRibbonFader::Fmt::PctOpen,    0.64, false, true},
    {P::SynthShimmer, BtnAcc::Sage,      StudioRibbonFader::Fmt::PctOff,     0.14, false, false},
    {P::SynthDrive,   BtnAcc::Vermilion, StudioRibbonFader::Fmt::PctOff,     0.56, false, false},
    {P::SynthDelay,   BtnAcc::Ink,       StudioRibbonFader::Fmt::PctOff,     0.30, false, false},
    {P::SynthSpace,   BtnAcc::Sage,      StudioRibbonFader::Fmt::PctOff,     0.44, false, false},
    {P::SynthSplicer, BtnAcc::Vermilion, StudioRibbonFader::Fmt::PctOff,     0.00, false, false}}};
constexpr std::array<P, 11> kSetComboParams{{
    P::TrackingMode, P::TuningRange, P::SplitZone, P::BendMode, P::BendRange,
    P::BendDeadzone, P::ScaleType, P::ScaleRoot, P::EmitPressure, P::MidiChannel, P::InputChannelMode}};

struct PlacedFretNote { int strIdx{0}, fret{0}; FretMIDIProcessor::VoiceUI voice; };
std::vector<PlacedFretNote> solveFingering(const std::array<FretMIDIProcessor::VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES>& voices,
                                           const int openMidi[6], int numFrets, bool preferHex) {
    std::vector<PlacedFretNote> out;
    uint32_t used = 0u;
    for (const auto& v : voices) {
        if (!v.active) continue;
        int bestS = -1, bestCost = 100000;
        const int hs = v.stringIndex;
        if (preferHex && static_cast<unsigned>(hs) < 6u && !((used >> hs) & 1u) && static_cast<unsigned>(v.midiNote - openMidi[hs]) <= static_cast<unsigned>(numFrets)) bestS = hs;
        else for (int s = 0; s < 6; ++s) {
            if ((used >> s) & 1u) continue;
            const int rawF = v.midiNote - openMidi[s], f = std::clamp(rawF, 0, numFrets), cost = std::abs(rawF - f) * 500 + f + 6 * static_cast<int>(f > 12);
            if (cost < bestCost) { bestCost = cost; bestS = s; }
        }
        if (bestS >= 0) { used |= (1u << bestS); out.push_back({bestS, std::clamp(v.midiNote - openMidi[bestS], 0, numFrets), v}); }
    }
    return out;
}

void wireBtn(juce::Component& parent, juce::Button& b, std::function<void()> fn, bool vis = true) {
    b.setMouseCursor(juce::MouseCursor::PointingHandCursor); b.onClick = std::move(fn);
    parent.addChildComponent(b); b.setVisible(vis);
}
void syncBtn(juce::Button& b, bool on) { b.setToggleState(on, juce::dontSendNotification); }
void syncBtn(juce::Button& b, bool on, const juce::String& t) { b.setButtonText(t); b.setToggleState(on, juce::dontSendNotification); }

template <size_t N, typename Fn>
void initSegGroup(juce::Component& parent, std::array<StyledBtn, N>& btns, const char* const* labels, BtnAcc acc, float pt, bool mono, Fn onClickIdx) {
    for (size_t i = 0; i < N; ++i) {
        auto& b = btns[i];
        b.setButtonText(labels[i]); b.kind = BtnKind::SegCell; b.acc = acc; b.pt = pt; b.mono = mono;
        b.corners = static_cast<uint8_t>(5u * static_cast<unsigned>(i == 0) | 10u * static_cast<unsigned>(i + 1 == N));
        wireBtn(parent, b, [onClickIdx, idx = static_cast<int>(i)]() { onClickIdx(idx); });
    }
}
template <size_t N>
void syncSeg(std::array<StyledBtn, N>& btns, int activeIdx) {
    for (size_t i = 0; i < N; ++i) syncBtn(btns[i], static_cast<int>(i) == activeIdx);
}
} // namespace

EditorialTheme EditorialTheme::make(bool darkMode) {
    static constexpr uint32_t kPal[2][17] = {
        {0xffeef7f0, 0xffe5f1e8, 0xfff7fcf8, 0xffd9e9de, 0xff151a16, 0xff5f6e63, 0xffb5c8ba, 0xffcfe0d3,
         0xffcfe0d3, 0xffdce9e0, 0xff1f6e5c, 0xffd6ebe2, 0xffd94e28, 0xfff5e3dc, 0xfff7fcf8, 0xff151a16, 0xffffffff},
        {0xff181816, 0xff1e1d1b, 0xff141412, 0xff252420, 0xfff2efe8, 0xff868278, 0xff35332e, 0xff292723,
         0xff2c2a26, 0xff22211d, 0xff3ba38b, 0xff182e29, 0xffe85d37, 0xff331f19, 0xff1e1d1b, 0xff0b0b0a, 0xff22211e}};
    const auto* c = kPal[static_cast<size_t>(darkMode)];
    EditorialTheme t{}; t.dark = darkMode;
    t.bg = juce::Colour(c[0]); t.bay = juce::Colour(c[1]); t.panel = juce::Colour(c[2]); t.recessed = juce::Colour(c[3]);
    t.ink = juce::Colour(c[4]); t.inkMuted = juce::Colour(c[5]); t.hairline = juce::Colour(c[6]); t.grid = juce::Colour(c[7]);
    t.oledBorder = juce::Colour(c[8]); t.oledGrid = juce::Colour(c[9]); t.sage = juce::Colour(c[10]); t.sageWash = juce::Colour(c[11]);
    t.vermilion = juce::Colour(c[12]); t.vermilionWash = juce::Colour(c[13]); t.keyWhite = juce::Colour(c[14]); t.keyBlack = juce::Colour(c[15]); t.thumbFill = juce::Colour(c[16]);
    t.accents = {t.ink, t.sage, t.vermilion, t.inkMuted}; t.washes = {t.ink, t.sageWash, t.vermilionWash, t.recessed};
    t.idleBg = {{{{t.panel, t.recessed}}, {{t.grid, t.grid}}}}; t.idleBorder = {t.hairline, t.inkMuted}; t.idleText = {t.inkMuted, t.ink};
    t.pills = {{{t.panel, t.hairline, t.inkMuted}, {t.recessed, t.ink, t.ink}, {t.sageWash, t.sage, t.sage},
                {t.vermilionWash, t.vermilion, t.vermilion}, {t.ink, t.ink, t.panel}, {t.sage, t.sage, t.panel}, {t.panel, t.oledBorder, t.ink}}};
    return t;
}

FretMIDILookAndFeel::FretMIDILookAndFeel() { setTheme(EditorialTheme::make(false)); }
void FretMIDILookAndFeel::setTheme(const EditorialTheme& t) {
    theme = t;
    const std::pair<int, juce::Colour> cols[] = {
        {juce::TooltipWindow::backgroundColourId, t.panel}, {juce::TooltipWindow::textColourId, t.ink}, {juce::TooltipWindow::outlineColourId, t.hairline},
        {juce::PopupMenu::backgroundColourId, t.panel}, {juce::PopupMenu::textColourId, t.ink}, {juce::PopupMenu::highlightedBackgroundColourId, t.recessed},
        {juce::PopupMenu::highlightedTextColourId, t.ink}, {juce::ComboBox::textColourId, t.ink}, {juce::ComboBox::backgroundColourId, t.panel}, {juce::ComboBox::outlineColourId, t.hairline}};
    for (const auto& [id, col] : cols) setColour(id, col);
}

void FretMIDILookAndFeel::drawLinearSlider(juce::Graphics& g, int, int, int, int, float, float, float, juce::Slider::SliderStyle, juce::Slider& slider) {
    auto b = slider.getLocalBounds().toFloat().reduced(5.0f, 0.0f);
    const float frac = static_cast<float>(std::clamp(slider.valueToProportionOfLength(slider.getValue()), 0.0, 1.0));
    const float cy = b.getCentreY(), fillW = b.getWidth() * frac, tx = b.getX() + fillW;
    g.setColour(theme.grid); g.fillRoundedRectangle(b.getX(), cy - 0.8f, b.getWidth(), 1.6f, 0.8f);
    if (fillW > 0.5f) { g.setColour(theme.ink); g.fillRoundedRectangle(b.getX(), cy - 0.8f, fillW, 1.6f, 0.8f); }
    g.setColour(theme.thumbFill); g.fillEllipse(tx - 4.2f, cy - 4.2f, 8.4f, 8.4f);
    g.setColour(pickCol(slider.isMouseOverOrDragging(), theme.ink, theme.vermilion)); g.drawEllipse(tx - 4.2f, cy - 4.2f, 8.4f, 8.4f, 1.35f);
}

void FretMIDILookAndFeel::drawComboBox(juce::Graphics& g, int width, int height, bool isDown, int, int, int, int, juce::ComboBox& box) {
    auto b = juce::Rectangle<float>(0.5f, 0.5f, static_cast<float>(width) - 1.0f, static_cast<float>(height) - 1.0f);
    const size_t hov = static_cast<size_t>(box.isMouseOver() || isDown);
    drawPill(g, b, {}, teSans(9.4f), {theme.idleBg[0][hov], theme.idleBorder[hov], theme.ink}, 3.0f);
    juce::Path chev; const float cx = static_cast<float>(width) - 7.5f, cy = static_cast<float>(height) * 0.5f;
    chev.startNewSubPath(cx - 2.3f, cy - 1.1f); chev.lineTo(cx, cy + 1.5f); chev.lineTo(cx + 2.3f, cy - 1.1f);
    g.setColour(theme.idleText[hov]); g.strokePath(chev, juce::PathStrokeType(1.15f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
}

void FretMIDILookAndFeel::positionComboBoxText(juce::ComboBox& box, juce::Label& label) {
    label.setBounds(4, 1, std::max(8, box.getWidth() - 17), box.getHeight() - 2);
    label.setBorderSize(juce::BorderSize<int>(0, 2, 0, 1)); label.setFont(getComboBoxFont(box));
}
void FretMIDILookAndFeel::drawPopupMenuBackground(juce::Graphics& g, int width, int height) {
    auto b = juce::Rectangle<float>(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
    g.setColour(theme.panel); g.fillRoundedRectangle(b, 4.0f);
    g.setColour(theme.hairline); g.drawRoundedRectangle(b.reduced(0.5f), 4.0f, 1.0f);
}
void FretMIDILookAndFeel::drawPopupMenuItem(juce::Graphics& g, const juce::Rectangle<int>& area, bool isSep, bool isAct, bool isHi, bool isTick, bool,
                                            const juce::String& text, const juce::String&, const juce::Drawable*, const juce::Colour*) {
    if (isSep) { g.setColour(theme.grid); g.drawHorizontalLine(area.getCentreY(), static_cast<float>(area.getX() + 6), static_cast<float>(area.getRight() - 6)); return; }
    if (isHi && isAct) { g.setColour(theme.recessed); g.fillRoundedRectangle(area.reduced(3, 1).toFloat(), 3.0f); }
    if (isTick) { g.setColour(theme.vermilion); g.fillEllipse(static_cast<float>(area.getX() + 7), static_cast<float>(area.getCentreY()) - 2.2f, 4.4f, 4.4f); }
    g.setColour(theme.idleText[static_cast<size_t>(isAct)]); g.setFont(teSans(10.4f, isTick));
    g.drawText(text, area.withTrimmedLeft(18).withTrimmedRight(8), juce::Justification::centredLeft, true);
}

void FretMIDILookAndFeel::drawToggleButton(juce::Graphics& g, juce::ToggleButton& btn, bool hi, bool) {
    const bool en = btn.isEnabled(), on = en && btn.getToggleState();
    auto box = juce::Rectangle<float>(1.0f, (static_cast<float>(btn.getHeight()) - 11.0f) * 0.5f, 11.0f, 11.0f);
    const PillStyle ps[2] = {{theme.panel, theme.idleBorder[static_cast<size_t>(hi)], theme.ink}, theme.pill(PillTone::SolidInk)};
    drawPill(g, box, {}, teMono(8.2f), ps[static_cast<size_t>(on)], 2.5f);
    if (on) { g.setColour(theme.panel); g.fillRoundedRectangle(box.reduced(3.0f), 1.2f); }
    g.setColour(theme.idleText[static_cast<size_t>(on)].withAlpha(0.45f + 0.55f * static_cast<float>(en)));
    g.setFont(teMono(8.2f, on)); g.drawText(btn.getButtonText(), 17, 0, btn.getWidth() - 17, btn.getHeight(), juce::Justification::centredLeft, true);
}

void FretMIDILookAndFeel::drawButtonBackground(juce::Graphics& g, juce::Button& btn, const juce::Colour&, bool hi, bool down) {
    const auto& s = asStyled(btn);
    const juce::Colour acc = theme.acc(s.acc);
    const bool on = btn.getToggleState(), en = btn.isEnabled();
    const size_t hu = static_cast<size_t>(hi && en), du = static_cast<size_t>(down), ou = static_cast<size_t>(on);
    const auto bounds = btn.getLocalBounds().toFloat();
    const juce::Colour idleBg = theme.idleBg[du][hu];
    switch (s.kind) {
        case BtnKind::Voice: {
            auto r = bounds.reduced(0.5f);
            g.setColour(pickCol(on, idleBg, theme.ink)); g.fillRoundedRectangle(r, 3.0f);
            if (!on) { g.setColour(theme.idleBorder[hu]); g.drawRoundedRectangle(r, 3.0f, 1.0f); }
            return;
        }
        case BtnKind::FxToggle: {
            auto r = bounds.reduced(0.5f);
            const juce::Colour bgCols[2][2] = {{theme.bg.interpolatedWith(theme.bay, 0.55f), theme.bay}, {theme.panel, theme.recessed}};
            g.setColour(bgCols[ou][hu]); g.fillRoundedRectangle(r, 3.0f);
            g.setColour(pickCol(on, theme.grid, theme.idleBorder[hu])); g.drawRoundedRectangle(r, 3.0f, 1.0f);
            g.setColour(pickCol(on, theme.hairline, acc)); g.fillEllipse(r.getX() + 5.5f, r.getCentreY() - 2.1f, 4.2f, 4.2f);
            return;
        }
        case BtnKind::SegCell: {
            auto r = bounds.reduced(0.25f); juce::Path p;
            p.addRoundedRectangle(r.getX(), r.getY(), r.getWidth(), r.getHeight(), 3.0f, 3.0f, s.corners & 1, s.corners & 2, s.corners & 4, s.corners & 8);
            g.setColour(pickCol(on, idleBg, acc)); g.fillPath(p);
            if (!on) { g.setColour(theme.hairline.withAlpha(0.82f)); g.strokePath(p, juce::PathStrokeType(0.9f)); }
            return;
        }
        case BtnKind::Util: {
            auto r = bounds.reduced(0.5f, 1.0f);
            if (on) {
                g.setColour(acc.withAlpha(0.12f + 0.06f * static_cast<float>(theme.dark))); g.fillRoundedRectangle(r, 3.0f);
                g.setColour(acc.withAlpha(0.65f)); g.drawRoundedRectangle(r, 3.0f, 0.9f);
            } else if (hu) { g.setColour(theme.recessed); g.fillRoundedRectangle(r, 3.0f); }
            if (s.dot) {
                g.setColour(pickCol(on, theme.hairline, theme.sage));
                g.fillEllipse(bounds.getCentreX() - (8.5f + textW(teMono(8.1f, on), btn.getButtonText())) * 0.5f, r.getCentreY() - 2.0f, 4.0f, 4.0f);
            }
            return;
        }
        case BtnKind::Hairline:
        case BtnKind::TextLink: {
            auto r = bounds.reduced(0.5f);
            if (on || s.outlined) {
                g.setColour(theme.wash(s.acc)); g.fillRoundedRectangle(r, 3.0f);
                if (s.acc != BtnAcc::Ink) { g.setColour(acc); g.drawRoundedRectangle(r, 3.0f, 1.05f); }
            } else {
                g.setColour(theme.idleBg[static_cast<size_t>(down && s.kind == BtnKind::Hairline)][hu]); g.fillRoundedRectangle(r, 3.0f);
                g.setColour(pickCol(s.acc == BtnAcc::Vermilion && s.kind == BtnKind::Hairline, theme.idleBorder[hu], theme.vermilion.withAlpha(0.75f)));
                g.drawRoundedRectangle(r, 3.0f, 1.0f);
            }
            return;
        }
    }
}

void FretMIDILookAndFeel::drawButtonText(juce::Graphics& g, juce::TextButton& btn, bool hi, bool) {
    const auto& s = asStyled(btn);
    const bool on = btn.getToggleState(), en = btn.isEnabled();
    const float alpha = 0.38f + 0.62f * static_cast<float>(en);
    switch (s.kind) {
        case BtnKind::Voice:
            g.setColour(pickCol(on, theme.ink, theme.panel)); g.setFont(teMono(8.3f, on));
            g.drawText(btn.getButtonText(), btn.getLocalBounds(), juce::Justification::centred, false);
            return;
        case BtnKind::FxToggle:
            g.setColour(theme.idleText[static_cast<size_t>(on || hi)]); g.setFont(teMono(8.0f, on));
            g.drawText(btn.getButtonText(), btn.getLocalBounds().withTrimmedLeft(13).withTrimmedRight(2), juce::Justification::centredLeft, false);
            return;
        case BtnKind::SegCell: {
            const juce::Font fonts[2] = {teSans(s.pt + 0.8f, on), teMono(s.pt, on)};
            g.setFont(fonts[static_cast<size_t>(s.mono)]);
            g.setColour(pickCol(on, theme.idleText[static_cast<size_t>(hi)], pickCol(s.acc == BtnAcc::Sage || s.acc == BtnAcc::Vermilion, theme.panel, juce::Colour(0xffffffff))));
            g.drawText(btn.getButtonText(), btn.getLocalBounds(), juce::Justification::centred, false);
            return;
        }
        case BtnKind::Util: {
            const juce::Font f = teMono(8.1f, on);
            g.setFont(f); g.setColour(pickCol(on, theme.idleText[static_cast<size_t>(hi)], theme.acc(s.acc)).withAlpha(alpha));
            if (s.dot) {
                const float tw = textW(f, btn.getButtonText()), sx = static_cast<float>(btn.getWidth()) * 0.5f - (8.5f + tw) * 0.5f;
                g.drawText(btn.getButtonText(), static_cast<int>(std::round(sx + 8.5f)), 0, static_cast<int>(std::ceil(tw)) + 6, btn.getHeight(), juce::Justification::centredLeft, false);
            } else g.drawText(btn.getButtonText(), btn.getLocalBounds(), juce::Justification::centred, false);
            return;
        }
        case BtnKind::Hairline:
        case BtnKind::TextLink: {
            const bool active = on || s.outlined;
            g.setFont(teMono(s.pt, active));
            const juce::Colour actFg = pickCol(s.acc == BtnAcc::Ink, theme.acc(s.acc), theme.panel);
            const juce::Colour idlFg = pickCol(s.acc == BtnAcc::Vermilion && s.kind == BtnKind::Hairline, theme.ink, theme.vermilion);
            g.setColour(pickCol(active, idlFg, actFg).withAlpha(alpha));
            g.drawText(btn.getButtonText(), btn.getLocalBounds().reduced(2, 0), juce::Justification::centred, s.kind != BtnKind::TextLink);
            return;
        }
    }
}
juce::Font FretMIDILookAndFeel::getTextButtonFont(juce::TextButton&, int h) { return teMono(8.0f + 0.4f * static_cast<float>(h > 20), false); }
juce::Font FretMIDILookAndFeel::getComboBoxFont(juce::ComboBox&) { return teSans(9.4f, false); }

StudioRibbonFader::StudioRibbonFader(const EditorialTheme& t, BtnAcc acc, Fmt f, const bool* spkSafe, bool bipolar, bool bypassMax)
    : theme(t), accKind(acc), fmt(f), safePtr(spkSafe), isBipolar(bipolar), maxIsBypass(bypassMax) {
    setSliderStyle(juce::Slider::LinearHorizontal); setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
    setScrollWheelEnabled(true); setMouseCursor(juce::MouseCursor::PointingHandCursor);
}
juce::Rectangle<float> StudioRibbonFader::getTrackBounds() const {
    return {5.0f, static_cast<float>(getHeight()) * 0.5f - 1.0f, std::max(20.0f, static_cast<float>(getWidth()) - 53.0f), 2.0f};
}
void StudioRibbonFader::applyMouseX(float mx) {
    const auto tr = getTrackBounds();
    setValue(proportionOfLengthToValue(std::clamp(static_cast<double>((mx - tr.getX()) / std::max(2.0f, tr.getWidth())), 0.0, 1.0)), juce::sendNotificationSync);
}
void StudioRibbonFader::mouseDown(const juce::MouseEvent& e) { if (!e.mods.isRightButtonDown()) { draggingTrack = true; startedDragging(); applyMouseX(e.position.x); } }
void StudioRibbonFader::mouseDrag(const juce::MouseEvent& e) { if (draggingTrack && !e.mods.isRightButtonDown()) applyMouseX(e.position.x); }
void StudioRibbonFader::mouseUp(const juce::MouseEvent&) { if (draggingTrack) { draggingTrack = false; stoppedDragging(); } }

void StudioRibbonFader::paint(juce::Graphics& g) {
    const juce::Colour accent = theme.acc(accKind);
    const double v = getValue();
    const float norm = static_cast<float>(std::clamp(valueToProportionOfLength(v), 0.0, 1.0));
    const float bNorm[2] = {1.0f - norm, norm};
    const bool bypassed = !isBipolar && (bNorm[static_cast<size_t>(maxIsBypass)] >= 0.995f);
    const int pct = static_cast<int>(std::lround(v * 100.0));
    juce::String txt = juce::String(pct) + "%";
    if (fmt == Fmt::GainDb) { const juce::String dbs[2] = {juce::String::formatted("%+.1f dB", v), "0.0 dB"}; txt = dbs[static_cast<size_t>(std::abs(v) < 0.05)]; }
    else if (safePtr && *safePtr) txt = "safe";
    else if ((fmt == Fmt::PctOff || fmt == Fmt::DrySafePct) && pct <= 0) txt = "off";
    else if (fmt == Fmt::PctOpen && pct >= 100) txt = "open";

    const bool muted = (txt == "off" || txt == "open");
    g.setColour(pickCol(txt == "safe", theme.idleText[static_cast<size_t>(!muted)], theme.sage));
    g.setFont(teMono(8.1f, !muted)); g.drawText(txt, getWidth() - 42, 0, 42, getHeight(), juce::Justification::centredRight, false);

    const auto tr = getTrackBounds();
    const float cy = static_cast<float>(getHeight()) * 0.5f, cx = tr.getX() + norm * tr.getWidth();
    g.setColour(theme.grid.withAlpha(1.0f - 0.25f * static_cast<float>(bypassed)));
    g.fillRoundedRectangle(tr.getX(), cy - 0.8f, tr.getWidth(), 1.6f, 0.8f);
    const float zx = tr.getX() + static_cast<float>(isBipolar) * static_cast<float>(std::clamp(valueToProportionOfLength(0.0), 0.0, 1.0)) * tr.getWidth();
    if (isBipolar) { g.setColour(theme.hairline); g.drawLine(zx, cy - 3.0f, zx, cy + 3.0f, 1.0f); }
    if ((isBipolar || !bypassed) && std::abs(cx - zx) > 0.6f) { g.setColour(accent); g.fillRoundedRectangle(std::min(zx, cx), cy - 0.85f, std::abs(cx - zx), 1.7f, 0.85f); }
    g.setColour(theme.thumbFill); g.fillEllipse(cx - 4.1f, cy - 4.1f, 8.2f, 8.2f);
    g.setColour(pickCol(bypassed, pickCol(isMouseOverOrDragging(), theme.ink, accent), theme.hairline));
    g.drawEllipse(cx - 4.1f, cy - 4.1f, 8.2f, 8.2f, 1.35f);
}

PresetBarComponent::PresetBarComponent(const EditorialTheme& t, FretMIDIProcessor& p,
                                       std::function<void(int)> selF, std::function<void(int)> selU,
                                       std::function<void()> saveU, std::function<void(int)> delU)
    : theme(t), proc(p), onSelect(std::move(selF)), onSelectUser(std::move(selU)), onDeleteUser(std::move(delU)), onSaveUser(std::move(saveU)) {
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}
void PresetBarComponent::setState(const fretmidi::PatchSelection& sel, bool midiOnlyFallback) { patchSel = sel; midiOnly = midiOnlyFallback; repaint(); }

PresetBarComponent::PatchBadge PresetBarComponent::resolveBadge() const {
    static constexpr const char* kDirtySuf[2] = {"", "*"};
    const juce::Colour modeCols[2] = {theme.vermilion, theme.sage};
    const auto& userList = proc.getUserPresets();
    PatchBadge b{theme.vermilion, "01", kPresetTitles[0], std::clamp(proc.getCurrentProgram(), 0, kNumPresets - 1), -1, false};
    std::visit([&](const auto& st) {
        using T = std::decay_t<decltype(st)>;
        const char* ds = kDirtySuf[static_cast<size_t>(st.dirty)];
        if constexpr (std::is_same_v<T, fretmidi::UserPatch>) {
            b.actUser = st.slot;
            if (static_cast<unsigned>(st.slot) < userList.size()) {
                const auto& up = userList[static_cast<size_t>(st.slot)];
                b.col = modeCols[static_cast<size_t>(up.vocal)]; b.idx = up.code; b.name = up.name + ds; b.curPos = kNumPresets + st.slot;
            }
        } else if constexpr (std::is_same_v<T, fretmidi::RandomPatch>) {
            b.isRand = true; b.col = modeCols[static_cast<size_t>(proc.isVocalMode())]; b.idx = "RN"; b.name = juce::String("Random") + ds;
        } else {
            const int i = std::clamp(st.index, 0, kNumPresets - 1); b.curPos = i;
            if (midiOnly) { b.col = theme.inkMuted; b.idx = "--"; b.name = "MIDI Only"; }
            else { b.col = modeCols[static_cast<size_t>(i >= 6)]; b.idx = juce::String::formatted("%02d", i + 1); b.name = juce::String(kPresetTitles[i]) + ds; }
        }
    }, patchSel);
    return b;
}

void PresetBarComponent::paint(juce::Graphics& g) {
    auto b = getLocalBounds().toFloat().reduced(0.5f);
    constexpr float aw = 22.0f;
    g.setColour(theme.panel); g.fillRoundedRectangle(b, 3.0f);
    if (hoverZone != 0) {
        const juce::Rectangle<float> hz[3] = {{b.getX() + 0.5f, b.getY() + 0.5f, aw, b.getHeight() - 1.0f},
                                              {b.getX() + aw, b.getY() + 0.5f, b.getWidth() - aw * 2.0f, b.getHeight() - 1.0f},
                                              {b.getRight() - aw - 0.5f, b.getY() + 0.5f, aw, b.getHeight() - 1.0f}};
        const float mid = static_cast<float>(hoverZone == 2);
        g.setColour(theme.recessed.withAlpha(1.0f - 0.45f * mid)); g.fillRoundedRectangle(hz[hoverZone - 1], 2.5f * (1.0f - mid));
    }
    g.setColour(theme.grid);
    g.drawLine(b.getX() + aw, b.getY() + 1.0f, b.getX() + aw, b.getBottom() - 1.0f, 1.0f);
    g.drawLine(b.getRight() - aw, b.getY() + 1.0f, b.getRight() - aw, b.getBottom() - 1.0f, 1.0f);
    g.setColour(theme.idleBorder[static_cast<size_t>(hoverZone != 0)]); g.drawRoundedRectangle(b, 3.0f, 1.0f);

    const float cy = b.getCentreY();
    for (int side = 0; side < 2; ++side) {
        const float d = static_cast<float>(side * 2 - 1), cx = b.getX() + aw * 0.5f + static_cast<float>(side) * (b.getWidth() - aw);
        juce::Path p; p.startNewSubPath(cx - d * 1.4f, cy - 3.0f); p.lineTo(cx + d * 1.8f, cy); p.lineTo(cx - d * 1.4f, cy + 3.0f);
        g.setColour(theme.idleText[static_cast<size_t>(hoverZone == (1 + side * 2))]);
        g.strokePath(p, juce::PathStrokeType(1.2f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
    }
    const auto pb = resolveBadge();
    const juce::Font fIdx = teMono(8.4f, true), fNam = teMedium(10.6f);
    const float wIdx = textW(fIdx, pb.idx), wNam = textW(fNam, pb.name), sx = b.getCentreX() - (wIdx + 6.0f + wNam) * 0.5f;
    g.setColour(pb.col); g.setFont(fIdx); g.drawText(pb.idx, static_cast<int>(std::floor(sx)), 0, static_cast<int>(std::ceil(wIdx)) + 4, getHeight(), juce::Justification::centredLeft, false);
    g.setColour(theme.ink); g.setFont(fNam); g.drawText(pb.name, static_cast<int>(std::floor(sx + wIdx + 6.0f)), 0, static_cast<int>(std::ceil(wNam)) + 8, getHeight(), juce::Justification::centredLeft, true);
}

void PresetBarComponent::mouseMove(const juce::MouseEvent& e) {
    const int z = 1 + static_cast<int>(e.position.x >= 22.0f) + static_cast<int>(e.position.x > static_cast<float>(getWidth()) - 22.0f);
    if (z != hoverZone) { hoverZone = z; repaint(); }
}
void PresetBarComponent::mouseExit(const juce::MouseEvent&) { if (hoverZone != 0) { hoverZone = 0; repaint(); } }

void PresetBarComponent::mouseUp(const juce::MouseEvent& e) {
    if (!getLocalBounds().contains(e.getPosition())) return;
    const auto& userList = proc.getUserPresets();
    const int userCnt = static_cast<int>(userList.size()), totalCnt = kNumPresets + userCnt;
    const auto pb = resolveBadge();
    if (e.position.x < 22.0f || e.position.x > static_cast<float>(getWidth()) - 22.0f) {
        const int delta = 2 * static_cast<int>(e.position.x >= 22.0f) - 1;
        const int nextPos = (pb.curPos + delta * static_cast<int>(!(pb.isRand && delta < 0)) + totalCnt) % totalCnt;
        if (nextPos < kNumPresets) onSelect(nextPos); else onSelectUser(nextPos - kNumPresets);
        return;
    }
    juce::PopupMenu menu;
    menu.addItem(500, "+ Save Current Patch (" + juce::String(userCnt) + "/8)");
    if (userCnt > 0) {
        menu.addSeparator(); menu.addSectionHeader("SAVED PATCHES");
        juce::PopupMenu delSub;
        for (int u = 0; u < userCnt; ++u) {
            const auto& up = userList[static_cast<size_t>(u)];
            menu.addItem(100 + u, up.code + "  " + up.name, true, !pb.isRand && pb.actUser == u);
            delSub.addItem(200 + u, "Delete " + up.code + "  " + up.name);
        }
        menu.addSubMenu("Delete Saved Patch", delSub);
    }
    static constexpr const char* kSecHdr[2] = {"GUITAR PATCHES", "VOCAL PATCHES"};
    for (int i = 0; i < kNumPresets; ++i) {
        if (i == 0 || i == 6) { menu.addSeparator(); menu.addSectionHeader(kSecHdr[static_cast<size_t>(i == 6)]); }
        menu.addItem(i + 1, juce::String::formatted("%02d  ", i + 1) + kPresetTitles[i], true, !pb.isRand && pb.actUser < 0 && pb.curPos == i);
    }
    juce::Component::SafePointer<PresetBarComponent> safe(this);
    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(this), [safe](int c) {
        if (!safe) return;
        if (c == 500) safe->onSaveUser();
        else if (c >= 100 && c < 108) safe->onSelectUser(c - 100);
        else if (c >= 200 && c < 208) safe->onDeleteUser(c - 200);
        else if (c >= 1 && c <= kNumPresets) safe->onSelect(c - 1);
    });
}

VectorIconButton::VectorIconButton(const EditorialTheme& t, Kind k, const juce::String& name)
    : juce::Button(name), theme(t), iconKind(k) { setMouseCursor(juce::MouseCursor::PointingHandCursor); }
void VectorIconButton::setActiveState(bool active, int badge) { if (active != activeFlag || badge != badgeCount) { activeFlag = active; badgeCount = badge; repaint(); } }
void VectorIconButton::mouseDrag(const juce::MouseEvent& e) {
    if (iconKind == Kind::SaveMidi && onDragOut && activeFlag && !dragStarted && e.getDistanceFromDragStart() >= 6) {
        dragStarted = true; onDragOut(); dragStarted = false; return;
    }
    juce::Button::mouseDrag(e);
}

void VectorIconButton::paintButton(juce::Graphics& g, bool hi, bool down) {
    auto b = getLocalBounds().toFloat().reduced(0.5f);
    const float cx = b.getCentreX(), cy = b.getCentreY();
    const size_t hu = static_cast<size_t>(hi), du = static_cast<size_t>(down);
    g.setColour(pickCol(iconKind == Kind::RecDot && activeFlag, theme.idleBg[du][hu], theme.vermilionWash)); g.fillRoundedRectangle(b, 3.0f);
    const juce::Colour accCol = pickCol(iconKind == Kind::RecDot, theme.sage, theme.vermilion);
    g.setColour(pickCol(iconKind == Kind::ThemeHalfMoon, pickCol(activeFlag || hi, theme.hairline, accCol), theme.idleBorder[hu]));
    g.drawRoundedRectangle(b, 3.0f, 1.0f);
    switch (iconKind) {
        case Kind::ThemeHalfMoon: {
            g.setColour(theme.idleText[hu]); g.drawEllipse(cx - 4.6f, cy - 4.6f, 9.2f, 9.2f, 1.15f);
            juce::Path half; half.addPieSegment(cx - 4.6f, cy - 4.6f, 9.2f, 9.2f, juce::MathConstants<float>::pi, juce::MathConstants<float>::twoPi, 0.0f);
            g.fillPath(half); return;
        }
        case Kind::RecDot: {
            const juce::Font f = teMono(7.8f, activeFlag);
            const float tw = textW(f, "rec"), sx = cx - (8.8f + tw) * 0.5f;
            g.setColour(theme.vermilion); g.fillEllipse(sx, cy - 2.3f, 4.6f, 4.6f);
            g.setColour(pickCol(activeFlag, theme.ink, theme.vermilion)); g.setFont(f);
            g.drawText("rec", static_cast<int>(std::round(sx + 8.8f)), 0, static_cast<int>(std::ceil(tw)) + 6, getHeight(), juce::Justification::centredLeft, false);
            return;
        }
        case Kind::SaveMidi:
            g.setColour(pickCol(activeFlag, theme.inkMuted, theme.sage)); g.setFont(teMono(7.8f, true));
            g.drawText(".mid", b.toNearestInt(), juce::Justification::centred, false);
            return;
    }
}

FretMIDIEditor::FretMIDIEditor(FretMIDIProcessor& p)
    : AudioProcessorEditor(&p), proc(p), apvts(p.getAPVTS()), theme(EditorialTheme::make(false)),
      presetBar(theme, proc,
          [this](int idx) { proc.applyPreset(idx); patchSel = fretmidi::FactoryPatch{idx, false}; syncControls(true); repaint(); },
          [this](int uIdx) { if (proc.applyUserPreset(uIdx)) { patchSel = fretmidi::UserPatch{uIdx, false}; syncControls(true); repaint(); } },
          [this]() {
              if (const int slot = proc.saveCurrentAsUserPreset(); slot >= 0) {
                  patchSel = fretmidi::UserPatch{slot, false}; syncControls(true);
                  const auto& up = proc.getUserPresets()[static_cast<size_t>(slot)];
                  calSummaryToast = "saved " + up.code + " " + up.name; calToastTicksRemaining = 200; repaint();
              }
          },
          [this](int delIdx) {
              proc.deleteUserPreset(delIdx);
              if (const int curU = proc.getActiveUserPresetIndex(); curU >= 0) patchSel = fretmidi::UserPatch{curU, false};
              else patchSel = fretmidi::FactoryPatch{std::clamp(proc.getCurrentProgram(), 0, kNumPresets - 1), true};
              syncControls(false); repaint();
          }),
      recButton(theme, VectorIconButton::Kind::RecDot, "rec"),
      saveMidiButton(theme, VectorIconButton::Kind::SaveMidi, "save"),
      themeButton(theme, VectorIconButton::Kind::ThemeHalfMoon, "theme") {
    setName("Felt"); setLookAndFeel(&lnf); setResizable(false, false);
    frontPane.setInterceptsMouseClicks(false, true); setupPane.setInterceptsMouseClicks(false, true);
    addAndMakeVisible(frontPane); addChildComponent(setupPane); addAndMakeVisible(presetBar);

    if (const int initUser = proc.getActiveUserPresetIndex(); initUser >= 0) patchSel = fretmidi::UserPatch{initUser, false};
    else patchSel = fretmidi::FactoryPatch{std::clamp(proc.getCurrentProgram(), 0, kNumPresets - 1), false};

    static constexpr const char* kInLabels[2] = {"guitar", "vocal"};
    initSegGroup(*this, inputModeCells, kInLabels, BtnAcc::Ink, 8.3f, true, [this](int idx) {
        const bool voc = idx == 1;
        proc.setPlainParam(P::InputMode, static_cast<float>(voc)); proc.setPlainParam(P::TrackingMode, static_cast<float>(voc));
        proc.setPlainParam(P::PadFreeze, 0.0f);
        if (voc) { proc.setPlainParam(P::BassSplit, 0.0f); proc.cancelLearnGuitar(); }
        syncControls(); repaint();
    });

    wireBtn(*this, randomButton, [this]() { randomizeSoundscape(); });
    wireBtn(*this, recButton, [this]() {
        if (proc.isMidiRecording()) {
            proc.stopMidiRecording();
            if (const int n = proc.getRecordedNoteCount(); n > 0) { calSummaryToast = "take ready (" + juce::String(n) + " notes)"; calToastTicksRemaining = 240; }
        } else proc.startMidiRecording();
        syncControls(); repaint();
    });

    auto exportTake = [this](bool toDesktop) -> juce::File {
        if (proc.getRecordedNoteCount() <= 0) return {};
        static constexpr juce::File::SpecialLocationType kDirs[2] = {juce::File::tempDirectory, juce::File::userDesktopDirectory};
        const auto out = juce::File::getSpecialLocation(kDirs[static_cast<size_t>(toDesktop)]).getChildFile("Felt_Take_" + juce::Time::getCurrentTime().formatted("%Y%m%d_%H%M%S") + ".mid");
        const juce::File res[2] = {{}, out};
        return res[static_cast<size_t>(proc.exportRecordedMidiToFile(out))];
    };
    saveMidiButton.onDragOut = [this, exportTake]() {
        if (const auto f = exportTake(false); f.existsAsFile()) {
            calSummaryToast = "dragging " + f.getFileName(); calToastTicksRemaining = 180; syncControls(); repaint();
            juce::DragAndDropContainer::performExternalDragDropOfFiles({f.getFullPathName()}, false, this);
        }
    };
    wireBtn(*this, saveMidiButton, [this, exportTake]() {
        const auto f = exportTake(true);
        const juce::String msgs[2] = {"nothing recorded yet - click rec", "saved Desktop/" + f.getFileName()};
        calSummaryToast = msgs[static_cast<size_t>(f.existsAsFile())]; calToastTicksRemaining = 240; syncControls(); repaint();
    }, false);
    wireBtn(*this, themeButton, [this]() { darkMode = !darkMode; applyTheme(); });
    wireBtn(*this, settingsButton, [this]() { showSettings = !showSettings; updateWindowGeometry(); });

    const bool* spkPtrs[2] = {nullptr, &cachedSpeakerSafe};
    for (size_t i = 0; i < kNumFaders; ++i) {
        const auto& d = kFaderDescs[i];
        faders[i] = std::make_unique<StudioRibbonFader>(theme, d.acc, d.fmt, spkPtrs[static_cast<size_t>(d.fmt == StudioRibbonFader::Fmt::DrySafePct)], d.bipolar, d.bypassMax);
        faders[i]->setDoubleClickReturnValue(true, d.defVal);
        frontPane.addAndMakeVisible(*faders[i]);
        faderAtts[i] = std::make_unique<SliderAtt>(apvts, fretmidi::kParamSpecs[static_cast<size_t>(d.id)].key, *faders[i]);
    }

    static constexpr P kBypassLeftParams[3] = {P::DryLevel, P::SynthSwell, P::SynthGlide};
    for (size_t i = 0; i < 3; ++i) wireBtn(frontPane, bypassLeftBtns[i], [this, i]() {
        if (i == 0 && cachedSpeakerSafe) return;
        toggleBypassParam(kBypassLeftParams[i], bypassLeftSaved[i], 0.10f, 1.0f, false);
        if (i == 0) proc.setPlainParam(P::DryThru, static_cast<float>(proc.rawParam(P::DryLevel) > 0.008f));
        syncControls(); repaint();
    });

    initSegGroup(frontPane, playModeCells, kPlayLabels, BtnAcc::Ink, 7.8f, true, [this](int m) {
        if (cachedVocalMode && m != 2) return;
        proc.setPlainParam(P::TrackingMode, static_cast<float>(m == 2)); proc.setPlainParam(P::BassSplit, static_cast<float>(m == 1));
        syncControls(); repaint();
    });

    utilBtns[5].dot = true;
    const std::function<void()> kUtilFns[7] = {
        [this]() { showFretboard = !showFretboard; updateWindowGeometry(); },
        [this]() { showPiano = !showPiano; updateWindowGeometry(); },
        [this]() { if (proc.isLearnGuitarActive()) proc.cancelLearnGuitar(); else { proc.setTunerMode(false); proc.startLearnGuitar(); } syncControls(); repaint(); },
        [this]() { const bool n = !proc.isTunerMode(); if (n) { proc.cancelLearnGuitar(); proc.setPlainParam(P::PadFreeze, 0.0f); } proc.setTunerMode(n); syncControls(); repaint(); },
        [this]() { proc.setPlainParam(P::PadFreeze, static_cast<float>(proc.rawParam(P::PadFreeze) <= 0.5f)); syncControls(); repaint(); },
        [this]() { const bool n = !proc.isSpeakerSafeActive(); proc.setPlainParam(P::SpeakerSafe, static_cast<float>(n)); if (n) proc.setPlainParam(P::DryThru, 0.0f); syncControls(); repaint(); },
        [this]() { proc.setPlainParam(P::SustainHold, 0.0f); proc.setPlainParam(P::PadFreeze, 0.0f); proc.triggerPanic(); calSummaryToast = "silenced"; calToastTicksRemaining = 110; syncControls(); repaint(); }};
    for (size_t i = 0; i < 7; ++i) wireBtn(*this, utilBtns[i], kUtilFns[i]);

    detectedKeyButton.outlined = true;
    wireBtn(*this, detectedKeyButton, [this]() {
        if (!autoKey.valid) return;
        proc.setPlainParam(P::HarmKey, static_cast<float>(autoKey.root)); proc.setPlainParam(P::HarmScale, static_cast<float>(autoKey.minor));
        static constexpr const char* kQual[2] = {" maj", " min"};
        calSummaryToast = "key synced: " + juce::String(fretmidi::choices::kNotes12[autoKey.root]) + kQual[static_cast<size_t>(autoKey.minor)];
        calToastTicksRemaining = 220; repaint();
    }, false);
    wireBtn(*this, learnSkipButton, [this]() { proc.skipLearnGuitarString(); }, false);
    wireBtn(*this, learnResetButton, [this]() { proc.resetGuitarProfile(); proc.cancelLearnGuitar(); calSummaryToast = "guitar profile reset"; calToastTicksRemaining = 220; syncControls(); repaint(); }, false);
    wireBtn(*this, audioSetupButton, []() { fretmidi::standalone::openAudioSettings(); }, fretmidi::standalone::isAvailable());

    for (size_t i = 0; i < 5; ++i) {
        auto& vb = voiceToggles[i];
        vb.setButtonText(kVoiceLabels[i]); vb.kind = BtnKind::Voice; vb.pt = 8.3f; vb.setClickingTogglesState(true);
        vb.setMouseCursor(juce::MouseCursor::PointingHandCursor); frontPane.addAndMakeVisible(vb);
        voiceLayerAtt[i] = std::make_unique<ButtonAtt>(apvts, fretmidi::kParamSpecs[static_cast<size_t>(paramAt(P::SynthMkgee, i))].key, vb);
    }

    auto onOct = [this](int o) { proc.setPlainParam(P::OctaveShift, static_cast<float>(o)); syncControls(); repaint(); };
    initSegGroup(frontPane, quantCells, kQuantLabels, BtnAcc::Ink, 7.9f, true, [this](int q) { proc.setPlainParam(P::PitchQuantize, static_cast<float>(q)); syncControls(); });
    quantCells[1].acc = BtnAcc::Sage; quantCells[2].acc = BtnAcc::Vermilion;
    initSegGroup(frontPane, frontOctaveCells, kOctLabels, BtnAcc::Ink, 7.8f, true, onOct);

    static constexpr P kHarmComboIds[3] = {P::HarmMode, P::HarmKey, P::HarmScale};
    static constexpr const char* kHarmUiModes[11] = {"Off", "3rd", "5th", "Oct Halo", "Power 5th", "Triad", "Open 5ths", "Velvet 9th", "Custom", "Choir Low", "Close Choir"};
    for (size_t i = 0; i < 3; ++i) {
        const auto& sp = fretmidi::kParamSpecs[static_cast<size_t>(kHarmComboIds[i])];
        const char* const* tbls[2] = {sp.choices, kHarmUiModes};
        for (uint8_t c = 0; c < sp.numChoices; ++c) harmCombos[i].addItem(tbls[static_cast<size_t>(i == 0)][c], c + 1);
        frontPane.addAndMakeVisible(harmCombos[i]);
        harmComboAtts[i] = std::make_unique<ComboAtt>(apvts, sp.key, harmCombos[i]);
    }
    wireBtn(frontPane, harmSnapButton, [this]() { proc.setPlainParam(P::HarmSnap, static_cast<float>(proc.rawParam(P::HarmSnap) <= 0.5f)); syncControls(); });

    static constexpr uint8_t kHarmCorners[10] = {1, 0, 0, 0, 2, 4, 0, 0, 0, 8};
    for (size_t i = 0; i < 10; ++i) {
        auto& cell = harmIntervalCells[i];
        cell.setButtonText(kHarmIvLabels[i]); cell.kind = BtnKind::SegCell; cell.acc = BtnAcc::Sage; cell.pt = 7.8f; cell.corners = kHarmCorners[i];
        wireBtn(frontPane, cell, [this, i]() {
            const uint16_t mask = static_cast<uint16_t>(cachedEffHarm ^ kHarmIvBits[i]);
            proc.setPlainParam(P::HarmIntervals, static_cast<float>(mask));
            proc.setPlainParam(P::HarmMode, 8.0f * static_cast<float>(mask != 0u));
            syncControls(); repaint();
        });
    }

    static constexpr float kFxMin[2] = {0.08f, 0.05f}, kFxMax[2] = {1.0f, 0.92f};
    static constexpr BtnAcc kFxAcc[7] = {BtnAcc::Sage, BtnAcc::Sage, BtnAcc::Sage, BtnAcc::Sage, BtnAcc::Sage, BtnAcc::Sage, BtnAcc::Vermilion};
    for (size_t i = 0; i < 7; ++i) {
        auto& tb = fxToggleButtons[i];
        tb.setButtonText(kFxLabels[i]); tb.kind = BtnKind::FxToggle; tb.acc = kFxAcc[i]; tb.pt = 8.0f;
        wireBtn(frontPane, tb, [this, i]() {
            const size_t isF = static_cast<size_t>(i == 1);
            toggleBypassParam(kFxParams[i], fxSavedValues[i], kFxMin[isF], kFxMax[isF], i == 1);
            syncControls(); repaint();
        });
    }

    initSegGroup(frontPane, splicerPulseCells, kPulseLabels, BtnAcc::Ink, 7.6f, true, [this](int m) {
        proc.setPlainParam(P::SynthSplicerMode, static_cast<float>(m));
        const float fb[2] = {0.82f, std::clamp(fxSavedValues[6], 0.12f, 1.0f)};
        if (proc.rawParam(P::SynthSplicer) <= 0.008f) proc.setPlainParam(P::SynthSplicer, fb[static_cast<size_t>(fxSavedValues[6] > 0.08f)]);
        syncControls(); repaint();
    });
    initSegGroup(setupPane, profileCells, kProfLabels, BtnAcc::Ink, 8.0f, false, [this](int i) { proc.setPlainParam(P::InputProfile, static_cast<float>(i)); syncControls(); });
    initSegGroup(setupPane, octaveCells, kOctLabels, BtnAcc::Ink, 8.0f, true, onOct);
    initSegGroup(setupPane, velocityCells, kVelLabels, BtnAcc::Ink, 7.8f, false, [this](int i) { proc.setPlainParam(P::VelocityMode, static_cast<float>(i)); syncControls(); });

    sensitivitySlider.setSliderStyle(juce::Slider::LinearHorizontal); sensitivitySlider.setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
    sensitivitySlider.setDoubleClickReturnValue(true, 0.50); setupPane.addAndMakeVisible(sensitivitySlider);
    sensitivityAtt = std::make_unique<SliderAtt>(apvts, "sensitivity", sensitivitySlider);

    wireBtn(setupPane, speakerSafeButton, [this]() { utilBtns[5].triggerClick(); });
    wireBtn(setupPane, liveModeButton,    [this]() { proc.setStudioMode(false); syncControls(); repaint(); });
    wireBtn(setupPane, studioModeButton,  [this]() { proc.setStudioMode(true); syncControls(); repaint(); });
    wireBtn(setupPane, settingsLearnButton, [this]() { utilBtns[2].triggerClick(); });
    wireBtn(setupPane, panicButton,       [this]() { utilBtns[6].triggerClick(); });
    wireBtn(setupPane, setupAudioDeviceButton, []() { fretmidi::standalone::openAudioSettings(); }, fretmidi::standalone::isAvailable());
    wireBtn(setupPane, autoLevelsButton, [this]() {
        const auto ph = cachedCal.phase;
        if (ph == fretmidi::AutoCalibrator::Phase::NoiseFloor || ph == fretmidi::AutoCalibrator::Phase::PlayPrompt) proc.cancelAutoCalibrate();
        else { calSummaryToast.clear(); calToastTicksRemaining = 0; proc.startAutoCalibrate(); }
        syncControls();
    });
    wireBtn(setupPane, bassOctButton, [this]() { proc.setPlainParam(P::BassOctave, static_cast<float>(proc.rawParam(P::BassOctave) <= 0.5f)); syncControls(); });
    wireBtn(setupPane, bassPadSplitButton, [this]() {
        bool isSplit = true;
        for (size_t s = 0; s < 6; ++s) isSplit = isSplit && (std::lround(proc.rawParam(paramAt(P::StrMode0, s))) == static_cast<long>(s <= 1));
        for (size_t s = 0; s < 6; ++s) proc.setPlainParam(paramAt(P::StrMode0, s), static_cast<float>(!isSplit && s <= 1));
        syncControls(); repaint();
    });

    for (size_t i = 0; i < kSetComboParams.size(); ++i) {
        const auto& sp = fretmidi::kParamSpecs[static_cast<size_t>(kSetComboParams[i])];
        if (kSetComboParams[i] == P::MidiChannel) for (int ch = 1; ch <= 16; ++ch) setCombos[i].addItem("Ch " + juce::String(ch), ch);
        else for (uint8_t c = 0; c < sp.numChoices; ++c) setCombos[i].addItem(sp.choices[c], c + 1);
        setupPane.addAndMakeVisible(setCombos[i]);
        setComboAtts[i] = std::make_unique<ComboAtt>(apvts, sp.key, setCombos[i]);
    }
    static constexpr P kMpeCheckParams[3] = {P::EmitTimbre, P::HexStringMpe, P::VirtualMpeOut};
    for (size_t i = 0; i < 3; ++i) {
        setupPane.addAndMakeVisible(mpeChecks[i]);
        mpeCheckAtts[i] = std::make_unique<ButtonAtt>(apvts, fretmidi::kParamSpecs[static_cast<size_t>(kMpeCheckParams[i])].key, mpeChecks[i]);
    }
    for (size_t s = 0; s < 6; ++s) wireBtn(setupPane, stringModeCells[s], [this, s]() {
        const auto id = paramAt(P::StrMode0, s);
        proc.setPlainParam(id, static_cast<float>((std::clamp(static_cast<int>(proc.rawParam(id)), 0, 3) + 1) % 4));
        syncControls(); repaint();
    });

    tel = proc.getUiTelemetry();
    applyTheme(); syncControls(true); updateWindowGeometry();
    startTimerHz(60);
}

FretMIDIEditor::~FretMIDIEditor() { stopTimer(); proc.setTunerMode(false); proc.cancelLearnGuitar(); proc.cancelAutoCalibrate(); setLookAndFeel(nullptr); }
void FretMIDIEditor::parentHierarchyChanged() { if (auto* top = getTopLevelComponent(); fretmidi::standalone::isAvailable() && top && top != this) top->setName("Felt"); }

void FretMIDIEditor::toggleBypassParam(P id, float& saved, float minR, float maxR, bool bypassAtOne) {
    const float cur = proc.rawParam(id), acts[2] = {cur, 1.0f - cur}, act = acts[static_cast<size_t>(bypassAtOne)], sv[2] = {saved, cur};
    saved = sv[static_cast<size_t>(act > 0.04f)];
    const float next[2] = {std::clamp(saved, minR, maxR), static_cast<float>(bypassAtOne)};
    proc.setPlainParam(id, next[static_cast<size_t>(act > 0.008f)]);
}

void FretMIDIEditor::applyTheme() { theme = EditorialTheme::make(darkMode); lnf.setTheme(theme); sendLookAndFeelChange(); repaint(); }
void FretMIDIEditor::updateWindowGeometry() {
    frontPane.setVisible(!showSettings); setupPane.setVisible(showSettings);
    const bool isApp = fretmidi::standalone::isAvailable();
    setupAudioDeviceButton.setVisible(isApp); audioSetupButton.setVisible(isApp);
    syncControls();
    setSize(kEditorWidth, kBaseHeight + 34 * static_cast<int>(showPiano) + 96 * static_cast<int>(showFretboard));
    resized(); repaint();
}

void FretMIDIEditor::syncControls(bool resetPatchBaseline) {
    cachedVocalMode = proc.isVocalMode(); cachedMonoMode = static_cast<int>(proc.rawParam(P::TrackingMode)) == 1;
    cachedBassSplit = proc.rawParam(P::BassSplit) > 0.5f; cachedPadFreeze = proc.rawParam(P::PadFreeze) > 0.5f;
    cachedSpeakerSafe = proc.isSpeakerSafeActive(); cachedStudioMode = proc.isStudioMode();
    cachedTunerMode = proc.isTunerMode(); cachedLearnActive = proc.isLearnGuitarActive();
    cachedGuitarCalibrated = proc.isGuitarProfileCalibrated(); cachedMidiRecording = proc.isMidiRecording();
    cachedRecNoteCount = proc.getRecordedNoteCount(); cachedBpm = std::clamp(juce::roundToInt(proc.rawParam(P::SynthBpm)), 60, 180);
    cachedTuningIdx = std::clamp(static_cast<int>(proc.rawParam(P::TuningRange)), 0, 9); cachedOpenMidi = resolveOpenMidi();
    cachedOctaveIdx = std::clamp(static_cast<int>(proc.rawParam(P::OctaveShift)), 0, 4);
    cachedHarmMode = std::clamp(static_cast<int>(proc.rawParam(P::HarmMode)), 0, 10);
    cachedHarmIntervals = static_cast<uint16_t>(std::clamp(static_cast<int>(std::lround(proc.rawParam(P::HarmIntervals))), 0, 1023));

    cachedSynthMask = 0u;
    for (size_t i = 0; i < 5; ++i) {
        const bool on = proc.rawParam(paramAt(P::SynthMkgee, i)) > 0.5f;
        cachedSynthMask |= static_cast<uint32_t>(on) << static_cast<unsigned>(i);
        syncBtn(voiceToggles[i], on);
    }
    if (resetPatchBaseline) { presetBaselineMask = cachedSynthMask; presetBaselineHarm = cachedHarmMode; }
    const bool dirty = (cachedSynthMask != presetBaselineMask) || (cachedHarmMode != presetBaselineHarm);
    std::visit([&](auto& st) { st.dirty = dirty; }, patchSel);
    presetBar.setState(patchSel, !proc.isStandaloneApp() && cachedSynthMask == 0u && std::holds_alternative<fretmidi::FactoryPatch>(patchSel));

    static constexpr const char *kSetupLbl[2] = {"setup", "done"}, *kCalLbl[2] = {"cal", "stop"}, *kTunLbl[2] = {"tuner", "tuning"};
    static constexpr const char *kFrzLbl[2] = {"freeze", "freeze*"}, *kKeySuf[2] = {" maj | sync", " min | sync"}, *kSnapLbl[2] = {"chrom", "in-key"};
    static constexpr const char *kAutoLbl[2] = {"Auto Cal", "Cancel"}, *kSplitLbl[2] = {"Bass/Pad", "All Norm"}, *kLearnStates[3] = {"Pickup", "Learned", "Stop"};

    syncSeg(inputModeCells, static_cast<int>(cachedVocalMode));
    syncBtn(settingsButton, showSettings, kSetupLbl[static_cast<size_t>(showSettings)]);
    syncBtn(utilBtns[0], showFretboard);
    syncBtn(utilBtns[1], showPiano);
    syncBtn(utilBtns[2], !cachedVocalMode && (cachedLearnActive || cachedGuitarCalibrated), kCalLbl[static_cast<size_t>(cachedLearnActive)]);
    utilBtns[2].setEnabled(!cachedVocalMode);
    syncBtn(utilBtns[3], cachedTunerMode, kTunLbl[static_cast<size_t>(cachedTunerMode)]);
    syncBtn(utilBtns[4], cachedPadFreeze, kFrzLbl[static_cast<size_t>(cachedPadFreeze)]);
    syncBtn(utilBtns[5], cachedSpeakerSafe);
    syncBtn(utilBtns[6], false);

    const bool normalStage = !cachedLearnActive && !cachedTunerMode, hasTake = normalStage && cachedRecNoteCount > 0, wasSaveVis = saveMidiButton.isVisible();
    recButton.setActiveState(cachedMidiRecording, cachedRecNoteCount); recButton.setVisible(normalStage);
    saveMidiButton.setActiveState(hasTake && !cachedMidiRecording, cachedRecNoteCount); saveMidiButton.setVisible(hasTake);
    if (wasSaveVis != hasTake && getWidth() > 0) resized();

    detectedKeyButton.setVisible(autoKey.valid && normalStage);
    if (autoKey.valid) detectedKeyButton.setButtonText(juce::String(fretmidi::choices::kNotes12[autoKey.root]).toLowerCase() + kKeySuf[static_cast<size_t>(autoKey.minor)]);
    learnSkipButton.setVisible(cachedLearnActive); learnResetButton.setVisible(cachedLearnActive);

    syncSeg(quantCells, std::clamp(static_cast<int>(std::lround(proc.rawParam(P::PitchQuantize))), 0, 2));
    syncSeg(frontOctaveCells, cachedOctaveIdx); syncSeg(octaveCells, cachedOctaveIdx);
    syncSeg(playModeCells, static_cast<int>(fretmidi::resolvePlayLayout(cachedVocalMode, cachedMonoMode, cachedBassSplit)));
    playModeCells[0].setEnabled(!cachedVocalMode); playModeCells[1].setEnabled(!cachedVocalMode);

    const uint16_t masks[2] = {fretmidi::MidiHarmonizer::presetToIntervals(static_cast<fretmidi::MidiHarmonizer::Mode>(cachedHarmMode)), cachedHarmIntervals};
    cachedEffHarm = masks[static_cast<size_t>(cachedHarmMode == static_cast<int>(fretmidi::MidiHarmonizer::Mode::Custom))];
    for (size_t i = 0; i < 10; ++i) syncBtn(harmIntervalCells[i], (cachedEffHarm & kHarmIvBits[i]) != 0u);
    const bool hSnap = proc.rawParam(P::HarmSnap) > 0.5f;
    syncBtn(harmSnapButton, hSnap, kSnapLbl[static_cast<size_t>(hSnap)]);

    cachedActiveFxCount = 0;
    for (size_t i = 0; i < 7; ++i) {
        const float v = proc.rawParam(kFxParams[i]), ds[2] = {v, 1.0f - v}, dist = ds[static_cast<size_t>(i == 1)], sv[2] = {fxSavedValues[i], v};
        const bool act = dist > 0.005f;
        cachedActiveFxCount += static_cast<int>(act);
        fxSavedValues[i] = sv[static_cast<size_t>(dist > 0.04f)];
        syncBtn(fxToggleButtons[i], act);
    }
    cachedSplicerOn = fxToggleButtons[6].getToggleState();
    const BtnAcc spAcc[2] = {BtnAcc::Muted, BtnAcc::Ink};
    for (auto& c : splicerPulseCells) c.acc = spAcc[static_cast<size_t>(cachedSplicerOn)];
    syncSeg(splicerPulseCells, std::clamp(static_cast<int>(std::lround(proc.rawParam(P::SynthSplicerMode))), 0, 4));

    const float rawL[3] = {proc.rawParam(P::DryLevel), proc.rawParam(P::SynthSwell), proc.rawParam(P::SynthGlide)};
    for (size_t i = 0; i < 3; ++i) { const float sv[2] = {bypassLeftSaved[i], rawL[i]}; bypassLeftSaved[i] = sv[static_cast<size_t>(rawL[i] > 0.04f)]; }
    cachedSwellOn = rawL[1] > 0.008f; cachedGlideOn = rawL[2] > 0.008f;
    syncBtn(bypassLeftBtns[0], !cachedSpeakerSafe && (rawL[0] > 0.008f || proc.rawParam(P::DryThru) > 0.5f));
    bypassLeftBtns[0].setEnabled(!cachedSpeakerSafe); faders[1]->setEnabled(!cachedSpeakerSafe);
    syncBtn(bypassLeftBtns[1], cachedSwellOn); syncBtn(bypassLeftBtns[2], cachedGlideOn);

    syncSeg(profileCells, std::clamp(static_cast<int>(proc.rawParam(P::InputProfile)), 0, 2));
    syncSeg(velocityCells, std::clamp(static_cast<int>(proc.rawParam(P::VelocityMode)), 0, 3));
    syncBtn(liveModeButton, !cachedStudioMode); syncBtn(studioModeButton, cachedStudioMode);

    const juce::String spkOn[2] = {"Safe (On)", "Safe (-" + juce::String(juce::roundToInt(tel.bleedErleDb)) + " dB)"};
    const juce::String spkAll[2] = {"Speaker-Safe", spkOn[static_cast<size_t>(tel.bleedErleDb >= 1.5f)]};
    syncBtn(speakerSafeButton, cachedSpeakerSafe, spkAll[static_cast<size_t>(cachedSpeakerSafe)]);

    const bool calRun = cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor || cachedCal.phase == fretmidi::AutoCalibrator::Phase::PlayPrompt;
    syncBtn(autoLevelsButton, calRun, kAutoLbl[static_cast<size_t>(calRun)]);
    const size_t lrnIdx = static_cast<size_t>(cachedLearnActive) * 2u + static_cast<size_t>(!cachedLearnActive && cachedGuitarCalibrated);
    syncBtn(settingsLearnButton, cachedLearnActive || cachedGuitarCalibrated, kLearnStates[lrnIdx]);

    const bool bassOn = proc.rawParam(P::BassOctave) > 0.5f;
    const juce::String kBassLbl[3] = {"Bass -1", "Bass -1 On", "Sub " + midiName(tel.bassOct.emittedMidiNote)};
    syncBtn(bassOctButton, bassOn, kBassLbl[static_cast<size_t>(bassOn) * (1u + static_cast<size_t>(tel.bassOct.active))]);

    static constexpr const char* kStrTags[4] = {"0", "-1", "+1", "X"};
    static constexpr BtnAcc kStrAcc[4] = {BtnAcc::Ink, BtnAcc::Ink, BtnAcc::Ink, BtnAcc::Vermilion};
    bool strSplit = true;
    for (size_t s = 0; s < 6; ++s) {
        const int m = std::clamp(static_cast<int>(proc.rawParam(paramAt(P::StrMode0, s))), 0, 3);
        strSplit = strSplit && (m == static_cast<int>(s <= 1));
        syncBtn(stringModeCells[s], m != 0, midiName(cachedOpenMidi[s]) + " " + kStrTags[m]);
        stringModeCells[s].acc = kStrAcc[m];
    }
    syncBtn(bassPadSplitButton, strSplit, kSplitLbl[static_cast<size_t>(strSplit)]);
}

void FretMIDIEditor::pushRibbonFrame() {
    RibbonFrame fr{};
    int actM[6]{}, actCnt = 0;
    float actV[6]{};
    for (size_t i = 0; i < fretmidi::MidiStateMachine::MAX_VOICES; ++i) {
        const auto& v = tel.voices[i];
        fr.voices[i].active = v.active;
        if (!v.active) continue;
        const int bm = voiceMidi(v);
        fr.voices[i].contMidi = static_cast<float>(bm) + static_cast<float>(v.continuousMidi > 10.0f) * v.bendSemitones;
        fr.voices[i].bendSemis = v.bendSemitones; fr.voices[i].latched = v.latched;
        actM[actCnt] = bm; actV[actCnt] = std::clamp(v.velocity, 0.1f, 1.0f); ++actCnt;
    }
    if (actCnt > 0) autoKey.step(actM, actV, actCnt);
    fr.harmCount = tel.harmCount; fr.harmNotes = tel.harmNotes;
    ribbonRing[static_cast<size_t>(ribbonHead)] = fr;
    ribbonHead = (ribbonHead + 1) % kRibbonFrames;
    ribbonCount = std::min(kRibbonFrames, ribbonCount + 1);
}

void FretMIDIEditor::setSnapshotView(bool isDark, bool pianoOpen, bool fretboardOpen, bool settingsOpen) {
    darkMode = isDark; showPiano = pianoOpen; showFretboard = fretboardOpen; showSettings = settingsOpen;
    patchSel = fretmidi::FactoryPatch{std::clamp(proc.getCurrentProgram(), 0, kNumPresets - 1), false};
    applyTheme(); syncControls(true); updateWindowGeometry();
}
void FretMIDIEditor::syncForSnapshot(bool expandAdvanced) {
    showSettings = expandAdvanced; updateWindowGeometry(); timerCallback();
    smoothMeterDb = shownMeterDb = std::max(-75.0f, 20.0f * std::log10(std::max(1e-6f, tel.inputRms)));
    if (std::any_of(tel.voices.begin(), tel.voices.end(), [](const auto& v) { return v.active; }) && ribbonCount < 110) {
        for (int k = 0; k < 120; ++k) pushRibbonFrame();
        syncControls(); repaint();
    }
}

void FretMIDIEditor::timerCallback() {
    proc.applyPendingLatencyOnMessageThread();
    const bool prevVoc = cachedVocalMode;
    tel = proc.getUiTelemetry();
    const int nextClip[2] = {std::max(0, clipHoldTicks - 1), 48};
    clipHoldTicks = nextClip[static_cast<size_t>(proc.getInputPeak() >= 0.96f)];
    proc.resetInputPeak();
    proc.copySynthScope(synthScopeBuf.data(), FretMIDIProcessor::kScopeSize);
    if (const int buf = fretmidi::standalone::getCurrentBufferSize(); fretmidi::standalone::isAvailable() && buf > 0 && buf != cachedStandaloneBuf) {
        cachedStandaloneBuf = buf; audioSetupButton.setTooltip("Audio and Mic Settings (" + juce::String(buf) + " smp)");
    }

    const int curProg = std::clamp(proc.getCurrentProgram(), 0, kNumPresets - 1), curUser = proc.getActiveUserPresetIndex();
    bool resetBase = false;
    if (curUser >= 0 && (!std::holds_alternative<fretmidi::UserPatch>(patchSel) || std::get<fretmidi::UserPatch>(patchSel).slot != curUser)) {
        patchSel = fretmidi::UserPatch{curUser, false}; resetBase = true;
    } else if (curUser < 0 && std::holds_alternative<fretmidi::FactoryPatch>(patchSel) && std::get<fretmidi::FactoryPatch>(patchSel).index != curProg) {
        patchSel = fretmidi::FactoryPatch{curProg, false}; resetBase = true;
    }

    if (proc.pollAndPersistCompletedGuitarProfile()) { calSummaryToast = "guitar learned and saved"; calToastTicksRemaining = 320; }
    cachedLearn = proc.getLearnGuitarSnapshot(); cachedCal = proc.getCalibrationTelemetry();
    fretmidi::AutoCalibrator::Telemetry doneRes{};
    if (proc.consumeCalibrationResult(doneRes)) {
        proc.setPlainParam(P::InputGainDb, doneRes.recommendedGainDb); proc.setPlainParam(P::NoiseGateDb, doneRes.recommendedGateDb);
        const juce::String toasts[2] = {juce::String::formatted("gate set %.0f dB", doneRes.recommendedGateDb),
                                        juce::String::formatted("gain %+.1f dB / gate %.0f dB", doneRes.recommendedGainDb, doneRes.recommendedGateDb)};
        calSummaryToast = toasts[static_cast<size_t>(doneRes.signalDetected)]; calToastTicksRemaining = 300;
        proc.acknowledgeCalibrationIdle(); cachedCal = proc.getCalibrationTelemetry();
    }
    calToastTicksRemaining = std::max(0, calToastTicksRemaining - 1);
    bpmTapFlashTicks = std::max(0, bpmTapFlashTicks - 1);
    syncControls(resetBase);
    if (cachedVocalMode != prevVoc) ribbonCount = ribbonHead = 0;

    const float rawDb = std::max(-75.0f, 20.0f * std::log10(std::max(1e-6f, tel.inputRms))), prevSm = smoothMeterDb;
    smoothMeterDb += (0.055f + 0.165f * static_cast<float>(rawDb > smoothMeterDb)) * (rawDb - smoothMeterDb);
    if (++meterTextTick >= 10) { meterTextTick = 0; shownMeterDb = shownMeterDb * 0.60f + smoothMeterDb * 0.40f; }

    const bool anyV = tel.harmCount > 0 || std::any_of(tel.voices.begin(), tel.voices.end(), [](const auto& v) { return v.active; });
    const int nextTail[2] = {std::max(0, ribbonActiveTail - 1), kRibbonFrames + 4};
    ribbonActiveTail = nextTail[static_cast<size_t>(anyV)];
    if (ribbonActiveTail > 0) pushRibbonFrame();

    float scopePeak = 0.0f;
    for (int i = 0; i < FretMIDIProcessor::kScopeSize; i += 4) scopePeak = std::max(scopePeak, std::abs(synthScopeBuf[static_cast<size_t>(i)]));
    const bool activeUi = ribbonActiveTail > 0 || scopePeak >= 0.0012f || std::abs(smoothMeterDb - prevSm) > 0.12f || tel.inputRms >= 0.0005f ||
                          clipHoldTicks > 0 || calToastTicksRemaining > 0 || bpmTapFlashTicks > 0 || cachedLearnActive || cachedTunerMode ||
                          draggingGate || cachedCal.phase != fretmidi::AutoCalibrator::Phase::Idle;
    if (activeUi || ++idleRepaintDiv >= 10) { idleRepaintDiv = 0; repaint(); }
}

void FretMIDIEditor::applyGateFromMeterX(float mouseX) {
    if (sweetTubeRect.getWidth() <= 8.0f) return;
    const float norm = std::clamp((mouseX - sweetTubeRect.getX()) / sweetTubeRect.getWidth(), 0.0f, 1.0f);
    proc.setPlainParam(P::NoiseGateDb, std::round(std::clamp(-75.0f + norm * 75.0f, -75.0f, -20.0f) * 2.0f) * 0.5f);
    repaint();
}

std::array<int, 6> FretMIDIEditor::resolveOpenMidi() const {
    const int tIdx = std::clamp(static_cast<int>(proc.rawParam(P::TuningRange)), 0, 9);
    if (tIdx < kNumTunings) return fretmidi::kTunings[static_cast<size_t>(tIdx)].openMidi;
    std::array<int, 6> out{};
    for (size_t s = 0; s < 6; ++s) out[s] = std::clamp(static_cast<int>(std::lround(proc.rawParam(paramAt(P::OpenMidi0, s)))), 36, 76);
    return out;
}

void FretMIDIEditor::applyTuningPreset(int presetIdx) {
    const int pIdx = std::clamp(presetIdx, 0, kNumTunings - 1);
    for (size_t s = 0; s < 6; ++s) proc.setPlainParam(paramAt(P::OpenMidi0, s), static_cast<float>(fretmidi::kTunings[static_cast<size_t>(pIdx)].openMidi[s]));
    proc.setPlainParam(P::TuningRange, static_cast<float>(pIdx)); syncControls(); repaint();
}

void FretMIDIEditor::applyCustomOpenString(int strIdx, int newMidi) {
    auto next = resolveOpenMidi();
    next[static_cast<size_t>(std::clamp(strIdx, 0, 5))] = std::clamp(newMidi, 36, 76);
    for (size_t k = 0; k < 6; ++k) proc.setPlainParam(paramAt(P::OpenMidi0, k), static_cast<float>(next[k]));
    int matched = 9;
    for (int p = 0; p < kNumTunings; ++p) if (next == fretmidi::kTunings[static_cast<size_t>(p)].openMidi) matched = p;
    proc.setPlainParam(P::TuningRange, static_cast<float>(matched)); syncControls(); repaint();
}

void FretMIDIEditor::showStringTuningMenu(int focusStr) {
    if (cachedVocalMode) return;
    const auto cur = resolveOpenMidi();
    juce::PopupMenu menu;
    auto addSub = [&](int s, const juce::String& title) {
        juce::PopupMenu sub;
        for (int m = 72; m >= 36; --m) sub.addItem(1000 + s * 100 + (m - 36), midiName(m), true, m == cur[static_cast<size_t>(s)]);
        menu.addSubMenu(title, sub);
    };
    if (static_cast<unsigned>(focusStr) < 6u) {
        const int curM = cur[static_cast<size_t>(focusStr)];
        menu.addSectionHeader("String " + juce::String(6 - focusStr) + " (" + midiName(curM) + ")");
        if (curM < 76) menu.addItem(100 + focusStr * 10 + 1, "Tune Up +1 st (" + midiName(curM + 1) + ")");
        if (curM > 36) menu.addItem(100 + focusStr * 10 + 2, "Tune Down -1 st (" + midiName(curM - 1) + ")");
        addSub(focusStr, "Set Exact Note...");
    } else {
        menu.addSectionHeader("Per-String Open Notes");
        for (int s = 0; s < 6; ++s) addSub(s, "String " + juce::String(6 - s) + ": " + midiName(cur[static_cast<size_t>(s)]));
    }
    menu.addSeparator(); menu.addSectionHeader("Guitar Tunings");
    for (int p = 0; p < kNumTunings; ++p) menu.addItem(1 + p, juce::String(fretmidi::kTunings[static_cast<size_t>(p)].name) + " (" + fretmidi::kTunings[static_cast<size_t>(p)].badge + ")", true, cachedTuningIdx == p);
    menu.showMenuAsync(juce::PopupMenu::Options().withParentComponent(this), [this](int res) {
        if (res >= 1 && res <= kNumTunings) applyTuningPreset(res - 1);
        else if (res >= 100 && res < 163) { const int s = (res - 100) / 10; applyCustomOpenString(s, resolveOpenMidi()[static_cast<size_t>(s)] + 3 - 2 * ((res - 100) % 10)); }
        else if (res >= 1000 && res < 1700) applyCustomOpenString((res - 1000) / 100, 36 + ((res - 1000) % 100));
    });
}

int FretMIDIEditor::hitStageString(juce::Point<int> pt) const {
    if (cachedVocalMode || cachedLearnActive) return -1;
    const std::array<juce::Rectangle<int>, 6>* sets[2] = {&stageStringRects, &tunerStringRects};
    const auto& rects = *sets[static_cast<size_t>(cachedTunerMode)];
    for (int s = 0; s < 6; ++s) if (rects[static_cast<size_t>(s)].contains(pt)) return s;
    return -1;
}

void FretMIDIEditor::mouseMove(const juce::MouseEvent& e) {
    const auto pt = e.getPosition();
    const bool overGate = sweetTubeRect.expanded(4.0f, 9.0f).contains(e.position), overBpm = !showSettings && fxBpmPillRect.contains(pt);
    const bool overPill = !cachedVocalMode && !cachedLearnActive && stageTuningPillRect.contains(pt);
    const int overStr = hitStageString(pt);
    if (overGate != hoveringGate || overStr != hoveredStageString || overPill != hoveringTuningPill || overBpm != hoveringBpmPill) {
        hoveringGate = overGate; hoveredStageString = overStr; hoveringTuningPill = overPill; hoveringBpmPill = overBpm;
        static constexpr juce::MouseCursor::StandardCursorType kCurs[3] = {
            juce::MouseCursor::NormalCursor, juce::MouseCursor::PointingHandCursor, juce::MouseCursor::LeftRightResizeCursor};
        setMouseCursor(juce::MouseCursor(kCurs[static_cast<size_t>(overGate) * 2u + static_cast<size_t>(!overGate && (overStr >= 0 || overPill || overBpm))]));
        repaint();
    }
}

void FretMIDIEditor::mouseDown(const juce::MouseEvent& e) {
    const auto pt = e.getPosition();
    if (!showSettings && fxBpmPillRect.contains(pt)) {
        if (e.mods.isRightButtonDown() || e.mods.isAltDown()) { bpmTapTimesMs.clear(); proc.setPlainParam(P::SynthBpm, 132.0f); cachedBpm = 132; repaint(); return; }
        draggingBpm = true; bpmDragMoved = false; bpmDragStartX = e.position.x; bpmDragStartVal = cachedBpm;
        if (auto* p = apvts.getParameter("synthBpm")) p->beginChangeGesture();
        return;
    }
    if (sweetTubeRect.expanded(4.0f, 9.0f).contains(e.position)) {
        draggingGate = true;
        if (auto* p = apvts.getParameter("noiseGateDb")) p->beginChangeGesture();
        applyGateFromMeterX(e.position.x); return;
    }
    if (!cachedVocalMode && !cachedLearnActive && stageTuningPillRect.contains(pt)) { showStringTuningMenu(-1); return; }
    if (const int s = hitStageString(pt); s >= 0) {
        if (!cachedTunerMode && e.mods.isRightButtonDown()) applyCustomOpenString(s, cachedOpenMidi[static_cast<size_t>(s)] - 1);
        else showStringTuningMenu(s);
    }
}

void FretMIDIEditor::mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& w) {
    const float ds[2] = {w.deltaX, w.deltaY}, d = ds[static_cast<size_t>(std::abs(w.deltaY) >= std::abs(w.deltaX))];
    if (std::abs(d) < 1e-4f) return;
    const auto pt = e.getPosition();
    if (!showSettings && fxBpmPillRect.contains(pt)) {
        bpmTapTimesMs.clear(); cachedBpm = std::clamp(cachedBpm + 2 * static_cast<int>(d > 0.0f) - 1, 60, 180);
        proc.setPlainParam(P::SynthBpm, static_cast<float>(cachedBpm)); repaint(); return;
    }
    if (const int s = hitStageString(pt); s >= 0 && std::abs(w.deltaY) >= 1e-4f)
        applyCustomOpenString(s, cachedOpenMidi[static_cast<size_t>(s)] + 2 * static_cast<int>(w.deltaY > 0.0f) - 1);
}

void FretMIDIEditor::mouseDrag(const juce::MouseEvent& e) {
    if (draggingBpm) {
        const float dx = e.position.x - bpmDragStartX;
        if (!bpmDragMoved && std::abs(dx) < 4.0f) return;
        bpmDragMoved = true; bpmTapTimesMs.clear();
        if (const int next = std::clamp(bpmDragStartVal + juce::roundToInt(dx / 2.2f), 60, 180); next != cachedBpm) {
            cachedBpm = next; proc.setPlainParam(P::SynthBpm, static_cast<float>(next)); repaint();
        }
    } else if (draggingGate) applyGateFromMeterX(e.position.x);
}

void FretMIDIEditor::mouseUp(const juce::MouseEvent& e) {
    if (draggingBpm) {
        draggingBpm = false;
        if (auto* p = apvts.getParameter("synthBpm")) {
            if (!bpmDragMoved && fxBpmPillRect.expanded(6).contains(e.getPosition())) {
                const double nowMs = juce::Time::getMillisecondCounterHiRes();
                if (!bpmTapTimesMs.empty() && nowMs - bpmTapTimesMs.back() > 1800.0) bpmTapTimesMs.clear();
                bpmTapTimesMs.push_back(nowMs);
                if (bpmTapTimesMs.size() > 5) bpmTapTimesMs.erase(bpmTapTimesMs.begin());
                bpmTapFlashTicks = 10;
                if (bpmTapTimesMs.size() >= 2) {
                    const double avg = (bpmTapTimesMs.back() - bpmTapTimesMs.front()) / static_cast<double>(bpmTapTimesMs.size() - 1);
                    if (avg >= 260.0 && avg <= 1650.0) { cachedBpm = std::clamp(juce::roundToInt(60000.0 / avg), 60, 180); proc.setPlainParam(P::SynthBpm, static_cast<float>(cachedBpm)); }
                }
            }
            p->endChangeGesture();
        }
        bpmDragMoved = false; repaint();
    } else if (draggingGate) {
        draggingGate = false;
        if (auto* p = apvts.getParameter("noiseGateDb")) p->endChangeGesture();
        repaint();
    }
}
void FretMIDIEditor::mouseDoubleClick(const juce::MouseEvent& e) { if (sweetTubeRect.expanded(4.0f, 9.0f).contains(e.position)) proc.setPlainParam(P::NoiseGateDb, -58.5f); }

void FretMIDIEditor::paint(juce::Graphics& g) {
    g.fillAll(theme.bg);
    g.setColour(theme.bay); g.fillRect(0, 0, getWidth(), 38);
    g.setColour(theme.grid); g.drawHorizontalLine(38, 0.0f, static_cast<float>(getWidth()));
    g.setColour(theme.vermilion); g.fillEllipse(14.0f, 15.8f, 6.4f, 6.4f);
    g.setColour(theme.ink); g.setFont(teSans(16.2f, true).withExtraKerningFactor(-0.025f)); g.drawText("Felt", 25, 4, 44, 30, juce::Justification::centredLeft);

    if (cachedLearnActive) drawLearnWizard(g, heroCanvasRect);
    else if (cachedTunerMode) drawProTuner(g, heroCanvasRect);
    else drawStage(g, heroCanvasRect);

    if (cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor || cachedCal.phase == fretmidi::AutoCalibrator::Phase::PlayPrompt)
        drawCalBanner(g, heroCanvasRect.withTrimmedTop(heroCanvasRect.getHeight() - 38).reduced(12, 4));

    g.setColour(theme.grid);
    g.drawVerticalLine(voicesCanvasRect.getX(), static_cast<float>(stageGlassRect.getY()), static_cast<float>(stageGlassRect.getBottom()));
    g.drawHorizontalLine(sweetMeterRect.getY(), static_cast<float>(voicesCanvasRect.getX()), static_cast<float>(getWidth()));
    g.drawHorizontalLine(stageGlassRect.getBottom(), 0.0f, static_cast<float>(getWidth()));
    drawWaveAndMeter(g);

    if (showPiano) { drawMiniPiano(g, pianoRect); g.setColour(theme.grid); g.drawHorizontalLine(pianoRect.getBottom(), 0.0f, static_cast<float>(getWidth())); }

    g.setColour(theme.bay); g.fillRect(utilityStripRect);
    g.setColour(theme.grid); g.drawHorizontalLine(utilityStripRect.getBottom(), 0.0f, static_cast<float>(getWidth()));
    int activeV = 0;
    for (const auto& v : tel.voices) activeV += static_cast<int>(v.active);
    static constexpr const char *kReadyLbl[2] = {"ready", "ready (studio +12ms)"}, *kVoiceWord[2] = {" voices", " voice"};
    juce::String statusTxt = kReadyLbl[static_cast<size_t>(cachedStudioMode)];
    juce::Colour statusCol = theme.inkMuted;
    if (calToastTicksRemaining > 0 && calSummaryToast.isNotEmpty()) { statusTxt = calSummaryToast.toLowerCase(); statusCol = theme.sage; }
    else if (cachedMidiRecording) { statusTxt = "recording midi (" + juce::String(cachedRecNoteCount) + " notes)"; statusCol = theme.vermilion; }
    else if (cachedSpeakerSafe && tel.bleedErleDb >= 1.5f) { statusTxt = "speaker-safe -" + juce::String(juce::roundToInt(tel.bleedErleDb)) + " dB"; statusCol = theme.sage; }
    else if (activeV > 0) {
        const juce::String actLbl[2] = {juce::String(activeV) + kVoiceWord[static_cast<size_t>(activeV == 1)], "singing"};
        statusTxt = actLbl[static_cast<size_t>(cachedVocalMode)];
        if (tel.harmCount > 0) statusTxt += " + " + juce::String(tel.harmCount) + " harm";
        statusCol = theme.ink;
    }
    g.setColour(statusCol); g.setFont(teMono(8.0f, statusCol != theme.inkMuted));
    g.drawText(statusTxt, 14, utilityStripRect.getY(), 354, utilityStripRect.getHeight(), juce::Justification::centredLeft, true);

    if (showFretboard) { drawFretboard(g, fretboardRect); g.setColour(theme.grid); g.drawHorizontalLine(fretboardRect.getBottom(), 0.0f, static_cast<float>(getWidth())); }

    if (!showSettings) {
        g.setColour(theme.grid);
        g.drawVerticalLine(harmCardRect.getX(), static_cast<float>(lowerTopY), static_cast<float>(levelsCardRect.getBottom()));
        g.drawHorizontalLine(voicesCardRect.getBottom(), 0.0f, static_cast<float>(getWidth()));
        g.drawHorizontalLine(levelsCardRect.getBottom(), 0.0f, static_cast<float>(getWidth()));

        const int vTop = voicesCardRect.getY(), lvlY = levelsCardRect.getY(), lvlR0 = lvlY + 23;
        g.setColour(theme.ink); g.setFont(teMono(8.0f, true));
        const struct { int x, y, w; const char* t; } kCardHdrs[] = {
            {voicesCardRect.getX() + 14, vTop + 6, 90, "VOICES"}, {harmCardRect.getX() + 14, vTop + 6, 110, "HARMONIZER"},
            {levelsCardRect.getX() + 14, lvlY + 6, 90, "LEVELS"}, {playCardRect.getX() + 14, lvlY + 6, 90, "PLAY"}, {14, fxRackRect.getY() + 6, 62, "EFFECTS"}};
        for (const auto& h : kCardHdrs) g.drawText(h.t, h.x, h.y, h.w, 14, juce::Justification::centredLeft);

        const auto vNames = activeVoiceNames(cachedSynthMask);
        const juce::String vOpts[3] = {"muted", vNames.joinIntoString(" + "), juce::String(vNames.size()) + " voices"};
        juce::String vStat = vOpts[static_cast<size_t>((!vNames.isEmpty()) + (vNames.size() > 2))];
        if (const int oct = cachedOctaveIdx - 2; oct != 0) vStat += juce::String::formatted(" | oct %+d", oct);
        g.setColour(theme.inkMuted); g.setFont(teMono(7.7f, false));
        g.drawText(vStat, voicesCardRect.getRight() - 164, vTop + 6, 150, 14, juce::Justification::centredRight, true);

        juce::StringArray hTags;
        for (int i = 0; i < 10; ++i) if (cachedEffHarm & kHarmIvBits[i]) hTags.add(kHarmIvLabels[i]);
        const juce::String hTxt[2] = {"off", hTags.joinIntoString(" ")};
        g.setColour(pickCol(cachedEffHarm != 0u, theme.inkMuted, theme.sage)); g.setFont(teMono(7.7f, cachedEffHarm != 0u));
        g.drawText(hTxt[static_cast<size_t>(!hTags.isEmpty())], harmCardRect.getRight() - 154, vTop + 6, 140, 14, juce::Justification::centredRight, true);

        if (cachedSpeakerSafe) { g.setColour(theme.sage); g.setFont(teMono(7.7f, false)); g.drawText("dry muted (safe)", levelsCardRect.getRight() - 144, lvlY + 6, 130, 14, juce::Justification::centredRight, true); }
        const int pIdx = static_cast<int>(fretmidi::resolvePlayLayout(cachedVocalMode, cachedMonoMode, cachedBassSplit));
        const juce::String pBase[2] = {kPlayLabels[pIdx], "vocal mono"};
        juce::String pStat = pBase[static_cast<size_t>(cachedVocalMode)];
        if (cachedSwellOn) pStat += " | swell";
        if (cachedGlideOn) pStat += " | glide";
        g.setColour(theme.inkMuted); g.setFont(teMono(7.7f, false));
        g.drawText(pStat, playCardRect.getRight() - 174, lvlY + 6, 160, 14, juce::Justification::centredRight, true);

        g.setFont(teMono(7.9f, false));
        const struct { int x, y, w; const char* t; } kLbls[] = {
            {18, vTop + 51, 54, "quantize"}, {18, vTop + 73, 54, "octave"}, {18, lvlR0, 56, "input"}, {18, lvlR0 + 42, 56, "synth"},
            {18, lvlR0 + 63, 56, "harmony"}, {358, lvlR0, 56, "mode"}, {356, lvlR0 + 63, 60, "sensitivity"}};
        for (const auto& l : kLbls) g.drawText(l.t, l.x, l.y, l.w, 18, juce::Justification::centredLeft);

        const juce::String bpmLbl = juce::String(cachedBpm) + " bpm";
        const bool bpmFlash = bpmTapFlashTicks > 0, bpmAlt = cachedBpm != 132;
        const auto bpmFont = teSans(8.8f, bpmAlt || bpmFlash);
        fxBpmPillRect = {14 + juce::roundToInt(textW(teMono(8.0f, true), "EFFECTS")) + 7, fxRackRect.getY() + 5, std::max(46, juce::roundToInt(textW(bpmFont, bpmLbl)) + 12), 15};
        const PillTone bpmTones[4] = {PillTone::Idle, PillTone::Hover, PillTone::Sage, PillTone::Vermilion};
        drawPill(g, fxBpmPillRect.toFloat(), bpmLbl, bpmFont, theme.pill(bpmTones[bpmFlash * 3u + (!bpmFlash) * (bpmAlt * 2u + (!bpmAlt) * static_cast<size_t>(hoveringBpmPill))]), 2.5f);

        g.setColour(theme.inkMuted); g.setFont(teMono(7.8f, false));
        g.drawText(juce::String(cachedActiveFxCount) + " active", getWidth() - 94, fxRackRect.getY() + 6, 80, 14, juce::Justification::centredRight);
        g.setColour(theme.inkMuted.withAlpha(0.55f + 0.45f * static_cast<float>(cachedSplicerOn))); g.setFont(teMono(7.9f, false));
        g.drawText("pulse", 358, fxRackRect.getY() + 86, 54, 18, juce::Justification::centredLeft);
    } else drawSettingsBackdrop(g, settingsAreaRect);

    g.setColour(theme.hairline); g.drawRect(getLocalBounds(), 1);
}

void FretMIDIEditor::drawWaveAndMeter(juce::Graphics& g) {
    {
        juce::Graphics::ScopedSaveState ss(g);
        g.reduceClipRegion(voicesCanvasRect);
        g.setColour(theme.inkMuted); g.setFont(teMono(7.7f, false));
        g.drawText("WAVE", voicesCanvasRect.getX() + 12, voicesCanvasRect.getY() + 6, 42, 13, juce::Justification::centredLeft);
        const auto stack = activeVoiceNames(cachedSynthMask);
        const juce::String stTxt[2] = {"midi only", stack.joinIntoString("+")};
        g.setFont(teMono(7.5f, false));
        g.drawText(stTxt[static_cast<size_t>(!stack.isEmpty())], voicesCanvasRect.getX() + 56, voicesCanvasRect.getY() + 6, voicesCanvasRect.getWidth() - 70, 13, juce::Justification::centredRight, true);

        auto box = juce::Rectangle<float>(static_cast<float>(voicesCanvasRect.getX() + 12), static_cast<float>(voicesCanvasRect.getY() + 23),
                                          static_cast<float>(voicesCanvasRect.getWidth() - 26), static_cast<float>(voicesCanvasRect.getHeight() - 31));
        drawPill(g, box, {}, teMono(7.5f), theme.pill(PillTone::Oled), 2.5f);
        const float midY = box.getCentreY(), x0 = box.getX() + 4.0f, w = box.getWidth() - 8.0f, ampH = (box.getHeight() - 6.0f) * 0.45f;
        float peak = 0.0f;
        for (float s : synthScopeBuf) peak = std::max(peak, std::abs(s));
        if (peak >= 0.0015f) {
            int trig = 0;
            for (int i = 1; i < 160; ++i) if (synthScopeBuf[static_cast<size_t>(i - 1)] <= 0.0f && synthScopeBuf[static_cast<size_t>(i)] > 0.0f) { trig = i; break; }
            const int len = std::min(280, FretMIDIProcessor::kScopeSize - trig);
            const float sc = std::min(1.0f / std::max(0.04f, peak), 12.0f) * ampH * 0.94f;
            juce::Path path; path.startNewSubPath(x0, midY);
            for (int i = 1; i < len; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(len - 1), win = std::min(1.0f, std::min(u, 1.0f - u) * 12.0f);
                path.lineTo(x0 + u * w, midY - std::clamp(synthScopeBuf[static_cast<size_t>(trig + i)] * sc * win, -ampH, ampH));
            }
            g.setColour(theme.ink); g.strokePath(path, juce::PathStrokeType(1.35f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        } else { g.setColour(theme.inkMuted.withAlpha(0.35f)); g.drawLine(x0, midY, x0 + w, midY, 1.0f); }
    }

    const auto area = sweetMeterRect;
    const float gateDb = proc.rawParam(P::NoiseGateDb);
    g.setColour(theme.inkMuted); g.setFont(teMono(7.7f, false)); g.drawText("INPUT", area.getX() + 12, area.getY() + 6, 46, 13, juce::Justification::centredLeft);
    const juce::String gtStr = juce::String::formatted("gate %.0f", gateDb);
    const juce::Font fGate = teMono(7.6f, true);
    const int wGate = static_cast<int>(std::ceil(textW(fGate, gtStr)));
    g.setColour(theme.vermilion); g.setFont(fGate); g.drawText(gtStr, area.getRight() - 16 - wGate, area.getY() + 6, wGate + 2, 13, juce::Justification::centredRight);
    g.setColour(theme.inkMuted); g.setFont(teMono(7.6f, false));
    const juce::String dbTxt[2] = {juce::String::formatted("%.0f dB", shownMeterDb), "--"};
    g.drawText(dbTxt[static_cast<size_t>(shownMeterDb < -68.0f)], area.getX() + 58, area.getY() + 6, area.getWidth() - 78 - wGate, 13, juce::Justification::centredRight);

    sweetTubeRect = {static_cast<float>(area.getX() + 12), static_cast<float>(area.getY() + 27), static_cast<float>(area.getWidth() - 26), 4.0f};
    g.setColour(theme.grid); g.fillRoundedRectangle(sweetTubeRect, 2.0f);
    const float lvlN = std::clamp((smoothMeterDb + 75.0f) / 75.0f, 0.0f, 1.0f), gateN = std::clamp((gateDb + 75.0f) / 75.0f, 0.0f, 1.0f);
    if (lvlN > 0.008f) {
        const juce::Colour mCols[3] = {theme.inkMuted.withAlpha(0.55f), theme.sage, theme.vermilion};
        const bool clip = clipHoldTicks > 0 || smoothMeterDb > -2.5f;
        g.setColour(mCols[static_cast<size_t>(clip) * 2u + static_cast<size_t>(!clip && lvlN >= gateN)]);
        g.fillRoundedRectangle(sweetTubeRect.getX(), sweetTubeRect.getY(), std::max(3.0f, sweetTubeRect.getWidth() * lvlN), 4.0f, 2.0f);
    }
    const float gx = sweetTubeRect.getX() + gateN * sweetTubeRect.getWidth(), tw = 2.0f + 0.6f * static_cast<float>(draggingGate || hoveringGate);
    g.setColour(theme.vermilion); g.fillRoundedRectangle(gx - tw * 0.5f, sweetTubeRect.getCentreY() - 5.2f, tw, 10.4f, 1.0f);

    const int srcY = area.getY() + 44;
    const bool hasIn = tel.activeInputChannels > 0, isApp = fretmidi::standalone::isAvailable();
    g.setColour(pickCol(hasIn, theme.hairline, theme.sage)); g.fillEllipse(static_cast<float>(area.getX() + 13), static_cast<float>(srcY + 6), 4.8f, 4.8f);
    const juce::String appLbl[2] = {"no mic input", "audio input"};
    juce::String srcLbl = "daw bus (" + juce::String(std::max(1, tel.activeInputChannels)) + " ch)";
    if (isApp) { srcLbl = appLbl[static_cast<size_t>(hasIn)]; if (hasIn && cachedStandaloneBuf > 0) srcLbl += " (" + juce::String(cachedStandaloneBuf) + ")"; }
    g.setColour(pickCol(hasIn, theme.vermilion, theme.ink)); g.setFont(teMono(7.8f, !hasIn));
    g.drawText(srcLbl, area.getX() + 23, srcY, area.getWidth() - 37 - 46 * static_cast<int>(isApp), 17, juce::Justification::centredLeft, true);
}

void FretMIDIEditor::drawStage(juce::Graphics& g, juce::Rectangle<int> area) {
    juce::Graphics::ScopedSaveState ss(g);
    g.reduceClipRegion(area);
    stageTuningPillRect = {}; stageStringRects.fill({});
    static constexpr const char* kStageTitles[2] = {"STAGE", "VOCAL STAGE"};
    g.setColour(theme.inkMuted); g.setFont(teMono(7.7f, false));
    g.drawText(kStageTitles[static_cast<size_t>(cachedVocalMode)], area.getX() + 14, area.getY() + 6, 80, 13, juce::Justification::centredLeft);

    if (!cachedVocalMode) {
        const int tIdx = std::clamp(cachedTuningIdx, 0, 9);
        const bool isAlt = tIdx != 0;
        const auto pFont = teSans(8.8f, isAlt);
        stageTuningPillRect = {area.getX() + 14 + juce::roundToInt(textW(teMono(7.7f, false), "STAGE")) + 6, area.getY() + 5, std::max(44, juce::roundToInt(textW(pFont, kTuningPills[tIdx])) + 12), 15};
        const PillTone tTones[3] = {PillTone::Idle, PillTone::Hover, PillTone::Sage};
        drawPill(g, stageTuningPillRect.toFloat(), kTuningPills[tIdx], pFont, theme.pill(tTones[isAlt * 2u + (!isAlt) * static_cast<size_t>(hoveringTuningPill)]), 2.5f);
    }

    auto plot = juce::Rectangle<float>(static_cast<float>(area.getX() + 30), static_cast<float>(area.getY() + 25), static_cast<float>(area.getWidth() - 42), static_cast<float>(area.getHeight() - 34));
    drawPill(g, plot, {}, teMono(7.3f), theme.pill(PillTone::Oled), 2.5f);

    const float axL = plot.getX() + 4.0f, nowX = plot.getRight() - 8.0f, plotW = nowX - axL;
    const int ivs = 5 - static_cast<int>(cachedVocalMode);
    const float step = std::max(8.0f, std::floor((plot.getHeight() - 18.0f) / static_cast<float>(ivs))), spanTot = step * static_cast<float>(ivs);
    const float topY = std::round(plot.getCentreY() - spanTot * 0.5f) + 0.5f, botY = topY + spanTot;
    bool monoAsc = !cachedVocalMode;
    for (size_t s = 0; s < 5; ++s) monoAsc = monoAsc && (cachedOpenMidi[s + 1] > cachedOpenMidi[s]);
    const auto [mnIt, mxIt] = std::minmax_element(cachedOpenMidi.begin(), cachedOpenMidi.end());
    const float loMs[2] = {static_cast<float>(*mnIt), 36.f}, hiMs[2] = {static_cast<float>(*mxIt), 84.f};
    const float loM = loMs[static_cast<size_t>(cachedVocalMode)], hiM = hiMs[static_cast<size_t>(cachedVocalMode)];

    auto midiToY = [&](float m) -> float {
        if (!monoAsc) return std::clamp(botY - ((m - loM) / std::max(12.f, hiM - loM)) * spanTot, plot.getY() + 3.f, plot.getBottom() - 3.f);
        if (m <= loM) return std::min(plot.getBottom() - 3.f, botY + (loM - m) * (step / 5.f));
        if (m >= hiM) return topY - std::clamp((m - hiM) / 24.f, 0.f, 1.f) * (topY - (plot.getY() + 3.f));
        for (size_t s = 0; s < 5; ++s) {
            const float a = static_cast<float>(cachedOpenMidi[s]), b = static_cast<float>(cachedOpenMidi[s + 1]);
            if (m <= b) return (botY - static_cast<float>(s) * step) - ((m - a) / std::max(1.f, b - a)) * step;
        }
        return topY;
    };

    const juce::Colour strCols[3] = {theme.inkMuted, theme.sage, theme.ink};
    for (int s = 0; s <= ivs; ++s) {
        const float y = botY - static_cast<float>(s) * step;
        g.setColour(theme.oledGrid); g.drawLine(axL, y, nowX, y, 0.9f);
        if (cachedVocalMode) {
            g.setColour(theme.inkMuted); g.setFont(teMono(7.3f, false));
            g.drawText(kVocOcts[s], area.getX() + 6, juce::roundToInt(y - 6.0f), 21, 12, juce::Justification::centredRight);
        } else {
            const auto sr = juce::Rectangle<int>(area.getX() + 4, juce::roundToInt(y - 6.0f), 24, 12);
            stageStringRects[static_cast<size_t>(s)] = sr;
            const bool hov = hoveredStageString == s, alt = cachedOpenMidi[static_cast<size_t>(s)] != fretmidi::kTunings[0].openMidi[static_cast<size_t>(s)];
            if (hov) drawPill(g, sr.toFloat(), {}, teMono(7.3f), {theme.recessed, theme.hairline, theme.ink}, 2.0f);
            g.setColour(strCols[hov * 2u + (!hov) * static_cast<size_t>(alt)]); g.setFont(teMono(7.3f, hov || alt));
            g.drawText(midiName(cachedOpenMidi[static_cast<size_t>(s)]), sr.withTrimmedRight(1), juce::Justification::centredRight);
        }
    }

    int actNotes[6]{}, actCnt = 0;
    const FretMIDIProcessor::VoiceUI* leadV = nullptr;
    for (const auto& v : tel.voices) if (v.active) { if (!leadV) leadV = &v; actNotes[actCnt++] = voiceMidi(v); }

    bool drawn = false;
    {
        juce::Graphics::ScopedSaveState sp(g);
        g.reduceClipRegion(plot.reduced(1.0f).toNearestInt());
        const float dx = plotW / static_cast<float>(kRibbonFrames - 1);
        const int off0 = kRibbonFrames - ribbonCount;
        for (int f = 1; f < ribbonCount; ++f) {
            const auto& r0 = ribbonRing[static_cast<size_t>((ribbonHead - ribbonCount + f - 1 + kRibbonFrames * 2) % kRibbonFrames)];
            const auto& r1 = ribbonRing[static_cast<size_t>((ribbonHead - ribbonCount + f + kRibbonFrames * 2) % kRibbonFrames)];
            const float x0 = axL + static_cast<float>(off0 + f - 1) * dx, x1 = axL + static_cast<float>(off0 + f) * dx;
            const float hFade = std::clamp(static_cast<float>(f) / 36.0f, 0.0f, 1.0f), vFade = std::clamp(static_cast<float>(f) / 30.0f, 0.0f, 1.0f);
            for (int h1 = 0; h1 < r1.harmCount; ++h1) {
                const int hn = r1.harmNotes[static_cast<size_t>(h1)];
                if (std::find(r0.harmNotes.begin(), r0.harmNotes.begin() + r0.harmCount, hn) != r0.harmNotes.begin() + r0.harmCount) {
                    const float hy = midiToY(static_cast<float>(hn));
                    g.setColour(theme.sage.withAlpha(0.55f * hFade)); g.drawLine(x0, hy, x1, hy, 1.9f); drawn = true;
                }
            }
            for (size_t v = 0; v < fretmidi::MidiStateMachine::MAX_VOICES; ++v) {
                const auto &s0 = r0.voices[v], &s1 = r1.voices[v];
                if (!s0.active || !s1.active || std::abs(s1.contMidi - s0.contMidi) > 3.2f) continue;
                const juce::Colour col = pickCol(s1.latched, theme.ink.interpolatedWith(theme.vermilion, std::clamp((std::abs(s1.bendSemis) - 0.14f) / 1.06f, 0.0f, 1.0f)), theme.sage);
                g.setColour(col.withAlpha(0.92f * vFade)); g.drawLine(x0, midiToY(s0.contMidi), x1, midiToY(s1.contMidi), 2.0f); drawn = true;
            }
        }
        if (!drawn && actCnt == 0 && fretmidi::standalone::isAvailable() && tel.activeInputChannels == 0) {
            g.setColour(theme.vermilion); g.setFont(teMono(8.5f, true));
            g.drawText("no mic input - click setup", plot.toNearestInt(), juce::Justification::centred);
        }
        for (int h = 0; h < tel.harmCount; ++h) { g.setColour(theme.sage); g.fillEllipse(nowX - 2.4f, midiToY(static_cast<float>(tel.harmNotes[static_cast<size_t>(h)])) - 2.4f, 4.8f, 4.8f); }
        for (const auto& v : tel.voices) if (v.active) {
            const float vy = midiToY(static_cast<float>(voiceMidi(v)) + v.bendSemitones);
            g.setColour(pickCol(v.latched, theme.vermilion, theme.sage)); g.fillEllipse(nowX - 3.2f, vy - 3.2f, 6.4f, 6.4f);
            g.setColour(theme.panel); g.fillEllipse(nowX - 1.2f, vy - 1.2f, 2.4f, 2.4f);
        }
    }

    char chordBuf[16]{};
    if (actCnt >= 2 && fretmidi::detectChordText(actNotes, actCnt, chordBuf) && chordBuf[0] != '\0') {
        const juce::String cs(chordBuf); const juce::Font cf = teMono(8.2f, true);
        const int pxs[2] = {stageTuningPillRect.getRight() + 6, area.getX() + 56};
        drawPill(g, {static_cast<float>(pxs[static_cast<size_t>(stageTuningPillRect.isEmpty())]), static_cast<float>(area.getY() + 4), std::max(34.0f, textW(cf, cs) + 12.0f), 16.0f}, cs, cf, theme.pill(PillTone::SolidInk));
    } else if (cachedVocalMode && leadV) {
        const int cts = juce::roundToInt(leadV->bendSemitones * 100.0f);
        const PillTone vTones[2] = {PillTone::Vermilion, PillTone::Sage};
        drawPill(g, {static_cast<float>(area.getX() + 92), static_cast<float>(area.getY() + 4), 68.0f, 16.0f},
                 midiName(voiceMidi(*leadV)) + juce::String::formatted(" %+dct", cts), teMono(7.8f, true), theme.pill(vTones[static_cast<size_t>(std::abs(cts) <= 10)]));
    }
}

void FretMIDIEditor::drawMiniPiano(juce::Graphics& g, juce::Rectangle<int> area) {
    static constexpr uint16_t kBlackMask = 0b010101001010u;
    std::array<float, 128> vel{};
    std::array<uint8_t, 128> kind{};
    for (int i = 0; i < tel.harmCount; ++i) if (const int hn = tel.harmNotes[static_cast<size_t>(i)]; static_cast<unsigned>(hn) < 128u) kind[static_cast<size_t>(hn)] = 3u;
    for (const auto& v : tel.voices) if (v.active) {
        const auto n = static_cast<size_t>(std::clamp(voiceMidi(v), 0, 127));
        vel[n] = std::max(vel[n], std::clamp(v.velocity, 0.25f, 1.0f)); kind[n] = static_cast<uint8_t>(1u + static_cast<unsigned>(v.latched));
    }
    auto fr = area.toFloat();
    g.setColour(theme.keyWhite); g.fillRect(fr);
    const float x0 = fr.getX(), y0 = fr.getY(), keyH = fr.getHeight(), wkW = fr.getWidth() / 31.0f;
    const juce::Colour kFill[4] = {theme.keyBlack, theme.vermilion, theme.sage, theme.sage}, kWash[4] = {theme.keyWhite, theme.ink, theme.sage, theme.sage};
    int wIdx = 0;
    for (int m = 36; m <= 88; ++m) {
        if ((kBlackMask >> (m % 12)) & 1u) continue;
        const size_t mu = static_cast<size_t>(m);
        const uint8_t kd = kind[mu];
        juce::Rectangle<float> kr(x0 + static_cast<float>(wIdx++) * wkW, y0, wkW, keyH);
        if (kd != 0u) {
            g.setColour(kWash[kd].withAlpha(0.19f)); g.fillRect(kr);
            const float phs[2] = {std::max(4.0f, keyH * (0.20f + 0.35f * vel[mu])), 4.0f}, ph = phs[static_cast<size_t>(kd == 3u)];
            g.setColour(kFill[kd]); g.fillRect(kr.getX(), kr.getBottom() - ph, kr.getWidth(), ph);
        }
        if (m % 12 == 0) {
            const bool hot = vel[mu] > 0.0f;
            g.setColour(pickCol(hot, theme.inkMuted, theme.vermilion)); g.setFont(teMono(6.8f, m == 60 || hot));
            g.drawText(midiName(m), kr.toNearestInt().withTrimmedTop(static_cast<int>(keyH) - 10), juce::Justification::centred, false);
        }
    }
    g.setColour(theme.grid);
    for (int i = 1; i < 31; ++i) { const float vx = std::round(x0 + static_cast<float>(i) * wkW) + 0.5f; g.drawLine(vx, y0, vx, y0 + keyH, 0.85f); }
    wIdx = 0;
    for (int m = 36; m <= 88; ++m) {
        if (!((kBlackMask >> (m % 12)) & 1u)) { ++wIdx; continue; }
        g.setColour(kFill[kind[static_cast<size_t>(m)]]);
        g.fillRoundedRectangle(x0 + static_cast<float>(wIdx) * wkW - wkW * 0.30f, y0, wkW * 0.60f, keyH * 0.58f, 1.5f);
    }
}

void FretMIDIEditor::drawFretboard(juce::Graphics& g, juce::Rectangle<int> area) {
    g.setColour(theme.panel); g.fillRect(area);
    const int nutX = area.getX() + 16, rightX = area.getRight() - 16, top = area.getY() + 8, bot = area.getBottom() - 15, h = bot - top;
    const float fretW = static_cast<float>(rightX - nutX) / 20.0f;
    g.setColour(theme.ink); g.fillRect(static_cast<float>(nutX) - 1.2f, static_cast<float>(top), 2.4f, static_cast<float>(h));
    g.setColour(theme.oledGrid);
    for (int f = 1; f <= 20; ++f) { const float x = static_cast<float>(nutX) + static_cast<float>(f) * fretW; g.drawLine(x, static_cast<float>(top), x, static_cast<float>(bot), 0.9f); }
    for (int f : {3, 5, 7, 9, 12, 15, 17, 19}) {
        const float cx = static_cast<float>(nutX) + (static_cast<float>(f) - 0.5f) * fretW, cy = static_cast<float>(top) + static_cast<float>(h) * 0.5f;
        g.setColour(theme.hairline);
        if (f == 12) { g.fillEllipse(cx - 2.f, cy - 11.f, 4.f, 4.f); g.fillEllipse(cx - 2.f, cy + 7.f, 4.f, 4.f); }
        else g.fillEllipse(cx - 2.f, cy - 2.f, 4.f, 4.f);
        g.setColour(theme.inkMuted); g.setFont(teMono(7.2f, false)); g.drawText(juce::String(f), static_cast<int>(cx - 9.0f), bot + 1, 18, 12, juce::Justification::centred);
    }
    const auto placed = solveFingering(tel.voices, cachedOpenMidi.data(), 20, proc.rawParam(P::HexStringMpe) > 0.5f);
    std::array<const PlacedFretNote*, 6> strV{};
    for (const auto& pn : placed) strV[static_cast<size_t>(pn.strIdx)] = &pn;
    const PillStyle notePills[2] = {{theme.ink, theme.vermilion, theme.panel}, theme.pill(PillTone::SolidSage)};
    float strY[6]{};
    for (int s = 0; s < 6; ++s) {
        strY[s] = static_cast<float>(top) + 5.5f + static_cast<float>(5 - s) * (static_cast<float>(h - 11) / 5.0f);
        const auto* pn = strV[static_cast<size_t>(s)];
        g.setColour(pickCol(pn != nullptr, theme.ink.withAlpha(0.24f), pickCol(pn && pn->voice.latched, theme.vermilion, theme.sage)));
        g.drawLine(static_cast<float>(nutX), strY[s], static_cast<float>(rightX), strY[s], 0.75f + static_cast<float>(5 - s) * 0.17f + 0.35f * static_cast<float>(pn != nullptr));
    }
    for (const auto& pn : placed) {
        const float fOffs[2] = {(static_cast<float>(pn.fret) - 0.5f) * fretW, 11.0f}, cx = static_cast<float>(nutX) + fOffs[static_cast<size_t>(pn.fret == 0)];
        drawPill(g, {cx - 11.5f, strY[pn.strIdx] - 6.0f, 23.0f, 12.0f}, midiName(pn.voice.midiNote), teMono(7.1f, true), notePills[static_cast<size_t>(pn.voice.latched)], 6.0f);
    }
}

void FretMIDIEditor::drawProTuner(juce::Graphics& g, juce::Rectangle<int> area) {
    juce::Graphics::ScopedSaveState ss(g);
    g.reduceClipRegion(area);
    const bool det = tel.tuner.detected, ok = det && std::abs(tel.tuner.cents) <= 3.0f;
    const size_t stIdx = static_cast<size_t>(det) * (1u + static_cast<size_t>(ok));
    const juce::Colour stCols[3] = {theme.inkMuted, theme.vermilion, theme.sage}, bigCols[3] = {theme.inkMuted.withAlpha(0.45f), theme.ink, theme.sage}, col = stCols[stIdx];

    g.setColour(theme.inkMuted); g.setFont(teMono(7.7f, true)); g.drawText("STROBE TUNER  |  A4 = 440 HZ", area.getX() + 14, area.getY() + 6, 190, 13, juce::Justification::centredLeft);
    g.setColour(theme.vermilion); g.drawText("MIDI MUTED", area.getRight() - 94, area.getY() + 6, 80, 13, juce::Justification::centredRight);

    const int cx = area.getCentreX();
    const juce::String bigTxt[2] = {"--", midiName(tel.tuner.midiNote)};
    g.setColour(bigCols[stIdx]); g.setFont(teSans(29.0f, true)); g.drawText(bigTxt[static_cast<size_t>(det)], cx - 60, area.getY() + 19, 120, 34, juce::Justification::centred);

    const juce::Font subF[2] = {teSans(10.5f, false), teMono(8.2f, true)};
    static constexpr const char* kPrompts[2] = {"pluck any open string...", "sing a steady note..."};
    const juce::String okSuf[2] = {juce::String::formatted("%+.1f CT", tel.tuner.cents), "IN TUNE"};
    const juce::String subs[2] = {kPrompts[static_cast<size_t>(cachedVocalMode)], juce::String::formatted("%.1f HZ  ", tel.tuner.freqHz) + okSuf[static_cast<size_t>(ok)]};
    g.setColour(col); g.setFont(subF[static_cast<size_t>(det)]); g.drawText(subs[static_cast<size_t>(det)], cx - 105, area.getY() + 53, 210, 14, juce::Justification::centred);

    const float sx0 = static_cast<float>(area.getX() + 34), sx1 = static_cast<float>(area.getRight() - 34), sw = sx1 - sx0, smid = 0.5f * (sx0 + sx1), sy = static_cast<float>(area.getY() + 81);
    const float sweetH = (3.5f / 50.0f) * (sw * 0.5f);
    g.setColour(theme.sage.withAlpha(0.12f + 0.13f * static_cast<float>(ok))); g.fillRoundedRectangle(smid - sweetH, sy - 6.0f, sweetH * 2.0f, 12.0f, 3.0f);
    g.setColour(theme.hairline); g.drawLine(sx0, sy, sx1, sy, 1.0f);
    for (int tv : {-50, -25, -10, 0, 10, 25, 50}) {
        const bool z = (tv == 0);
        const float tx = smid + (static_cast<float>(tv) / 50.0f) * (sw * 0.5f), hh = 3.5f + 2.5f * static_cast<float>(z);
        g.setColour(pickCol(z, theme.inkMuted, theme.sage)); g.drawLine(tx, sy - hh, tx, sy + hh, 0.9f + 0.5f * static_cast<float>(z));
        g.setFont(teMono(7.0f, z));
        const juce::String tLbl[2] = {juce::String::formatted("%+d", tv), "0"};
        g.drawText(tLbl[static_cast<size_t>(z)], static_cast<int>(tx - 13.f), static_cast<int>(sy + 7.f), 26, 10, juce::Justification::centred);
    }
    if (det) {
        const float nx = smid + std::clamp(tel.tuner.cents / 50.0f, -1.0f, 1.0f) * (sw * 0.5f);
        juce::Path nd; nd.startNewSubPath(nx, sy - 7.5f); nd.lineTo(nx + 4.2f, sy); nd.lineTo(nx, sy + 7.5f); nd.lineTo(nx - 4.2f, sy); nd.closeSubPath();
        g.setColour(col); g.fillPath(nd);
    }

    tunerStringRects.fill({});
    const int nItems = 6 - static_cast<int>(cachedVocalMode);
    int nearIdx = -1, bestD = 3;
    if (det && cachedVocalMode) nearIdx = std::clamp((tel.tuner.midiNote - 36) / 12, 0, 4);
    else if (det) for (int s = 0; s < 6; ++s) if (const int d = std::abs(tel.tuner.midiNote - cachedOpenMidi[static_cast<size_t>(s)]); d < bestD) { bestD = d; nearIdx = s; }

    const PillTone pTones[4] = {PillTone::Idle, PillTone::Hover, PillTone::Vermilion, PillTone::Sage};
    const int rowX = cx - (nItems * 44 + (nItems - 1) * 5) / 2, rowY = area.getBottom() - 22;
    for (int i = 0; i < nItems; ++i) {
        auto cr = juce::Rectangle<float>(static_cast<float>(rowX + i * 49), static_cast<float>(rowY), 44.0f, 16.0f);
        if (!cachedVocalMode) tunerStringRects[static_cast<size_t>(i)] = cr.toNearestInt();
        const bool isT = (i == nearIdx), hov = !cachedVocalMode && hoveredStageString == i;
        const juce::String lbls[2] = {midiName(cachedOpenMidi[static_cast<size_t>(i)]), kVocOcts[std::min(4, i)]};
        drawPill(g, cr, lbls[static_cast<size_t>(cachedVocalMode)], teMono(7.8f, isT || hov), theme.pill(pTones[isT * (2u + static_cast<size_t>(ok)) + (!isT) * static_cast<size_t>(hov)]));
    }
}

void FretMIDIEditor::drawLearnWizard(juce::Graphics& g, juce::Rectangle<int> area) {
    juce::Graphics::ScopedSaveState ss(g);
    g.reduceClipRegion(area);
    const int curS = std::clamp(cachedLearn.currentString, 0, 5), cardW = (area.getWidth() - 58) / 6;
    const bool cap = cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::Capturing, cool = cachedLearn.state == fretmidi::GuitarFingerprintWizard::State::NextCooldown;

    g.setColour(theme.vermilion); g.setFont(teMono(8.0f, true)); g.drawText("CALIBRATE PICKUP", area.getX() + 14, area.getY() + 6, 120, 14, juce::Justification::centredLeft);
    g.setColour(theme.inkMuted); g.setFont(teMono(7.5f, false)); g.drawText("5S PROFILE  |  MIDI MUTED", area.getX() + 136, area.getY() + 6, 180, 14, juce::Justification::centredLeft);

    static constexpr PillTone kCardTones[3] = {PillTone::Idle, PillTone::Vermilion, PillTone::Sage};
    const juce::Colour kCardFg[3] = {theme.inkMuted, theme.ink, theme.sage};
    static constexpr const char* kWaitDone[2] = {"WAIT", "DONE"};
    for (int s = 0; s < 6; ++s) {
        const bool done = ((cachedLearn.capturedMask >> s) & 1) != 0, isCur = (s == curS) && !done;
        const size_t stIdx = done * 2u + (!done) * static_cast<size_t>(isCur);
        auto cr = juce::Rectangle<float>(static_cast<float>(area.getX() + 14 + s * (cardW + 6)), static_cast<float>(area.getY() + 26), static_cast<float>(cardW), 60.0f);
        drawPill(g, cr, {}, teSans(15.0f, true), theme.pill(kCardTones[stIdx]), 3.5f);
        g.setColour(kCardFg[stIdx]); g.setFont(teSans(15.0f, true));
        g.drawText(midiName(cachedOpenMidi[static_cast<size_t>(s)]), cr.toNearestInt().withHeight(30).translated(0, 6), juce::Justification::centred);
        if (isCur) drawProgBar(g, {cr.getX() + 7.0f, cr.getBottom() - 13.0f, cr.getWidth() - 14.0f, 4.0f}, static_cast<float>(cap) * cachedLearn.progress, theme.grid, theme.vermilion);
        else {
            g.setColour(pickCol(done, theme.inkMuted.withAlpha(0.6f), theme.sage)); g.setFont(teMono(7.1f + 0.2f * static_cast<float>(done), done));
            g.drawText(kWaitDone[static_cast<size_t>(done)], cr.toNearestInt().withTrimmedTop(38), juce::Justification::centred);
        }
    }
    const juce::String sn = midiName(cachedOpenMidi[static_cast<size_t>(curS)]);
    const juce::String msgs[3] = {"Step " + juce::String(curS + 1) + " of 6: pluck open " + sn + " once", "Hold open " + sn + " ringing cleanly...", "Let string quiet slightly, then pluck next string..."};
    g.setColour(theme.ink); g.setFont(teMedium(10.5f));
    g.drawText(msgs[cool * 2u + (!cool) * static_cast<size_t>(cap)], area.getX() + 14, area.getBottom() - 43, area.getWidth() - 28, 16, juce::Justification::centredLeft);
    const juce::String hear[2] = {"saved automatically across sessions", "hearing " + midiName(cachedLearn.detectedMidi)};
    g.setColour(theme.inkMuted); g.setFont(teMono(7.4f, false));
    g.drawText(hear[static_cast<size_t>(cachedLearn.hasDetectedPitch)], area.getX() + 14, area.getBottom() - 24, area.getWidth() - 28, 13, juce::Justification::centredLeft);
}

void FretMIDIEditor::drawCalBanner(juce::Graphics& g, juce::Rectangle<int> area) {
    const size_t phA = static_cast<size_t>(cachedCal.phase == fretmidi::AutoCalibrator::Phase::NoiseFloor);
    const juce::Colour col = pickCol(phA != 0u, theme.vermilion, theme.sage);
    static constexpr const char* kMsgs[2] = {"LEVELS 2/2: PLAY A FIRM CHORD & SOFT NOTE", "LEVELS 1/2: HANDS OFF STRINGS"};
    auto r = area.toFloat();
    drawPill(g, r, {}, teMono(7.6f, true), {theme.panel, col, col}, 3.5f);
    g.drawText(kMsgs[phA], area.getX() + 8, area.getY() + 3, area.getWidth() - 68, 12, juce::Justification::centredLeft);
    g.setColour(theme.ink); g.drawText(juce::String::formatted("%.1f dB", cachedCal.liveRawDb), area.getRight() - 58, area.getY() + 3, 50, 12, juce::Justification::centredRight);
    drawProgBar(g, {r.getX() + 8.0f, r.getBottom() - 9.0f, r.getWidth() - 16.0f, 4.0f}, cachedCal.totalProgress, theme.grid, col);
}

void FretMIDIEditor::drawSettingsBackdrop(juce::Graphics& g, juce::Rectangle<int> area) {
    const int y0 = area.getY();
    g.setColour(theme.grid);
    g.drawVerticalLine(231, static_cast<float>(lowerTopY), static_cast<float>(getHeight()));
    g.drawVerticalLine(457, static_cast<float>(lowerTopY), static_cast<float>(getHeight()));
    static constexpr struct { int x, dy, w; const char* t; } kHdrs[] = {
        {14, 0, 120, "INPUT PROFILE"}, {14, 39, 120, "SENSITIVITY"}, {14, 76, 140, "ACOUSTIC SAFETY"},
        {14, 115, 140, "ENGINE LATENCY"}, {14, 154, 140, "OCTAVE TRANSPOSE"}, {14, 193, 140, "VELOCITY CURVE"},
        {240, 0, 100, "PLAY MODE"}, {347, 0, 100, "TUNING"}, {240, 45, 100, "NECK SPLIT"}, {347, 45, 100, "BEND STYLE"},
        {240, 90, 100, "BEND RANGE"}, {347, 90, 100, "STABILITY"}, {240, 135, 100, "SCALE LOCK"}, {347, 135, 100, "SCALE KEY"},
        {240, 180, 100, "MPE PRESSURE"}, {347, 180, 100, "SUB-BASS"}, {466, 46, 180, "MPE & EXPRESSION"}, {466, 118, 180, "HEX STRING MATRIX"}};
    g.setColour(theme.inkMuted); g.setFont(teMono(7.6f, true));
    for (const auto& h : kHdrs) g.drawText(h.t, h.x, y0 + h.dy, h.w, 12, juce::Justification::centredLeft);
    if (fretmidi::standalone::isAvailable()) {
        g.drawText("MIDI CH", 466, y0, 58, 12, juce::Justification::centredLeft);
        g.drawText("IN CH", 530, y0, 62, 12, juce::Justification::centredLeft);
        g.drawText("DEVICE", 598, y0, 66, 12, juce::Justification::centredLeft);
    } else {
        g.drawText("MIDI CHANNEL", 466, y0, 96, 12, juce::Justification::centredLeft);
        g.drawText("INPUT CH", 569, y0, 96, 12, juce::Justification::centredLeft);
    }
    g.setColour(theme.ink); g.setFont(teMono(7.8f, true));
    g.drawText(juce::String(juce::roundToInt(proc.rawParam(P::Sensitivity) * 100.0f)) + "%", 174, y0 + 39, 48, 12, juce::Justification::centredRight);
    static constexpr const char* kPortLbl[2] = {"vst3 midi", "coremidi mpe out"};
    g.setColour(theme.inkMuted); g.setFont(teMono(7.5f, false));
    g.drawText(juce::String(kPortLbl[static_cast<size_t>(proc.isVirtualMidiActive())]) + juce::String::formatted("  |  %.0f%% cpu", tel.cpuPercent), 466, area.getBottom() - 12, 200, 12, juce::Justification::centredLeft);
}

void FretMIDIEditor::randomizeSoundscape() {
    auto& rng = juce::Random::getSystemRandom();
    auto rr = [&rng](float lo, float hi) { return std::round((lo + rng.nextFloat() * (hi - lo)) * 100.0f) * 0.01f; };
    std::array<int, 5> ord{{0, 1, 2, 3, 4}};
    for (int i = 4; i > 0; --i) std::swap(ord[static_cast<size_t>(i)], ord[static_cast<size_t>(rng.nextInt(i + 1))]);
    const float rC = rng.nextFloat(), qr = rng.nextFloat();
    const int cnt = 1 + static_cast<int>(rC >= 0.34f) + static_cast<int>(rC >= 0.84f);
    uint32_t mask = 0u;
    for (int k = 0; k < cnt; ++k) mask |= (1u << static_cast<unsigned>(ord[static_cast<size_t>(k)]));
    if (mask == cachedSynthMask) mask ^= (1u << static_cast<unsigned>(ord[static_cast<size_t>(cnt % 5)]));
    if (mask == 0u) mask = 1u << static_cast<unsigned>(ord[0]);
    for (size_t i = 0; i < 5; ++i) proc.setPlainParam(paramAt(P::SynthMkgee, i), static_cast<float>((mask >> i) & 1u));
    proc.setPlainParam(P::PitchQuantize, static_cast<float>(static_cast<int>(qr >= 0.46f) + static_cast<int>(qr >= 0.86f)));

    static constexpr struct { P id; float prob, lo, hi, off; } kRandFx[] = {
        {P::SynthMix, 1.0f, 0.90f, 1.00f, 1.0f}, {P::SynthWarp, 0.78f, 0.18f, 0.82f, 0.0f}, {P::SynthWarpRate, 1.0f, 0.20f, 0.78f, 0.35f},
        {P::SynthTone, 0.82f, 0.36f, 0.90f, 1.0f}, {P::SynthRes, 1.0f, 0.10f, 0.44f, 0.2f}, {P::SynthShimmer, 0.68f, 0.12f, 0.74f, 0.0f},
        {P::SynthShimmerColor, 1.0f, 0.25f, 0.85f, 0.5f}, {P::SynthDrive, 0.72f, 0.12f, 0.66f, 0.0f}, {P::SynthDriveBias, 1.0f, 0.20f, 0.72f, 0.3f},
        {P::SynthDelay, 0.70f, 0.14f, 0.60f, 0.0f}, {P::SynthDelayTime, 1.0f, 0.20f, 0.82f, 0.45f}, {P::SynthSpace, 0.86f, 0.22f, 0.82f, 0.0f},
        {P::SynthReverbTone, 1.0f, 0.30f, 0.80f, 0.5f}, {P::SynthSplicer, 0.42f, 0.62f, 0.94f, 0.0f}, {P::SynthGlide, 0.28f, 0.20f, 0.58f, 0.0f}};
    for (const auto& r : kRandFx) { const float vals[2] = {r.off, rr(r.lo, r.hi)}; proc.setPlainParam(r.id, vals[static_cast<size_t>(rng.nextFloat() < r.prob)]); }
    if (proc.rawParam(P::SynthWarp) <= 0.f && proc.rawParam(P::SynthSpace) <= 0.f) { proc.setPlainParam(P::SynthWarp, rr(0.32f, 0.64f)); proc.setPlainParam(P::SynthSpace, rr(0.38f, 0.68f)); }
    proc.setPlainParam(P::SynthSplicerMode, static_cast<float>(rng.nextInt(5)));
    const float swVals[2] = {0.f, rr(0.24f, 0.68f)};
    proc.setPlainParam(P::SynthSwell, swVals[static_cast<size_t>(proc.rawParam(P::SynthSplicer) <= 0.f && rng.nextFloat() < 0.36f)]);

    static constexpr int kVocHarm[6] = {0, 9, 10, 3, 7, 5}, kGtrHarm[9] = {0, 0, 1, 2, 3, 4, 5, 6, 7};
    const int hms[2] = {kGtrHarm[rng.nextInt(9)], kVocHarm[rng.nextInt(6)]}, hm = hms[static_cast<size_t>(cachedVocalMode)];
    proc.setPlainParam(P::HarmMode, static_cast<float>(hm));
    proc.setPlainParam(P::HarmIntervals, static_cast<float>(fretmidi::MidiHarmonizer::presetToIntervals(static_cast<fretmidi::MidiHarmonizer::Mode>(hm))));
    proc.setPlainParam(P::HarmSnap, 1.0f); proc.setPlainParam(P::HarmMix, rr(0.52f, 0.84f));
    proc.clearActiveUserPresetIndex(); patchSel = fretmidi::RandomPatch{false};
    syncControls(true); repaint();
}

void FretMIDIEditor::resized() {
    frontPane.setBounds(getLocalBounds()); setupPane.setBounds(getLocalBounds());
    inputModeCells[0].setBounds(68, 8, 46, 22); inputModeCells[1].setBounds(114, 8, 44, 22);
    presetBar.setBounds(215, 8, 204, 22); randomButton.setBounds(423, 8, 42, 22);
    settingsButton.setBounds(590, 8, 48, 22); themeButton.setBounds(644, 8, 22, 22);

    stageGlassRect = {0, 38, kEditorWidth, 138}; heroCanvasRect = {0, 38, 456, 138};
    voicesCanvasRect = {456, 38, 224, 65}; sweetMeterRect = {456, 103, 224, 73};
    int rx = heroCanvasRect.getRight() - 12;
    recButton.setBounds(rx - 42, 42, 42, 18); rx -= 46;
    if (saveMidiButton.isVisible()) { saveMidiButton.setBounds(rx - 38, 42, 38, 18); rx -= 42; }
    detectedKeyButton.setBounds(rx - 78, 42, 78, 18);
    learnSkipButton.setBounds(heroCanvasRect.getRight() - 96, 42, 40, 18);
    learnResetButton.setBounds(heroCanvasRect.getRight() - 52, 42, 40, 18);
    audioSetupButton.setBounds(kEditorWidth - 58, sweetMeterRect.getY() + 44, 44, 17);

    pianoRect = {0, stageGlassRect.getBottom(), kEditorWidth, 34 * static_cast<int>(showPiano)};
    utilityStripRect = {0, pianoRect.getBottom(), kEditorWidth, 24};
    static constexpr int kUtilX[7] = {370, 406, 442, 476, 518, 569, 616}, kUtilW[7] = {34, 34, 32, 40, 48, 44, 50};
    for (size_t i = 0; i < 7; ++i) utilBtns[i].setBounds(kUtilX[i], utilityStripRect.getY() + 3, kUtilW[i], 18);
    fretboardRect = {0, utilityStripRect.getBottom(), kEditorWidth, 96 * static_cast<int>(showFretboard)};
    lowerTopY = fretboardRect.getBottom();

    auto placeSeg = [](auto& arr, int x, int y, int w, int h) {
        const int n = static_cast<int>(arr.size());
        for (int i = 0, cur = x; i < n; ++i) { const int nx = x + ((i + 1) * w) / n; arr[static_cast<size_t>(i)].setBounds(cur, y, nx - cur, h); cur = nx; }
    };
    voicesCardRect = {0, lowerTopY, 340, 98}; harmCardRect = {340, lowerTopY, 340, 98};
    for (size_t i = 0; i < 5; ++i) voiceToggles[i].setBounds(14 + static_cast<int>(i) * 63, lowerTopY + 25, 60, 21);
    placeSeg(quantCells, 76, lowerTopY + 51, 250, 19); placeSeg(frontOctaveCells, 76, lowerTopY + 73, 250, 19);
    harmCombos[0].setBounds(354, lowerTopY + 25, 104, 21); harmCombos[1].setBounds(462, lowerTopY + 25, 48, 21);
    harmCombos[2].setBounds(514, lowerTopY + 25, 94, 21); harmSnapButton.setBounds(612, lowerTopY + 25, 54, 21);
    static constexpr int kCO[5] = {0, 62, 125, 187, 250}, kCW[5] = {62, 63, 62, 63, 62};
    for (size_t i = 0; i < 10; ++i) harmIntervalCells[i].setBounds(354 + kCO[i % 5], lowerTopY + 52 + static_cast<int>(i / 5) * 20, kCW[i % 5], 20);

    const int lvlTop = voicesCardRect.getBottom(), lvlR0 = lvlTop + 23;
    levelsCardRect = {0, lvlTop, 340, 110}; playCardRect = {340, lvlTop, 340, 110};
    for (size_t r = 0; r < 4; ++r) faders[r]->setBounds(76, lvlR0 + static_cast<int>(r) * 21, 250, 18);
    bypassLeftBtns[0].setBounds(14, lvlR0 + 21, 58, 18);
    placeSeg(playModeCells, 416, lvlR0, 250, 18);
    for (size_t r = 0; r < 3; ++r) faders[4 + r]->setBounds(416, lvlR0 + static_cast<int>(r + 1) * 21, 250, 18);
    bypassLeftBtns[1].setBounds(354, lvlR0 + 21, 58, 18); bypassLeftBtns[2].setBounds(354, lvlR0 + 42, 58, 18);

    const int rackY = levelsCardRect.getBottom(), fxR0 = rackY + 23;
    fxRackRect = {0, rackY, kEditorWidth, 110};
    for (size_t i = 0; i < 7; ++i) {
        const int col = static_cast<int>(i >= 4), row = static_cast<int>(i) - col * 4;
        fxToggleButtons[i].setBounds(14 + col * 340, fxR0 + row * 21, 58, 18);
        faders[7 + i]->setBounds(76 + col * 340, fxR0 + row * 21, 250, 18);
    }
    placeSeg(splicerPulseCells, 416, fxR0 + 63, 250, 18);

    settingsAreaRect = {14, lowerTopY + 8, kEditorWidth - 28, 228};
    const int y0 = settingsAreaRect.getY(), app = static_cast<int>(fretmidi::standalone::isAvailable());
    placeSeg(profileCells, 14, y0 + 14, 208, 20); sensitivitySlider.setBounds(14, y0 + 53, 208, 18);
    speakerSafeButton.setBounds(14, y0 + 90, 136, 20); panicButton.setBounds(154, y0 + 90, 68, 20);
    liveModeButton.setBounds(14, y0 + 129, 46, 20); studioModeButton.setBounds(63, y0 + 129, 48, 20);
    autoLevelsButton.setBounds(114, y0 + 129, 54, 20); settingsLearnButton.setBounds(171, y0 + 129, 51, 20);
    placeSeg(octaveCells, 14, y0 + 168, 208, 20); placeSeg(velocityCells, 14, y0 + 207, 208, 20);
    for (size_t i = 0; i < 9; ++i) setCombos[i].setBounds(240 + static_cast<int>(i & 1) * 107, y0 + 14 + static_cast<int>(i / 2) * 45, 101, 20);
    bassOctButton.setBounds(347, y0 + 194, 101, 20);
    setCombos[9].setBounds(466, y0 + 14, 97 - 37 * app, 20); setCombos[10].setBounds(569 - 39 * app, y0 + 14, 97 - 33 * app, 20);
    setupAudioDeviceButton.setBounds(598, y0 + 14, 68, 20);
    mpeChecks[0].setBounds(466, y0 + 61, 98, 18); mpeChecks[1].setBounds(568, y0 + 61, 98, 18);
    mpeChecks[2].setBounds(466, y0 + 84, 98, 18); bassPadSplitButton.setBounds(568, y0 + 83, 98, 20);
    for (size_t s = 0; s < 6; ++s) stringModeCells[s].setBounds(466 + static_cast<int>(s % 3) * 68, y0 + 133 + static_cast<int>(s / 3) * 24, 64, 20);
}

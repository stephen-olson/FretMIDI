#pragma once

#include "PluginProcessor.h"
#include <JuceHeader.h>
#include <array>
#include <functional>
#include <memory>
#include <vector>

enum class BtnKind : uint8_t { Hairline, TextLink, Voice, FxToggle, SegCell, Util };
enum class BtnAcc : uint8_t { Ink = 0, Sage = 1, Vermilion = 2, Muted = 3 };
enum class PillTone : uint8_t { Idle = 0, Hover = 1, Sage = 2, Vermilion = 3, SolidInk = 4, SolidSage = 5, Oled = 6 };
struct PillStyle { juce::Colour bg, border, fg; };

struct EditorialTheme {
    bool dark{false};
    juce::Colour bg, bay, panel, recessed, ink, inkMuted, hairline, grid, oledBorder, oledGrid;
    juce::Colour sage, sageWash, vermilion, vermilionWash, keyWhite, keyBlack, thumbFill;
    std::array<juce::Colour, 4> accents{}, washes{};
    std::array<std::array<juce::Colour, 2>, 2> idleBg{};
    std::array<juce::Colour, 2> idleBorder{}, idleText{};
    std::array<PillStyle, 7> pills{};
    juce::Colour acc(BtnAcc a) const noexcept { return accents[static_cast<size_t>(a)]; }
    juce::Colour wash(BtnAcc a) const noexcept { return washes[static_cast<size_t>(a)]; }
    const PillStyle& pill(PillTone t) const noexcept { return pills[static_cast<size_t>(t)]; }
    static EditorialTheme make(bool darkMode);
};

struct StyledBtn : juce::TextButton {
    BtnKind kind{BtnKind::Hairline};
    BtnAcc acc{BtnAcc::Ink};
    uint8_t corners{15};
    float pt{8.1f};
    bool mono{true}, outlined{false}, dot{false};
    StyledBtn() = default;
    explicit StyledBtn(const juce::String& t, BtnKind k = BtnKind::Hairline, BtnAcc a = BtnAcc::Ink, float fontPt = 8.1f)
        : juce::TextButton(t), kind(k), acc(a), pt(fontPt) {}
};

class FretMIDILookAndFeel : public juce::LookAndFeel_V4 {
public:
    FretMIDILookAndFeel();
    void setTheme(const EditorialTheme& t);
    void drawLinearSlider(juce::Graphics&, int, int, int, int, float, float, float, juce::Slider::SliderStyle, juce::Slider&) override;
    int getSliderThumbRadius(juce::Slider&) override { return 0; }
    void drawComboBox(juce::Graphics&, int, int, bool, int, int, int, int, juce::ComboBox&) override;
    void positionComboBoxText(juce::ComboBox&, juce::Label&) override;
    void drawPopupMenuBackground(juce::Graphics&, int, int) override;
    void drawPopupMenuItem(juce::Graphics&, const juce::Rectangle<int>&, bool, bool, bool, bool, bool,
                           const juce::String&, const juce::String&, const juce::Drawable*, const juce::Colour*) override;
    void drawToggleButton(juce::Graphics&, juce::ToggleButton&, bool, bool) override;
    void drawButtonBackground(juce::Graphics&, juce::Button&, const juce::Colour&, bool, bool) override;
    void drawButtonText(juce::Graphics&, juce::TextButton&, bool, bool) override;
    juce::Font getTextButtonFont(juce::TextButton&, int buttonHeight) override;
    juce::Font getComboBoxFont(juce::ComboBox&) override;
private:
    EditorialTheme theme;
};

class StudioRibbonFader : public juce::Slider {
public:
    enum class Fmt : uint8_t { GainDb, DrySafePct, Pct, PctOff, PctOpen };
    StudioRibbonFader(const EditorialTheme& t, BtnAcc acc, Fmt f, const bool* spkSafe = nullptr, bool bipolar = false, bool bypassMax = false);
    void paint(juce::Graphics& g) override;
    void mouseDown(const juce::MouseEvent& e) override;
    void mouseDrag(const juce::MouseEvent& e) override;
    void mouseUp(const juce::MouseEvent& e) override;
private:
    juce::Rectangle<float> getTrackBounds() const;
    void applyMouseX(float mx);
    const EditorialTheme& theme;
    BtnAcc accKind; Fmt fmt; const bool* safePtr{nullptr};
    bool isBipolar{false}, maxIsBypass{false}, draggingTrack{false};
};

class PresetBarComponent : public juce::Component, public juce::SettableTooltipClient {
public:
    PresetBarComponent(const EditorialTheme& t, FretMIDIProcessor& p, std::function<void(int)> selF, std::function<void(int)> selU, std::function<void()> saveU, std::function<void(int)> delU);
    void setState(const fretmidi::PatchSelection& sel, bool midiOnlyFallback);
    void paint(juce::Graphics& g) override;
    void mouseMove(const juce::MouseEvent& e) override;
    void mouseExit(const juce::MouseEvent& e) override;
    void mouseUp(const juce::MouseEvent& e) override;
private:
    struct PatchBadge { juce::Colour col; juce::String idx, name; int curPos{0}, actUser{-1}; bool isRand{false}; };
    PatchBadge resolveBadge() const;
    const EditorialTheme& theme; FretMIDIProcessor& proc;
    std::function<void(int)> onSelect, onSelectUser, onDeleteUser; std::function<void()> onSaveUser;
    fretmidi::PatchSelection patchSel{fretmidi::FactoryPatch{0, false}};
    bool midiOnly{false}; int hoverZone{0};
};

class VectorIconButton : public juce::Button {
public:
    enum class Kind : uint8_t { RecDot, SaveMidi, ThemeHalfMoon };
    VectorIconButton(const EditorialTheme& t, Kind k, const juce::String& name);
    void setActiveState(bool active, int badgeNumber = 0);
    void paintButton(juce::Graphics& g, bool isHighlighted, bool isDown) override;
    void mouseDrag(const juce::MouseEvent& e) override;
    std::function<void()> onDragOut;
private:
    const EditorialTheme& theme; Kind iconKind;
    bool activeFlag{false}, dragStarted{false}; int badgeCount{0};
};

class FretMIDIEditor : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit FretMIDIEditor(FretMIDIProcessor& processor);
    ~FretMIDIEditor() override;
    void paint(juce::Graphics& g) override;
    void resized() override;
    void parentHierarchyChanged() override;
    void mouseMove(const juce::MouseEvent& e) override;
    void mouseDown(const juce::MouseEvent& e) override;
    void mouseDrag(const juce::MouseEvent& e) override;
    void mouseUp(const juce::MouseEvent& e) override;
    void mouseDoubleClick(const juce::MouseEvent& e) override;
    void mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;
    void syncForSnapshot(bool expandAdvanced);
    void setSnapshotView(bool darkMode, bool pianoOpen, bool fretboardOpen, bool settingsOpen);
private:
    static constexpr int kRibbonFrames = 240;
    static constexpr size_t kNumFaders = 14;
    struct RibbonVoice { bool active{false}, latched{false}; float contMidi{0.f}, bendSemis{0.f}; };
    struct RibbonFrame { std::array<RibbonVoice, fretmidi::MidiStateMachine::MAX_VOICES> voices{}; std::array<int, fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES> harmNotes{}; int harmCount{0}; };

    void timerCallback() override;
    void pushRibbonFrame(); void applyTheme(); void updateWindowGeometry(); void syncControls(bool resetPatchBaseline = false); void randomizeSoundscape();
    void toggleBypassParam(fretmidi::ParamId id, float& saved, float minR, float maxR, bool bypassAtOne = false);
    std::array<int, 6> resolveOpenMidi() const;
    void applyCustomOpenString(int strIdx, int newMidi); void applyTuningPreset(int presetIdx); void showStringTuningMenu(int focusStr);
    void applyGateFromMeterX(float mouseX); int hitStageString(juce::Point<int> pt) const;
    void drawStage(juce::Graphics& g, juce::Rectangle<int> area); void drawWaveAndMeter(juce::Graphics& g);
    void drawMiniPiano(juce::Graphics& g, juce::Rectangle<int> area); void drawFretboard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawProTuner(juce::Graphics& g, juce::Rectangle<int> area); void drawLearnWizard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawCalBanner(juce::Graphics& g, juce::Rectangle<int> area); void drawSettingsBackdrop(juce::Graphics& g, juce::Rectangle<int> area);

    FretMIDIProcessor& proc; juce::AudioProcessorValueTreeState& apvts;
    EditorialTheme theme; FretMIDILookAndFeel lnf; juce::Component frontPane, setupPane;
    bool darkMode{false}, showPiano{false}, showFretboard{false}, showSettings{false};
    fretmidi::PatchSelection patchSel{fretmidi::FactoryPatch{0, false}};
    uint32_t presetBaselineMask{0u}; int presetBaselineHarm{0};

    std::array<StyledBtn, 2> inputModeCells;
    PresetBarComponent presetBar;
    StyledBtn randomButton{"rand", BtnKind::TextLink, BtnAcc::Ink, 8.1f}, settingsButton{"setup", BtnKind::TextLink, BtnAcc::Ink, 8.3f};
    VectorIconButton recButton, saveMidiButton, themeButton;

    std::array<std::unique_ptr<StudioRibbonFader>, kNumFaders> faders{};
    std::array<StyledBtn, 3> bypassLeftBtns{StyledBtn{"dry", BtnKind::FxToggle, BtnAcc::Sage, 8.0f}, StyledBtn{"swell", BtnKind::FxToggle, BtnAcc::Sage, 8.0f}, StyledBtn{"glide", BtnKind::FxToggle, BtnAcc::Sage, 8.0f}};
    std::array<float, 3> bypassLeftSaved{{0.45f, 0.48f, 0.38f}};
    std::array<StyledBtn, 3> playModeCells, quantCells, profileCells;
    std::array<StyledBtn, 7> utilBtns{
        StyledBtn{"fret", BtnKind::Util, BtnAcc::Ink, 8.1f}, StyledBtn{"keys", BtnKind::Util, BtnAcc::Ink, 8.1f},
        StyledBtn{"cal", BtnKind::Util, BtnAcc::Sage, 8.1f}, StyledBtn{"tuner", BtnKind::Util, BtnAcc::Vermilion, 8.1f},
        StyledBtn{"freeze", BtnKind::Util, BtnAcc::Vermilion, 8.1f}, StyledBtn{"safe", BtnKind::Util, BtnAcc::Sage, 8.1f},
        StyledBtn{"silence", BtnKind::Util, BtnAcc::Vermilion, 8.1f}};
    StyledBtn detectedKeyButton{"", BtnKind::TextLink, BtnAcc::Vermilion, 7.6f}, learnSkipButton{"skip", BtnKind::TextLink, BtnAcc::Ink, 7.6f};
    StyledBtn learnResetButton{"reset", BtnKind::TextLink, BtnAcc::Ink, 7.6f}, audioSetupButton{"audio", BtnKind::TextLink, BtnAcc::Ink, 7.5f}, harmSnapButton{"in-key", BtnKind::TextLink, BtnAcc::Sage, 7.8f};
    std::array<StyledBtn, 5> voiceToggles, frontOctaveCells, splicerPulseCells, octaveCells;
    std::array<juce::ComboBox, 3> harmCombos;
    std::array<StyledBtn, 10> harmIntervalCells;
    std::array<StyledBtn, 7> fxToggleButtons;
    std::array<float, 7> fxSavedValues{{0.58f, 0.64f, 0.14f, 0.56f, 0.30f, 0.44f, 0.82f}};

    juce::Slider sensitivitySlider;
    StyledBtn speakerSafeButton{"Speaker-Safe", BtnKind::Hairline, BtnAcc::Sage, 8.1f}, liveModeButton{"Live"}, studioModeButton{"Studio"}, autoLevelsButton{"Auto Cal"};
    StyledBtn settingsLearnButton{"Pickup", BtnKind::Hairline, BtnAcc::Sage, 8.1f}, panicButton{"Silence", BtnKind::Hairline, BtnAcc::Vermilion, 8.1f};
    StyledBtn setupAudioDeviceButton{"Audio"}, bassOctButton{"Bass -1"}, bassPadSplitButton{"Bass/Pad"};
    std::array<StyledBtn, 4> velocityCells;
    std::array<juce::ComboBox, 11> setCombos;
    std::array<juce::ToggleButton, 3> mpeChecks{juce::ToggleButton{"Slide CC74"}, juce::ToggleButton{"Hex Ch 2-7"}, juce::ToggleButton{"MPE Port"}};
    std::array<StyledBtn, 6> stringModeCells;
    juce::TooltipWindow tooltipWindow{this, 320};

    using ComboAtt  = juce::AudioProcessorValueTreeState::ComboBoxAttachment;
    using SliderAtt = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ButtonAtt = juce::AudioProcessorValueTreeState::ButtonAttachment;
    std::array<std::unique_ptr<SliderAtt>, kNumFaders> faderAtts{};
    std::unique_ptr<SliderAtt> sensitivityAtt;
    std::array<std::unique_ptr<ButtonAtt>, 5> voiceLayerAtt{};
    std::array<std::unique_ptr<ComboAtt>, 3> harmComboAtts{};
    std::array<std::unique_ptr<ComboAtt>, 11> setComboAtts{};
    std::array<std::unique_ptr<ButtonAtt>, 3> mpeCheckAtts{};

    juce::Rectangle<int> stageGlassRect, heroCanvasRect, voicesCanvasRect, sweetMeterRect, utilityStripRect, pianoRect, fretboardRect;
    juce::Rectangle<int> voicesCardRect, harmCardRect, levelsCardRect, playCardRect, fxRackRect, settingsAreaRect, fxBpmPillRect, stageTuningPillRect;
    juce::Rectangle<float> sweetTubeRect;
    std::array<juce::Rectangle<int>, 6> stageStringRects{}, tunerStringRects{};
    int lowerTopY{200}, hoveredStageString{-1}, bpmDragStartVal{132}, bpmTapFlashTicks{0};
    bool draggingGate{false}, hoveringGate{false}, hoveringTuningPill{false}, hoveringBpmPill{false}, draggingBpm{false}, bpmDragMoved{false};
    float bpmDragStartX{0.0f};
    std::vector<double> bpmTapTimesMs{};
    std::array<float, FretMIDIProcessor::kScopeSize> synthScopeBuf{};
    std::array<RibbonFrame, kRibbonFrames> ribbonRing{};
    int ribbonHead{0}, ribbonCount{0}, ribbonActiveTail{0}, idleRepaintDiv{0};
    fretmidi::AutoKeyTracker autoKey{};

    FretMIDIProcessor::UiTelemetry tel{};
    fretmidi::AutoCalibrator::Telemetry cachedCal{};
    fretmidi::GuitarFingerprintWizard::Snapshot cachedLearn{};
    bool cachedSpeakerSafe{false}, cachedVocalMode{false}, cachedMonoMode{false}, cachedBassSplit{false}, cachedPadFreeze{false};
    bool cachedTunerMode{false}, cachedLearnActive{false}, cachedGuitarCalibrated{false}, cachedStudioMode{false}, cachedMidiRecording{false};
    bool cachedSplicerOn{false}, cachedSwellOn{false}, cachedGlideOn{false};
    int cachedRecNoteCount{0}, cachedBpm{132}, cachedTuningIdx{0}, cachedOctaveIdx{2}, cachedActiveFxCount{0}, cachedStandaloneBuf{0}, cachedHarmMode{0};
    uint32_t cachedSynthMask{0u};
    uint16_t cachedHarmIntervals{0u}, cachedEffHarm{0u};
    std::array<int, 6> cachedOpenMidi{{40, 45, 50, 55, 59, 64}};
    float smoothMeterDb{-75.0f}, shownMeterDb{-75.0f};
    int meterTextTick{0}, clipHoldTicks{0}, calToastTicksRemaining{0};
    juce::String calSummaryToast;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(FretMIDIEditor)
};

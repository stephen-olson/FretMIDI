#pragma once

#include "PluginProcessor.h"
#include <JuceHeader.h>
#include <array>
#include <functional>

struct EditorialTheme {
    bool dark{false};

    // Chassis & Console Surfaces (Warm Alabaster default / Carbon Dark alternate)
    juce::Colour bg;
    juce::Colour bay;
    juce::Colour panel;
    juce::Colour recessed;
    juce::Colour ink;
    juce::Colour inkMuted;
    juce::Colour hairline;
    juce::Colour grid;
    juce::Colour gridLight;

    // Stage, Scope & Meter Paper/Carbon Surfaces
    juce::Colour oledBg;
    juce::Colour oledWell;
    juce::Colour oledBorder;
    juce::Colour oledGrid;
    juce::Colour oledInk;
    juce::Colour oledMuted;

    // Restrained 2-Accent Palette (Persimmon + Deep Pine)
    juce::Colour sage;
    juce::Colour sageWash;
    juce::Colour cobalt;
    juce::Colour cobaltWash;
    juce::Colour ochre;
    juce::Colour ochreWash;
    juce::Colour vermilion;
    juce::Colour vermilionWash;
    juce::Colour iris;
    juce::Colour irisWash;

    juce::Colour keyWhite;
    juce::Colour keyBlack;
    juce::Colour keyDivider;

    static EditorialTheme make(bool darkMode);
};

class FretMIDILookAndFeel : public juce::LookAndFeel_V4 {
public:
    FretMIDILookAndFeel();

    void setTheme(const EditorialTheme& t);
    const EditorialTheme& getTheme() const { return theme; }

    void drawLinearSlider(juce::Graphics& g, int x, int y, int width, int height,
                          float sliderPos, float minSliderPos, float maxSliderPos,
                          juce::Slider::SliderStyle style, juce::Slider& slider) override;

    int getSliderThumbRadius(juce::Slider&) override { return 0; }

    void drawComboBox(juce::Graphics& g, int width, int height, bool isButtonDown,
                      int buttonX, int buttonY, int buttonW, int buttonH,
                      juce::ComboBox& box) override;
    void positionComboBoxText(juce::ComboBox& box, juce::Label& label) override;

    void drawPopupMenuBackground(juce::Graphics& g, int width, int height) override;
    void drawPopupMenuItem(juce::Graphics& g, const juce::Rectangle<int>& area,
                           bool isSeparator, bool isActive, bool isHighlighted,
                           bool isTicked, bool hasSubMenu,
                           const juce::String& text, const juce::String& shortcutKeyText,
                           const juce::Drawable* icon, const juce::Colour* textColour) override;

    void drawToggleButton(juce::Graphics& g, juce::ToggleButton& button,
                          bool shouldDrawButtonAsHighlighted,
                          bool shouldDrawButtonAsDown) override;

    void drawButtonBackground(juce::Graphics& g, juce::Button& button,
                              const juce::Colour& backgroundColour,
                              bool shouldDrawButtonAsHighlighted,
                              bool shouldDrawButtonAsDown) override;

    void drawButtonText(juce::Graphics& g, juce::TextButton& button,
                        bool shouldDrawButtonAsHighlighted,
                        bool shouldDrawButtonAsDown) override;

    juce::Font getTextButtonFont(juce::TextButton&, int buttonHeight) override;
    juce::Font getComboBoxFont(juce::ComboBox&) override;

private:
    EditorialTheme theme;
};

// Minimalist Precision Line Slider (Levels & 2-Column Effects Bank)
class StudioRibbonFader : public juce::Slider {
public:
    StudioRibbonFader(const EditorialTheme& themeRef,
                      const juce::String& labelTitle,
                      juce::Colour EditorialTheme::* accentMember,
                      std::function<juce::String(double)> formatter,
                      bool bipolarCenter = false,
                      double bipolarZeroVal = 0.0,
                      bool bypassAtMax = false);

    void paint(juce::Graphics& g) override;
    void mouseDown(const juce::MouseEvent& e) override;
    void mouseDrag(const juce::MouseEvent& e) override;
    void mouseUp(const juce::MouseEvent& e) override;

private:
    juce::Rectangle<float> getTrackBounds() const;
    void applyMouseX(float mx);

    const EditorialTheme& theme;
    juce::String titleText;
    juce::Colour EditorialTheme::* accentField;
    std::function<juce::String(double)> valueFmt;
    bool isBipolar{false};
    double zeroVal{0.0};
    bool maxIsBypass{false};
    bool draggingTrack{false};
};

// Minimalist Architectural Patch Bar: [ < | 01 Tape Deck | > ] + Saved User Patches (U1..U8)
class PresetBarComponent : public juce::Component, public juce::SettableTooltipClient {
public:
    PresetBarComponent(const EditorialTheme& themeRef,
                       FretMIDIProcessor& procRef,
                       std::function<void(int)> onSelectPreset,
                       std::function<void(int)> onSelectUserPreset,
                       std::function<void()> onSaveUserPreset,
                       std::function<void(int)> onDeleteUserPreset);

    void setPresetIndex(int idx);
    int getPresetIndex() const { return currentIdx; }
    void setActiveUserIndex(int userIdx);
    int getActiveUserIndex() const { return activeUserIdx; }
    void setDirty(bool dirty);
    void setOverrideLabel(const juce::String& lbl);

    void paint(juce::Graphics& g) override;
    void mouseMove(const juce::MouseEvent& e) override;
    void mouseExit(const juce::MouseEvent& e) override;
    void mouseUp(const juce::MouseEvent& e) override;

private:
    const EditorialTheme& theme;
    FretMIDIProcessor& proc;
    std::function<void(int)> onSelect;
    std::function<void(int)> onSelectUser;
    std::function<void()> onSaveUser;
    std::function<void(int)> onDeleteUser;
    int currentIdx{0};
    int activeUserIdx{-1};
    int hoverZone{0};  // 0=none, 1=prev, 2=center, 3=next
    bool isDirty{false};
    juce::String overrideLabel;
};

// Compact Vector Icon Button (Rec pill, Save/Drag .mid pill, Half-Moon theme toggle)
class VectorIconButton : public juce::Button {
public:
    enum class Kind { RecDot, SaveMidi, ThemeHalfMoon };

    VectorIconButton(const EditorialTheme& themeRef, Kind k, const juce::String& name);

    void setActiveState(bool active, int badgeNumber = 0);
    void paintButton(juce::Graphics& g, bool isHighlighted, bool isDown) override;
    void mouseDrag(const juce::MouseEvent& e) override;
    std::function<void()> onDragOut;

private:
    const EditorialTheme& theme;
    Kind iconKind;
    bool activeFlag{false};
    int badgeCount{0};
    bool dragStarted{false};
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

    // Headless snapshot helpers for automated 2x Retina verification
    void syncForSnapshot(bool expandAdvanced);
    void setSnapshotView(bool darkMode, bool pianoOpen, bool fretboardOpen, bool settingsOpen);

private:
    static constexpr int kRibbonFrames = 240;  // 4.0 seconds @ 60 fps

    struct RibbonVoiceSample {
        bool active{false};
        float contMidi{0.0f};
        int midiNote{0};
        float velocity{0.0f};
        float bendSemis{0.0f};
        bool latched{false};
        int stringIndex{-1};
    };

    struct RibbonFrame {
        std::array<RibbonVoiceSample, fretmidi::MidiStateMachine::MAX_VOICES> voices{};
        std::array<int, fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES> harmNotes{};
        int harmCount{0};
    };

    void timerCallback() override;
    void pushRibbonFrame();
    void applyTheme();
    void updateWindowGeometry();

    void drawHeader(juce::Graphics& g);
    void drawHorizontalGateMeter(juce::Graphics& g, juce::Rectangle<int> area);
    void applyGateFromMeterX(float mouseX);
    void drawHeroWaveformAndPitch(juce::Graphics& g, juce::Rectangle<int> area);
    void drawMiniPianoKeyboard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawCalibrationBanner(juce::Graphics& g, juce::Rectangle<int> area);
    void drawFretboard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawProTuner(juce::Graphics& g, juce::Rectangle<int> area);
    void drawLearnGuitarWizard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawVoicesWaveformCanvas(juce::Graphics& g, juce::Rectangle<int> area);
    void drawSettingsBackdrop(juce::Graphics& g, juce::Rectangle<int> area);

    void updateVoiceAndHarmStyles();
    void updateEffectsStyles();
    void updateMonitoringStyles();
    void updateSettingsControlStyles();
    void updateHeaderAndDrawerStyles();
    void updateStringMatrixStyles();
    void updateAutoKeyDetector();
    void randomizeSoundscape();
    std::array<int, 6> resolveOpenMidi() const;
    void applyCustomOpenString(int strIdx, int newMidi);
    void applyTuningPreset(int presetIdx);
    void showStringTuningMenu(int focusStr);

    static bool isFxParamActive(int fxIdx, float val);
    static juce::String midiToNoteName(int midiNote);
    static juce::String detectChordLabel(
        const std::array<FretMIDIProcessor::VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES>& voices);

    FretMIDIProcessor& proc;
    juce::AudioProcessorValueTreeState& apvts;

    // Theme & LookAndFeel MUST precede all child components for safe teardown
    EditorialTheme theme;
    FretMIDILookAndFeel lnf;

    // View / Drawer states (Warm Alabaster default; Carbon Dark via 1-click half-moon toggle)
    bool darkMode{false};
    bool showPiano{false};
    bool showFretboard{false};
    bool showSettings{false};
    int activePresetIdx{0};

    // Band 1: Header (Persimmon dot + Felt, joined guitar|vocal switch, patch bar + rand, setup + theme)
    juce::TextButton inputGuitarButton{"guitar"};
    juce::TextButton inputVocalButton{"vocal"};
    PresetBarComponent presetBar;
    juce::TextButton randomButton{"rand"};
    VectorIconButton recButton;
    VectorIconButton saveMidiButton;
    VectorIconButton themeButton;
    juce::TextButton settingsButton{"setup"};

    // Band 3B (Left 50%): LEVELS (4 Precision Line Sliders: input, * dry, synth, harmony)
    StudioRibbonFader inputDial;
    juce::TextButton dryToggleButton{"dry"};
    StudioRibbonFader dryDial;
    float drySavedValue{0.45f};
    StudioRibbonFader mixDial;
    StudioRibbonFader harmDial;

    // Band 3B (Right 50%): PLAY (mode [poly 6 | split | mono], * swell, * glide, sensitivity)
    std::array<juce::TextButton, 3> playModeCells;
    juce::TextButton swellToggleButton{"swell"};
    StudioRibbonFader swellSlider;
    float swellSavedValue{0.48f};
    juce::TextButton glideToggleButton{"glide"};
    StudioRibbonFader glideSlider;
    float glideSavedValue{0.38f};
    StudioRibbonFader frontSensSlider;

    // Utility Strip Toggles
    juce::TextButton fretToggleButton{"fret"};
    juce::TextButton keysToggleButton{"keys"};
    juce::TextButton learnLinkButton{"cal"};
    juce::TextButton tunerButton{"tuner"};
    juce::TextButton monitorSynthButton{"synth"};
    juce::TextButton monitorBlendButton{"dry"};
    juce::TextButton holdButton{"freeze"};
    juce::TextButton frontSpeakerSafeButton{"safe"};
    juce::TextButton frontSilenceButton{"silence"};
    juce::TextButton detectedKeyButton{""};

    // Learn Guitar wizard inline controls (visible only while Learn active)
    juce::TextButton learnSkipButton{"skip"};
    juce::TextButton learnResetButton{"reset"};

    // Band 3A (Left 50%): 5 Voice Pills + Pitch Quantize [off | soft | lock] + Octave [-2..+2]
    std::array<juce::TextButton, 5> voiceToggles;
    std::array<juce::TextButton, 3> quantCells;
    std::array<juce::TextButton, 5> frontOctaveCells;

    // Band 3C: Compact Harmonizer + Joined 5x2 Interval Matrix
    juce::ComboBox harmModeBox;
    juce::ComboBox harmKeyBox;
    juce::ComboBox harmScaleBox;
    juce::TextButton harmSnapButton{"in-key"};
    std::array<juce::TextButton, 10> harmIntervalCells;

    // Band 4: Minimalist 2-Column Effects Bank (7 LED Toggle Pills + Precision Line Sliders + Pulse)
    std::array<juce::TextButton, 7> fxToggleButtons;
    std::array<float, 7> fxSavedValues{{0.58f, 0.64f, 0.14f, 0.56f, 0.30f, 0.44f, 0.82f}};
    StudioRibbonFader warpSlider;
    StudioRibbonFader filterSlider;
    StudioRibbonFader shimmerSlider;
    StudioRibbonFader driveSlider;
    StudioRibbonFader delaySlider;
    StudioRibbonFader reverbSlider;
    StudioRibbonFader splicerSlider;
    std::array<juce::TextButton, 5> splicerPulseCells;

    // Architectural Settings Panel Controls (hidden until `setup` is toggled)
    std::array<juce::TextButton, 3> profileCells;
    juce::Slider sensitivitySlider;
    juce::TextButton speakerSafeButton{"Speaker-Safe"};
    juce::TextButton liveModeButton{"Live"};
    juce::TextButton studioModeButton{"Studio"};
    juce::TextButton autoLevelsButton{"Auto Cal"};
    juce::TextButton settingsLearnButton{"Pickup"};
    juce::TextButton panicButton{"Silence"};
    juce::TextButton audioSetupButton{"audio"};
    juce::TextButton setupAudioDeviceButton{"Audio"};

    std::array<juce::TextButton, 5> octaveCells;
    std::array<juce::TextButton, 4> velocityCells;
    juce::TextButton bassOctButton{"Bass -1"};

    juce::ComboBox modeBox;
    juce::ComboBox tuningBox;
    juce::ComboBox splitZoneBox;
    juce::ComboBox bendModeBox;
    juce::ComboBox bendRangeBox;
    juce::ComboBox deadzoneBox;
    juce::ComboBox scaleTypeBox;
    juce::ComboBox scaleRootBox;
    juce::ComboBox pressureModeBox;
    juce::ComboBox midiChannelBox;
    juce::ComboBox inputChannelBox;

    juce::ToggleButton timbreButton{"Slide CC74"};
    juce::ToggleButton hexMpeButton{"Hex Ch 2-7"};
    juce::ToggleButton virtualMpeButton{"MPE Port"};

    std::array<juce::TextButton, 6> stringModeCells;
    juce::TextButton bassPadSplitButton{"Bass/Pad"};

    juce::TooltipWindow tooltipWindow{this, 320};

    using ComboAtt  = juce::AudioProcessorValueTreeState::ComboBoxAttachment;
    using SliderAtt = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ButtonAtt = juce::AudioProcessorValueTreeState::ButtonAttachment;

    std::unique_ptr<SliderAtt> gainAtt, dryLevelAtt, mixAtt, harmMixAtt;
    std::unique_ptr<SliderAtt> swellAtt, glideAtt, frontSensAtt;
    std::unique_ptr<SliderAtt> warpAtt, filterAtt, shimmerAtt, driveAtt, delayAtt, reverbAtt, splicerAtt;
    std::unique_ptr<SliderAtt> sensitivityAtt;
    std::array<std::unique_ptr<ButtonAtt>, 5> voiceLayerAtt;

    std::unique_ptr<ComboAtt> harmModeAtt, harmKeyAtt, harmScaleAtt;
    std::unique_ptr<ComboAtt> modeAtt, tuningAtt, splitZoneAtt;
    std::unique_ptr<ComboAtt> bendModeAtt, bendRangeAtt, deadzoneAtt;
    std::unique_ptr<ComboAtt> scaleTypeAtt, scaleRootAtt, pressureModeAtt, midiChannelAtt, inputChannelAtt;
    std::unique_ptr<ButtonAtt> timbreAtt, hexMpeAtt, virtualMpeAtt;

    // Cached layout rects for paint() and hit-testing
    juce::Rectangle<int> stageGlassRect;
    juce::Rectangle<int> heroCanvasRect;
    juce::Rectangle<int> voicesCanvasRect;
    juce::Rectangle<int> sweetMeterRect;
    juce::Rectangle<float> sweetTubeRect;
    bool draggingGate{false};
    bool hoveringGate{false};
    juce::Rectangle<int> utilityStripRect;
    juce::Rectangle<int> pianoRect;
    juce::Rectangle<int> fretboardRect;
    juce::Rectangle<int> levelsCardRect;
    juce::Rectangle<int> playCardRect;
    juce::Rectangle<int> voicesCardRect;
    juce::Rectangle<int> harmCardRect;
    juce::Rectangle<int> fxRackRect;
    juce::Rectangle<int> settingsAreaRect;
    int lowerDividerY{200};
    int lowerTopY{200};
    juce::Rectangle<int> fretLearnClickRect;

    // Lock-free real-time wet-synth oscilloscope buffer (copied at 60 Hz)
    std::array<float, FretMIDIProcessor::kScopeSize> synthScopeBuf{};

    // 60fps Scrolling Pitch & Harmony Ribbon Ring Buffer
    std::array<RibbonFrame, kRibbonFrames> ribbonRing{};
    int ribbonHead{0};
    int ribbonCount{0};
    int ribbonTick{0};

    // Decaying 12-bin Krumhansl-Schmuckler Auto-Key Detector
    std::array<float, 12> keyHist{};
    int detectedKeyRoot{4};
    bool detectedKeyMinor{false};
    bool hasDetectedKey{false};
    bool cachedMidiRecording{false};
    int cachedRecNoteCount{0};

    // Live UI telemetry cache (updated at 60 Hz on message thread)
    std::array<FretMIDIProcessor::VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES> cachedVoices{};
    std::array<int, fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES> cachedHarmNotes{};
    int cachedHarmCount{0};
    FretMIDIProcessor::TunerUI cachedTuner{};
    FretMIDIProcessor::BassOctUI cachedBassOct{};
    fretmidi::AutoCalibrator::Telemetry cachedCal{};
    fretmidi::GuitarFingerprintWizard::Snapshot cachedLearn{};
    bool cachedLearnActive{false};
    bool cachedGuitarCalibrated{false};
    bool cachedStudioMode{false};
    bool cachedVocalMode{false};
    bool presetDirty{false};
    bool isRandomPatch{false};
    uint32_t presetBaselineMask{0u};
    int presetBaselineHarm{0};
    bool cachedSpeakerSafe{false};
    bool cachedDryThru{false};
    float cachedDryLevel{0.0f};
    bool cachedMonoMode{false};
    bool cachedBassSplit{false};
    bool cachedPadFreeze{false};
    int cachedBpm{132};
    bool cachedSwellOn{false};
    bool cachedGlideOn{false};
    int activeUserPresetIdx{-1};
    juce::Rectangle<int> fxBpmPillRect{};
    bool hoveringBpmPill{false};
    bool draggingBpm{false};
    bool bpmDragMoved{false};
    float bpmDragStartX{0.0f};
    int bpmDragStartVal{132};
    int bpmTapFlashTicks{0};
    std::vector<double> bpmTapTimesMs{};
    float cachedBleedErleDb{0.0f};
    bool cachedBleedLocked{false};
    int cachedStandaloneBuf{0};
    juce::String calSummaryToast;
    int calToastTicksRemaining{0};
    float cachedRms{0.0f};
    float cachedPeak{0.0f};
    float smoothMeterDb{-75.0f};
    float shownMeterDb{-75.0f};
    int meterTextTick{0};
    float cachedCpu{0.0f};
    float cachedBrightness{0.5f};
    bool cachedSustainActive{false};
    bool cachedTunerMode{false};
    bool cachedBassOctEnabled{false};
    uint32_t cachedSynthMask{0u};
    int cachedQuantizeIdx{0};
    int cachedSplicerMode{1};
    int cachedActiveFxCount{0};
    bool cachedSplicerOn{false};
    int cachedHarmMode{0};
    uint16_t cachedHarmIntervals{0u};
    bool cachedHarmSnap{true};
    int cachedOctaveIdx{2};
    int cachedVelocityIdx{0};
    int cachedProfileIdx{0};
    int cachedTuningIdx{0};
    std::array<int, 6> cachedOpenMidi{{40, 45, 50, 55, 59, 64}};
    juce::Rectangle<int> stageTuningPillRect{};
    std::array<juce::Rectangle<int>, 6> stageStringRects{};
    std::array<juce::Rectangle<int>, 6> tunerStringRects{};
    int hoveredStageString{-1};
    bool hoveringTuningPill{false};
    int cachedScaleType{0};
    int cachedScaleRoot{0};
    std::array<int, 6> cachedStrModes{};
    int clipHoldTicks{0};
    int cachedActiveInputCh{1};
    int ribbonActiveTail{0};
    int idleRepaintDiv{0};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(FretMIDIEditor)
};

#pragma once

#include "PluginProcessor.h"
#include <JuceHeader.h>
#include <array>
#include <functional>

struct EditorialTheme {
    bool dark{false};

    juce::Colour bg;
    juce::Colour bay;
    juce::Colour panel;
    juce::Colour recessed;
    juce::Colour ink;
    juce::Colour inkMuted;
    juce::Colour hairline;
    juce::Colour grid;
    juce::Colour gridLight;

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

// Minimalist circular 1px ink hairline rotary dial with serif center readout
class HairlineRotaryDial : public juce::Slider {
public:
    HairlineRotaryDial(const EditorialTheme& themeRef,
                       juce::Colour EditorialTheme::* accentMember,
                       std::function<juce::String(double)> formatter);

    void paint(juce::Graphics& g) override;
    void setShowTicks(bool show) { showTicks = show; repaint(); }

private:
    const EditorialTheme& theme;
    juce::Colour EditorialTheme::* accentField;
    std::function<juce::String(double)> valueFmt;
    bool showTicks{true};
};

// Interactive 2D XY square generative graphic-art FX pad bound directly to APVTS (100% still at rest)
class GraphicArtPad : public juce::Slider {
public:
    enum class ArtKind {
        Warp,
        Filter,
        Shimmer,
        Drive,
        Delay,
        Reverb
    };

    GraphicArtPad(const EditorialTheme& themeRef,
                  ArtKind kind,
                  const juce::String& titleText,
                  std::function<juce::String(double)> formatter);

    void paint(juce::Graphics& g) override;
    void mouseDown(const juce::MouseEvent& e) override;
    void mouseDrag(const juce::MouseEvent& e) override;
    void mouseUp(const juce::MouseEvent& e) override;
    void mouseDoubleClick(const juce::MouseEvent& e) override;

    std::function<void(float)> onSecondaryChanged;
    std::function<void()> onSecondaryGestureStart;
    std::function<void()> onSecondaryGestureEnd;
    bool isPrimaryX() const {
        return artKind == ArtKind::Warp || artKind == ArtKind::Filter;
    }
    void setSecondaryNorm(float v) {
        const float c = std::clamp(v, 0.0f, 1.0f);
        if (isPrimaryX()) yNorm = c;
        else xNorm = c;
        repaint();
    }
    float getSecondaryNorm() const { return isPrimaryX() ? yNorm : xNorm; }
    void setSecondaryDefault(float v) { secondaryDefault = std::clamp(v, 0.0f, 1.0f); }

private:
    juce::Rectangle<float> getArtRect() const;
    void applyPointerToValue(const juce::MouseEvent& e);
    void syncXYFromParamIfExternal(float norm);

    const EditorialTheme& theme;
    ArtKind artKind;
    juce::String labelText;
    std::function<juce::String(double)> valueFmt;
    float xNorm{0.5f};
    float yNorm{0.5f};
    float secondaryDefault{0.5f};
    float lastSetNorm{-1.0f};
    bool hasUserXY{false};
    bool draggingPad{false};
};

// Crisp 1px hairline header preset selector: [ <-   still water   -> ]
class PresetBarComponent : public juce::Component, public juce::SettableTooltipClient {
public:
    PresetBarComponent(const EditorialTheme& themeRef,
                       std::function<void(int)> onSelectPreset);

    void setPresetIndex(int idx);
    int getPresetIndex() const { return currentIdx; }
    void setDirty(bool dirty);
    void setOverrideLabel(const juce::String& lbl);

    void paint(juce::Graphics& g) override;
    void mouseMove(const juce::MouseEvent& e) override;
    void mouseExit(const juce::MouseEvent& e) override;
    void mouseUp(const juce::MouseEvent& e) override;

private:
    const EditorialTheme& theme;
    std::function<void(int)> onSelect;
    int currentIdx{0};
    int hoverZone{0};  // 0=none, 1=prev, 2=center, 3=next
    bool isDirty{false};
    juce::String overrideLabel;
};

// Crisp vector icon button (Rec dot, Save/Drag .mid arrow, Half-Moon theme toggle)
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
    void drawSweetSpotMeter(juce::Graphics& g, juce::Rectangle<int> area);
    void applyGateFromMeterY(float mouseY);
    void drawHeroWaveformAndPitch(juce::Graphics& g, juce::Rectangle<int> area);
    void drawMiniPianoKeyboard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawCalibrationBanner(juce::Graphics& g, juce::Rectangle<int> area);
    void drawFretboard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawProTuner(juce::Graphics& g, juce::Rectangle<int> area);
    void drawLearnGuitarWizard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawVoicesWaveformCanvas(juce::Graphics& g, juce::Rectangle<int> area);
    void drawSettingsBackdrop(juce::Graphics& g, juce::Rectangle<int> area);

    void updateVoiceAndHarmStyles();
    void updateMonitoringStyles();
    void updateSettingsControlStyles();
    void updateHeaderAndDrawerStyles();
    void updateStringMatrixStyles();
    void updateAutoKeyDetector();

    static juce::String midiToNoteName(int midiNote);
    static juce::String detectChordLabel(
        const std::array<FretMIDIProcessor::VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES>& voices);

    FretMIDIProcessor& proc;
    juce::AudioProcessorValueTreeState& apvts;

    // Theme & LookAndFeel MUST precede all child components for safe teardown
    EditorialTheme theme;
    FretMIDILookAndFeel lnf;

    // View / Drawer states (clean minimal default face!)
    bool darkMode{false};
    bool showPiano{false};
    bool showFretboard{false};
    bool showSettings{false};
    int activePresetIdx{0};

    // Header (Wordmark, Guitar/Vocal Mode Switch, Preset Bar + Rec/Save icon, Theme + Setup)
    juce::TextButton inputGuitarButton{"guitar"};
    juce::TextButton inputVocalButton{"vocal"};
    PresetBarComponent presetBar;
    VectorIconButton recButton;
    VectorIconButton saveMidiButton;
    VectorIconButton themeButton;
    juce::TextButton settingsButton{"setup"};

    // Hero Left & Right: Circular Hairline Rotary Dials + Whisper Text Toggles
    HairlineRotaryDial inputDial;
    HairlineRotaryDial mixDial;
    HairlineRotaryDial harmDial;

    juce::TextButton fretToggleButton{"fret"};
    juce::TextButton keysToggleButton{"keys"};
    juce::TextButton learnLinkButton{"calibrate"};
    juce::TextButton tunerButton{"tuner"};
    juce::TextButton monitorSynthButton{"synth"};
    juce::TextButton monitorBlendButton{"blend"};
    juce::TextButton holdButton{"hold"};
    juce::TextButton frontSpeakerSafeButton{"speaker-safe"};
    juce::TextButton frontSilenceButton{"silence"};
    juce::TextButton detectedKeyButton{""};

    // Learn Guitar wizard inline controls (visible only while Learn active)
    juce::TextButton learnSkipButton{"skip"};
    juce::TextButton learnResetButton{"reset"};

    // Lower Left: 5 Inline Voice Toggles + Harmonizer Bar
    std::array<juce::TextButton, 5> voiceToggles;
    juce::ComboBox harmModeBox;
    juce::ComboBox harmKeyBox;
    juce::ComboBox harmScaleBox;
    juce::TextButton harmSnapButton{"in-key"};
    std::array<juce::TextButton, 10> harmIntervalCells;

    // Lower Right: 2x3 Square 2D XY Generative Graphic-Art FX Pads
    GraphicArtPad warpPad;
    GraphicArtPad filterPad;
    GraphicArtPad shimmerPad;
    GraphicArtPad drivePad;
    GraphicArtPad delayPad;
    GraphicArtPad reverbPad;

    // Architectural Settings Panel Controls (hidden until `settings` is toggled)
    std::array<juce::TextButton, 3> profileCells;
    juce::Slider sensitivitySlider;
    juce::TextButton speakerSafeButton{"speaker-safe"};
    juce::TextButton liveModeButton{"live"};
    juce::TextButton studioModeButton{"studio"};
    juce::TextButton autoLevelsButton{"auto levels"};
    juce::TextButton settingsLearnButton{"calibrate"};
    juce::TextButton panicButton{"silence"};
    juce::TextButton audioSetupButton{"audio"};
    juce::TextButton setupAudioDeviceButton{"audio / mic device"};

    std::array<juce::TextButton, 5> octaveCells;
    std::array<juce::TextButton, 4> velocityCells;
    juce::TextButton bassOctButton{"bass -1"};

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

    std::unique_ptr<SliderAtt> gainAtt, mixAtt, harmMixAtt;
    std::unique_ptr<SliderAtt> warpAtt, filterAtt, shimmerAtt, driveAtt, delayAtt, reverbAtt;
    std::unique_ptr<SliderAtt> sensitivityAtt;
    std::array<std::unique_ptr<ButtonAtt>, 5> voiceLayerAtt;

    std::unique_ptr<ComboAtt> harmModeAtt, harmKeyAtt, harmScaleAtt;
    std::unique_ptr<ComboAtt> modeAtt, tuningAtt, splitZoneAtt;
    std::unique_ptr<ComboAtt> bendModeAtt, bendRangeAtt, deadzoneAtt;
    std::unique_ptr<ComboAtt> scaleTypeAtt, scaleRootAtt, pressureModeAtt, midiChannelAtt, inputChannelAtt;
    std::unique_ptr<ButtonAtt> timbreAtt, hexMpeAtt, virtualMpeAtt;

    // Cached layout rects for paint() and hit-testing
    juce::Rectangle<int> sweetMeterRect;
    juce::Rectangle<float> sweetTubeRect;
    bool draggingGate{false};
    bool hoveringGate{false};
    juce::Rectangle<int> heroCanvasRect;
    juce::Rectangle<int> pianoRect;
    juce::Rectangle<int> fretboardRect;
    juce::Rectangle<int> voicesCanvasRect;
    juce::Rectangle<int> settingsAreaRect;
    int lowerDividerY{262};
    int lowerTopY{276};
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
    uint32_t presetBaselineMask{0u};
    int presetBaselineHarm{0};
    bool cachedSpeakerSafe{false};
    bool cachedDryThru{false};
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
    int cachedHarmMode{0};
    uint16_t cachedHarmIntervals{0u};
    bool cachedHarmSnap{true};
    int cachedOctaveIdx{2};
    int cachedVelocityIdx{0};
    int cachedProfileIdx{0};
    int cachedTuningIdx{0};
    int cachedScaleType{0};
    int cachedScaleRoot{0};
    std::array<int, 6> cachedStrModes{};
    int clipHoldTicks{0};
    int cachedActiveInputCh{1};
    int ribbonActiveTail{0};
    int idleRepaintDiv{0};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(FretMIDIEditor)
};

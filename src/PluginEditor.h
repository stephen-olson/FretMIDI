#pragma once

#include "PluginProcessor.h"
#include <JuceHeader.h>
#include <array>

class FretMIDILookAndFeel : public juce::LookAndFeel_V4 {
public:
    FretMIDILookAndFeel();

    void drawLinearSlider(juce::Graphics& g, int x, int y, int width, int height,
                          float sliderPos, float minSliderPos, float maxSliderPos,
                          juce::Slider::SliderStyle style, juce::Slider& slider) override;

    int getSliderThumbRadius(juce::Slider&) override { return 0; }

    void drawComboBox(juce::Graphics& g, int width, int height, bool isButtonDown,
                      int buttonX, int buttonY, int buttonW, int buttonH,
                      juce::ComboBox& box) override;

    void drawPopupMenuBackground(juce::Graphics& g, int width, int height) override;

    void drawToggleButton(juce::Graphics& g, juce::ToggleButton& button,
                          bool shouldDrawButtonAsHighlighted,
                          bool shouldDrawButtonAsDown) override;

    void drawButtonBackground(juce::Graphics& g, juce::Button& button,
                              const juce::Colour& backgroundColour,
                              bool shouldDrawButtonAsHighlighted,
                              bool shouldDrawButtonAsDown) override;

    juce::Font getTextButtonFont(juce::TextButton&, int buttonHeight) override;
    juce::Font getComboBoxFont(juce::ComboBox&) override;
};

class FretMIDIEditor : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit FretMIDIEditor(FretMIDIProcessor& processor);
    ~FretMIDIEditor() override;

    void paint(juce::Graphics& g) override;
    void resized() override;
    void syncForSnapshot(bool expandAdvanced);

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

    void drawHeader(juce::Graphics& g, juce::Rectangle<int> area);
    void drawPitchRibbon(juce::Graphics& g, juce::Rectangle<int> area);
    void drawMiniPianoKeyboard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawVerticalInputMeter(juce::Graphics& g, juce::Rectangle<int> area);
    void drawCalibrationBanner(juce::Graphics& g, juce::Rectangle<int> area);
    void drawFretboard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawProTuner(juce::Graphics& g, juce::Rectangle<int> area);
    void drawLearnGuitarWizard(juce::Graphics& g, juce::Rectangle<int> area);

    void updatePresetPillStyles();
    void updateSynthAndHarmStyles();
    void updatePerformancePillStyles();
    void updateSpeakerSafeStyle();
    void updateRibbonHudButtonStyles();
    void updateStudioModeButtonStyle();
    void updateLearnGuitarButtonStyle();
    void updateTunerButtonStyle();
    void updateCalibrateButtonStyle();
    void updateStringMatrixStyles();
    void updateAdvancedVisibility();
    void updateAutoKeyDetector();

    static juce::String midiToNoteName(int midiNote);
    static juce::String detectChordLabel(
        const std::array<FretMIDIProcessor::VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES>& voices);

    FretMIDIProcessor& proc;
    juce::AudioProcessorValueTreeState& apvts;

    // Declare LookAndFeel BEFORE child components so destruction order is guaranteed safe
    FretMIDILookAndFeel lnf;

    // Header: 5 One-Click Studio Preset Pills + Utility Actions
    std::array<juce::TextButton, 5> presetPills;
    int activePresetIdx{0};

    juce::TextButton audioSetupButton{"64 smp"};
    juce::TextButton studioModeButton{"Live"};
    juce::TextButton learnGuitarButton{"Learn"};
    juce::TextButton tunerButton{"Tuner"};
    juce::TextButton calibrateButton{"Levels"};
    juce::TextButton advancedButton{"Pro +"};
    juce::TextButton panicButton{"All Off"};
    juce::TextButton learnSkipButton{"Skip String"};
    juce::TextButton learnResetButton{"Reset Profile"};
    juce::TextButton detectedKeyButton{"KEY: --"};
    juce::TextButton recMidiButton{"Rec"};
    juce::TextButton exportMidiButton{"Save .mid"};
    bool showAdvanced{false};

    // Card 1: Ethereal Synth Engine (5 Stackable Layers + 5 Studio Macros)
    std::array<juce::TextButton, 5> synthPills;
    juce::Slider synthSpaceSlider;
    juce::Slider synthShimmerSlider;
    juce::Slider synthToneSlider;
    juce::Slider synthDriveSlider;
    juce::Slider synthMixSlider;

    juce::Label synthLabel{"", "SYNTH ENGINE"};
    juce::Label spaceLabel{"", "SPACE"};
    juce::Label shimmerLabel{"", "SHIMMER"};
    juce::Label toneLabel{"", "TONE"};
    juce::Label driveLabel{"", "TAPE"};
    juce::Label mixLabel{"", "MIX"};

    // Card 2: Polyphonic In-Key MPE Harmonizer
    juce::ComboBox harmModeBox;
    juce::ComboBox harmKeyBox;
    juce::ComboBox harmScaleBox;
    juce::TextButton harmSnapButton{"Snap"};
    std::array<juce::TextButton, 8> harmIntervalPills;
    juce::Slider harmMixSlider;

    juce::Label harmModeLabel{"", "HARMONIZER"};
    juce::Label harmKeyLabel{"", "KEY"};
    juce::Label harmScaleLabel{"", "SCALE"};
    juce::Label harmIntervalsLabel{"", "INTERVAL VOICINGS"};
    juce::Label harmMixLabel{"", "HARM MIX"};

    // Card 3: Input, Anti-Feedback & Performance Controls
    juce::Slider inputGainSlider;
    juce::Slider gateSlider;
    juce::Slider sensSlider;
    juce::TextButton speakerSafeButton{"Anti-Feedback"};
    juce::ToggleButton dryThruButton{"Hear Guitar"};
    juce::TextButton holdButton{"HOLD (CC64)"};

    juce::Label gainLabel{"", "INPUT GAIN"};
    juce::Label gateLabel{"", "NOISE GATE"};
    juce::Label sensLabel{"", "SENSITIVITY"};
    juce::Label monitorLabel{"", "MONITORING & FEEDBACK GUARD"};

    juce::Label octaveLabel{"", "OCT"};
    juce::Label velocityLabel{"", "VEL"};
    juce::Label profileQuickLabel{"", "INPUT"};

    std::array<juce::TextButton, 5> octavePills;
    std::array<juce::TextButton, 4> velocityPills;
    juce::TextButton bassOctButton{"BASS -1"};
    std::array<juce::TextButton, 3> profileQuickPills;

    // Advanced Pro Drawer Controls (hidden by default)
    juce::ComboBox modeBox;
    juce::ComboBox tuningBox;
    juce::ComboBox splitZoneBox;
    juce::ComboBox inputProfileBox;
    juce::ComboBox bendModeBox;
    juce::ComboBox bendRangeBox;
    juce::ComboBox deadzoneBox;
    juce::ComboBox midiChannelBox;
    juce::ComboBox scaleTypeBox;
    juce::ComboBox scaleRootBox;
    juce::ComboBox pressureModeBox;

    juce::ToggleButton timbreButton{"Slide CC74"};
    juce::ToggleButton hexMpeButton{"Hex Ch 2-7"};
    juce::ToggleButton virtualMpeButton{"MPE Port"};

    std::array<juce::TextButton, 6> stringModePills;
    juce::TextButton bassPadSplitButton{"Bass/Pad"};

    juce::Label modeLabel{"", "PLAY MODE"};
    juce::Label tuningLabel{"", "LOWEST NOTE"};
    juce::Label splitZoneLabel{"", "NECK SPLIT"};
    juce::Label inputProfileLabel{"", "INPUT PROFILE"};
    juce::Label bendModeLabel{"", "BEND STYLE"};
    juce::Label bendRangeLabel{"", "BEND RANGE"};
    juce::Label deadzoneLabel{"", "PITCH STABILITY"};
    juce::Label midiChannelLabel{"", "MIDI CH"};
    juce::Label scaleTypeLabel{"", "SCALE LOCK"};
    juce::Label scaleRootLabel{"", "KEY"};
    juce::Label pressureModeLabel{"", "MPE PRESSURE"};

    juce::TooltipWindow tooltipWindow{this, 320};

    using ComboAtt = juce::AudioProcessorValueTreeState::ComboBoxAttachment;
    using SliderAtt = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ButtonAtt = juce::AudioProcessorValueTreeState::ButtonAttachment;

    std::unique_ptr<ComboAtt> modeAtt, tuningAtt, splitZoneAtt, inputProfileAtt;
    std::unique_ptr<ComboAtt> bendModeAtt, bendRangeAtt, deadzoneAtt, midiChannelAtt;
    std::unique_ptr<ComboAtt> scaleTypeAtt, scaleRootAtt, pressureModeAtt;
    std::unique_ptr<ComboAtt> harmModeAtt, harmKeyAtt, harmScaleAtt;
    std::unique_ptr<SliderAtt> gateAtt, sensAtt, gainAtt;
    std::unique_ptr<SliderAtt> synthSpaceAtt, synthShimmerAtt, synthToneAtt, synthDriveAtt, synthMixAtt, harmMixAtt;
    std::unique_ptr<ButtonAtt> dryThruAtt, timbreAtt, hexMpeAtt, virtualMpeAtt;
    std::array<std::unique_ptr<ButtonAtt>, 5> synthLayerAtt;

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
    bool cachedSpeakerSafe{false};
    float cachedBleedErleDb{0.0f};
    bool cachedBleedLocked{false};
    int cachedStandaloneBuf{0};
    juce::String calSummaryToast;
    int calToastTicksRemaining{0};
    float cachedRms{0.0f};
    float cachedPeak{0.0f};
    float smoothedPeakHold{0.0f};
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
    float pulsePhase{0.0f};
    float strobePhase{0.0f};
    std::array<float, 6> stringPluckEnv{};
    std::array<int, 6> prevStringMidi{-1, -1, -1, -1, -1, -1};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(FretMIDIEditor)
};

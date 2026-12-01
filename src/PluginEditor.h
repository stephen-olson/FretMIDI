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
    void timerCallback() override;
    void drawHeader(juce::Graphics& g, juce::Rectangle<int> area);
    void drawFretboard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawProTuner(juce::Graphics& g, juce::Rectangle<int> area);
    void drawLearnGuitarWizard(juce::Graphics& g, juce::Rectangle<int> area);
    void drawTunerAndVoices(juce::Graphics& g, juce::Rectangle<int> area);
    void drawInputMeterOrCalibration(juce::Graphics& g, juce::Rectangle<int> area);
    void drawBrightnessMiniBar(juce::Graphics& g, juce::Rectangle<int> area);
    void updatePresetPillStyles();
    void updatePerformancePillStyles();
    void updateStudioModeButtonStyle();
    void updateLearnGuitarButtonStyle();
    void updateTunerButtonStyle();
    void updateCalibrateButtonStyle();
    void updateStringMatrixStyles();
    void updateAdvancedVisibility();

    static juce::String midiToNoteName(int midiNote);
    static juce::String detectChordLabel(
        const std::array<FretMIDIProcessor::VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES>& voices);

    FretMIDIProcessor& proc;
    juce::AudioProcessorValueTreeState& apvts;

    // Declare LookAndFeel BEFORE child components so destruction order is guaranteed safe
    FretMIDILookAndFeel lnf;

    // One-Click Studio Preset Pills in header
    std::array<juce::TextButton, 5> presetPills;
    int activePresetIdx{0};

    // Header actions
    juce::TextButton audioSetupButton{"64 smp"};
    juce::TextButton studioModeButton{"Live"};
    juce::TextButton learnGuitarButton{"Learn"};
    juce::TextButton tunerButton{"Tuner"};
    juce::TextButton calibrateButton{"Levels"};
    juce::TextButton advancedButton{"Pro +"};
    juce::TextButton panicButton{"All Off"};
    juce::TextButton learnSkipButton{"Skip String"};
    juce::TextButton learnResetButton{"Reset Profile"};
    bool showAdvanced{false};

    // Core Simple-View Controls (Row 1: Input/Gate/Sens/Multi-Layer Synths/Hear Guitar)
    juce::Slider inputGainSlider;
    juce::Slider gateSlider;
    juce::Slider sensSlider;
    std::array<juce::TextButton, 5> synthPills;
    juce::ToggleButton dryThruButton{"Hear Guitar"};

    juce::Label gainLabel{"", "INPUT GAIN"};
    juce::Label gateLabel{"", "NOISE GATE"};
    juce::Label sensLabel{"", "SENSITIVITY"};
    juce::Label synthLabel{"", "SYNTHS (LAYER ANY)"};

    // Simple-View Performance Strip (Row 2: Octave Shift, Velocity Feel, BASS OCT, Smart Sustain Hold, Slide)
    juce::Label octaveLabel{"", "OCTAVE SHIFT"};
    juce::Label velocityLabel{"", "VELOCITY FEEL"};
    juce::Label bassOctLabel{"", "BASS OCT"};
    juce::Label holdLabel{"", "SMART SUSTAIN"};
    juce::Label timbreMiniLabel{"", "SLIDE CC74"};

    std::array<juce::TextButton, 5> octavePills;
    std::array<juce::TextButton, 4> velocityPills;
    juce::TextButton bassOctButton{"BASS -1"};
    juce::TextButton holdButton{"HOLD (CC64)"};

    // Advanced Controls (cleanly hidden behind Advanced drawer by default)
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

    // Virtual Hexaphonic Per-String Split/Mute Matrix (Row 3 in Advanced Pro Drawer)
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
    std::unique_ptr<SliderAtt> gateAtt, sensAtt, gainAtt;
    std::unique_ptr<ButtonAtt> dryThruAtt, timbreAtt, hexMpeAtt, virtualMpeAtt;
    std::array<std::unique_ptr<ButtonAtt>, 5> synthLayerAtt;

    // Live UI telemetry cache (updated at 30 Hz on message thread)
    std::array<FretMIDIProcessor::VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES> cachedVoices{};
    FretMIDIProcessor::TunerUI cachedTuner{};
    FretMIDIProcessor::BassOctUI cachedBassOct{};
    fretmidi::AutoCalibrator::Telemetry cachedCal{};
    fretmidi::GuitarFingerprintWizard::Snapshot cachedLearn{};
    bool cachedLearnActive{false};
    bool cachedGuitarCalibrated{false};
    bool cachedStudioMode{false};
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
    int cachedOctaveIdx{2};
    int cachedVelocityIdx{0};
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

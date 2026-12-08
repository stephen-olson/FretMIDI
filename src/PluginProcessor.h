#pragma once

#include "dsp/AutoCalibrator.h"
#include "dsp/FeltEngineBinding.h"
#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <memory>
#include <vector>

class FretMIDIProcessor : public juce::AudioProcessor {
public:
    FretMIDIProcessor();
    ~FretMIDIProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return true; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return static_cast<int>(fretmidi::kSoundscapes.size()); }
    int getCurrentProgram() override { return currentPresetIndex.load(std::memory_order_relaxed); }
    void setCurrentProgram(int index) override { applyPreset(index); }
    const juce::String getProgramName(int index) override;
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState& getAPVTS() { return apvts; }
    float rawParam(fretmidi::ParamId id) const noexcept { return paramPtrs[static_cast<size_t>(id)]->load(std::memory_order_relaxed); }
    void setPlainParam(fretmidi::ParamId id, float plainVal);
    void applyPreset(int presetIndex);

    struct UserPresetInfo { juce::String code, name; bool vocal{false}; juce::String xmlState; };
    const std::vector<UserPresetInfo>& getUserPresets() const { return userPresets; }
    int saveCurrentAsUserPreset(int overwriteSlot = -1);
    bool applyUserPreset(int userIdx);
    void deleteUserPreset(int userIdx);
    int getActiveUserPresetIndex() const { return activeUserPresetIndex.load(std::memory_order_relaxed); }
    void clearActiveUserPresetIndex() { activeUserPresetIndex.store(-1, std::memory_order_relaxed); }

    bool isVocalMode() const { return rawParam(fretmidi::ParamId::InputMode) > 0.5f; }
    bool isSpeakerSafeActive() const { return rawParam(fretmidi::ParamId::SpeakerSafe) > 0.5f; }
    bool isStudioMode() const { return rawParam(fretmidi::ParamId::StudioMode) > 0.5f; }
    void setStudioMode(bool enabled) { setPlainParam(fretmidi::ParamId::StudioMode, static_cast<float>(enabled)); }
    bool isStandaloneApp() const { return wrapperType == wrapperType_Standalone || wrapperType == wrapperType_Undefined; }

    using VoiceUI   = fretmidi::MidiStateMachine::ActiveVoiceSnapshot;
    using TunerUI   = fretmidi::GuitarMidiEngine::TunerReading;
    using BassOctUI = fretmidi::MidiStateMachine::BassOctaveSnapshot;
    struct UiTelemetry {
        std::array<VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES> voices{};
        std::array<int, fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES> harmNotes{};
        int harmCount{0}, synthActiveVoices{0}, activeInputChannels{2};
        TunerUI tuner{};
        BassOctUI bassOct{};
        float bleedErleDb{0.0f}, inputRms{0.0f}, cpuPercent{0.0f}, brightness{0.5f};
        bool bleedDelayLocked{false}, sustainActive{false};
    };

    UiTelemetry getUiTelemetry() const noexcept { return uiSnap.read(); }
    float getInputPeak() const { return uiInputPeak.load(std::memory_order_relaxed); }
    void resetInputPeak() { uiInputPeak.store(0.0f, std::memory_order_relaxed); }
    bool isVirtualMidiActive() const;
    void applyPendingLatencyOnMessageThread();

    static constexpr int kScopeSize = 512, kMaxRecordedEvents = 262144;
    void copySynthScope(float* dst, int numSamples) const;
    void triggerPanic() { panicRequested.store(true, std::memory_order_release); }
    void startMidiRecording();
    void stopMidiRecording() { midiRecording.store(false, std::memory_order_release); }
    bool isMidiRecording() const { return midiRecording.load(std::memory_order_acquire); }
    int getRecordedNoteCount() const { return recNoteOnCount.load(std::memory_order_acquire); }
    bool exportRecordedMidiToFile(const juce::File& file);

    void setTunerMode(bool enabled) { tunerMode.store(enabled, std::memory_order_release); }
    bool isTunerMode() const { return tunerMode.load(std::memory_order_acquire); }
    void startAutoCalibrate() { calibrator.requestStart(rawParam(fretmidi::ParamId::InputGainDb)); }
    void cancelAutoCalibrate() { calibrator.requestCancel(); }
    fretmidi::AutoCalibrator::Telemetry getCalibrationTelemetry() const { return calibrator.getTelemetry(); }
    bool consumeCalibrationResult(fretmidi::AutoCalibrator::Telemetry& out) { return calibrator.consumeResult(out); }
    void acknowledgeCalibrationIdle() { calibrator.acknowledgeIdle(); }

    void startLearnGuitar() { tunerMode.store(false, std::memory_order_release); learnWizard.requestStart(); }
    void cancelLearnGuitar() { learnWizard.requestCancel(); }
    void skipLearnGuitarString() { learnWizard.requestSkipString(); }
    void resetGuitarProfile();
    bool isLearnGuitarActive() const { return learnWizard.isActive(); }
    bool isGuitarProfileCalibrated() const { return uiGuitarProfileCalibrated.load(std::memory_order_acquire); }
    fretmidi::GuitarFingerprintWizard::Snapshot getLearnGuitarSnapshot() const { return learnWizard.getSnapshot(); }
    bool pollAndPersistCompletedGuitarProfile();

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    static juce::File getAppDataFile(const char* filename);
    void updateEngineConfigFromParams();
    void clearScopeRing() noexcept;
    void loadGuitarProfileFromDisk();
    void saveGuitarProfileToDisk(const fretmidi::GuitarProfile& p);
    void loadUserPresetsFromDisk();
    void saveUserPresetsToDisk();

    juce::AudioProcessorValueTreeState apvts;
    std::array<std::atomic<float>*, fretmidi::kNumParams> paramPtrs{};
    fretmidi::GuitarMidiEngine engine;
    fretmidi::MidiStateMachine::Config lastPushedCfg{};
    fretmidi::AutoCalibrator calibrator;
    fretmidi::GuitarFingerprintWizard learnWizard;
    fretmidi::GuitarProfile activeGuitarProfile{};
    fretmidi::MidiHarmonizer harmonizer;
    fretmidi::PreviewSynth previewSynth;
    fretmidi::SynthBleedCanceller bleedCanceller;
    std::atomic<int> currentPresetIndex{0}, activeUserPresetIndex{-1}, pendingLatencySamples{-1};
    std::vector<UserPresetInfo> userPresets{};
    double lastSampleRate{44100.0};
    bool hasPushedCfg{false}, lastLatencyStudioMode{false}, wasLearnMode{false}, midiSustainPedalDown{false}, wasPlaying{false}, wasTunerMode{false}, wasMidiRecording{false};
    std::atomic<bool> uiGuitarProfileCalibrated{false}, panicRequested{false}, tunerMode{false}, midiRecording{false}, recResetRequested{false};

    std::vector<float> rawMonoInput, monoInput;
    std::array<fretmidi::GuitarMidiEngine::TimestampedMidiEvent, fretmidi::GuitarMidiEngine::MAX_OUT_EVENTS> eventScratch{}, harmEventScratch{};
    float smoothedInputGain{1.0f}, smoothedDryGain{0.0f}, lastPublishedSpkFloor{-1.0f}, smoothedRms{0.0f}, smoothedCpu{0.0f};
    float inCh0Env{0.0f}, inCh1Env{0.0f}, inChWeightL{0.5f}, inChWeightR{0.5f};
    TunerUI lastTuner{};

    struct RecordedMidiEvent { uint64_t sampleTime{0}; uint8_t type{0}, channel{1}; uint16_t data1{60}; uint8_t data2{0}; };
    std::vector<RecordedMidiEvent> recEvents{};
    std::atomic<uint32_t> recWriteInFlight{0};
    std::atomic<int> recEventCount{0}, recNoteOnCount{0}, synthScopeWrite{0};
    std::atomic<double> recSampleRate{48000.0}, recHostBpm{120.0};
    uint64_t recSampleCursor{0};
    fretmidi::SeqLock<UiTelemetry> uiSnap{};
    std::atomic<float> uiInputPeak{0.0f};
    std::array<std::atomic<float>, kScopeSize> synthScopeRing{};
    int synthScopeDecimCounter{0};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(FretMIDIProcessor)
};

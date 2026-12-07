#pragma once

#include "dsp/AutoCalibrator.h"
#include "dsp/GuitarMidiEngine.h"
#include "dsp/MidiHarmonizer.h"
#include "dsp/PreviewSynth.h"
#include "dsp/SynthBleedCanceller.h"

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

    int getNumPrograms() override { return 8; }
    int getCurrentProgram() override { return currentPresetIndex.load(std::memory_order_relaxed); }
    void setCurrentProgram(int index) override { applyPreset(index); }
    const juce::String getProgramName(int index) override;
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState& getAPVTS() { return apvts; }
    void applyPreset(int presetIndex);

    struct UserPresetInfo {
        juce::String code;      // "U1" .. "U8"
        juce::String name;      // e.g. "Tape + Glass"
        bool vocal{false};
        juce::String xmlState;
    };
    const std::vector<UserPresetInfo>& getUserPresets() const { return userPresets; }
    int saveCurrentAsUserPreset(int overwriteSlot = -1);
    bool applyUserPreset(int userIdx);
    void deleteUserPreset(int userIdx);
    int getActiveUserPresetIndex() const { return activeUserPresetIndex.load(std::memory_order_relaxed); }
    void clearActiveUserPresetIndex() { activeUserPresetIndex.store(-1, std::memory_order_relaxed); }

    bool isVocalMode() const {
        return params.inputMode != nullptr && params.inputMode->load(std::memory_order_relaxed) > 0.5f;
    }
    bool isStandaloneApp() const {
        return wrapperType == wrapperType_Standalone || wrapperType == wrapperType_Undefined;
    }

    struct VoiceUI {
        bool active{false};
        int midiNote{0};
        int emittedMidiNote{0};
        float continuousMidi{0.0f};
        float bendSemitones{0.0f};
        float velocity{0.0f};
        int channel{1};
        bool latched{false};
        int stringIndex{-1};
        uint8_t articulation{0};
    };

    struct TunerUI {
        bool detected{false};
        int midiNote{40};
        float cents{0.0f};
        float freqHz{82.4069f};
        float confidence{0.0f};
    };

    struct BassOctUI {
        bool active{false};
        int emittedMidiNote{0};
        int channel{8};
    };

    std::array<VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES> getVoiceTelemetry() const;
    int getActiveHarmonyNotes(int* outNotes, int maxN) const;
    float getBleedErleDb() const { return uiBleedErleDb.load(std::memory_order_relaxed); }
    bool isBleedDelayLocked() const { return uiBleedDelayLocked.load(std::memory_order_relaxed); }
    int getSynthActiveVoices() const { return uiSynthActiveVoices.load(std::memory_order_relaxed); }
    bool isSpeakerSafeActive() const {
        return params.speakerSafe != nullptr && params.speakerSafe->load(std::memory_order_relaxed) > 0.5f;
    }
    TunerUI getTunerTelemetry() const;
    BassOctUI getBassOctaveTelemetry() const;
    float getInputRms() const { return uiInputRms.load(std::memory_order_relaxed); }
    float getInputPeak() const { return uiInputPeak.load(std::memory_order_relaxed); }
    void resetInputPeak() { uiInputPeak.store(0.0f, std::memory_order_relaxed); }
    float getCpuLoadPercent() const { return uiCpuPercent.load(std::memory_order_relaxed); }
    float getBrightnessNorm() const { return uiBrightness.load(std::memory_order_relaxed); }
    bool isSustainActive() const { return uiSustainActive.load(std::memory_order_relaxed); }
    int getEngineArchVersion() const { return engine.getArchVersion(); }
    bool isVirtualMidiActive() const;
    int getActiveInputChannels() const { return uiActiveInputChannels.load(std::memory_order_relaxed); }
    void applyPendingLatencyOnMessageThread();

    // Lock-free real-time audio oscilloscope ring buffers (guitar input & wet synth output)
    static constexpr int kScopeSize = 512;
    void copyInputScope(float* dst, int numSamples) const;
    void copySynthScope(float* dst, int numSamples) const;

    void triggerPanic() { panicRequested.store(true, std::memory_order_release); }

    // Lock-free Zero-Alloc Live MIDI Take Recorder + Standard .mid Exporter (262,144 events = 12+ min full MPE!)
    static constexpr int kMaxRecordedEvents = 262144;
    void startMidiRecording();
    void stopMidiRecording();
    bool isMidiRecording() const { return midiRecording.load(std::memory_order_acquire); }
    int getRecordedNoteCount() const { return recNoteOnCount.load(std::memory_order_acquire); }
    int getRecordedEventCount() const { return recEventCount.load(std::memory_order_acquire); }
    bool exportRecordedMidiToFile(const juce::File& file);

    // Lock-free Built-In Mute Pro Chromatic Tuner API
    void setTunerMode(bool enabled) { tunerMode.store(enabled, std::memory_order_release); }
    bool isTunerMode() const { return tunerMode.load(std::memory_order_acquire); }

    // Lock-free One-Click Auto-Calibrate Guitar Wizard API
    void startAutoCalibrate();
    void cancelAutoCalibrate();
    fretmidi::AutoCalibrator::Telemetry getCalibrationTelemetry() const { return calibrator.getTelemetry(); }
    bool consumeCalibrationResult(fretmidi::AutoCalibrator::Telemetry& out) { return calibrator.consumeResult(out); }
    void acknowledgeCalibrationIdle() { calibrator.acknowledgeIdle(); }

    // Lock-free 5-Second "Learn My Guitar" 6-String Fingerprint Wizard API (v10)
    void startLearnGuitar();
    void cancelLearnGuitar();
    void skipLearnGuitarString();
    void resetGuitarProfile();
    bool isLearnGuitarActive() const { return learnWizard.isActive(); }
    bool isGuitarProfileCalibrated() const { return uiGuitarProfileCalibrated.load(std::memory_order_acquire); }
    fretmidi::GuitarFingerprintWizard::Snapshot getLearnGuitarSnapshot() const { return learnWizard.getSnapshot(); }
    bool pollAndPersistCompletedGuitarProfile();
    void setStudioMode(bool enabled);
    bool isStudioMode() const;

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    void updateEngineConfigFromParams();
    void loadGuitarProfileFromDisk();
    void saveGuitarProfileToDisk(const fretmidi::GuitarProfile& p);
    static juce::File getGuitarProfileFile();
    void loadUserPresetsFromDisk();
    void saveUserPresetsToDisk();
    static juce::File getUserPresetsFile();

    juce::AudioProcessorValueTreeState apvts;
    struct CachedParams {
        std::atomic<float>* inputMode{nullptr};
        std::atomic<float>* trackingMode{nullptr};
        std::atomic<float>* noiseGateDb{nullptr};
        std::atomic<float>* sensitivity{nullptr};
        std::atomic<float>* tuningRange{nullptr};
        std::array<std::atomic<float>*, 6> openMidi{};
        std::atomic<float>* splitZone{nullptr};
        std::atomic<float>* inputProfile{nullptr};
        std::atomic<float>* bendMode{nullptr};
        std::atomic<float>* bendRange{nullptr};
        std::atomic<float>* bendDeadzone{nullptr};
        std::atomic<float>* midiChannel{nullptr};
        std::atomic<float>* emitTimbre{nullptr};
        std::atomic<float>* emitPressure{nullptr};
        std::atomic<float>* virtualMpeOut{nullptr};
        std::atomic<float>* dryThru{nullptr};
        std::atomic<float>* dryLevel{nullptr};
        std::atomic<float>* speakerSafe{nullptr};
        std::atomic<float>* previewSynthPatch{nullptr};
        std::array<std::atomic<float>*, 5> synthLayer{};
        std::atomic<float>* synthSpace{nullptr};
        std::atomic<float>* synthReverbTone{nullptr};
        std::atomic<float>* synthShimmer{nullptr};
        std::atomic<float>* synthShimmerColor{nullptr};
        std::atomic<float>* synthTone{nullptr};
        std::atomic<float>* synthRes{nullptr};
        std::atomic<float>* synthDrive{nullptr};
        std::atomic<float>* synthDriveBias{nullptr};
        std::atomic<float>* synthWarp{nullptr};
        std::atomic<float>* synthWarpRate{nullptr};
        std::atomic<float>* synthDelay{nullptr};
        std::atomic<float>* synthDelayTime{nullptr};
        std::atomic<float>* synthSplicer{nullptr};
        std::atomic<float>* synthSplicerMode{nullptr};
        std::atomic<float>* synthSwell{nullptr};
        std::atomic<float>* synthGlide{nullptr};
        std::atomic<float>* synthBpm{nullptr};
        std::atomic<float>* synthMix{nullptr};
        std::atomic<float>* bassSplit{nullptr};
        std::atomic<float>* padFreeze{nullptr};
        std::atomic<float>* pitchQuantize{nullptr};
        std::atomic<float>* harmMode{nullptr};
        std::atomic<float>* harmKey{nullptr};
        std::atomic<float>* harmScale{nullptr};
        std::atomic<float>* harmIntervals{nullptr};
        std::atomic<float>* harmSnap{nullptr};
        std::atomic<float>* harmMix{nullptr};
        std::atomic<float>* inputGainDb{nullptr};
        std::atomic<float>* octaveShift{nullptr};
        std::atomic<float>* velocityMode{nullptr};
        std::atomic<float>* sustainHold{nullptr};
        std::atomic<float>* bassOctave{nullptr};
        std::atomic<float>* scaleType{nullptr};
        std::atomic<float>* scaleRoot{nullptr};
        std::atomic<float>* hexStringMpe{nullptr};
        std::atomic<float>* studioMode{nullptr};
        std::atomic<float>* inputChannelMode{nullptr};
        std::array<std::atomic<float>*, 6> strMode{};
    } params;
    fretmidi::GuitarMidiEngine engine;
    fretmidi::MidiStateMachine::Config lastPushedCfg{};
    bool hasPushedCfg{false};
    fretmidi::AutoCalibrator calibrator;
    fretmidi::GuitarFingerprintWizard learnWizard;
    fretmidi::GuitarProfile activeGuitarProfile{};
    fretmidi::MidiHarmonizer harmonizer;
    fretmidi::PreviewSynth previewSynth;
    fretmidi::SynthBleedCanceller bleedCanceller;
    std::atomic<int> currentPresetIndex{0};
    std::atomic<int> activeUserPresetIndex{-1};
    std::vector<UserPresetInfo> userPresets{};
    double lastSampleRate{44100.0};
    bool lastLatencyStudioMode{false};
    bool wasLearnMode{false};
    std::atomic<bool> uiGuitarProfileCalibrated{false};

    std::vector<float> rawMonoInput;
    std::vector<float> monoInput;
    std::array<fretmidi::GuitarMidiEngine::TimestampedMidiEvent,
               fretmidi::GuitarMidiEngine::MAX_OUT_EVENTS> eventScratch{};
    std::array<fretmidi::GuitarMidiEngine::TimestampedMidiEvent,
               fretmidi::GuitarMidiEngine::MAX_OUT_EVENTS> harmEventScratch{};

    float smoothedInputGain{1.0f};
    float smoothedDryGain{0.0f};
    float inCh0Env{0.0f};
    float inCh1Env{0.0f};
    float inChWeightL{0.5f};
    float inChWeightR{0.5f};
    float lastPublishedSpkFloor{-1.0f};
    bool midiSustainPedalDown{false};
    bool wasPlaying{false};
    bool wasTunerMode{false};
    std::atomic<bool> panicRequested{false};
    std::atomic<bool> tunerMode{false};
    std::atomic<int> pendingLatencySamples{-1};
    std::atomic<int> uiActiveInputChannels{2};

    // Zero-allocation fixed-capacity full-MPE MIDI take recorder (heap-allocated once in constructor)
    struct RecordedMidiEvent {
        uint64_t sampleTime{0};
        uint8_t type{0};      // 0=NoteOn, 1=NoteOff, 2=PitchBend, 3=CC74, 4=Pressure
        uint8_t channel{1};   // 1..16
        uint16_t data1{60};   // note / cc / 14-bit pitch wheel
        uint8_t data2{0};     // velocity / value
    };
    std::vector<RecordedMidiEvent> recEvents{};
    std::atomic<bool> midiRecording{false};
    std::atomic<bool> recResetRequested{false};
    std::atomic<uint32_t> recWriteInFlight{0};
    std::atomic<int> recEventCount{0};
    std::atomic<int> recNoteOnCount{0};
    std::atomic<double> recSampleRate{48000.0};
    std::atomic<double> recHostBpm{120.0};
    uint64_t recSampleCursor{0};
    bool wasMidiRecording{false};

    struct AtomicVoice {
        std::atomic<bool> active{false};
        std::atomic<int> midiNote{0};
        std::atomic<int> emittedMidiNote{0};
        std::atomic<float> continuousMidi{0.0f};
        std::atomic<float> bendSemitones{0.0f};
        std::atomic<float> velocity{0.0f};
        std::atomic<int> channel{1};
        std::atomic<bool> latched{false};
        std::atomic<int> stringIndex{-1};
        std::atomic<uint8_t> articulation{0};
    };
    std::array<AtomicVoice, fretmidi::MidiStateMachine::MAX_VOICES> uiVoices;
    std::array<std::atomic<int>, fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES> uiHarmNotes{};
    std::atomic<int> uiHarmCount{0};
    std::atomic<float> uiBleedErleDb{0.0f};
    std::atomic<bool> uiBleedDelayLocked{false};
    std::atomic<int> uiSynthActiveVoices{0};
    std::atomic<bool> uiBassOctActive{false};
    std::atomic<int> uiBassOctMidi{0};
    std::atomic<int> uiBassOctChannel{8};
    std::atomic<bool> uiTunerDetected{false};
    std::atomic<int> uiTunerMidi{40};
    std::atomic<float> uiTunerCents{0.0f};
    std::atomic<float> uiTunerFreqHz{82.4069f};
    std::atomic<float> uiTunerConfidence{0.0f};
    std::atomic<float> uiInputRms{0.0f};
    std::atomic<float> uiInputPeak{0.0f};
    std::atomic<float> uiCpuPercent{0.0f};
    std::atomic<float> uiBrightness{0.5f};
    std::atomic<bool> uiSustainActive{false};

    std::array<std::atomic<float>, kScopeSize> inputScopeRing{};
    std::atomic<int> inputScopeWrite{0};
    std::array<std::atomic<float>, kScopeSize> synthScopeRing{};
    std::atomic<int> synthScopeWrite{0};
    int scopeDecimCounter{0};
    int synthScopeDecimCounter{0};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(FretMIDIProcessor)
};

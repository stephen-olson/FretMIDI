#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "StandaloneBridge.h"
#include "dsp/ModelWeights.h"

#include <chrono>
#if JUCE_MAC
#include <CoreMIDI/CoreMIDI.h>
#endif

namespace {
#if JUCE_MAC
// Shared ref-counted direct Apple CoreMIDI virtual output port exposed from BOTH VST3 & Standalone!
// Uses Apple CoreMIDI C API directly (bypassing JUCE 8's universal_midi_packets::Endpoints
// DeletedAtShutdown singleton, which crashes on 2nd VST3 instantiation after Undo/reload in Live).
// Zero heap allocations on the audio thread; delivers true 6-string MPE (Ch 2..7 + PB + CC74).
struct SharedVirtualMpePort {
    juce::CriticalSection lock;
    MIDIClientRef client{0};
    MIDIEndpointRef source{0};
    int refCount{0};

    void acquire() {
        const juce::ScopedLock sl(lock);
        if (refCount++ == 0) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            if (MIDIClientCreate(CFSTR("FretMIDI"), nullptr, nullptr, &client) == noErr && client != 0) {
                if (MIDISourceCreate(client, CFSTR("FretMIDI MPE Out"), &source) == noErr && source != 0) {
                    // Persistent unique ID + DisplayName so Ableton Live 12's ALMidiIO
                    // enumerates 'FretMIDI MPE Out' immediately and remembers Track + MPE!
                    MIDIObjectSetIntegerProperty(source, kMIDIPropertyUniqueID, static_cast<SInt32>(0x46726D4D));
                    MIDIObjectSetStringProperty(source, kMIDIPropertyDisplayName, CFSTR("FretMIDI MPE Out"));
                } else {
                    source = 0;
                    MIDIClientDispose(client);
                    client = 0;
                }
            }
#pragma clang diagnostic pop
        }
    }

    void release() {
        const juce::ScopedLock sl(lock);
        if (refCount > 0 && --refCount == 0) {
            if (source != 0) {
                MIDIEndpointDispose(source);
                source = 0;
            }
            if (client != 0) {
                MIDIClientDispose(client);
                client = 0;
            }
        }
    }

    bool isActive() {
        const juce::ScopedLock sl(lock);
        return source != 0;
    }

    struct RawMidiMsg {
        Byte data[4]{};
        ByteCount len{0};
    };

    void sendBatchAudioThreadSafe(const RawMidiMsg* msgs, int count) {
        if (count <= 0) return;
        // Non-blocking try-lock + stack packet list: audio thread NEVER blocks or allocates!
        // Packs all simultaneous 6-string MPE events into ONE atomic CoreMIDI MIDIReceived() call!
        const juce::ScopedTryLock tl(lock);
        if (tl.isLocked() && source != 0) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            alignas(4) Byte pktBuf[2048];
            auto* pktList = reinterpret_cast<MIDIPacketList*>(pktBuf);
            MIDIPacket* pkt = MIDIPacketListInit(pktList);
            bool hasQueued = false;
            for (int i = 0; i < count; ++i) {
                if (msgs[i].len == 0 || msgs[i].len > 4) continue;
                MIDIPacket* next = MIDIPacketListAdd(pktList, sizeof(pktBuf), pkt, 0,
                                                     msgs[i].len, msgs[i].data);
                if (next == nullptr) {
                    if (hasQueued) MIDIReceived(source, pktList);
                    pkt = MIDIPacketListInit(pktList);
                    next = MIDIPacketListAdd(pktList, sizeof(pktBuf), pkt, 0,
                                             msgs[i].len, msgs[i].data);
                }
                if (next != nullptr) {
                    pkt = next;
                    hasQueued = true;
                }
            }
            if (hasQueued) {
                MIDIReceived(source, pktList);
            }
#pragma clang diagnostic pop
        }
    }
};

SharedVirtualMpePort& getSharedMpePort() {
    static SharedVirtualMpePort instance;
    return instance;
}
#endif

static const char* kPresetNames[5] = {
    "Ableton MPE Poly",
    "Piano / Keys Snap",
    "Lead Shred Mono",
    "Tight Rock / Palm-Mute",
    "Lush Pad + Expression",
};
}  // namespace

FretMIDIProcessor::FretMIDIProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, juce::Identifier("FretMIDI"), createParameterLayout()) {
    // Cache all 28 raw atomic parameter pointers once in ctor (zero map lookups on audio thread!)
    params.trackingMode  = apvts.getRawParameterValue("trackingMode");
    params.noiseGateDb   = apvts.getRawParameterValue("noiseGateDb");
    params.sensitivity   = apvts.getRawParameterValue("sensitivity");
    params.tuningRange   = apvts.getRawParameterValue("tuningRange");
    params.splitZone     = apvts.getRawParameterValue("splitZone");
    params.inputProfile  = apvts.getRawParameterValue("inputProfile");
    params.bendMode      = apvts.getRawParameterValue("bendMode");
    params.bendRange     = apvts.getRawParameterValue("bendRange");
    params.bendDeadzone  = apvts.getRawParameterValue("bendDeadzone");
    params.midiChannel   = apvts.getRawParameterValue("midiChannel");
    params.emitTimbre    = apvts.getRawParameterValue("emitTimbre");
    params.emitPressure  = apvts.getRawParameterValue("emitPressure");
    params.virtualMpeOut     = apvts.getRawParameterValue("virtualMpeOut");
    params.dryThru           = apvts.getRawParameterValue("dryThru");
    params.previewSynthPatch = apvts.getRawParameterValue("previewSynthPatch");
    static constexpr const char* kSynthLayerIds[5] = {
        "synthRhodes", "synthPad", "synthBass", "synthVangelis", "synthCat"
    };
    for (int i = 0; i < 5; ++i) {
        params.synthLayer[static_cast<size_t>(i)] = apvts.getRawParameterValue(kSynthLayerIds[i]);
    }
    params.inputGainDb       = apvts.getRawParameterValue("inputGainDb");
    params.octaveShift   = apvts.getRawParameterValue("octaveShift");
    params.velocityMode  = apvts.getRawParameterValue("velocityMode");
    params.sustainHold   = apvts.getRawParameterValue("sustainHold");
    params.bassOctave    = apvts.getRawParameterValue("bassOctave");
    params.scaleType     = apvts.getRawParameterValue("scaleType");
    params.scaleRoot     = apvts.getRawParameterValue("scaleRoot");
    params.hexStringMpe  = apvts.getRawParameterValue("hexStringMpe");
    params.studioMode    = apvts.getRawParameterValue("studioMode");
    for (int s = 0; s < 6; ++s) {
        params.strMode[static_cast<size_t>(s)] =
            apvts.getRawParameterValue("strMode" + juce::String(s));
    }

    engine.loadWeights(fretmidi::MODEL_WEIGHTS_DATA, fretmidi::MODEL_WEIGHTS_SIZE);
    if (fretmidi::AUX_WEIGHTS_0_DATA != nullptr && fretmidi::AUX_WEIGHTS_0_SIZE > 0) {
        engine.loadAuxBrain(0, fretmidi::AUX_WEIGHTS_0_DATA, fretmidi::AUX_WEIGHTS_0_SIZE, 0.25f);
    }
    if (fretmidi::AUX_WEIGHTS_1_DATA != nullptr && fretmidi::AUX_WEIGHTS_1_SIZE > 0) {
        engine.loadAuxBrain(1, fretmidi::AUX_WEIGHTS_1_DATA, fretmidi::AUX_WEIGHTS_1_SIZE, 0.0f);
    }
    engine.setEnsembleWeights(0.75f, 0.25f, 0.0f);
    loadGuitarProfileFromDisk();

    if (wrapperType == wrapperType_Standalone) {
        if (auto* pRh = apvts.getParameter("synthRhodes")) {
            pRh->setValueNotifyingHost(1.0f);
        }
    }

#if JUCE_MAC
    getSharedMpePort().acquire();
#endif
}

FretMIDIProcessor::~FretMIDIProcessor() {
#if JUCE_MAC
    getSharedMpePort().release();
#endif
}

bool FretMIDIProcessor::isVirtualMidiActive() const {
#if JUCE_MAC
    const bool enabled = (params.virtualMpeOut->load(std::memory_order_relaxed) > 0.5f);
    return enabled && getSharedMpePort().isActive();
#else
    return false;
#endif
}

void FretMIDIProcessor::startAutoCalibrate() {
    float curGainDb = params.inputGainDb->load(std::memory_order_relaxed);
    calibrator.requestStart(curGainDb);
}

void FretMIDIProcessor::cancelAutoCalibrate() {
    calibrator.requestCancel();
}

void FretMIDIProcessor::startLearnGuitar() {
    tunerMode.store(false, std::memory_order_release);
    learnWizard.requestStart();
}

void FretMIDIProcessor::cancelLearnGuitar() {
    learnWizard.requestCancel();
}

void FretMIDIProcessor::skipLearnGuitarString() {
    learnWizard.requestSkipString();
}

void FretMIDIProcessor::resetGuitarProfile() {
    fretmidi::GuitarProfile generic;
    generic.resetToGeneric();
    activeGuitarProfile = generic;
    engine.setGuitarProfile(generic);
    uiGuitarProfileCalibrated.store(false, std::memory_order_release);
    auto f = getGuitarProfileFile();
    if (f.existsAsFile()) f.deleteFile();
}

bool FretMIDIProcessor::pollAndPersistCompletedGuitarProfile() {
    fretmidi::GuitarProfile prof{};
    if (!learnWizard.consumeCompletedProfile(prof)) return false;
    activeGuitarProfile = prof;
    engine.setGuitarProfile(prof);
    uiGuitarProfileCalibrated.store(prof.calibrated, std::memory_order_release);
    saveGuitarProfileToDisk(prof);
    return true;
}

void FretMIDIProcessor::setStudioMode(bool enabled) {
    if (auto* p = apvts.getParameter("studioMode")) {
        p->setValueNotifyingHost(enabled ? 1.0f : 0.0f);
    }
}

bool FretMIDIProcessor::isStudioMode() const {
    return params.studioMode != nullptr && params.studioMode->load(std::memory_order_relaxed) > 0.5f;
}

juce::File FretMIDIProcessor::getGuitarProfileFile() {
    auto dir = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                   .getChildFile("Application Support")
                   .getChildFile("FretMIDI");
    if (!dir.exists()) dir.createDirectory();
    return dir.getChildFile("guitar_profile.json");
}

void FretMIDIProcessor::saveGuitarProfileToDisk(const fretmidi::GuitarProfile& p) {
    auto* root = new juce::DynamicObject();
    root->setProperty("calibrated", p.calibrated);
    juce::Array<juce::var> validArr, rmsArr, boostArr, meanArr, invVarArr;
    for (int s = 0; s < 6; ++s) {
        validArr.add(p.stringValid[static_cast<size_t>(s)]);
        rmsArr.add(p.stringRms[static_cast<size_t>(s)]);
        boostArr.add(p.stringOnsetBoost[static_cast<size_t>(s)]);
        juce::Array<juce::var> mRow, ivRow;
        for (int f = 0; f < 4; ++f) {
            mRow.add(p.timbreMean[static_cast<size_t>(s)][static_cast<size_t>(f)]);
            ivRow.add(p.timbreInvVar[static_cast<size_t>(s)][static_cast<size_t>(f)]);
        }
        meanArr.add(mRow);
        invVarArr.add(ivRow);
    }
    root->setProperty("stringValid", validArr);
    root->setProperty("stringRms", rmsArr);
    root->setProperty("stringOnsetBoost", boostArr);
    root->setProperty("timbreMean", meanArr);
    root->setProperty("timbreInvVar", invVarArr);
    getGuitarProfileFile().replaceWithText(juce::JSON::toString(juce::var(root)));
}

void FretMIDIProcessor::loadGuitarProfileFromDisk() {
    auto f = getGuitarProfileFile();
    if (!f.existsAsFile()) return;
    auto parsed = juce::JSON::parse(f.loadFileAsString());
    auto* obj = parsed.getDynamicObject();
    if (!obj) return;
    fretmidi::GuitarProfile p;
    p.resetToGeneric();
    p.calibrated = static_cast<bool>(obj->getProperty("calibrated"));
    auto validArr = obj->getProperty("stringValid");
    auto rmsArr = obj->getProperty("stringRms");
    auto meanArr = obj->getProperty("timbreMean");
    auto ivArr = obj->getProperty("timbreInvVar");
    if (validArr.isArray() && rmsArr.isArray() && meanArr.isArray() && ivArr.isArray()) {
        for (int s = 0; s < 6; ++s) {
            p.stringValid[static_cast<size_t>(s)] = static_cast<bool>(validArr[s]);
            p.stringRms[static_cast<size_t>(s)] = static_cast<float>(rmsArr[s]);
            if (meanArr[s].isArray() && ivArr[s].isArray()) {
                for (int k = 0; k < 4; ++k) {
                    p.timbreMean[static_cast<size_t>(s)][static_cast<size_t>(k)] = static_cast<float>(meanArr[s][k]);
                    p.timbreInvVar[static_cast<size_t>(s)][static_cast<size_t>(k)] = static_cast<float>(ivArr[s][k]);
                }
            }
        }
        p.finalizeCalibration();
        activeGuitarProfile = p;
        engine.setGuitarProfile(p);
        uiGuitarProfileCalibrated.store(p.calibrated, std::memory_order_release);
    }
}

const juce::String FretMIDIProcessor::getProgramName(int index) {
    if (index >= 0 && index < 5) return kPresetNames[index];
    return kPresetNames[0];
}

void FretMIDIProcessor::applyPreset(int presetIndex) {
    currentPresetIndex = std::clamp(presetIndex, 0, 4);

    auto setParam = [this](const char* id, float plainVal) {
        if (auto* p = apvts.getParameter(id)) {
            p->setValueNotifyingHost(p->convertTo0to1(plainVal));
        }
    };

    switch (currentPresetIndex) {
        case 0:  // Ableton MPE Poly (flagship default)
            setParam("trackingMode", 0.0f);
            setParam("bendMode", 2.0f);
            setParam("bendRange", 2.0f);
            setParam("bendDeadzone", 2.0f);   // Smart 18 ct
            setParam("noiseGateDb", -58.5f);  // v8 Apex Val-tuned passive-DI gate (0 -46dBFS hum!)
            setParam("sensitivity", 0.50f);
            setParam("velocityMode", 0.0f);   // Natural
            setParam("emitTimbre", 1.0f);
            setParam("emitPressure", 0.0f);
            break;
        case 1:  // Piano / Keys Snap (zero pitch wobble!)
            setParam("trackingMode", 0.0f);
            setParam("bendMode", 0.0f);       // Off (Quantized)
            setParam("bendDeadzone", 0.0f);
            setParam("noiseGateDb", -54.0f);
            setParam("sensitivity", 0.48f);
            setParam("velocityMode", 1.0f);   // Expressive piano dynamics
            setParam("emitTimbre", 0.0f);
            setParam("emitPressure", 0.0f);
            break;
        case 2:  // Lead Shred Mono (instant voice steal + tight expressive bends)
            setParam("trackingMode", 1.0f);   // Mono
            setParam("bendMode", 2.0f);
            setParam("bendRange", 2.0f);
            setParam("bendDeadzone", 1.0f);   // Tight 12 ct
            setParam("noiseGateDb", -57.0f);
            setParam("sensitivity", 0.54f);
            setParam("velocityMode", 2.0f);   // Punchy lead attack
            setParam("emitTimbre", 1.0f);
            setParam("emitPressure", 0.0f);
            break;
        case 3:  // Tight Rock / Palm-Mute
            setParam("trackingMode", 0.0f);
            setParam("bendMode", 2.0f);
            setParam("bendRange", 2.0f);
            setParam("bendDeadzone", 3.0f);   // Firm 25 ct
            setParam("noiseGateDb", -48.0f);
            setParam("sensitivity", 0.45f);
            setParam("velocityMode", 2.0f);   // Punchy rock riffing
            setParam("emitTimbre", 0.0f);
            setParam("emitPressure", 0.0f);
            break;
        case 4:  // Lush Pad + Expression (MPE Slide + Bow Swell Pressure!)
            setParam("trackingMode", 0.0f);
            setParam("bendMode", 2.0f);
            setParam("bendRange", 2.0f);
            setParam("bendDeadzone", 2.0f);   // Smart 18 ct
            setParam("noiseGateDb", -58.5f);
            setParam("sensitivity", 0.56f);
            setParam("velocityMode", 0.0f);   // Natural swell
            setParam("emitTimbre", 1.0f);
            setParam("emitPressure", 2.0f);   // Bow Swell orchestral aftertouch!
            break;
    }
}

juce::AudioProcessorValueTreeState::ParameterLayout FretMIDIProcessor::createParameterLayout() {
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> p;

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"trackingMode", 1}, "Tracking Mode",
        juce::StringArray{"Poly (6 Strings)", "Mono (Lead)"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"noiseGateDb", 1}, "Noise Gate (dB)",
        juce::NormalisableRange<float>(-60.0f, -18.0f, 0.5f), -58.5f));

    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"sensitivity", 1}, "Sensitivity",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.50f));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"tuningRange", 1}, "Low String Range",
        juce::StringArray{"Standard (E2)", "Drop D (D2)", "Half-Step Down (Eb2)", "Drop C (C2)"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"bendMode", 1}, "Pitch Bend Mode",
        juce::StringArray{"Off (Quantized)", "Standard MIDI", "MPE (Ableton)"}, 2));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"bendRange", 1}, "Pitch Bend Range",
        juce::StringArray{"+/- 2 st", "+/- 12 st", "+/- 48 st (MPE)"}, 2));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"bendDeadzone", 1}, "Bend Deadzone",
        juce::StringArray{"Off (Raw)", "Tight (12 ct)", "Smart (18 ct)", "Firm (25 ct)"}, 2));

    p.push_back(std::make_unique<juce::AudioParameterInt>(
        juce::ParameterID{"midiChannel", 1}, "MIDI Channel", 1, 16, 1));

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"emitTimbre", 1}, "MPE Slide (CC74)", true));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"emitPressure", 1}, "MPE Pressure",
        juce::StringArray{"Off", "Dynamics", "Bow Swell"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"virtualMpeOut", 1}, "CoreMIDI MPE Out", true));

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"dryThru", 1}, "Dry Guitar Thru", false));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"previewSynthPatch", 1}, "Built-In Synth",
        juce::StringArray{"Off (MIDI Only)", "Warm Rhodes", "Lush Pad", "Sub Bass", "Vangelis", "Ethereal Cat"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"synthRhodes", 1}, "Synth: Warm Rhodes", false));
    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"synthPad", 1}, "Synth: Lush Pad", false));
    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"synthBass", 1}, "Synth: Sub Bass", false));
    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"synthVangelis", 1}, "Synth: Vangelis", false));
    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"synthCat", 1}, "Synth: Ethereal Cat", false));

    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"inputGainDb", 1}, "Input Gain (dB)",
        juce::NormalisableRange<float>(-18.0f, 24.0f, 0.5f), 0.0f));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"octaveShift", 1}, "Octave Shift",
        juce::StringArray{"-2 Oct", "-1 Oct", "0 (Guitar)", "+1 Oct", "+2 Oct"}, 2));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"velocityMode", 1}, "Velocity Feel",
        juce::StringArray{"Natural", "Expressive", "Punchy", "Fixed (100)"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"sustainHold", 1}, "Sustain Hold", false));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"splitZone", 1}, "Neck Split Zone",
        juce::StringArray{"Full Neck", "Bass <= D3", "Upper >= G3"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"inputProfile", 1}, "Input Profile",
        juce::StringArray{"Clean DI", "Crunch / Drive", "Acoustic"}, 0));

    // FretMIDI v8 Studio Performance & Virtual Hexaphonic Controls (default off/neutral -> 100% transparent!)
    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"bassOctave", 1}, "Bass Octave (-1)", false));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"scaleType", 1}, "Scale Lock",
        juce::StringArray{"Off (Chromatic)", "Major", "Minor", "Pent Maj", "Pent Min", "Blues", "Dorian", "Mixolydian"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"scaleRoot", 1}, "Scale Key",
        juce::StringArray{"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"hexStringMpe", 1}, "Hex String MPE (Ch 2-7)", true));

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"studioMode", 1}, "Studio Mode (+12ms)", false));

    static constexpr const char* kStrParamLabels[6] = {
        "String 1 (E2) Mode", "String 2 (A2) Mode", "String 3 (D3) Mode",
        "String 4 (G3) Mode", "String 5 (B3) Mode", "String 6 (E4) Mode"
    };
    for (int s = 0; s < 6; ++s) {
        p.push_back(std::make_unique<juce::AudioParameterChoice>(
            juce::ParameterID{"strMode" + juce::String(s), 1}, kStrParamLabels[s],
            juce::StringArray{"Normal", "-1 Oct", "+1 Oct", "Mute"}, 0));
    }

    return {p.begin(), p.end()};
}

void FretMIDIProcessor::prepareToPlay(double sampleRate, int samplesPerBlock) {
    const size_t cap = static_cast<size_t>(std::max(samplesPerBlock, 2048));
    rawMonoInput.assign(cap, 0.0f);
    monoInput.assign(cap, 0.0f);
    engine.prepare(sampleRate, std::max(samplesPerBlock, 2048));
    engine.setAsyncLiveMode(!isNonRealtime());
#if JUCE_MAC
    if (fretmidi::standalone::isAvailable()) {
        juce::MessageManager::callAsync([]() {
            fretmidi::standalone::configureLowLatency(64);
        });
    }
#endif
    previewSynth.prepare(sampleRate);
    calibrator.reset();
    smoothedInputGain = juce::Decibels::decibelsToGain(apvts.getRawParameterValue("inputGainDb")->load());
    midiSustainPedalDown = false;
    wasTunerMode = tunerMode.load(std::memory_order_acquire);
    lastSampleRate = sampleRate;
    const bool stud = isStudioMode();
    lastLatencyStudioMode = stud;
    wasLearnMode = learnWizard.isActive();
    setLatencySamples(static_cast<int>(std::lround((stud ? 0.0176 : 0.006) * sampleRate)));
    wasPlaying = false;
}

void FretMIDIProcessor::releaseResources() {
    engine.setAsyncLiveMode(false);
    engine.reset();
    previewSynth.reset();
    calibrator.reset();
    midiSustainPedalDown = false;
    wasTunerMode = false;
    for (auto& uv : uiVoices) {
        uv.active.store(false, std::memory_order_relaxed);
        uv.latched.store(false, std::memory_order_relaxed);
        uv.stringIndex.store(-1, std::memory_order_relaxed);
    }
    uiBassOctActive.store(false, std::memory_order_relaxed);
    uiTunerDetected.store(false, std::memory_order_relaxed);
    uiInputRms.store(0.0f, std::memory_order_relaxed);
    uiSustainActive.store(false, std::memory_order_relaxed);
}

bool FretMIDIProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    auto inSet = layouts.getMainInputChannelSet();
    auto outSet = layouts.getMainOutputChannelSet();
    if (inSet != juce::AudioChannelSet::mono() && inSet != juce::AudioChannelSet::stereo())
        return false;
    if (outSet != juce::AudioChannelSet::mono() && outSet != juce::AudioChannelSet::stereo())
        return false;
    return true;
}

void FretMIDIProcessor::updateEngineConfigFromParams() {
    auto cfg = engine.getConfig();

    int modeIdx = static_cast<int>(params.trackingMode->load(std::memory_order_relaxed));
    cfg.monoMode = (modeIdx == 1);
    cfg.maxVoices = cfg.monoMode ? 1 : 6;

    float gateDb = params.noiseGateDb->load(std::memory_order_relaxed);
    cfg.noiseGateRms = std::pow(10.0f, gateDb / 20.0f);
    cfg.releaseGateRms = cfg.noiseGateRms * 0.50f;

    const bool studio = isStudioMode();
    float sens = params.sensitivity->load(std::memory_order_relaxed);
    float delta = (0.50f - sens) * 0.28f;
    cfg.onsetThresh = std::clamp((studio ? 0.26f : 0.22f) + delta, 0.14f, 0.78f);
    cfg.frameOnThresh = std::clamp((cfg.monoMode ? 0.60f : 0.69f) + delta, 0.30f, 0.90f);
    cfg.frameOffThresh = std::clamp(0.50f + delta * 0.5f, 0.22f, 0.68f);
    cfg.offsetThresh = std::clamp(0.54f + delta * 0.4f, 0.42f, 0.90f);
    cfg.fastOnsetThresh = std::clamp(0.52f + delta * 0.7f, 0.30f, 0.86f);
    cfg.legatoFrameThresh = std::clamp(0.90f + delta * 0.6f, 0.60f, 0.98f);
    cfg.reattackThresh = std::clamp(0.48f + delta * 0.8f, 0.28f, 0.86f);
    cfg.reattackProbThresh = std::clamp(0.38f + delta * 0.8f, 0.20f, 0.82f);
    cfg.reattackProbCrossBoost = 0.06f;
    cfg.ageScale = studio ? 0.80f : 0.95f;
    cfg.studioConfirmVetoFp = studio ? 0.24f : 0.34f;
    cfg.reattackValleyDelta = 0.0f;
    cfg.reattackArmThresh = 0.16f;
    cfg.reattackArmRatio = 0.0f;
    cfg.reattackMinAgeFrames = 7;
    cfg.reopenCooldownFrames = 5;
    cfg.chordStrumFrameDrop = 0.04f;
    cfg.crossStrReattackBoost = 0.04f;
    cfg.chordChangeReattackDrop = 0.0f;
    cfg.offHoldFrames = 1;
    cfg.lowOnsetHoldFrames = 7;
    cfg.highOnsetHoldFrames = 5;
    cfg.lowPitchCutoffMidi = 55;
    cfg.harmonicGhostMargin = 0.46f;
    cfg.harmonicGhostOpCap = 0.52f;
    cfg.confirmFrames = 1;
    cfg.octaveConfirmFrames = 1;
    cfg.octaveConfirmOpBypass = 0.56f;
    cfg.subOctOpBypass = 0.78f;
    cfg.swapStealMargin = 0.02f;
    cfg.softRiseFrameThresh = 0.70f;
    cfg.hexForceStealProb = 0.75f;
    cfg.hexAltFreeProb = 0.35f;
    cfg.hexHandPrior = 0.22f;
    cfg.hexChordSpanPen = 0.0f;
    cfg.hexForceStealMinAge = 10;
    cfg.fastFrameOnThresh = 1.10f;
    cfg.fastJointSum = 1.12f;
    cfg.attackHoldFrames = 0;
    cfg.attackFrameOffThresh = 0.34f;
    cfg.adaptiveHand = false;
    cfg.openHighPenMult = 0.85f;

    int rangeIdx = static_cast<int>(params.tuningRange->load(std::memory_order_relaxed));
    static constexpr int kMinMidi[] = {40, 38, 39, 36};
    static constexpr int kTuningOpen[4][6] = {
        {40, 45, 50, 55, 59, 64},  // Standard (E2..E4)
        {38, 45, 50, 55, 59, 64},  // Drop D
        {39, 44, 49, 54, 58, 63},  // Eb Standard
        {36, 43, 48, 53, 57, 62},  // Drop C
    };
    const int clampedRange = std::clamp(rangeIdx, 0, 3);
    cfg.minMidiNote = kMinMidi[clampedRange];
    cfg.maxMidiNote = 88;
    for (int s = 0; s < 6; ++s) {
        cfg.tuningOpenMidi[static_cast<size_t>(s)] = kTuningOpen[clampedRange][s];
    }

    // Neck Split Zone (0 = Full Neck, 1 = Bass <= D3 [MIDI 50], 2 = Upper >= G3 [MIDI 55])
    int splitIdx = static_cast<int>(params.splitZone->load(std::memory_order_relaxed));
    if (splitIdx == 1) {
        cfg.maxMidiNote = 50;
    } else if (splitIdx == 2) {
        cfg.minMidiNote = std::max(cfg.minMidiNote, 55);
    }

    // Input Profile tuning (0 = Clean DI, 1 = Crunch / Overdrive, 2 = Acoustic / Piezo)
    cfg.harmonicGhostMargin = 0.46f;
    cfg.hexAltFreeProb = 0.35f;
    cfg.hexForceStealMinAge = 10;
    cfg.rapidRiseFrameThresh = 0.72f;
    cfg.rapidRiseDelta = 0.48f;
    cfg.rapidRiseOnsetMin = 0.08f;
    cfg.studioMode = isStudioMode();
    if (cfg.studioMode != lastLatencyStudioMode) {
        lastLatencyStudioMode = cfg.studioMode;
        setLatencySamples(static_cast<int>(std::lround((cfg.studioMode ? 0.0176 : 0.006) * lastSampleRate)));
    }
    int profileIdx = static_cast<int>(params.inputProfile->load(std::memory_order_relaxed));
    if (profileIdx == 1) {
        // Crunch/Overdrive: tighter harmonic ghost suppression & +2 dB release gate
        cfg.harmonicGhostMargin = 0.50f;
        cfg.releaseGateRms = std::min(cfg.noiseGateRms * 0.90f, cfg.releaseGateRms * 1.26f);
        cfg.onsetThresh = std::clamp(cfg.onsetThresh + 0.03f, 0.16f, 0.80f);
    } else if (profileIdx == 2) {
        // Acoustic/Piezo: gentler fingerstyle hammer-ons + body-thump re-attack guard
        cfg.legatoFrameThresh = std::clamp(cfg.legatoFrameThresh - 0.05f, 0.54f, 0.98f);
        cfg.crossStrReattackBoost = 0.08f;
    }

    int bendModeIdx = static_cast<int>(params.bendMode->load(std::memory_order_relaxed));
    cfg.bendMode = static_cast<fretmidi::MidiStateMachine::BendMode>(std::clamp(bendModeIdx, 0, 2));

    int bendRangeIdx = static_cast<int>(params.bendRange->load(std::memory_order_relaxed));
    static constexpr int kBendRanges[] = {2, 12, 48};
    cfg.pitchBendRange = kBendRanges[std::clamp(bendRangeIdx, 0, 2)];

    int dzIdx = static_cast<int>(params.bendDeadzone->load(std::memory_order_relaxed));
    static constexpr float kDeadzones[] = {0.0f, 12.0f, 18.0f, 25.0f};
    cfg.bendDeadzoneCents = kDeadzones[std::clamp(dzIdx, 0, 3)];

    cfg.baseChannel = static_cast<int>(params.midiChannel->load(std::memory_order_relaxed));
    cfg.emitTimbreCC74 = (params.emitTimbre->load(std::memory_order_relaxed) > 0.5f);
    int presIdx = std::clamp(static_cast<int>(params.emitPressure->load(std::memory_order_relaxed)), 0, 2);
    cfg.pressureMode = static_cast<fretmidi::MidiStateMachine::PressureMode>(presIdx);
    cfg.emitPressure = (presIdx > 0);

    int octIdx = static_cast<int>(params.octaveShift->load(std::memory_order_relaxed));
    cfg.octaveShift = std::clamp(octIdx - 2, -2, 2);

    int velIdx = static_cast<int>(params.velocityMode->load(std::memory_order_relaxed));
    cfg.velocityMode = static_cast<fretmidi::MidiStateMachine::VelocityMode>(std::clamp(velIdx, 0, 3));

    bool uiHold = (params.sustainHold->load(std::memory_order_relaxed) > 0.5f);
    cfg.sustainHold = uiHold || midiSustainPedalDown;
    uiSustainActive.store(cfg.sustainHold, std::memory_order_relaxed);

    // FretMIDI v8 Studio Performance & Virtual Hexaphonic parameters (lock-free cached atomics!)
    cfg.bassOctave = (params.bassOctave->load(std::memory_order_relaxed) > 0.5f);
    cfg.scaleType = static_cast<fretmidi::MidiStateMachine::ScaleType>(
        std::clamp(static_cast<int>(params.scaleType->load(std::memory_order_relaxed)), 0, 7));
    cfg.scaleRoot = std::clamp(static_cast<int>(params.scaleRoot->load(std::memory_order_relaxed)), 0, 11);
    cfg.hexStringMpe = (params.hexStringMpe->load(std::memory_order_relaxed) > 0.5f);
    for (int s = 0; s < 6; ++s) {
        int sm = std::clamp(static_cast<int>(params.strMode[static_cast<size_t>(s)]->load(std::memory_order_relaxed)), 0, 3);
        cfg.stringMode[static_cast<size_t>(s)] = static_cast<fretmidi::MidiStateMachine::StringMode>(sm);
    }

    engine.setConfig(cfg);
    uint32_t synthMask = 0u;
    for (int i = 0; i < 5; ++i) {
        if (params.synthLayer[static_cast<size_t>(i)] != nullptr &&
            params.synthLayer[static_cast<size_t>(i)]->load(std::memory_order_relaxed) > 0.5f) {
            synthMask |= (1u << static_cast<unsigned>(i));
        }
    }
    previewSynth.setPatchMask(synthMask);
    previewSynth.setPitchBendRange(cfg.pitchBendRange);
}

void FretMIDIProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) {
    juce::ScopedNoDenormals noDenormals;
    const auto tStart = std::chrono::steady_clock::now();

    const int numInCh = getTotalNumInputChannels();
    const int numOutCh = getTotalNumOutputChannels();
    const int numSamples = buffer.getNumSamples();

    // Capture physical MIDI Sustain Pedal (CC64) before clearing DAW MIDI buffer
    for (const auto metadata : midiMessages) {
        const auto msg = metadata.getMessage();
        if (msg.isController() && msg.getControllerNumber() == 64) {
            midiSustainPedalDown = (msg.getControllerValue() >= 64);
        }
    }

    updateEngineConfigFromParams();
    midiMessages.clear();

    bool isPlayingNow = false;
    if (auto* ph = getPlayHead()) {
        if (auto pos = ph->getPosition()) isPlayingNow = pos->getIsPlaying();
    }
    bool transportStopped = (wasPlaying && !isPlayingNow);
    wasPlaying = isPlayingNow;

    const bool sendToVirtualMpe = (params.virtualMpeOut->load(std::memory_order_relaxed) > 0.5f);
#if JUCE_MAC
    std::array<SharedVirtualMpePort::RawMidiMsg, fretmidi::GuitarMidiEngine::MAX_OUT_EVENTS + 32> mpeBatch{};
    int mpeBatchCount = 0;
#endif

    auto emitToOutputs = [&](const fretmidi::GuitarMidiEngine::TimestampedMidiEvent& te) {
        juce::MidiMessage msg;
        switch (te.ev.type) {
            case fretmidi::MidiStateMachine::EventType::NoteOn:
                msg = juce::MidiMessage::noteOn(te.ev.channel, te.ev.note, static_cast<juce::uint8>(te.ev.value));
                break;
            case fretmidi::MidiStateMachine::EventType::NoteOff:
                msg = juce::MidiMessage::noteOff(te.ev.channel, te.ev.note);
                break;
            case fretmidi::MidiStateMachine::EventType::PitchBend:
                msg = juce::MidiMessage::pitchWheel(te.ev.channel, te.ev.note);
                break;
            case fretmidi::MidiStateMachine::EventType::ChannelPressure:
                msg = juce::MidiMessage::channelPressureChange(te.ev.channel, te.ev.value);
                break;
            case fretmidi::MidiStateMachine::EventType::TimbreCC74:
                msg = juce::MidiMessage::controllerEvent(te.ev.channel, 74, te.ev.value);
                break;
        }
        const int pullbackSmp = (te.ev.pullbackSec > 0.0f && lastSampleRate > 0.0)
            ? static_cast<int>(std::lround(static_cast<double>(te.ev.pullbackSec) * lastSampleRate))
            : 0;
        const int adjOffset = std::max(0, te.sampleOffset - pullbackSmp);
        midiMessages.addEvent(msg, adjOffset);
#if JUCE_MAC
        if (sendToVirtualMpe && mpeBatchCount < static_cast<int>(mpeBatch.size())) {
            const int sz = msg.getRawDataSize();
            const auto* raw = msg.getRawData();
            if (sz > 0 && sz <= 4) {
                auto& dst = mpeBatch[static_cast<size_t>(mpeBatchCount++)];
                std::memcpy(dst.data, raw, static_cast<size_t>(sz));
                dst.len = static_cast<ByteCount>(sz);
            }
        }
#endif
    };

    const bool curTuner = tunerMode.load(std::memory_order_acquire);
    const bool curLearn = learnWizard.isActive();
    const bool tunerRisingEdge = (!wasTunerMode && curTuner);
    const bool tunerFallingEdge = (wasTunerMode && !curTuner);
    const bool learnRisingEdge = (!wasLearnMode && curLearn);
    const bool learnFallingEdge = (wasLearnMode && !curLearn);
    wasTunerMode = curTuner;
    wasLearnMode = curLearn;

    if (panicRequested.exchange(false, std::memory_order_acquire) || transportStopped || tunerRisingEdge || learnRisingEdge) {
        midiSustainPedalDown = false;
        previewSynth.allNotesOff();
        int nOff = engine.panicAllNotesOff(eventScratch.data(), static_cast<int>(eventScratch.size()));
        for (int i = 0; i < nOff; ++i) emitToOutputs(eventScratch[i]);
        if (tunerRisingEdge) engine.resetTunerState();
    }
    if (tunerFallingEdge || learnFallingEdge) {
        engine.resetMidiStateMachine();
        uiTunerDetected.store(false, std::memory_order_relaxed);
    }

    const float targetInputGain = juce::Decibels::decibelsToGain(params.inputGainDb->load(std::memory_order_relaxed));
    const float gainSmoothCoeff = 1.0f - std::exp(-1.0f / static_cast<float>(std::max(1.0, 0.012 * getSampleRate())));
    const int nProc = std::min(numSamples, static_cast<int>(std::min(monoInput.size(), rawMonoInput.size())));
    float sumSq = 0.0f;
    float blockPeak = 0.0f;

    if (numInCh >= 2) {
        const float* L = buffer.getReadPointer(0);
        const float* R = buffer.getReadPointer(1);
        for (int i = 0; i < nProc; ++i) {
            float raw = (L[i] + R[i]) * 0.5f;
            rawMonoInput[i] = raw;
            smoothedInputGain += gainSmoothCoeff * (targetInputGain - smoothedInputGain);
            float s = raw * smoothedInputGain;
            monoInput[i] = s;
            sumSq += s * s;
            blockPeak = std::max(blockPeak, std::abs(s));
        }
    } else if (numInCh == 1) {
        const float* L = buffer.getReadPointer(0);
        for (int i = 0; i < nProc; ++i) {
            float raw = L[i];
            rawMonoInput[i] = raw;
            smoothedInputGain += gainSmoothCoeff * (targetInputGain - smoothedInputGain);
            float s = raw * smoothedInputGain;
            monoInput[i] = s;
            sumSq += s * s;
            blockPeak = std::max(blockPeak, std::abs(s));
        }
    } else {
        std::fill(rawMonoInput.begin(), rawMonoInput.begin() + nProc, 0.0f);
        std::fill(monoInput.begin(), monoInput.begin() + nProc, 0.0f);
        smoothedInputGain = targetInputGain;
    }

    // Lock-free One-Click Auto-Calibrate Wizard runs on RAW pre-gain guitar audio!
    calibrator.processBlock(rawMonoInput.data(), nProc, getSampleRate(), engine.getLastBrightness());

    float blockRms = std::sqrt(sumSq / static_cast<float>(std::max(1, nProc)));
    float prevRms = uiInputRms.load(std::memory_order_relaxed);
    uiInputRms.store(prevRms * 0.7f + blockRms * 0.3f, std::memory_order_relaxed);
    if (blockPeak > uiInputPeak.load(std::memory_order_relaxed)) {
        uiInputPeak.store(blockPeak, std::memory_order_relaxed);
    }

    int nBlockEvents = 0;
    if (curLearn) {
        engine.processBlockLearnGuitar(monoInput.data(), nProc, learnWizard);
    } else if (curTuner) {
        fretmidi::GuitarMidiEngine::TunerReading tr{};
        engine.processBlockTunerOnly(monoInput.data(), nProc, tr);
        uiTunerDetected.store(tr.detected, std::memory_order_relaxed);
        uiTunerMidi.store(tr.midiNote, std::memory_order_relaxed);
        uiTunerCents.store(tr.cents, std::memory_order_relaxed);
        uiTunerFreqHz.store(tr.freqHz, std::memory_order_relaxed);
        uiTunerConfidence.store(tr.confidence, std::memory_order_relaxed);
    } else {
        engine.ensureLiveWorkerStarted();
        nBlockEvents = engine.processBlock(monoInput.data(), nProc, eventScratch.data(),
                                           static_cast<int>(eventScratch.size()));
        for (int i = 0; i < nBlockEvents; ++i) emitToOutputs(eventScratch[i]);
    }
#if JUCE_MAC
    if (sendToVirtualMpe && mpeBatchCount > 0) {
        getSharedMpePort().sendBatchAudioThreadSafe(mpeBatch.data(), mpeBatchCount);
    }
#endif

    const bool dryThru = (params.dryThru->load(std::memory_order_relaxed) > 0.5f);
    if (!dryThru) {
        buffer.clear();
    } else {
        for (int ch = numInCh; ch < numOutCh; ++ch) buffer.clear(ch, 0, numSamples);
    }

    // Built-in Zero-Latency MPE Multi-Layer Studio Synth (sample-accurate event interleaving, 0 allocs!)
    if (previewSynth.isEnabled() && numOutCh >= 1) {
        float* outL = buffer.getWritePointer(0);
        float* outR = (numOutCh >= 2) ? buffer.getWritePointer(1) : nullptr;
        int curSamp = 0;
        for (int i = 0; i < nBlockEvents; ++i) {
            const int evSamp = std::clamp(eventScratch[static_cast<size_t>(i)].sampleOffset, curSamp, numSamples);
            if (evSamp > curSamp) {
                previewSynth.renderAndAdd(outL + curSamp, outR ? (outR + curSamp) : nullptr, evSamp - curSamp);
                curSamp = evSamp;
            }
            previewSynth.handleMidiEvent(eventScratch[static_cast<size_t>(i)].ev);
        }
        if (curSamp < numSamples) {
            previewSynth.renderAndAdd(outL + curSamp, outR ? (outR + curSamp) : nullptr, numSamples - curSamp);
        }
    }

    if (curTuner || curLearn) {
        for (auto& uv : uiVoices) {
            uv.active.store(false, std::memory_order_relaxed);
            uv.latched.store(false, std::memory_order_relaxed);
            uv.stringIndex.store(-1, std::memory_order_relaxed);
            uv.articulation.store(0, std::memory_order_relaxed);
        }
        uiBassOctActive.store(false, std::memory_order_relaxed);
    } else {
        auto snap = engine.getActiveVoices();
        for (int i = 0; i < fretmidi::MidiStateMachine::MAX_VOICES; ++i) {
            uiVoices[i].active.store(snap[i].active, std::memory_order_relaxed);
            uiVoices[i].midiNote.store(snap[i].midiNote, std::memory_order_relaxed);
            uiVoices[i].emittedMidiNote.store(snap[i].emittedMidiNote, std::memory_order_relaxed);
            uiVoices[i].continuousMidi.store(snap[i].continuousMidi, std::memory_order_relaxed);
            uiVoices[i].bendSemitones.store(snap[i].bendSemitones, std::memory_order_relaxed);
            uiVoices[i].velocity.store(snap[i].velocity, std::memory_order_relaxed);
            uiVoices[i].channel.store(snap[i].channel, std::memory_order_relaxed);
            uiVoices[i].latched.store(snap[i].latched, std::memory_order_relaxed);
            uiVoices[i].stringIndex.store(snap[i].stringIndex, std::memory_order_relaxed);
            uiVoices[i].articulation.store(snap[i].articulation, std::memory_order_relaxed);
        }
        auto bassSnap = engine.getBassOctaveSnapshot();
        uiBassOctActive.store(bassSnap.active, std::memory_order_relaxed);
        uiBassOctMidi.store(bassSnap.emittedMidiNote, std::memory_order_relaxed);
        uiBassOctChannel.store(bassSnap.channel, std::memory_order_relaxed);
    }
    uiBrightness.store(engine.getLastBrightness(), std::memory_order_relaxed);

    const auto elapsedUs = std::chrono::duration<double, std::micro>(
                               std::chrono::steady_clock::now() - tStart).count();
    const double blockUs = (static_cast<double>(numSamples) / std::max(1.0, getSampleRate())) * 1e6;
    float cpuPct = static_cast<float>(100.0 * elapsedUs / std::max(1.0, blockUs));
    float prevCpu = uiCpuPercent.load(std::memory_order_relaxed);
    uiCpuPercent.store(prevCpu * 0.9f + cpuPct * 0.1f, std::memory_order_relaxed);
}

std::array<FretMIDIProcessor::VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES>
FretMIDIProcessor::getVoiceTelemetry() const {
    std::array<VoiceUI, fretmidi::MidiStateMachine::MAX_VOICES> out{};
    for (int i = 0; i < fretmidi::MidiStateMachine::MAX_VOICES; ++i) {
        out[i].active = uiVoices[i].active.load(std::memory_order_relaxed);
        out[i].midiNote = uiVoices[i].midiNote.load(std::memory_order_relaxed);
        out[i].emittedMidiNote = uiVoices[i].emittedMidiNote.load(std::memory_order_relaxed);
        out[i].continuousMidi = uiVoices[i].continuousMidi.load(std::memory_order_relaxed);
        out[i].bendSemitones = uiVoices[i].bendSemitones.load(std::memory_order_relaxed);
        out[i].velocity = uiVoices[i].velocity.load(std::memory_order_relaxed);
        out[i].channel = uiVoices[i].channel.load(std::memory_order_relaxed);
        out[i].latched = uiVoices[i].latched.load(std::memory_order_relaxed);
        out[i].stringIndex = uiVoices[i].stringIndex.load(std::memory_order_relaxed);
        out[i].articulation = uiVoices[i].articulation.load(std::memory_order_relaxed);
    }
    return out;
}

FretMIDIProcessor::TunerUI FretMIDIProcessor::getTunerTelemetry() const {
    return {
        uiTunerDetected.load(std::memory_order_relaxed),
        uiTunerMidi.load(std::memory_order_relaxed),
        uiTunerCents.load(std::memory_order_relaxed),
        uiTunerFreqHz.load(std::memory_order_relaxed),
        uiTunerConfidence.load(std::memory_order_relaxed)
    };
}

FretMIDIProcessor::BassOctUI FretMIDIProcessor::getBassOctaveTelemetry() const {
    return {
        uiBassOctActive.load(std::memory_order_relaxed),
        uiBassOctMidi.load(std::memory_order_relaxed),
        uiBassOctChannel.load(std::memory_order_relaxed)
    };
}

juce::AudioProcessorEditor* FretMIDIProcessor::createEditor() {
    return new FretMIDIEditor(*this);
}

void FretMIDIProcessor::getStateInformation(juce::MemoryBlock& destData) {
    auto state = apvts.copyState();
    std::unique_ptr<juce::XmlElement> xml(state.createXml());
    if (xml && activeGuitarProfile.calibrated) {
        auto* gp = xml->createNewChildElement("GuitarProfile");
        gp->setAttribute("calibrated", 1);
        for (int s = 0; s < 6; ++s) {
            auto* se = gp->createNewChildElement("S" + juce::String(s));
            se->setAttribute("v", activeGuitarProfile.stringValid[static_cast<size_t>(s)] ? 1 : 0);
            se->setAttribute("r", static_cast<double>(activeGuitarProfile.stringRms[static_cast<size_t>(s)]));
            for (int k = 0; k < 4; ++k) {
                se->setAttribute("m" + juce::String(k), static_cast<double>(activeGuitarProfile.timbreMean[static_cast<size_t>(s)][static_cast<size_t>(k)]));
                se->setAttribute("iv" + juce::String(k), static_cast<double>(activeGuitarProfile.timbreInvVar[static_cast<size_t>(s)][static_cast<size_t>(k)]));
            }
        }
    }
    copyXmlToBinary(*xml, destData);
}

void FretMIDIProcessor::setStateInformation(const void* data, int sizeInBytes) {
    std::unique_ptr<juce::XmlElement> xml(getXmlFromBinary(data, sizeInBytes));
    if (xml && xml->hasTagName(apvts.state.getType())) {
        if (auto* gp = xml->getChildByName("GuitarProfile")) {
            fretmidi::GuitarProfile p;
            p.resetToGeneric();
            p.calibrated = (gp->getIntAttribute("calibrated", 0) != 0);
            for (int s = 0; s < 6; ++s) {
                if (auto* se = gp->getChildByName("S" + juce::String(s))) {
                    p.stringValid[static_cast<size_t>(s)] = (se->getIntAttribute("v", 0) != 0);
                    p.stringRms[static_cast<size_t>(s)] = static_cast<float>(se->getDoubleAttribute("r", 0.10));
                    for (int k = 0; k < 4; ++k) {
                        p.timbreMean[static_cast<size_t>(s)][static_cast<size_t>(k)] = static_cast<float>(se->getDoubleAttribute("m" + juce::String(k), 0.0));
                        p.timbreInvVar[static_cast<size_t>(s)][static_cast<size_t>(k)] = static_cast<float>(se->getDoubleAttribute("iv" + juce::String(k), 1.0));
                    }
                }
            }
            p.finalizeCalibration();
            activeGuitarProfile = p;
            engine.setGuitarProfile(p);
            uiGuitarProfileCalibrated.store(p.calibrated, std::memory_order_release);
            xml->removeChildElement(gp, true);
        }
        apvts.replaceState(juce::ValueTree::fromXml(*xml));
        // Migrate legacy single-patch states cleanly onto the new multi-layer synth switches
        bool anyLayer = false;
        static constexpr const char* kSynthIds[5] = {
            "synthRhodes", "synthPad", "synthBass", "synthVangelis", "synthCat"
        };
        for (int i = 0; i < 5; ++i) {
            if (*apvts.getRawParameterValue(kSynthIds[i]) > 0.5f) anyLayer = true;
        }
        if (!anyLayer) {
            int legacy = std::clamp(static_cast<int>(*apvts.getRawParameterValue("previewSynthPatch")), 0, 5);
            if (legacy >= 1 && legacy <= 5) {
                if (auto* lp = apvts.getParameter(kSynthIds[legacy - 1])) {
                    lp->setValueNotifyingHost(1.0f);
                }
            }
        }
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new FretMIDIProcessor();
}

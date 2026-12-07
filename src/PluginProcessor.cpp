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

    void acquire(bool isStandalone) {
        const juce::ScopedLock sl(lock);
        if (source != 0) {
            ++refCount;
            return;
        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if (MIDIClientCreate(CFSTR("Felt"), nullptr, nullptr, &client) == noErr && client != 0) {
            const CFStringRef portName = isStandalone ? CFSTR("Felt MPE Out") : CFSTR("FretMIDI MPE Out");
            const SInt32 uniqueId = isStandalone ? static_cast<SInt32>(0x46726D4D) : static_cast<SInt32>(0x46726D56);
            if (MIDISourceCreate(client, portName, &source) == noErr && source != 0) {
                MIDIObjectSetIntegerProperty(source, kMIDIPropertyUniqueID, uniqueId);
                MIDIObjectSetStringProperty(source, kMIDIPropertyDisplayName, portName);
                refCount = 1;
            } else {
                source = 0;
                MIDIClientDispose(client);
                client = 0;
            }
        }
#pragma clang diagnostic pop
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

static const char* kPresetNames[8] = {
    "tape deck",
    "still water",
    "warm organ",
    "velvet ninth",
    "brass horizon",
    "open air",
    "vocal choir",
    "vocal bloom",
};
}  // namespace

FretMIDIProcessor::FretMIDIProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, juce::Identifier("FretMIDI"), createParameterLayout()) {
    // Cache all raw atomic parameter pointers once in ctor (zero map lookups on audio thread!)
    params.inputMode     = apvts.getRawParameterValue("inputMode");
    params.trackingMode  = apvts.getRawParameterValue("trackingMode");
    params.noiseGateDb   = apvts.getRawParameterValue("noiseGateDb");
    params.sensitivity   = apvts.getRawParameterValue("sensitivity");
    params.tuningRange   = apvts.getRawParameterValue("tuningRange");
    for (int s = 0; s < 6; ++s) {
        params.openMidi[static_cast<size_t>(s)] = apvts.getRawParameterValue("openMidi" + juce::String(s));
    }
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
    params.dryLevel          = apvts.getRawParameterValue("dryLevel");
    params.speakerSafe       = apvts.getRawParameterValue("speakerSafe");
    params.previewSynthPatch = apvts.getRawParameterValue("previewSynthPatch");
    static constexpr const char* kSynthLayerIds[5] = {
        "synthMkgee", "synthSigur", "synthSubOrgan", "synthVangelis", "synthGlassChoir"
    };
    for (int i = 0; i < 5; ++i) {
        params.synthLayer[static_cast<size_t>(i)] = apvts.getRawParameterValue(kSynthLayerIds[i]);
    }
    params.synthSpace        = apvts.getRawParameterValue("synthSpace");
    params.synthReverbTone   = apvts.getRawParameterValue("synthReverbTone");
    params.synthShimmer      = apvts.getRawParameterValue("synthShimmer");
    params.synthShimmerColor = apvts.getRawParameterValue("synthShimmerColor");
    params.synthTone         = apvts.getRawParameterValue("synthTone");
    params.synthRes          = apvts.getRawParameterValue("synthRes");
    params.synthDrive        = apvts.getRawParameterValue("synthDrive");
    params.synthDriveBias    = apvts.getRawParameterValue("synthDriveBias");
    params.synthWarp         = apvts.getRawParameterValue("synthWarp");
    params.synthWarpRate     = apvts.getRawParameterValue("synthWarpRate");
    params.synthDelay        = apvts.getRawParameterValue("synthDelay");
    params.synthDelayTime    = apvts.getRawParameterValue("synthDelayTime");
    params.synthSplicer      = apvts.getRawParameterValue("synthSplicer");
    params.synthSplicerMode  = apvts.getRawParameterValue("synthSplicerMode");
    params.synthSwell        = apvts.getRawParameterValue("synthSwell");
    params.synthGlide        = apvts.getRawParameterValue("synthGlide");
    params.synthBpm          = apvts.getRawParameterValue("synthBpm");
    params.synthMix          = apvts.getRawParameterValue("synthMix");
    params.bassSplit         = apvts.getRawParameterValue("bassSplit");
    params.padFreeze         = apvts.getRawParameterValue("padFreeze");
    params.pitchQuantize     = apvts.getRawParameterValue("pitchQuantize");
    params.harmMode      = apvts.getRawParameterValue("harmMode");
    params.harmKey       = apvts.getRawParameterValue("harmKey");
    params.harmScale     = apvts.getRawParameterValue("harmScale");
    params.harmIntervals = apvts.getRawParameterValue("harmIntervals");
    params.harmSnap      = apvts.getRawParameterValue("harmSnap");
    params.harmMix       = apvts.getRawParameterValue("harmMix");
    params.inputGainDb       = apvts.getRawParameterValue("inputGainDb");
    params.octaveShift   = apvts.getRawParameterValue("octaveShift");
    params.velocityMode  = apvts.getRawParameterValue("velocityMode");
    params.sustainHold   = apvts.getRawParameterValue("sustainHold");
    params.bassOctave    = apvts.getRawParameterValue("bassOctave");
    params.scaleType     = apvts.getRawParameterValue("scaleType");
    params.scaleRoot     = apvts.getRawParameterValue("scaleRoot");
    params.hexStringMpe     = apvts.getRawParameterValue("hexStringMpe");
    params.studioMode       = apvts.getRawParameterValue("studioMode");
    params.inputChannelMode = apvts.getRawParameterValue("inputChannelMode");
    for (int s = 0; s < 6; ++s) {
        params.strMode[static_cast<size_t>(s)] =
            apvts.getRawParameterValue("strMode" + juce::String(s));
    }

    engine.loadWeights(fretmidi::MODEL_WEIGHTS_DATA, fretmidi::MODEL_WEIGHTS_SIZE);
    recEvents.resize(static_cast<size_t>(kMaxRecordedEvents));
    if (fretmidi::AUX_WEIGHTS_0_DATA != nullptr && fretmidi::AUX_WEIGHTS_0_SIZE > 0) {
        engine.loadAuxBrain(0, fretmidi::AUX_WEIGHTS_0_DATA, fretmidi::AUX_WEIGHTS_0_SIZE, 0.25f);
    }
    if (fretmidi::AUX_WEIGHTS_1_DATA != nullptr && fretmidi::AUX_WEIGHTS_1_SIZE > 0) {
        engine.loadAuxBrain(1, fretmidi::AUX_WEIGHTS_1_DATA, fretmidi::AUX_WEIGHTS_1_SIZE, 0.35f);
        engine.setEnsembleWeights(0.40f, 0.25f, 0.35f);
    } else {
        engine.setEnsembleWeights(0.75f, 0.25f, 0.0f);
    }
    loadGuitarProfileFromDisk();
    loadUserPresetsFromDisk();

    if (wrapperType == wrapperType_Standalone || wrapperType == wrapperType_Undefined) {
        applyPreset(0);  // Boot directly into "tape deck tone"
    }

#if JUCE_MAC
    getSharedMpePort().acquire(wrapperType == wrapperType_Standalone);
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

void FretMIDIProcessor::startMidiRecording() {
    recResetRequested.store(true, std::memory_order_release);
    midiRecording.store(true, std::memory_order_release);
}

void FretMIDIProcessor::stopMidiRecording() {
    midiRecording.store(false, std::memory_order_release);
}

void FretMIDIProcessor::applyPendingLatencyOnMessageThread() {
    const int lat = pendingLatencySamples.exchange(-1, std::memory_order_acq_rel);
    if (lat >= 0) {
        setLatencySamples(lat);
    }
}

bool FretMIDIProcessor::exportRecordedMidiToFile(const juce::File& file) {
    stopMidiRecording();
    // Wait-free drain for any in-flight audio-thread recorder write (completes in microseconds)
    for (int spin = 0; spin < 200 && recWriteInFlight.load(std::memory_order_acquire) != 0u; ++spin) {
        juce::Thread::yield();
    }
    const int count = std::clamp(recEventCount.load(std::memory_order_acquire), 0, kMaxRecordedEvents);
    if (count <= 0) return false;

    constexpr int kTPQ = 480;
    const double sr = std::max(8000.0, recSampleRate.load(std::memory_order_relaxed));
    const double bpm = std::clamp(recHostBpm.load(std::memory_order_relaxed), 30.0, 300.0);
    const int usPerBeat = static_cast<int>(std::lround(60000000.0 / bpm));
    const double ticksPerSample = (static_cast<double>(kTPQ) * (bpm / 60.0)) / sr;

    juce::MidiMessageSequence seq;
    seq.addEvent(juce::MidiMessage::tempoMetaEvent(usPerBeat), 0.0);
    seq.addEvent(juce::MidiMessage::textMetaEvent(3, "Felt MPE Take"), 0.0);

    // Emit MPE +/-48 st Pitch Bend Range RPN on active member channels so DAWs interpret bends accurately!
    const int bendRangeIdx = params.bendRange ? std::clamp(static_cast<int>(params.bendRange->load(std::memory_order_relaxed)), 0, 2) : 2;
    static constexpr int kExportBendRanges[3] = {2, 12, 48};
    const int exportBendRange = kExportBendRanges[bendRangeIdx];
    std::array<bool, 17> chUsed{};
    for (int i = 0; i < count; ++i) {
        const int ch = std::clamp(static_cast<int>(recEvents[static_cast<size_t>(i)].channel), 1, 16);
        chUsed[static_cast<size_t>(ch)] = true;
    }
    for (int ch = 1; ch <= 16; ++ch) {
        if (!chUsed[static_cast<size_t>(ch)]) continue;
        seq.addEvent(juce::MidiMessage::controllerEvent(ch, 101, 0), 0.0);
        seq.addEvent(juce::MidiMessage::controllerEvent(ch, 100, 0), 0.0);
        seq.addEvent(juce::MidiMessage::controllerEvent(ch, 6, exportBendRange), 0.0);
        seq.addEvent(juce::MidiMessage::controllerEvent(ch, 38, 0), 0.0);
    }

    const uint64_t t0 = recEvents[0].sampleTime;
    std::array<std::array<int, 128>, 17> openCount{};
    double maxTick = 0.0;
    int emittedNoteOns = 0;

    for (int i = 0; i < count; ++i) {
        const auto& ev = recEvents[static_cast<size_t>(i)];
        const uint64_t dt = (ev.sampleTime >= t0) ? (ev.sampleTime - t0) : 0ull;
        const double tick = static_cast<double>(dt) * ticksPerSample;
        const int ch = std::clamp(static_cast<int>(ev.channel), 1, 16);

        if (ev.type == 0u && ev.data2 > 0u) {
            const int note = std::clamp(static_cast<int>(ev.data1), 0, 127);
            if (openCount[static_cast<size_t>(ch)][static_cast<size_t>(note)] > 0) {
                seq.addEvent(juce::MidiMessage::noteOff(ch, note), tick);
                --openCount[static_cast<size_t>(ch)][static_cast<size_t>(note)];
            }
            seq.addEvent(juce::MidiMessage::noteOn(ch, note, static_cast<juce::uint8>(ev.data2)), tick);
            ++openCount[static_cast<size_t>(ch)][static_cast<size_t>(note)];
            ++emittedNoteOns;
            maxTick = std::max(maxTick, tick);
        } else if (ev.type == 1u) {
            const int note = std::clamp(static_cast<int>(ev.data1), 0, 127);
            if (openCount[static_cast<size_t>(ch)][static_cast<size_t>(note)] > 0) {
                seq.addEvent(juce::MidiMessage::noteOff(ch, note), tick);
                --openCount[static_cast<size_t>(ch)][static_cast<size_t>(note)];
                maxTick = std::max(maxTick, tick);
            }
        } else if (ev.type == 2u) {
            const int pw = std::clamp(static_cast<int>(ev.data1), 0, 16383);
            seq.addEvent(juce::MidiMessage::pitchWheel(ch, pw), tick);
            maxTick = std::max(maxTick, tick);
        } else if (ev.type == 3u) {
            seq.addEvent(juce::MidiMessage::controllerEvent(ch, 74, std::clamp(static_cast<int>(ev.data2), 0, 127)), tick);
            maxTick = std::max(maxTick, tick);
        } else if (ev.type == 4u) {
            seq.addEvent(juce::MidiMessage::channelPressureChange(ch, std::clamp(static_cast<int>(ev.data2), 0, 127)), tick);
            maxTick = std::max(maxTick, tick);
        }
    }
    if (emittedNoteOns <= 0) return false;

    const double closeTick = maxTick + 120.0;
    for (int ch = 1; ch <= 16; ++ch) {
        for (int note = 0; note < 128; ++note) {
            while (openCount[static_cast<size_t>(ch)][static_cast<size_t>(note)] > 0) {
                seq.addEvent(juce::MidiMessage::noteOff(ch, note), closeTick);
                --openCount[static_cast<size_t>(ch)][static_cast<size_t>(note)];
            }
        }
    }

    seq.sort();
    seq.updateMatchedPairs();

    juce::MidiFile midiFile;
    midiFile.setTicksPerQuarterNote(kTPQ);
    midiFile.addTrack(seq);

    file.getParentDirectory().createDirectory();
    juce::FileOutputStream fos(file);
    if (!fos.openedOk()) return false;
    fos.setPosition(0);
    fos.truncate();
    return midiFile.writeTo(fos);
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

juce::File FretMIDIProcessor::getUserPresetsFile() {
    auto dir = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                   .getChildFile("Application Support")
                   .getChildFile("FretMIDI");
    if (!dir.exists()) dir.createDirectory();
    return dir.getChildFile("user_presets.json");
}

void FretMIDIProcessor::loadUserPresetsFromDisk() {
    userPresets.clear();
    auto f = getUserPresetsFile();
    if (!f.existsAsFile()) return;
    auto parsed = juce::JSON::parse(f.loadFileAsString());
    if (!parsed.isArray()) return;
    const auto* arr = parsed.getArray();
    if (!arr) return;
    for (int i = 0; i < std::min(8, arr->size()); ++i) {
        auto* obj = (*arr)[i].getDynamicObject();
        if (!obj) continue;
        UserPresetInfo info;
        info.code     = "U" + juce::String(static_cast<int>(userPresets.size()) + 1);
        info.name     = obj->getProperty("name").toString().trim();
        info.vocal    = static_cast<bool>(obj->getProperty("vocal"));
        info.xmlState = obj->getProperty("xml").toString();
        if (info.name.isNotEmpty() && info.xmlState.isNotEmpty()) {
            userPresets.push_back(std::move(info));
        }
    }
}

void FretMIDIProcessor::saveUserPresetsToDisk() {
    juce::Array<juce::var> arr;
    for (size_t i = 0; i < userPresets.size(); ++i) {
        userPresets[i].code = "U" + juce::String(static_cast<int>(i) + 1);
        auto* obj = new juce::DynamicObject();
        obj->setProperty("code", userPresets[i].code);
        obj->setProperty("name", userPresets[i].name);
        obj->setProperty("vocal", userPresets[i].vocal);
        obj->setProperty("xml", userPresets[i].xmlState);
        arr.add(juce::var(obj));
    }
    getUserPresetsFile().replaceWithText(juce::JSON::toString(juce::var(arr)));
}

int FretMIDIProcessor::saveCurrentAsUserPreset(int overwriteSlot) {
    static constexpr const char* kLayerIds[5] = {
        "synthMkgee", "synthSigur", "synthSubOrgan", "synthVangelis", "synthGlassChoir"
    };
    static constexpr const char* kLayerTitles[5] = {
        "Tape", "Bowed", "Organ", "Brass", "Glass"
    };
    juce::StringArray activeTitles;
    for (int i = 0; i < 5; ++i) {
        if (auto* v = apvts.getRawParameterValue(kLayerIds[i])) {
            if (v->load(std::memory_order_relaxed) > 0.5f) activeTitles.add(kLayerTitles[i]);
        }
    }
    const bool vocal = isVocalMode();
    const bool splitOn = !vocal && params.bassSplit && (params.bassSplit->load(std::memory_order_relaxed) > 0.5f)
                         && params.trackingMode && (params.trackingMode->load(std::memory_order_relaxed) < 0.5f);
    juce::String base = activeTitles.isEmpty()
        ? "Dry Patch"
        : (activeTitles.size() <= 2 ? activeTitles.joinIntoString(" + ") : (juce::String(activeTitles.size()) + " Voices"));
    if (vocal && !base.startsWith("Vocal")) {
        base = "Vocal " + (activeTitles.isEmpty() ? juce::String("Patch") : activeTitles[0]);
    } else if (splitOn && activeTitles.size() <= 1) {
        base += " Split";
    }
    juce::String label = base;
    int suffix = 2;
    auto nameExists = [&](const juce::String& candidate, int skipIdx) {
        for (int i = 0; i < static_cast<int>(userPresets.size()); ++i) {
            if (i != skipIdx && userPresets[static_cast<size_t>(i)].name.equalsIgnoreCase(candidate)) return true;
        }
        return false;
    };

    int slotIdx = 0;
    if (overwriteSlot >= 0 && overwriteSlot < static_cast<int>(userPresets.size())) {
        slotIdx = overwriteSlot;
    } else if (userPresets.size() < 8) {
        slotIdx = static_cast<int>(userPresets.size());
        userPresets.push_back({});
    } else {
        const int curU = activeUserPresetIndex.load(std::memory_order_relaxed);
        slotIdx = (curU >= 0 && curU < 8) ? curU : 7;
    }
    while (nameExists(label, slotIdx)) {
        label = base + " " + juce::String(suffix++);
    }

    auto stateCopy = apvts.copyState();
    auto xml = stateCopy.createXml();
    if (!xml) return -1;

    UserPresetInfo info;
    info.code     = "U" + juce::String(slotIdx + 1);
    info.name     = label;
    info.vocal    = vocal;
    info.xmlState = xml->toString();
    userPresets[static_cast<size_t>(slotIdx)] = std::move(info);
    saveUserPresetsToDisk();
    activeUserPresetIndex.store(slotIdx, std::memory_order_relaxed);
    return slotIdx;
}

bool FretMIDIProcessor::applyUserPreset(int userIdx) {
    if (userIdx < 0 || userIdx >= static_cast<int>(userPresets.size())) return false;
    const auto& info = userPresets[static_cast<size_t>(userIdx)];
    auto xml = juce::parseXML(info.xmlState);
    if (!xml || !xml->hasTagName(apvts.state.getType())) return false;

    // Preserve user's physical guitar tuning across soundscape patch recall
    const float prevTuning = params.tuningRange ? params.tuningRange->load(std::memory_order_relaxed) : 0.0f;
    std::array<float, 6> prevOpen{{40.0f, 45.0f, 50.0f, 55.0f, 59.0f, 64.0f}};
    for (int s = 0; s < 6; ++s) {
        if (params.openMidi[static_cast<size_t>(s)]) {
            prevOpen[static_cast<size_t>(s)] = params.openMidi[static_cast<size_t>(s)]->load(std::memory_order_relaxed);
        }
    }

    apvts.replaceState(juce::ValueTree::fromXml(*xml));

    if (auto* pTun = apvts.getParameter("tuningRange")) {
        pTun->setValueNotifyingHost(pTun->convertTo0to1(prevTuning));
    }
    for (int s = 0; s < 6; ++s) {
        if (auto* pO = apvts.getParameter("openMidi" + juce::String(s))) {
            pO->setValueNotifyingHost(pO->convertTo0to1(prevOpen[static_cast<size_t>(s)]));
        }
    }
    if (auto* pFrz = apvts.getParameter("padFreeze")) {
        pFrz->setValueNotifyingHost(0.0f);
    }
    activeUserPresetIndex.store(userIdx, std::memory_order_relaxed);
    return true;
}

void FretMIDIProcessor::deleteUserPreset(int userIdx) {
    if (userIdx < 0 || userIdx >= static_cast<int>(userPresets.size())) return;
    userPresets.erase(userPresets.begin() + userIdx);
    saveUserPresetsToDisk();
    const int curU = activeUserPresetIndex.load(std::memory_order_relaxed);
    if (curU == userIdx) {
        activeUserPresetIndex.store(-1, std::memory_order_relaxed);
    } else if (curU > userIdx) {
        activeUserPresetIndex.store(curU - 1, std::memory_order_relaxed);
    }
}

const juce::String FretMIDIProcessor::getProgramName(int index) {
    if (index >= 0 && index < 8) return kPresetNames[index];
    return kPresetNames[0];
}

void FretMIDIProcessor::applyPreset(int presetIndex) {
    const int clampedPreset = std::clamp(presetIndex, 0, 7);
    currentPresetIndex.store(clampedPreset, std::memory_order_relaxed);
    activeUserPresetIndex.store(-1, std::memory_order_relaxed);

    auto setParam = [this](const char* id, float plainVal) {
        if (auto* p = apvts.getParameter(id)) {
            p->setValueNotifyingHost(p->convertTo0to1(plainVal));
        }
    };

    auto setSoundscape = [&](bool vocal,
                             bool mkgee, bool sigur, bool subOrg, bool vang, bool glass,
                             float space, float shimmer, float tone, float drive, float warp, float delay, float mix,
                             float warpRate, float res, float shimmerColor, float driveBias, float delayTime, float reverbTone,
                             int hMode, int hKey, int hScale, int hIntervals, bool hSnap, float hMix,
                             bool spkSafe, int inProf,
                             int velMode, int pressMode, float gateDb, float sens) {
        setParam("inputMode", vocal ? 1.0f : 0.0f);
        // Clear legacy single-patch param so reload never resurrects an unselected layer
        setParam("previewSynthPatch", 0.0f);
        // Synth layers & studio macros (all 6 FX pads have true X+Y real DSP axes)
        setParam("synthMkgee",        mkgee ? 1.0f : 0.0f);
        setParam("synthSigur",        sigur ? 1.0f : 0.0f);
        setParam("synthSubOrgan",     subOrg ? 1.0f : 0.0f);
        setParam("synthVangelis",     vang ? 1.0f : 0.0f);
        setParam("synthGlassChoir",   glass ? 1.0f : 0.0f);
        setParam("synthSpace",        space);
        setParam("synthReverbTone",   reverbTone);
        setParam("synthShimmer",      shimmer);
        setParam("synthShimmerColor", shimmerColor);
        setParam("synthTone",         tone);
        setParam("synthRes",          res);
        setParam("synthDrive",        drive);
        setParam("synthDriveBias",    driveBias);
        setParam("synthWarp",         warp);
        setParam("synthWarpRate",     warpRate);
        setParam("synthDelay",        delay);
        setParam("synthDelayTime",    delayTime);
        setParam("synthSplicer",      0.0f);
        setParam("synthSwell",        0.0f);
        setParam("synthGlide",        0.0f);
        setParam("synthBpm",          132.0f);
        setParam("synthMix",          mix);
        setParam("bassSplit",         0.0f);
        setParam("padFreeze",         0.0f);

        // Polyphonic in-key MPE Harmonizer
        setParam("harmMode",      static_cast<float>(hMode));
        setParam("harmKey",       static_cast<float>(hKey));
        setParam("harmScale",     static_cast<float>(hScale));
        setParam("harmIntervals", static_cast<float>(hIntervals));
        setParam("harmSnap",      hSnap ? 1.0f : 0.0f);
        setParam("harmMix",       hMix);

        // Speaker-safe anti-feedback & input profile
        setParam("speakerSafe",  spkSafe ? 1.0f : 0.0f);
        if (spkSafe) {
            setParam("dryThru",  0.0f);
            setParam("dryLevel", 0.0f);
        }
        setParam("inputProfile", static_cast<float>(inProf));

        // Core tracking feel
        setParam("trackingMode", vocal ? 1.0f : 0.0f);  // Vocal = Mono, Guitar = Poly 6 Strings
        setParam("bendMode",     2.0f);  // MPE
        setParam("bendRange",    2.0f);  // +/- 48 st
        setParam("bendDeadzone", vocal ? 1.0f : 2.0f);
        setParam("velocityMode", static_cast<float>(velMode));
        setParam("emitTimbre",   1.0f);  // MPE Slide CC74 On
        setParam("emitPressure", static_cast<float>(pressMode));
        setParam("noiseGateDb",  gateDb);
        setParam("sensitivity",  sens);
    };

    switch (clampedPreset) {
        case 0:  // 01 tape deck - warm woody cassette-deck baritone tape synth (DEFAULT!)
            setSoundscape(false,
                          true, false, false, false, false,
                          0.44f, 0.14f, 0.64f, 0.56f, 0.58f, 0.30f, 1.00f,
                          0.38f, 0.20f, 0.42f, 0.25f, 0.45f, 0.44f,
                          0, 4, 0, 0, true, 0.72f,
                          false, 0,
                          0, 1, -58.5f, 0.50f);
            break;
        case 1:  // 02 still water - soft bowed chamber strings + diffused hall
            setSoundscape(false,
                          false, true, false, false, false,
                          0.72f, 0.34f, 0.72f, 0.18f, 0.44f, 0.38f, 1.00f,
                          0.26f, 0.15f, 0.50f, 0.20f, 0.58f, 0.54f,
                          0, 4, 0, 0, true, 0.72f,
                          false, 0,
                          0, 2, -58.5f, 0.50f);
            break;
        case 2:  // 03 warm organ - deep full-sustain drawbar sub-organ + warm tape attack
            setSoundscape(false,
                          true, false, true, false, false,
                          0.52f, 0.12f, 0.68f, 0.38f, 0.40f, 0.22f, 1.00f,
                          0.34f, 0.16f, 0.40f, 0.22f, 0.42f, 0.46f,
                          0, 4, 0, 0, true, 0.72f,
                          false, 0,
                          0, 1, -58.5f, 0.50f);
            break;
        case 3:  // 04 velvet ninth - warm tape + crystalline glass + diatonic +5th/+9th extensions
            setSoundscape(false,
                          true, false, false, false, true,
                          0.72f, 0.62f, 0.70f, 0.42f, 0.52f, 0.42f, 1.00f,
                          0.44f, 0.24f, 0.64f, 0.30f, 0.50f, 0.56f,
                          7, 4, 0, 160, true, 0.74f,
                          false, 0,
                          1, 1, -58.5f, 0.50f);
            break;
        case 4:  // 05 brass horizon - widescreen analog poly brass swell + deep sub-organ + power 5th
            setSoundscape(false,
                          false, false, true, true, false,
                          0.78f, 0.42f, 0.66f, 0.34f, 0.48f, 0.36f, 1.00f,
                          0.30f, 0.28f, 0.58f, 0.36f, 0.52f, 0.58f,
                          4, 4, 0, 96, true, 0.72f,
                          false, 0,
                          0, 2, -58.5f, 0.50f);
            break;
        case 5:  // 06 open air - acoustic / speaker-safe tape + bowed + octave halo
            setSoundscape(false,
                          true, true, false, false, false,
                          0.58f, 0.42f, 0.68f, 0.22f, 0.30f, 0.24f, 0.88f,
                          0.30f, 0.14f, 0.48f, 0.30f, 0.38f, 0.52f,
                          3, 4, 0, 64, true, 0.58f,
                          true, 2,
                          1, 1, -58.0f, 0.50f);
            break;
        case 6:  // 07 vocal choir - dedicated singing mode + below-lead vocal choir (-3, -4, -12) + warm organ bed!
            setSoundscape(true,
                          false, false, true, false, true,
                          0.70f, 0.34f, 0.78f, 0.16f, 0.38f, 0.26f, 0.94f,
                          0.28f, 0.12f, 0.52f, 0.18f, 0.46f, 0.62f,
                          9, 4, 0, 261, true, 0.80f,
                          true, 2,
                          0, 1, -54.0f, 0.55f);
            break;
        case 7:  // 08 vocal bloom - dedicated singing mode + close gospel/indie choir (-6, -3, +3) + bowed shimmer!
            setSoundscape(true,
                          false, true, false, false, true,
                          0.82f, 0.56f, 0.74f, 0.14f, 0.44f, 0.34f, 0.96f,
                          0.30f, 0.14f, 0.66f, 0.20f, 0.54f, 0.70f,
                          10, 4, 0, 776, true, 0.78f,
                          true, 2,
                          0, 2, -54.0f, 0.55f);
            break;
    }
}

juce::AudioProcessorValueTreeState::ParameterLayout FretMIDIProcessor::createParameterLayout() {
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> p;

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"inputMode", 1}, "Input Mode",
        juce::StringArray{"Guitar", "Vocal"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"trackingMode", 1}, "Tracking Mode",
        juce::StringArray{"Poly (6 Strings)", "Mono (Lead)"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"noiseGateDb", 1}, "Noise Gate (dB)",
        juce::NormalisableRange<float>(-75.0f, -18.0f, 0.5f), -58.5f));

    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"sensitivity", 1}, "Sensitivity",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.50f));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"tuningRange", 1}, "Guitar Tuning",
        juce::StringArray{"Standard", "Drop D", "Eb Standard", "D Standard", "Drop C",
                          "DADGAD", "Open D", "Open G", "FACGCE", "Custom"}, 0));

    static constexpr int kDefaultOpenMidi[6] = {40, 45, 50, 55, 59, 64};
    for (int s = 0; s < 6; ++s) {
        p.push_back(std::make_unique<juce::AudioParameterInt>(
            juce::ParameterID{"openMidi" + juce::String(s), 1},
            "String " + juce::String(6 - s) + " Open Note",
            36, 76, kDefaultOpenMidi[s]));
    }

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"bendMode", 1}, "Pitch Bend Mode",
        juce::StringArray{"Off (Quantized)", "Standard MIDI", "MPE (Polyphonic)"}, 2));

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

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"speakerSafe", 1}, "Anti-Feedback (Speaker Safe)", false));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"previewSynthPatch", 1}, "Built-In Synth",
        juce::StringArray{"Off (MIDI Only)", "Tape", "Bowed", "Organ", "Brass", "Glass"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"synthMkgee", 1}, "Voice: Tape", false));
    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"synthSigur", 1}, "Voice: Bowed", false));
    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"synthSubOrgan", 1}, "Voice: Organ", false));
    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"synthVangelis", 1}, "Voice: Brass", false));
    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"synthGlassChoir", 1}, "Voice: Glass", false));

    // FretMIDI v15 Ethereal Synth Macros (all 6 FX screens carry true X+Y DSP parameters)
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthSpace", 1}, "Synth Space",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.58f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthReverbTone", 1}, "Synth Reverb Tone",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.52f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthShimmer", 1}, "Synth Shimmer",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.45f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthShimmerColor", 1}, "Synth Shimmer Color",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.55f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthTone", 1}, "Synth Tone",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.72f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthRes", 1}, "Synth Filter Resonance",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.18f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthDrive", 1}, "Synth Drive",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.30f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthDriveBias", 1}, "Synth Drive Character",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.35f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthWarp", 1}, "Synth: Warp",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.45f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthWarpRate", 1}, "Synth: Warp Rate",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.42f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthDelay", 1}, "Synth: Delay",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.32f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthDelayTime", 1}, "Synth: Delay Time",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.45f));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthMix", 1}, "Synth Mix",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 1.00f));

    // FretMIDI v17 Zero-Latency Polyphonic In-Key MPE Harmonizer (Guitar + Vocal Choir voicings)
    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"harmMode", 1}, "Harmonizer Mode",
        juce::StringArray{"Off", "3rd", "5th", "Oct Halo", "Power 5th", "Triad", "Open Fifths",
                          "Velvet 9th", "Custom", "Choir Below", "Close Choir"}, 0));
    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"harmKey", 1}, "Harmonizer Key",
        juce::StringArray{"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"}, 4));
    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"harmScale", 1}, "Harmonizer Scale",
        juce::StringArray{"Major", "Minor", "Lydian", "Dorian", "Mixolydian", "Pent Maj", "Pent Min"}, 0));
    p.push_back(std::make_unique<juce::AudioParameterInt>(
        juce::ParameterID{"harmIntervals", 1}, "Harmonizer Intervals", 0, 1023, 0));
    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"harmSnap", 1}, "Harmonizer Snap To Key", true));
    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"harmMix", 1}, "Harmonizer Mix",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.76f));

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

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"inputChannelMode", 1}, "Input Channel",
        juce::StringArray{"Auto", "L + R", "Ch 1", "Ch 2"}, 0));

    static constexpr const char* kStrParamLabels[6] = {
        "String 1 (E2) Mode", "String 2 (A2) Mode", "String 3 (D3) Mode",
        "String 4 (G3) Mode", "String 5 (B3) Mode", "String 6 (E4) Mode"
    };
    for (int s = 0; s < 6; ++s) {
        p.push_back(std::make_unique<juce::AudioParameterChoice>(
            juce::ParameterID{"strMode" + juce::String(s), 1}, kStrParamLabels[s],
            juce::StringArray{"Normal", "-1 Oct", "+1 Oct", "Mute"}, 0));
    }

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"pitchQuantize", 1}, "Pitch Quantize",
        juce::StringArray{"Off", "Soft", "Lock"}, 0));

    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthSplicer", 1}, "Synth Splicer",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f));

    p.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{"synthSplicerMode", 1}, "Splicer Pulse",
        juce::StringArray{"Trance", "Techno", "Slicer", "Phaser", "Arp"}, 2));

    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"dryLevel", 1}, "Dry Monitor Level",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f));

    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthSwell", 1}, "Synth Swell",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f));

    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthGlide", 1}, "Synth Glide",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f));

    p.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{"synthBpm", 1}, "Synth BPM",
        juce::NormalisableRange<float>(60.0f, 180.0f, 1.0f), 132.0f));

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"bassSplit", 1}, "Bass Split (-1 Oct Low Strings)", false));

    p.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{"padFreeze", 1}, "Pad Freeze", false));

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
    harmonizer.reset();
    previewSynth.prepare(sampleRate);
    bleedCanceller.prepare(sampleRate);
    bleedCanceller.setAggressiveness(0.92f);
    calibrator.reset();
    smoothedInputGain = juce::Decibels::decibelsToGain(apvts.getRawParameterValue("inputGainDb")->load());
    smoothedDryGain = 0.0f;
    inCh0Env = 0.0f;
    inCh1Env = 0.0f;
    inChWeightL = 0.5f;
    inChWeightR = 0.5f;
    lastPublishedSpkFloor = -1.0f;
    midiSustainPedalDown = false;
    wasTunerMode = tunerMode.load(std::memory_order_acquire);
    lastSampleRate = sampleRate;
    const bool stud = isStudioMode();
    lastLatencyStudioMode = stud;
    wasLearnMode = learnWizard.isActive();
    pendingLatencySamples.store(-1, std::memory_order_relaxed);
    setLatencySamples(static_cast<int>(std::lround((stud ? 0.0176 : 0.006) * sampleRate)));
    for (auto& a : inputScopeRing) a.store(0.0f, std::memory_order_relaxed);
    for (auto& a : synthScopeRing) a.store(0.0f, std::memory_order_relaxed);
    inputScopeWrite.store(0, std::memory_order_relaxed);
    synthScopeWrite.store(0, std::memory_order_relaxed);
    scopeDecimCounter = 0;
    synthScopeDecimCounter = 0;
    wasPlaying = false;
    hasPushedCfg = false;
}

void FretMIDIProcessor::releaseResources() {
    engine.setAsyncLiveMode(false);
    engine.reset();
    harmonizer.reset();
    previewSynth.reset();
    bleedCanceller.reset();
    calibrator.reset();
    midiSustainPedalDown = false;
    wasTunerMode = false;
    for (auto& uv : uiVoices) {
        uv.active.store(false, std::memory_order_relaxed);
        uv.latched.store(false, std::memory_order_relaxed);
        uv.stringIndex.store(-1, std::memory_order_relaxed);
    }
    uiHarmCount.store(0, std::memory_order_relaxed);
    for (auto& hn : uiHarmNotes) hn.store(-1, std::memory_order_relaxed);
    uiBleedErleDb.store(0.0f, std::memory_order_relaxed);
    uiBleedDelayLocked.store(false, std::memory_order_relaxed);
    uiSynthActiveVoices.store(0, std::memory_order_relaxed);
    uiBassOctActive.store(false, std::memory_order_relaxed);
    uiTunerDetected.store(false, std::memory_order_relaxed);
    uiInputRms.store(0.0f, std::memory_order_relaxed);
    uiSustainActive.store(false, std::memory_order_relaxed);
    for (auto& a : inputScopeRing) a.store(0.0f, std::memory_order_relaxed);
    for (auto& a : synthScopeRing) a.store(0.0f, std::memory_order_relaxed);
    inputScopeWrite.store(0, std::memory_order_relaxed);
    synthScopeWrite.store(0, std::memory_order_relaxed);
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

    const bool vocal = params.inputMode != nullptr && (params.inputMode->load(std::memory_order_relaxed) > 0.5f);
    cfg.vocalMode = vocal;

    int modeIdx = static_cast<int>(params.trackingMode->load(std::memory_order_relaxed));
    cfg.monoMode = vocal || (modeIdx == 1);
    cfg.maxVoices = cfg.monoMode ? 1 : 6;

    float gateDb = params.noiseGateDb->load(std::memory_order_relaxed);
    const float baseNoiseGate = std::pow(10.0f, gateDb / 20.0f);
    const float rawSpkFloor = bleedCanceller.getBleedGateFloorRms() * std::max(0.125f, smoothedInputGain);
    if (lastPublishedSpkFloor < 0.0f || rawSpkFloor == 0.0f ||
        std::abs(rawSpkFloor - lastPublishedSpkFloor) > 2.0e-4f) {
        lastPublishedSpkFloor = rawSpkFloor;
    }
    const float spkFloor = lastPublishedSpkFloor;
    cfg.noiseGateRms = std::max(baseNoiseGate, spkFloor);
    cfg.releaseGateRms = std::max(baseNoiseGate * 0.50f, spkFloor * 0.90f);

    const bool studio = isStudioMode();
    float sens = params.sensitivity->load(std::memory_order_relaxed);
    float delta = (0.50f - sens) * 0.28f;
    cfg.onsetThresh = std::clamp((studio ? 0.22f : 0.20f) + delta, 0.10f, 0.72f);
    cfg.frameOnThresh = std::clamp((cfg.monoMode ? 0.60f : 0.71f) + delta, 0.30f, 0.88f);
    cfg.lowBassFrameDrop = 0.08f;
    cfg.frameOffThresh = std::clamp(0.48f + delta * 0.5f, 0.24f, 0.66f);
    cfg.offsetThresh = std::clamp(0.54f + delta * 0.4f, 0.40f, 0.85f);
    cfg.fastOnsetThresh = std::clamp(0.52f + delta * 0.7f, 0.26f, 0.82f);
    cfg.legatoFrameThresh = std::clamp(0.90f + delta * 0.5f, 0.64f, 0.98f);
    cfg.legatoConfirmFrames = 3;
    cfg.legatoHopoFrameThresh = 0.64f;
    cfg.legatoHopoOnsetThresh = 0.10f;
    cfg.legatoHopoConfirmFrames = 2;
    cfg.legatoHopoWindowFrames = 6;
    cfg.stepSettledBend = false;
    cfg.stepBendHoldFrames = 3;
    cfg.vocalMelodicAssist = false;
    cfg.reattackThresh = std::clamp(0.48f + delta * 0.8f, 0.28f, 0.86f);
    cfg.reattackProbThresh = std::clamp(0.38f + delta * 0.8f, 0.20f, 0.82f);
    cfg.reattackProbCrossBoost = 0.12f;
    cfg.ageScale = studio ? 0.88f : 1.10f;
    cfg.studioConfirmVetoFp = studio ? 0.36f : 0.34f;
    cfg.reattackValleyDelta = 0.0f;
    cfg.reattackArmThresh = 0.16f;
    cfg.reattackArmRatio = 0.0f;
    cfg.reattackMinAgeFrames = 7;
    cfg.reopenCooldownFrames = 5;
    cfg.chordStrumFrameDrop = 0.04f;
    cfg.crossStrReattackBoost = 0.04f;
    cfg.chordChangeReattackDrop = 0.0f;
    cfg.offHoldFrames = 2;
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
    cfg.hexForceStealMinAge = 8;
    cfg.fastFrameOnThresh = 1.10f;
    cfg.fastJointSum = 1.12f;
    cfg.attackHoldFrames = 0;
    cfg.attackFrameOffThresh = 0.34f;
    cfg.adaptiveHand = false;
    cfg.openHighPenMult = 0.85f;

    int rangeIdx = static_cast<int>(params.tuningRange->load(std::memory_order_relaxed));
    static constexpr int kTuningOpen[9][6] = {
        {40, 45, 50, 55, 59, 64},  // 0: Standard
        {38, 45, 50, 55, 59, 64},  // 1: Drop D
        {39, 44, 49, 54, 58, 63},  // 2: Eb Standard
        {38, 43, 48, 53, 57, 62},  // 3: D Standard
        {36, 43, 48, 53, 57, 62},  // 4: Drop C
        {38, 45, 50, 55, 57, 62},  // 5: DADGAD
        {38, 45, 50, 54, 57, 62},  // 6: Open D
        {38, 43, 50, 55, 59, 62},  // 7: Open G
        {41, 45, 48, 55, 60, 64},  // 8: FACGCE
    };
    const int clampedRange = std::clamp(rangeIdx, 0, 9);
    int minOpen = 40;
    for (int s = 0; s < 6; ++s) {
        int m = 40;
        if (clampedRange < 9) {
            m = kTuningOpen[clampedRange][s];
        } else {
            auto* ptr = params.openMidi[static_cast<size_t>(s)];
            m = ptr ? std::clamp(static_cast<int>(std::lround(ptr->load(std::memory_order_relaxed))), 36, 76)
                    : kTuningOpen[0][s];
        }
        cfg.tuningOpenMidi[static_cast<size_t>(s)] = m;
        minOpen = std::min(minOpen, m);
    }
    cfg.minMidiNote = vocal ? 36 : std::clamp(minOpen, 36, 40);
    cfg.maxMidiNote = 88;

    // Neck Split Zone (Guitar mode only: 0 = Full Neck, 1 = Bass <= D3, 2 = Upper >= G3)
    int splitIdx = static_cast<int>(params.splitZone->load(std::memory_order_relaxed));
    if (!vocal && splitIdx == 1) {
        cfg.maxMidiNote = 50;
    } else if (!vocal && splitIdx == 2) {
        cfg.minMidiNote = std::max(cfg.minMidiNote, 55);
    }

    // Input Profile tuning (0 = Clean DI, 1 = Crunch / Overdrive, 2 = Acoustic / Piezo)
    cfg.harmonicGhostMargin = 0.46f;
    cfg.hexAltFreeProb = 0.35f;
    cfg.hexForceStealMinAge = 8;
    cfg.rapidRiseFrameThresh = 0.72f;
    cfg.rapidRiseDelta = 0.48f;
    cfg.rapidRiseOnsetMin = 0.08f;
    cfg.studioMode = isStudioMode();
    if (cfg.studioMode != lastLatencyStudioMode) {
        lastLatencyStudioMode = cfg.studioMode;
        // Defer setLatencySamples() off the audio thread to avoid DAW host lock/reallocation!
        pendingLatencySamples.store(
            static_cast<int>(std::lround((cfg.studioMode ? 0.0176 : 0.006) * lastSampleRate)),
            std::memory_order_release);
    }
    int profileIdx = static_cast<int>(params.inputProfile->load(std::memory_order_relaxed));
    if (profileIdx == 1) {
        // Crunch/Overdrive: tighter harmonic ghost suppression & +2 dB release gate
        cfg.harmonicGhostMargin = 0.50f;
        cfg.releaseGateRms = std::min(cfg.noiseGateRms * 0.90f, cfg.releaseGateRms * 1.26f);
        cfg.onsetThresh = std::clamp(cfg.onsetThresh + 0.03f, 0.16f, 0.80f);
    } else if (profileIdx == 2) {
        // Acoustic/Piezo: keep calibrated frameOff & legato thresholds intact (dropping them hurts comping!);
        // apply only gentle cross-string body-resonance re-attack bleed guard.
        cfg.reattackProbCrossBoost = 0.16f;
    }

    int bendModeIdx = static_cast<int>(params.bendMode->load(std::memory_order_relaxed));
    cfg.bendMode = static_cast<fretmidi::MidiStateMachine::BendMode>(std::clamp(bendModeIdx, 0, 2));

    int bendRangeIdx = static_cast<int>(params.bendRange->load(std::memory_order_relaxed));
    static constexpr int kBendRanges[] = {2, 12, 48};
    cfg.pitchBendRange = kBendRanges[std::clamp(bendRangeIdx, 0, 2)];

    int dzIdx = static_cast<int>(params.bendDeadzone->load(std::memory_order_relaxed));
    static constexpr float kDeadzones[] = {0.0f, 12.0f, 18.0f, 25.0f};
    cfg.bendDeadzoneCents = kDeadzones[std::clamp(dzIdx, 0, 3)];

    if (params.pitchQuantize != nullptr) {
        const int qIdx = std::clamp(static_cast<int>(params.pitchQuantize->load(std::memory_order_relaxed)), 0, 2);
        static constexpr float kQuantAmts[] = {0.0f, 0.78f, 1.0f};
        cfg.pitchQuantize = kQuantAmts[qIdx];
    }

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

    if (!hasPushedCfg || !(cfg == lastPushedCfg)) {
        engine.setConfig(cfg);
        lastPushedCfg = cfg;
        hasPushedCfg = true;
    }

    uint32_t synthMask = 0u;
    for (int i = 0; i < 5; ++i) {
        if (params.synthLayer[static_cast<size_t>(i)] != nullptr &&
            params.synthLayer[static_cast<size_t>(i)]->load(std::memory_order_relaxed) > 0.5f) {
            synthMask |= (1u << static_cast<unsigned>(i));
        }
    }
    previewSynth.setPatchMask(synthMask);
    previewSynth.setPitchBendRange(cfg.pitchBendRange);
    harmonizer.setPitchBendRange(cfg.pitchBendRange);
    if (params.synthSpace != nullptr)        previewSynth.setSpaceAmount(params.synthSpace->load(std::memory_order_relaxed));
    if (params.synthReverbTone != nullptr)   previewSynth.setReverbTone(params.synthReverbTone->load(std::memory_order_relaxed));
    if (params.synthShimmer != nullptr)      previewSynth.setShimmerAmount(params.synthShimmer->load(std::memory_order_relaxed));
    if (params.synthShimmerColor != nullptr) previewSynth.setShimmerColor(params.synthShimmerColor->load(std::memory_order_relaxed));
    if (params.synthTone != nullptr)         previewSynth.setToneCutoff(params.synthTone->load(std::memory_order_relaxed));
    if (params.synthRes != nullptr)          previewSynth.setToneResonance(params.synthRes->load(std::memory_order_relaxed));
    if (params.synthDrive != nullptr)        previewSynth.setDriveAmount(params.synthDrive->load(std::memory_order_relaxed));
    if (params.synthDriveBias != nullptr)    previewSynth.setDriveBias(params.synthDriveBias->load(std::memory_order_relaxed));
    if (params.synthWarp != nullptr)         previewSynth.setWarpAmount(params.synthWarp->load(std::memory_order_relaxed));
    if (params.synthWarpRate != nullptr)     previewSynth.setWarpRate(params.synthWarpRate->load(std::memory_order_relaxed));
    if (params.synthDelay != nullptr)        previewSynth.setDelayAmount(params.synthDelay->load(std::memory_order_relaxed));
    if (params.synthDelayTime != nullptr)    previewSynth.setDelayTime(params.synthDelayTime->load(std::memory_order_relaxed));
    if (params.synthSplicer != nullptr)      previewSynth.setSplicerAmount(params.synthSplicer->load(std::memory_order_relaxed));
    if (params.synthSplicerMode != nullptr)  previewSynth.setSplicerMode(static_cast<int>(params.synthSplicerMode->load(std::memory_order_relaxed)));
    if (params.synthSwell != nullptr)        previewSynth.setSwellAmount(params.synthSwell->load(std::memory_order_relaxed));
    if (params.synthGlide != nullptr)        previewSynth.setGlideAmount(params.synthGlide->load(std::memory_order_relaxed));
    if (params.synthBpm != nullptr)          previewSynth.setBpm(params.synthBpm->load(std::memory_order_relaxed));
    if (params.synthMix != nullptr)          previewSynth.setMasterMix(params.synthMix->load(std::memory_order_relaxed));

    const bool splitOn = !vocal && !cfg.monoMode && (params.bassSplit != nullptr)
                         && (params.bassSplit->load(std::memory_order_relaxed) > 0.5f);
    previewSynth.setBassSplit(splitOn);
    harmonizer.setBassSplitSkipLowStrings(splitOn);

    const bool freezeOn = (params.padFreeze != nullptr) && (params.padFreeze->load(std::memory_order_relaxed) > 0.5f);
    previewSynth.setFreeze(freezeOn);

    // FretMIDI v17 Polyphonic In-Key MPE Harmonizer (Guitar + Below-Lead Vocal Choir modes)
    const int hMode = params.harmMode ? std::clamp(static_cast<int>(params.harmMode->load(std::memory_order_relaxed)), 0, 10) : 0;
    const int hKey  = params.harmKey ? std::clamp(static_cast<int>(params.harmKey->load(std::memory_order_relaxed)), 0, 11) : 4;
    const int hSc   = params.harmScale ? std::clamp(static_cast<int>(params.harmScale->load(std::memory_order_relaxed)), 0, 6) : 0;
    const uint16_t hMask = params.harmIntervals
        ? static_cast<uint16_t>(std::clamp(static_cast<int>(std::lround(params.harmIntervals->load(std::memory_order_relaxed))), 0, 1023))
        : 0u;
    const bool hSnap = params.harmSnap ? (params.harmSnap->load(std::memory_order_relaxed) > 0.5f) : true;
    const float hMix = params.harmMix ? params.harmMix->load(std::memory_order_relaxed) : 0.76f;
    harmonizer.setMode(static_cast<fretmidi::MidiHarmonizer::Mode>(hMode));
    harmonizer.setKey(hKey);
    harmonizer.setScale(static_cast<fretmidi::MidiHarmonizer::Scale>(hSc));
    harmonizer.setCustomIntervals(hMask);
    harmonizer.setSnapToScale(hSnap);
    harmonizer.setHarmonyMix(hMix);
    harmonizer.setVocalRangeClamp(vocal);

    // FretMIDI v17 Speaker-Safe Anti-Feedback AEC v2
    const bool spkSafe = params.speakerSafe != nullptr && (params.speakerSafe->load(std::memory_order_relaxed) > 0.5f);
    bleedCanceller.setEnabled(spkSafe);
    bleedCanceller.setVocalMode(vocal);
}

void FretMIDIProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) {
    juce::ScopedNoDenormals noDenormals;
    const auto tStart = std::chrono::steady_clock::now();

    const int numInCh = getTotalNumInputChannels();
    const int numOutCh = getTotalNumOutputChannels();
    const int numSamples = buffer.getNumSamples();
    uiActiveInputChannels.store(numInCh, std::memory_order_relaxed);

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
    bool gotHostBpm = false;
    if (auto* ph = getPlayHead()) {
        if (auto pos = ph->getPosition()) {
            isPlayingNow = pos->getIsPlaying();
            if (auto bpmOpt = pos->getBpm()) {
                if (*bpmOpt >= 30.0 && *bpmOpt <= 300.0) {
                    recHostBpm.store(*bpmOpt, std::memory_order_relaxed);
                    gotHostBpm = true;
                }
            }
        }
    }
    if (!gotHostBpm && params.synthBpm != nullptr) {
        recHostBpm.store(static_cast<double>(params.synthBpm->load(std::memory_order_relaxed)),
                         std::memory_order_relaxed);
    }
    bool transportStopped = (wasPlaying && !isPlayingNow);
    wasPlaying = isPlayingNow;

    const bool sendToVirtualMpe = (params.virtualMpeOut->load(std::memory_order_relaxed) > 0.5f);
    const bool recActive = midiRecording.load(std::memory_order_acquire);
    if (recResetRequested.exchange(false, std::memory_order_acquire) || (!wasMidiRecording && recActive)) {
        recSampleCursor = 0;
        recEventCount.store(0, std::memory_order_release);
        recNoteOnCount.store(0, std::memory_order_release);
        recSampleRate.store(lastSampleRate > 0.0 ? lastSampleRate : 48000.0, std::memory_order_relaxed);
    }
    wasMidiRecording = recActive;
#if JUCE_MAC
    std::array<SharedVirtualMpePort::RawMidiMsg, fretmidi::GuitarMidiEngine::MAX_OUT_EVENTS + 64> mpeBatch{};
    int mpeBatchCount = 0;
#endif

    int minBlockOffset = 0;
    auto emitToOutputs = [&](const fretmidi::GuitarMidiEngine::TimestampedMidiEvent& te, int sliceBase) {
        juce::MidiMessage msg;
        uint8_t recType = 255u;
        uint16_t recD1 = 0u;
        uint8_t recD2 = 0u;
        switch (te.ev.type) {
            case fretmidi::MidiStateMachine::EventType::NoteOn:
                msg = juce::MidiMessage::noteOn(te.ev.channel, te.ev.note, static_cast<juce::uint8>(te.ev.value));
                recType = 0u;
                recD1 = static_cast<uint16_t>(std::clamp(te.ev.note, 0, 127));
                recD2 = static_cast<uint8_t>(std::clamp(te.ev.value, 0, 127));
                break;
            case fretmidi::MidiStateMachine::EventType::NoteOff:
                msg = juce::MidiMessage::noteOff(te.ev.channel, te.ev.note);
                recType = 1u;
                recD1 = static_cast<uint16_t>(std::clamp(te.ev.note, 0, 127));
                break;
            case fretmidi::MidiStateMachine::EventType::PitchBend:
                msg = juce::MidiMessage::pitchWheel(te.ev.channel, te.ev.note);
                recType = 2u;
                recD1 = static_cast<uint16_t>(std::clamp(te.ev.note, 0, 16383));
                break;
            case fretmidi::MidiStateMachine::EventType::TimbreCC74:
                msg = juce::MidiMessage::controllerEvent(te.ev.channel, 74, te.ev.value);
                recType = 3u;
                recD1 = 74u;
                recD2 = static_cast<uint8_t>(std::clamp(te.ev.value, 0, 127));
                break;
            case fretmidi::MidiStateMachine::EventType::ChannelPressure:
                msg = juce::MidiMessage::channelPressureChange(te.ev.channel, te.ev.value);
                recType = 4u;
                recD2 = static_cast<uint8_t>(std::clamp(te.ev.value, 0, 127));
                break;
        }
        const int pullbackSmp = (te.ev.pullbackSec > 0.0f && lastSampleRate > 0.0)
            ? static_cast<int>(std::lround(static_cast<double>(te.ev.pullbackSec) * lastSampleRate))
            : 0;
        const int adjOffset = std::clamp(sliceBase + te.sampleOffset - pullbackSmp,
                                         minBlockOffset, std::max(0, numSamples - 1));
        minBlockOffset = adjOffset;
        midiMessages.addEvent(msg, adjOffset);
        if (recActive && recType <= 4u) {
            recWriteInFlight.fetch_add(1u, std::memory_order_acquire);
            if (midiRecording.load(std::memory_order_acquire)) {
                const int idx = recEventCount.load(std::memory_order_relaxed);
                if (idx < kMaxRecordedEvents) {
                    auto& dst = recEvents[static_cast<size_t>(idx)];
                    dst.sampleTime = recSampleCursor + static_cast<uint64_t>(adjOffset);
                    dst.type = recType;
                    dst.channel = static_cast<uint8_t>(std::clamp(te.ev.channel, 1, 16));
                    dst.data1 = recD1;
                    dst.data2 = recD2;
                    recEventCount.store(idx + 1, std::memory_order_release);
                    if (dst.type == 0u && dst.data2 > 0u) {
                        recNoteOnCount.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            recWriteInFlight.fetch_sub(1u, std::memory_order_release);
        }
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
        // Directly panic engine + harmonizer cleanly (never pipe raw NoteOffs through processEvents before panic!)
        const int nRawOff = engine.panicAllNotesOff(eventScratch.data(), static_cast<int>(eventScratch.size()));
        const int nHarmOff = harmonizer.panic(harmEventScratch.data(), static_cast<int>(harmEventScratch.size()), 0);
        for (int i = 0; i < nRawOff; ++i) emitToOutputs(eventScratch[static_cast<size_t>(i)], 0);
        for (int i = 0; i < nHarmOff; ++i) emitToOutputs(harmEventScratch[static_cast<size_t>(i)], 0);
        if (tunerRisingEdge) engine.resetTunerState();
    }
    if (tunerFallingEdge || learnFallingEdge) {
        engine.resetMidiStateMachine();
        harmonizer.reset();
        uiTunerDetected.store(false, std::memory_order_relaxed);
    }

    const float targetInputGain = juce::Decibels::decibelsToGain(params.inputGainDb->load(std::memory_order_relaxed));
    const float gainSmoothCoeff = 1.0f - std::exp(-1.0f / static_cast<float>(std::max(1.0, 0.012 * getSampleRate())));
    // Asymmetric channel envelope (3 ms fast attack / 2.5 s slow hold) + 20 ms smooth crossfade -> ZERO mid-attack +6 dB click!
    const float chAttAlpha = 1.0f - std::exp(-1.0f / static_cast<float>(std::max(1.0, 0.003 * getSampleRate())));
    const float chRelAlpha = 1.0f - std::exp(-1.0f / static_cast<float>(std::max(1.0, 2.500 * getSampleRate())));
    const float chXfadeAlpha = 1.0f - std::exp(-1.0f / static_cast<float>(std::max(1.0, 0.020 * getSampleRate())));
    const int inChMode = params.inputChannelMode
        ? std::clamp(static_cast<int>(params.inputChannelMode->load(std::memory_order_relaxed)), 0, 3)
        : 0;
    const bool speakerSafe = params.speakerSafe != nullptr && (params.speakerSafe->load(std::memory_order_relaxed) > 0.5f);
    const bool synthOn = !curTuner && !curLearn && previewSynth.isEnabled();
    const float paramDryLvl = params.dryLevel ? params.dryLevel->load(std::memory_order_relaxed) : 0.0f;
    const bool legacyDryOn  = params.dryThru && (params.dryThru->load(std::memory_order_relaxed) > 0.5f);
    const float rawDryVal   = (paramDryLvl > 0.005f) ? paramDryLvl : (legacyDryOn ? (synthOn ? 0.45f : 1.0f) : 0.0f);
    const float targetDryGain = (!speakerSafe && !curTuner && !curLearn) ? rawDryVal : 0.0f;
    const float baseNoiseGate = std::pow(10.0f, params.noiseGateDb->load(std::memory_order_relaxed) / 20.0f);

    const int maxSlice = std::max(1, static_cast<int>(std::min(monoInput.size(), rawMonoInput.size())));
    float sumSq = 0.0f;
    float blockPeak = 0.0f;
    const int decim = (lastSampleRate >= 80000.0) ? 4 : ((lastSampleRate >= 36000.0) ? 2 : 1);

    // Chunked processing handles arbitrary DAW/offline block sizes (> 2048) cleanly with zero truncation!
    for (int sliceBase = 0; sliceBase < numSamples; sliceBase += maxSlice) {
        const int nProc = std::min(maxSlice, numSamples - sliceBase);

        // 1. Smart Stereo-to-Mono Input Routing (click-free 20ms smooth crossfade, zero mid-attack +6 dB step!)
        if (numInCh >= 2) {
            const float* L = buffer.getReadPointer(0) + sliceBase;
            const float* R = buffer.getReadPointer(1) + sliceBase;
            for (int i = 0; i < nProc; ++i) {
                const float l = L[i];
                const float r = R[i];
                const float al = std::abs(l);
                const float ar = std::abs(r);
                inCh0Env += ((al > inCh0Env) ? chAttAlpha : chRelAlpha) * (al - inCh0Env);
                inCh1Env += ((ar > inCh1Env) ? chAttAlpha : chRelAlpha) * (ar - inCh1Env);
                float tgtWL = 0.5f, tgtWR = 0.5f;
                if (inChMode == 2) {
                    tgtWL = 1.0f; tgtWR = 0.0f;
                } else if (inChMode == 3) {
                    tgtWL = 0.0f; tgtWR = 1.0f;
                } else if (inChMode == 1) {
                    tgtWL = 0.5f; tgtWR = 0.5f;
                } else {
                    const float maxE = std::max(inCh0Env, inCh1Env);
                    if (maxE > 1e-4f && inCh1Env < 0.12f * inCh0Env) { tgtWL = 1.0f; tgtWR = 0.0f; }
                    else if (maxE > 1e-4f && inCh0Env < 0.12f * inCh1Env) { tgtWL = 0.0f; tgtWR = 1.0f; }
                    else { tgtWL = 0.5f; tgtWR = 0.5f; }
                }
                inChWeightL += chXfadeAlpha * (tgtWL - inChWeightL);
                inChWeightR += chXfadeAlpha * (tgtWR - inChWeightR);
                rawMonoInput[static_cast<size_t>(i)] = inChWeightL * l + inChWeightR * r;
            }
        } else if (numInCh == 1) {
            const float* L = buffer.getReadPointer(0) + sliceBase;
            for (int i = 0; i < nProc; ++i) {
                rawMonoInput[static_cast<size_t>(i)] = L[i];
            }
        } else {
            std::fill(rawMonoInput.begin(), rawMonoInput.begin() + nProc, 0.0f);
        }

        // Lock-free One-Click Auto-Calibrate Wizard runs on RAW pre-gain, pre-AEC audio!
        calibrator.processBlock(rawMonoInput.data(), nProc, getSampleRate(), engine.getLastBrightness());

        // Pattern B Step 1: Cancel speaker synth bleed on PRE-GAIN mic audio so turning INPUT gain NEVER
        // invalidates learned acoustic speaker coupling (zero-loss passthrough when off or clean DI)!
        if (speakerSafe && !curLearn && !curTuner) {
            bleedCanceller.processMicBlock(rawMonoInput.data(), nProc);
        }

        // Apply smoothed INPUT gain -> monoInput & update meter + input oscilloscope
        {
            int wIdx = inputScopeWrite.load(std::memory_order_relaxed);
            for (int i = 0; i < nProc; ++i) {
                smoothedInputGain += gainSmoothCoeff * (targetInputGain - smoothedInputGain);
                const float s = rawMonoInput[static_cast<size_t>(i)] * smoothedInputGain;
                monoInput[static_cast<size_t>(i)] = s;
                sumSq += s * s;
                blockPeak = std::max(blockPeak, std::abs(s));
                if (++scopeDecimCounter >= decim) {
                    scopeDecimCounter = 0;
                    inputScopeRing[static_cast<size_t>(wIdx)].store(s, std::memory_order_relaxed);
                    wIdx = (wIdx + 1) & (kScopeSize - 1);
                }
            }
            inputScopeWrite.store(wIdx, std::memory_order_release);
        }

        // Lock-free atomic dynamic bleed floor update (ZERO audio-thread setConfig struct copies/seqlocks!)
        if (speakerSafe && !curLearn && !curTuner) {
            const float spkFloor = bleedCanceller.getBleedGateFloorRms() * std::max(0.125f, smoothedInputGain);
            engine.setDynamicBleedGateFloorRms(spkFloor);
        } else {
            engine.setDynamicBleedGateFloorRms(0.0f);
        }

        int nSliceEvents = 0;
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
            const int nRawEvents = engine.processBlock(monoInput.data(), nProc, eventScratch.data(),
                                                       static_cast<int>(eventScratch.size()));
            nSliceEvents = harmonizer.processEvents(eventScratch.data(), nRawEvents,
                                                    harmEventScratch.data(), static_cast<int>(harmEventScratch.size()));
            for (int i = 0; i < nSliceEvents; ++i) emitToOutputs(harmEventScratch[static_cast<size_t>(i)], sliceBase);
        }

        // Clear output slice before writing dryThru / PreviewSynth
        for (int ch = 0; ch < numOutCh; ++ch) {
            buffer.clear(ch, sliceBase, nProc);
        }

        if (numOutCh >= 1 && (targetDryGain > 1e-4f || smoothedDryGain > 1e-4f)) {
            float* outL = buffer.getWritePointer(0) + sliceBase;
            float* outR = (numOutCh >= 2) ? (buffer.getWritePointer(1) + sliceBase) : nullptr;
            float dg = smoothedDryGain;
            for (int i = 0; i < nProc; ++i) {
                dg += gainSmoothCoeff * (targetDryGain - dg);
                const float d = rawMonoInput[static_cast<size_t>(i)] * dg;
                outL[i] = d;
                if (outR != nullptr) outR[i] = d;
            }
            smoothedDryGain = (dg < 1e-6f && targetDryGain == 0.0f) ? 0.0f : dg;
        } else {
            smoothedDryGain = 0.0f;
        }

        // Built-in Zero-Latency MPE Multi-Layer Studio Synth (sample-accurate event interleaving, muted during Tuner/Learn!)
        if (synthOn && numOutCh >= 1) {
            float* outL = buffer.getWritePointer(0) + sliceBase;
            float* outR = (numOutCh >= 2) ? (buffer.getWritePointer(1) + sliceBase) : nullptr;
            int curSamp = 0;
            for (int i = 0; i < nSliceEvents; ++i) {
                const int evSamp = std::clamp(harmEventScratch[static_cast<size_t>(i)].sampleOffset, curSamp, nProc);
                if (evSamp > curSamp) {
                    previewSynth.renderAndAdd(outL + curSamp, outR ? (outR + curSamp) : nullptr, evSamp - curSamp);
                    curSamp = evSamp;
                }
                previewSynth.handleMidiEvent(harmEventScratch[static_cast<size_t>(i)].ev);
            }
            if (curSamp < nProc) {
                previewSynth.renderAndAdd(outL + curSamp, outR ? (outR + curSamp) : nullptr, nProc - curSamp);
            }
        }

        // Transparent master soft-clip ceiling: bit-exact linear below 0.85 (-1.4 dBFS), smoothly caps at +/-0.98
        const bool dryActive = (targetDryGain > 1e-4f) || (smoothedDryGain > 1e-4f);
        if ((dryActive || synthOn) && numOutCh >= 1) {
            auto softLimit = [](float x) noexcept -> float {
                const float ax = std::abs(x);
                if (ax <= 0.85f) return x;
                const float lim = 0.85f + 0.13f * std::tanh((ax - 0.85f) * (1.0f / 0.13f));
                return (x < 0.0f) ? -lim : lim;
            };
            float* outL = buffer.getWritePointer(0) + sliceBase;
            float* outR = (numOutCh >= 2) ? (buffer.getWritePointer(1) + sliceBase) : nullptr;
            for (int i = 0; i < nProc; ++i) {
                outL[i] = softLimit(outL[i]);
                if (outR != nullptr) outR[i] = softLimit(outR[i]);
            }
        }

        // Push decimated wet synth/output audio into lock-free oscilloscope ring buffer
        if (numOutCh >= 1) {
            const float* outL = buffer.getReadPointer(0) + sliceBase;
            const float* outR = (numOutCh >= 2) ? (buffer.getReadPointer(1) + sliceBase) : nullptr;
            int wIdx = synthScopeWrite.load(std::memory_order_relaxed);
            for (int i = 0; i < nProc; ++i) {
                if (++synthScopeDecimCounter >= decim) {
                    synthScopeDecimCounter = 0;
                    const float s = (curTuner || curLearn) ? 0.0f : (outR ? (0.5f * (outL[i] + outR[i])) : outL[i]);
                    synthScopeRing[static_cast<size_t>(wIdx)].store(s, std::memory_order_relaxed);
                    wIdx = (wIdx + 1) & (kScopeSize - 1);
                }
            }
            synthScopeWrite.store(wIdx, std::memory_order_release);
        }

        // Pattern B Step 2: Push exact rendered speaker synth output as NLMS anti-feedback reference
        if (speakerSafe && !curLearn && !curTuner && numOutCh >= 1) {
            const float* outL = buffer.getReadPointer(0) + sliceBase;
            const float* outR = (numOutCh >= 2) ? (buffer.getReadPointer(1) + sliceBase) : nullptr;
            bleedCanceller.pushSynthReference(outL, outR, nProc);
        }
    }

    float blockRms = std::sqrt(sumSq / static_cast<float>(std::max(1, numSamples)));
    float prevRms = uiInputRms.load(std::memory_order_relaxed);
    uiInputRms.store(prevRms * 0.7f + blockRms * 0.3f, std::memory_order_relaxed);
    if (blockPeak > uiInputPeak.load(std::memory_order_relaxed)) {
        uiInputPeak.store(blockPeak, std::memory_order_relaxed);
    }

#if JUCE_MAC
    if (sendToVirtualMpe && mpeBatchCount > 0) {
        getSharedMpePort().sendBatchAudioThreadSafe(mpeBatch.data(), mpeBatchCount);
    }
#endif
    if (recActive) {
        recSampleCursor += static_cast<uint64_t>(std::max(0, numSamples));
    }

    if (curTuner || curLearn) {
        for (auto& uv : uiVoices) {
            uv.active.store(false, std::memory_order_relaxed);
            uv.latched.store(false, std::memory_order_relaxed);
            uv.stringIndex.store(-1, std::memory_order_relaxed);
            uv.articulation.store(0, std::memory_order_relaxed);
        }
        uiHarmCount.store(0, std::memory_order_relaxed);
        for (auto& hn : uiHarmNotes) hn.store(-1, std::memory_order_relaxed);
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
        int harmBuf[fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES]{};
        const int hCnt = harmonizer.getActiveHarmonyNotes(harmBuf, fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES);
        for (int i = 0; i < fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES; ++i) {
            uiHarmNotes[static_cast<size_t>(i)].store((i < hCnt) ? harmBuf[i] : -1, std::memory_order_relaxed);
        }
        uiHarmCount.store(hCnt, std::memory_order_release);

        auto bassSnap = engine.getBassOctaveSnapshot();
        uiBassOctActive.store(bassSnap.active, std::memory_order_relaxed);
        uiBassOctMidi.store(bassSnap.emittedMidiNote, std::memory_order_relaxed);
        uiBassOctChannel.store(bassSnap.channel, std::memory_order_relaxed);
    }
    uiBleedErleDb.store(bleedCanceller.getLastEchoReductionDb(), std::memory_order_relaxed);
    uiBleedDelayLocked.store(bleedCanceller.isDelayLocked(), std::memory_order_relaxed);
    uiSynthActiveVoices.store(previewSynth.getActiveVoiceCount(), std::memory_order_relaxed);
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

int FretMIDIProcessor::getActiveHarmonyNotes(int* outNotes, int maxN) const {
    if (!outNotes || maxN <= 0) return 0;
    const int cnt = std::clamp(uiHarmCount.load(std::memory_order_acquire), 0,
                               std::min(maxN, fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES));
    int written = 0;
    for (int i = 0; i < cnt; ++i) {
        const int n = uiHarmNotes[static_cast<size_t>(i)].load(std::memory_order_relaxed);
        if (n >= 0 && n < 128) outNotes[written++] = n;
    }
    return written;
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

void FretMIDIProcessor::copyInputScope(float* dst, int numSamples) const {
    if (!dst || numSamples <= 0) return;
    const int n = std::min(numSamples, kScopeSize);
    const int w = inputScopeWrite.load(std::memory_order_acquire);
    const int start = (w - n + kScopeSize) & (kScopeSize - 1);
    for (int i = 0; i < n; ++i) {
        dst[i] = inputScopeRing[static_cast<size_t>((start + i) & (kScopeSize - 1))].load(std::memory_order_relaxed);
    }
}

void FretMIDIProcessor::copySynthScope(float* dst, int numSamples) const {
    if (!dst || numSamples <= 0) return;
    const int n = std::min(numSamples, kScopeSize);
    const int w = synthScopeWrite.load(std::memory_order_acquire);
    const int start = (w - n + kScopeSize) & (kScopeSize - 1);
    for (int i = 0; i < n; ++i) {
        dst[i] = synthScopeRing[static_cast<size_t>((start + i) & (kScopeSize - 1))].load(std::memory_order_relaxed);
    }
}

juce::AudioProcessorEditor* FretMIDIProcessor::createEditor() {
    return new FretMIDIEditor(*this);
}

void FretMIDIProcessor::getStateInformation(juce::MemoryBlock& destData) {
    auto state = apvts.copyState();
    std::unique_ptr<juce::XmlElement> xml(state.createXml());
    if (xml) {
        xml->setAttribute("currentPresetIndex", currentPresetIndex.load(std::memory_order_relaxed));
        if (activeGuitarProfile.calibrated) {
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
}

void FretMIDIProcessor::setStateInformation(const void* data, int sizeInBytes) {
    std::unique_ptr<juce::XmlElement> xml(getXmlFromBinary(data, sizeInBytes));
    if (xml && xml->hasTagName(apvts.state.getType())) {
        currentPresetIndex.store(std::clamp(xml->getIntAttribute("currentPresetIndex", 0), 0, 7), std::memory_order_relaxed);
        xml->removeAttribute("currentPresetIndex");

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
        } else {
            fretmidi::GuitarProfile generic;
            generic.resetToGeneric();
            activeGuitarProfile = generic;
            engine.setGuitarProfile(generic);
            uiGuitarProfileCalibrated.store(false, std::memory_order_release);
        }

        // Migrate legacy single-patch states cleanly inside the ValueTree BEFORE replaceState
        // (never call setValueNotifyingHost() inside setStateInformation!).
        auto vt = juce::ValueTree::fromXml(*xml);
        static constexpr const char* kSynthIds[5] = {
            "synthMkgee", "synthSigur", "synthSubOrgan", "synthVangelis", "synthGlassChoir"
        };
        auto findParamNode = [&](const char* paramId) -> juce::ValueTree {
            for (int c = 0; c < vt.getNumChildren(); ++c) {
                auto ch = vt.getChild(c);
                if (ch.hasType("PARAM") && ch.getProperty("id").toString() == paramId) return ch;
            }
            return {};
        };
        bool anyLayer = false;
        for (int i = 0; i < 5; ++i) {
            auto node = findParamNode(kSynthIds[i]);
            if (node.isValid() && static_cast<float>(node.getProperty("value", 0.0f)) > 0.5f) anyLayer = true;
        }
        if (!anyLayer) {
            auto legNode = findParamNode("previewSynthPatch");
            const int legacy = legNode.isValid()
                ? std::clamp(static_cast<int>(std::lround(static_cast<float>(legNode.getProperty("value", 0.0f)))), 0, 5)
                : 0;
            if (legacy >= 1 && legacy <= 5) {
                auto dstNode = findParamNode(kSynthIds[legacy - 1]);
                if (dstNode.isValid()) {
                    dstNode.setProperty("value", 1.0f, nullptr);
                } else {
                    juce::ValueTree newP("PARAM");
                    newP.setProperty("id", kSynthIds[legacy - 1], nullptr);
                    newP.setProperty("value", 1.0f, nullptr);
                    vt.addChild(newP, -1, nullptr);
                }
            }
        }
        apvts.replaceState(vt);
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new FretMIDIProcessor();
}

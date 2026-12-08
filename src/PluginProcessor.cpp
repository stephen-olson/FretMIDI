#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "StandaloneBridge.h"
#include "dsp/ModelWeights.h"
#include <chrono>
#if JUCE_MAC
#include <CoreMIDI/CoreMIDI.h>
#endif

namespace {
using P = fretmidi::ParamId;
constexpr P paramAt(P base, size_t off) noexcept { return static_cast<P>(static_cast<size_t>(base) + off); }
int latencyForMode(bool studio, double sr) noexcept { return static_cast<int>(std::lround((0.006 + 0.0116 * static_cast<double>(studio)) * sr)); }

#if JUCE_MAC
struct SharedVirtualMpePort {
    juce::CriticalSection lock;
    MIDIClientRef client{0};
    MIDIEndpointRef source{0};
    int refCount{0};

    void acquire(bool isStandalone) {
        const juce::ScopedLock sl(lock);
        if (source != 0) { ++refCount; return; }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if (MIDIClientCreate(CFSTR("Felt"), nullptr, nullptr, &client) == noErr && client != 0) {
            static const CFStringRef kNames[2] = {CFSTR("FretMIDI MPE Out"), CFSTR("Felt MPE Out")};
            static constexpr SInt32 kUids[2] = {0x46726D56, 0x46726D4D};
            const size_t sa = static_cast<size_t>(isStandalone);
            if (MIDISourceCreate(client, kNames[sa], &source) == noErr && source != 0) {
                MIDIObjectSetIntegerProperty(source, kMIDIPropertyUniqueID, kUids[sa]);
                MIDIObjectSetStringProperty(source, kMIDIPropertyDisplayName, kNames[sa]);
                refCount = 1;
            } else { source = 0; MIDIClientDispose(client); client = 0; }
        }
#pragma clang diagnostic pop
    }

    void release() {
        const juce::ScopedLock sl(lock);
        if (refCount > 0 && --refCount == 0) {
            if (source != 0) { MIDIEndpointDispose(source); source = 0; }
            if (client != 0) { MIDIClientDispose(client); client = 0; }
        }
    }

    bool isActive() { const juce::ScopedLock sl(lock); return source != 0; }
    struct RawMidiMsg { Byte data[4]{}; ByteCount len{0}; };

    void sendBatchAudioThreadSafe(const RawMidiMsg* msgs, int count) {
        if (count <= 0) return;
        const juce::ScopedTryLock tl(lock);
        if (!tl.isLocked() || source == 0) return;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        alignas(4) Byte pktBuf[2048];
        auto* pktList = reinterpret_cast<MIDIPacketList*>(pktBuf);
        MIDIPacket* pkt = MIDIPacketListInit(pktList);
        bool queued = false;
        for (int i = 0; i < count; ++i) {
            if (msgs[i].len == 0 || msgs[i].len > 4) continue;
            MIDIPacket* next = MIDIPacketListAdd(pktList, sizeof(pktBuf), pkt, 0, msgs[i].len, msgs[i].data);
            if (!next) {
                if (queued) MIDIReceived(source, pktList);
                pkt = MIDIPacketListInit(pktList);
                next = MIDIPacketListAdd(pktList, sizeof(pktBuf), pkt, 0, msgs[i].len, msgs[i].data);
            }
            if (next) { pkt = next; queued = true; }
        }
        if (queued) MIDIReceived(source, pktList);
#pragma clang diagnostic pop
    }
};
SharedVirtualMpePort& getSharedMpePort() { static SharedVirtualMpePort inst; return inst; }
#endif

void writeProfileXml(juce::XmlElement& gp, const fretmidi::GuitarProfile& p) {
    gp.setAttribute("calibrated", static_cast<int>(p.calibrated));
    for (size_t s = 0; s < 6; ++s) {
        auto* se = gp.createNewChildElement("S" + juce::String(static_cast<int>(s)));
        se->setAttribute("v", static_cast<int>(p.stringValid[s]));
        se->setAttribute("r", static_cast<double>(p.stringRms[s]));
        for (size_t k = 0; k < 4; ++k) {
            se->setAttribute("m" + juce::String(static_cast<int>(k)), static_cast<double>(p.timbreMean[s][k]));
            se->setAttribute("iv" + juce::String(static_cast<int>(k)), static_cast<double>(p.timbreInvVar[s][k]));
        }
    }
}

void readProfileXml(const juce::XmlElement& gp, fretmidi::GuitarProfile& p) {
    p.resetToGeneric();
    p.calibrated = gp.getIntAttribute("calibrated", 0) != 0;
    for (size_t s = 0; s < 6; ++s) if (const auto* se = gp.getChildByName("S" + juce::String(static_cast<int>(s)))) {
        p.stringValid[s] = se->getIntAttribute("v", 0) != 0;
        p.stringRms[s] = static_cast<float>(se->getDoubleAttribute("r", 0.10));
        for (size_t k = 0; k < 4; ++k) {
            p.timbreMean[s][k] = static_cast<float>(se->getDoubleAttribute("m" + juce::String(static_cast<int>(k)), 0.0));
            p.timbreInvVar[s][k] = static_cast<float>(se->getDoubleAttribute("iv" + juce::String(static_cast<int>(k)), 1.0));
        }
    }
    p.finalizeCalibration();
}
} // namespace

FretMIDIProcessor::FretMIDIProcessor()
    : AudioProcessor(BusesProperties().withInput("Input", juce::AudioChannelSet::stereo(), true).withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, juce::Identifier("FretMIDI"), createParameterLayout()) {
    for (size_t i = 0; i < fretmidi::kNumParams; ++i) paramPtrs[i] = apvts.getRawParameterValue(fretmidi::kParamSpecs[i].key);
    engine.loadWeights(fretmidi::MODEL_WEIGHTS_DATA, fretmidi::MODEL_WEIGHTS_SIZE);
    recEvents.resize(static_cast<size_t>(kMaxRecordedEvents));
    if (fretmidi::AUX_WEIGHTS_0_DATA && fretmidi::AUX_WEIGHTS_0_SIZE > 0) engine.loadAuxBrain(0, fretmidi::AUX_WEIGHTS_0_DATA, fretmidi::AUX_WEIGHTS_0_SIZE, 0.25f);
    const float wAux1 = 0.35f * static_cast<float>(fretmidi::AUX_WEIGHTS_1_DATA && fretmidi::AUX_WEIGHTS_1_SIZE > 0 && engine.loadAuxBrain(1, fretmidi::AUX_WEIGHTS_1_DATA, fretmidi::AUX_WEIGHTS_1_SIZE, 0.35f));
    engine.setEnsembleWeights(0.75f - wAux1, 0.25f, wAux1);
    loadGuitarProfileFromDisk(); loadUserPresetsFromDisk();
    if (isStandaloneApp()) applyPreset(0);
#if JUCE_MAC
    getSharedMpePort().acquire(wrapperType == wrapperType_Standalone);
#endif
}

FretMIDIProcessor::~FretMIDIProcessor() {
#if JUCE_MAC
    getSharedMpePort().release();
#endif
}

juce::AudioProcessorValueTreeState::ParameterLayout FretMIDIProcessor::createParameterLayout() {
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> p;
    p.reserve(fretmidi::kNumParams);
    for (const auto& s : fretmidi::kParamSpecs) {
        const juce::ParameterID pid{s.key, 1};
        switch (s.kind) {
            case fretmidi::ParamKind::Float: p.push_back(std::make_unique<juce::AudioParameterFloat>(pid, s.title, juce::NormalisableRange<float>(s.minVal, s.maxVal, s.step), s.defVal)); break;
            case fretmidi::ParamKind::Int:   p.push_back(std::make_unique<juce::AudioParameterInt>(pid, s.title, static_cast<int>(s.minVal), static_cast<int>(s.maxVal), static_cast<int>(s.defVal))); break;
            case fretmidi::ParamKind::Bool:  p.push_back(std::make_unique<juce::AudioParameterBool>(pid, s.title, s.defVal >= 0.5f)); break;
            case fretmidi::ParamKind::Choice: {
                juce::StringArray items;
                for (uint8_t c = 0; c < s.numChoices; ++c) items.add(s.choices[c]);
                p.push_back(std::make_unique<juce::AudioParameterChoice>(pid, s.title, items, static_cast<int>(s.defVal)));
                break;
            }
        }
    }
    return {p.begin(), p.end()};
}

const juce::String FretMIDIProcessor::getProgramName(int index) {
    return fretmidi::kSoundscapes[static_cast<size_t>(std::clamp(index, 0, static_cast<int>(fretmidi::kSoundscapes.size()) - 1))].name;
}
void FretMIDIProcessor::setPlainParam(P id, float plainVal) {
    if (auto* p = apvts.getParameter(fretmidi::kParamSpecs[static_cast<size_t>(id)].key)) p->setValueNotifyingHost(p->convertTo0to1(plainVal));
}

void FretMIDIProcessor::applyPreset(int presetIndex) {
    const int idx = std::clamp(presetIndex, 0, static_cast<int>(fretmidi::kSoundscapes.size()) - 1);
    currentPresetIndex.store(idx, std::memory_order_relaxed);
    activeUserPresetIndex.store(-1, std::memory_order_relaxed);
    const auto& s = fretmidi::kSoundscapes[static_cast<size_t>(idx)];
    const float voc = static_cast<float>(s.vocal);
    const std::pair<P, float> pairs[] = {
        {P::InputMode, voc}, {P::PreviewSynthPatch, 0.0f}, {P::SynthSpace, s.space}, {P::SynthReverbTone, s.reverbTone},
        {P::SynthShimmer, s.shimmer}, {P::SynthShimmerColor, s.shimmerColor}, {P::SynthTone, s.tone}, {P::SynthRes, s.res},
        {P::SynthDrive, s.drive}, {P::SynthDriveBias, s.driveBias}, {P::SynthWarp, s.warp}, {P::SynthWarpRate, s.warpRate},
        {P::SynthDelay, s.delay}, {P::SynthDelayTime, s.delayTime}, {P::SynthSplicer, 0.0f}, {P::SynthSwell, 0.0f},
        {P::SynthGlide, 0.0f}, {P::SynthBpm, 132.0f}, {P::SynthMix, s.mix}, {P::BassSplit, 0.0f}, {P::PadFreeze, 0.0f},
        {P::HarmMode, static_cast<float>(s.hMode)}, {P::HarmKey, static_cast<float>(s.hKey)}, {P::HarmScale, static_cast<float>(s.hScale)},
        {P::HarmIntervals, static_cast<float>(s.hIntervals)}, {P::HarmSnap, static_cast<float>(s.hSnap)}, {P::HarmMix, s.hMix},
        {P::SpeakerSafe, static_cast<float>(s.spkSafe)}, {P::InputProfile, static_cast<float>(s.inProf)}, {P::TrackingMode, voc},
        {P::BendMode, 2.0f}, {P::BendRange, 2.0f}, {P::BendDeadzone, 2.0f - voc},
        {P::VelocityMode, static_cast<float>(s.velMode)}, {P::EmitTimbre, 1.0f}, {P::EmitPressure, static_cast<float>(s.pressMode)},
        {P::NoiseGateDb, s.gateDb}, {P::Sensitivity, s.sens}};
    for (size_t i = 0; i < 5; ++i) setPlainParam(paramAt(P::SynthMkgee, i), static_cast<float>((s.layerMask >> i) & 1u));
    for (const auto& [id, v] : pairs) setPlainParam(id, v);
    if (s.spkSafe) { setPlainParam(P::DryThru, 0.0f); setPlainParam(P::DryLevel, 0.0f); }
}

bool FretMIDIProcessor::isVirtualMidiActive() const {
#if JUCE_MAC
    return rawParam(P::VirtualMpeOut) > 0.5f && getSharedMpePort().isActive();
#else
    return false;
#endif
}

void FretMIDIProcessor::resetGuitarProfile() {
    activeGuitarProfile.resetToGeneric();
    engine.setGuitarProfile(activeGuitarProfile);
    uiGuitarProfileCalibrated.store(false, std::memory_order_release);
    getAppDataFile("guitar_profile.xml").deleteFile();
    getAppDataFile("guitar_profile.json").deleteFile();
}

bool FretMIDIProcessor::pollAndPersistCompletedGuitarProfile() {
    fretmidi::GuitarProfile prof{};
    if (!learnWizard.consumeCompletedProfile(prof)) return false;
    activeGuitarProfile = prof; engine.setGuitarProfile(prof);
    uiGuitarProfileCalibrated.store(prof.calibrated, std::memory_order_release);
    saveGuitarProfileToDisk(prof);
    return true;
}

void FretMIDIProcessor::startMidiRecording() { recResetRequested.store(true, std::memory_order_release); midiRecording.store(true, std::memory_order_release); }
void FretMIDIProcessor::applyPendingLatencyOnMessageThread() {
    if (const int lat = pendingLatencySamples.exchange(-1, std::memory_order_acq_rel); lat >= 0) setLatencySamples(lat);
}

bool FretMIDIProcessor::exportRecordedMidiToFile(const juce::File& file) {
    stopMidiRecording();
    for (int spin = 0; spin < 200 && recWriteInFlight.load(std::memory_order_acquire) != 0u; ++spin) juce::Thread::yield();
    const int count = std::clamp(recEventCount.load(std::memory_order_acquire), 0, kMaxRecordedEvents);
    if (count <= 0) return false;

    constexpr int kTPQ = 480;
    const double sr = std::max(8000.0, recSampleRate.load(std::memory_order_relaxed)), bpm = std::clamp(recHostBpm.load(std::memory_order_relaxed), 30.0, 300.0);
    const double ticksPerSample = (static_cast<double>(kTPQ) * (bpm / 60.0)) / sr;
    juce::MidiMessageSequence seq;
    seq.addEvent(juce::MidiMessage::tempoMetaEvent(static_cast<int>(std::lround(60000000.0 / bpm))), 0.0);
    seq.addEvent(juce::MidiMessage::textMetaEvent(3, "Felt MPE Take"), 0.0);

    static constexpr int kBendRanges[3] = {2, 12, 48};
    const int bendRange = kBendRanges[std::clamp(static_cast<int>(rawParam(P::BendRange)), 0, 2)];
    uint32_t chMask = 0u;
    for (int i = 0; i < count; ++i) chMask |= (1u << std::clamp<int>(recEvents[static_cast<size_t>(i)].channel, 1, 16));
    for (int ch = 1; ch <= 16; ++ch) if ((chMask >> ch) & 1u) {
        const int rpn[4][2] = {{101, 0}, {100, 0}, {6, bendRange}, {38, 0}};
        for (const auto& cc : rpn) seq.addEvent(juce::MidiMessage::controllerEvent(ch, cc[0], cc[1]), 0.0);
    }

    const uint64_t t0 = recEvents[0].sampleTime;
    std::array<std::array<int, 128>, 17> openCount{};
    double maxTick = 0.0;
    int emittedNoteOns = 0;
    for (int i = 0; i < count; ++i) {
        const auto& ev = recEvents[static_cast<size_t>(i)];
        const double tick = static_cast<double>(ev.sampleTime - std::min(ev.sampleTime, t0)) * ticksPerSample;
        const int ch = std::clamp<int>(ev.channel, 1, 16), d1 = static_cast<int>(ev.data1), d2 = std::clamp<int>(ev.data2, 0, 127), note = std::clamp(d1, 0, 127);
        int& oc = openCount[static_cast<size_t>(ch)][static_cast<size_t>(note)];
        if (ev.type == 0u && d2 > 0) {
            if (oc > 0) { seq.addEvent(juce::MidiMessage::noteOff(ch, note), tick); --oc; }
            seq.addEvent(juce::MidiMessage::noteOn(ch, note, static_cast<juce::uint8>(d2)), tick);
            ++oc; ++emittedNoteOns;
        } else if (ev.type == 1u && oc > 0) { seq.addEvent(juce::MidiMessage::noteOff(ch, note), tick); --oc; }
        else if (ev.type == 2u) seq.addEvent(juce::MidiMessage::pitchWheel(ch, std::clamp(d1, 0, 16383)), tick);
        else if (ev.type == 3u) seq.addEvent(juce::MidiMessage::controllerEvent(ch, 74, d2), tick);
        else if (ev.type == 4u) seq.addEvent(juce::MidiMessage::channelPressureChange(ch, d2), tick);
        maxTick = std::max(maxTick, tick);
    }
    if (emittedNoteOns <= 0) return false;
    for (int ch = 1; ch <= 16; ++ch) for (int n = 0; n < 128; ++n)
        for (int& oc = openCount[static_cast<size_t>(ch)][static_cast<size_t>(n)]; oc > 0; --oc) seq.addEvent(juce::MidiMessage::noteOff(ch, n), maxTick + 120.0);
    seq.sort(); seq.updateMatchedPairs();
    juce::MidiFile mf; mf.setTicksPerQuarterNote(kTPQ); mf.addTrack(seq);
    file.getParentDirectory().createDirectory();
    juce::FileOutputStream fos(file);
    if (!fos.openedOk()) return false;
    fos.setPosition(0); fos.truncate();
    return mf.writeTo(fos);
}

juce::File FretMIDIProcessor::getAppDataFile(const char* filename) {
    auto dir = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory).getChildFile("Application Support").getChildFile("FretMIDI");
    dir.createDirectory();
    return dir.getChildFile(filename);
}

void FretMIDIProcessor::saveGuitarProfileToDisk(const fretmidi::GuitarProfile& p) {
    juce::XmlElement gp("GuitarProfile"); writeProfileXml(gp, p);
    getAppDataFile("guitar_profile.xml").replaceWithText(gp.toString());
}

void FretMIDIProcessor::loadGuitarProfileFromDisk() {
    if (auto xml = juce::parseXML(getAppDataFile("guitar_profile.xml"))) {
        readProfileXml(*xml, activeGuitarProfile);
        engine.setGuitarProfile(activeGuitarProfile);
        uiGuitarProfileCalibrated.store(activeGuitarProfile.calibrated, std::memory_order_release);
    }
}

void FretMIDIProcessor::loadUserPresetsFromDisk() {
    userPresets.clear();
    const auto parsed = juce::JSON::parse(getAppDataFile("user_presets.json").loadFileAsString());
    if (const auto* arr = parsed.getArray()) {
        for (int i = 0; i < std::min(8, arr->size()); ++i) if (auto* obj = (*arr)[i].getDynamicObject()) {
            UserPresetInfo info{"U" + juce::String(static_cast<int>(userPresets.size()) + 1), obj->getProperty("name").toString().trim(),
                                static_cast<bool>(obj->getProperty("vocal")), obj->getProperty("xml").toString()};
            if (info.name.isNotEmpty() && info.xmlState.isNotEmpty()) userPresets.push_back(std::move(info));
        }
    }
}

void FretMIDIProcessor::saveUserPresetsToDisk() {
    juce::Array<juce::var> arr;
    for (size_t i = 0; i < userPresets.size(); ++i) {
        userPresets[i].code = "U" + juce::String(static_cast<int>(i) + 1);
        auto* obj = new juce::DynamicObject();
        obj->setProperty("code", userPresets[i].code); obj->setProperty("name", userPresets[i].name);
        obj->setProperty("vocal", userPresets[i].vocal); obj->setProperty("xml", userPresets[i].xmlState);
        arr.add(juce::var(obj));
    }
    getAppDataFile("user_presets.json").replaceWithText(juce::JSON::toString(juce::var(arr)));
}

int FretMIDIProcessor::saveCurrentAsUserPreset(int overwriteSlot) {
    static constexpr const char* kTitles[5] = {"Tape", "Bowed", "Organ", "Brass", "Glass"};
    juce::StringArray active;
    for (size_t i = 0; i < 5; ++i) if (rawParam(paramAt(P::SynthMkgee, i)) > 0.5f) active.add(kTitles[i]);
    const bool vocal = isVocalMode();
    const bool splitOn = fretmidi::resolvePlayLayout(vocal, rawParam(P::TrackingMode) > 0.5f, rawParam(P::BassSplit) > 0.5f) == fretmidi::PlayLayout::BassSplit;
    const juce::String cntBase[4] = {"Dry Patch", active[0], active.joinIntoString(" + "), juce::String(active.size()) + " Voices"};
    juce::String base = cntBase[static_cast<size_t>(std::min(3, active.size()))];
    if (vocal) { const juce::String vSuf[2] = {"Patch", active[0]}; base = "Vocal " + vSuf[static_cast<size_t>(!active.isEmpty())]; }
    else if (splitOn && active.size() <= 1) base += " Split";

    int slotIdx = std::clamp(activeUserPresetIndex.load(std::memory_order_relaxed), 0, 7);
    if (overwriteSlot >= 0 && overwriteSlot < static_cast<int>(userPresets.size())) slotIdx = overwriteSlot;
    else if (userPresets.size() < 8) { slotIdx = static_cast<int>(userPresets.size()); userPresets.push_back({}); }

    juce::String label = base;
    for (int suf = 2;; ++suf) {
        bool clash = false;
        for (int i = 0; i < static_cast<int>(userPresets.size()); ++i)
            if (i != slotIdx && userPresets[static_cast<size_t>(i)].name.equalsIgnoreCase(label)) clash = true;
        if (!clash) break;
        label = base + " " + juce::String(suf);
    }
    auto xml = apvts.copyState().createXml();
    if (!xml) return -1;
    userPresets[static_cast<size_t>(slotIdx)] = {"U" + juce::String(slotIdx + 1), label, vocal, xml->toString()};
    saveUserPresetsToDisk();
    activeUserPresetIndex.store(slotIdx, std::memory_order_relaxed);
    return slotIdx;
}

bool FretMIDIProcessor::applyUserPreset(int userIdx) {
    if (static_cast<unsigned>(userIdx) >= userPresets.size()) return false;
    auto xml = juce::parseXML(userPresets[static_cast<size_t>(userIdx)].xmlState);
    if (!xml || !xml->hasTagName(apvts.state.getType())) return false;
    const float prevTuning = rawParam(P::TuningRange);
    std::array<float, 6> prevOpen{};
    for (size_t s = 0; s < 6; ++s) prevOpen[s] = rawParam(paramAt(P::OpenMidi0, s));
    apvts.replaceState(juce::ValueTree::fromXml(*xml));
    setPlainParam(P::TuningRange, prevTuning);
    for (size_t s = 0; s < 6; ++s) setPlainParam(paramAt(P::OpenMidi0, s), prevOpen[s]);
    setPlainParam(P::PadFreeze, 0.0f);
    activeUserPresetIndex.store(userIdx, std::memory_order_relaxed);
    return true;
}

void FretMIDIProcessor::deleteUserPreset(int userIdx) {
    if (static_cast<unsigned>(userIdx) >= userPresets.size()) return;
    userPresets.erase(userPresets.begin() + userIdx);
    saveUserPresetsToDisk();
    const int curU = activeUserPresetIndex.load(std::memory_order_relaxed), nextU[2] = {curU - 1, -1};
    if (curU >= userIdx) activeUserPresetIndex.store(nextU[static_cast<size_t>(curU == userIdx)], std::memory_order_relaxed);
}

void FretMIDIProcessor::clearScopeRing() noexcept {
    for (auto& a : synthScopeRing) a.store(0.0f, std::memory_order_relaxed);
    synthScopeWrite.store(0, std::memory_order_relaxed);
    synthScopeDecimCounter = 0;
}

void FretMIDIProcessor::prepareToPlay(double sampleRate, int samplesPerBlock) {
    const size_t cap = static_cast<size_t>(std::max(samplesPerBlock, 2048));
    rawMonoInput.assign(cap, 0.0f); monoInput.assign(cap, 0.0f);
    engine.prepare(sampleRate, std::max(samplesPerBlock, 2048));
    engine.setAsyncLiveMode(!isNonRealtime());
#if JUCE_MAC
    if (fretmidi::standalone::isAvailable()) juce::MessageManager::callAsync([]() { fretmidi::standalone::configureLowLatency(64); });
#endif
    harmonizer.reset(); previewSynth.prepare(sampleRate); bleedCanceller.prepare(sampleRate);
    bleedCanceller.setAggressiveness(0.92f); calibrator.reset();
    smoothedInputGain = juce::Decibels::decibelsToGain(rawParam(P::InputGainDb));
    smoothedDryGain = inCh0Env = inCh1Env = smoothedRms = smoothedCpu = 0.0f;
    inChWeightL = inChWeightR = 0.5f; lastPublishedSpkFloor = -1.0f; lastTuner = {};
    midiSustainPedalDown = wasPlaying = hasPushedCfg = false;
    wasTunerMode = tunerMode.load(std::memory_order_acquire);
    lastSampleRate = sampleRate; lastLatencyStudioMode = isStudioMode(); wasLearnMode = learnWizard.isActive();
    pendingLatencySamples.store(-1, std::memory_order_relaxed);
    setLatencySamples(latencyForMode(lastLatencyStudioMode, sampleRate));
    clearScopeRing();
}

void FretMIDIProcessor::releaseResources() {
    engine.setAsyncLiveMode(false);
    engine.reset(); harmonizer.reset(); previewSynth.reset(); bleedCanceller.reset(); calibrator.reset();
    midiSustainPedalDown = wasTunerMode = false; lastTuner = {};
    uiSnap.publish(UiTelemetry{});
    clearScopeRing();
}

bool FretMIDIProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    const auto inSet = layouts.getMainInputChannelSet(), outSet = layouts.getMainOutputChannelSet();
    return (inSet == juce::AudioChannelSet::mono() || inSet == juce::AudioChannelSet::stereo()) &&
           (outSet == juce::AudioChannelSet::mono() || outSet == juce::AudioChannelSet::stereo());
}

void FretMIDIProcessor::updateEngineConfigFromParams() {
    std::array<float, fretmidi::kNumParams> p{};
    for (size_t i = 0; i < fretmidi::kNumParams; ++i) p[i] = rawParam(static_cast<P>(i));
    const float rawFloor = bleedCanceller.getBleedGateFloorRms() * std::max(0.125f, smoothedInputGain);
    if (lastPublishedSpkFloor < 0.0f || rawFloor == 0.0f || std::abs(rawFloor - lastPublishedSpkFloor) > 2.0e-4f) lastPublishedSpkFloor = rawFloor;
    auto cfg = engine.getConfig();
    fretmidi::applyParamsToDsp(p, midiSustainPedalDown, lastPublishedSpkFloor, cfg, harmonizer, previewSynth, bleedCanceller);
    if (cfg.studioMode != lastLatencyStudioMode) {
        lastLatencyStudioMode = cfg.studioMode;
        pendingLatencySamples.store(latencyForMode(cfg.studioMode, lastSampleRate), std::memory_order_release);
    }
    if (!hasPushedCfg || !(cfg == lastPushedCfg)) { engine.setConfig(cfg); lastPushedCfg = cfg; hasPushedCfg = true; }
}

void FretMIDIProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) {
    juce::ScopedNoDenormals noDenormals;
    const auto tStart = std::chrono::steady_clock::now();
    const int numInCh = getTotalNumInputChannels(), numOutCh = getTotalNumOutputChannels(), numSamples = buffer.getNumSamples();

    for (const auto metadata : midiMessages) {
        const auto msg = metadata.getMessage();
        if (msg.isController() && msg.getControllerNumber() == 64) midiSustainPedalDown = msg.getControllerValue() >= 64;
    }
    updateEngineConfigFromParams();
    midiMessages.clear();

    bool isPlayingNow = false;
    double hostBpm = static_cast<double>(rawParam(P::SynthBpm));
    if (auto* ph = getPlayHead()) if (auto pos = ph->getPosition()) {
        isPlayingNow = pos->getIsPlaying();
        if (auto bpmOpt = pos->getBpm(); bpmOpt && *bpmOpt >= 30.0 && *bpmOpt <= 300.0) hostBpm = *bpmOpt;
    }
    recHostBpm.store(hostBpm, std::memory_order_relaxed);
    const bool transportStopped = wasPlaying && !isPlayingNow;
    wasPlaying = isPlayingNow;

    const bool sendToVirtualMpe = rawParam(P::VirtualMpeOut) > 0.5f, recActive = midiRecording.load(std::memory_order_acquire);
    if (recResetRequested.exchange(false, std::memory_order_acquire) || (!wasMidiRecording && recActive)) {
        recSampleCursor = 0;
        recEventCount.store(0, std::memory_order_release);
        recNoteOnCount.store(0, std::memory_order_release);
        recSampleRate.store(std::max(8000.0, lastSampleRate), std::memory_order_relaxed);
    }
    wasMidiRecording = recActive;
#if JUCE_MAC
    std::array<SharedVirtualMpePort::RawMidiMsg, fretmidi::GuitarMidiEngine::MAX_OUT_EVENTS + 64> mpeBatch{};
    int mpeBatchCount = 0;
#endif

    int minBlockOffset = 0;
    auto emitToOutputs = [&](const fretmidi::GuitarMidiEngine::TimestampedMidiEvent& te, int sliceBase) {
        juce::MidiMessage msg;
        const auto recType = static_cast<uint8_t>(te.ev.type);
        uint16_t recD1 = static_cast<uint16_t>(std::clamp(te.ev.note, 0, 127));
        uint8_t recD2 = static_cast<uint8_t>(std::clamp(te.ev.value, 0, 127));
        switch (te.ev.type) {
            case fretmidi::MidiStateMachine::EventType::NoteOn: msg = juce::MidiMessage::noteOn(te.ev.channel, te.ev.note, recD2); break;
            case fretmidi::MidiStateMachine::EventType::NoteOff: msg = juce::MidiMessage::noteOff(te.ev.channel, te.ev.note); recD2 = 0u; break;
            case fretmidi::MidiStateMachine::EventType::PitchBend: msg = juce::MidiMessage::pitchWheel(te.ev.channel, te.ev.note); recD1 = static_cast<uint16_t>(std::clamp(te.ev.note, 0, 16383)); recD2 = 0u; break;
            case fretmidi::MidiStateMachine::EventType::TimbreCC74: msg = juce::MidiMessage::controllerEvent(te.ev.channel, 74, te.ev.value); recD1 = 74u; break;
            case fretmidi::MidiStateMachine::EventType::ChannelPressure: msg = juce::MidiMessage::channelPressureChange(te.ev.channel, te.ev.value); recD1 = 0u; break;
        }
        const int pullSmp = static_cast<int>(std::lround(static_cast<double>(std::max(0.0f, te.ev.pullbackSec)) * std::max(0.0, lastSampleRate)));
        const int adjOffset = std::clamp(sliceBase + te.sampleOffset - pullSmp, minBlockOffset, std::max(0, numSamples - 1));
        minBlockOffset = adjOffset;
        midiMessages.addEvent(msg, adjOffset);
        if (recActive) {
            recWriteInFlight.fetch_add(1u, std::memory_order_acquire);
            const int idx = recEventCount.load(std::memory_order_relaxed);
            if (midiRecording.load(std::memory_order_acquire) && idx < kMaxRecordedEvents) {
                recEvents[static_cast<size_t>(idx)] = {recSampleCursor + static_cast<uint64_t>(adjOffset), recType, static_cast<uint8_t>(std::clamp(te.ev.channel, 1, 16)), recD1, recD2};
                recEventCount.store(idx + 1, std::memory_order_release);
                if (recType == 0u && recD2 > 0u) recNoteOnCount.fetch_add(1, std::memory_order_relaxed);
            }
            recWriteInFlight.fetch_sub(1u, std::memory_order_release);
        }
#if JUCE_MAC
        if (sendToVirtualMpe && mpeBatchCount < static_cast<int>(mpeBatch.size())) {
            if (const int sz = msg.getRawDataSize(); sz > 0 && sz <= 4) {
                auto& dst = mpeBatch[static_cast<size_t>(mpeBatchCount++)];
                std::memcpy(dst.data, msg.getRawData(), static_cast<size_t>(sz));
                dst.len = static_cast<ByteCount>(sz);
            }
        }
#endif
    };

    const bool curTuner = tunerMode.load(std::memory_order_acquire), curLearn = learnWizard.isActive();
    const bool tunerRise = !wasTunerMode && curTuner, tunerFall = wasTunerMode && !curTuner;
    const bool learnRise = !wasLearnMode && curLearn, learnFall = wasLearnMode && !curLearn;
    wasTunerMode = curTuner; wasLearnMode = curLearn;

    if (panicRequested.exchange(false, std::memory_order_acquire) || transportStopped || tunerRise || learnRise) {
        midiSustainPedalDown = false; previewSynth.allNotesOff();
        const int nRawOff = engine.panicAllNotesOff(eventScratch.data(), static_cast<int>(eventScratch.size()));
        const int nHarmOff = harmonizer.panic(harmEventScratch.data(), static_cast<int>(harmEventScratch.size()), 0);
        for (int i = 0; i < nRawOff; ++i) emitToOutputs(eventScratch[static_cast<size_t>(i)], 0);
        for (int i = 0; i < nHarmOff; ++i) emitToOutputs(harmEventScratch[static_cast<size_t>(i)], 0);
        if (tunerRise) engine.resetTunerState();
    }
    if (tunerFall || learnFall) { engine.resetMidiStateMachine(); harmonizer.reset(); lastTuner.detected = false; }

    fretmidi::EngineExecMode execMode = fretmidi::ExecTrackGuitar{};
    if (curLearn) execMode = fretmidi::ExecLearnPickup{};
    else if (curTuner) execMode = fretmidi::ExecTuner{};
    else if (isVocalMode()) execMode = fretmidi::ExecTrackVocal{};

    const bool trackingActive = !curLearn && !curTuner, speakerSafe = isSpeakerSafeActive(), synthOn = trackingActive && previewSynth.isEnabled();
    const double sr = std::max(1.0, getSampleRate());
    const float targetInputGain = juce::Decibels::decibelsToGain(rawParam(P::InputGainDb));
    const float gainAlpha = 1.0f - std::exp(-1.0f / static_cast<float>(0.012 * sr)), chAttAlpha = 1.0f - std::exp(-1.0f / static_cast<float>(0.003 * sr));
    const float chRelAlpha = 1.0f - std::exp(-1.0f / static_cast<float>(2.500 * sr)), chXfadeAlpha = 1.0f - std::exp(-1.0f / static_cast<float>(0.020 * sr));
    const int inChMode = std::clamp(static_cast<int>(rawParam(P::InputChannelMode)), 0, 3);
    const float paramDryLvl = rawParam(P::DryLevel);
    const float drySel[2] = {static_cast<float>(rawParam(P::DryThru) > 0.5f) * (1.0f - 0.55f * static_cast<float>(synthOn)), paramDryLvl};
    const float targetDryGain = static_cast<float>(!speakerSafe && trackingActive) * drySel[static_cast<size_t>(paramDryLvl > 0.005f)];
    const int maxSlice = std::max(1, static_cast<int>(std::min(monoInput.size(), rawMonoInput.size())));
    const int decim = 1 + (lastSampleRate >= 36000.0) + 2 * (lastSampleRate >= 80000.0);
    float sumSq = 0.0f, blockPeak = 0.0f;

    for (int sliceBase = 0; sliceBase < numSamples; sliceBase += maxSlice) {
        const int nProc = std::min(maxSlice, numSamples - sliceBase);
        if (numInCh >= 2) {
            const float *L = buffer.getReadPointer(0) + sliceBase, *R = buffer.getReadPointer(1) + sliceBase;
            static constexpr float kFixedW[4][2] = {{0.5f, 0.5f}, {0.5f, 0.5f}, {1.0f, 0.0f}, {0.0f, 1.0f}};
            for (int i = 0; i < nProc; ++i) {
                const float l = L[i], r = R[i], al = std::abs(l), ar = std::abs(r);
                inCh0Env += (chRelAlpha + (chAttAlpha - chRelAlpha) * static_cast<float>(al > inCh0Env)) * (al - inCh0Env);
                inCh1Env += (chRelAlpha + (chAttAlpha - chRelAlpha) * static_cast<float>(ar > inCh1Env)) * (ar - inCh1Env);
                float tgtL = kFixedW[inChMode][0], tgtR = kFixedW[inChMode][1];
                if (inChMode == 0 && std::max(inCh0Env, inCh1Env) > 1e-4f) {
                    if (inCh1Env < 0.12f * inCh0Env) { tgtL = 1.0f; tgtR = 0.0f; }
                    else if (inCh0Env < 0.12f * inCh1Env) { tgtL = 0.0f; tgtR = 1.0f; }
                }
                inChWeightL += chXfadeAlpha * (tgtL - inChWeightL);
                inChWeightR += chXfadeAlpha * (tgtR - inChWeightR);
                rawMonoInput[static_cast<size_t>(i)] = inChWeightL * l + inChWeightR * r;
            }
        } else if (numInCh == 1) std::memcpy(rawMonoInput.data(), buffer.getReadPointer(0) + sliceBase, static_cast<size_t>(nProc) * sizeof(float));
        else std::fill_n(rawMonoInput.begin(), nProc, 0.0f);

        calibrator.processBlock(rawMonoInput.data(), nProc, sr, engine.getLastBrightness());
        if (speakerSafe && trackingActive) bleedCanceller.processMicBlock(rawMonoInput.data(), nProc);

        for (int i = 0; i < nProc; ++i) {
            smoothedInputGain += gainAlpha * (targetInputGain - smoothedInputGain);
            const float s = rawMonoInput[static_cast<size_t>(i)] * smoothedInputGain;
            monoInput[static_cast<size_t>(i)] = s;
            sumSq += s * s; blockPeak = std::max(blockPeak, std::abs(s));
        }
        engine.setDynamicBleedGateFloorRms(static_cast<float>(speakerSafe && trackingActive) * bleedCanceller.getBleedGateFloorRms() * std::max(0.125f, smoothedInputGain));

        int nSliceEvents = 0;
        std::visit([&](const auto& mode) {
            using M = std::decay_t<decltype(mode)>;
            if constexpr (std::is_same_v<M, fretmidi::ExecLearnPickup>) engine.processBlockLearnGuitar(monoInput.data(), nProc, learnWizard);
            else if constexpr (std::is_same_v<M, fretmidi::ExecTuner>) engine.processBlockTunerOnly(monoInput.data(), nProc, lastTuner);
            else {
                const int nRaw = engine.processBlock(monoInput.data(), nProc, eventScratch.data(), static_cast<int>(eventScratch.size()));
                nSliceEvents = harmonizer.processEvents(eventScratch.data(), nRaw, harmEventScratch.data(), static_cast<int>(harmEventScratch.size()));
                for (int i = 0; i < nSliceEvents; ++i) emitToOutputs(harmEventScratch[static_cast<size_t>(i)], sliceBase);
            }
        }, execMode);

        float* outs[2] = {nullptr, nullptr};
        for (int ch = 0; ch < numOutCh; ++ch) {
            buffer.clear(ch, sliceBase, nProc);
            if (ch < 2) outs[ch] = buffer.getWritePointer(ch) + sliceBase;
        }
        float *outL = outs[0], *outR = outs[1];
        if (!outL) { smoothedDryGain = 0.0f; continue; }
        float *rSafe[2] = {outL, outR}, *rBase = rSafe[static_cast<size_t>(outR != nullptr)];

        if (targetDryGain > 1e-4f || smoothedDryGain > 1e-4f) {
            float dg = smoothedDryGain;
            for (int i = 0; i < nProc; ++i) { dg += gainAlpha * (targetDryGain - dg); outL[i] = rBase[i] = rawMonoInput[static_cast<size_t>(i)] * dg; }
            smoothedDryGain = dg * static_cast<float>(!(dg < 1e-6f && targetDryGain == 0.0f));
        } else smoothedDryGain = 0.0f;

        if (synthOn) {
            auto renderSpan = [&](int from, int len) {
                float* rArg[2] = {nullptr, rBase + from};
                previewSynth.renderAndAdd(outL + from, rArg[static_cast<size_t>(outR != nullptr)], len);
            };
            int curSamp = 0;
            for (int i = 0; i < nSliceEvents; ++i) {
                const int evSamp = std::clamp(harmEventScratch[static_cast<size_t>(i)].sampleOffset, curSamp, nProc);
                if (evSamp > curSamp) { renderSpan(curSamp, evSamp - curSamp); curSamp = evSamp; }
                previewSynth.handleMidiEvent(harmEventScratch[static_cast<size_t>(i)].ev);
            }
            if (curSamp < nProc) renderSpan(curSamp, nProc - curSamp);
        }

        const bool activeAudio = synthOn || targetDryGain > 1e-4f || smoothedDryGain > 1e-4f;
        int wOut = synthScopeWrite.load(std::memory_order_relaxed);
        for (int i = 0; i < nProc; ++i) {
            if (activeAudio) { outL[i] = fretmidi::softLimitMaster(outL[i]); if (outR) outR[i] = fretmidi::softLimitMaster(outR[i]); }
            if (++synthScopeDecimCounter >= decim) {
                synthScopeDecimCounter = 0;
                synthScopeRing[static_cast<size_t>(wOut)].store(static_cast<float>(trackingActive) * 0.5f * (outL[i] + rBase[i]), std::memory_order_relaxed);
                wOut = (wOut + 1) & (kScopeSize - 1);
            }
        }
        synthScopeWrite.store(wOut, std::memory_order_release);
        if (speakerSafe && trackingActive) bleedCanceller.pushSynthReference(outL, outR, nProc);
    }

    smoothedRms = smoothedRms * 0.7f + std::sqrt(sumSq / static_cast<float>(std::max(1, numSamples))) * 0.3f;
    if (blockPeak > uiInputPeak.load(std::memory_order_relaxed)) uiInputPeak.store(blockPeak, std::memory_order_relaxed);
#if JUCE_MAC
    if (sendToVirtualMpe && mpeBatchCount > 0) getSharedMpePort().sendBatchAudioThreadSafe(mpeBatch.data(), mpeBatchCount);
#endif
    if (recActive) recSampleCursor += static_cast<uint64_t>(std::max(0, numSamples));
    const double elapsedUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tStart).count();
    smoothedCpu = smoothedCpu * 0.9f + static_cast<float>(100.0 * elapsedUs / std::max(1.0, (static_cast<double>(numSamples) / sr) * 1e6)) * 0.1f;

    UiTelemetry tel{};
    tel.harmNotes.fill(-1);
    for (auto& v : tel.voices) v.stringIndex = -1;
    if (trackingActive) {
        tel.voices = engine.getActiveVoices();
        tel.harmCount = harmonizer.getActiveHarmonyNotes(tel.harmNotes.data(), fretmidi::MidiHarmonizer::MAX_REPORTED_NOTES);
        tel.bassOct = engine.getBassOctaveSnapshot();
    }
    tel.tuner = lastTuner; tel.bleedErleDb = bleedCanceller.getLastEchoReductionDb(); tel.bleedDelayLocked = bleedCanceller.isDelayLocked();
    tel.synthActiveVoices = previewSynth.getActiveVoiceCount(); tel.inputRms = smoothedRms; tel.cpuPercent = smoothedCpu;
    tel.brightness = engine.getLastBrightness(); tel.sustainActive = lastPushedCfg.sustainHold; tel.activeInputChannels = numInCh;
    uiSnap.publish(tel);
}

void FretMIDIProcessor::copySynthScope(float* dst, int numSamples) const {
    if (!dst || numSamples <= 0) return;
    const int n = std::min(numSamples, kScopeSize), start = (synthScopeWrite.load(std::memory_order_acquire) - n + kScopeSize) & (kScopeSize - 1);
    for (int i = 0; i < n; ++i) dst[i] = synthScopeRing[static_cast<size_t>((start + i) & (kScopeSize - 1))].load(std::memory_order_relaxed);
}

juce::AudioProcessorEditor* FretMIDIProcessor::createEditor() { return new FretMIDIEditor(*this); }

void FretMIDIProcessor::getStateInformation(juce::MemoryBlock& destData) {
    std::unique_ptr<juce::XmlElement> xml(apvts.copyState().createXml());
    if (!xml) return;
    xml->setAttribute("currentPresetIndex", currentPresetIndex.load(std::memory_order_relaxed));
    if (activeGuitarProfile.calibrated) writeProfileXml(*xml->createNewChildElement("GuitarProfile"), activeGuitarProfile);
    copyXmlToBinary(*xml, destData);
}

void FretMIDIProcessor::setStateInformation(const void* data, int sizeInBytes) {
    std::unique_ptr<juce::XmlElement> xml(getXmlFromBinary(data, sizeInBytes));
    if (!xml || !xml->hasTagName(apvts.state.getType())) return;
    currentPresetIndex.store(std::clamp(xml->getIntAttribute("currentPresetIndex", 0), 0, 7), std::memory_order_relaxed);
    xml->removeAttribute("currentPresetIndex");
    fretmidi::GuitarProfile p; p.resetToGeneric();
    if (auto* gp = xml->getChildByName("GuitarProfile")) { readProfileXml(*gp, p); xml->removeChildElement(gp, true); }
    activeGuitarProfile = p; engine.setGuitarProfile(p);
    uiGuitarProfileCalibrated.store(p.calibrated, std::memory_order_release);
    apvts.replaceState(juce::ValueTree::fromXml(*xml));
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new FretMIDIProcessor(); }

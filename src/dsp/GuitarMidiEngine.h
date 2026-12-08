#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#if !defined(__EMSCRIPTEN__)
#include <chrono>
#include <thread>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
#endif

#include "CausalAutoLeveler.h"
#include "CausalFrontend.h"
#include "FeltTypes.h"
#include "MidiStateMachine.h"
#include "Resampler.h"
#include "StreamingNet.h"

namespace fretmidi {

class GuitarMidiEngine {
public:
    static constexpr int MAX_OUT_EVENTS = 512, MAX_AUX_BRAINS = 2;

    GuitarMidiEngine() = default;
    GuitarMidiEngine(const GuitarMidiEngine&) = delete;
    GuitarMidiEngine& operator=(const GuitarMidiEngine&) = delete;
    ~GuitarMidiEngine() { stopLiveWorker(); stopAuxWorker(); }

    struct TimestampedMidiEvent { int sampleOffset{0}; MidiStateMachine::MidiEvent ev; };
    struct TunerReading { bool detected{false}; int midiNote{40}; float cents{0.0f}, freqHz{82.4069f}, confidence{0.0f}; };

    bool loadWeights(const uint8_t* data, size_t sizeBytes) { stopLiveWorker(); return net.loadFromMemory(data, sizeBytes); }

    bool loadAuxBrain(int slot, const uint8_t* data, size_t sizeBytes, float weight) {
        if (static_cast<unsigned>(slot) >= MAX_AUX_BRAINS || !data || sizeBytes == 0) return false;
        stopLiveWorker(); stopAuxWorker();
        const size_t su = static_cast<size_t>(slot);
        auxLoaded[su] = auxNets[su].loadFromMemory(data, sizeBytes);
        auxWeights[su] = static_cast<float>(auxLoaded[su]) * std::max(0.0f, weight);
        refreshEnsembleState();
        return auxLoaded[su];
    }

    void setAsyncLiveMode(bool enable) {
        asyncLiveRequested = enable;
#if !defined(__EMSCRIPTEN__)
        if (!enable) stopLiveWorker();
        else if (net.isLoaded() && !liveWorker.joinable()) startLiveWorkerIfNeeded();
#endif
    }

    void setEnsembleWeights(float wPrimary, float wAux0, float wAux1 = 0.0f) {
        const bool wasLive = isLiveWorkerActive();
        stopLiveWorker(); stopAuxWorker();
        const float w0 = std::max(0.0f, wPrimary), w1 = static_cast<float>(auxLoaded[0]) * std::max(0.0f, wAux0), w2 = static_cast<float>(auxLoaded[1]) * std::max(0.0f, wAux1);
        const float sum = w0 + w1 + w2;
        if (sum > 1e-6f) { primaryWeight = w0 / sum; auxWeights[0] = w1 / sum; auxWeights[1] = w2 / sum; }
        hasAuxBrains = (auxLoaded[0] && auxWeights[0] > 0.0f) || (auxLoaded[1] && auxWeights[1] > 0.0f);
        if (hasAuxBrains) startAuxWorkerIfNeeded();
#if !defined(__EMSCRIPTEN__)
        if (wasLive && asyncLiveRequested && net.isLoaded()) startLiveWorkerIfNeeded();
#endif
    }

    void setParallelEnsemble(bool enable) {
        useParallelAux = enable;
        if (!hasAuxBrains) return;
        if (enable) startAuxWorkerIfNeeded(); else stopAuxWorker();
    }

    bool isReady() const { return net.isLoaded(); }
    int getArchVersion() const { return net.getArchVersion(); }

    void prepare(double hostSampleRate, int maxBlockSize) {
        stopLiveWorker();
        const double srTbl[2] = {44100.0, hostSampleRate};
        hostSR = srTbl[static_cast<size_t>(hostSampleRate > 1000.0)];
        resampler.prepare(hostSR);
        resampleScratch.resize(static_cast<size_t>(std::max(maxBlockSize + 64, resampler.maxOutputSamples(maxBlockSize) + 64)), 0.0f);
        reset();
#if !defined(__EMSCRIPTEN__)
        if (asyncLiveRequested && net.isLoaded()) startLiveWorkerIfNeeded();
#endif
    }

    void reset() {
        const bool wasLive = isLiveWorkerActive();
        stopLiveWorker();
        resampler.reset(); autoLeveler.reset(); frontend.reset(); net.reset();
        for (size_t k = 0; k < MAX_AUX_BRAINS; ++k) if (auxLoaded[k]) auxNets[k].reset();
        midiSM.reset(); resetTunerState(); resetVocalState();
        studioCount = studioWritePos = fifoCount = 0; lastRms = 0.0f; lastBrightness = 0.5f;
        dynamicBleedFloorRms.store(0.0f, std::memory_order_relaxed);
        midiSM.setDynamicGateFloor(0.0f, 0.0f);
        resetAsyncBuffers();
#if !defined(__EMSCRIPTEN__)
        if (wasLive && asyncLiveRequested && net.isLoaded()) startLiveWorkerIfNeeded();
#endif
    }

    void resetTunerState() { clearTunerLock(); asyncTunerResetGen.fetch_add(1, std::memory_order_release); }

    void resetVocalState() {
        yinHpfRing.fill(0.0f);
        yinWritePos = yinSamplesSeen = vocalPitchHistCount = vocalPitchHistPos = 0;
        yinHasPrev = vocalSyllableArmed = vocalPyinInitialized = false;
        yinPrevMidi = vocalCandidateStartMidi = vocalLastVoicedMidi = 60.0f;
        vocalHpfZ1 = vocalHpfZ2 = vocalRmsFast = vocalRmsPeak = vocalRmsValley = 0.0f;
        vocalPitchHist.fill(60.0f);
        vocalLockedSemi = vocalCandidateSemi = -1;
        vocalCandidateStreak = vocalNoteAgeHops = vocalUnvoicedStreak = 0;
        vocalPyinLogPost.fill(-3.8f); vocalPyinLogPost[CausalFrontend::N_SEMITONES] = 0.0f;
    }

    void setDynamicBleedGateFloorRms(float floorRms) noexcept { dynamicBleedFloorRms.store(std::max(0.0f, floorRms), std::memory_order_relaxed); }

    void resetMidiStateMachine() {
        if (isLiveWorkerActive()) {
            asyncEpoch.fetch_add(1, std::memory_order_acq_rel);
            asyncEvReadIdx.store(asyncEvWriteIdx.load(std::memory_order_acquire), std::memory_order_release);
            wakeLiveWorkerFromAudio();
            return;
        }
        midiSM.reset(); studioCount = studioWritePos = 0; resetAsyncBuffers();
    }

    void setConfig(const MidiStateMachine::Config& cfg) {
        if (isLiveWorkerActive()) {
            if (cfg == publishedCfg) return;
            publishedCfg = cfg; cfgSeq.publish(cfg); return;
        }
        applyConfigDirect(cfg);
        publishedCfg = cfg; cfgSeq.publish(cfg);
    }

    const MidiStateMachine::Config& getConfig() const { return publishedCfg; }

    void setGuitarProfile(const GuitarProfile& prof) {
        publishedProf = prof; profSeq.publish(prof);
        if (!isLiveWorkerActive()) midiSM.setGuitarProfile(prof);
    }
    const GuitarProfile& getGuitarProfile() const { return publishedProf; }

    int flushStudioTail(int sampleOffset, TimestampedMidiEvent* outEvents, int maxEvents) {
        if (!midiSM.getConfig().studioMode || studioCount <= 0) return 0;
        int totalOut = 0;
        const int toFlush = std::min(studioCount, 2);
        for (int k = 0; k < toFlush; ++k) {
            const auto& f0 = studioRing[static_cast<size_t>((studioWritePos - studioCount + k + 3) % 3)];
            const float* rpNexts[2] = {nullptr, studioRing[static_cast<size_t>((studioWritePos - studioCount + k + 4) % 3)].reattp.data()};
            std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> hopEvs{};
            const int nEv = midiSM.processFrame(f0.fp.data(), f0.op.data(), f0.cp.data(), f0.rms, hopEvs.data(), static_cast<int>(hopEvs.size()),
                                                f0.offp.data(), f0.brightness, f0.strp.data(), f0.velp.data(), f0.artp.data(),
                                                f0.timbre53x4.data(), f0.reattp.data(), f0.agep.data(), rpNexts[static_cast<size_t>(k + 1 < toFlush)]);
            for (int e = 0; e < nEv && totalOut < maxEvents; ++e) outEvents[totalOut++] = {sampleOffset, hopEvs[static_cast<size_t>(e)]};
        }
        studioCount = studioWritePos = 0;
        return totalOut;
    }

    int panicAllNotesOff(TimestampedMidiEvent* outEvents, int maxEvents) {
#if !defined(__EMSCRIPTEN__)
        if (isLiveWorkerActive()) {
            const auto snap = telemSeq.read();
            int written = 0;
            for (const auto& v : snap.voices) {
                if (!v.active || written >= maxEvents) continue;
                const int noteTbl[2] = {v.midiNote, v.emittedMidiNote};
                outEvents[written++] = {0, {MidiStateMachine::EventType::NoteOff, v.channel, noteTbl[static_cast<size_t>(v.emittedMidiNote > 0)], 0, v.stringIndex}};
                if (written < maxEvents && std::abs(v.bendSemitones) > 0.01f)
                    outEvents[written++] = {0, {MidiStateMachine::EventType::PitchBend, v.channel, 8192, 0, -1}};
            }
            if (snap.bassSnap.active && written < maxEvents)
                outEvents[written++] = {0, {MidiStateMachine::EventType::NoteOff, snap.bassSnap.channel, snap.bassSnap.emittedMidiNote, 0, -1}};
            asyncEpoch.fetch_add(1, std::memory_order_acq_rel);
            asyncEvReadIdx.store(asyncEvWriteIdx.load(std::memory_order_acquire), std::memory_order_release);
            asyncWakeGen.fetch_add(1, std::memory_order_release); asyncWakeGen.notify_one();
            return written;
        }
#endif
        asyncEvReadIdx.store(0, std::memory_order_relaxed); asyncEvWriteIdx.store(0, std::memory_order_relaxed);
        studioCount = studioWritePos = 0;
        std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> tmp{};
        const int n = midiSM.allNotesOff(tmp.data(), static_cast<int>(tmp.size())), written = std::min(n, maxEvents);
        for (int i = 0; i < written; ++i) outEvents[i] = {0, tmp[static_cast<size_t>(i)]};
        publishTelemetry();
        return written;
    }

    int processBlock(const float* monoIn, int numSamples, TimestampedMidiEvent* outEvents, int maxEvents) {
        return feedAudioHops(monoIn, numSamples, HopExec::Track, outEvents, maxEvents, nullptr);
    }
    void processBlockLearnGuitar(const float* monoIn, int numSamples, GuitarFingerprintWizard& wizard) {
        feedAudioHops(monoIn, numSamples, HopExec::Learn, nullptr, 0, &wizard);
    }
    void processBlockTunerOnly(const float* monoIn, int numSamples, TunerReading& outReading) {
        feedAudioHops(monoIn, numSamples, HopExec::Tuner, nullptr, 0, nullptr);
        if (isLiveWorkerActive()) outReading = telemSeq.read().tuner; else outReading = currentTunerReading();
    }

    int processSingleHop(const float* hop128, MidiStateMachine::MidiEvent* hopEvsOut, int maxHopEvs) {
        if (!net.isLoaded() || !hop128) return 0;
        const auto& curCfg = midiSM.getConfig();
        const float dynFloor = dynamicBleedFloorRms.load(std::memory_order_relaxed);
        midiSM.setDynamicGateFloor(dynFloor, dynFloor * 0.90f);

        float rawHopRms = 0.0f, leveledRms = 0.0f;
        autoLeveler.setSustaining(midiSM.hasActiveUnlatchedVoices());
        if (curCfg.vocalMode) {
            autoLeveler.processHop128(hop128, leveledHop.data(), rawHopRms);
            leveledRms = computeHopRms(leveledHop.data());
            pushYinHop128(leveledHop.data()); lastRms = rawHopRms;
            auto effCfg = curCfg;
            effCfg.noiseGateRms = std::max(curCfg.noiseGateRms, dynFloor); effCfg.releaseGateRms = std::max(curCfg.releaseGateRms, dynFloor * 0.90f);
            applyDedicatedVocalTracker(rawHopRms, effCfg);
        } else {
            extractGuitarFrontend(hop128, rawHopRms, leveledRms, true);
            runNeuralHop();
        }

        const float* harmPtrs[2] = {rawPitchHarm53.data(), nullptr};
        std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> hopEvs{};
        int nEv = 0;
        if (!curCfg.studioMode) {
            nEv = midiSM.processFrame(frameProb.data(), onsetProb.data(), fineProb.data(), rawHopRms, hopEvs.data(), static_cast<int>(hopEvs.size()),
                                      offsetProb.data(), lastBrightness, stringProb.data(), velProb.data(), articProb.data(),
                                      rawTimbre53x4.data(), reattackProb.data(), ageProb.data(), nullptr, leveledRms, harmPtrs[static_cast<size_t>(curCfg.vocalMode)]);
        } else {
            studioRing[static_cast<size_t>(studioWritePos)] = {
                frameProb, onsetProb, fineProb, offsetProb, stringProb, velProb, articProb, reattackProb, ageProb, rawTimbre53x4, rawPitchHarm53, rawHopRms, leveledRms, lastBrightness};
            studioWritePos = (studioWritePos + 1) % 3;
            studioCount = std::min(3, studioCount + 1);

            if (studioCount == 3) {
                const StudioHopFrame* frs[3] = {&studioRing[static_cast<size_t>(studioWritePos)], &studioRing[static_cast<size_t>((studioWritePos + 1) % 3)], &studioRing[static_cast<size_t>((studioWritePos + 2) % 3)]};
                const auto &f0 = *frs[0], &f1 = *frs[1], &f2 = *frs[2];
                const float vetoFp = curCfg.studioConfirmVetoFp, frOn = curCfg.frameOnThresh;

                std::array<float, CausalFrontend::N_SEMITONES> fpEff{}, opEff{}, harmEff{};
                std::array<float, CausalFrontend::N_SEMITONES * 6> strEff{};
                for (size_t su = 0; su < CausalFrontend::N_SEMITONES; ++su) {
                    const float fpAhead = std::max(f1.fp[su], f2.fp[su]);
                    const bool blipCur = (fpAhead < vetoFp && f0.op[su] <= 0.85f);
                    const float keepNext = static_cast<float>(!(f0.fp[su] < vetoFp && f2.fp[su] < vetoFp && f1.op[su] <= 0.85f));
                    const float f1Safe = keepNext * f1.fp[su], o1Safe = keepNext * f1.op[su], fpAheadSafe = std::max(f0.fp[su], keepNext * fpAhead);
                    const float fpNorm = selF(fpAheadSafe >= frOn, fpAheadSafe, std::max({f0.fp[su], 0.94f * f1Safe, 0.86f * f2.fp[su]}));
                    fpEff[su] = selF(blipCur, f0.fp[su] * 0.45f, fpNorm);
                    opEff[su] = selF(blipCur, f0.op[su] * 0.40f, std::max(f0.op[su], 0.88f * o1Safe));
                    const size_t bIdx = (f2.fp[su] >= f1.fp[su] && f2.fp[su] >= f0.fp[su]) * 2u + (!(f2.fp[su] >= f1.fp[su] && f2.fp[su] >= f0.fp[su]) && f1.fp[su] >= f0.fp[su]) * 1u;
                    std::memcpy(&strEff[su * 6u], &frs[bIdx]->strp[su * 6u], 6 * sizeof(float));
                    harmEff[su] = std::max({f0.pitchHarm53[su], f1.pitchHarm53[su], 0.90f * f2.pitchHarm53[su]});
                }
                const float* stHarms[2] = {harmEff.data(), nullptr};
                nEv = midiSM.processFrame(fpEff.data(), opEff.data(), f0.cp.data(), std::max(f0.rms, 0.85f * f1.rms), hopEvs.data(), static_cast<int>(hopEvs.size()),
                                          f0.offp.data(), f0.brightness, strEff.data(), f0.velp.data(), f0.artp.data(), f1.timbre53x4.data(),
                                          f0.reattp.data(), f0.agep.data(), f1.reattp.data(), std::max(f0.leveledRms, 0.85f * f1.leveledRms), stHarms[static_cast<size_t>(curCfg.vocalMode)]);
            }
        }
        publishTelemetry();
        const int written = std::min(nEv, maxHopEvs);
        std::copy_n(hopEvs.data(), written, hopEvsOut);
        return written;
    }

    std::array<MidiStateMachine::ActiveVoiceSnapshot, MidiStateMachine::MAX_VOICES> getActiveVoices() const { return telemSeq.read().voices; }
    MidiStateMachine::BassOctaveSnapshot getBassOctaveSnapshot() const { return telemSeq.read().bassSnap; }
    float getLastHopRms() const { return telemSeq.read().rms; }
    float getLastBrightness() const { return telemSeq.read().brightness; }
    float getAutoLevelGain() const { return telemSeq.read().autoGain; }

private:
    enum class HopExec : uint8_t { Track = 0, Tuner = 1, Learn = 2 };
    static inline float selF(bool c, float t, float f) noexcept { return f + static_cast<float>(c) * (t - f); }
    static int argmax53(const std::array<float, CausalFrontend::N_SEMITONES>& a) noexcept { return static_cast<int>(std::max_element(a.begin(), a.end()) - a.begin()); }

    static float computeHopRms(const float* hop128) noexcept {
        double s2 = 0.0;
        for (int i = 0; i < CausalFrontend::HOP; ++i) s2 += static_cast<double>(hop128[i]) * hop128[i];
        return static_cast<float>(std::sqrt(s2 / static_cast<double>(CausalFrontend::HOP) + 1e-12));
    }

    void clearTunerLock() noexcept { tunerHasLock = false; tunerSmoothedMidi = 40.0f; tunerHoldFrames = 0; tunerLastConf = 0.0f; }

    void applyConfigDirect(const MidiStateMachine::Config& c) {
        const bool prevStudio = midiSM.getConfig().studioMode;
        midiSM.setConfig(c); syncNetOpenStrings(c.tuningOpenMidi);
        if (prevStudio != c.studioMode) studioCount = studioWritePos = 0;
    }

    template <typename Fn>
    void drainToHops(int n22k, Fn&& onHop) {
        int idx = 0;
        while (idx < n22k) {
            const int take = std::min(CausalFrontend::HOP - fifoCount, n22k - idx);
            std::memcpy(hopFifo.data() + fifoCount, resampleScratch.data() + idx, static_cast<size_t>(take) * sizeof(float));
            fifoCount += take; idx += take;
            if (fifoCount == CausalFrontend::HOP) { fifoCount = 0; onHop(idx); }
        }
    }

    int feedAudioHops(const float* monoIn, int numSamples, HopExec mode, TimestampedMidiEvent* outEvents, int maxEvents, GuitarFingerprintWizard* learnWiz) {
        if (!net.isLoaded() || numSamples <= 0 || static_cast<int>(resampleScratch.size()) < resampler.maxOutputSamples(numSamples)) return 0;
        const int n22k = resampler.process(monoIn, numSamples, resampleScratch.data(), static_cast<int>(resampleScratch.size()));

#if !defined(__EMSCRIPTEN__)
        if (isLiveWorkerActive()) {
            const uint32_t curEp = asyncEpoch.load(std::memory_order_acquire);
            if (mode == HopExec::Track) ++asyncBlockSeq;
            const uint64_t curBlk = asyncBlockSeq;
            drainToHops(n22k, [&](int idx) {
                const int estOff = static_cast<int>(mode == HopExec::Track && n22k > 0) *
                                   std::clamp(static_cast<int>(std::lround(static_cast<double>(idx) * numSamples / std::max(1, n22k))) - 1, 0, numSamples - 1);
                const uint32_t w = asyncHopWriteIdx.load(std::memory_order_relaxed);
                if (w - asyncHopReadIdx.load(std::memory_order_acquire) < kAsyncHopCap) {
                    auto& slot = asyncHopRing[w & (kAsyncHopCap - 1)];
                    std::memcpy(slot.samples.data(), hopFifo.data(), CausalFrontend::HOP * sizeof(float));
                    slot.sampleOffset = estOff; slot.blockSeq = curBlk; slot.epoch = curEp; slot.mode = mode; slot.learnWiz = learnWiz;
                    asyncHopWriteIdx.store(w + 1, std::memory_order_seq_cst);
                    wakeLiveWorkerFromAudio();
                }
            });
            if (mode != HopExec::Track || !outEvents || maxEvents <= 0) return 0;
            int totalOut = 0;
            uint32_t rEv = asyncEvReadIdx.load(std::memory_order_relaxed);
            const uint32_t wEv = asyncEvWriteIdx.load(std::memory_order_acquire);
            while (rEv != wEv && totalOut < maxEvents) {
                const auto& evSlot = asyncEvRing[rEv++ & (kAsyncEvCap - 1)];
                if (evSlot.epoch == curEp)
                    outEvents[totalOut++] = {static_cast<int>(evSlot.blockSeq == curBlk) * std::clamp(evSlot.sampleOffset, 0, std::max(0, numSamples - 1)), evSlot.ev};
            }
            asyncEvReadIdx.store(rEv, std::memory_order_release);
            return totalOut;
        }
#endif
        int totalOut = 0;
        drainToHops(n22k, [&](int idx) {
            switch (mode) {
                case HopExec::Track: {
                    const int off = static_cast<int>(n22k > 0) * std::clamp(static_cast<int>(std::lround(static_cast<double>(idx) * numSamples / std::max(1, n22k))), 0, numSamples - 1);
                    std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> hopEvs{};
                    const int nEv = processSingleHop(hopFifo.data(), hopEvs.data(), static_cast<int>(hopEvs.size()));
                    for (int e = 0; e < nEv && totalOut < maxEvents; ++e) outEvents[totalOut++] = {off, hopEvs[static_cast<size_t>(e)]};
                    break;
                }
                case HopExec::Tuner: processSingleTunerHop(hopFifo.data()); break;
                case HopExec::Learn: if (learnWiz) processSingleLearnHop(hopFifo.data(), *learnWiz); break;
            }
        });
        return totalOut;
    }

    void extractGuitarFrontend(const float* hop128, float& rawHopRms, float& leveledRms, bool wantPitchHarm) {
        autoLeveler.processHop128(hop128, leveledHop.data(), rawHopRms);
        frontend.pushHopAndExtract(leveledHop.data(), featBuf.data(), leveledRms, net.getInputChannels());
        if (wantPitchHarm) frontend.computeUnleveledPitchHarm53(autoLeveler.getCurrentGain(), rawPitchHarm53.data());
        lastRms = rawHopRms; lastBrightness = frontend.getLastBrightness();
        constexpr float kInv3 = 1.0f / 3.0f;
        for (int idx = 0; idx < CausalFrontend::N_SEMITONES * 4; ++idx) {
            const int s = idx >> 2, c = idx & 3;
            const float* src = featBuf.data() + static_cast<size_t>((56 + c) * CausalFrontend::N_BINS + 3 * s);
            rawTimbre53x4[static_cast<size_t>(idx)] = (src[0] + src[1] + src[2]) * kInv3;
        }
    }

    void pushYinHop128(const float* hop128) {
        static constexpr float b0 = 0.983984f, b1 = -1.967968f, b2 = 0.983984f, a1 = -1.967711f, a2 = 0.968225f;
        for (int i = 0; i < CausalFrontend::HOP; ++i) {
            const float x = hop128[i], y = b0 * x + vocalHpfZ1;
            vocalHpfZ1 = b1 * x - a1 * y + vocalHpfZ2; vocalHpfZ2 = b2 * x - a2 * y;
            yinHpfRing[static_cast<size_t>(yinWritePos)] = y; yinWritePos = (yinWritePos + 1) & kYinRingMask;
        }
        yinSamplesSeen = std::min(kYinRingSize, yinSamplesSeen + CausalFrontend::HOP);
    }

    TunerReading currentTunerReading() const {
        const int note = std::clamp(static_cast<int>(std::lround(tunerSmoothedMidi)), 24, 108);
        return {tunerHasLock, note, std::clamp((tunerSmoothedMidi - static_cast<float>(note)) * 100.0f, -50.0f, 50.0f), 440.0f * std::pow(2.0f, (tunerSmoothedMidi - 69.0f) / 12.0f), tunerLastConf};
    }

    void updateTunerLock(bool valid, float exactMidi, float conf) {
        if (valid) {
            tunerSmoothedMidi += selF(tunerHasLock && std::abs(exactMidi - tunerSmoothedMidi) < 0.75f, 0.25f, 1.0f) * (exactMidi - tunerSmoothedMidi);
            tunerHasLock = true; tunerHoldFrames = 14; tunerLastConf = conf;
        } else if (tunerHoldFrames > 0) --tunerHoldFrames;
        else { tunerHasLock = false; tunerLastConf = 0.0f; }
    }

    void processSingleLearnHop(const float* hop128, GuitarFingerprintWizard& wizard) {
        float rawHopRms = 0.0f, leveledRms = 0.0f;
        extractGuitarFrontend(hop128, rawHopRms, leveledRms, false); runNeuralHop();
        const int bestS = argmax53(frameProb);
        const auto& curCfg = midiSM.getConfig();
        wizard.processHop(bestS, frameProb[static_cast<size_t>(bestS)], rawHopRms, curCfg.noiseGateRms, rawTimbre53x4.data() + static_cast<size_t>(bestS * 4), curCfg.tuningOpenMidi.data());
        publishTelemetry();
    }

    void processSingleTunerHop(const float* hop128) {
        const auto& curCfg = midiSM.getConfig();
        const float gateThresh = std::max(0.0005f, curCfg.noiseGateRms * 0.70f);
        pushYinHop128(hop128);
        if (curCfg.vocalMode) {
            lastRms = computeHopRms(hop128);
            bool got = false;
            if (lastRms >= gateThresh && yinSamplesSeen >= 1084) { applyDedicatedVocalTracker(lastRms, curCfg); got = (vocalLockedSemi >= 0 || yinHasPrev); }
            updateTunerLock(got, vocalLastVoicedMidi, 0.92f); publishTelemetry(); return;
        }
        float rawHopRms = 0.0f, leveledRms = 0.0f, exactMidi = 40.0f, bestF = 0.0f;
        extractGuitarFrontend(hop128, rawHopRms, leveledRms, false); runNeuralHop();
        bool got = false;
        if (rawHopRms >= gateThresh) {
            const int bestS = argmax53(frameProb);
            bestF = frameProb[static_cast<size_t>(bestS)];
            if (bestF >= 0.35f) {
                const int coarseMidi = CausalFrontend::MIDI_MIN + bestS;
                float finePeak = 0.0f;
                const float fineMidi = MidiStateMachine::refineFinePitch(fineProb.data(), static_cast<float>(coarseMidi), 0.75f, finePeak);
                exactMidi = 69.0f + 12.0f * std::log2(std::max(20.0f, frontend.refineFreqHzForMidi(coarseMidi, fineMidi)) / 440.0f);
                got = true;
            }
        }
        updateTunerLock(got, exactMidi, bestF); publishTelemetry();
    }

    void applyDedicatedVocalTracker(float hopRms, const MidiStateMachine::Config& cfg) {
        frameProb.fill(0.0f); onsetProb.fill(0.0f); fineProb.fill(0.0f); reattackProb.fill(0.0f); offsetProb.fill(0.0f);

        constexpr int kW = 720, kTauMin = 15, kTauMax = 356, kN = kW + kTauMax + 8;
        auto releaseVocalVoice = [&](float offP) {
            if (vocalLockedSemi >= 0) offsetProb[static_cast<size_t>(vocalLockedSemi)] = offP;
            vocalLockedSemi = vocalCandidateSemi = -1;
            vocalCandidateStreak = vocalNoteAgeHops = vocalPitchHistCount = vocalPitchHistPos = 0;
            vocalRmsPeak = vocalRmsValley = 0.0f; vocalSyllableArmed = yinHasPrev = vocalPyinInitialized = false;
            vocalPyinLogPost.fill(-3.8f); vocalPyinLogPost[CausalFrontend::N_SEMITONES] = 0.0f;
        };

        if (yinSamplesSeen < kN || hopRms < cfg.noiseGateRms * 0.65f) {
            vocalRmsFast *= 0.80f;
            if (++vocalUnvoicedStreak >= 2 || hopRms < cfg.releaseGateRms) releaseVocalVoice(0.95f);
            else if (vocalLockedSemi >= 0) frameProb[static_cast<size_t>(vocalLockedSemi)] = 0.65f;
            return;
        }

        float x[kN], mean = 0.0f;
        const int startPos = (yinWritePos - kN + kYinRingSize) & kYinRingMask;
        for (int i = 0; i < kN; ++i) { x[i] = yinHpfRing[static_cast<size_t>((startPos + i) & kYinRingMask)]; mean += x[i]; }
        mean *= (1.0f / static_cast<float>(kN));
        for (int i = 0; i < kN; ++i) x[i] -= mean;

        constexpr int kVuN = 256, vuOff = kN - kVuN;
        int zc = 0;
        float eTotal = 1e-12f, eDiff = 1e-12f, prevS = x[vuOff];
        for (int i = 1; i < kVuN; ++i) {
            const float cur = x[vuOff + i], d = cur - prevS;
            zc += static_cast<int>((cur >= 0.0f) != (prevS >= 0.0f));
            eTotal += cur * cur; eDiff += d * d; prevS = cur;
        }
        const float zcr = static_cast<float>(zc) / static_cast<float>(kVuN), hfRatio = eDiff / eTotal, hpfRms = std::sqrt(eTotal / static_cast<float>(kVuN));
        lastBrightness = 0.75f * lastBrightness + 0.25f * std::clamp(hfRatio * 0.85f, 0.0f, 1.0f);

        if (hpfRms < cfg.noiseGateRms * 0.65f || zcr > 0.34f || hfRatio > 1.85f) {
            if (++vocalUnvoicedStreak >= 2 + static_cast<int>(vocalLockedSemi >= 0 && hpfRms >= cfg.noiseGateRms * 1.4f && hfRatio <= 2.35f)) releaseVocalVoice(0.95f);
            else if (vocalLockedSemi >= 0) frameProb[static_cast<size_t>(vocalLockedSemi)] = 0.58f;
            return;
        }

        float cmnd[kTauMax + 2]{}, runSum = 0.0f;
        constexpr int baseA = kN - kW;
        for (int tau = 1; tau <= kTauMax; ++tau) {
            float d = 0.0f;
            const int baseB = baseA - tau;
            for (int j = 0; j < kW; ++j) { const float diff = x[baseA + j] - x[baseB + j]; d += diff * diff; }
            runSum += d;
            cmnd[tau] = selF(runSum > 1e-12f, d * static_cast<float>(tau) / std::max(1e-12f, runSum), 1.0f);
        }

        constexpr int kUnvState = CausalFrontend::N_SEMITONES;
        if (!vocalPyinInitialized) { vocalPyinLogPost.fill(-3.8f); vocalPyinLogPost[kUnvState] = 0.0f; vocalPyinInitialized = true; }
        auto beta2_14Cdf = [](float u) -> float {
            u = std::clamp(u, 0.0f, 1.0f);
            const float q = 1.0f - u, q2 = q * q, q7 = q2 * q2 * q2 * q;
            return 1.0f - (q7 * q7) * (1.0f + 14.0f * u);
        };
        auto refineParabolicTau = [&](int tauIdx) -> float {
            float tr = static_cast<float>(tauIdx);
            if (tauIdx > kTauMin && tauIdx < kTauMax - 1) {
                const float denom = 2.0f * (2.0f * cmnd[tauIdx] - cmnd[tauIdx + 1] - cmnd[tauIdx - 1]);
                if (std::abs(denom) > 1e-9f) tr += std::clamp((cmnd[tauIdx + 1] - cmnd[tauIdx - 1]) / denom, -0.5f, 0.5f);
            }
            return tr;
        };

        std::array<float, CausalFrontend::N_SEMITONES> pyinObs{}, pyinBestCmnd{}, pyinBestMidi{};
        std::array<int, CausalFrontend::N_SEMITONES> pyinBestTau{};
        pyinBestTau.fill(-1); pyinBestCmnd.fill(1.0f); pyinBestMidi.fill(60.0f);

        float minPrevCmnd = 1.0f, voicedSum = 0.0f;
        int nTroughs = 0;
        for (int tau = kTauMin + 1; tau <= kTauMax - 2; ++tau) {
            const float v = cmnd[tau];
            if (v <= cmnd[tau - 1] && v < cmnd[tau + 1] && v < 0.48f) {
                const float hz = static_cast<float>(CausalFrontend::SR) / std::max(1.0f, refineParabolicTau(tau));
                const float mCand = 69.0f + 12.0f * std::log2(std::max(20.0f, hz) / 440.0f);
                const int sCand = static_cast<int>(std::lround(mCand)) - CausalFrontend::MIDI_MIN;
                if (static_cast<unsigned>(sCand) >= static_cast<unsigned>(CausalFrontend::N_SEMITONES)) continue;
                float pWin = 0.018f * (1.0f - beta2_14Cdf(v));
                if (v < minPrevCmnd) { pWin = (beta2_14Cdf(minPrevCmnd) - beta2_14Cdf(v)) * std::max(0.76f, 1.0f - 0.00055f * static_cast<float>(tau)); minPrevCmnd = v; }
                if (pWin > 1e-6f) {
                    const size_t su = static_cast<size_t>(sCand);
                    pyinObs[su] += pWin; voicedSum += pWin; ++nTroughs;
                    if (v < pyinBestCmnd[su]) { pyinBestCmnd[su] = v; pyinBestTau[su] = tau; pyinBestMidi[su] = mCand; }
                }
            }
        }
        if (nTroughs == 0) {
            const int gTau = static_cast<int>(std::min_element(cmnd + kTauMin, cmnd + kTauMax) - cmnd);
            if (cmnd[gTau] < 0.36f) {
                const float hz = static_cast<float>(CausalFrontend::SR) / std::max(1.0f, refineParabolicTau(gTau));
                const float mCand = 69.0f + 12.0f * std::log2(std::max(20.0f, hz) / 440.0f);
                const size_t su = static_cast<size_t>(std::clamp(static_cast<int>(std::lround(mCand)) - CausalFrontend::MIDI_MIN, 0, CausalFrontend::N_SEMITONES - 1));
                pyinObs[su] = voicedSum = std::max(0.05f, 1.0f - beta2_14Cdf(cmnd[gTau]));
                pyinBestTau[su] = gTau; pyinBestCmnd[su] = cmnd[gTau]; pyinBestMidi[su] = mCand;
            }
        }

        static constexpr float kHarmCmnd[2] = {0.38f, 0.47f}, kHarmXfer[2] = {0.85f, 0.93f};
        for (int s = CausalFrontend::N_SEMITONES - 13; s >= 0; --s) {
            const size_t su = static_cast<size_t>(s);
            if (pyinObs[su] <= 1e-5f) continue;
            for (int iv : {12, 19, 24, 28}) {
                const int sh = s + iv;
                const size_t matchL = static_cast<size_t>(sh == vocalLockedSemi);
                if (sh < CausalFrontend::N_SEMITONES && pyinBestTau[static_cast<size_t>(sh)] >= kTauMin && pyinBestCmnd[static_cast<size_t>(sh)] < kHarmCmnd[matchL]) {
                    const float xfer = kHarmXfer[matchL] * pyinObs[su];
                    pyinObs[static_cast<size_t>(sh)] += xfer; pyinObs[su] -= xfer; break;
                }
            }
        }

        static constexpr float kTrNear[8] = {-0.04f, -0.22f, -0.78f, -0.88f, -0.98f, -1.08f, -1.18f, -1.28f};
        std::array<float, CausalFrontend::N_SEMITONES + 1> nxtLog{};
        nxtLog.fill(-30.0f);
        float maxNxtLog = -30.0f;
        for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
            const size_t su = static_cast<size_t>(s);
            if (pyinObs[su] <= 1e-6f && s != vocalLockedSemi) continue;
            float bestPrev = vocalPyinLogPost[kUnvState] - 1.45f;
            for (int sp = 0; sp < CausalFrontend::N_SEMITONES; ++sp) {
                const float prevL = vocalPyinLogPost[static_cast<size_t>(sp)];
                if (prevL <= -24.0f) continue;
                const int ds = s - sp, ads = std::abs(ds);
                float tr = -1.35f;
                if (ads <= 7) tr = kTrNear[ads];
                else if (ds < 0 && (static_cast<unsigned>(ads - 11) <= 2u || static_cast<unsigned>(ads - 18) <= 2u ||
                                    static_cast<unsigned>(ads - 23) <= 2u || static_cast<unsigned>(ads - 27) <= 2u)) tr = -3.40f;
                else if (std::abs(ds - 12) <= 1) tr = -0.92f;
                bestPrev = std::max(bestPrev, prevL + tr);
            }
            nxtLog[su] = bestPrev + std::log(std::max(1e-4f, pyinObs[su]));
            maxNxtLog = std::max(maxNxtLog, nxtLog[su]);
        }
        float bestUnvPrev = vocalPyinLogPost[kUnvState] - 0.05f;
        for (int sp = 0; sp < CausalFrontend::N_SEMITONES; ++sp) bestUnvPrev = std::max(bestUnvPrev, vocalPyinLogPost[static_cast<size_t>(sp)] - 1.90f);
        nxtLog[kUnvState] = bestUnvPrev + std::log(std::clamp(1.0f - std::min(0.985f, voicedSum), 0.015f, 0.995f));
        maxNxtLog = std::max(maxNxtLog, nxtLog[kUnvState]);
        for (size_t s = 0; s <= kUnvState; ++s) vocalPyinLogPost[s] = std::max(-26.0f, nxtLog[s] - maxNxtLog);

        int bestSemi = -1;
        float bestVoicedLog = -30.0f;
        for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
            const size_t su = static_cast<size_t>(s);
            if (pyinBestTau[su] >= kTauMin && vocalPyinLogPost[su] > bestVoicedLog) { bestVoicedLog = vocalPyinLogPost[su]; bestSemi = s; }
        }

        static constexpr float kMinConf[2] = {0.70f, 0.63f}, kUnvMargin[2] = {0.25f, 0.85f};
        const size_t locked = static_cast<size_t>(vocalLockedSemi >= 0), safeBest = static_cast<size_t>(std::max(0, bestSemi));
        const bool hasBest = bestSemi >= 0;
        const int bestTaus[2] = {-1, pyinBestTau[safeBest]}, bestTau = bestTaus[static_cast<size_t>(hasBest)];
        const float yinConf = static_cast<float>(hasBest) * (1.0f - pyinBestCmnd[safeBest]);
        if (bestTau < kTauMin || yinConf < kMinConf[locked] || (bestVoicedLog + kUnvMargin[locked] < vocalPyinLogPost[kUnvState])) {
            if (++vocalUnvoicedStreak >= 3) releaseVocalVoice(0.95f);
            else if (vocalLockedSemi >= 0) frameProb[static_cast<size_t>(vocalLockedSemi)] = 0.60f;
            return;
        }
        vocalUnvoicedStreak = 0;

        const float midiF = pyinBestMidi[safeBest];
        if (midiF < static_cast<float>(CausalFrontend::MIDI_MIN) - 0.5f || midiF > static_cast<float>(CausalFrontend::MIDI_MIN + CausalFrontend::N_SEMITONES - 1) + 0.5f) return;

        const float slewSt = static_cast<float>(yinHasPrev) * std::abs(midiF - yinPrevMidi);
        yinPrevMidi = vocalLastVoicedMidi = midiF; yinHasPrev = true;

        vocalPitchHist[static_cast<size_t>(vocalPitchHistPos)] = midiF;
        vocalPitchHistPos = (vocalPitchHistPos + 1) % kVocalHistLen;
        vocalPitchHistCount = std::min(kVocalHistLen, vocalPitchHistCount + 1);

        float sortedHist[kVocalHistLen];
        std::copy_n(vocalPitchHist.data(), vocalPitchHistCount, sortedHist);
        std::sort(sortedHist, sortedHist + vocalPitchHistCount);
        const float medianMidi = sortedHist[vocalPitchHistCount / 2], vibratoSpan = sortedHist[vocalPitchHistCount - 1] - sortedHist[0];
        const int sInst = std::clamp(static_cast<int>(std::lround(midiF)) - CausalFrontend::MIDI_MIN, 0, CausalFrontend::N_SEMITONES - 1);
        const float distFromCenter = std::abs(midiF - static_cast<float>(CausalFrontend::MIDI_MIN + sInst));

        vocalRmsFast = selF(vocalRmsFast <= 1e-6f, hopRms, 0.55f * vocalRmsFast + 0.45f * hopRms);
        bool syllableReattack = false;
        if (vocalLockedSemi >= 0) {
            ++vocalNoteAgeHops;
            if (vocalRmsFast > vocalRmsPeak) vocalRmsPeak = vocalRmsValley = vocalRmsFast;
            else {
                vocalRmsPeak = 0.985f * vocalRmsPeak + 0.015f * vocalRmsFast;
                vocalRmsValley = std::min(vocalRmsValley, vocalRmsFast);
                if (vocalNoteAgeHops >= 10 && vocalRmsValley <= vocalRmsPeak * 0.45f && vocalRmsPeak > cfg.noiseGateRms * 2.0f) vocalSyllableArmed = true;
            }
            if (vocalSyllableArmed && vocalNoteAgeHops >= 14 && sInst == vocalLockedSemi && slewSt < 0.18f &&
                vocalRmsFast >= vocalRmsValley * 1.55f && hopRms >= cfg.noiseGateRms * 1.6f) {
                syllableReattack = true; vocalSyllableArmed = false; vocalNoteAgeHops = 0; vocalRmsPeak = vocalRmsValley = vocalRmsFast;
            }
        } else { vocalNoteAgeHops = 0; vocalRmsPeak = vocalRmsValley = vocalRmsFast; vocalSyllableArmed = false; }

        bool triggerNewNote = false;
        int targetSemi = vocalLockedSemi;
        if (vocalLockedSemi < 0) {
            const bool slowMove = (slewSt < 0.22f && distFromCenter <= 0.42f);
            if (sInst == vocalCandidateSemi && slowMove && std::abs(midiF - vocalCandidateStartMidi) < 0.30f) ++vocalCandidateStreak;
            else if (slowMove) { vocalCandidateSemi = sInst; vocalCandidateStartMidi = midiF; vocalCandidateStreak = 1; }
            else { vocalCandidateSemi = -1; vocalCandidateStreak = 0; }

            if (vocalCandidateStreak < (4 - 2 * static_cast<int>(slewSt < 0.12f && distFromCenter <= 0.42f)) || hopRms < cfg.noiseGateRms) return;
            vocalLockedSemi = targetSemi = sInst; triggerNewNote = true;
            vocalCandidateStreak = vocalNoteAgeHops = 0; vocalPitchHist.fill(midiF); vocalPitchHistCount = vocalPitchHistPos = 4;
        } else {
            const float lockedMidiF = static_cast<float>(CausalFrontend::MIDI_MIN + vocalLockedSemi), devInst = std::abs(midiF - lockedMidiF);
            if (sInst == vocalLockedSemi || (vibratoSpan >= 0.45f && std::abs(medianMidi - lockedMidiF) < 0.58f && devInst <= 1.38f)) {
                vocalCandidateSemi = -1; vocalCandidateStreak = 0;
            } else {
                const int reqStreak = 2 + 2 * static_cast<int>(vibratoSpan >= 0.60f && std::abs(sInst - vocalLockedSemi) == 1);
                const bool okStep = (devInst >= 0.62f) && ((slewSt < 0.32f && distFromCenter <= 0.40f) || (devInst >= 1.55f && slewSt < 0.48f));
                vocalCandidateStreak = (1 + vocalCandidateStreak * static_cast<int>(sInst == vocalCandidateSemi)) * static_cast<int>(okStep);
                vocalCandidateSemi = sInst;

                const bool deepTailJump = (std::abs(sInst - vocalLockedSemi) >= 7 && vocalRmsPeak > cfg.noiseGateRms * 3.0f && vocalRmsFast < vocalRmsPeak * 0.22f);
                if (vocalCandidateStreak >= reqStreak && !deepTailJump) {
                    offsetProb[static_cast<size_t>(vocalLockedSemi)] = 0.95f;
                    vocalLockedSemi = targetSemi = sInst; triggerNewNote = true;
                    vocalCandidateStreak = vocalNoteAgeHops = 0; vocalRmsPeak = vocalRmsValley = vocalRmsFast; vocalSyllableArmed = false;
                    vocalPitchHist.fill(midiF); vocalPitchHistCount = vocalPitchHistPos = 4;
                }
            }
        }

        const float fpVal = std::clamp(0.84f + 0.14f * yinConf, 0.84f, 0.98f);
        frameProb[static_cast<size_t>(targetSemi)] = fpVal;
        if (triggerNewNote) onsetProb[static_cast<size_t>(targetSemi)] = 0.94f;
        else if (syllableReattack) { onsetProb[static_cast<size_t>(targetSemi)] = 0.88f; reattackProb[static_cast<size_t>(targetSemi)] = 0.92f; }

        const float exactBin = (midiF - static_cast<float>(CausalFrontend::MIDI_MIN)) * static_cast<float>(CausalFrontend::BINS_PER_SEMITONE) + 1.0f;
        for (int b = std::max(0, static_cast<int>(std::floor(exactBin)) - 2); b <= std::min(CausalFrontend::N_BINS - 1, static_cast<int>(std::ceil(exactBin)) + 2); ++b) {
            const float d = (static_cast<float>(b) - exactBin) / 0.55f;
            fineProb[static_cast<size_t>(b)] = fpVal * std::exp(-0.5f * d * d);
        }
    }

    void syncNetOpenStrings(const std::array<int, 6>& open6) noexcept {
        if (open6 == appliedOpenMidi) return;
        appliedOpenMidi = open6;
        net.setOpenStrings(open6.data());
        for (auto& an : auxNets) an.setOpenStrings(open6.data());
    }

    void runSingleAuxBrain(size_t ku) {
        if (!auxLoaded[ku] || auxWeights[ku] <= 0.0f) return;
        auto& bo = auxOut[ku];
        auxNets[ku].step(featBuf.data(), bo.fp.data(), bo.op.data(), bo.cp.data(), false, bo.offp.data(), bo.strp.data(), bo.velp.data(), bo.artp.data(), bo.reattp.data(), bo.agep.data());
    }

    void refreshEnsembleState() {
        hasAuxBrains = false;
        float auxSum = 0.0f;
        for (size_t k = 0; k < MAX_AUX_BRAINS; ++k) if (auxLoaded[k] && auxWeights[k] > 0.0f) { hasAuxBrains = true; auxSum += auxWeights[k]; }
        if (hasAuxBrains) {
            primaryWeight = std::max(0.05f, 1.0f - auxSum);
            const float inv = 1.0f / (primaryWeight + auxSum);
            primaryWeight *= inv;
            for (float& w : auxWeights) w *= inv;
            startAuxWorkerIfNeeded();
        } else primaryWeight = 1.0f;
    }

    template <size_t K>
    static void blendSoftmax(float* p0, const float* p1, const float* p2, float w0, float w1, float w2) noexcept {
        float lg[K], mx = -1e30f;
        for (size_t k = 0; k < K; ++k) {
            lg[k] = selF(p0[k] < -500.0f, -1e4f, w0 * p0[k] + w1 * p1[k] + w2 * p2[k]);
            if (lg[k] > -500.0f) mx = std::max(mx, lg[k]);
        }
        float sum = 0.0f;
        for (size_t k = 0; k < K; ++k) { p0[k] = static_cast<float>(lg[k] > -500.0f) * std::exp(std::clamp(lg[k] - mx, -30.0f, 0.0f)); sum += p0[k]; }
        const float inv = static_cast<float>(sum > 1e-12f) / std::max(1e-12f, sum);
        for (size_t k = 0; k < K; ++k) p0[k] *= inv;
    }

    void runNeuralHop() {
        if (!hasAuxBrains) {
            net.step(featBuf.data(), frameProb.data(), onsetProb.data(), fineProb.data(), true,
                     offsetProb.data(), stringProb.data(), velProb.data(), articProb.data(), reattackProb.data(), ageProb.data());
            return;
        }
        const int budgetTbl[2] = {2, liveAuxBudget}, auxBudget = budgetTbl[static_cast<size_t>(isLiveWorkerActive())];
        const bool useAux[2] = {(auxBudget >= 1) && auxLoaded[0] && (auxWeights[0] > 0.0f), (auxBudget >= 2) && auxLoaded[1] && (auxWeights[1] > 0.0f)};

#if !defined(__EMSCRIPTEN__)
        uint32_t gen = 0;
        const bool parallel = (useAux[0] || useAux[1]) && useParallelAux && anyAuxWorkerJoinable();
        if (parallel) {
            auxReqActiveMask = static_cast<uint32_t>(useAux[0]) | (static_cast<uint32_t>(useAux[1]) << 1u);
            gen = auxJobGen.fetch_add(1, std::memory_order_release) + 1;
            auxJobGen.notify_all();
        }
#endif
        net.step(featBuf.data(), frameProb.data(), onsetProb.data(), fineProb.data(), false,
                 offsetProb.data(), stringProb.data(), velProb.data(), articProb.data(), reattackProb.data(), ageProb.data());

#if !defined(__EMSCRIPTEN__)
        if (parallel) {
            for (size_t ku = 0; ku < MAX_AUX_BRAINS; ++ku) {
                if (!useAux[ku]) continue;
                if (!auxWorkers[ku].joinable()) { runSingleAuxBrain(ku); continue; }
                for (int spin = 0; spin < 256 && auxDoneGen[ku].load(std::memory_order_acquire) != gen; ++spin) {}
                for (uint32_t done = auxDoneGen[ku].load(std::memory_order_acquire); done != gen; done = auxDoneGen[ku].load(std::memory_order_acquire))
                    auxDoneGen[ku].wait(done, std::memory_order_acquire);
            }
        } else
#endif
        { for (size_t ku = 0; ku < MAX_AUX_BRAINS; ++ku) if (useAux[ku]) runSingleAuxBrain(ku); }

        auto fastSig = [](float x) -> float { return 1.0f / (1.0f + std::exp(-std::clamp(x, -20.0f, 20.0f))); };
        auto clampSymL = [](float x) -> float { return std::clamp(x, -6.0f, 6.0f); };
        constexpr float kInvT = 1.0f / 1.12f;
        const float rw0 = primaryWeight, rw1 = static_cast<float>(useAux[0]) * auxWeights[0], rw2 = static_cast<float>(useAux[1]) * auxWeights[1];
        const float invW = 1.0f / std::max(1e-6f, rw0 + rw1 + rw2), w0 = rw0 * invW, w1 = rw1 * invW, w2 = rw2 * invW;

        for (size_t su = 0; su < CausalFrontend::N_SEMITONES; ++su) {
            frameProb[su] = fastSig((w0 * clampSymL(frameProb[su]) + w1 * clampSymL(auxOut[0].fp[su]) + w2 * clampSymL(auxOut[1].fp[su])) * kInvT);
            onsetProb[su] = w0 * fastSig(onsetProb[su] * kInvT) + w1 * fastSig(auxOut[0].op[su] * kInvT) + w2 * fastSig(auxOut[1].op[su] * kInvT);
            offsetProb[su] = fastSig((w0 * clampSymL(offsetProb[su]) + w1 * clampSymL(auxOut[0].offp[su]) + w2 * clampSymL(auxOut[1].offp[su])) * kInvT);
            velProb[su] = fastSig(w0 * velProb[su] + w1 * auxOut[0].velp[su] + w2 * auxOut[1].velp[su]);
            reattackProb[su] = w0 * fastSig(reattackProb[su]) + w1 * fastSig(auxOut[0].reattp[su]) + w2 * fastSig(auxOut[1].reattp[su]);
            ageProb[su] = fastSig((w0 * clampSymL(ageProb[su]) + w1 * clampSymL(auxOut[0].agep[su]) + w2 * clampSymL(auxOut[1].agep[su])) * kInvT);
            blendSoftmax<6>(&stringProb[su * 6u], &auxOut[0].strp[su * 6u], &auxOut[1].strp[su * 6u], w0, w1, w2);
            blendSoftmax<4>(&articProb[su * 4u], &auxOut[0].artp[su * 4u], &auxOut[1].artp[su * 4u], w0, w1, w2);
        }
        for (size_t bu = 0; bu < CausalFrontend::N_BINS; ++bu)
            fineProb[bu] = fastSig((w0 * clampSymL(fineProb[bu]) + w1 * clampSymL(auxOut[0].cp[bu]) + w2 * clampSymL(auxOut[1].cp[bu])) * kInvT);
    }

    struct AuxOutBuf {
        std::array<float, CausalFrontend::N_SEMITONES> fp{}, op{}, offp{}, velp{}, reattp{}, agep{};
        std::array<float, CausalFrontend::N_BINS> cp{};
        std::array<float, CausalFrontend::N_SEMITONES * 6> strp{};
        std::array<float, CausalFrontend::N_SEMITONES * 4> artp{};
    };

    struct StudioHopFrame {
        std::array<float, CausalFrontend::N_SEMITONES> fp{}, op{};
        std::array<float, CausalFrontend::N_BINS> cp{};
        std::array<float, CausalFrontend::N_SEMITONES> offp{};
        std::array<float, CausalFrontend::N_SEMITONES * 6> strp{};
        std::array<float, CausalFrontend::N_SEMITONES> velp{};
        std::array<float, CausalFrontend::N_SEMITONES * 4> artp{};
        std::array<float, CausalFrontend::N_SEMITONES> reattp{}, agep{};
        std::array<float, CausalFrontend::N_SEMITONES * 4> timbre53x4{};
        std::array<float, CausalFrontend::N_SEMITONES> pitchHarm53{};
        float rms{0.0f}, leveledRms{0.0f}, brightness{0.5f};
    };

    static constexpr uint32_t kAsyncHopCap = 64, kAsyncEvCap = 1024;
    struct AsyncHopSlot { std::array<float, CausalFrontend::HOP> samples{}; int sampleOffset{0}; uint64_t blockSeq{0}; uint32_t epoch{0}; HopExec mode{HopExec::Track}; GuitarFingerprintWizard* learnWiz{nullptr}; };
    struct AsyncEventSlot { int sampleOffset{0}; uint64_t blockSeq{0}; uint32_t epoch{0}; MidiStateMachine::MidiEvent ev{}; };
    struct AsyncTelemetry { std::array<MidiStateMachine::ActiveVoiceSnapshot, MidiStateMachine::MAX_VOICES> voices{}; MidiStateMachine::BassOctaveSnapshot bassSnap{}; float rms{0.0f}, brightness{0.5f}, autoGain{1.0f}; TunerReading tuner{}; };

    void publishTelemetry() { telemSeq.publish({midiSM.getActiveSnapshot(), midiSM.getBassOctaveSnapshot(), lastRms, lastBrightness, autoLeveler.getCurrentGain(), currentTunerReading()}); }

    void resetAsyncBuffers() {
        asyncHopReadIdx.store(0, std::memory_order_relaxed); asyncHopWriteIdx.store(0, std::memory_order_relaxed);
        asyncEvReadIdx.store(0, std::memory_order_relaxed);  asyncEvWriteIdx.store(0, std::memory_order_relaxed);
        publishTelemetry();
    }

    void applyPendingAsyncUpdates(uint32_t& seenCfgSeq, uint32_t& seenProfSeq) {
        MidiStateMachine::Config nextCfg{};
        if (cfgSeq.readIfChanged(seenCfgSeq, nextCfg)) applyConfigDirect(nextCfg);
        GuitarProfile nextProf{};
        if (profSeq.readIfChanged(seenProfSeq, nextProf)) midiSM.setGuitarProfile(nextProf);
    }

#if !defined(__EMSCRIPTEN__)
    bool anyAuxWorkerJoinable() const { for (const auto& w : auxWorkers) if (w.joinable()) return true; return false; }

    void startAuxWorkerIfNeeded() {
        if (!hasAuxBrains || !useParallelAux) return;
        auxStopFlag.store(false, std::memory_order_release);
        const uint32_t initSeen = auxJobGen.load(std::memory_order_acquire);
        for (size_t ku = 0; ku < MAX_AUX_BRAINS; ++ku) {
            if (!auxLoaded[ku] || auxWeights[ku] <= 0.0f || auxWorkers[ku].joinable()) continue;
            auxDoneGen[ku].store(initSeen, std::memory_order_relaxed);
            auxWorkers[ku] = std::thread([this, ku, initSeen]() {
#if defined(__APPLE__)
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
                uint32_t seen = initSeen;
                while (true) {
                    uint32_t cur = auxJobGen.load(std::memory_order_acquire);
                    while (cur == seen && !auxStopFlag.load(std::memory_order_acquire)) { auxJobGen.wait(seen, std::memory_order_acquire); cur = auxJobGen.load(std::memory_order_acquire); }
                    if (auxStopFlag.load(std::memory_order_acquire)) break;
                    seen = cur;
                    if ((auxReqActiveMask & (1u << ku)) != 0u) runSingleAuxBrain(ku);
                    auxDoneGen[ku].store(cur, std::memory_order_release); auxDoneGen[ku].notify_one();
                }
            });
        }
    }

    void stopAuxWorker() {
        if (!anyAuxWorkerJoinable()) return;
        auxStopFlag.store(true, std::memory_order_release);
        auxJobGen.fetch_add(1, std::memory_order_release); auxJobGen.notify_all();
        const uint32_t curGen = auxJobGen.load(std::memory_order_relaxed);
        for (size_t ku = 0; ku < MAX_AUX_BRAINS; ++ku) { if (auxWorkers[ku].joinable()) auxWorkers[ku].join(); auxDoneGen[ku].store(curGen, std::memory_order_relaxed); }
    }

    inline void wakeLiveWorkerFromAudio() noexcept {
        asyncWakeGen.fetch_add(1, std::memory_order_acq_rel);
        if (liveWorkerSleeping.load(std::memory_order_seq_cst)) asyncWakeGen.notify_one();
    }

    bool isLiveWorkerActive() const { return workerRunning.load(std::memory_order_acquire); }

    void startLiveWorkerIfNeeded() {
        if (!asyncLiveRequested || !net.isLoaded() || liveWorker.joinable()) return;
        liveStopFlag.store(false, std::memory_order_release);
        liveWorkerSleeping.store(false, std::memory_order_relaxed);
        workerRunning.store(true, std::memory_order_release);
        liveWorker = std::thread([this]() {
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
            uint32_t seenCfgSeq = 0u, seenProfSeq = 0u, seenEpoch = asyncEpoch.load(std::memory_order_acquire), seenTunerReset = asyncTunerResetGen.load(std::memory_order_acquire);
            auto checkResetEpochs = [&]() {
                if (const uint32_t ep = asyncEpoch.load(std::memory_order_acquire); ep != seenEpoch) {
                    midiSM.reset(); studioCount = studioWritePos = 0; resetVocalState(); seenEpoch = ep; publishTelemetry();
                }
                if (const uint32_t tr = asyncTunerResetGen.load(std::memory_order_acquire); tr != seenTunerReset) {
                    clearTunerLock(); seenTunerReset = tr; publishTelemetry();
                }
            };
            while (!liveStopFlag.load(std::memory_order_acquire)) {
                const uint32_t seenWake = asyncWakeGen.load(std::memory_order_acquire);
                checkResetEpochs();
                uint32_t r = asyncHopReadIdx.load(std::memory_order_relaxed), w = asyncHopWriteIdx.load(std::memory_order_acquire);
                if (r == w) {
                    if (liveStopFlag.load(std::memory_order_acquire)) break;
                    liveWorkerSleeping.store(true, std::memory_order_seq_cst);
                    if (r == asyncHopWriteIdx.load(std::memory_order_seq_cst) && !liveStopFlag.load(std::memory_order_acquire)) asyncWakeGen.wait(seenWake, std::memory_order_acquire);
                    liveWorkerSleeping.store(false, std::memory_order_relaxed);
                    continue;
                }
                while (r != w && !liveStopFlag.load(std::memory_order_acquire)) {
                    checkResetEpochs(); applyPendingAsyncUpdates(seenCfgSeq, seenProfSeq);
                    const auto hopSlot = asyncHopRing[r & (kAsyncHopCap - 1)];
                    asyncHopReadIdx.store(r + 1, std::memory_order_release);
                    if (hopSlot.epoch == seenEpoch) {
                        switch (hopSlot.mode) {
                            case HopExec::Tuner: processSingleTunerHop(hopSlot.samples.data()); break;
                            case HopExec::Learn: if (hopSlot.learnWiz) processSingleLearnHop(hopSlot.samples.data(), *hopSlot.learnWiz); break;
                            case HopExec::Track: {
                                const uint32_t backlog = w - r;
                                if (backlog >= 4u || liveHopMsEma > 5.0f) { liveAuxBudget = 0; liveBudgetRecoverCtr = 0; }
                                else if (backlog >= 2u || liveHopMsEma > 4.2f) { liveAuxBudget = std::min(liveAuxBudget, 1); liveBudgetRecoverCtr = 0; }
                                else if (backlog <= 1u && liveHopMsEma < 3.4f && liveAuxBudget < 2) { if (++liveBudgetRecoverCtr >= 16) { ++liveAuxBudget; liveBudgetRecoverCtr = 0; } }
                                else liveBudgetRecoverCtr = 0;

                                const auto hopT0 = std::chrono::steady_clock::now();
                                std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> hopEvs{};
                                const int nEv = processSingleHop(hopSlot.samples.data(), hopEvs.data(), static_cast<int>(hopEvs.size()));
                                liveHopMsEma = 0.85f * liveHopMsEma + 0.15f * std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - hopT0).count();
                                if (nEv > 0 && asyncEpoch.load(std::memory_order_acquire) == seenEpoch) {
                                    uint32_t wEv = asyncEvWriteIdx.load(std::memory_order_relaxed);
                                    const uint32_t rEv = asyncEvReadIdx.load(std::memory_order_acquire);
                                    for (int e = 0; e < nEv; ++e) if (wEv - rEv < kAsyncEvCap) asyncEvRing[wEv++ & (kAsyncEvCap - 1)] = {hopSlot.sampleOffset, hopSlot.blockSeq, seenEpoch, hopEvs[static_cast<size_t>(e)]};
                                    asyncEvWriteIdx.store(wEv, std::memory_order_release);
                                }
                                break;
                            }
                        }
                    }
                    r++; w = asyncHopWriteIdx.load(std::memory_order_acquire);
                }
            }
        });
    }

    void stopLiveWorker() {
        if (!liveWorker.joinable()) { workerRunning.store(false, std::memory_order_release); return; }
        workerRunning.store(false, std::memory_order_release); liveStopFlag.store(true, std::memory_order_release);
        asyncWakeGen.fetch_add(1, std::memory_order_release); asyncWakeGen.notify_one();
        liveWorker.join();
    }
#else
    void startAuxWorkerIfNeeded() {}
    void stopAuxWorker() {}
    inline void wakeLiveWorkerFromAudio() noexcept {}
    bool isLiveWorkerActive() const { return false; }
    void startLiveWorkerIfNeeded() {}
    void stopLiveWorker() {}
#endif

    double hostSR{44100.0};
    CausalResampler resampler;
    CausalAutoLeveler autoLeveler;
    CausalFrontend frontend;
    StreamingNet net;
    MidiStateMachine midiSM;
    std::vector<float> resampleScratch;
    std::array<float, CausalFrontend::HOP> leveledHop{}, hopFifo{};
    int fifoCount{0};

    static constexpr int kYinRingSize = 2048, kYinRingMask = kYinRingSize - 1, kVocalHistLen = 24;
    std::array<float, kYinRingSize> yinHpfRing{};
    int yinWritePos{0}, yinSamplesSeen{0}, vocalPitchHistCount{0}, vocalPitchHistPos{0};
    bool yinHasPrev{false}, vocalSyllableArmed{false}, vocalPyinInitialized{false};
    float yinPrevMidi{60.0f}, vocalHpfZ1{0.0f}, vocalHpfZ2{0.0f};
    std::array<float, kVocalHistLen> vocalPitchHist{};
    int vocalLockedSemi{-1}, vocalCandidateSemi{-1}, vocalCandidateStreak{0}, vocalNoteAgeHops{0}, vocalUnvoicedStreak{0};
    float vocalCandidateStartMidi{60.0f}, vocalLastVoicedMidi{60.0f}, vocalRmsFast{0.0f}, vocalRmsPeak{0.0f}, vocalRmsValley{0.0f};
    std::array<float, CausalFrontend::N_SEMITONES + 1> vocalPyinLogPost{};

    std::array<float, CausalFrontend::N_CHANNELS * CausalFrontend::N_BINS> featBuf{};
    std::array<float, CausalFrontend::N_SEMITONES> frameProb{}, onsetProb{}, offsetProb{}, velProb{}, reattackProb{}, ageProb{}, rawPitchHarm53{};
    std::array<float, CausalFrontend::N_BINS> fineProb{};
    std::array<float, CausalFrontend::N_SEMITONES * 6> stringProb{};
    std::array<float, CausalFrontend::N_SEMITONES * 4> articProb{}, rawTimbre53x4{};

    std::array<StreamingNet, MAX_AUX_BRAINS> auxNets{};
    std::array<bool, MAX_AUX_BRAINS> auxLoaded{false, false};
    std::array<float, MAX_AUX_BRAINS> auxWeights{0.0f, 0.0f};
    std::array<AuxOutBuf, MAX_AUX_BRAINS> auxOut{};
    float primaryWeight{1.0f};
    bool hasAuxBrains{false}, useParallelAux{true};
    std::array<int, 6> appliedOpenMidi{40, 45, 50, 55, 59, 64};
    int liveAuxBudget{2}, studioWritePos{0}, studioCount{0}, tunerHoldFrames{0};
    std::array<StudioHopFrame, 3> studioRing{};
    float lastRms{0.0f}, lastBrightness{0.5f}, tunerSmoothedMidi{40.0f}, tunerLastConf{0.0f};
    bool tunerHasLock{false}, asyncLiveRequested{false};

    uint64_t asyncBlockSeq{0};
    std::atomic<bool> workerRunning{false};
    std::atomic<uint32_t> asyncEpoch{0}, asyncTunerResetGen{0}, asyncWakeGen{0};
    std::array<AsyncHopSlot, kAsyncHopCap> asyncHopRing{};
    std::atomic<uint32_t> asyncHopReadIdx{0}, asyncHopWriteIdx{0};
    std::array<AsyncEventSlot, kAsyncEvCap> asyncEvRing{};
    std::atomic<uint32_t> asyncEvReadIdx{0}, asyncEvWriteIdx{0};
    std::atomic<float> dynamicBleedFloorRms{0.0f};

    MidiStateMachine::Config publishedCfg{};
    GuitarProfile publishedProf{};
    SeqLock<MidiStateMachine::Config> cfgSeq{};
    SeqLock<GuitarProfile> profSeq{};
    SeqLock<AsyncTelemetry> telemSeq{};

#if !defined(__EMSCRIPTEN__)
    std::array<std::thread, MAX_AUX_BRAINS> auxWorkers{};
    std::atomic<uint32_t> auxJobGen{0};
    std::array<std::atomic<uint32_t>, MAX_AUX_BRAINS> auxDoneGen{};
    std::atomic<bool> auxStopFlag{false};
    uint32_t auxReqActiveMask{3u};
    float liveHopMsEma{2.0f};
    int liveBudgetRecoverCtr{0};
    std::thread liveWorker;
    std::atomic<bool> liveStopFlag{false}, liveWorkerSleeping{false};
#endif
};

}  // namespace fretmidi

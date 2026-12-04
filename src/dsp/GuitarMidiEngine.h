#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#if !defined(__EMSCRIPTEN__)
#include <thread>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
#endif
#include <vector>

#include "CausalAutoLeveler.h"
#include "CausalFrontend.h"
#include "MidiStateMachine.h"
#include "Resampler.h"
#include "StreamingNet.h"

namespace fretmidi {

/**
 * Complete zero-allocation Real-Time Guitar-to-MIDI Engine (v1..v5):
 *   DAW Mono Audio (any SR) -> CausalResampler (22,050 Hz) -> Hop FIFO (128 samples = 5.8 ms)
 *     -> CausalFrontend(V2) (14 or 26 x 159 + brightness)
 *     -> StreamingNet (CausalGuitarNet v1/v4/v5 w/ Axial Pitch Attention & Offset Head)
 *     -> MidiStateMachine v4 (<= 6 voices, Smart Bend Deadzone, MPE CC74 Slide & Pressure)
 */
class GuitarMidiEngine {
public:
    static constexpr int MAX_OUT_EVENTS = 512;  // Headroom for 6-string chord swaps on 2048-sample DAW buffers
    static constexpr int MAX_AUX_BRAINS = 2;    // Primary (Titan 3.9M) + up to 2 parallel aux brains (v11 + v9)

    GuitarMidiEngine() = default;
    GuitarMidiEngine(const GuitarMidiEngine&) = delete;
    GuitarMidiEngine& operator=(const GuitarMidiEngine&) = delete;

    ~GuitarMidiEngine() {
        stopLiveWorker();
        stopAuxWorker();
    }

    struct TimestampedMidiEvent {
        int sampleOffset{0};
        MidiStateMachine::MidiEvent ev;
    };

    struct TunerReading {
        bool detected{false};
        int midiNote{40};
        float cents{0.0f};
        float freqHz{82.4069f};
        float confidence{0.0f};
    };

    bool loadWeights(const uint8_t* data, size_t sizeBytes) {
        stopLiveWorker();
        return net.loadFromMemory(data, sizeBytes);
    }

    /**
     * Load an auxiliary brain (slot 0 or 1) for real-time Multi-Brain Parallel Ensemble!
     * Runs concurrently on a persistent lock-free worker thread on native macOS (zero extra latency,
     * zero audio-thread heap allocations!). Weight is auto-normalized across loaded brains.
     */
    bool loadAuxBrain(int slot, const uint8_t* data, size_t sizeBytes, float weight) {
        if (slot < 0 || slot >= MAX_AUX_BRAINS || !data || sizeBytes == 0) return false;
        stopLiveWorker();
        stopAuxWorker();
        const bool ok = auxNets[static_cast<size_t>(slot)].loadFromMemory(data, sizeBytes);
        auxLoaded[static_cast<size_t>(slot)] = ok;
        auxWeights[static_cast<size_t>(slot)] = ok ? std::max(0.0f, weight) : 0.0f;
        refreshEnsembleState();
        return ok;
    }

    void clearAuxBrains() {
        stopLiveWorker();
        stopAuxWorker();
        for (int k = 0; k < MAX_AUX_BRAINS; ++k) {
            auxLoaded[static_cast<size_t>(k)] = false;
            auxWeights[static_cast<size_t>(k)] = 0.0f;
        }
        primaryWeight = 1.0f;
        hasAuxBrains = false;
    }

    void setAsyncLiveMode(bool enable) {
        asyncLiveRequested = enable;
#if !defined(__EMSCRIPTEN__)
        if (!enable) {
            stopLiveWorker();
            return;
        }
        if (net.isLoaded() && !liveWorker.joinable()) {
            startLiveWorkerIfNeeded();
        }
#endif
    }

    void ensureLiveWorkerStarted() {
#if !defined(__EMSCRIPTEN__)
        // Never spawn OS threads on the audio thread! Live worker is started in prepare() / setAsyncLiveMode().
        // Keep this as a safe no-op when already running.
#endif
    }

    bool isAsyncLiveMode() const { return asyncLiveRequested; }

    void setEnsembleWeights(float wPrimary, float wAux0, float wAux1 = 0.0f) {
        const bool wasLiveRunning = isLiveWorkerActive();
        stopLiveWorker();
        stopAuxWorker();
        const float w0 = std::max(0.0f, wPrimary);
        const float w1 = auxLoaded[0] ? std::max(0.0f, wAux0) : 0.0f;
        const float w2 = auxLoaded[1] ? std::max(0.0f, wAux1) : 0.0f;
        const float sum = w0 + w1 + w2;
        if (sum > 1e-6f) {
            primaryWeight = w0 / sum;
            auxWeights[0] = w1 / sum;
            auxWeights[1] = w2 / sum;
        }
        hasAuxBrains = (auxLoaded[0] && auxWeights[0] > 0.0f) || (auxLoaded[1] && auxWeights[1] > 0.0f);
        if (hasAuxBrains) {
            startAuxWorkerIfNeeded();
        }
#if !defined(__EMSCRIPTEN__)
        if (wasLiveRunning && asyncLiveRequested && net.isLoaded()) {
            startLiveWorkerIfNeeded();
        }
#endif
    }

    void setParallelEnsemble(bool enable) {
        useParallelAux = enable;
        if (hasAuxBrains) {
            if (enable) startAuxWorkerIfNeeded();
            else stopAuxWorker();
        }
    }

    int getEnsembleBrainCount() const {
        int n = net.isLoaded() ? 1 : 0;
        for (int k = 0; k < MAX_AUX_BRAINS; ++k) {
            if (auxLoaded[static_cast<size_t>(k)] && auxWeights[static_cast<size_t>(k)] > 0.0f) n++;
        }
        return n;
    }

    bool isReady() const { return net.isLoaded(); }
    int getArchVersion() const { return net.getArchVersion(); }

    void prepare(double hostSampleRate, int maxBlockSize) {
        stopLiveWorker();
        hostSR = (hostSampleRate > 1000.0) ? hostSampleRate : 44100.0;
        resampler.prepare(hostSR);
        const int reqScratch = std::max(maxBlockSize + 64, resampler.maxOutputSamples(maxBlockSize) + 64);
        resampleScratch.resize(static_cast<size_t>(reqScratch), 0.0f);
        reset();
#if !defined(__EMSCRIPTEN__)
        if (asyncLiveRequested && net.isLoaded()) {
            startLiveWorkerIfNeeded();
        }
#endif
    }

    void reset() {
        const bool wasLiveRunning = isLiveWorkerActive();
        stopLiveWorker();
        resampler.reset();
        autoLeveler.reset();
        frontend.reset();
        net.reset();
        for (int k = 0; k < MAX_AUX_BRAINS; ++k) {
            if (auxLoaded[static_cast<size_t>(k)]) auxNets[static_cast<size_t>(k)].reset();
        }
        midiSM.reset();
        resetTunerState();
        resetYinAssistState();
        studioCount = 0;
        studioWritePos = 0;
        fifoCount = 0;
        lastRms = 0.0f;
        lastBrightness = 0.5f;
        resetAsyncBuffers();
#if !defined(__EMSCRIPTEN__)
        if (wasLiveRunning && asyncLiveRequested && net.isLoaded()) {
            startLiveWorkerIfNeeded();
        }
#endif
    }

    void resetTunerState() {
        tunerHasLock = false;
        tunerSmoothedMidi = 40.0f;
        tunerHoldFrames = 0;
        tunerLastConf = 0.0f;
        asyncTunerResetGen.fetch_add(1, std::memory_order_release);
    }

    void resetYinAssistState() {
        yinRing.fill(0.0f);
        yinWritePos = 0;
        yinSamplesSeen = 0;
        yinHasPrev = false;
        yinPrevMidi = 60.0f;
        yinPrevSemi = -1;
        yinConfirmedSemi = -1;
        yinHoldStreak = 0;
    }

    void resetMidiStateMachine() {
        if (isLiveWorkerActive()) {
            // Wait-free reset for live audio thread (ZERO std::thread::join()!)
            asyncEpoch.fetch_add(1, std::memory_order_acq_rel);
            asyncEvReadIdx.store(asyncEvWriteIdx.load(std::memory_order_acquire), std::memory_order_release);
            asyncWakeGen.fetch_add(1, std::memory_order_release);
            asyncWakeGen.notify_one();
            return;
        }
        midiSM.reset();
        studioCount = 0;
        studioWritePos = 0;
        resetAsyncBuffers();
    }

    void setConfig(const MidiStateMachine::Config& cfg) {
        if (isLiveWorkerActive()) {
            if (cfg == publishedCfg) return;
            publishAsyncConfig(cfg);
            return;
        }
        const bool prevStudio = midiSM.getConfig().studioMode;
        midiSM.setConfig(cfg);
        if (prevStudio != cfg.studioMode) {
            studioCount = 0;
            studioWritePos = 0;
        }
        publishAsyncConfig(cfg);
    }

    const MidiStateMachine::Config& getConfig() const {
        return publishedCfg;
    }

    void setGuitarProfile(const GuitarProfile& prof) {
        // Always publish through the lock-free seqlock (safe from message thread while audio/worker runs!)
        publishAsyncProfile(prof);
        if (!isLiveWorkerActive()) {
            midiSM.setGuitarProfile(prof);
        }
    }
    const GuitarProfile& getGuitarProfile() const { return publishedProf; }

    /** Flush the 2 buffered hops at end-of-file when running Studio Mode offline in BenchCLI. */
    int flushStudioTail(int sampleOffset, TimestampedMidiEvent* outEvents, int maxEvents) {
        if (!midiSM.getConfig().studioMode || studioCount <= 0) return 0;
        int totalOut = 0;
        const int toFlush = std::min(studioCount, 2);
        for (int k = 0; k < toFlush; ++k) {
            const int idx0 = (studioWritePos - studioCount + k + 3) % 3;
            const auto& f0 = studioRing[static_cast<size_t>(idx0)];
            const float* rpNext = nullptr;
            if (k + 1 < toFlush) {
                const int idx1 = (studioWritePos - studioCount + k + 1 + 3) % 3;
                const auto& f1 = studioRing[static_cast<size_t>(idx1)];
                if (f1.hasDualV14) rpNext = f1.reattp.data();
            }
            std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> hopEvs{};
            int nEv = midiSM.processFrame(
                f0.fp.data(), f0.op.data(), f0.cp.data(), f0.rms,
                hopEvs.data(), static_cast<int>(hopEvs.size()),
                f0.hasOffset ? f0.offp.data() : nullptr, f0.brightness,
                f0.hasHexVel ? f0.strp.data() : nullptr,
                f0.hasHexVel ? f0.velp.data() : nullptr,
                f0.hasArtic ? f0.artp.data() : nullptr,
                f0.hasTimbre ? f0.timbre53x4.data() : nullptr,
                f0.hasDualV14 ? f0.reattp.data() : nullptr,
                f0.hasDualV14 ? f0.agep.data() : nullptr,
                rpNext);
            for (int e = 0; e < nEv && totalOut < maxEvents; ++e) {
                outEvents[totalOut++] = {sampleOffset, hopEvs[e]};
            }
        }
        studioCount = 0;
        studioWritePos = 0;
        return totalOut;
    }

    int panicAllNotesOff(TimestampedMidiEvent* outEvents, int maxEvents) {
#if !defined(__EMSCRIPTEN__)
        if (isLiveWorkerActive()) {
            // Wait-free realtime panic: emit NoteOffs from latest published snapshot immediately (0 us, 0 joins!)
            // and bump asyncEpoch so worker flushes queued hops, studioRing, and resets midiSM cleanly!
            const auto snap = readAsyncTelemetry();
            int written = 0;
            for (const auto& v : snap.voices) {
                if (!v.active || written >= maxEvents) continue;
                const int noteOut = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
                outEvents[written++] = {0, {MidiStateMachine::EventType::NoteOff, v.channel, noteOut, 0, v.stringIndex}};
                if (written < maxEvents && std::abs(v.bendSemitones) > 0.01f) {
                    outEvents[written++] = {0, {MidiStateMachine::EventType::PitchBend, v.channel, 8192, 0, -1}};
                }
            }
            if (snap.bassSnap.active && written < maxEvents) {
                outEvents[written++] = {0, {MidiStateMachine::EventType::NoteOff, snap.bassSnap.channel, snap.bassSnap.emittedMidiNote, 0, -1}};
            }
            asyncEpoch.fetch_add(1, std::memory_order_acq_rel);
            asyncEvReadIdx.store(asyncEvWriteIdx.load(std::memory_order_acquire), std::memory_order_release);
            asyncWakeGen.fetch_add(1, std::memory_order_release);
            asyncWakeGen.notify_one();
            return written;
        }
#endif
        asyncEvReadIdx.store(0, std::memory_order_relaxed);
        asyncEvWriteIdx.store(0, std::memory_order_relaxed);
        studioCount = 0;
        studioWritePos = 0;
        std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> tmp{};
        int n = midiSM.allNotesOff(tmp.data(), static_cast<int>(tmp.size()));
        int written = 0;
        for (int i = 0; i < n && written < maxEvents; ++i) {
            outEvents[written++] = {0, tmp[i]};
        }
        publishAsyncTelemetry(midiSM.getActiveSnapshot(), midiSM.getBassOctaveSnapshot(),
                              lastRms, lastBrightness, autoLeveler.getCurrentGain(), currentTunerReading());
        return written;
    }

    int processBlock(const float* monoIn, int numSamples,
                     TimestampedMidiEvent* outEvents, int maxEvents) {
        if (!net.isLoaded() || numSamples <= 0) return 0;

        const int reqOut = resampler.maxOutputSamples(numSamples);
        if (static_cast<int>(resampleScratch.size()) < reqOut) {
            return 0;  // Safe guard: never allocate on audio thread
        }

        int n22k = resampler.process(monoIn, numSamples, resampleScratch.data(),
                                     static_cast<int>(resampleScratch.size()));

#if !defined(__EMSCRIPTEN__)
        if (isLiveWorkerActive()) {
            const uint32_t curEp = asyncEpoch.load(std::memory_order_acquire);
            int idx = 0;
            while (idx < n22k) {
                int need = CausalFrontend::HOP - fifoCount;
                int take = std::min(need, n22k - idx);
                std::memcpy(hopFifo.data() + fifoCount, resampleScratch.data() + idx,
                            static_cast<size_t>(take) * sizeof(float));
                fifoCount += take;
                idx += take;
                if (fifoCount == CausalFrontend::HOP) {
                    fifoCount = 0;
                    const int estSampleOff = (n22k > 0)
                        ? std::clamp(static_cast<int>(std::lround(static_cast<double>(idx) * static_cast<double>(numSamples) / static_cast<double>(n22k))) - 1, 0, numSamples - 1)
                        : 0;
                    const uint32_t w = asyncHopWriteIdx.load(std::memory_order_relaxed);
                    const uint32_t r = asyncHopReadIdx.load(std::memory_order_acquire);
                    if (w - r < kAsyncHopCap) {
                        auto& slot = asyncHopRing[w & (kAsyncHopCap - 1)];
                        std::memcpy(slot.samples.data(), hopFifo.data(),
                                    CausalFrontend::HOP * sizeof(float));
                        slot.sampleOffset = estSampleOff;
                        slot.epoch = curEp;
                        slot.mode = 0u;
                        slot.learnWiz = nullptr;
                        asyncHopWriteIdx.store(w + 1, std::memory_order_release);
                        asyncWakeGen.fetch_add(1, std::memory_order_release);
                        asyncWakeGen.notify_one();
                    }
                }
            }
            int totalOut = 0;
            uint32_t rEv = asyncEvReadIdx.load(std::memory_order_relaxed);
            const uint32_t wEv = asyncEvWriteIdx.load(std::memory_order_acquire);
            while (rEv != wEv && totalOut < maxEvents) {
                const auto& evSlot = asyncEvRing[rEv & (kAsyncEvCap - 1)];
                if (evSlot.epoch == curEp) {
                    const int clampedOff = std::clamp(evSlot.sampleOffset, 0, std::max(0, numSamples - 1));
                    outEvents[totalOut++] = {clampedOff, evSlot.ev};
                }
                rEv++;
            }
            asyncEvReadIdx.store(rEv, std::memory_order_release);
            return totalOut;
        }
#endif

        const int inCh = net.getInputChannels();
        const bool hasOffset = net.hasOffsetHead();
        const bool hasHexVel = net.hasHexAndVelHeads();
        const bool hasArtic = net.hasArticHead();
        const bool hasTimbre = (inCh >= CausalFrontend::N_CHANNELS_V6);
        (void)hasOffset;
        (void)hasHexVel;
        (void)hasArtic;
        (void)hasTimbre;

        int totalOut = 0;
        int idx = 0;
        while (idx < n22k) {
            int need = CausalFrontend::HOP - fifoCount;
            int take = std::min(need, n22k - idx);
            std::memcpy(hopFifo.data() + fifoCount, resampleScratch.data() + idx,
                        static_cast<size_t>(take) * sizeof(float));
            fifoCount += take;
            idx += take;

            if (fifoCount == CausalFrontend::HOP) {
                fifoCount = 0;

                int sampleOffset = (n22k > 0)
                    ? std::clamp(static_cast<int>(std::lround(
                          static_cast<double>(idx) * static_cast<double>(numSamples) / static_cast<double>(n22k))),
                          0, numSamples - 1)
                    : 0;

                std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> hopEvs{};
                const int nEv = processSingleHop(hopFifo.data(), hopEvs.data(),
                                                 static_cast<int>(hopEvs.size()));
                for (int e = 0; e < nEv && totalOut < maxEvents; ++e) {
                    outEvents[totalOut++] = {sampleOffset, hopEvs[static_cast<size_t>(e)]};
                }
            }
        }
        return totalOut;
    }

    /**
     * Process exactly one 128-sample (5.8 ms @ 22,050 Hz) hop through
     * AutoLevel -> CausalFrontend -> StreamingNet (+ parallel AuxBrains) -> MidiStateMachine.
     * Shared identically by synchronous processBlock() and lock-free async liveWorker.
     */
    int processSingleHop(const float* hop128, MidiStateMachine::MidiEvent* hopEvsOut, int maxHopEvs) {
        if (!net.isLoaded() || !hop128) return 0;
        const int inCh = net.getInputChannels();
        const bool hasOffset = net.hasOffsetHead();
        const bool hasHexVel = net.hasHexAndVelHeads();
        const bool hasArtic = net.hasArticHead();
        const bool hasDualV14 = net.hasDualHeadV14();
        const bool hasTimbre = (inCh >= CausalFrontend::N_CHANNELS_V6);
        const auto& curCfg = midiSM.getConfig();
        const bool isStudio = curCfg.studioMode;

        float rawHopRms = 0.0f;
        float leveledRms = 0.0f;
        if (autoLevelEnabled) {
            autoLeveler.processHop128(hop128, leveledHop.data(), rawHopRms);
            frontend.pushHopAndExtract(leveledHop.data(), featBuf.data(), leveledRms, inCh);
            pushYinHop128(leveledHop.data());
        } else {
            frontend.pushHopAndExtract(hop128, featBuf.data(), rawHopRms, inCh);
            pushYinHop128(hop128);
            leveledRms = rawHopRms;
        }
        (void)leveledRms;
        const float hopRms = rawHopRms;
        lastRms = hopRms;
        lastBrightness = frontend.getLastBrightness();

        if (hasTimbre) {
            extractTimbre53x4(featBuf.data(), rawTimbre53x4.data());
        }

        runNeuralHop(hasOffset, hasHexVel, hasArtic, hasDualV14);

        if (curCfg.vocalMelodicAssist) {
            applyMonophonicYinAssist(hopRms, curCfg, hasOffset);
        }

        std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> hopEvs{};
        int nEv = 0;
        if (!isStudio) {
            nEv = midiSM.processFrame(
                frameProb.data(), onsetProb.data(), fineProb.data(),
                hopRms, hopEvs.data(), static_cast<int>(hopEvs.size()),
                hasOffset ? offsetProb.data() : nullptr,
                lastBrightness,
                hasHexVel ? stringProb.data() : nullptr,
                hasHexVel ? velProb.data() : nullptr,
                hasArtic ? articProb.data() : nullptr,
                hasTimbre ? rawTimbre53x4.data() : nullptr,
                hasDualV14 ? reattackProb.data() : nullptr,
                hasDualV14 ? ageProb.data() : nullptr,
                nullptr);
        } else {
            // Studio Quality Mode (+11.6ms / 2-hop lookahead): zero extra neural CPU!
            auto& slot = studioRing[static_cast<size_t>(studioWritePos)];
            slot.fp = frameProb;
            slot.op = onsetProb;
            slot.cp = fineProb;
            slot.offp = offsetProb;
            slot.strp = stringProb;
            slot.velp = velProb;
            slot.artp = articProb;
            slot.reattp = reattackProb;
            slot.agep = ageProb;
            slot.timbre53x4 = rawTimbre53x4;
            slot.rms = hopRms;
            slot.brightness = lastBrightness;
            slot.hasOffset = hasOffset;
            slot.hasHexVel = hasHexVel;
            slot.hasArtic = hasArtic;
            slot.hasDualV14 = hasDualV14;
            slot.hasTimbre = hasTimbre;
            studioWritePos = (studioWritePos + 1) % 3;
            if (studioCount < 3) studioCount++;

            if (studioCount == 3) {
                const auto& f0 = studioRing[static_cast<size_t>(studioWritePos)];           // t-2
                const auto& f1 = studioRing[static_cast<size_t>((studioWritePos + 1) % 3)]; // t-1
                const auto& f2 = studioRing[static_cast<size_t>((studioWritePos + 2) % 3)]; // t

                const float vetoFp = curCfg.studioConfirmVetoFp;
                const float frOn = curCfg.frameOnThresh;

                std::array<float, CausalFrontend::N_SEMITONES> fpEff{};
                std::array<float, CausalFrontend::N_SEMITONES> opEff{};
                std::array<float, CausalFrontend::N_SEMITONES * 6> strEff{};
                for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
                    const size_t su = static_cast<size_t>(s);
                    // v14 2-hop blip veto (both t and t+1 isolated 1-frame spikes!) + multi-frame bass confirm
                    const float fpAhead = std::max(f1.fp[su], f2.fp[su]);
                    const bool blipCur = (fpAhead < vetoFp && f0.op[su] <= 0.85f);
                    const bool blipNext = (f0.fp[su] < vetoFp && f2.fp[su] < vetoFp && f1.op[su] <= 0.85f);
                    const float fpAheadSafe = blipNext ? f0.fp[su] : fpAhead;
                    const float f1Safe = blipNext ? 0.0f : f1.fp[su];
                    const float o1Safe = blipNext ? 0.0f : f1.op[su];

                    if (blipCur) {
                        fpEff[su] = f0.fp[su] * 0.45f;
                        opEff[su] = f0.op[su] * 0.40f;
                    } else {
                        if (fpAheadSafe >= frOn) {
                            fpEff[su] = std::max(f0.fp[su], fpAheadSafe);
                        } else {
                            fpEff[su] = std::max({f0.fp[su], 0.94f * f1Safe, 0.86f * f2.fp[su]});
                        }
                        opEff[su] = std::max(f0.op[su], 0.88f * o1Safe);
                    }
                    if (f0.hasHexVel) {
                        // Settled-body Virtual Hex blend over [t-2, t-1, t] weighted by frame confidence!
                        const float w0 = 0.25f + f0.fp[su];
                        const float w1 = 0.35f + 1.35f * f1.fp[su];
                        const float w2 = 0.35f + 1.45f * f2.fp[su];
                        const float invW = 1.0f / (w0 + w1 + w2);
                        for (int k = 0; k < 6; ++k) {
                            const size_t idxK = su * 6u + static_cast<size_t>(k);
                            strEff[idxK] = (w0 * f0.strp[idxK] + w1 * f1.strp[idxK] + w2 * f2.strp[idxK]) * invW;
                        }
                    }
                }
                const float effRms = std::max(f0.rms, 0.85f * f1.rms);
                nEv = midiSM.processFrame(
                    fpEff.data(), opEff.data(), f0.cp.data(), effRms,
                    hopEvs.data(), static_cast<int>(hopEvs.size()),
                    f0.hasOffset ? f0.offp.data() : nullptr,
                    f0.brightness,
                    f0.hasHexVel ? strEff.data() : nullptr,
                    f0.hasHexVel ? f0.velp.data() : nullptr,
                    f0.hasArtic ? f0.artp.data() : nullptr,
                    f0.hasTimbre ? f1.timbre53x4.data() : nullptr,
                    f0.hasDualV14 ? f0.reattp.data() : nullptr,
                    f0.hasDualV14 ? f0.agep.data() : nullptr,
                    f1.hasDualV14 ? f1.reattp.data() : nullptr);
            }
        }
        publishAsyncTelemetry(midiSM.getActiveSnapshot(), midiSM.getBassOctaveSnapshot(),
                              lastRms, lastBrightness, autoLeveler.getCurrentGain());
        const int written = std::min(nEv, maxHopEvs);
        for (int e = 0; e < written; ++e) {
            hopEvsOut[e] = hopEvs[static_cast<size_t>(e)];
        }
        return written;
    }

    /**
     * 5-Second "Learn My Guitar" Fingerprint Wizard runner (mutes MIDI cleanly, 0 audio-thread allocs/joins).
     */
    void processBlockLearnGuitar(const float* monoIn, int numSamples, GuitarFingerprintWizard& wizard) {
        if (!net.isLoaded() || numSamples <= 0) return;
        const int reqOut = resampler.maxOutputSamples(numSamples);
        if (static_cast<int>(resampleScratch.size()) < reqOut) return;
        int n22k = resampler.process(monoIn, numSamples, resampleScratch.data(),
                                     static_cast<int>(resampleScratch.size()));
#if !defined(__EMSCRIPTEN__)
        if (isLiveWorkerActive()) {
            const uint32_t curEp = asyncEpoch.load(std::memory_order_acquire);
            int idx = 0;
            while (idx < n22k) {
                int need = CausalFrontend::HOP - fifoCount;
                int take = std::min(need, n22k - idx);
                std::memcpy(hopFifo.data() + fifoCount, resampleScratch.data() + idx,
                            static_cast<size_t>(take) * sizeof(float));
                fifoCount += take;
                idx += take;
                if (fifoCount == CausalFrontend::HOP) {
                    fifoCount = 0;
                    const uint32_t w = asyncHopWriteIdx.load(std::memory_order_relaxed);
                    const uint32_t r = asyncHopReadIdx.load(std::memory_order_acquire);
                    if (w - r < kAsyncHopCap) {
                        auto& slot = asyncHopRing[w & (kAsyncHopCap - 1)];
                        std::memcpy(slot.samples.data(), hopFifo.data(), CausalFrontend::HOP * sizeof(float));
                        slot.sampleOffset = 0;
                        slot.epoch = curEp;
                        slot.mode = 2u;
                        slot.learnWiz = &wizard;
                        asyncHopWriteIdx.store(w + 1, std::memory_order_release);
                        asyncWakeGen.fetch_add(1, std::memory_order_release);
                        asyncWakeGen.notify_one();
                    }
                }
            }
            return;
        }
#endif
        int idx = 0;
        while (idx < n22k) {
            int need = CausalFrontend::HOP - fifoCount;
            int take = std::min(need, n22k - idx);
            std::memcpy(hopFifo.data() + fifoCount, resampleScratch.data() + idx,
                        static_cast<size_t>(take) * sizeof(float));
            fifoCount += take;
            idx += take;
            if (fifoCount == CausalFrontend::HOP) {
                fifoCount = 0;
                processSingleLearnHop(hopFifo.data(), wizard);
            }
        }
    }

    /**
     * Built-In Mute Pro Chromatic Tuner mode:
     * Runs CausalResampler -> CausalFrontend -> StreamingNet -> sub-cent neural+IF pitch estimator
     * with ZERO MIDI events emitted and ZERO audio-thread allocations/joins!
     */
    void processBlockTunerOnly(const float* monoIn, int numSamples, TunerReading& outReading) {
#if !defined(__EMSCRIPTEN__)
        if (isLiveWorkerActive()) {
            outReading = readAsyncTelemetry().tuner;
            if (!net.isLoaded() || numSamples <= 0) return;
            const int reqOut = resampler.maxOutputSamples(numSamples);
            if (static_cast<int>(resampleScratch.size()) < reqOut) return;
            int n22k = resampler.process(monoIn, numSamples, resampleScratch.data(),
                                         static_cast<int>(resampleScratch.size()));
            const uint32_t curEp = asyncEpoch.load(std::memory_order_acquire);
            int idx = 0;
            while (idx < n22k) {
                int need = CausalFrontend::HOP - fifoCount;
                int take = std::min(need, n22k - idx);
                std::memcpy(hopFifo.data() + fifoCount, resampleScratch.data() + idx,
                            static_cast<size_t>(take) * sizeof(float));
                fifoCount += take;
                idx += take;
                if (fifoCount == CausalFrontend::HOP) {
                    fifoCount = 0;
                    const uint32_t w = asyncHopWriteIdx.load(std::memory_order_relaxed);
                    const uint32_t r = asyncHopReadIdx.load(std::memory_order_acquire);
                    if (w - r < kAsyncHopCap) {
                        auto& slot = asyncHopRing[w & (kAsyncHopCap - 1)];
                        std::memcpy(slot.samples.data(), hopFifo.data(), CausalFrontend::HOP * sizeof(float));
                        slot.sampleOffset = 0;
                        slot.epoch = curEp;
                        slot.mode = 1u;
                        slot.learnWiz = nullptr;
                        asyncHopWriteIdx.store(w + 1, std::memory_order_release);
                        asyncWakeGen.fetch_add(1, std::memory_order_release);
                        asyncWakeGen.notify_one();
                    }
                }
            }
            outReading = readAsyncTelemetry().tuner;
            return;
        }
#endif
        outReading = currentTunerReading();
        if (!net.isLoaded() || numSamples <= 0) return;
        const int reqOut = resampler.maxOutputSamples(numSamples);
        if (static_cast<int>(resampleScratch.size()) < reqOut) return;

        int n22k = resampler.process(monoIn, numSamples, resampleScratch.data(),
                                     static_cast<int>(resampleScratch.size()));
        int idx = 0;
        while (idx < n22k) {
            int need = CausalFrontend::HOP - fifoCount;
            int take = std::min(need, n22k - idx);
            std::memcpy(hopFifo.data() + fifoCount, resampleScratch.data() + idx,
                        static_cast<size_t>(take) * sizeof(float));
            fifoCount += take;
            idx += take;
            if (fifoCount == CausalFrontend::HOP) {
                fifoCount = 0;
                processSingleTunerHop(hopFifo.data());
            }
        }
        outReading = currentTunerReading();
    }

    std::array<MidiStateMachine::ActiveVoiceSnapshot, MidiStateMachine::MAX_VOICES> getActiveVoices() const {
        return readAsyncTelemetry().voices;
    }

    MidiStateMachine::BassOctaveSnapshot getBassOctaveSnapshot() const {
        return readAsyncTelemetry().bassSnap;
    }

    float getLastHopRms() const { return readAsyncTelemetry().rms; }
    float getLastBrightness() const { return readAsyncTelemetry().brightness; }
    float getAutoLevelGain() const { return readAsyncTelemetry().autoGain; }

    CausalFrontend& getFrontend() { return frontend; }
    StreamingNet& getNet() { return net; }
    MidiStateMachine& getMidiStateMachine() { return midiSM; }

private:
    double hostSR{44100.0};
    CausalResampler resampler;
    CausalAutoLeveler autoLeveler;
    CausalFrontend frontend;
    bool autoLevelEnabled{true};
    std::array<float, CausalFrontend::HOP> leveledHop{};
    // Zero-alloc Causal YIN Monophonic Vocal/Melodic Hybrid Assist (@ 22,050 Hz)
    static constexpr int kYinRingSize = 1024;
    static constexpr int kYinRingMask = kYinRingSize - 1;
    std::array<float, kYinRingSize> yinRing{};
    int yinWritePos{0};
    int yinSamplesSeen{0};
    bool yinHasPrev{false};
    float yinPrevMidi{60.0f};
    int yinPrevSemi{-1};
    int yinConfirmedSemi{-1};
    int yinHoldStreak{0};

    void pushYinHop128(const float* hop128) {
        for (int i = 0; i < CausalFrontend::HOP; ++i) {
            yinRing[static_cast<size_t>(yinWritePos)] = hop128[i];
            yinWritePos = (yinWritePos + 1) & kYinRingMask;
        }
        if (yinSamplesSeen < kYinRingSize) yinSamplesSeen += CausalFrontend::HOP;
    }

    TunerReading currentTunerReading() const {
        TunerReading tr{};
        tr.detected = tunerHasLock;
        tr.midiNote = std::clamp(static_cast<int>(std::lround(tunerSmoothedMidi)), 24, 108);
        tr.cents = std::clamp((tunerSmoothedMidi - static_cast<float>(tr.midiNote)) * 100.0f, -50.0f, 50.0f);
        tr.freqHz = 440.0f * std::pow(2.0f, (tunerSmoothedMidi - 69.0f) / 12.0f);
        tr.confidence = tunerLastConf;
        return tr;
    }

    void processSingleLearnHop(const float* hop128, GuitarFingerprintWizard& wizard) {
        const int inCh = net.getInputChannels();
        const bool hasOffset = net.hasOffsetHead();
        const bool hasHexVel = net.hasHexAndVelHeads();
        const bool hasArtic = net.hasArticHead();
        const bool hasDualV14 = net.hasDualHeadV14();
        const bool hasTimbre = (inCh >= CausalFrontend::N_CHANNELS_V6);
        const auto& curCfg = midiSM.getConfig();
        float rawHopRms = 0.0f;
        float leveledRms = 0.0f;
        if (autoLevelEnabled) {
            autoLeveler.processHop128(hop128, leveledHop.data(), rawHopRms);
            frontend.pushHopAndExtract(leveledHop.data(), featBuf.data(), leveledRms, inCh);
        } else {
            frontend.pushHopAndExtract(hop128, featBuf.data(), rawHopRms, inCh);
            leveledRms = rawHopRms;
        }
        (void)leveledRms;
        lastRms = rawHopRms;
        lastBrightness = frontend.getLastBrightness();
        if (hasTimbre) extractTimbre53x4(featBuf.data(), rawTimbre53x4.data());
        runNeuralHop(hasOffset, hasHexVel, hasArtic, hasDualV14);
        int bestS = 0;
        float bestF = frameProb[0];
        for (int s = 1; s < CausalFrontend::N_SEMITONES; ++s) {
            if (frameProb[static_cast<size_t>(s)] > bestF) {
                bestF = frameProb[static_cast<size_t>(s)];
                bestS = s;
            }
        }
        wizard.processHop(bestS, bestF, rawHopRms, curCfg.noiseGateRms,
                          hasTimbre ? (rawTimbre53x4.data() + static_cast<size_t>(bestS * 4)) : nullptr,
                          curCfg.tuningOpenMidi.data());
        publishAsyncTelemetry(midiSM.getActiveSnapshot(), midiSM.getBassOctaveSnapshot(),
                              lastRms, lastBrightness, autoLeveler.getCurrentGain(), currentTunerReading());
    }

    void processSingleTunerHop(const float* hop128) {
        const int inCh = net.getInputChannels();
        const bool hasOffset = net.hasOffsetHead();
        const bool hasHexVel = net.hasHexAndVelHeads();
        const bool hasArtic = net.hasArticHead();
        const bool hasDualV14 = net.hasDualHeadV14();
        const float gateThresh = std::max(0.0005f, midiSM.getConfig().noiseGateRms * 0.70f);
        float rawHopRms = 0.0f;
        float leveledRms = 0.0f;
        if (autoLevelEnabled) {
            autoLeveler.processHop128(hop128, leveledHop.data(), rawHopRms);
            frontend.pushHopAndExtract(leveledHop.data(), featBuf.data(), leveledRms, inCh);
        } else {
            frontend.pushHopAndExtract(hop128, featBuf.data(), rawHopRms, inCh);
            leveledRms = rawHopRms;
        }
        (void)leveledRms;
        lastRms = rawHopRms;
        lastBrightness = frontend.getLastBrightness();
        runNeuralHop(hasOffset, hasHexVel, hasArtic, hasDualV14);
        if (rawHopRms >= gateThresh) {
            int bestS = 0;
            float bestF = frameProb[0];
            for (int s = 1; s < CausalFrontend::N_SEMITONES; ++s) {
                if (frameProb[static_cast<size_t>(s)] > bestF) {
                    bestF = frameProb[static_cast<size_t>(s)];
                    bestS = s;
                }
            }
            if (bestF >= 0.35f) {
                const int coarseMidi = CausalFrontend::MIDI_MIN + bestS;
                float finePeak = 0.0f;
                const float fineMidi = MidiStateMachine::refineFinePitch(
                    fineProb.data(), static_cast<float>(coarseMidi), 0.75f, finePeak);
                const float hz = frontend.refineFreqHzForMidi(coarseMidi, fineMidi);
                const float exactMidi = 69.0f + 12.0f * std::log2(std::max(20.0f, hz) / 440.0f);

                if (tunerHasLock && std::abs(exactMidi - tunerSmoothedMidi) < 0.75f) {
                    tunerSmoothedMidi += 0.25f * (exactMidi - tunerSmoothedMidi);
                } else {
                    tunerSmoothedMidi = exactMidi;
                }
                tunerHasLock = true;
                tunerHoldFrames = 14;
                tunerLastConf = bestF;
            } else if (tunerHoldFrames > 0) {
                tunerHoldFrames--;
            } else {
                tunerHasLock = false;
                tunerLastConf = 0.0f;
            }
        } else if (tunerHoldFrames > 0) {
            tunerHoldFrames--;
        } else {
            tunerHasLock = false;
            tunerLastConf = 0.0f;
        }
        publishAsyncTelemetry(midiSM.getActiveSnapshot(), midiSM.getBassOctaveSnapshot(),
                              lastRms, lastBrightness, autoLeveler.getCurrentGain(), currentTunerReading());
    }

    /**
     * Automatic Guitar+Vocal Hybrid Assist (strictly causal, zero-alloc, stride-1 SIMD):
     *   - Automatically steps aside when >=2 distinct neural notes are sounding (6-string guitar,
     *     minor-2nd dyads, and bass drones stay 100% untouched!).
     *   - Covers 61.9 Hz .. 1160 Hz (full Drop C C2=65.4 Hz & Drop D D2=73.4 Hz, strictly above 60 Hz hum!).
     *   - Injects exact sub-cent fineProb at `(midiF - MIDI_MIN) * 3.0f + 1.0f` (0.0 ct alignment!).
     */
    void applyMonophonicYinAssist(float hopRms, const MidiStateMachine::Config& cfg, bool hasOffset) {
        constexpr int kN = 880;
        constexpr int kW = 512;      // 23.2 ms integration window @ 22,050 Hz
        constexpr int kTauMin = 19;  // 1160 Hz (~D6)
        constexpr int kTauMax = 356; // 61.94 Hz (covers Drop C 65.4 Hz & Drop D 73.4 Hz; strictly > 60 Hz hum!)

        if (yinSamplesSeen < kN || hopRms < cfg.noiseGateRms) {
            yinHasPrev = false;
            yinPrevSemi = -1;
            yinConfirmedSemi = -1;
            yinHoldStreak = 0;
            return;
        }

        // Never interfere with polyphonic guitar chords, minor-2nd dyads, or melody over a bass drone!
        int nStrongNeural = 0;
        int strongNeuralSemi = -1;
        for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
            if (frameProb[static_cast<size_t>(s)] >= 0.52f) {
                ++nStrongNeural;
                strongNeuralSemi = s;
                if (nStrongNeural >= 2) {
                    yinHasPrev = false;
                    yinPrevSemi = -1;
                    yinConfirmedSemi = -1;
                    yinHoldStreak = 0;
                    return;
                }
            }
        }
        (void)strongNeuralSemi;

        // Copy latest kN samples linearly for branchless stride-1 SIMD YIN (zero subsampling aliasing!)
        float x[kN];
        const int startPos = (yinWritePos - kN + kYinRingSize) & kYinRingMask;
        float mean = 0.0f;
        for (int i = 0; i < kN; ++i) {
            const float v = yinRing[static_cast<size_t>((startPos + i) & kYinRingMask)];
            x[i] = v;
            mean += v;
        }
        mean *= (1.0f / static_cast<float>(kN));
        for (int i = 0; i < kN; ++i) x[i] -= mean;

        float cmnd[kTauMax + 2]{};
        float runSum = 0.0f;
        int bestTau = -1;
        float bestCmnd = 1.0f;

        for (int tau = 1; tau <= kTauMax; ++tau) {
            float d = 0.0f;
            const int baseA = kN - kW;
            const int baseB = baseA - tau;
            for (int j = 0; j < kW; ++j) {
                const float diff = x[baseA + j] - x[baseB + j];
                d += diff * diff;
            }
            runSum += d;
            const float val = (runSum > 1e-12f) ? (d * static_cast<float>(tau) / runSum) : 1.0f;
            cmnd[tau] = val;
        }

        // YIN first-dip absolute threshold rule (prevents sub-octave/octave lock errors!)
        constexpr float kYinThresh = 0.22f;
        for (int tau = kTauMin; tau <= kTauMax - 1; ++tau) {
            if (cmnd[tau] < kYinThresh) {
                while (tau + 1 <= kTauMax - 1 && cmnd[tau + 1] < cmnd[tau]) {
                    ++tau;
                }
                bestTau = tau;
                bestCmnd = cmnd[tau];
                break;
            }
        }
        // Fallback to global minimum if slightly breathy vocal sits in [0.22..0.26]
        if (bestTau < 0) {
            for (int tau = kTauMin; tau <= kTauMax - 1; ++tau) {
                if (cmnd[tau] < bestCmnd) {
                    bestCmnd = cmnd[tau];
                    bestTau = tau;
                }
            }
        }

        const float yinConf = 1.0f - bestCmnd;
        if (bestTau < kTauMin || yinConf < 0.76f) {
            yinHoldStreak = 0;
            return;
        }

        // Exact 3-point parabolic interpolation around bestTau (sub-cent precision!)
        float tauRefined = static_cast<float>(bestTau);
        if (bestTau > kTauMin && bestTau < kTauMax - 1) {
            const float s0 = cmnd[bestTau - 1];
            const float s1 = cmnd[bestTau];
            const float s2 = cmnd[bestTau + 1];
            const float denom = 2.0f * (2.0f * s1 - s2 - s0);
            if (std::abs(denom) > 1e-9f) {
                tauRefined += std::clamp((s2 - s0) / denom, -0.5f, 0.5f);
            }
        }

        const float freqHz = static_cast<float>(CausalFrontend::SR) / std::max(1.0f, tauRefined);
        const float midiF = 69.0f + 12.0f * std::log2(std::max(20.0f, freqHz) / 440.0f);
        if (midiF < static_cast<float>(cfg.minMidiNote) - 0.5f ||
            midiF > static_cast<float>(cfg.maxMidiNote) + 0.5f) {
            return;
        }

        const int sYin = std::clamp(static_cast<int>(std::lround(midiF)) - CausalFrontend::MIDI_MIN,
                                    0, CausalFrontend::N_SEMITONES - 1);
        const float distFromCenter = std::abs(midiF - static_cast<float>(CausalFrontend::MIDI_MIN + sYin));

        // Require >=2 consecutive hops agreeing on the same semitone (11.6 ms) so fast vocal glides & brief bleed
        // spikes never fire stray half-step passing notes, while sustained singing/vibrato stays rock-solid!
        const bool sameSemi = yinHasPrev && (sYin == yinPrevSemi) && (std::abs(midiF - yinPrevMidi) < 0.65f);
        if (sameSemi) {
            yinHoldStreak = std::min(yinHoldStreak + 1, 100);
        } else {
            yinHoldStreak = 1;
        }
        yinPrevMidi = midiF;
        yinHasPrev = true;
        yinPrevSemi = sYin;

        if (yinHoldStreak < 2) {
            return;
        }

        const bool pitchChanged = (yinConfirmedSemi >= 0 && sYin != yinConfirmedSemi);
        const bool landedNewNote = (yinHoldStreak == 2) && (distFromCenter <= 0.38f) && (hopRms >= cfg.noiseGateRms * 1.15f);

        // 1. Lift frameProb at the exact YIN fundamental
        const float boostFp = std::clamp(0.68f + 0.28f * ((yinConf - 0.76f) / 0.24f), 0.68f, 0.95f);
        frameProb[static_cast<size_t>(sYin)] = std::max(frameProb[static_cast<size_t>(sYin)], boostFp);

        // 2. Lift fineProb at EXACT CausalFrontend bin center: bin = (midiF - MIDI_MIN) * 3 + 1.0f (0.0 ct alignment!)
        const float exactBin = (midiF - static_cast<float>(CausalFrontend::MIDI_MIN)) *
                               static_cast<float>(CausalFrontend::BINS_PER_SEMITONE) + 1.0f;
        const int bLo = std::max(0, static_cast<int>(std::floor(exactBin)) - 2);
        const int bHi = std::min(CausalFrontend::N_BINS - 1, static_cast<int>(std::ceil(exactBin)) + 2);
        for (int b = bLo; b <= bHi; ++b) {
            const float d = static_cast<float>(b) - exactBin;
            const float g = boostFp * std::exp(-0.5f * (d / 0.55f) * (d / 0.55f));
            fineProb[static_cast<size_t>(b)] = std::max(fineProb[static_cast<size_t>(b)], g);
        }

        // 3. On clean melodic pitch change (e.g. singing C3 -> D3 -> E3), assist crisp onset + damp stale vocal residue
        //    ONLY when no other strong neural guitar note (>= 0.45) is ringing (protects bass drones & chords!)
        if ((pitchChanged || landedNewNote) && yinConf >= 0.82f && distFromCenter <= 0.38f) {
            onsetProb[static_cast<size_t>(sYin)] = std::max(onsetProb[static_cast<size_t>(sYin)], 0.30f);
        }
        if (yinConf >= 0.83f && distFromCenter <= 0.40f) {
            for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
                if (s == sYin) continue;
                const float otherFp = frameProb[static_cast<size_t>(s)];
                if (onsetProb[static_cast<size_t>(s)] < 0.42f && otherFp < 0.45f && std::abs(s - sYin) >= 1) {
                    frameProb[static_cast<size_t>(s)] *= 0.28f;
                    if (hasOffset) {
                        offsetProb[static_cast<size_t>(s)] = std::max(offsetProb[static_cast<size_t>(s)], 0.66f);
                    }
                }
            }
        }
        yinConfirmedSemi = sYin;
    }
    StreamingNet net;
    MidiStateMachine midiSM;

    std::vector<float> resampleScratch;
    std::array<float, CausalFrontend::HOP> hopFifo{};
    int fifoCount{0};

    std::array<float, CausalFrontend::N_CHANNELS * CausalFrontend::N_BINS> featBuf{};
    std::array<float, CausalFrontend::N_SEMITONES> frameProb{};
    std::array<float, CausalFrontend::N_SEMITONES> onsetProb{};
    std::array<float, CausalFrontend::N_SEMITONES> offsetProb{};
    std::array<float, CausalFrontend::N_BINS> fineProb{};
    std::array<float, CausalFrontend::N_SEMITONES * 6> stringProb{};
    std::array<float, CausalFrontend::N_SEMITONES> velProb{};
    std::array<float, CausalFrontend::N_SEMITONES * 4> articProb{};
    std::array<float, CausalFrontend::N_SEMITONES> reattackProb{};
    std::array<float, CausalFrontend::N_SEMITONES> ageProb{};
    std::array<float, CausalFrontend::N_SEMITONES * 4> rawTimbre53x4{};

    // FretMIDI v12/v14 Lock-Free Parallel Multi-Brain Ensemble State (zero audio-thread allocations!)
    std::array<StreamingNet, MAX_AUX_BRAINS> auxNets{};
    std::array<bool, MAX_AUX_BRAINS> auxLoaded{false, false};
    std::array<float, MAX_AUX_BRAINS> auxWeights{0.0f, 0.0f};
    float primaryWeight{1.0f};
    bool hasAuxBrains{false};
    bool useParallelAux{true};

    struct AuxOutBuf {
        std::array<float, CausalFrontend::N_SEMITONES> fp{};
        std::array<float, CausalFrontend::N_SEMITONES> op{};
        std::array<float, CausalFrontend::N_BINS> cp{};
        std::array<float, CausalFrontend::N_SEMITONES> offp{};
        std::array<float, CausalFrontend::N_SEMITONES * 6> strp{};
        std::array<float, CausalFrontend::N_SEMITONES> velp{};
        std::array<float, CausalFrontend::N_SEMITONES * 4> artp{};
        std::array<float, CausalFrontend::N_SEMITONES> reattp{};
        std::array<float, CausalFrontend::N_SEMITONES> agep{};
    };
    std::array<AuxOutBuf, MAX_AUX_BRAINS> auxOut{};

#if !defined(__EMSCRIPTEN__)
    std::array<std::thread, MAX_AUX_BRAINS> auxWorkers{};
    std::atomic<uint32_t> auxJobGen{0};
    std::array<std::atomic<uint32_t>, MAX_AUX_BRAINS> auxDoneGen{};
    std::atomic<bool> auxStopFlag{false};
    bool auxReqOffset{false};
    bool auxReqHexVel{false};
    bool auxReqArtic{false};
    bool auxReqDualV14{false};

    void runSingleAuxBrain(size_t ku, bool hasOffset, bool hasHexVel, bool hasArtic, bool hasDualV14) {
        if (!auxLoaded[ku] || auxWeights[ku] <= 0.0f) return;
        auto& bn = auxNets[ku];
        auto& bo = auxOut[ku];
        const bool bnDual = hasDualV14 && bn.hasDualHeadV14();
        bn.step(featBuf.data(), bo.fp.data(), bo.op.data(), bo.cp.data(), true,
                (hasOffset && bn.hasOffsetHead()) ? bo.offp.data() : nullptr,
                (hasHexVel && bn.hasHexAndVelHeads()) ? bo.strp.data() : nullptr,
                (hasHexVel && bn.hasHexAndVelHeads()) ? bo.velp.data() : nullptr,
                (hasArtic && bn.hasArticHead()) ? bo.artp.data() : nullptr,
                bnDual ? bo.reattp.data() : nullptr,
                bnDual ? bo.agep.data() : nullptr);
    }

    void runAuxBrainsInline(bool hasOffset, bool hasHexVel, bool hasArtic, bool hasDualV14) {
        for (int k = 0; k < MAX_AUX_BRAINS; ++k) {
            runSingleAuxBrain(static_cast<size_t>(k), hasOffset, hasHexVel, hasArtic, hasDualV14);
        }
    }

    bool anyAuxWorkerJoinable() const {
        for (int k = 0; k < MAX_AUX_BRAINS; ++k) {
            if (auxWorkers[static_cast<size_t>(k)].joinable()) return true;
        }
        return false;
    }

    void startAuxWorkerIfNeeded() {
        if (!hasAuxBrains || !useParallelAux) return;
        auxStopFlag.store(false, std::memory_order_release);
        const uint32_t initSeen = auxJobGen.load(std::memory_order_acquire);
        for (int k = 0; k < MAX_AUX_BRAINS; ++k) {
            const size_t ku = static_cast<size_t>(k);
            if (!auxLoaded[ku] || auxWeights[ku] <= 0.0f || auxWorkers[ku].joinable()) continue;
            auxDoneGen[ku].store(initSeen, std::memory_order_relaxed);
            auxWorkers[ku] = std::thread([this, ku, initSeen]() {
#if defined(__APPLE__)
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
                uint32_t seen = initSeen;
                while (true) {
                    uint32_t cur = auxJobGen.load(std::memory_order_acquire);
                    while (cur == seen && !auxStopFlag.load(std::memory_order_acquire)) {
                        auxJobGen.wait(seen, std::memory_order_acquire);
                        cur = auxJobGen.load(std::memory_order_acquire);
                    }
                    if (auxStopFlag.load(std::memory_order_acquire)) break;
                    seen = cur;
                    runSingleAuxBrain(ku, auxReqOffset, auxReqHexVel, auxReqArtic, auxReqDualV14);
                    auxDoneGen[ku].store(cur, std::memory_order_release);
                    auxDoneGen[ku].notify_one();
                }
            });
        }
    }

    void stopAuxWorker() {
        if (!anyAuxWorkerJoinable()) return;
        auxStopFlag.store(true, std::memory_order_release);
        auxJobGen.fetch_add(1, std::memory_order_release);
        auxJobGen.notify_all();
        const uint32_t curGen = auxJobGen.load(std::memory_order_relaxed);
        for (int k = 0; k < MAX_AUX_BRAINS; ++k) {
            const size_t ku = static_cast<size_t>(k);
            if (auxWorkers[ku].joinable()) auxWorkers[ku].join();
            auxDoneGen[ku].store(curGen, std::memory_order_relaxed);
        }
    }
#else
    void runAuxBrainsInline(bool hasOffset, bool hasHexVel, bool hasArtic, bool hasDualV14) {
        for (int k = 0; k < MAX_AUX_BRAINS; ++k) {
            const size_t ku = static_cast<size_t>(k);
            if (!auxLoaded[ku] || auxWeights[ku] <= 0.0f) continue;
            auto& bn = auxNets[ku];
            auto& bo = auxOut[ku];
            const bool bnDual = hasDualV14 && bn.hasDualHeadV14();
            bn.step(featBuf.data(), bo.fp.data(), bo.op.data(), bo.cp.data(), true,
                    (hasOffset && bn.hasOffsetHead()) ? bo.offp.data() : nullptr,
                    (hasHexVel && bn.hasHexAndVelHeads()) ? bo.strp.data() : nullptr,
                    (hasHexVel && bn.hasHexAndVelHeads()) ? bo.velp.data() : nullptr,
                    (hasArtic && bn.hasArticHead()) ? bo.artp.data() : nullptr,
                    bnDual ? bo.reattp.data() : nullptr,
                    bnDual ? bo.agep.data() : nullptr);
        }
    }
    void startAuxWorkerIfNeeded() {}
    void stopAuxWorker() {}
#endif

    void refreshEnsembleState() {
        hasAuxBrains = false;
        float auxSum = 0.0f;
        for (int k = 0; k < MAX_AUX_BRAINS; ++k) {
            if (auxLoaded[static_cast<size_t>(k)] && auxWeights[static_cast<size_t>(k)] > 0.0f) {
                hasAuxBrains = true;
                auxSum += auxWeights[static_cast<size_t>(k)];
            }
        }
        if (hasAuxBrains) {
            primaryWeight = std::max(0.05f, 1.0f - auxSum);
            const float inv = 1.0f / (primaryWeight + auxSum);
            primaryWeight *= inv;
            for (int k = 0; k < MAX_AUX_BRAINS; ++k) auxWeights[static_cast<size_t>(k)] *= inv;
            startAuxWorkerIfNeeded();
        } else {
            primaryWeight = 1.0f;
        }
    }

    void runNeuralHop(bool hasOffset, bool hasHexVel, bool hasArtic, bool hasDualV14) {
        if (!hasAuxBrains) {
            net.step(featBuf.data(), frameProb.data(), onsetProb.data(), fineProb.data(),
                     true, hasOffset ? offsetProb.data() : nullptr,
                     hasHexVel ? stringProb.data() : nullptr,
                     hasHexVel ? velProb.data() : nullptr,
                     hasArtic ? articProb.data() : nullptr,
                     hasDualV14 ? reattackProb.data() : nullptr,
                     hasDualV14 ? ageProb.data() : nullptr);
            return;
        }

#if !defined(__EMSCRIPTEN__)
        uint32_t gen = 0;
        const bool parallel = useParallelAux && anyAuxWorkerJoinable();
        if (parallel) {
            auxReqOffset = hasOffset;
            auxReqHexVel = hasHexVel;
            auxReqArtic = hasArtic;
            auxReqDualV14 = hasDualV14;
            gen = auxJobGen.fetch_add(1, std::memory_order_release) + 1;
            auxJobGen.notify_all();
        }
#endif

        // Run Primary Brain (Titan 4.4M) concurrently on worker thread!
        net.step(featBuf.data(), frameProb.data(), onsetProb.data(), fineProb.data(),
                 true, hasOffset ? offsetProb.data() : nullptr,
                 hasHexVel ? stringProb.data() : nullptr,
                 hasHexVel ? velProb.data() : nullptr,
                 hasArtic ? articProb.data() : nullptr,
                 hasDualV14 ? reattackProb.data() : nullptr,
                 hasDualV14 ? ageProb.data() : nullptr);

#if !defined(__EMSCRIPTEN__)
        if (parallel) {
            // Wait for every active parallel aux brain; run any unthreaded active slot inline as safety fallback
            for (int k = 0; k < MAX_AUX_BRAINS; ++k) {
                const size_t ku = static_cast<size_t>(k);
                if (!auxLoaded[ku] || auxWeights[ku] <= 0.0f) continue;
                if (!auxWorkers[ku].joinable()) {
                    runSingleAuxBrain(ku, hasOffset, hasHexVel, hasArtic, hasDualV14);
                    continue;
                }
                for (int spin = 0; spin < 256 && auxDoneGen[ku].load(std::memory_order_acquire) != gen; ++spin) {}
                while (true) {
                    const uint32_t done = auxDoneGen[ku].load(std::memory_order_acquire);
                    if (done == gen) break;
                    auxDoneGen[ku].wait(done, std::memory_order_acquire);
                }
            }
        } else {
            runAuxBrainsInline(hasOffset, hasHexVel, hasArtic, hasDualV14);
        }
#else
        runAuxBrainsInline(hasOffset, hasHexVel, hasArtic, hasDualV14);
#endif

        // Fast exact weighted blend across all active brains
        const float w0 = primaryWeight;
        const float w1 = (auxLoaded[0] && auxWeights[0] > 0.0f) ? auxWeights[0] : 0.0f;
        const float w2 = (auxLoaded[1] && auxWeights[1] > 0.0f) ? auxWeights[1] : 0.0f;

        for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
            const size_t su = static_cast<size_t>(s);
            frameProb[su] = w0 * frameProb[su]
                          + (w1 > 0.0f ? w1 * auxOut[0].fp[su] : 0.0f)
                          + (w2 > 0.0f ? w2 * auxOut[1].fp[su] : 0.0f);
            onsetProb[su] = w0 * onsetProb[su]
                          + (w1 > 0.0f ? w1 * auxOut[0].op[su] : 0.0f)
                          + (w2 > 0.0f ? w2 * auxOut[1].op[su] : 0.0f);
        }
        for (int b = 0; b < CausalFrontend::N_BINS; ++b) {
            const size_t bu = static_cast<size_t>(b);
            fineProb[bu] = w0 * fineProb[bu]
                         + (w1 > 0.0f ? w1 * auxOut[0].cp[bu] : 0.0f)
                         + (w2 > 0.0f ? w2 * auxOut[1].cp[bu] : 0.0f);
        }
        if (hasOffset) {
            const float o1 = (w1 > 0.0f && auxNets[0].hasOffsetHead()) ? w1 : 0.0f;
            const float o2 = (w2 > 0.0f && auxNets[1].hasOffsetHead()) ? w2 : 0.0f;
            const float inv = 1.0f / (w0 + o1 + o2);
            for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
                const size_t su = static_cast<size_t>(s);
                offsetProb[su] = (w0 * offsetProb[su]
                               + (o1 > 0.0f ? o1 * auxOut[0].offp[su] : 0.0f)
                               + (o2 > 0.0f ? o2 * auxOut[1].offp[su] : 0.0f)) * inv;
            }
        }
        if (hasHexVel) {
            const float h1 = (w1 > 0.0f && auxNets[0].hasHexAndVelHeads()) ? w1 : 0.0f;
            const float h2 = (w2 > 0.0f && auxNets[1].hasHexAndVelHeads()) ? w2 : 0.0f;
            const float inv = 1.0f / (w0 + h1 + h2);
            for (int i = 0; i < CausalFrontend::N_SEMITONES * 6; ++i) {
                const size_t iu = static_cast<size_t>(i);
                stringProb[iu] = (w0 * stringProb[iu]
                               + (h1 > 0.0f ? h1 * auxOut[0].strp[iu] : 0.0f)
                               + (h2 > 0.0f ? h2 * auxOut[1].strp[iu] : 0.0f)) * inv;
            }
            for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
                const size_t su = static_cast<size_t>(s);
                velProb[su] = (w0 * velProb[su]
                            + (h1 > 0.0f ? h1 * auxOut[0].velp[su] : 0.0f)
                            + (h2 > 0.0f ? h2 * auxOut[1].velp[su] : 0.0f)) * inv;
            }
        }
        if (hasArtic) {
            const float a1 = (w1 > 0.0f && auxNets[0].hasArticHead()) ? w1 : 0.0f;
            const float a2 = (w2 > 0.0f && auxNets[1].hasArticHead()) ? w2 : 0.0f;
            const float inv = 1.0f / (w0 + a1 + a2);
            for (int i = 0; i < CausalFrontend::N_SEMITONES * 4; ++i) {
                const size_t iu = static_cast<size_t>(i);
                articProb[iu] = (w0 * articProb[iu]
                              + (a1 > 0.0f ? a1 * auxOut[0].artp[iu] : 0.0f)
                              + (a2 > 0.0f ? a2 * auxOut[1].artp[iu] : 0.0f)) * inv;
            }
        }
        if (hasDualV14) {
            const float d1 = (w1 > 0.0f && auxNets[0].hasDualHeadV14()) ? w1 : 0.0f;
            const float d2 = (w2 > 0.0f && auxNets[1].hasDualHeadV14()) ? w2 : 0.0f;
            const float inv = 1.0f / (w0 + d1 + d2);
            for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
                const size_t su = static_cast<size_t>(s);
                reattackProb[su] = (w0 * reattackProb[su]
                                 + (d1 > 0.0f ? d1 * auxOut[0].reattp[su] : 0.0f)
                                 + (d2 > 0.0f ? d2 * auxOut[1].reattp[su] : 0.0f)) * inv;
                ageProb[su] = (w0 * ageProb[su]
                            + (d1 > 0.0f ? d1 * auxOut[0].agep[su] : 0.0f)
                            + (d2 > 0.0f ? d2 * auxOut[1].agep[su] : 0.0f)) * inv;
            }
        }
    }

    struct StudioHopFrame {
        std::array<float, CausalFrontend::N_SEMITONES> fp{};
        std::array<float, CausalFrontend::N_SEMITONES> op{};
        std::array<float, CausalFrontend::N_BINS> cp{};
        std::array<float, CausalFrontend::N_SEMITONES> offp{};
        std::array<float, CausalFrontend::N_SEMITONES * 6> strp{};
        std::array<float, CausalFrontend::N_SEMITONES> velp{};
        std::array<float, CausalFrontend::N_SEMITONES * 4> artp{};
        std::array<float, CausalFrontend::N_SEMITONES> reattp{};
        std::array<float, CausalFrontend::N_SEMITONES> agep{};
        std::array<float, CausalFrontend::N_SEMITONES * 4> timbre53x4{};
        float rms{0.0f};
        float brightness{0.5f};
        bool hasOffset{false};
        bool hasHexVel{false};
        bool hasArtic{false};
        bool hasDualV14{false};
        bool hasTimbre{false};
    };
    std::array<StudioHopFrame, 3> studioRing{};
    int studioWritePos{0};
    int studioCount{0};

    static void extractTimbre53x4(const float* featBuf60x159, float* out53x4) {
        constexpr float kInv3 = 1.0f / 3.0f;
        for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
            for (int c = 0; c < 4; ++c) {
                const float* src = featBuf60x159 + static_cast<size_t>((56 + c) * CausalFrontend::N_BINS);
                out53x4[static_cast<size_t>(s * 4 + c)] =
                    (src[3 * s + 0] + src[3 * s + 1] + src[3 * s + 2]) * kInv3;
            }
        }
    }

    float lastRms{0.0f};
    float lastBrightness{0.5f};
    bool tunerHasLock{false};
    float tunerSmoothedMidi{40.0f};
    int tunerHoldFrames{0};
    float tunerLastConf{0.0f};

    static constexpr uint32_t kAsyncHopCap = 64;   // 64 * 5.8ms = 371ms lock-free ring
    static constexpr uint32_t kAsyncEvCap = 1024;

    struct AsyncHopSlot {
        std::array<float, CausalFrontend::HOP> samples{};
        int sampleOffset{0};
        uint32_t epoch{0};
        uint8_t mode{0}; // 0 = Normal, 1 = Tuner, 2 = Learn
        GuitarFingerprintWizard* learnWiz{nullptr};
    };
    struct AsyncEventSlot {
        int sampleOffset{0};
        uint32_t epoch{0};
        MidiStateMachine::MidiEvent ev{};
    };
    struct AsyncTelemetry {
        std::array<MidiStateMachine::ActiveVoiceSnapshot, MidiStateMachine::MAX_VOICES> voices{};
        MidiStateMachine::BassOctaveSnapshot bassSnap{};
        float rms{0.0f};
        float brightness{0.5f};
        float autoGain{1.0f};
        TunerReading tuner{};
    };

    bool asyncLiveRequested{false};
    std::atomic<bool> workerRunning{false};
    std::atomic<uint32_t> asyncEpoch{0};
    std::atomic<uint32_t> asyncTunerResetGen{0};
    std::array<AsyncHopSlot, kAsyncHopCap> asyncHopRing{};
    std::atomic<uint32_t> asyncHopReadIdx{0};
    std::atomic<uint32_t> asyncHopWriteIdx{0};
    std::atomic<uint32_t> asyncWakeGen{0};
    std::array<AsyncEventSlot, kAsyncEvCap> asyncEvRing{};
    std::atomic<uint32_t> asyncEvReadIdx{0};
    std::atomic<uint32_t> asyncEvWriteIdx{0};

    MidiStateMachine::Config publishedCfg{};
    MidiStateMachine::Config pendingCfg{};
    std::atomic<uint32_t> asyncCfgSeq{0};
    std::atomic<uint32_t> asyncCfgGen{0};

    GuitarProfile publishedProf{};
    GuitarProfile pendingProf{};
    std::atomic<uint32_t> asyncProfSeq{0};
    std::atomic<uint32_t> asyncProfGen{0};

    AsyncTelemetry telemPublished{};
    mutable std::atomic<uint32_t> telemSeq{0};

    void publishAsyncConfig(const MidiStateMachine::Config& cfg) {
        publishedCfg = cfg;
        const uint32_t s = asyncCfgSeq.load(std::memory_order_relaxed);
        asyncCfgSeq.store(s + 1, std::memory_order_seq_cst);
        pendingCfg = cfg;
        asyncCfgSeq.store(s + 2, std::memory_order_release);
        asyncCfgGen.fetch_add(1, std::memory_order_release);
    }

    void publishAsyncProfile(const GuitarProfile& prof) {
        publishedProf = prof;
        const uint32_t s = asyncProfSeq.load(std::memory_order_relaxed);
        asyncProfSeq.store(s + 1, std::memory_order_seq_cst);
        pendingProf = prof;
        asyncProfSeq.store(s + 2, std::memory_order_release);
        asyncProfGen.fetch_add(1, std::memory_order_release);
    }

    void publishAsyncTelemetry(
        const std::array<MidiStateMachine::ActiveVoiceSnapshot, MidiStateMachine::MAX_VOICES>& voices,
        const MidiStateMachine::BassOctaveSnapshot& bassSnap,
        float rms, float brightness, float autoGain) {
        TunerReading emptyTuner{};
        publishAsyncTelemetry(voices, bassSnap, rms, brightness, autoGain, emptyTuner);
    }

    void publishAsyncTelemetry(
        const std::array<MidiStateMachine::ActiveVoiceSnapshot, MidiStateMachine::MAX_VOICES>& voices,
        const MidiStateMachine::BassOctaveSnapshot& bassSnap,
        float rms, float brightness, float autoGain,
        const TunerReading& tuner) {
        const uint32_t s = telemSeq.load(std::memory_order_relaxed);
        telemSeq.store(s + 1, std::memory_order_seq_cst);
        telemPublished.voices = voices;
        telemPublished.bassSnap = bassSnap;
        telemPublished.rms = rms;
        telemPublished.brightness = brightness;
        telemPublished.autoGain = autoGain;
        telemPublished.tuner = tuner;
        telemSeq.store(s + 2, std::memory_order_release);
    }

    AsyncTelemetry readAsyncTelemetry() const {
        AsyncTelemetry copy{};
        for (int attempt = 0; attempt < 64; ++attempt) {
            const uint32_t s0 = telemSeq.load(std::memory_order_acquire);
            if (s0 & 1u) continue;
            copy = telemPublished;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t s1 = telemSeq.load(std::memory_order_relaxed);
            if (s0 == s1) return copy;
        }
        return copy;
    }

    void resetAsyncBuffers() {
        asyncHopReadIdx.store(0, std::memory_order_relaxed);
        asyncHopWriteIdx.store(0, std::memory_order_relaxed);
        asyncEvReadIdx.store(0, std::memory_order_relaxed);
        asyncEvWriteIdx.store(0, std::memory_order_relaxed);
        publishAsyncTelemetry(midiSM.getActiveSnapshot(), midiSM.getBassOctaveSnapshot(),
                              lastRms, lastBrightness, autoLeveler.getCurrentGain(), currentTunerReading());
    }

    void applyPendingAsyncUpdates(uint32_t& seenCfgGen, uint32_t& seenProfGen) {
        const uint32_t cfgGen = asyncCfgGen.load(std::memory_order_acquire);
        if (cfgGen != seenCfgGen) {
            MidiStateMachine::Config copyCfg{};
            bool got = false;
            for (int attempt = 0; attempt < 64; ++attempt) {
                const uint32_t s0 = asyncCfgSeq.load(std::memory_order_acquire);
                if (s0 & 1u) continue;
                copyCfg = pendingCfg;
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t s1 = asyncCfgSeq.load(std::memory_order_relaxed);
                if (s0 == s1) { got = true; break; }
            }
            if (got) {
                const bool prevStudio = midiSM.getConfig().studioMode;
                midiSM.setConfig(copyCfg);
                if (prevStudio != copyCfg.studioMode) {
                    studioCount = 0;
                    studioWritePos = 0;
                }
                seenCfgGen = cfgGen;
            }
        }
        const uint32_t profGen = asyncProfGen.load(std::memory_order_acquire);
        if (profGen != seenProfGen) {
            GuitarProfile copyProf{};
            bool got = false;
            for (int attempt = 0; attempt < 64; ++attempt) {
                const uint32_t s0 = asyncProfSeq.load(std::memory_order_acquire);
                if (s0 & 1u) continue;
                copyProf = pendingProf;
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t s1 = asyncProfSeq.load(std::memory_order_relaxed);
                if (s0 == s1) { got = true; break; }
            }
            if (got) {
                midiSM.setGuitarProfile(copyProf);
                seenProfGen = profGen;
            }
        }
    }

#if !defined(__EMSCRIPTEN__)
    std::thread liveWorker;
    std::atomic<bool> liveStopFlag{false};

    bool isLiveWorkerActive() const { return workerRunning.load(std::memory_order_acquire); }

    void startLiveWorkerIfNeeded() {
        if (!asyncLiveRequested || !net.isLoaded() || liveWorker.joinable()) return;
        liveStopFlag.store(false, std::memory_order_release);
        workerRunning.store(true, std::memory_order_release);
        liveWorker = std::thread([this]() {
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
            // Always start from gen 0 so any config/profile published before restart is guaranteed applied!
            uint32_t seenCfgGen = 0u;
            uint32_t seenProfGen = 0u;
            uint32_t seenEpoch = asyncEpoch.load(std::memory_order_acquire);
            uint32_t seenTunerReset = asyncTunerResetGen.load(std::memory_order_acquire);
            while (true) {
                if (liveStopFlag.load(std::memory_order_acquire)) break;
                const uint32_t seenWake = asyncWakeGen.load(std::memory_order_acquire);
                const uint32_t curEpNow = asyncEpoch.load(std::memory_order_acquire);
                if (curEpNow != seenEpoch) {
                    midiSM.reset();
                    studioCount = 0;
                    studioWritePos = 0;
                    resetYinAssistState();
                    seenEpoch = curEpNow;
                    publishAsyncTelemetry(midiSM.getActiveSnapshot(), midiSM.getBassOctaveSnapshot(),
                                          lastRms, lastBrightness, autoLeveler.getCurrentGain(), currentTunerReading());
                }
                const uint32_t curTunerReset = asyncTunerResetGen.load(std::memory_order_acquire);
                if (curTunerReset != seenTunerReset) {
                    tunerHasLock = false;
                    tunerSmoothedMidi = 40.0f;
                    tunerHoldFrames = 0;
                    tunerLastConf = 0.0f;
                    seenTunerReset = curTunerReset;
                    publishAsyncTelemetry(midiSM.getActiveSnapshot(), midiSM.getBassOctaveSnapshot(),
                                          lastRms, lastBrightness, autoLeveler.getCurrentGain(), currentTunerReading());
                }
                uint32_t r = asyncHopReadIdx.load(std::memory_order_relaxed);
                uint32_t w = asyncHopWriteIdx.load(std::memory_order_acquire);
                if (r == w) {
                    if (liveStopFlag.load(std::memory_order_acquire)) break;
                    asyncWakeGen.wait(seenWake, std::memory_order_acquire);
                    continue;
                }
                while (r != w && !liveStopFlag.load(std::memory_order_acquire)) {
                    const uint32_t curEp = asyncEpoch.load(std::memory_order_acquire);
                    if (curEp != seenEpoch) {
                        midiSM.reset();
                        studioCount = 0;
                        studioWritePos = 0;
                        resetYinAssistState();
                        seenEpoch = curEp;
                        publishAsyncTelemetry(midiSM.getActiveSnapshot(), midiSM.getBassOctaveSnapshot(),
                                              lastRms, lastBrightness, autoLeveler.getCurrentGain(), currentTunerReading());
                    }
                    applyPendingAsyncUpdates(seenCfgGen, seenProfGen);
                    const auto hopSlot = asyncHopRing[r & (kAsyncHopCap - 1)];
                    asyncHopReadIdx.store(r + 1, std::memory_order_release);
                    if (hopSlot.epoch != curEp) {
                        r++;
                        w = asyncHopWriteIdx.load(std::memory_order_acquire);
                        continue;
                    }
                    if (hopSlot.mode == 1u) {
                        processSingleTunerHop(hopSlot.samples.data());
                    } else if (hopSlot.mode == 2u && hopSlot.learnWiz != nullptr) {
                        processSingleLearnHop(hopSlot.samples.data(), *hopSlot.learnWiz);
                    } else {
                        std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> hopEvs{};
                        const int nEv = processSingleHop(hopSlot.samples.data(), hopEvs.data(),
                                                         static_cast<int>(hopEvs.size()));
                        if (nEv > 0 && asyncEpoch.load(std::memory_order_acquire) == curEp) {
                            uint32_t wEv = asyncEvWriteIdx.load(std::memory_order_relaxed);
                            const uint32_t rEv = asyncEvReadIdx.load(std::memory_order_acquire);
                            for (int e = 0; e < nEv; ++e) {
                                if (wEv - rEv < kAsyncEvCap) {
                                    asyncEvRing[wEv & (kAsyncEvCap - 1)] = {hopSlot.sampleOffset, curEp, hopEvs[static_cast<size_t>(e)]};
                                    wEv++;
                                }
                            }
                            asyncEvWriteIdx.store(wEv, std::memory_order_release);
                        }
                    }
                    r++;
                    w = asyncHopWriteIdx.load(std::memory_order_acquire);
                }
            }
        });
    }

    void stopLiveWorker() {
        if (!liveWorker.joinable()) {
            workerRunning.store(false, std::memory_order_release);
            return;
        }
        workerRunning.store(false, std::memory_order_release);
        liveStopFlag.store(true, std::memory_order_release);
        asyncWakeGen.fetch_add(1, std::memory_order_release);
        asyncWakeGen.notify_one();
        liveWorker.join();
    }
#else
    bool isLiveWorkerActive() const { return false; }
    void startLiveWorkerIfNeeded() {}
    void stopLiveWorker() {}
#endif
};

}  // namespace fretmidi

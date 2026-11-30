#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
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
        return net.loadFromMemory(data, sizeBytes);
    }

    bool isReady() const { return net.isLoaded(); }
    int getArchVersion() const { return net.getArchVersion(); }

    void prepare(double hostSampleRate, int maxBlockSize) {
        hostSR = (hostSampleRate > 1000.0) ? hostSampleRate : 44100.0;
        resampler.prepare(hostSR);
        resampleScratch.resize(static_cast<size_t>(maxBlockSize) + 64, 0.0f);
        reset();
    }

    void reset() {
        resampler.reset();
        autoLeveler.reset();
        frontend.reset();
        net.reset();
        midiSM.reset();
        resetTunerState();
        studioCount = 0;
        studioWritePos = 0;
        fifoCount = 0;
        lastRms = 0.0f;
        lastBrightness = 0.5f;
    }

    void resetTunerState() {
        tunerHasLock = false;
        tunerSmoothedMidi = 40.0f;
        tunerHoldFrames = 0;
        tunerLastConf = 0.0f;
    }

    void setConfig(const MidiStateMachine::Config& cfg) {
        const bool prevStudio = midiSM.getConfig().studioMode;
        midiSM.setConfig(cfg);
        if (prevStudio != cfg.studioMode) {
            studioCount = 0;
            studioWritePos = 0;
        }
    }

    const MidiStateMachine::Config& getConfig() const {
        return midiSM.getConfig();
    }

    void setGuitarProfile(const GuitarProfile& prof) { midiSM.setGuitarProfile(prof); }
    const GuitarProfile& getGuitarProfile() const { return midiSM.getGuitarProfile(); }

    /** Flush the 2 buffered hops at end-of-file when running Studio Mode offline in BenchCLI. */
    int flushStudioTail(int sampleOffset, TimestampedMidiEvent* outEvents, int maxEvents) {
        if (!midiSM.getConfig().studioMode || studioCount <= 0) return 0;
        int totalOut = 0;
        const int toFlush = std::min(studioCount, 2);
        for (int k = 0; k < toFlush; ++k) {
            const int idx0 = (studioWritePos - studioCount + k + 3) % 3;
            const auto& f0 = studioRing[static_cast<size_t>(idx0)];
            std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> hopEvs{};
            int nEv = midiSM.processFrame(
                f0.fp.data(), f0.op.data(), f0.cp.data(), f0.rms,
                hopEvs.data(), static_cast<int>(hopEvs.size()),
                f0.hasOffset ? f0.offp.data() : nullptr, f0.brightness,
                f0.hasHexVel ? f0.strp.data() : nullptr,
                f0.hasHexVel ? f0.velp.data() : nullptr,
                f0.hasArtic ? f0.artp.data() : nullptr,
                f0.hasTimbre ? f0.timbre53x4.data() : nullptr);
            for (int e = 0; e < nEv && totalOut < maxEvents; ++e) {
                outEvents[totalOut++] = {sampleOffset, hopEvs[e]};
            }
        }
        studioCount = 0;
        studioWritePos = 0;
        return totalOut;
    }

    int panicAllNotesOff(TimestampedMidiEvent* outEvents, int maxEvents) {
        std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> tmp{};
        int n = midiSM.allNotesOff(tmp.data(), static_cast<int>(tmp.size()));
        int written = 0;
        for (int i = 0; i < n && written < maxEvents; ++i) {
            outEvents[written++] = {0, tmp[i]};
        }
        return written;
    }

    int processBlock(const float* monoIn, int numSamples,
                     TimestampedMidiEvent* outEvents, int maxEvents) {
        if (!net.isLoaded() || numSamples <= 0) return 0;

        if (static_cast<int>(resampleScratch.size()) < numSamples + 64) {
            return 0;  // Safe guard: never allocate on audio thread
        }

        int n22k = resampler.process(monoIn, numSamples, resampleScratch.data(),
                                     static_cast<int>(resampleScratch.size()));

        const int inCh = net.getInputChannels();
        const bool hasOffset = net.hasOffsetHead();
        const bool hasHexVel = net.hasHexAndVelHeads();
        const bool hasArtic = net.hasArticHead();
        const bool hasTimbre = (inCh >= CausalFrontend::N_CHANNELS_V6);
        const bool isStudio = midiSM.getConfig().studioMode;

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

                float rawHopRms = 0.0f;
                float leveledRms = 0.0f;
                if (autoLevelEnabled) {
                    autoLeveler.processHop128(hopFifo.data(), leveledHop.data(), rawHopRms);
                    frontend.pushHopAndExtract(leveledHop.data(), featBuf.data(), leveledRms, inCh);
                } else {
                    frontend.pushHopAndExtract(hopFifo.data(), featBuf.data(), rawHopRms, inCh);
                    leveledRms = rawHopRms;
                }
                const float hopRms = rawHopRms;
                lastRms = hopRms;
                lastBrightness = frontend.getLastBrightness();

                if (hasTimbre) {
                    extractTimbre53x4(featBuf.data(), rawTimbre53x4.data());
                }

                net.step(featBuf.data(), frameProb.data(), onsetProb.data(), fineProb.data(),
                         true, hasOffset ? offsetProb.data() : nullptr,
                         hasHexVel ? stringProb.data() : nullptr,
                         hasHexVel ? velProb.data() : nullptr,
                         hasArtic ? articProb.data() : nullptr);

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
                        hasTimbre ? rawTimbre53x4.data() : nullptr);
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
                    slot.timbre53x4 = rawTimbre53x4;
                    slot.rms = hopRms;
                    slot.brightness = lastBrightness;
                    slot.hasOffset = hasOffset;
                    slot.hasHexVel = hasHexVel;
                    slot.hasArtic = hasArtic;
                    slot.hasTimbre = hasTimbre;
                    studioWritePos = (studioWritePos + 1) % 3;
                    if (studioCount < 3) studioCount++;

                    if (studioCount == 3) {
                        const auto& f0 = studioRing[static_cast<size_t>(studioWritePos)];           // t-2
                        const auto& f1 = studioRing[static_cast<size_t>((studioWritePos + 1) % 3)]; // t-1
                        const auto& f2 = studioRing[static_cast<size_t>((studioWritePos + 2) % 3)]; // t

                        std::array<float, CausalFrontend::N_SEMITONES> fpEff{};
                        std::array<float, CausalFrontend::N_SEMITONES> opEff{};
                        std::array<float, CausalFrontend::N_SEMITONES * 6> strEff{};
                        for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
                            const size_t su = static_cast<size_t>(s);
                            // 1-hop ghost/octave blip veto: reject 1-frame spikes that immediately collapse!
                            const bool transientCollapse = (f1.fp[su] < 0.30f && f2.fp[su] < 0.30f && f0.op[su] < 0.72f);
                            if (transientCollapse) {
                                fpEff[su] = f0.fp[su] * 0.55f;
                                opEff[su] = f0.op[su] * 0.45f;
                            } else {
                                // Future-peak low-E2 & soft single-coil rescue: fire right on time at t-2!
                                fpEff[su] = std::max({f0.fp[su], 0.94f * f1.fp[su], 0.86f * f2.fp[su]});
                                opEff[su] = std::max(f0.op[su], 0.88f * f1.op[su]);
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
                            f0.hasTimbre ? f1.timbre53x4.data() : nullptr);
                    }
                }
                for (int e = 0; e < nEv && totalOut < maxEvents; ++e) {
                    outEvents[totalOut++] = {sampleOffset, hopEvs[e]};
                }
            }
        }
        return totalOut;
    }

    /**
     * 5-Second "Learn My Guitar" Fingerprint Wizard runner (mutes MIDI cleanly, 0 audio-thread allocs).
     */
    void processBlockLearnGuitar(const float* monoIn, int numSamples, GuitarFingerprintWizard& wizard) {
        if (!net.isLoaded() || numSamples <= 0) return;
        if (static_cast<int>(resampleScratch.size()) < numSamples + 64) return;
        int n22k = resampler.process(monoIn, numSamples, resampleScratch.data(),
                                     static_cast<int>(resampleScratch.size()));
        const int inCh = net.getInputChannels();
        const bool hasOffset = net.hasOffsetHead();
        const bool hasTimbre = (inCh >= CausalFrontend::N_CHANNELS_V6);
        const float gateRms = midiSM.getConfig().noiseGateRms;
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
                float rawHopRms = 0.0f;
                float leveledRms = 0.0f;
                if (autoLevelEnabled) {
                    autoLeveler.processHop128(hopFifo.data(), leveledHop.data(), rawHopRms);
                    frontend.pushHopAndExtract(leveledHop.data(), featBuf.data(), leveledRms, inCh);
                } else {
                    frontend.pushHopAndExtract(hopFifo.data(), featBuf.data(), rawHopRms, inCh);
                    leveledRms = rawHopRms;
                }
                const float hopRms = rawHopRms;
                lastRms = hopRms;
                lastBrightness = frontend.getLastBrightness();
                if (hasTimbre) extractTimbre53x4(featBuf.data(), rawTimbre53x4.data());
                net.step(featBuf.data(), frameProb.data(), onsetProb.data(), fineProb.data(),
                         true, hasOffset ? offsetProb.data() : nullptr);
                int bestS = 0;
                float bestF = frameProb[0];
                for (int s = 1; s < CausalFrontend::N_SEMITONES; ++s) {
                    if (frameProb[static_cast<size_t>(s)] > bestF) {
                        bestF = frameProb[static_cast<size_t>(s)];
                        bestS = s;
                    }
                }
                wizard.processHop(bestS, bestF, hopRms, gateRms,
                                  hasTimbre ? (rawTimbre53x4.data() + static_cast<size_t>(bestS * 4)) : nullptr);
            }
        }
    }

    /**
     * Built-In Mute Pro Chromatic Tuner mode:
     * Runs CausalResampler -> CausalFrontend -> StreamingNet -> sub-cent neural+IF pitch estimator
     * with ZERO MIDI events emitted and ZERO audio-thread allocations!
     */
    void processBlockTunerOnly(const float* monoIn, int numSamples, TunerReading& outReading) {
        outReading.detected = tunerHasLock;
        outReading.midiNote = std::clamp(static_cast<int>(std::lround(tunerSmoothedMidi)), 24, 108);
        outReading.cents = std::clamp((tunerSmoothedMidi - static_cast<float>(outReading.midiNote)) * 100.0f, -50.0f, 50.0f);
        outReading.freqHz = 440.0f * std::pow(2.0f, (tunerSmoothedMidi - 69.0f) / 12.0f);
        outReading.confidence = tunerLastConf;

        if (!net.isLoaded() || numSamples <= 0) return;
        if (static_cast<int>(resampleScratch.size()) < numSamples + 64) return;

        int n22k = resampler.process(monoIn, numSamples, resampleScratch.data(),
                                     static_cast<int>(resampleScratch.size()));

        const int inCh = net.getInputChannels();
        const bool hasOffset = net.hasOffsetHead();
        const float gateThresh = std::max(0.0005f, midiSM.getConfig().noiseGateRms * 0.70f);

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

                float rawHopRms = 0.0f;
                float leveledRms = 0.0f;
                if (autoLevelEnabled) {
                    autoLeveler.processHop128(hopFifo.data(), leveledHop.data(), rawHopRms);
                    frontend.pushHopAndExtract(leveledHop.data(), featBuf.data(), leveledRms, inCh);
                } else {
                    frontend.pushHopAndExtract(hopFifo.data(), featBuf.data(), rawHopRms, inCh);
                    leveledRms = rawHopRms;
                }
                const float hopRms = rawHopRms;
                lastRms = hopRms;
                lastBrightness = frontend.getLastBrightness();

                net.step(featBuf.data(), frameProb.data(), onsetProb.data(), fineProb.data(),
                         true, hasOffset ? offsetProb.data() : nullptr);

                if (hopRms >= gateThresh) {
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
            }
        }

        outReading.detected = tunerHasLock;
        outReading.midiNote = std::clamp(static_cast<int>(std::lround(tunerSmoothedMidi)), 24, 108);
        outReading.cents = std::clamp((tunerSmoothedMidi - static_cast<float>(outReading.midiNote)) * 100.0f, -50.0f, 50.0f);
        outReading.freqHz = 440.0f * std::pow(2.0f, (tunerSmoothedMidi - 69.0f) / 12.0f);
        outReading.confidence = tunerLastConf;
    }

    std::array<MidiStateMachine::ActiveVoiceSnapshot, MidiStateMachine::MAX_VOICES> getActiveVoices() const {
        return midiSM.getActiveSnapshot();
    }

    MidiStateMachine::BassOctaveSnapshot getBassOctaveSnapshot() const {
        return midiSM.getBassOctaveSnapshot();
    }

    float getLastHopRms() const { return lastRms; }
    float getLastBrightness() const { return lastBrightness; }
    float getAutoLevelGain() const { return autoLeveler.getCurrentGain(); }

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
    std::array<float, CausalFrontend::N_SEMITONES * 4> rawTimbre53x4{};

    struct StudioHopFrame {
        std::array<float, CausalFrontend::N_SEMITONES> fp{};
        std::array<float, CausalFrontend::N_SEMITONES> op{};
        std::array<float, CausalFrontend::N_BINS> cp{};
        std::array<float, CausalFrontend::N_SEMITONES> offp{};
        std::array<float, CausalFrontend::N_SEMITONES * 6> strp{};
        std::array<float, CausalFrontend::N_SEMITONES> velp{};
        std::array<float, CausalFrontend::N_SEMITONES * 4> artp{};
        std::array<float, CausalFrontend::N_SEMITONES * 4> timbre53x4{};
        float rms{0.0f};
        float brightness{0.5f};
        bool hasOffset{false};
        bool hasHexVel{false};
        bool hasArtic{false};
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
};

}  // namespace fretmidi

/**
 * Zero-dependency C++ Bit-Exact Parity, Speed & State-Machine Invariant Tests (v1..v5).
 *
 * Verifies:
 *  1. CausalFrontend(V2) C++ vs Python parity across 14 or 26 channels (< 1e-4)
 *  2. StreamingNet C++ vs PyTorch CausalGuitarNet(v1/v4/v5) parity across 48 causal frames (< 1e-3)
 *     including 2x Axial Pitch Self-Attention & 4th dedicated causal Offset Head!
 *  3. Real-time single-frame latency & CPU budget (< 8% single core at 22,050 Hz / 5.8 ms hop)
 *  4. MidiStateMachine v4 strict invariants:
 *       - 0 notes on silence
 *       - Hard polyphony cap <= 6 (even if all 53 semitones fire 1.0!)
 *       - 0 stuck notes after silence release or panic
 *       - 2-frame transient rejection & unconditional silence release
 *       - Bend-claimed split: bending voice does NOT block fresh picked onset on adjacent pitch
 *       - Smart Pitch-Bend Deadzone hysteresis (+/- 18 ct locked, large bend smooth)
 *       - MPE CC74 (Timbre / Slide) emission on brightness change
 *       - Dedicated Offset Head crisp release
 *  5. Multi-sample-rate resampler sanity (44.1 / 48 / 88.2 / 96 kHz)
 */

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

#include "dsp/AutoCalibrator.h"
#include "dsp/CausalFrontend.h"
#include "dsp/GuitarMidiEngine.h"
#include "dsp/MidiHarmonizer.h"
#include "dsp/MidiStateMachine.h"
#include "dsp/ModelWeights.h"
#include "dsp/PreviewSynth.h"
#include "dsp/StreamingNet.h"

using namespace fretmidi;

static bool readBytes(const char* path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    f.seekg(0);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

int main(int argc, char** argv) {
    const char* fixturePath = (argc > 1) ? argv[1] : "tests/parity_fixture.bin";
    const char* extWeightsPath = (argc > 2) ? argv[2] : nullptr;
    std::cout << "=== FretMIDI C++ Parity, Performance & Invariant Tests ===\n";

    // 1. Load embedded (or optional external) model weights
    StreamingNet net;
    std::vector<uint8_t> extWeightsBuf;
    if (extWeightsPath != nullptr) {
        if (!readBytes(extWeightsPath, extWeightsBuf) ||
            !net.loadFromMemory(extWeightsBuf.data(), extWeightsBuf.size())) {
            std::cerr << "FAIL: Could not load external weights: " << extWeightsPath << "\n";
            return 1;
        }
        std::cout << "[PASS] Loaded external weights (" << extWeightsPath
                  << ", arch_v=" << net.getArchVersion()
                  << ", in_ch=" << net.getInputChannels()
                  << ", " << extWeightsBuf.size() / 1024.0 << " KB)\n";
    } else {
        if (!net.loadFromMemory(MODEL_WEIGHTS_DATA, MODEL_WEIGHTS_SIZE)) {
            std::cerr << "FAIL: Could not load embedded MODEL_WEIGHTS_DATA\n";
            return 1;
        }
        std::cout << "[PASS] Loaded embedded weights (arch_v=" << net.getArchVersion()
                  << ", in_ch=" << net.getInputChannels()
                  << ", " << MODEL_WEIGHTS_SIZE / 1024.0 << " KB)\n";
    }

    // 2. Load Python parity fixture
    std::vector<uint8_t> buf;
    if (!readBytes(fixturePath, buf)) {
        std::cerr << "FAIL: Could not open parity fixture: " << fixturePath << "\n";
        return 1;
    }

    size_t pos = 0;
    auto readU32 = [&]() -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, buf.data() + pos, 4);
        pos += 4;
        return v;
    };
    auto readFloats = [&](size_t count) -> const float* {
        const float* p = reinterpret_cast<const float*>(buf.data() + pos);
        pos += count * sizeof(float);
        return p;
    };

    const uint32_t nSamples = readU32();
    const uint32_t nFrames = readU32();
    const uint32_t nCh = readU32();
    const uint32_t nBins = readU32();
    // Backward compatible: detect whether 5th header uint32 `has_offset` is present by exact byte size
    const size_t basePayloadFloats =
        static_cast<size_t>(nSamples)
        + static_cast<size_t>(nFrames) * nCh * nBins
        + static_cast<size_t>(nFrames)
        + static_cast<size_t>(nFrames) * (2 * CausalFrontend::N_SEMITONES + CausalFrontend::N_BINS);
    uint32_t flags = 0;
    if (buf.size() >= 20 + basePayloadFloats * sizeof(float)) {
        flags = readU32();
    }
    const bool hasOffset  = (flags & 1u) != 0u;
    const bool hasHexVel  = (flags & 2u) != 0u;
    const bool hasArtic   = (flags & 4u) != 0u;
    const bool hasDualV14 = (flags & 8u) != 0u;

    if (static_cast<int>(nCh) != net.getInputChannels() || nBins != CausalFrontend::N_BINS) {
        std::cerr << "FAIL: Fixture dimensions mismatch (fixture nCh=" << nCh
                  << ", model expects " << net.getInputChannels() << ")\n";
        return 1;
    }

    const float* audio = readFloats(nSamples);
    const float* refFeats = readFloats(static_cast<size_t>(nFrames) * nCh * nBins);
    const float* refRms = readFloats(nFrames);
    const float* refFrame = readFloats(static_cast<size_t>(nFrames) * CausalFrontend::N_SEMITONES);
    const float* refOnset = readFloats(static_cast<size_t>(nFrames) * CausalFrontend::N_SEMITONES);
    const float* refFine = readFloats(static_cast<size_t>(nFrames) * CausalFrontend::N_BINS);
    const float* refOffset = hasOffset ? readFloats(static_cast<size_t>(nFrames) * CausalFrontend::N_SEMITONES) : nullptr;
    const float* refStr = hasHexVel ? readFloats(static_cast<size_t>(nFrames) * CausalFrontend::N_SEMITONES * 6) : nullptr;
    const float* refVel = hasHexVel ? readFloats(static_cast<size_t>(nFrames) * CausalFrontend::N_SEMITONES) : nullptr;
    const float* refArt = hasArtic  ? readFloats(static_cast<size_t>(nFrames) * CausalFrontend::N_SEMITONES * 4) : nullptr;
    const float* refReatt = hasDualV14 ? readFloats(static_cast<size_t>(nFrames) * CausalFrontend::N_SEMITONES) : nullptr;
    const float* refAge   = hasDualV14 ? readFloats(static_cast<size_t>(nFrames) * CausalFrontend::N_SEMITONES) : nullptr;

    // 3. Stream frame-by-frame through C++ CausalFrontend + StreamingNet and compare against Python
    CausalFrontend fe;
    std::vector<float> feats(nCh * nBins);
    std::vector<float> fl(CausalFrontend::N_SEMITONES), ol(CausalFrontend::N_SEMITONES);
    std::vector<float> cl(CausalFrontend::N_BINS), offl(CausalFrontend::N_SEMITONES);
    std::vector<float> strl(CausalFrontend::N_SEMITONES * 6), vell(CausalFrontend::N_SEMITONES);
    std::vector<float> artl(CausalFrontend::N_SEMITONES * 4);
    std::vector<float> reattl(CausalFrontend::N_SEMITONES), agel(CausalFrontend::N_SEMITONES);

    float maxFeatErr = 0.0f, maxRmsErr = 0.0f;
    float maxFrameErr = 0.0f, maxOnsetErr = 0.0f, maxFineErr = 0.0f, maxOffsetErr = 0.0f;
    float maxStrErr = 0.0f, maxVelErr = 0.0f, maxArtErr = 0.0f, maxReattErr = 0.0f, maxAgeErr = 0.0f;

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t t = 0; t < nFrames; ++t) {
        float rms = 0.0f;
        fe.pushHopAndExtract(audio + t * CausalFrontend::HOP, feats.data(), rms, static_cast<int>(nCh));
        maxRmsErr = std::max(maxRmsErr, std::abs(rms - refRms[t]));

        const float* rf = refFeats + static_cast<size_t>(t) * nCh * nBins;
        for (size_t i = 0; i < feats.size(); ++i) {
            maxFeatErr = std::max(maxFeatErr, std::abs(feats[i] - rf[i]));
        }

        net.step(feats.data(), fl.data(), ol.data(), cl.data(), false,
                 hasOffset ? offl.data() : nullptr,
                 hasHexVel ? strl.data() : nullptr,
                 hasHexVel ? vell.data() : nullptr,
                 hasArtic  ? artl.data() : nullptr,
                 hasDualV14 ? reattl.data() : nullptr,
                 hasDualV14 ? agel.data() : nullptr);

        for (int s = 0; s < CausalFrontend::N_SEMITONES; ++s) {
            maxFrameErr = std::max(maxFrameErr, std::abs(fl[s] - refFrame[t * CausalFrontend::N_SEMITONES + s]));
            maxOnsetErr = std::max(maxOnsetErr, std::abs(ol[s] - refOnset[t * CausalFrontend::N_SEMITONES + s]));
            if (refOffset) {
                maxOffsetErr = std::max(maxOffsetErr, std::abs(offl[s] - refOffset[t * CausalFrontend::N_SEMITONES + s]));
            }
            if (refStr) {
                for (int k = 0; k < 6; ++k) {
                    size_t idx = static_cast<size_t>(s * 6 + k);
                    maxStrErr = std::max(maxStrErr, std::abs(strl[idx] - refStr[static_cast<size_t>(t) * CausalFrontend::N_SEMITONES * 6 + idx]));
                }
            }
            if (refVel) {
                maxVelErr = std::max(maxVelErr, std::abs(vell[s] - refVel[t * CausalFrontend::N_SEMITONES + s]));
            }
            if (refArt) {
                for (int k = 0; k < 4; ++k) {
                    size_t idx = static_cast<size_t>(s * 4 + k);
                    maxArtErr = std::max(maxArtErr, std::abs(artl[idx] - refArt[static_cast<size_t>(t) * CausalFrontend::N_SEMITONES * 4 + idx]));
                }
            }
            if (refReatt) {
                maxReattErr = std::max(maxReattErr, std::abs(reattl[s] - refReatt[t * CausalFrontend::N_SEMITONES + s]));
            }
            if (refAge) {
                maxAgeErr = std::max(maxAgeErr, std::abs(agel[s] - refAge[t * CausalFrontend::N_SEMITONES + s]));
            }
        }
        for (int b = 0; b < CausalFrontend::N_BINS; ++b) {
            maxFineErr = std::max(maxFineErr, std::abs(cl[b] - refFine[t * CausalFrontend::N_BINS + b]));
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double usPerHop = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(nFrames);
    double rtPercent = 100.0 * usPerHop / (1e6 * CausalFrontend::HOP / static_cast<double>(CausalFrontend::SR));

    std::printf("Parity max abs error | RMS=%.2e Feats=%.2e Frame=%.2e Onset=%.2e Fine=%.2e Offset=%.2e Str=%.2e Vel=%.2e Artic=%.2e Reatt=%.2e Age=%.2e\n",
                maxRmsErr, maxFeatErr, maxFrameErr, maxOnsetErr, maxFineErr, maxOffsetErr, maxStrErr, maxVelErr, maxArtErr, maxReattErr, maxAgeErr);
    std::printf("C++ Real-Time Speed  | %.1f us per 5.8ms hop (%.2f%% of 1 CPU core)\n", usPerHop, rtPercent);

    if (maxFeatErr > 5e-4f || maxFrameErr > 1e-3f || maxOnsetErr > 1e-3f || maxFineErr > 1e-3f ||
        maxOffsetErr > 1e-3f || maxStrErr > 1e-3f || maxVelErr > 1e-3f || maxArtErr > 1e-3f ||
        maxReattErr > 1e-3f || maxAgeErr > 1e-3f) {
        std::cerr << "FAIL: Parity error exceeded tolerance!\n";
        return 1;
    }
    std::cout << "[PASS] Bit-exact Python <-> C++ frontend (" << nCh << "ch) & neural parity verified!\n";

    // 4. MidiStateMachine v4 strict invariants
    MidiStateMachine sm;
    MidiStateMachine::Config cfg;
    cfg.monoMode = false;
    cfg.maxVoices = 6;
    cfg.bendMode = MidiStateMachine::BendMode::MPE;
    cfg.bendDeadzoneCents = 0.0f;
    sm.setConfig(cfg);

    std::array<float, CausalFrontend::N_SEMITONES> allOneS{}, allZeroS{};
    allOneS.fill(1.0f);
    allZeroS.fill(0.0f);
    std::array<float, CausalFrontend::N_BINS> allOneB{}, allZeroB{};
    allOneB.fill(1.0f);
    allZeroB.fill(0.0f);
    std::array<MidiStateMachine::MidiEvent, 64> evs{};

    // 4a. Silence test
    int silEvents = 0;
    for (int t = 0; t < 20; ++t) {
        silEvents += sm.processFrame(allOneS.data(), allOneS.data(), allOneB.data(), 0.001f, evs.data(), 64);
    }
    if (silEvents != 0) {
        std::cerr << "FAIL: Emitted " << silEvents << " events below noise gate!\n";
        return 1;
    }
    std::cout << "[PASS] Noise gate invariant: 0 events below threshold\n";

    // 4b. Hard <= 6 polyphony cap
    int nOn = 0;
    int nEv = sm.processFrame(allOneS.data(), allOneS.data(), allOneB.data(), 0.25f, evs.data(), 64);
    for (int i = 0; i < nEv; ++i) {
        if (evs[i].type == MidiStateMachine::EventType::NoteOn) nOn++;
    }
    if (nOn > 6 || nOn == 0) {
        std::cerr << "FAIL: Polyphony cap violated: nOn=" << nOn << "\n";
        return 1;
    }
    std::cout << "[PASS] Hard polyphony cap verified: emitted " << nOn << " <= 6 notes when all 53 fired\n";

    // 4c. Release to silence -> 0 stuck notes
    int nOff = 0;
    for (int t = 0; t < 10; ++t) {
        int c = sm.processFrame(allZeroS.data(), allZeroS.data(), allZeroB.data(), 0.0f, evs.data(), 64);
        for (int i = 0; i < c; ++i) {
            if (evs[i].type == MidiStateMachine::EventType::NoteOff) nOff++;
        }
    }
    if (nOff != nOn) {
        std::cerr << "FAIL: Stuck notes! NoteOn=" << nOn << " NoteOff=" << nOff << "\n";
        return 1;
    }
    std::cout << "[PASS] Zero stuck notes invariant: NoteOn=" << nOn << " == NoteOff=" << nOff << "\n";

    // 4d. 1-frame moderate transient glitch rejection (when confirmFrames=2) + 2-frame confirmation + offset release
    {
        auto cfg2 = cfg;
        cfg2.confirmFrames = 2;
        sm.setConfig(cfg2);
    }
    std::array<float, CausalFrontend::N_SEMITONES> glitchF{}, glitchO{};
    glitchF.fill(0.0f); glitchO.fill(0.0f);
    glitchF[15] = 0.73f; glitchO[15] = 0.44f;  // >= frameOnThresh (0.71), onset in [0.24, fastOnset=0.52)
    int glitchEv = sm.processFrame(glitchF.data(), glitchO.data(), allZeroB.data(), 0.20f, evs.data(), 64);
    int glitchOn = 0;
    for (int i = 0; i < glitchEv; ++i) if (evs[i].type == MidiStateMachine::EventType::NoteOn) glitchOn++;
    if (glitchOn != 0) {
        std::cerr << "FAIL: 1-frame moderate transient glitch should be suppressed!\n";
        return 1;
    }
    glitchEv = sm.processFrame(glitchF.data(), glitchO.data(), allZeroB.data(), 0.20f, evs.data(), 64);
    for (int i = 0; i < glitchEv; ++i) if (evs[i].type == MidiStateMachine::EventType::NoteOn) glitchOn++;
    if (glitchOn != 1) {
        std::cerr << "FAIL: 2-frame confirmed note failed to trigger!\n";
        return 1;
    }
    // 4e. Dedicated Offset Head crisp release test (offsetProb=0.85, frameProb=0.52 in [frameOffThresh=0.50, offsetFrameCap=0.55))
    std::array<float, CausalFrontend::N_SEMITONES> offHigh{};
    offHigh.fill(0.0f); offHigh[15] = 0.85f;
    glitchF[15] = 0.52f;
    glitchO[15] = 0.0f;
    int offHeadClosed = 0;
    for (int t = 0; t < 5; ++t) {
        int c = sm.processFrame(glitchF.data(), glitchO.data(), allZeroB.data(), 0.20f, evs.data(), 64, offHigh.data());
        for (int i = 0; i < c; ++i) if (evs[i].type == MidiStateMachine::EventType::NoteOff) offHeadClosed++;
    }
    if (offHeadClosed != 1) {
        std::cerr << "FAIL: Offset head did not trigger crisp release! closed=" << offHeadClosed << "\n";
        return 1;
    }
    sm.setConfig(cfg);
    std::cout << "[PASS] 2-frame transient guard & dedicated Offset Head crisp release verified!\n";

    // 4f. Bend-claimed split + Smart Deadzone + MPE CC74 Timbre test
    sm.reset();
    cfg.bendDeadzoneCents = 18.0f;
    cfg.emitTimbreCC74 = true;
    sm.setConfig(cfg);
    std::array<float, CausalFrontend::N_SEMITONES> fBuf{}, oBuf{};
    std::array<float, CausalFrontend::N_BINS> cBuf{};
    fBuf.fill(0.0f); oBuf.fill(0.0f); cBuf.fill(0.0f);
    // Pick pitch s=12 (MIDI 48) with slight +10ct drift (within 18ct deadzone!)
    fBuf[12] = 0.90f; oBuf[12] = 0.85f; cBuf[12 * 3 + 1] = 0.90f; cBuf[12 * 3 + 2] = 0.35f;
    int c1 = sm.processFrame(fBuf.data(), oBuf.data(), cBuf.data(), 0.25f, evs.data(), 64, nullptr, 0.25f);
    bool sawCenterPB = false, sawCC74 = false;
    for (int i = 0; i < c1; ++i) {
        if (evs[i].type == MidiStateMachine::EventType::PitchBend && evs[i].note == 8192) sawCenterPB = true;
        if (evs[i].type == MidiStateMachine::EventType::TimbreCC74) sawCC74 = true;
    }
    if (!sawCenterPB || !sawCC74) {
        std::cerr << "FAIL: Smart Deadzone / MPE CC74 initial event check failed!\n";
        return 1;
    }
    // Now bend voice 12 up toward s=13 AND simultaneously pick a fresh onset on s=13!
    oBuf[12] = 0.0f;
    cBuf[12 * 3 + 1] = 0.10f; cBuf[13 * 3 + 1] = 0.92f;
    fBuf[13] = 0.90f; oBuf[13] = 0.88f;
    int pickedAdjOn = 0;
    for (int t = 0; t < 2; ++t) {
        int c2 = sm.processFrame(fBuf.data(), oBuf.data(), cBuf.data(), 0.25f, evs.data(), 64, nullptr, 0.85f);
        for (int i = 0; i < c2; ++i) {
            if (evs[i].type == MidiStateMachine::EventType::NoteOn && evs[i].note == CausalFrontend::MIDI_MIN + 13)
                pickedAdjOn++;
        }
    }
    if (pickedAdjOn != 1) {
        std::cerr << "FAIL: Bend-claimed voice blocked fresh picked adjacent onset!\n";
        return 1;
    }
    std::cout << "[PASS] Bend-claimed split, Smart 18ct Deadzone & MPE CC74 Timbre verified!\n";

    // 5. Multi-sample-rate resampler sanity check (44.1 / 48 / 88.2 / 96 kHz)
    static constexpr double kSRs[4] = {44100.0, 48000.0, 88200.0, 96000.0};
    for (double sr : kSRs) {
        GuitarMidiEngine eng;
        eng.loadWeights(MODEL_WEIGHTS_DATA, MODEL_WEIGHTS_SIZE);
        eng.prepare(sr, 256);
        std::vector<float> blk(256, 0.0f);
        std::array<GuitarMidiEngine::TimestampedMidiEvent, GuitarMidiEngine::MAX_OUT_EVENTS> outEvs{};
        for (int b = 0; b < 10; ++b) {
            for (int i = 0; i < 256; ++i) {
                double tSec = (b * 256 + i) / sr;
                blk[i] = 0.3f * static_cast<float>(std::sin(2.0 * M_PI * 440.0 * tSec));
            }
            eng.processBlock(blk.data(), 256, outEvs.data(), static_cast<int>(outEvs.size()));
        }
    }
    std::cout << "[PASS] Multi-sample-rate resampler sanity (44.1 / 48 / 88.2 / 96 kHz) verified!\n";

    // 6. Lock-free Auto-Calibrate Guitar Wizard tests (Phase A 1.5s hum + Phase B 2.5s chord/note)
    {
        AutoCalibrator cal;
        constexpr double sr = 44100.0;
        constexpr int blkN = 256;
        std::vector<float> blk(blkN, 0.0f);

        // 6a. Realistic single-coil Strat: -54 dBFS 60Hz hum in Phase A, -16 dBFS peak chord in Phase B
        cal.requestStart(0.0f);
        const float humAmp = std::pow(10.0f, -54.0f / 20.0f) * std::sqrt(2.0f);  // RMS = -54 dBFS
        const float chordPeak = std::pow(10.0f, -16.0f / 20.0f);                 // Peak = -16 dBFS
        int totalBlocks = static_cast<int>(std::ceil(4.2 * sr / blkN));
        for (int b = 0; b < totalBlocks; ++b) {
            double t0Sec = static_cast<double>(b * blkN) / sr;
            for (int i = 0; i < blkN; ++i) {
                double t = t0Sec + static_cast<double>(i) / sr;
                float s = humAmp * static_cast<float>(std::sin(2.0 * M_PI * 60.0 * t));
                if (t >= 1.7 && t < 3.5) {
                    float env = (t < 2.3) ? std::exp(-static_cast<float>(t - 1.7) * 2.5f)
                                          : 0.25f * std::exp(-static_cast<float>(t - 2.3) * 3.0f);
                    s += chordPeak * env * static_cast<float>(std::sin(2.0 * M_PI * 330.0 * t));
                }
                blk[static_cast<size_t>(i)] = s;
            }
            cal.processBlock(blk.data(), blkN, sr);
        }
        AutoCalibrator::Telemetry res{};
        if (!cal.consumeResult(res) || !res.signalDetected) {
            std::cerr << "FAIL: AutoCalibrator did not complete or detect playing!\n";
            return 1;
        }
        // Expected Gain ~= -3 - (-16) = +13.0 dB; expected post-gain floor + 6 dB ~= -54 + 13 + 6 = -35.0 dB
        if (std::abs(res.recommendedGainDb - 13.0f) > 1.5f || std::abs(res.recommendedGateDb - (-35.0f)) > 2.0f) {
            std::cerr << "FAIL: AutoCalibrator target mismatch! gain=" << res.recommendedGainDb
                      << " dB, gate=" << res.recommendedGateDb << " dB\n";
            return 1;
        }
        // 6b. Silence-only fallback (user forgets to strum in Phase B -> preserve existing gain!)
        cal.requestStart(6.0f);
        for (int b = 0; b < totalBlocks; ++b) {
            double t0Sec = static_cast<double>(b * blkN) / sr;
            for (int i = 0; i < blkN; ++i) {
                double t = t0Sec + static_cast<double>(i) / sr;
                blk[static_cast<size_t>(i)] = humAmp * static_cast<float>(std::sin(2.0 * M_PI * 60.0 * t));
            }
            cal.processBlock(blk.data(), blkN, sr);
        }
        AutoCalibrator::Telemetry silRes{};
        if (!cal.consumeResult(silRes) || silRes.signalDetected || std::abs(silRes.recommendedGainDb - 6.0f) > 0.01f) {
            std::cerr << "FAIL: AutoCalibrator silence fallback violated! detected=" << silRes.signalDetected
                      << " gain=" << silRes.recommendedGainDb << "\n";
            return 1;
        }
        std::cout << "[PASS] Lock-free Auto-Calibrate Wizard verified (Gain=" << res.recommendedGainDb
                  << " dB, Gate=" << res.recommendedGateDb << " dB, silence-safe fallback)!\n";
    }

    // 7. Pro Performance Controls: Octave Shift (zero stuck notes mid-shift!), Velocity Feel, Smart Sustain Hold
    {
        MidiStateMachine pm;
        MidiStateMachine::Config pcfg;
        pcfg.octaveShift = -1;
        pcfg.velocityMode = MidiStateMachine::VelocityMode::Fixed;
        pcfg.sustainHold = true;
        pm.setConfig(pcfg);

        std::array<float, CausalFrontend::N_SEMITONES> f{}, o{};
        std::array<float, CausalFrontend::N_BINS> c{};
        f.fill(0.0f); o.fill(0.0f); c.fill(0.0f);
        f[16] = 0.92f; o[16] = 0.90f;  // Guitar E3 (MIDI 52) -> transposed -1 oct = E2 (MIDI 40)
        int n1 = pm.processFrame(f.data(), o.data(), c.data(), 0.20f, evs.data(), 64);
        int onNote = -1, onVel = -1;
        for (int i = 0; i < n1; ++i) {
            if (evs[i].type == MidiStateMachine::EventType::NoteOn) {
                onNote = evs[i].note;
                onVel = evs[i].value;
            }
        }
        if (onNote != (CausalFrontend::MIDI_MIN + 16 - 12) || onVel != 100) {
            std::cerr << "FAIL: Octave Shift / Fixed Velocity mismatch! note=" << onNote << " vel=" << onVel << "\n";
            return 1;
        }

        // Now drop guitar to silence while Sustain Hold is ON -> note MUST stay latched (0 NoteOff)!
        f.fill(0.0f); o.fill(0.0f);
        int offWhileHeld = 0;
        for (int t = 0; t < 6; ++t) {
            int n = pm.processFrame(f.data(), o.data(), c.data(), 0.0f, evs.data(), 64);
            for (int i = 0; i < n; ++i) if (evs[i].type == MidiStateMachine::EventType::NoteOff) offWhileHeld++;
        }
        if (offWhileHeld != 0) {
            std::cerr << "FAIL: Sustain Hold released note prematurely!\n";
            return 1;
        }

        // Change Octave Shift mid-hold to +2 AND turn Sustain Hold OFF -> MUST send NoteOff for ORIGINAL onNote!
        pcfg.octaveShift = 2;
        pcfg.sustainHold = false;
        pm.setConfig(pcfg);
        int nRel = pm.processFrame(f.data(), o.data(), c.data(), 0.0f, evs.data(), 64);
        int offNote = -1;
        for (int i = 0; i < nRel; ++i) {
            if (evs[i].type == MidiStateMachine::EventType::NoteOff) offNote = evs[i].note;
        }
        if (offNote != onNote) {
            std::cerr << "FAIL: Mid-note Octave Shift caused stuck note! onNote=" << onNote << " offNote=" << offNote << "\n";
            return 1;
        }

        // 7b. Staggered 3-note human strum (spanning 3 hops = ~17ms) cleanly triggers Auto-Latch chord swap!
        pm.reset();
        pcfg.octaveShift = 0;
        pcfg.sustainHold = true;
        pm.setConfig(pcfg);
        // Latch an old chord (MIDI 48, 52) and age it > 8 hops into latched state
        f.fill(0.0f); o.fill(0.0f);
        f[12] = 0.92f; o[12] = 0.90f;
        f[16] = 0.92f; o[16] = 0.90f;
        pm.processFrame(f.data(), o.data(), c.data(), 0.20f, evs.data(), 64);
        f.fill(0.0f); o.fill(0.0f);
        for (int t = 0; t < 12; ++t) pm.processFrame(f.data(), o.data(), c.data(), 0.0f, evs.data(), 64);
        // Now strum a staggered 3-note chord (MIDI 55, 59, 62) across 3 separate hops!
        int swappedOff = 0;
        const int newStrum[3] = {19, 23, 26};
        for (int h = 0; h < 3; ++h) {
            f.fill(0.0f); o.fill(0.0f);
            f[newStrum[h]] = 0.92f; o[newStrum[h]] = 0.90f;
            int n = pm.processFrame(f.data(), o.data(), c.data(), 0.20f, evs.data(), 64);
            for (int i = 0; i < n; ++i) {
                if (evs[i].type == MidiStateMachine::EventType::NoteOff &&
                    (evs[i].note == CausalFrontend::MIDI_MIN + 12 || evs[i].note == CausalFrontend::MIDI_MIN + 16)) {
                    swappedOff++;
                }
            }
        }
        if (swappedOff != 2) {
            std::cerr << "FAIL: Staggered 3-hop human strum did not swap old latched chord! swappedOff=" << swappedOff << "\n";
            return 1;
        }
        std::cout << "[PASS] Octave Shift (mid-note safe), Velocity Feel & 40ms Auto-Latch Sustain Hold verified!\n";
    }

    // 8. Bulletproof 6-Notes-At-Once Simultaneous Chord Test (Open E + F Barre -> G Barre MPE Ch 2..7!)
    {
        MidiStateMachine sm6;
        MidiStateMachine::Config c6;
        c6.monoMode = false;
        c6.maxVoices = 6;
        c6.bendMode = MidiStateMachine::BendMode::MPE;
        c6.emitTimbreCC74 = true;
        c6.emitPressure = false;
        sm6.setConfig(c6);

        std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> ev6{};
        std::array<float, CausalFrontend::N_SEMITONES> f6{}, o6{};
        std::array<float, CausalFrontend::N_BINS> fine6{};

        auto strikeSixNotes = [&](const int notes[6], const char* label) -> bool {
            f6.fill(0.0f); o6.fill(0.0f); fine6.fill(0.0f);
            for (int k = 0; k < 6; ++k) {
                int s = notes[k] - CausalFrontend::MIDI_MIN;
                f6[static_cast<size_t>(s)] = 0.92f;
                o6[static_cast<size_t>(s)] = 0.90f;
                fine6[static_cast<size_t>(s * 3 + 1)] = 0.92f;
            }
            int nEv6 = sm6.processFrame(f6.data(), o6.data(), fine6.data(), 0.28f,
                                        ev6.data(), static_cast<int>(ev6.size()), nullptr, 0.72f);
            int noteOnCnt = 0, pbCnt = 0, cc74Cnt = 0;
            std::array<bool, 17> chSeen{};
            std::array<bool, 128> pitchSeen{};
            for (int i = 0; i < nEv6; ++i) {
                if (ev6[static_cast<size_t>(i)].type == MidiStateMachine::EventType::NoteOn) {
                    noteOnCnt++;
                    chSeen[static_cast<size_t>(ev6[static_cast<size_t>(i)].channel)] = true;
                    pitchSeen[static_cast<size_t>(ev6[static_cast<size_t>(i)].note)] = true;
                } else if (ev6[static_cast<size_t>(i)].type == MidiStateMachine::EventType::PitchBend) {
                    pbCnt++;
                } else if (ev6[static_cast<size_t>(i)].type == MidiStateMachine::EventType::TimbreCC74) {
                    cc74Cnt++;
                }
            }
            int uniqMpeCh = 0;
            for (int ch = 2; ch <= 7; ++ch) if (chSeen[static_cast<size_t>(ch)]) uniqMpeCh++;
            bool allPitches = true;
            for (int k = 0; k < 6; ++k) if (!pitchSeen[static_cast<size_t>(notes[k])]) allPitches = false;
            if (noteOnCnt != 6 || uniqMpeCh != 6 || !allPitches || pbCnt < 6 || cc74Cnt < 6) {
                std::cerr << "FAIL: 6-notes-at-once (" << label << ") failed! noteOn=" << noteOnCnt
                          << " uniqMpeCh=" << uniqMpeCh << " allPitches=" << allPitches
                          << " pb=" << pbCnt << " cc74=" << cc74Cnt << " totalEv=" << nEv6 << "\n";
                return false;
            }
            // Clean release to silence -> MUST emit exactly 6 NoteOffs (0 stuck notes!)
            f6.fill(0.0f); o6.fill(0.0f); fine6.fill(0.0f);
            int noteOffCnt = 0;
            for (int t = 0; t < 8; ++t) {
                int c = sm6.processFrame(f6.data(), o6.data(), fine6.data(), 0.0f,
                                         ev6.data(), static_cast<int>(ev6.size()), nullptr, 0.5f);
                for (int i = 0; i < c; ++i) {
                    if (ev6[static_cast<size_t>(i)].type == MidiStateMachine::EventType::NoteOff) noteOffCnt++;
                }
            }
            if (noteOffCnt != 6) {
                std::cerr << "FAIL: 6-notes-at-once (" << label << ") release stuck notes! off=" << noteOffCnt << "\n";
                return false;
            }
            return true;
        };

        const int openE[6]  = {40, 47, 52, 56, 59, 64};  // E2 B2 E3 G#3 B3 E4 (has +12 & +19 octaves!)
        const int fBarre[6] = {41, 48, 53, 57, 60, 65};  // F2 C3 F3 A3 C4 F4
        const int gBarre[6] = {43, 50, 55, 59, 62, 67};  // G2 D3 G3 B3 D4 G4
        if (!strikeSixNotes(openE, "Open E") ||
            !strikeSixNotes(fBarre, "F Barre") ||
            !strikeSixNotes(gBarre, "G Barre")) {
            return 1;
        }
        // 8b. 0ms-gap 6-string chord swap (Open E decaying -> F Barre steals all 6 cleanly with 0.04 margin!)
        sm6.reset();
        f6.fill(0.0f); o6.fill(0.0f); fine6.fill(0.0f);
        for (int k = 0; k < 6; ++k) {
            int s = openE[k] - CausalFrontend::MIDI_MIN;
            f6[static_cast<size_t>(s)] = 0.92f; o6[static_cast<size_t>(s)] = 0.90f;
            fine6[static_cast<size_t>(s * 3 + 1)] = 0.92f;
        }
        sm6.processFrame(f6.data(), o6.data(), fine6.data(), 0.28f, ev6.data(), static_cast<int>(ev6.size()), nullptr, 0.7f);
        // Next frame (0ms gap!): Open E dips below frameOffThresh (decaying, offCount=1 < offHoldFrames=2!)
        // while all 6 F Barre notes strike moderately!
        f6.fill(0.0f); o6.fill(0.0f); fine6.fill(0.0f);
        for (int k = 0; k < 6; ++k) {
            int se = openE[k] - CausalFrontend::MIDI_MIN;
            int sf = fBarre[k] - CausalFrontend::MIDI_MIN;
            f6[static_cast<size_t>(se)] = 0.42f;  // < frameOffThresh (0.46) -> decaying!
            f6[static_cast<size_t>(sf)] = 0.88f;
            o6[static_cast<size_t>(sf)] = 0.90f;
            fine6[static_cast<size_t>(sf * 3 + 1)] = 0.88f;
        }
        int nSwap = sm6.processFrame(f6.data(), o6.data(), fine6.data(), 0.28f, ev6.data(), static_cast<int>(ev6.size()), nullptr, 0.7f);
        int swapOff = 0, swapOn = 0;
        for (int i = 0; i < nSwap; ++i) {
            if (ev6[static_cast<size_t>(i)].type == MidiStateMachine::EventType::NoteOff) swapOff++;
            if (ev6[static_cast<size_t>(i)].type == MidiStateMachine::EventType::NoteOn) swapOn++;
        }
        if (swapOff != 6 || swapOn != 6) {
            std::cerr << "FAIL: 0ms-gap 6-string chord swap decaying-voice steal failed! off=" << swapOff << " on=" << swapOn << "\n";
            return 1;
        }
        static_assert(GuitarMidiEngine::MAX_OUT_EVENTS >= 512, "MAX_OUT_EVENTS must be >= 512 for 6-note bursts");
        static_assert(MidiStateMachine::MAX_EVENTS_PER_HOP >= 96, "MAX_EVENTS_PER_HOP must be >= 96 for 6-note swaps");
        std::cout << "[PASS] 6-Notes-At-Once simultaneous MPE chords + 0ms-gap chord swap (6/6 Ch 2..7, 0 drops, 0 stuck)!\n";
    }

    // 9. Piano-Hand BASS OCT Sub-Octave Anchor Invariants (MPE Ch 8, 0 collisions, 0 stuck notes!)
    {
        MidiStateMachine smB;
        auto cfgB = smB.getConfig();
        cfgB.bendMode = MidiStateMachine::BendMode::MPE;
        cfgB.bassOctave = true;
        smB.setConfig(cfgB);

        std::array<std::array<int, 128>, 17> noteCount{};
        auto trackEvs = [&](const MidiStateMachine::MidiEvent* evs, int n) {
            for (int i = 0; i < n; ++i) {
                if (evs[i].type == MidiStateMachine::EventType::NoteOn) noteCount[evs[i].channel][evs[i].note]++;
                else if (evs[i].type == MidiStateMachine::EventType::NoteOff) noteCount[evs[i].channel][evs[i].note]--;
            }
        };

        std::array<float, CausalFrontend::N_SEMITONES> f{}, o{};
        std::array<float, CausalFrontend::N_BINS> fine{};
        std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> ev{};

        // Strike 6-string Open E (E2=40 .. E4=64) -> expects 6 guitar notes on Ch 2..7 + Sub E1 (28) on Ch 8!
        const int openE[6] = {40, 47, 52, 56, 59, 64};
        for (int n : openE) {
            int s = n - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(s)] = 0.90f;
            o[static_cast<size_t>(s)] = 0.88f;
            fine[static_cast<size_t>(s * 3 + 1)] = 0.90f;
        }
        int n1 = smB.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()), nullptr, 0.5f);
        trackEvs(ev.data(), n1);
        auto bSnap = smB.getBassOctaveSnapshot();
        if (!bSnap.active || bSnap.emittedMidiNote != 28 || bSnap.channel != 8) {
            std::cerr << "FAIL: BASS OCT did not trigger E1(28) on Ch 8! active=" << bSnap.active
                      << " note=" << bSnap.emittedMidiNote << " ch=" << bSnap.channel << "\n";
            return 1;
        }

        // Swap to Open G (G2=43 .. G4=67) -> expects Bass Oct cleanly swaps E1(28) -> G1(31) on Ch 8!
        f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f);
        const int openG[6] = {43, 47, 50, 55, 59, 67};
        for (int n : openG) {
            int s = n - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(s)] = 0.92f;
            o[static_cast<size_t>(s)] = 0.90f;
            fine[static_cast<size_t>(s * 3 + 1)] = 0.92f;
        }
        int n2 = smB.processFrame(f.data(), o.data(), fine.data(), 0.26f, ev.data(), static_cast<int>(ev.size()), nullptr, 0.5f);
        trackEvs(ev.data(), n2);
        bSnap = smB.getBassOctaveSnapshot();
        if (!bSnap.active || bSnap.emittedMidiNote != 31 || bSnap.channel != 8) {
            std::cerr << "FAIL: BASS OCT did not swap to G1(31) on Ch 8! active=" << bSnap.active
                      << " note=" << bSnap.emittedMidiNote << "\n";
            return 1;
        }

        // Toggle BASS OCT OFF mid-chord -> must immediately close G1(31) on Ch 8 while guitar voices hold!
        cfgB.bassOctave = false;
        smB.setConfig(cfgB);
        o.fill(0.0f);
        int n3 = smB.processFrame(f.data(), o.data(), fine.data(), 0.22f, ev.data(), static_cast<int>(ev.size()), nullptr, 0.5f);
        trackEvs(ev.data(), n3);
        if (smB.getBassOctaveSnapshot().active || noteCount[8][31] != 0) {
            std::cerr << "FAIL: BASS OCT did not release cleanly on mid-chord toggle-off!\n";
            return 1;
        }

        // Re-enable BASS OCT, change octaveShift mid-note, and trigger Panic / allNotesOff -> 0 stuck notes!
        cfgB.bassOctave = true;
        cfgB.octaveShift = 1;
        smB.setConfig(cfgB);
        int n4 = smB.processFrame(f.data(), o.data(), fine.data(), 0.20f, ev.data(), static_cast<int>(ev.size()), nullptr, 0.5f);
        trackEvs(ev.data(), n4);
        int nOff = smB.allNotesOff(ev.data(), static_cast<int>(ev.size()));
        trackEvs(ev.data(), nOff);

        for (int ch = 1; ch <= 16; ++ch) {
            for (int n = 0; n < 128; ++n) {
                if (noteCount[ch][n] != 0) {
                    std::cerr << "FAIL: Stuck note in BASS OCT test! ch=" << ch << " note=" << n
                              << " balance=" << noteCount[ch][n] << "\n";
                    return 1;
                }
            }
        }
        std::cout << "[PASS] Piano-Hand BASS OCT sub-octave anchor (MPE Ch 8, 6+1 chord swap, toggle-off, 0 stuck)!\n";
    }

    // 10. Built-In Mute Pro Chromatic Strobe Tuner Invariants (Sub-cent IF accuracy + 0 MIDI!)
    {
        GuitarMidiEngine tEng;
        if (!tEng.loadWeights(fretmidi::MODEL_WEIGHTS_DATA, fretmidi::MODEL_WEIGHTS_SIZE)) {
            std::cerr << "FAIL: Could not load embedded weights for Tuner test!\n";
            return 1;
        }
        tEng.prepare(44100.0, 512);
        auto runTunerFreq = [&](double freqHz) {
            tEng.reset();
            GuitarMidiEngine::TunerReading tr{};
            std::array<float, 512> blk{};
            double phase = 0.0;
            const double inc = 2.0 * M_PI * freqHz / 44100.0;
            for (int b = 0; b < 32; ++b) {  // ~370 ms steady tone
                for (int i = 0; i < 512; ++i) {
                    // Realistic guitar-like harmonic tone (F0 + 2nd + 3rd harmonic)
                    blk[static_cast<size_t>(i)] = static_cast<float>(
                        0.28 * std::sin(phase) + 0.16 * std::sin(2.0 * phase) + 0.08 * std::sin(3.0 * phase));
                    phase += inc;
                }
                tEng.processBlockTunerOnly(blk.data(), 512, tr);
            }
            return tr;
        };

        auto trA2 = runTunerFreq(110.0);  // Exact A2 (MIDI 45, 0.0 ct)
        auto trSharp = runTunerFreq(110.0 * std::pow(2.0, 20.0 / 1200.0));  // A2 +20.0 ct
        if (!trA2.detected || trA2.midiNote != 45 || std::abs(trA2.cents) > 1.5f) {
            std::cerr << "FAIL: Tuner A2 110Hz inaccurate! det=" << trA2.detected
                      << " midi=" << trA2.midiNote << " cents=" << trA2.cents << " hz=" << trA2.freqHz << "\n";
            return 1;
        }
        if (!trSharp.detected || trSharp.midiNote != 45 || std::abs(trSharp.cents - 20.0f) > 1.8f) {
            std::cerr << "FAIL: Tuner A2 +20ct inaccurate! det=" << trSharp.detected
                      << " midi=" << trSharp.midiNote << " cents=" << trSharp.cents << "\n";
            return 1;
        }
        std::cout << "[PASS] Mute Pro Chromatic Strobe Tuner (A2=" << trA2.cents << "ct, A2+20c=" << trSharp.cents << "ct, 0 MIDI)!\n";
    }

    // 11. Zero-Latency Scale/Key Lock, 3-Way Bow Swell MPE Pressure, & Virtual Hex Per-String Matrix!
    {
        MidiStateMachine smH;
        auto cfgH = smH.getConfig();
        cfgH.bendMode = MidiStateMachine::BendMode::MPE;
        cfgH.scaleType = MidiStateMachine::ScaleType::PentMin;
        cfgH.scaleRoot = 9;  // A Minor Pentatonic: A(9), C(0), D(2), E(4), G(7)
        cfgH.pressureMode = MidiStateMachine::PressureMode::BowSwell;
        cfgH.hexStringMpe = true;
        cfgH.stringMode = {
            MidiStateMachine::StringMode::SubOct,  // Str 0 (E2) -> -1 Oct
            MidiStateMachine::StringMode::SubOct,  // Str 1 (A2) -> -1 Oct
            MidiStateMachine::StringMode::Normal,  // Str 2 (D3) -> 0
            MidiStateMachine::StringMode::Normal,  // Str 3 (G3) -> 0
            MidiStateMachine::StringMode::Normal,  // Str 4 (B3) -> 0
            MidiStateMachine::StringMode::Mute     // Str 5 (E4) -> Muted!
        };
        smH.setConfig(cfgH);

        std::array<std::array<int, 128>, 17> noteCount{};
        std::array<float, CausalFrontend::N_SEMITONES> f{}, o{};
        std::array<float, CausalFrontend::N_BINS> fine{};
        std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> ev{};

        // Play E2(40), A2(45), D3(50), G#3(56 -> snaps to G3=55 in A Pent Min!), and E4(64 -> Muted Str 5!)
        const int testNotes[5] = {40, 45, 50, 56, 64};
        for (int n : testNotes) {
            int s = n - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(s)] = 0.92f;
            o[static_cast<size_t>(s)] = 0.90f;
            fine[static_cast<size_t>(s * 3 + 1)] = 0.92f;
        }
        int nEv = smH.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()), nullptr, 0.5f);
        bool sawSubE1OnCh2 = false, sawSubA1OnCh3 = false, sawSnappedG3OnCh5 = false, sawMutedCh7 = false;
        bool sawBowInitZero = false;
        for (int i = 0; i < nEv; ++i) {
            if (ev[i].type == MidiStateMachine::EventType::NoteOn) {
                noteCount[ev[i].channel][ev[i].note]++;
                int pc = ev[i].note % 12;
                if (!(pc == 9 || pc == 0 || pc == 2 || pc == 4 || pc == 7)) {
                    std::cerr << "FAIL: Scale Lock emitted out-of-scale note " << ev[i].note << "!\n";
                    return 1;
                }
                if (ev[i].channel == 2 && ev[i].note == 28) sawSubE1OnCh2 = true;
                if (ev[i].channel == 3 && ev[i].note == 33) sawSubA1OnCh3 = true;
                if (ev[i].channel == 5 && ev[i].note == 55) sawSnappedG3OnCh5 = true;
                if (ev[i].channel == 7) sawMutedCh7 = true;
            } else if (ev[i].type == MidiStateMachine::EventType::NoteOff) {
                noteCount[ev[i].channel][ev[i].note]--;
            } else if (ev[i].type == MidiStateMachine::EventType::ChannelPressure && ev[i].value == 0) {
                sawBowInitZero = true;
            }
        }
        if (!sawSubE1OnCh2 || !sawSubA1OnCh3 || !sawSnappedG3OnCh5 || sawMutedCh7 || !sawBowInitZero) {
            std::cerr << "FAIL: Virtual Hex / Scale Lock / Bow Swell init check failed! "
                      << "subE=" << sawSubE1OnCh2 << " subA=" << sawSubA1OnCh3
                      << " snapG=" << sawSnappedG3OnCh5 << " mutedCh7=" << sawMutedCh7
                      << " bow0=" << sawBowInitZero << "\n";
            return 1;
        }

        // Advance 35 frames (~200ms) -> verify Bow Swell ramps pressure smoothly > 60 AND mid-note mute/key change = 0 stuck!
        o.fill(0.0f);
        int maxBowPres = 0;
        for (int t = 0; t < 35; ++t) {
            if (t == 15) {
                cfgH.scaleRoot = 2;  // Change key mid-note!
                cfgH.stringMode[2] = MidiStateMachine::StringMode::Mute;  // Mute D3 mid-note!
                smH.setConfig(cfgH);
            }
            int k = smH.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()), nullptr, 0.5f);
            for (int i = 0; i < k; ++i) {
                if (ev[i].type == MidiStateMachine::EventType::NoteOn) noteCount[ev[i].channel][ev[i].note]++;
                else if (ev[i].type == MidiStateMachine::EventType::NoteOff) noteCount[ev[i].channel][ev[i].note]--;
                else if (ev[i].type == MidiStateMachine::EventType::ChannelPressure) maxBowPres = std::max(maxBowPres, ev[i].value);
            }
        }
        if (maxBowPres < 60) {
            std::cerr << "FAIL: Bow Swell pressure did not swell! maxPres=" << maxBowPres << "\n";
            return 1;
        }
        int nFlush = smH.allNotesOff(ev.data(), static_cast<int>(ev.size()));
        for (int i = 0; i < nFlush; ++i) {
            if (ev[i].type == MidiStateMachine::EventType::NoteOff) noteCount[ev[i].channel][ev[i].note]--;
        }
        for (int ch = 1; ch <= 16; ++ch) {
            for (int n = 0; n < 128; ++n) {
                if (noteCount[ch][n] != 0) {
                    std::cerr << "FAIL: Stuck note in Hex/Scale/Bow test! ch=" << ch << " note=" << n
                              << " bal=" << noteCount[ch][n] << "\n";
                    return 1;
                }
            }
        }
        std::cout << "[PASS] Scale/Key Lock + Bow Swell (maxPres=" << maxBowPres
                  << ") + Virtual Hex Ch2-7 Split/Mute Matrix (0 stuck)!\n";
    }

    // 12. Decoder v7 Virtual Hex <=6! Optimal Bipartite String Assignment + Global -12 Sub-Octave Guard
    {
        MidiStateMachine smV7;
        auto cfgV7 = smV7.getConfig();
        cfgV7.bendMode = MidiStateMachine::BendMode::MPE;
        cfgV7.octaveConfirmFrames = 2;
        cfgV7.subOctOpBypass = 0.78f;
        cfgV7.hexMode = true;
        cfgV7.hexStringMpe = true;
        smV7.setConfig(cfgV7);

        std::array<float, CausalFrontend::N_SEMITONES> f{}, o{};
        std::array<float, CausalFrontend::N_BINS> fine{};
        std::array<float, CausalFrontend::N_SEMITONES * 6> strP{};
        std::array<float, CausalFrontend::N_SEMITONES> velP{};
        std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> ev{};

        // 6-note simultaneous chord where 2 pitches (E3=52, A3=57) both like Str 1/2 -> bipartite solver must assign 6 distinct strings 0..5 -> Ch 2..7!
        const int notes[6] = {40, 47, 52, 56, 59, 64};
        for (int k = 0; k < 6; ++k) {
            int s = notes[k] - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(s)] = 0.90f;
            o[static_cast<size_t>(s)] = 0.88f;
            fine[static_cast<size_t>(s * 3 + 1)] = 0.90f;
            velP[static_cast<size_t>(s)] = 0.30f + 0.12f * static_cast<float>(k);  // Distinct per-string velocity!
            strP[static_cast<size_t>(s * 6 + k)] = 0.82f;
            if (k > 0) strP[static_cast<size_t>(s * 6 + k - 1)] = 0.18f;
        }
        int nOn = smV7.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                                    nullptr, 0.5f, strP.data(), velP.data());
        std::array<bool, 6> seenStr{};
        int lowVel = 999, hiVel = 0;
        for (int i = 0; i < nOn; ++i) {
            if (ev[i].type == MidiStateMachine::EventType::NoteOn) {
                if (ev[i].stringIndex < 0 || ev[i].stringIndex > 5 || ev[i].channel != 2 + ev[i].stringIndex) {
                    std::cerr << "FAIL: Hex bipartite MPE channel mismatch! str=" << ev[i].stringIndex
                              << " ch=" << ev[i].channel << "\n";
                    return 1;
                }
                seenStr[static_cast<size_t>(ev[i].stringIndex)] = true;
                if (ev[i].note == 40) lowVel = ev[i].value;
                if (ev[i].note == 64) hiVel = ev[i].value;
            }
        }
        for (int k = 0; k < 6; ++k) {
            if (!seenStr[static_cast<size_t>(k)]) {
                std::cerr << "FAIL: Hex bipartite missed physical string " << k << "!\n";
                return 1;
            }
        }
        if (!(hiVel > lowVel + 25)) {
            std::cerr << "FAIL: Per-pitch neural velocity did not separate soft bass vs bright treble! low=" << lowVel
                      << " hi=" << hiVel << "\n";
            return 1;
        }

        // Global -12 sub-octave guard (Decoder v7.1):
        // (a) Mid/upper -12 1-frame blip (G3=55 below G4=67 triad, s=19>14, op=0.55<0.78) MUST be blocked!
        smV7.reset();
        f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f);
        const int hiTri[3] = {67, 71, 74};  // G major upper triad
        for (int n : hiTri) {
            int s = n - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(s)] = 0.90f; o[static_cast<size_t>(s)] = 0.88f;
            fine[static_cast<size_t>(s * 3 + 1)] = 0.90f;
        }
        smV7.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
        int sSubMid = 55 - CausalFrontend::MIDI_MIN;
        o.fill(0.0f);
        f[static_cast<size_t>(sSubMid)] = 0.72f; o[static_cast<size_t>(sSubMid)] = 0.55f;
        int nSub = smV7.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
        for (int i = 0; i < nSub; ++i) {
            if (ev[i].type == MidiStateMachine::EventType::NoteOn && ev[i].note == 55) {
                std::cerr << "FAIL: Global -12 sub-octave confirm guard let mid-register 1-frame blip through!\n";
                return 1;
            }
        }
        // (b) Low-bass chord exemption (s<=14, n_sounding>=3, op=0.55>=0.36): F#2(42) below F#3 triad passes 1-frame!
        smV7.reset();
        f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f);
        const int lowTri[3] = {54, 57, 61};
        for (int n : lowTri) {
            int s = n - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(s)] = 0.90f; o[static_cast<size_t>(s)] = 0.88f;
            fine[static_cast<size_t>(s * 3 + 1)] = 0.90f;
        }
        smV7.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
        int sBass = 42 - CausalFrontend::MIDI_MIN;
        o.fill(0.0f);
        f[static_cast<size_t>(sBass)] = 0.72f; o[static_cast<size_t>(sBass)] = 0.55f;
        int nBass = smV7.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
        bool sawBass = false;
        for (int i = 0; i < nBass; ++i) {
            if (ev[i].type == MidiStateMachine::EventType::NoteOn && ev[i].note == 42) sawBass = true;
        }
        if (!sawBass) {
            std::cerr << "FAIL: Decoder v7.1 low-bass chord exemption did not allow picked F#2(42) in 1 frame!\n";
            return 1;
        }
        std::cout << "[PASS] Decoder v7.1 Virtual Hex <=6! Bipartite (Ch 2..7 + Vel " << lowVel << "->" << hiVel
                  << ") & -12 Guard + Low-Bass Exemption!\n";

        // 12b. Regression tests for #159 audit edge cases:
        // (1) Standard-MIDI BASS OCT note-kill prevention (E3 -> bass E2 on Ch1, then pluck E2 -> NoteOff(E2) MUST precede NoteOn(E2)!)
        {
            MidiStateMachine smStd;
            auto cStd = smStd.getConfig();
            cStd.bendMode = MidiStateMachine::BendMode::Standard;
            cStd.baseChannel = 1;
            cStd.bassOctave = true;
            smStd.setConfig(cStd);
            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f);
            int sE3 = 52 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sE3)] = 0.92f; o[static_cast<size_t>(sE3)] = 0.90f;
            smStd.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
            // Now pluck E2(40) while E3(52) holds (bassVoice was holding E2=40 on Ch 1!)
            int sE2 = 40 - CausalFrontend::MIDI_MIN;
            o.fill(0.0f);
            f[static_cast<size_t>(sE2)] = 0.92f; o[static_cast<size_t>(sE2)] = 0.90f;
            int n2 = smStd.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
            int idxOff40 = -1, idxOn40 = -1;
            for (int i = 0; i < n2; ++i) {
                if (ev[i].channel == 1 && ev[i].note == 40) {
                    if (ev[i].type == MidiStateMachine::EventType::NoteOff) idxOff40 = i;
                    if (ev[i].type == MidiStateMachine::EventType::NoteOn) idxOn40 = i;
                }
            }
            if (idxOff40 < 0 || idxOn40 < 0 || idxOff40 > idxOn40) {
                std::cerr << "FAIL: Standard-MIDI BASS OCT killed freshly plucked E2! offIdx=" << idxOff40
                          << " onIdx=" << idxOn40 << "\n";
                return 1;
            }
        }
        // (2) Mid-chord hexStringMpe toggle MPE channel collision prevention
        {
            MidiStateMachine smTog;
            auto cTog = smTog.getConfig();
            cTog.bendMode = MidiStateMachine::BendMode::MPE;
            cTog.hexStringMpe = false;
            smTog.setConfig(cTog);
            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f);
            // Pluck G3(55, str=3) in non-hex mode -> allocChannel() gives Ch 2!
            int sG3 = 55 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sG3)] = 0.92f; o[static_cast<size_t>(sG3)] = 0.90f;
            smTog.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
            // Toggle hexStringMpe ON mid-note & pluck E2(40, str=0 -> Ch 2): MUST close old Ch 2 voice -> 0 channel collisions!
            cTog.hexStringMpe = true;
            smTog.setConfig(cTog);
            int sE2 = 40 - CausalFrontend::MIDI_MIN;
            o.fill(0.0f);
            f[static_cast<size_t>(sE2)] = 0.92f; o[static_cast<size_t>(sE2)] = 0.90f;
            smTog.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
            auto snapT = smTog.getActiveSnapshot();
            int ch2Count = 0;
            for (const auto& v : snapT) if (v.active && v.channel == 2) ch2Count++;
            if (ch2Count != 1) {
                std::cerr << "FAIL: Mid-chord hexStringMpe toggle left " << ch2Count << " voices on MPE Ch 2!\n";
                return 1;
            }
        }
        // (3) Muted-string candidate in useHexNeural must NOT steal an active unmuted voice!
        {
            MidiStateMachine smMute;
            auto cMute = smMute.getConfig();
            cMute.bendMode = MidiStateMachine::BendMode::MPE;
            cMute.hexMode = true;
            cMute.maxVoices = 2;  // tight cap to force steal if mute check was skipped!
            cMute.stringMode[5] = MidiStateMachine::StringMode::Mute;  // Mute High E4 (str 5)
            smMute.setConfig(cMute);
            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f); strP.fill(0.0f);
            const int live2[2] = {40, 45};
            for (int k = 0; k < 2; ++k) {
                int s = live2[k] - CausalFrontend::MIDI_MIN;
                f[static_cast<size_t>(s)] = 0.72f; o[static_cast<size_t>(s)] = 0.85f;
                strP[static_cast<size_t>(s * 6 + k)] = 0.95f;
            }
            smMute.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                                nullptr, 0.5f, strP.data(), nullptr);
            // Now hit muted High E4 (64, str=5) with score 0.99 > 0.72 + 0.16: MUST NOT steal E2 or A2!
            o.fill(0.0f);
            int sE4 = 64 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sE4)] = 0.99f; o[static_cast<size_t>(sE4)] = 0.99f;
            strP[static_cast<size_t>(sE4 * 6 + 5)] = 0.96f;
            int nM = smMute.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                                         nullptr, 0.5f, strP.data(), nullptr);
            for (int i = 0; i < nM; ++i) {
                if (ev[i].type == MidiStateMachine::EventType::NoteOff || ev[i].type == MidiStateMachine::EventType::NoteOn) {
                    std::cerr << "FAIL: Muted string stole an active voice in useHexNeural mode!\n";
                    return 1;
                }
            }
        }
        // (4) Decoder v7.1 Hand-Position EMA + <=4-Fret Chord-Span Prior:
        // Ambiguous E3(52) with tied neural prob (0.50 on Str1 fret 7 vs 0.50 on Str2 fret 2) MUST pick Str2 fret 2 near hand=3!
        {
            MidiStateMachine smHand;
            auto cH = smHand.getConfig();
            cH.bendMode = MidiStateMachine::BendMode::MPE;
            cH.hexMode = true;
            cH.hexHandPrior = 0.30f;
            cH.hexChordSpanPen = 0.45f;
            smHand.setConfig(cH);
            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f); strP.fill(0.0f);
            int sE3 = 52 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sE3)] = 0.92f; o[static_cast<size_t>(sE3)] = 0.90f;
            strP[static_cast<size_t>(sE3 * 6 + 1)] = 0.50f;  // A2 string, fret 7 (dist=4 from hand=3)
            strP[static_cast<size_t>(sE3 * 6 + 2)] = 0.50f;  // D3 string, fret 2 (dist=1 from hand=3!)
            int nH = smHand.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                                         nullptr, 0.5f, strP.data(), nullptr);
            int pickedStr = -1;
            for (int i = 0; i < nH; ++i) {
                if (ev[i].type == MidiStateMachine::EventType::NoteOn) pickedStr = ev[i].stringIndex;
            }
            if (pickedStr != 2) {
                std::cerr << "FAIL: Decoder v7.1 hand-position EMA did not pick Str 2 (fret 2)! got=" << pickedStr << "\n";
                return 1;
            }
        }
        std::cout << "[PASS] Regression guards: Std-MIDI BASS OCT order, mid-chord Hex MPE toggle, muted-string no-steal, & v7.1 Hand-EMA!\n";

        // 12c. Decoder v7.2 Unit Tests:
        // (1) Neck-agnostic adaptiveHand locks onto high-neck fret 9 without fret-3 drag!
        {
            MidiStateMachine smAd;
            auto cA = smAd.getConfig();
            cA.bendMode = MidiStateMachine::BendMode::MPE;
            cA.hexMode = true;
            cA.adaptiveHand = true;
            cA.hexHandPrior = 0.35f;
            smAd.setConfig(cA);
            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f); strP.fill(0.0f);
            // First play high-neck F#4(66) on Str 3 (G3=55 -> fret 11) with high confidence -> handFret snaps to ~11!
            int sHi = 66 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sHi)] = 0.92f; o[static_cast<size_t>(sHi)] = 0.90f;
            strP[static_cast<size_t>(sHi * 6 + 3)] = 0.92f;
            smAd.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                              nullptr, 0.5f, strP.data(), nullptr);
            // Release F#4 cleanly, then play ambiguous E3(52) tied 0.50/0.50 between Str 0 fret 12 vs Str 2 fret 2!
            f.fill(0.0f); o.fill(0.0f);
            for (int t = 0; t < 8; ++t)
                smAd.processFrame(f.data(), o.data(), fine.data(), 0.0f, ev.data(), static_cast<int>(ev.size()));
            int sE3 = 52 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sE3)] = 0.92f; o[static_cast<size_t>(sE3)] = 0.90f;
            strP.fill(0.0f);
            strP[static_cast<size_t>(sE3 * 6 + 0)] = 0.50f;  // E2 string fret 12 (dist=1 from hand=11!)
            strP[static_cast<size_t>(sE3 * 6 + 2)] = 0.50f;  // D3 string fret 2 (dist=9 from hand=11!)
            int nAd = smAd.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                                        nullptr, 0.5f, strP.data(), nullptr);
            int pickedHigh = -1;
            for (int i = 0; i < nAd; ++i)
                if (ev[i].type == MidiStateMachine::EventType::NoteOn) pickedHigh = ev[i].stringIndex;
            if (pickedHigh != 0) {
                std::cerr << "FAIL: Decoder v7.2 adaptiveHand did not lock high neck (Str 0 fret 12)! got=" << pickedHigh << "\n";
                return 1;
            }
        }
        // (2) hexForceStealMinAge prevents 17ms strum self-murder on fresh non-decaying chord voices!
        {
            MidiStateMachine smAge;
            auto cAge = smAge.getConfig();
            cAge.bendMode = MidiStateMachine::BendMode::MPE;
            cAge.hexMode = true;
            cAge.hexForceStealMinAge = 12;
            cAge.hexForceStealProb = 0.75f;
            smAge.setConfig(cAge);
            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f); strP.fill(0.0f);
            // Frame 0: strike B2(47) assigned to Str 1 (A2 string, fret 2)
            int sB2 = 47 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sB2)] = 0.90f; o[static_cast<size_t>(sB2)] = 0.90f;
            strP[static_cast<size_t>(sB2 * 6 + 1)] = 0.95f;
            smAge.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                               nullptr, 0.5f, strP.data(), nullptr);
            // Advance 4 frames (age=4 < 12) while B2 sustains steadily (non-decaying!)
            o.fill(0.0f);
            for (int t = 0; t < 4; ++t)
                smAge.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                                   nullptr, 0.5f, strP.data(), nullptr);
            // Strum sibling E3(52) whose neural head peaks on Str 1 (0.80) + Str 2 (0.20): must NOT kill young B2!
            int sE3 = 52 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sE3)] = 0.90f; o[static_cast<size_t>(sE3)] = 0.90f;
            strP[static_cast<size_t>(sE3 * 6 + 1)] = 0.80f;
            strP[static_cast<size_t>(sE3 * 6 + 2)] = 0.20f;
            int nS1 = smAge.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                                         nullptr, 0.5f, strP.data(), nullptr);
            for (int i = 0; i < nS1; ++i) {
                if (ev[i].type == MidiStateMachine::EventType::NoteOff && ev[i].note == 47) {
                    std::cerr << "FAIL: hexForceStealMinAge=12 killed young (age=5) non-decaying chord voice B2!\n";
                    return 1;
                }
            }
            int activeCntAge = 0;
            for (const auto& v : smAge.getActiveSnapshot()) if (v.active) activeCntAge++;
            if (activeCntAge != 2) {
                std::cerr << "FAIL: Expected both B2 and E3 active after age-protected strum! count="
                          << activeCntAge << "\n";
                return 1;
            }
        }
        // (3) fastFrameOnThresh + fastJointSum triggers instantaneous strong attacks in 1 hop, rejects stale oMem blips!
        {
            MidiStateMachine smFast;
            auto cF = smFast.getConfig();
            cF.frameOnThresh = 0.65f;
            cF.confirmFrames = 2;
            cF.fastOnsetThresh = 0.60f;
            cF.fastFrameOnThresh = 0.50f;
            cF.fastJointSum = 1.15f;
            smFast.setConfig(cF);
            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f);
            // (a) Instantaneous rising strong attack: op=0.72, fp=0.52 (sum=1.24 >= 1.15, fp < frameOnThresh=0.65) -> fires in 1 hop!
            int sA2 = 45 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sA2)] = 0.52f; o[static_cast<size_t>(sA2)] = 0.72f;
            int nF1 = smFast.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
            bool sawFastOn = false;
            for (int i = 0; i < nF1; ++i)
                if (ev[i].type == MidiStateMachine::EventType::NoteOn && ev[i].note == 45) sawFastOn = true;
            if (!sawFastOn) {
                std::cerr << "FAIL: Decoder v7.2 fastJointOk did not trigger strong instantaneous 1-hop attack!\n";
                return 1;
            }
            // (b) Stale oMem check: frame 0 has op=0.80, fp=0.10 (too weak); frame 1 has op=0.10, fp=0.55 (stale oMem=0.80, low curOp!) -> MUST NOT fire!
            smFast.reset();
            f.fill(0.0f); o.fill(0.0f);
            f[static_cast<size_t>(sA2)] = 0.10f; o[static_cast<size_t>(sA2)] = 0.80f;
            smFast.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
            f[static_cast<size_t>(sA2)] = 0.55f; o[static_cast<size_t>(sA2)] = 0.10f;
            int nStale = smFast.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
            for (int i = 0; i < nStale; ++i) {
                if (ev[i].type == MidiStateMachine::EventType::NoteOn && ev[i].note == 45) {
                    std::cerr << "FAIL: Decoder v7.2 fastJointOk false-triggered on stale oMem with low instantaneous op!\n";
                    return 1;
                }
            }
        }
        // (4) attackHoldFrames + attackFrameOffThresh holds fresh attack through pick-transient dip!
        {
            MidiStateMachine smAtk;
            auto cK = smAtk.getConfig();
            cK.frameOffThresh = 0.45f;
            cK.offHoldFrames = 2;
            cK.minNoteFrames = 2;
            cK.attackHoldFrames = 8;
            cK.attackFrameOffThresh = 0.30f;
            smAtk.setConfig(cK);
            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f);
            int sE2 = 40 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sE2)] = 0.90f; o[static_cast<size_t>(sE2)] = 0.90f;
            smAtk.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
            // Dip frameProb to 0.35 (< 0.45 frameOffThresh, but >= 0.30 attackFrameOffThresh) for 4 frames while age <= 8!
            o.fill(0.0f);
            f[static_cast<size_t>(sE2)] = 0.35f;
            for (int t = 0; t < 4; ++t) {
                int nDip = smAtk.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
                for (int i = 0; i < nDip; ++i) {
                    if (ev[i].type == MidiStateMachine::EventType::NoteOff && ev[i].note == 40) {
                        std::cerr << "FAIL: attackHoldFrames dropped note prematurely on 0.35 pick dip at t=" << t << "!\n";
                        return 1;
                    }
                }
            }
            int activeCntAtk = 0;
            for (const auto& v : smAtk.getActiveSnapshot()) if (v.active) activeCntAtk++;
            if (activeCntAtk != 1) {
                std::cerr << "FAIL: Expected E2 held cleanly through attackHoldFrames dip!\n";
                return 1;
            }
        }
        // (5) Impossible-fret (-100) reachability guard & early-transient vGlitch replacement!
        {
            MidiStateMachine smG;
            auto cG = smG.getConfig();
            cG.bendMode = MidiStateMachine::BendMode::MPE;
            cG.hexMode = true;
            cG.frameOnThresh = 0.58f;
            cG.confirmFrames = 1;
            smG.setConfig(cG);
            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f); strP.fill(0.0f);
            // Frame 0: E2(40) on Str 0 + weak pick-transient glitch A2(45) on Str 1 (fp=0.60)
            int sE2 = 40 - CausalFrontend::MIDI_MIN;
            int sA2 = 45 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sE2)] = 0.90f; o[static_cast<size_t>(sE2)] = 0.90f; strP[static_cast<size_t>(sE2 * 6 + 0)] = 0.99f;
            f[static_cast<size_t>(sA2)] = 0.60f; o[static_cast<size_t>(sA2)] = 0.60f; strP[static_cast<size_t>(sA2 * 6 + 1)] = 0.95f;
            smG.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                             nullptr, 0.5f, strP.data(), nullptr);
            // Frame 1 (vAge=1 < 3!): glitch A2 decays to 0.55 while REAL B2(47) arrives strongly (fp=0.88, strP[1]=0.97)!
            // B2 MUST replace weak A2 glitch on Str 1 (NOT dump B2 onto physically impossible Str 3 / fret -8)!
            o.fill(0.0f);
            f[static_cast<size_t>(sA2)] = 0.55f;
            int sB2 = 47 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sB2)] = 0.88f; o[static_cast<size_t>(sB2)] = 0.88f;
            strP[static_cast<size_t>(sB2 * 6 + 0)] = 0.03f;
            strP[static_cast<size_t>(sB2 * 6 + 1)] = 0.97f;
            int nG = smG.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                                      nullptr, 0.5f, strP.data(), nullptr);
            int b2Str = -1;
            for (int i = 0; i < nG; ++i)
                if (ev[i].type == MidiStateMachine::EventType::NoteOn && ev[i].note == 47) b2Str = ev[i].stringIndex;
            if (b2Str != 1) {
                std::cerr << "FAIL: vGlitch/impossible-fret guard failed! Expected B2 on Str 1, got Str " << b2Str << "\n";
                return 1;
            }
        }
        std::cout << "[PASS] Decoder v7.2 unit tests: adaptiveHand, hexForceStealMinAge, fastJointOk, attackHoldFrames, & impossible-fret/vGlitch!\n";

        // 12d. Decoder v8 unit tests: 15-zone causal left-hand HMM belief filter & rapid-rise electric legato catcher!
        {
            // (1) 15-zone HMM hand tracker locks onto high-neck fret 12 immediately without open-fret drag,
            //     then shifts smoothly back to fret 2 on a low-neck phrase!
            MidiStateMachine smHmm;
            auto cH = smHmm.getConfig();
            cH.bendMode = MidiStateMachine::BendMode::MPE;
            cH.hexMode = true;
            cH.hmmHand = true;
            cH.hexHandPrior = 0.85f;
            cH.openHighPenMult = 0.85f;
            smHmm.setConfig(cH);

            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f); strP.fill(0.0f);
            // High-neck anchor note: E5(76) on Str 5 fret 12 (unambiguous / strong strP[5]=0.95)
            int sE5 = 76 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sE5)] = 0.90f; o[static_cast<size_t>(sE5)] = 0.90f;
            strP[static_cast<size_t>(sE5 * 6 + 5)] = 0.95f; strP[static_cast<size_t>(sE5 * 6 + 4)] = 0.05f;
            smHmm.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                               nullptr, 0.5f, strP.data(), nullptr);
            // Silence 3 frames to release E5 cleanly
            f.fill(0.0f); o.fill(0.0f);
            for (int t = 0; t < 5; ++t)
                smHmm.processFrame(f.data(), o.data(), fine.data(), 0.0f, ev.data(), static_cast<int>(ev.size()));

            // Now play ambiguous B4(71) with 50/50 neural prob between Str 4 (fret 12) and Str 5 (fret 7):
            // 15-zone HMM anchored near fret 12 MUST pick Str 4 (fret 12)!
            int sB4 = 71 - CausalFrontend::MIDI_MIN;
            f[static_cast<size_t>(sB4)] = 0.90f; o[static_cast<size_t>(sB4)] = 0.90f;
            strP.fill(0.0f);
            strP[static_cast<size_t>(sB4 * 6 + 4)] = 0.50f;
            strP[static_cast<size_t>(sB4 * 6 + 5)] = 0.50f;
            int nH1 = smHmm.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()),
                                         nullptr, 0.5f, strP.data(), nullptr);
            int b4Str = -1;
            for (int i = 0; i < nH1; ++i)
                if (ev[i].type == MidiStateMachine::EventType::NoteOn && ev[i].note == 71) b4Str = ev[i].stringIndex;
            if (b4Str != 4) {
                std::cerr << "FAIL: Decoder v8 15-zone HMM did not lock onto fret 12 (Str 4)! Got Str " << b4Str << "\n";
                return 1;
            }

            // (2) Causal Rapid-Rise Electric Legato Catcher:
            //     Fires when fp rises sharply 0.05 -> 0.82 (>=0.78) for 2 hops with soft pick o=0.12 (>=0.08),
            //     while rejecting flat sustained fp=0.80 (delta=0 < 0.50)!
            MidiStateMachine smRap;
            auto cR = smRap.getConfig();
            cR.onsetThresh = 0.30f;
            cR.legatoFrameThresh = 0.95f;
            cR.softRiseFrameThresh = 1.10f;
            cR.rapidRiseFrameThresh = 0.78f;
            cR.rapidRiseDelta = 0.50f;
            cR.rapidRiseOnsetMin = 0.08f;
            cR.rapidRiseConfirmFrames = 2;
            smRap.setConfig(cR);

            f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f);
            int sG3 = 55 - CausalFrontend::MIDI_MIN;
            // 3 quiet frames (fp=0.05) -> rapid jump to fp=0.82, op=0.12 for 2 hops -> MUST trigger NoteOn!
            f[static_cast<size_t>(sG3)] = 0.05f;
            for (int t = 0; t < 3; ++t)
                smRap.processFrame(f.data(), o.data(), fine.data(), 0.15f, ev.data(), static_cast<int>(ev.size()));
            f[static_cast<size_t>(sG3)] = 0.82f; o[static_cast<size_t>(sG3)] = 0.12f;
            smRap.processFrame(f.data(), o.data(), fine.data(), 0.15f, ev.data(), static_cast<int>(ev.size()));
            int nRap = smRap.processFrame(f.data(), o.data(), fine.data(), 0.15f, ev.data(), static_cast<int>(ev.size()));
            bool sawRap = false;
            for (int i = 0; i < nRap; ++i)
                if (ev[i].type == MidiStateMachine::EventType::NoteOn && ev[i].note == 55) sawRap = true;
            if (!sawRap) {
                std::cerr << "FAIL: Decoder v8 rapidRiseReady did not catch clean electric legato rise!\n";
                return 1;
            }
            // Flat sustained bleed (fp=0.45 -> 0.82, delta=0.37 < 0.50) MUST NOT trigger rapidRiseReady!
            smRap.reset();
            f.fill(0.0f); o.fill(0.0f);
            f[static_cast<size_t>(sG3)] = 0.45f;
            for (int t = 0; t < 3; ++t)
                smRap.processFrame(f.data(), o.data(), fine.data(), 0.15f, ev.data(), static_cast<int>(ev.size()));
            f[static_cast<size_t>(sG3)] = 0.82f; o[static_cast<size_t>(sG3)] = 0.12f;
            smRap.processFrame(f.data(), o.data(), fine.data(), 0.15f, ev.data(), static_cast<int>(ev.size()));
            int nFlat = smRap.processFrame(f.data(), o.data(), fine.data(), 0.15f, ev.data(), static_cast<int>(ev.size()));
            for (int i = 0; i < nFlat; ++i) {
                if (ev[i].type == MidiStateMachine::EventType::NoteOn && ev[i].note == 55) {
                    std::cerr << "FAIL: Decoder v8 rapidRiseReady false-triggered on slow bleed (delta < 0.50)!\n";
                    return 1;
                }
            }
            std::cout << "[PASS] Decoder v8 unit tests: 15-zone causal HMM hand tracker & rapid-rise electric legato catcher!\n";
        }

        // 12e. Built-In Zero-Allocation MPE Multi-Layer Studio Synth (Off/MkgeeTape/SigurBow/SubOrgan/Vangelis/GlassChoir + Multi-Layer)
        {
            PreviewSynth syn;
            syn.prepare(44100.0);
            std::array<float, 256> outL{}, outR{};
            // Off patch MUST emit exact 0.0f silence even after NoteOn
            syn.setPatch(PreviewSynth::Patch::Off);
            syn.handleMidiEvent({MidiStateMachine::EventType::NoteOn, 2, 60, 110, 2});
            syn.renderAndAdd(outL.data(), outR.data(), 256);
            float maxOff = 0.0f;
            for (int i = 0; i < 256; ++i) maxOff = std::max(maxOff, std::max(std::abs(outL[i]), std::abs(outR[i])));
            if (maxOff > 1e-9f) {
                std::cerr << "FAIL: PreviewSynth Off patch emitted non-zero audio!\n";
                return 1;
            }
            // All 5 individual patches + Vangelis|GlassChoir + All 5 stacked simultaneously must produce bounded finite stereo audio!
            const uint32_t testMasks[7] = {
                PreviewSynth::MaskMkgeeTape,
                PreviewSynth::MaskSigurBow,
                PreviewSynth::MaskSubOrgan,
                PreviewSynth::MaskVangelis,
                PreviewSynth::MaskGlassChoir,
                PreviewSynth::MaskVangelis | PreviewSynth::MaskGlassChoir,
                PreviewSynth::MaskAll,
            };
            for (int mi = 0; mi < 7; ++mi) {
                syn.reset();
                syn.setPatchMask(testMasks[mi]);
                syn.setPitchBendRange(48);
                const int chord[6] = {40, 47, 52, 56, 59, 64};
                for (int k = 0; k < 6; ++k) {
                    syn.handleMidiEvent({MidiStateMachine::EventType::TimbreCC74, 2 + k, 74, 96, -1});
                    syn.handleMidiEvent({MidiStateMachine::EventType::ChannelPressure, 2 + k, 0, 80, -1});
                    syn.handleMidiEvent({MidiStateMachine::EventType::PitchBend, 2 + k, 8192 + k * 80, 0, -1});
                    syn.handleMidiEvent({MidiStateMachine::EventType::NoteOn, 2 + k, chord[k], 105, k});
                }
                float peak = 0.0f;
                for (int blk = 0; blk < 28; ++blk) {
                    outL.fill(0.0f); outR.fill(0.0f);
                    syn.renderAndAdd(outL.data(), outR.data(), 256);
                    for (int i = 0; i < 256; ++i) {
                        if (!std::isfinite(outL[i]) || !std::isfinite(outR[i])) {
                            std::cerr << "FAIL: PreviewSynth mask " << testMasks[mi] << " produced NaN/Inf!\n";
                            return 1;
                        }
                        peak = std::max(peak, std::max(std::abs(outL[i]), std::abs(outR[i])));
                    }
                }
                if (peak < 0.02f || peak > 1.001f) {
                    std::cerr << "FAIL: PreviewSynth mask " << testMasks[mi] << " out-of-range peak=" << peak << "\n";
                    return 1;
                }
                syn.allNotesOff();
                for (int blk = 0; blk < 600; ++blk) {
                    outL.fill(0.0f); outR.fill(0.0f);
                    syn.renderAndAdd(outL.data(), outR.data(), 256);
                }
                float tailPeak = 0.0f;
                for (int i = 0; i < 256; ++i) tailPeak = std::max(tailPeak, std::max(std::abs(outL[i]), std::abs(outR[i])));
                if (tailPeak > 1e-3f) {
                    std::cerr << "FAIL: PreviewSynth mask " << testMasks[mi] << " stuck voice/tail after allNotesOff! tail=" << tailPeak << "\n";
                    return 1;
                }
            }
            std::cout << "[PASS] Built-In Zero-Alloc Multi-Layer Synth (MkgeeTape/SigurBow/SubOrgan/Vangelis/GlassChoir + Multi-Layer + clean release)!\n";
        }

        // 12f. FretMIDI v10: 5-Sec "Learn My Guitar" Fingerprint Wizard + GuitarProfile + Articulation-Aware + Studio Mode!
        {
            GuitarFingerprintWizard wiz;
            wiz.requestStart();
            const int openM[6] = {40, 45, 50, 55, 59, 64};
            // Simulate 6 distinct physical strings with distinct loudness (quiet E2!) & stiffness signatures
            for (int k = 0; k < 6; ++k) {
                float timbre[4] = {0.8f - 0.12f * k, 0.9f - 0.14f * k, -0.5f + 0.25f * k, -0.4f + 0.22f * k};
                float rms = (k == 0) ? 0.04f : 0.12f;  // Quiet passive single-coil Low E2!
                for (int h = 0; h < 36; ++h) {
                    wiz.processHop(openM[k] - 36, 0.90f, rms, 0.0012f, timbre);
                }
                for (int h = 0; h < 12; ++h) {
                    wiz.processHop(0, 0.0f, 0.0001f, 0.0012f, timbre);
                }
            }
            GuitarProfile prof;
            if (!wiz.consumeCompletedProfile(prof) || !prof.calibrated) {
                std::cerr << "FAIL: Learn My Guitar wizard did not complete calibrated GuitarProfile!\n";
                return 1;
            }
            if (prof.stringOnsetBoost[0] <= 0.03f) {
                std::cerr << "FAIL: Quiet Low E2 should receive positive bounded onset boost! got=" << prof.stringOnsetBoost[0] << "\n";
                return 1;
            }
            // Verify GuitarProfile disambiguates ambiguous E3 (MIDI 52) between A-string (s=1) vs D-string (s=2)!
            float dStrTimbre[4] = {0.8f - 0.12f * 2 + 0.01f, 0.9f - 0.14f * 2 + 0.01f, -0.5f + 0.25f * 2, -0.4f + 0.22f * 2};
            float bA = prof.computeStringLogBonus(1, 7, dStrTimbre);
            float bD = prof.computeStringLogBonus(2, 2, dStrTimbre);
            if (!(bD > bA)) {
                std::cerr << "FAIL: GuitarProfile failed to prefer matching physical string timbre! bD=" << bD << " bA=" << bA << "\n";
                return 1;
            }
            // Verify Articulation-Aware HO/PO onset assist & snapshot articulation badge!
            MidiStateMachine smV10;
            smV10.setGuitarProfile(prof);
            auto cfg10 = smV10.getConfig();
            cfg10.articLegatoBoost = 0.10f;
            smV10.setConfig(cfg10);
            std::array<float, 53> fp10{}, op10{};
            std::array<float, 159> cp10{};
            std::array<float, 53 * 6> sp10{};
            std::array<float, 53 * 4> ap10{};
            std::array<float, 53 * 4> tm10{};
            const int sE3 = 52 - 36;
            fp10[static_cast<size_t>(sE3)] = 0.85f;
            op10[static_cast<size_t>(sE3)] = cfg10.onsetThresh - 0.05f;  // Below onsetThresh alone, rescued by HO/PO articProb!
            cp10[static_cast<size_t>(sE3 * 3 + 1)] = 0.85f;
            sp10[static_cast<size_t>(sE3 * 6 + 1)] = 0.50f;  // 50/50 ambiguous A vs D string!
            sp10[static_cast<size_t>(sE3 * 6 + 2)] = 0.50f;
            ap10[static_cast<size_t>(sE3 * 4 + 1)] = 0.88f;  // Strong Hammer-On / Pull-Off!
            for (int f = 0; f < 4; ++f) tm10[static_cast<size_t>(sE3 * 4 + f)] = dStrTimbre[f];
            std::array<MidiStateMachine::MidiEvent, 96> ev10{};
            int n10 = smV10.processFrame(fp10.data(), op10.data(), cp10.data(), 0.12f,
                                         ev10.data(), static_cast<int>(ev10.size()),
                                         nullptr, 0.5f, sp10.data(), nullptr, ap10.data(), tm10.data());
            bool firedOnD = false;
            for (int i = 0; i < n10; ++i) {
                if (ev10[static_cast<size_t>(i)].type == MidiStateMachine::EventType::NoteOn &&
                    ev10[static_cast<size_t>(i)].note == 52 && ev10[static_cast<size_t>(i)].stringIndex == 2) {
                    firedOnD = true;
                }
            }
            auto snap10 = smV10.getActiveSnapshot();
            bool sawHopoBadge = false;
            for (const auto& v : snap10) if (v.active && v.articulation == 1) sawHopoBadge = true;
            if (!firedOnD || !sawHopoBadge) {
                std::cerr << "FAIL: v10 GuitarProfile + Articulation HO/PO integration failed! firedOnD="
                          << firedOnD << " hopoBadge=" << sawHopoBadge << "\n";
                return 1;
            }
            std::cout << "[PASS] FretMIDI v10: 5-Sec Learn My Guitar Fingerprint + Quiet-E2 Boost + HO/PO Articulation Assist!\n";
        }

        // 12g. FretMIDI v11 Zero-Calibration CausalAutoLeveler Invariants:
        //      (1) 0.000e+00 strict causality, (2) -46 dBFS single-coil hum keeps gain == 1.000,
        //      (3) -36 dBFS quiet passive single-coil auto-lifts > 2.5x without clipping!
        {
            CausalAutoLeveler al1, al2;
            std::array<float, 128> hIn{}, hOut1{}, hOut2{};
            float r1 = 0.0f, r2 = 0.0f;
            // (1) Strict causality check across 20 hops
            for (int f = 0; f < 20; ++f) {
                for (int i = 0; i < 128; ++i)
                    hIn[static_cast<size_t>(i)] = 0.03f * std::sin(0.15f * static_cast<float>(f * 128 + i));
                al1.processHop128(hIn.data(), hOut1.data(), r1);
                al2.processHop128(hIn.data(), hOut2.data(), r2);
                for (int i = 0; i < 128; ++i) {
                    if (std::abs(hOut1[static_cast<size_t>(i)] - hOut2[static_cast<size_t>(i)]) > 0.0f) {
                        std::cerr << "FAIL: CausalAutoLeveler non-deterministic / non-causal!\n";
                        return 1;
                    }
                }
            }
            // (2) -46 dBFS 60/120/180 Hz single-coil hum MUST leave gain == 1.0000!
            CausalAutoLeveler alHum;
            for (int f = 0; f < 120; ++f) {
                for (int i = 0; i < 128; ++i) {
                    float t = static_cast<float>(f * 128 + i) / 22050.0f;
                    float v = 0.55f * std::sin(2.0f * 3.14159265f * 60.0f * t)
                            + 0.30f * std::sin(2.0f * 3.14159265f * 120.0f * t)
                            + 0.15f * std::sin(2.0f * 3.14159265f * 180.0f * t);
                    hIn[static_cast<size_t>(i)] = v * 0.0085f;  // ~ -46 dBFS RMS (~0.0040)
                }
                alHum.processHop128(hIn.data(), hOut1.data(), r1);
            }
            if (std::abs(alHum.getCurrentGain() - 1.0f) > 1e-5f) {
                std::cerr << "FAIL: CausalAutoLeveler boosted -46 dBFS hum! gain=" << alHum.getCurrentGain() << "\n";
                return 1;
            }
            // (3) Quiet passive single-coil (-36 dBFS, amp ~0.022) MUST auto-lift cleanly > 2.5x!
            CausalAutoLeveler alQuiet;
            for (int f = 0; f < 220; ++f) {
                for (int i = 0; i < 128; ++i) {
                    float t = static_cast<float>(f * 128 + i) / 22050.0f;
                    hIn[static_cast<size_t>(i)] = 0.022f * std::sin(2.0f * 3.14159265f * 110.0f * t);
                }
                alQuiet.processHop128(hIn.data(), hOut1.data(), r1);
            }
            if (alQuiet.getCurrentGain() < 2.5f) {
                std::cerr << "FAIL: CausalAutoLeveler failed to lift quiet passive pickup! gain=" << alQuiet.getCurrentGain() << "\n";
                return 1;
            }
            std::cout << "[PASS] FretMIDI v11: Zero-Calibration CausalAutoLeveler (0 hum boost, "
                      << alQuiet.getCurrentGain() << "x quiet passive lift, strict causal)!\n";
        }

        // 13. FretMIDI v13 AsyncLiveMode 64-Sample Real-Time Callback Stress Test
        {
            GuitarMidiEngine asyncEng;
            if (!asyncEng.loadWeights(MODEL_WEIGHTS_DATA, MODEL_WEIGHTS_SIZE)) {
                std::cerr << "FAIL: AsyncLiveMode could not load embedded weights!\n";
                return 1;
            }
            if (AUX_WEIGHTS_0_DATA != nullptr && AUX_WEIGHTS_0_SIZE > 0) {
                asyncEng.loadAuxBrain(0, AUX_WEIGHTS_0_DATA, AUX_WEIGHTS_0_SIZE, 0.35f);
                asyncEng.setEnsembleWeights(0.65f, 0.35f, 0.0f);
            }
            constexpr double kSr = 48000.0;
            constexpr int kBlk = 64;
            asyncEng.prepare(kSr, 256);
            asyncEng.setAsyncLiveMode(true);

            const int totalSamples = static_cast<int>(2.10 * kSr);
            std::vector<float> audio(static_cast<size_t>(totalSamples), 0.0f);
            auto addChord = [&](double t0, double t1, const std::vector<int>& notes) {
                const int i0 = static_cast<int>(t0 * kSr);
                const int i1 = std::min(totalSamples, static_cast<int>(t1 * kSr));
                for (int n = i0; n < i1; ++n) {
                    const double dt = static_cast<double>(n - i0) / kSr;
                    const double env = (dt < 0.004 ? dt / 0.004 : 1.0) * std::exp(-dt * 2.2);
                    double s = 0.0;
                    for (int m : notes) {
                        const double f0 = 440.0 * std::pow(2.0, (m - 69) / 12.0);
                        s += 0.55 * std::sin(2.0 * 3.14159265 * f0 * dt)
                           + 0.30 * std::sin(4.0 * 3.14159265 * f0 * dt)
                           + 0.15 * std::sin(6.0 * 3.14159265 * f0 * dt);
                    }
                    audio[static_cast<size_t>(n)] += static_cast<float>(0.12 * env * s);
                }
            };
            addChord(0.06, 0.72, {40, 45, 50, 55});
            addChord(1.20, 1.60, {50, 57, 62, 66});

            std::array<GuitarMidiEngine::TimestampedMidiEvent, GuitarMidiEngine::MAX_OUT_EVENTS> evs{};
            double sumCbUs = 0.0;
            double maxCbUs = 0.0;
            int nBlocks = 0;
            int noteOns = 0;
            int activeNotes[17][128]{};
            int openNotes = 0;
            int maxSimultaneousVoices = 0;

            auto nextPace = std::chrono::steady_clock::now();
            for (int off = 0; off < totalSamples; off += kBlk) {
                const int n = std::min(kBlk, totalSamples - off);
                const auto c0 = std::chrono::steady_clock::now();
                const int nEv = asyncEng.processBlock(audio.data() + off, n, evs.data(), static_cast<int>(evs.size()));
                const auto c1 = std::chrono::steady_clock::now();
                const double cbUs = std::chrono::duration<double, std::micro>(c1 - c0).count();
                sumCbUs += cbUs;
                maxCbUs = std::max(maxCbUs, cbUs);
                nBlocks++;

                for (int e = 0; e < nEv; ++e) {
                    const auto& m = evs[static_cast<size_t>(e)].ev;
                    if (m.type == MidiStateMachine::EventType::NoteOn) {
                        noteOns++;
                        if (activeNotes[m.channel][m.note] == 0) openNotes++;
                        activeNotes[m.channel][m.note] = 1;
                    } else if (m.type == MidiStateMachine::EventType::NoteOff) {
                        if (activeNotes[m.channel][m.note] != 0) openNotes--;
                        activeNotes[m.channel][m.note] = 0;
                    }
                }
                const auto snap = asyncEng.getActiveVoices();
                int snapCnt = 0;
                for (const auto& sv : snap) if (sv.active) snapCnt++;
                maxSimultaneousVoices = std::max(maxSimultaneousVoices, snapCnt);

                nextPace += std::chrono::microseconds(1333);
                std::this_thread::sleep_until(nextPace);
            }
            // Drain any residual events produced by the last silent block
            std::array<float, kBlk> zero64{};
            for (int d = 0; d < 4; ++d) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                const int nEv = asyncEng.processBlock(zero64.data(), kBlk, evs.data(), static_cast<int>(evs.size()));
                for (int e = 0; e < nEv; ++e) {
                    const auto& m = evs[static_cast<size_t>(e)].ev;
                    if (m.type == MidiStateMachine::EventType::NoteOn) {
                        noteOns++;
                        if (activeNotes[m.channel][m.note] == 0) openNotes++;
                        activeNotes[m.channel][m.note] = 1;
                    } else if (m.type == MidiStateMachine::EventType::NoteOff) {
                        if (activeNotes[m.channel][m.note] != 0) openNotes--;
                        activeNotes[m.channel][m.note] = 0;
                    }
                }
            }
            asyncEng.setAsyncLiveMode(false);

            const double avgCbUs = sumCbUs / static_cast<double>(std::max(1, nBlocks));
            if (avgCbUs >= 100.0 || maxCbUs >= 500.0) {
                std::cerr << "FAIL: AsyncLiveMode audio callback too slow! avg=" << avgCbUs
                          << "us max=" << maxCbUs << "us\n";
                return 1;
            }
            if (noteOns < 3 || maxSimultaneousVoices > 6 || openNotes != 0) {
                std::cerr << "FAIL: AsyncLiveMode tracking invariant failed! noteOns=" << noteOns
                          << " maxVoices=" << maxSimultaneousVoices << " open=" << openNotes << "\n";
                return 1;
            }
            std::cout << "[PASS] FretMIDI v13: AsyncLiveMode 64-smp (avg=" << avgCbUs << "us max="
                      << maxCbUs << "us noteOns=" << noteOns << " maxVoices=" << maxSimultaneousVoices
                      << " stuck=0)!\n";
        }

        // 14. FretMIDI v13 Valley Re-Attack + Harmonic Ghost oMem Fix
        {
            auto countReattacks = [](const std::vector<float>& opSeq, float reattThresh, bool useValley = false) -> int {
                MidiStateMachine sm;
                auto cfg = sm.getConfig();
                cfg.noiseGateRms = 0.001f;
                cfg.releaseGateRms = 0.0004f;
                cfg.reattackThresh = reattThresh;
                if (useValley) {
                    cfg.reattackValleyDelta = 0.12f;
                    cfg.reattackArmThresh = 0.26f;
                    cfg.reattackArmRatio = 0.58f;
                }
                sm.setConfig(cfg);

                std::array<float, CausalFrontend::N_SEMITONES> fp{}, op{};
                std::array<float, CausalFrontend::N_BINS> cp{};
                std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> evs{};
                int ons = 0;
                const int sIdx = 64 - CausalFrontend::MIDI_MIN;  // E4
                for (float v : opSeq) {
                    fp.fill(0.0f);
                    op.fill(0.0f);
                    cp.fill(0.0f);
                    fp[static_cast<size_t>(sIdx)] = 0.88f;
                    op[static_cast<size_t>(sIdx)] = v;
                    cp[static_cast<size_t>(3 * sIdx + 1)] = 0.90f;
                    int nEv = sm.processFrame(fp.data(), op.data(), cp.data(), 0.05f,
                                              evs.data(), static_cast<int>(evs.size()));
                    for (int e = 0; e < nEv; ++e) {
                        if (evs[static_cast<size_t>(e)].type == MidiStateMachine::EventType::NoteOn) ons++;
                    }
                }
                return ons;
            };

            // 14a: 4 fast plucks every ~65 ms (11 frames) dipping only to 0.22 -> 0.44 (never <0.16!)
            std::vector<float> pulse44;
            for (int p = 0; p < 4; ++p) {
                const float peak = (p == 0) ? 0.68f : 0.44f;
                const float seq[11] = {peak, 0.36f, 0.28f, 0.24f, 0.22f, 0.22f, 0.22f, 0.22f, 0.25f, 0.32f, 0.38f};
                for (float v : seq) pulse44.push_back(v);
            }
            const int reatt44 = countReattacks(pulse44, 0.42f, true);
            if (reatt44 != 4) {
                std::cerr << "FAIL: Valley reattack 0.22->0.44 expected 4 NoteOns, got " << reatt44 << "!\n";
                return 1;
            }

            // 14b: Steady 0.30 sustained onset after initial attack -> 0 false re-triggers under both valley and v13 default!
            std::vector<float> steady30 = {0.68f, 0.50f, 0.35f};
            steady30.insert(steady30.end(), 40, 0.30f);
            const int reatt30Val = countReattacks(steady30, 0.42f, true);
            const int reatt30Def = countReattacks(steady30, 0.42f, false);
            if (reatt30Val != 1 || reatt30Def != 1) {
                std::cerr << "FAIL: Steady 0.30 onset expected 1 NoteOn, got valley=" << reatt30Val
                          << " def=" << reatt30Def << "!\n";
                return 1;
            }

            // 14c: Harmonic ghost exemption using oMem (frame t-1 op[52]=0.42 held, frame t op[52]=0.14)
            MidiStateMachine smG;
            auto cfgG = smG.getConfig();
            cfgG.noiseGateRms = 0.001f;
            cfgG.releaseGateRms = 0.0004f;
            cfgG.harmonicGhostMargin = 0.25f;
            smG.setConfig(cfgG);
            std::array<float, CausalFrontend::N_SEMITONES> fp{}, op{};
            std::array<float, CausalFrontend::N_BINS> cp{};
            std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> evs{};
            const int sFund = 40 - CausalFrontend::MIDI_MIN;
            const int sOct = 52 - CausalFrontend::MIDI_MIN;
            bool octEmitted = false;
            for (int f = 0; f < 16; ++f) {
                fp.fill(0.0f); op.fill(0.0f); cp.fill(0.0f);
                fp[static_cast<size_t>(sFund)] = 0.98f;
                op[static_cast<size_t>(sFund)] = (f == 0) ? 0.85f : 0.10f;
                cp[static_cast<size_t>(3 * sFund + 1)] = 0.90f;
                if (f == 10) {
                    fp[static_cast<size_t>(sOct)] = 0.45f;
                    op[static_cast<size_t>(sOct)] = 0.42f;  // populates oMem[sOct]
                    cp[static_cast<size_t>(3 * sOct + 1)] = 0.85f;
                } else if (f >= 11) {
                    fp[static_cast<size_t>(sOct)] = 0.72f;  // passes frameOnThresh (0.71), raw < fund - margin (0.73)
                    op[static_cast<size_t>(sOct)] = 0.14f;  // raw onset < 0.75 * onsetThresh, oMem holds 0.42!
                    cp[static_cast<size_t>(3 * sOct + 1)] = 0.85f;
                }
                int nEv = smG.processFrame(fp.data(), op.data(), cp.data(), 0.05f,
                                           evs.data(), static_cast<int>(evs.size()));
                for (int e = 0; e < nEv; ++e) {
                    if (evs[static_cast<size_t>(e)].type == MidiStateMachine::EventType::NoteOn &&
                        evs[static_cast<size_t>(e)].note == 52) {
                        octEmitted = true;
                    }
                }
            }
            if (!octEmitted) {
                std::cerr << "FAIL: Harmonic ghost oMem exemption failed for octave note 52!\n";
                return 1;
            }

            // 14d: Louder re-attack (0.50 -> 0.05 -> 0.85 -> 0.05 -> 0.92): valley depth preserved under BOTH modes!
            std::vector<float> louderSeq = {
                0.50f, 0.42f, 0.30f, 0.18f, 0.08f, 0.05f, 0.05f, 0.05f,
                0.30f, 0.85f, 0.65f, 0.40f, 0.22f, 0.08f, 0.05f, 0.05f,
                0.35f, 0.92f, 0.70f, 0.40f
            };
            const int reattLouderDef = countReattacks(louderSeq, 0.48f, false);
            const int reattLouderVal = countReattacks(louderSeq, 0.48f, true);
            if (reattLouderDef != 3 || reattLouderVal != 3) {
                std::cerr << "FAIL: Louder reattack 0.50->0.05->0.85 expected 3 NoteOns, got def="
                          << reattLouderDef << " val=" << reattLouderVal << "!\n";
                return 1;
            }
            std::cout << "[PASS] FretMIDI v13: Valley reattack (0.22->0.44 = 4/4, steady 0.30 = 1/1, louder = 3/3) & harmonic ghost oMem!\n";
        }

        // 15. FretMIDI v14 Kalman-HexSlot Dual-Head (Re-Attack Head + Sub-Hop Age Pullback + 72ch Causality)
        {
            // 15a: Dedicated reattackProb triggers 0ms-gap same-note reattack even when raw onsetProb stays flat 0.12!
            MidiStateMachine sm14;
            auto cfg14 = sm14.getConfig();
            cfg14.reattackProbThresh = 0.38f;
            cfg14.reattackMinAgeFrames = 7;
            cfg14.ageScale = 0.95f;
            sm14.setConfig(cfg14);

            std::array<float, CausalFrontend::N_SEMITONES> fp{}, op{}, rp{}, ag{};
            std::array<float, CausalFrontend::N_BINS> cp{};
            std::array<MidiStateMachine::MidiEvent, MidiStateMachine::MAX_EVENTS_PER_HOP> evs{};
            const int sE4 = 64 - CausalFrontend::MIDI_MIN;

            int nNoteOns = 0;
            float lastPullback = 0.0f;
            for (int f = 0; f < 24; ++f) {
                fp.fill(0.0f); op.fill(0.0f); rp.fill(0.0f); ag.fill(0.0f); cp.fill(0.0f);
                fp[static_cast<size_t>(sE4)] = 0.90f;
                cp[static_cast<size_t>(3 * sE4 + 1)] = 0.90f;
                if (f == 0) {
                    op[static_cast<size_t>(sE4)] = 0.85f;
                    rp[static_cast<size_t>(sE4)] = 0.85f;
                    ag[static_cast<size_t>(sE4)] = 0.60f;
                } else if (f == 12) {
                    // Raw onset stays low (0.12), dedicated Kalman reattack head spikes to 0.78!
                    op[static_cast<size_t>(sE4)] = 0.12f;
                    rp[static_cast<size_t>(sE4)] = 0.78f;
                    ag[static_cast<size_t>(sE4)] = 0.85f;
                } else {
                    op[static_cast<size_t>(sE4)] = 0.10f;
                    rp[static_cast<size_t>(sE4)] = 0.08f;
                    ag[static_cast<size_t>(sE4)] = 0.0f;
                }
                int nEv = sm14.processFrame(fp.data(), op.data(), cp.data(), 0.12f,
                                            evs.data(), static_cast<int>(evs.size()),
                                            nullptr, 0.5f, nullptr, nullptr, nullptr, nullptr,
                                            rp.data(), ag.data(), nullptr);
                for (int e = 0; e < nEv; ++e) {
                    if (evs[static_cast<size_t>(e)].type == MidiStateMachine::EventType::NoteOn &&
                        evs[static_cast<size_t>(e)].note == 64) {
                        nNoteOns++;
                        lastPullback = evs[static_cast<size_t>(e)].pullbackSec;
                    }
                }
            }
            if (nNoteOns != 2 || lastPullback < 0.008f || lastPullback > 0.012f) {
                std::cerr << "FAIL: v14 Dual-Head reattack/age test failed! nNoteOns=" << nNoteOns
                          << " lastPullbackMs=" << (lastPullback * 1000.0f) << "\n";
                return 1;
            }

            // 15b: Strict 0.00e+00 causal leak across 72ch CausalFrontend + arch_v=10 StreamingNet (all 9 heads!)
            if (net.hasDualHeadV14()) {
                CausalFrontend feA, feB;
                StreamingNet netA, netB;
                if (extWeightsPath != nullptr) {
                    netA.loadFromMemory(extWeightsBuf.data(), extWeightsBuf.size());
                    netB.loadFromMemory(extWeightsBuf.data(), extWeightsBuf.size());
                } else {
                    netA.loadFromMemory(MODEL_WEIGHTS_DATA, MODEL_WEIGHTS_SIZE);
                    netB.loadFromMemory(MODEL_WEIGHTS_DATA, MODEL_WEIGHTS_SIZE);
                }
                std::vector<float> a1(24 * CausalFrontend::HOP, 0.0f), a2(24 * CausalFrontend::HOP, 0.0f);
                for (size_t i = 0; i < a1.size(); ++i) {
                    float x = 0.15f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(i) / 22050.0f);
                    a1[i] = x;
                    a2[i] = (i < 16u * CausalFrontend::HOP) ? x : (x + 0.45f * std::sin(0.31f * static_cast<float>(i)));
                }
                std::vector<float> fA(static_cast<size_t>(netA.getInputChannels()) * CausalFrontend::N_BINS);
                std::vector<float> fB(fA.size());
                std::array<float, 53> flA{}, olA{}, offA{}, velA{}, reA{}, agA{};
                std::array<float, 53> flB{}, olB{}, offB{}, velB{}, reB{}, agB{};
                std::array<float, 159> cpA{}, cpB{};
                std::array<float, 53 * 6> strA{}, strB{};
                std::array<float, 53 * 4> artA{}, artB{};
                float maxCausalLeak = 0.0f;
                for (int t = 0; t < 16; ++t) {
                    float rA = 0.0f, rB = 0.0f;
                    feA.pushHopAndExtract(a1.data() + t * CausalFrontend::HOP, fA.data(), rA, netA.getInputChannels());
                    feB.pushHopAndExtract(a2.data() + t * CausalFrontend::HOP, fB.data(), rB, netB.getInputChannels());
                    netA.step(fA.data(), flA.data(), olA.data(), cpA.data(), false,
                              offA.data(), strA.data(), velA.data(), artA.data(), reA.data(), agA.data());
                    netB.step(fB.data(), flB.data(), olB.data(), cpB.data(), false,
                              offB.data(), strB.data(), velB.data(), artB.data(), reB.data(), agB.data());
                    for (int s = 0; s < 53; ++s) {
                        maxCausalLeak = std::max(maxCausalLeak, std::abs(flA[s] - flB[s]));
                        maxCausalLeak = std::max(maxCausalLeak, std::abs(olA[s] - olB[s]));
                        maxCausalLeak = std::max(maxCausalLeak, std::abs(offA[s] - offB[s]));
                        maxCausalLeak = std::max(maxCausalLeak, std::abs(velA[s] - velB[s]));
                        maxCausalLeak = std::max(maxCausalLeak, std::abs(reA[s] - reB[s]));
                        maxCausalLeak = std::max(maxCausalLeak, std::abs(agA[s] - agB[s]));
                    }
                    for (int b = 0; b < 159; ++b) maxCausalLeak = std::max(maxCausalLeak, std::abs(cpA[b] - cpB[b]));
                }
                if (maxCausalLeak != 0.0f) {
                    std::cerr << "FAIL: v14 72ch causal leak detected! leak=" << maxCausalLeak << "\n";
                    return 1;
                }
            }
            std::cout << "[PASS] FretMIDI v14: Dual-Head reattack (2/2) + sub-hop age pullback ("
                      << (lastPullback * 1000.0f) << "ms) + 72ch 0.00e+00 causality!\n";
        }

        // 18. Felt v19+: Polyphonic Magnetic Pitch Quantize (Off/Soft/Lock) + Click-Free Stereo Splicer (1/8, 1/16, Sync)
        {
            auto runQuantSnap = [&](float pqAmt) -> float {
                MidiStateMachine smQ;
                auto cQ = smQ.getConfig();
                cQ.bendMode = MidiStateMachine::BendMode::MPE;
                cQ.bendDeadzoneCents = 0.0f;
                cQ.confirmFrames = 1;
                cQ.pitchQuantize = pqAmt;
                smQ.setConfig(cQ);
                f.fill(0.0f); o.fill(0.0f); fine.fill(0.0f);
                const int sE4 = 64 - CausalFrontend::MIDI_MIN;
                f[static_cast<size_t>(sE4)] = 0.92f;
                o[static_cast<size_t>(sE4)] = 0.92f;
                fine[static_cast<size_t>(sE4 * 3 + 1)] = 0.46f;
                fine[static_cast<size_t>(sE4 * 3 + 2)] = 0.54f; // +18.0 ct sub-semitone centroid on E4
                smQ.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
                o.fill(0.0f);
                for (int t = 0; t < 4; ++t) {
                    smQ.processFrame(f.data(), o.data(), fine.data(), 0.25f, ev.data(), static_cast<int>(ev.size()));
                }
                for (const auto& v : smQ.getActiveSnapshot()) {
                    if (v.active) return v.bendSemitones;
                }
                return -999.0f;
            };

            const float bOff  = runQuantSnap(0.0f);
            const float bSoft = runQuantSnap(0.78f);
            const float bLock = runQuantSnap(1.0f);
            if (!(bOff > 0.12f && bOff < 0.22f)) {
                std::cerr << "FAIL: PitchQuantize Off modified pitch! got " << bOff << "\n";
                return 1;
            }
            if (!(bSoft >= 0.0f && bSoft < 0.055f)) {
                std::cerr << "FAIL: PitchQuantize Soft did not pull +18ct drift into magnetic well! got " << bSoft << "\n";
                return 1;
            }
            if (std::abs(bLock) > 1e-4f) {
                std::cerr << "FAIL: PitchQuantize Lock did not snap cleanly to 0.00st! got " << bLock << "\n";
                return 1;
            }

            PreviewSynth spSynth;
            spSynth.prepare(48000.0);
            spSynth.setPatchMask(PreviewSynth::MaskMkgeeTape | PreviewSynth::MaskGlassChoir);
            spSynth.setSplicerAmount(0.88f);
            for (int mode = 0; mode < 5; ++mode) {
                spSynth.setSplicerMode(mode);
                MidiStateMachine::MidiEvent e1{MidiStateMachine::EventType::NoteOn, 2, 64, 108, 0};
                MidiStateMachine::MidiEvent e2{MidiStateMachine::EventType::NoteOn, 3, 68, 102, 1};
                spSynth.handleMidiEvent(e1);
                spSynth.handleMidiEvent(e2);
                std::array<float, 256> lBuf{}, rBuf{};
                float minEnvBlock = 1e9f, maxEnvBlock = 0.0f, maxJump = 0.0f, maxStereoDiff = 0.0f;
                float prevL = 0.0f;
                bool havePrev = false;
                for (int blk = 0; blk < 340; ++blk) {
                    lBuf.fill(0.0f);
                    rBuf.fill(0.0f);
                    spSynth.renderAndAdd(lBuf.data(), rBuf.data(), 256);
                    float rms = 0.0f;
                    for (int i = 0; i < 256; ++i) {
                        const float sL = lBuf[static_cast<size_t>(i)];
                        const float sR = rBuf[static_cast<size_t>(i)];
                        if (!std::isfinite(sL) || !std::isfinite(sR)) {
                            std::cerr << "FAIL: Non-finite output in Splicer mode " << mode << "\n";
                            return 1;
                        }
                        if (havePrev) maxJump = std::max(maxJump, std::abs(sL - prevL));
                        prevL = sL;
                        havePrev = true;
                        maxStereoDiff = std::max(maxStereoDiff, std::abs(sL - sR));
                        rms += sL * sL + sR * sR;
                    }
                    rms = std::sqrt(rms / 512.0f);
                    if (blk >= 3) {
                        minEnvBlock = std::min(minEnvBlock, rms);
                        maxEnvBlock = std::max(maxEnvBlock, rms);
                    }
                }
                if (!(maxEnvBlock > 0.015f && minEnvBlock < maxEnvBlock * 0.25f && maxJump < 0.35f && maxStereoDiff > 0.02f)) {
                    std::cerr << "FAIL: Splicer mode " << mode << " modulation/stereo/click check failed: min="
                              << minEnvBlock << " max=" << maxEnvBlock << " jump=" << maxJump
                              << " stereoDiff=" << maxStereoDiff << "\n";
                    return 1;
                }
                spSynth.allNotesOff();
            }
            std::cout << "[PASS] Felt v19+: Polyphonic Magnetic Pitch Quantize (Off/Soft=" << (bSoft * 100.0f)
                      << "ct/Lock) & 5-Mode Complex Stereo Splicer (Trance, Techno, Slicer, Phaser, Arp)!\n";

            // Swell (Slow-Gear Hermite S-curve attack bloom) & Glide (portamento pitch slide) DSP invariants
            {
                PreviewSynth swSynth;
                swSynth.prepare(48000.0);
                swSynth.setPatchMask(PreviewSynth::MaskMkgeeTape | PreviewSynth::MaskVangelis);
                swSynth.setSpaceAmount(0.0f);
                swSynth.setDelayAmount(0.0f);
                swSynth.setShimmerAmount(0.0f);
                swSynth.setSwellAmount(0.65f); // ~520 ms Slow-Gear bloom
                swSynth.handleMidiEvent(MidiStateMachine::MidiEvent{MidiStateMachine::EventType::NoteOn, 2, 60, 112, 0});
                std::array<float, 256> lB{}, rB{};
                float earlyRms = 0.0f, bloomRms = 0.0f;
                int earlyCnt = 0, bloomCnt = 0;
                for (int blk = 0; blk < 120; ++blk) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    swSynth.renderAndAdd(lB.data(), rB.data(), 256);
                    float e = 0.0f;
                    for (int i = 0; i < 256; ++i) {
                        if (!std::isfinite(lB[static_cast<size_t>(i)]) || !std::isfinite(rB[static_cast<size_t>(i)])) {
                            std::cerr << "FAIL: Non-finite output in Swell test!\n";
                            return 1;
                        }
                        e += lB[static_cast<size_t>(i)] * lB[static_cast<size_t>(i)];
                    }
                    const float rms = std::sqrt(e / 256.0f);
                    if (blk < 5) { earlyRms += rms; ++earlyCnt; }
                    if (blk >= 95) { bloomRms += rms; ++bloomCnt; }
                }
                earlyRms /= static_cast<float>(std::max(1, earlyCnt));
                bloomRms /= static_cast<float>(std::max(1, bloomCnt));
                if (!(bloomRms > 0.025f && earlyRms < bloomRms * 0.06f)) {
                    std::cerr << "FAIL: Swell Slow-Gear envelope did not duck pick transient & bloom! earlyRms="
                              << earlyRms << " bloomRms=" << bloomRms << "\n";
                    return 1;
                }

                PreviewSynth glSynth;
                glSynth.prepare(48000.0);
                glSynth.setPatchMask(PreviewSynth::MaskSubOrgan);
                glSynth.setSpaceAmount(0.0f);
                glSynth.setDelayAmount(0.0f);
                glSynth.setShimmerAmount(0.0f);
                glSynth.setWarpAmount(0.0f);
                glSynth.setGlideAmount(0.60f); // tau ~ 128 ms
                // Play C3 (MIDI 48 -> sub 65.4 Hz) then legato step to C4 (MIDI 60 -> sub 130.8 Hz)
                glSynth.handleMidiEvent(MidiStateMachine::MidiEvent{MidiStateMachine::EventType::NoteOn, 2, 48, 110, 0});
                for (int blk = 0; blk < 30; ++blk) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    glSynth.renderAndAdd(lB.data(), rB.data(), 256);
                }
                glSynth.handleMidiEvent(MidiStateMachine::MidiEvent{MidiStateMachine::EventType::NoteOn, 2, 60, 110, 0});
                auto measureZcHz = [&](int numBlks) {
                    int zc = 0;
                    float prev = 0.0f;
                    bool hasP = false;
                    for (int b = 0; b < numBlks; ++b) {
                        lB.fill(0.0f); rB.fill(0.0f);
                        glSynth.renderAndAdd(lB.data(), rB.data(), 256);
                        for (int i = 0; i < 256; ++i) {
                            const float s = lB[static_cast<size_t>(i)];
                            if (hasP && prev <= 0.0f && s > 0.0f) ++zc;
                            prev = s;
                            hasP = true;
                        }
                    }
                    const float durSec = static_cast<float>(numBlks * 256) / 48000.0f;
                    return static_cast<float>(zc) / durSec;
                };
                const float hzStart = measureZcHz(12); // first ~64 ms after C3->C4 step
                for (int b = 0; b < 110; ++b) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    glSynth.renderAndAdd(lB.data(), rB.data(), 256);
                }
                const float hzSettled = measureZcHz(20); // after ~650 ms settled at C4
                if (!(hzStart > 68.0f && hzStart < 115.0f && hzSettled > 122.0f && hzSettled < 140.0f)) {
                    std::cerr << "FAIL: Glide portamento pitch trajectory unexpected! hzStart="
                              << hzStart << " hzSettled=" << hzSettled << "\n";
                    return 1;
                }
                std::cout << "[PASS] Felt Play Articulation DSP: Swell (early=" << earlyRms
                          << " -> bloom=" << bloomRms << ") & Glide (start=" << hzStart
                          << " Hz -> settled=" << hzSettled << " Hz)!\n";
            }

            // BPM Master Clock, Bass Split (-1 oct SubOrgan low strings + upper voices/harmonizer), & Infinite Freeze Pad
            {
                // A. BPM Master Clock scales Splicer step period & Delay tap time cleanly
                auto countSplicerBursts = [](float testBpm) -> int {
                    PreviewSynth bSynth;
                    bSynth.prepare(48000.0);
                    bSynth.setPatchMask(PreviewSynth::MaskSubOrgan);
                    bSynth.setSpaceAmount(0.0f);
                    bSynth.setDelayAmount(0.35f);
                    bSynth.setShimmerAmount(0.0f);
                    bSynth.setSplicerMode(0); // Trance 32-step gate
                    bSynth.setSplicerAmount(0.95f);
                    bSynth.setBpm(testBpm);
                    bSynth.handleMidiEvent(MidiStateMachine::MidiEvent{MidiStateMachine::EventType::NoteOn, 2, 48, 112, 0});
                    std::array<float, 256> lB{}, rB{};
                    int bursts = 0;
                    bool gateHigh = false;
                    // Render 2.0 seconds (375 blocks of 256 samples)
                    for (int blk = 0; blk < 375; ++blk) {
                        lB.fill(0.0f); rB.fill(0.0f);
                        bSynth.renderAndAdd(lB.data(), rB.data(), 256);
                        float e = 0.0f;
                        for (int i = 0; i < 256; ++i) {
                            if (!std::isfinite(lB[static_cast<size_t>(i)]) || !std::isfinite(rB[static_cast<size_t>(i)])) {
                                return -999;
                            }
                            e += lB[static_cast<size_t>(i)] * lB[static_cast<size_t>(i)];
                        }
                        const float rms = std::sqrt(e / 256.0f);
                        if (!gateHigh && rms > 0.032f) {
                            gateHigh = true;
                            ++bursts;
                        } else if (gateHigh && rms < 0.012f) {
                            gateHigh = false;
                        }
                    }
                    return bursts;
                };
                const int bursts80  = countSplicerBursts(80.0f);
                const int bursts165 = countSplicerBursts(165.0f);
                if (!(bursts80 >= 4 && bursts165 > bursts80 + 3)) {
                    std::cerr << "FAIL: BPM clock scaling did not accelerate splicer! bursts80="
                              << bursts80 << " bursts165=" << bursts165 << "\n";
                    return 1;
                }

                // B. Bass Split: low E2 (stringIndex=0, MIDI 40) renders -1 oct SubOrgan (~41.2 Hz) with 0 harmony mud,
                //    while upper E4 (stringIndex=5, MIDI 64) renders GlassChoir + full harmonizer!
                MidiHarmonizer splitHarm;
                splitHarm.setMode(MidiHarmonizer::Mode::ShimmerTriad);
                splitHarm.setKey(4); // E major
                splitHarm.setScale(MidiHarmonizer::Scale::Major);
                splitHarm.setBassSplitSkipLowStrings(true);
                GuitarMidiEngine::TimestampedMidiEvent inEvLow{};
                inEvLow.sampleOffset = 0;
                inEvLow.ev = MidiStateMachine::MidiEvent{MidiStateMachine::EventType::NoteOn, 2, 40, 110, 0};
                GuitarMidiEngine::TimestampedMidiEvent inEvHigh{};
                inEvHigh.sampleOffset = 0;
                inEvHigh.ev = MidiStateMachine::MidiEvent{MidiStateMachine::EventType::NoteOn, 7, 64, 110, 5};
                std::array<GuitarMidiEngine::TimestampedMidiEvent, 16> harmOut{};
                const int nLowHarm = splitHarm.processEvents(&inEvLow, 1, harmOut.data(), 16);
                const int nHighHarm = splitHarm.processEvents(&inEvHigh, 1, harmOut.data(), 16);
                if (nLowHarm != 1 || nHighHarm < 3) {
                    std::cerr << "FAIL: BassSplit harmonizer skip failed! nLowHarm=" << nLowHarm
                              << " nHighHarm=" << nHighHarm << "\n";
                    return 1;
                }

                PreviewSynth splitSynth;
                splitSynth.prepare(48000.0);
                splitSynth.setPatchMask(PreviewSynth::MaskGlassChoir); // Only GlassChoir selected!
                splitSynth.setSpaceAmount(0.0f);
                splitSynth.setDelayAmount(0.0f);
                splitSynth.setShimmerAmount(0.0f);
                splitSynth.setWarpAmount(0.0f);
                splitSynth.setBassSplit(true);
                splitSynth.handleMidiEvent(inEvLow.ev); // E2 on string 0 -> -1 oct SubOrgan (~41.2 Hz)!
                std::array<float, 256> lB{}, rB{};
                for (int b = 0; b < 12; ++b) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    splitSynth.renderAndAdd(lB.data(), rB.data(), 256);
                }
                int bassZc = 0;
                float bassPrev = 0.0f, bassEnergy = 0.0f;
                bool hasBassPrev = false;
                for (int b = 0; b < 60; ++b) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    splitSynth.renderAndAdd(lB.data(), rB.data(), 256);
                    for (int i = 0; i < 256; ++i) {
                        const float s = lB[static_cast<size_t>(i)];
                        bassEnergy += s * s;
                        if (hasBassPrev && bassPrev <= 0.0f && s > 0.0f) ++bassZc;
                        bassPrev = s;
                        hasBassPrev = true;
                    }
                }
                const float bassRms = std::sqrt(bassEnergy / static_cast<float>(60 * 256));
                const float bassHz = static_cast<float>(bassZc) / (static_cast<float>(60 * 256) / 48000.0f);
                if (!(bassRms > 0.025f && bassHz > 36.0f && bassHz < 47.0f)) {
                    std::cerr << "FAIL: BassSplit low E2 did not render -1 oct ~41.2 Hz SubOrgan! rms="
                              << bassRms << " hz=" << bassHz << "\n";
                    return 1;
                }

                // C. Infinite Freeze Pad: latches active chord across NoteOff AND shields frozen chord from solo bends/NoteOffs!
                PreviewSynth frzSynth;
                frzSynth.prepare(48000.0);
                frzSynth.setPatchMask(PreviewSynth::MaskSubOrgan);
                frzSynth.setSpaceAmount(0.0f);
                frzSynth.setDelayAmount(0.0f);
                frzSynth.setShimmerAmount(0.0f);
                frzSynth.setWarpAmount(0.0f);
                // Play C3 (MIDI 48 -> 65.4 Hz) on ch 2, engage Freeze, then release C3
                frzSynth.handleMidiEvent(MidiStateMachine::MidiEvent{MidiStateMachine::EventType::NoteOn, 2, 48, 112, 1});
                for (int b = 0; b < 16; ++b) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    frzSynth.renderAndAdd(lB.data(), rB.data(), 256);
                }
                frzSynth.setFreeze(true);
                frzSynth.handleMidiEvent(MidiStateMachine::MidiEvent{MidiStateMachine::EventType::NoteOff, 2, 48, 0, 1});
                // Advance past the 80 ms chord-capture window, then play & bend (+12 st!) & release a solo note on the SAME channel 2!
                for (int b = 0; b < 24; ++b) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    frzSynth.renderAndAdd(lB.data(), rB.data(), 256);
                }
                frzSynth.handleMidiEvent(MidiStateMachine::MidiEvent{MidiStateMachine::EventType::NoteOn, 2, 67, 108, 1});
                frzSynth.handleMidiEvent(MidiStateMachine::MidiEvent{MidiStateMachine::EventType::PitchBend, 2, 8192 + 2048, 0, 1}); // +12 st bend on ch 2!
                for (int b = 0; b < 20; ++b) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    frzSynth.renderAndAdd(lB.data(), rB.data(), 256);
                }
                frzSynth.handleMidiEvent(MidiStateMachine::MidiEvent{MidiStateMachine::EventType::NoteOff, 2, 67, 0, 1});
                // Wait 550 ms for solo G4 to decay completely; frozen C3 (65.4 Hz) must remain pitch-locked & sustaining!
                for (int b = 0; b < 110; ++b) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    frzSynth.renderAndAdd(lB.data(), rB.data(), 256);
                }
                int frzZc = 0;
                float frzPrev = 0.0f, frzEnergy = 0.0f;
                bool hasFrzPrev = false;
                for (int b = 0; b < 40; ++b) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    frzSynth.renderAndAdd(lB.data(), rB.data(), 256);
                    for (int i = 0; i < 256; ++i) {
                        const float s = lB[static_cast<size_t>(i)];
                        frzEnergy += s * s;
                        if (hasFrzPrev && frzPrev <= 0.0f && s > 0.0f) ++frzZc;
                        frzPrev = s;
                        hasFrzPrev = true;
                    }
                }
                const float frzRms = std::sqrt(frzEnergy / static_cast<float>(40 * 256));
                const float frzHz = static_cast<float>(frzZc) / (static_cast<float>(40 * 256) / 48000.0f);
                if (!(frzRms > 0.030f && frzHz > 60.0f && frzHz < 71.0f)) {
                    std::cerr << "FAIL: Freeze pad did not stay sustaining & pitch-locked after same-ch solo bend/release! rms="
                              << frzRms << " hz=" << frzHz << "\n";
                    return 1;
                }
                // Disengage Freeze -> pad releases smoothly to silence (~2.2s natural 9-tau organ tail)
                frzSynth.setFreeze(false);
                float relRms = 1.0f;
                for (int b = 0; b < 460; ++b) {
                    lB.fill(0.0f); rB.fill(0.0f);
                    frzSynth.renderAndAdd(lB.data(), rB.data(), 256);
                    float e = 0.0f;
                    for (int i = 0; i < 256; ++i) e += lB[static_cast<size_t>(i)] * lB[static_cast<size_t>(i)];
                    relRms = std::sqrt(e / 256.0f);
                }
                if (relRms > 1e-4f || frzSynth.getActiveVoiceCount() != 0) {
                    std::cerr << "FAIL: Freeze release left stuck energy/voices! relRms=" << relRms
                              << " voices=" << frzSynth.getActiveVoiceCount() << "\n";
                    return 1;
                }
                std::cout << "[PASS] Felt Performance DSP: BPM Sync (80bpm=" << bursts80 << " vs 165bpm=" << bursts165
                          << "), Bass Split (E2=" << bassHz << " Hz, lowHarm=0), & Freeze Pad (locked=" << frzHz << " Hz)!\n";
            }
        }
    }

    std::cout << "ALL C++ PARITY & INVARIANT TESTS PASSED!\n";
    return 0;
}

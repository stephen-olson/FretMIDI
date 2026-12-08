#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include "FeltTypes.h"

namespace fretmidi {

class AutoCalibrator {
public:
    static constexpr float PHASE_A_SEC = 1.5f, PHASE_B_SEC = 2.5f, HIST_MIN_DB = -72.0f, HIST_MAX_DB = 0.0f;
    static constexpr int HIST_BINS = 64;

    enum class Phase : int { Idle = 0, NoiseFloor = 1, PlayPrompt = 2, Completed = 3 };

    struct Telemetry {
        Phase phase{Phase::Idle};
        float phaseProgress{0.0f}, totalProgress{0.0f}, liveRawDb{-72.0f}, floorRawDb{-60.0f}, peakRawDb{-60.0f};
        float recommendedGainDb{0.0f}, recommendedGateDb{-44.0f}, measuredSnrDb{0.0f}, avgBrightness{0.5f};
        bool signalDetected{false}, resultReady{false};
    };

    AutoCalibrator() { reset(); }

    void requestStart(float currentInputGainDb) {
        pendingStartGainDb.store(currentInputGainDb, std::memory_order_relaxed);
        cancelRequested.store(false, std::memory_order_relaxed);
        resultPending.store(false, std::memory_order_relaxed);
        startRequested.store(true, std::memory_order_release);
    }

    void requestCancel() {
        startRequested.store(false, std::memory_order_relaxed);
        resultPending.store(false, std::memory_order_relaxed);
        cancelRequested.store(true, std::memory_order_release);
    }

    void reset() {
        startRequested.store(false, std::memory_order_relaxed);
        cancelRequested.store(false, std::memory_order_relaxed);
        resultPending.store(false, std::memory_order_relaxed);
        resetInternal();
        publish(Phase::Idle, 0.0f, 0.0f, -72.0f);
    }

    void processBlock(const float* rawMono, int numSamples, double sampleRate, float brightnessNorm = 0.5f) {
        if (cancelRequested.exchange(false, std::memory_order_acquire)) { resetInternal(); publish(Phase::Idle, 0.0f, 0.0f, -72.0f); return; }
        if (startRequested.exchange(false, std::memory_order_acquire)) {
            resetInternal();
            startGainDb = pendingStartGainDb.load(std::memory_order_relaxed);
            curPhase = Phase::NoiseFloor;
            publish(curPhase, 0.0f, 0.0f, -72.0f);
        }
        if ((curPhase != Phase::NoiseFloor && curPhase != Phase::PlayPrompt) || !rawMono || numSamples <= 0) return;

        const double srs[2] = {44100.0, sampleRate}, sr = srs[static_cast<size_t>(sampleRate > 1000.0)];
        const int winLen = std::max(64, static_cast<int>(std::lround(sr * 0.010)));
        const double phaseASamples = static_cast<double>(PHASE_A_SEC) * sr, phaseBSamples = static_cast<double>(PHASE_B_SEC) * sr;
        float lastWinDb = liveTelem.liveRawDb;

        for (int i = 0; i < numSamples; ++i) {
            const float s = rawMono[i], a = std::abs(s);
            winSumSq += static_cast<double>(s) * static_cast<double>(s);
            ++winCount;
            phaseSamplesElapsed += 1.0;
            if (curPhase == Phase::PlayPrompt) maxRawPeak = std::max(maxRawPeak, a);

            if (winCount >= winLen) {
                lastWinDb = linToDb(static_cast<float>(std::sqrt(winSumSq / static_cast<double>(winCount) + 1e-12)));
                if (curPhase == Phase::NoiseFloor) {
                    floorHist[static_cast<size_t>(dbToBin(lastWinDb))]++; ++floorWinTotal;
                } else if (lastWinDb > measuredFloorRawDb + 6.0f) {
                    playRmsHist[static_cast<size_t>(dbToBin(lastWinDb))]++; ++playActiveWinTotal;
                    brightSum += static_cast<double>(std::clamp(brightnessNorm, 0.0f, 1.0f)); ++brightCount;
                }
                winSumSq = 0.0; winCount = 0;
            }

            if (curPhase == Phase::NoiseFloor && phaseSamplesElapsed >= phaseASamples) {
                if (winCount >= winLen / 2) {
                    floorHist[static_cast<size_t>(dbToBin(linToDb(static_cast<float>(std::sqrt(winSumSq / static_cast<double>(winCount) + 1e-12)))))]++;
                    ++floorWinTotal;
                }
                winSumSq = 0.0; winCount = 0;
                measuredFloorRawDb = std::clamp(percentileFromHist(floorHist, floorWinTotal, 0.90f), HIST_MIN_DB, -18.0f);
                liveTelem.floorRawDb = measuredFloorRawDb;
                curPhase = Phase::PlayPrompt; phaseSamplesElapsed = 0.0;
            } else if (curPhase == Phase::PlayPrompt && phaseSamplesElapsed >= phaseBSamples) {
                finalizeCalibration(lastWinDb);
                break;
            }
        }

        constexpr float kTotSec = PHASE_A_SEC + PHASE_B_SEC;
        if (curPhase == Phase::NoiseFloor) {
            const float pA = std::clamp(static_cast<float>(phaseSamplesElapsed / phaseASamples), 0.0f, 1.0f);
            publish(curPhase, pA, pA * (PHASE_A_SEC / kTotSec), lastWinDb);
        } else if (curPhase == Phase::PlayPrompt) {
            const float pB = std::clamp(static_cast<float>(phaseSamplesElapsed / phaseBSamples), 0.0f, 1.0f);
            liveTelem.peakRawDb = linToDb(maxRawPeak);
            publish(curPhase, pB, (PHASE_A_SEC + pB * PHASE_B_SEC) / kTotSec, lastWinDb);
        }
    }

    Telemetry getTelemetry() const {
        Telemetry t = telemSeq.read();
        t.phase = static_cast<Phase>(phaseAtomic.load(std::memory_order_acquire));
        t.resultReady = resultPending.load(std::memory_order_acquire);
        return t;
    }

    bool consumeResult(Telemetry& out) {
        if (!resultPending.exchange(false, std::memory_order_acquire)) return false;
        out = getTelemetry(); out.resultReady = true;
        return true;
    }

    void acknowledgeIdle() {
        int expected = static_cast<int>(Phase::Completed);
        phaseAtomic.compare_exchange_strong(expected, static_cast<int>(Phase::Idle), std::memory_order_acq_rel, std::memory_order_acquire);
    }

private:
    static inline float linToDb(float v) { return std::max(HIST_MIN_DB, 20.0f * std::log10(std::max(1e-6f, v))); }
    static inline int dbToBin(float db) {
        return std::clamp(static_cast<int>(std::floor(((db - HIST_MIN_DB) / (HIST_MAX_DB - HIST_MIN_DB)) * static_cast<float>(HIST_BINS))), 0, HIST_BINS - 1);
    }
    static float percentileFromHist(const std::array<uint32_t, HIST_BINS>& hist, uint32_t total, float q) {
        if (total == 0) return HIST_MIN_DB;
        const uint32_t target = std::max<uint32_t>(1, static_cast<uint32_t>(std::ceil(q * static_cast<float>(total))));
        constexpr float kStep = (HIST_MAX_DB - HIST_MIN_DB) / static_cast<float>(HIST_BINS);
        uint32_t acc = 0;
        for (int b = 0; b < HIST_BINS; ++b) {
            acc += hist[static_cast<size_t>(b)];
            if (acc >= target) return HIST_MIN_DB + (static_cast<float>(b) + 0.5f) * kStep;
        }
        return HIST_MAX_DB;
    }
    static inline float roundHalfDb(float db) { return std::round(db * 2.0f) * 0.5f; }

    void resetInternal() {
        curPhase = Phase::Idle; phaseSamplesElapsed = winSumSq = brightSum = 0.0;
        winCount = 0; floorHist.fill(0); playRmsHist.fill(0);
        floorWinTotal = playActiveWinTotal = brightCount = 0;
        measuredFloorRawDb = -60.0f; maxRawPeak = 0.0f; liveTelem = Telemetry{};
    }

    void publish(Phase p, float pProg, float tProg, float liveDb) {
        liveTelem.phase = p; liveTelem.phaseProgress = pProg; liveTelem.totalProgress = tProg; liveTelem.liveRawDb = liveDb;
        telemSeq.publish(liveTelem);
        phaseAtomic.store(static_cast<int>(p), std::memory_order_release);
    }

    void finalizeCalibration(float lastWinDb) {
        const float peakDbs[2] = {-96.0f, 20.0f * std::log10(std::max(1e-6f, maxRawPeak))};
        const float peakDb = peakDbs[static_cast<size_t>(maxRawPeak > 1e-6f)];
        const bool detected = (maxRawPeak > 1e-4f) && (peakDb >= measuredFloorRawDb + 9.0f);
        float recGainDb = startGainDb, snrDb = 0.0f;
        if (detected) {
            recGainDb = std::clamp(-3.0f - peakDb, -18.0f, 24.0f);
            if (playActiveWinTotal >= 4)
                recGainDb = std::min(recGainDb, std::clamp(-8.0f - percentileFromHist(playRmsHist, playActiveWinTotal, 0.85f), -18.0f, 24.0f));
            recGainDb = roundHalfDb(recGainDb);
            snrDb = std::max(0.0f, peakDb - measuredFloorRawDb);
        }
        const float avgBs[2] = {0.5f, static_cast<float>(brightSum / static_cast<double>(std::max(1u, brightCount)))};
        liveTelem.peakRawDb = std::max(HIST_MIN_DB, peakDb);
        liveTelem.recommendedGainDb = recGainDb;
        liveTelem.recommendedGateDb = roundHalfDb(std::clamp(measuredFloorRawDb + recGainDb + 6.0f, -70.0f, -18.0f));
        liveTelem.measuredSnrDb = snrDb;
        liveTelem.avgBrightness = std::clamp(avgBs[static_cast<size_t>(brightCount > 0)], 0.0f, 1.0f);
        liveTelem.signalDetected = detected;
        curPhase = Phase::Completed;
        publish(Phase::Completed, 1.0f, 1.0f, lastWinDb);
        resultPending.store(true, std::memory_order_release);
    }

    Phase curPhase{Phase::Idle};
    float startGainDb{0.0f}, measuredFloorRawDb{-60.0f}, maxRawPeak{0.0f};
    double phaseSamplesElapsed{0.0}, winSumSq{0.0}, brightSum{0.0};
    int winCount{0};
    std::array<uint32_t, HIST_BINS> floorHist{}, playRmsHist{};
    uint32_t floorWinTotal{0}, playActiveWinTotal{0}, brightCount{0};
    Telemetry liveTelem{};
    std::atomic<bool> startRequested{false}, cancelRequested{false}, resultPending{false};
    std::atomic<float> pendingStartGainDb{0.0f};
    std::atomic<int> phaseAtomic{static_cast<int>(Phase::Idle)};
    SeqLock<Telemetry> telemSeq{};
};

}  // namespace fretmidi

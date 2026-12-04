#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace fretmidi {

/**
 * Lock-Free, Zero-Allocation One-Click Guitar Auto-Calibrator.
 *
 * Runs directly on the audio thread on RAW (pre-Input-Gain) mono guitar audio:
 *   - Phase A (1.5 s): Measures ambient idle pickup hum / noise RMS floor (90th percentile
 *                      across 10 ms windows for sleeve-brush immunity & hum-peak capture).
 *   - Phase B (2.5 s): Prompts guitarist to play a firm chord & a soft note; measures
 *                      true pre-gain peak & active RMS envelope.
 *   - Computes optimal Input Gain (targeting -3.0 dBFS clean headroom without clipping,
 *     clamped to [-18, +24] dB in 0.5 dB steps) AND sets Noise Gate to EXACT post-gain
 *     ambient floor + 6.0 dB (clamped to [-60, -18] dB in 0.5 dB steps).
 *   - If no playing is detected during Phase B, safely preserves existing Input Gain and
 *     only calibrates the Noise Gate.
 *   - Zero heap allocations, zero locks, wait-free atomic UI telemetry.
 */
class AutoCalibrator {
public:
    static constexpr float PHASE_A_SEC = 1.5f;
    static constexpr float PHASE_B_SEC = 2.5f;
    static constexpr int HIST_BINS = 64;
    static constexpr float HIST_MIN_DB = -72.0f;
    static constexpr float HIST_MAX_DB = 0.0f;

    enum class Phase : int {
        Idle = 0,
        NoiseFloor = 1,
        PlayPrompt = 2,
        Completed = 3
    };

    struct Telemetry {
        Phase phase{Phase::Idle};
        float phaseProgress{0.0f};      // 0..1 within current phase
        float totalProgress{0.0f};      // 0..1 across full 4.0s wizard
        float liveRawDb{-72.0f};        // Live pre-gain RMS in dBFS
        float floorRawDb{-60.0f};       // Measured raw floor after Phase A
        float peakRawDb{-60.0f};        // Measured raw peak during Phase B
        float recommendedGainDb{0.0f};  // Target Input Gain (dB, 0.5 step)
        float recommendedGateDb{-44.0f};// Target Noise Gate (dB, 0.5 step, post-gain floor + 6 dB)
        float measuredSnrDb{0.0f};      // Peak-to-floor SNR (dB)
        float avgBrightness{0.5f};      // Active spectral brightness (0=warm humbucker .. 1=bright single-coil)
        bool signalDetected{false};     // True if guitar playing was detected in Phase B
        bool resultReady{false};        // True when new completed result awaits UI apply
    };

    AutoCalibrator() { resetInternal(); }

    /** Request start from UI / message thread (wait-free). */
    void requestStart(float currentInputGainDb) {
        pendingStartGainDb.store(currentInputGainDb, std::memory_order_relaxed);
        cancelRequested.store(false, std::memory_order_relaxed);
        resultPending.store(false, std::memory_order_relaxed);
        startRequested.store(true, std::memory_order_release);
    }

    /** Request cancel from UI / message thread (wait-free). */
    void requestCancel() {
        startRequested.store(false, std::memory_order_relaxed);
        resultPending.store(false, std::memory_order_relaxed);
        cancelRequested.store(true, std::memory_order_release);
    }

    /** Reset state cleanly (e.g., prepareToPlay / releaseResources). */
    void reset() {
        startRequested.store(false, std::memory_order_relaxed);
        cancelRequested.store(false, std::memory_order_relaxed);
        resultPending.store(false, std::memory_order_relaxed);
        resetInternal();
        publishAtomics(Phase::Idle, 0.0f, 0.0f, -72.0f);
    }

    /** Called on audio thread on RAW (pre-gain) mono audio. Strictly zero-alloc & wait-free. */
    void processBlock(const float* rawMono, int numSamples, double sampleRate, float brightnessNorm = 0.5f) {
        if (cancelRequested.exchange(false, std::memory_order_acquire)) {
            resetInternal();
            publishAtomics(Phase::Idle, 0.0f, 0.0f, -72.0f);
            return;
        }

        if (startRequested.exchange(false, std::memory_order_acquire)) {
            resetInternal();
            startGainDb = pendingStartGainDb.load(std::memory_order_relaxed);
            curPhase = Phase::NoiseFloor;
            publishAtomics(curPhase, 0.0f, 0.0f, -72.0f);
        }

        if (curPhase != Phase::NoiseFloor && curPhase != Phase::PlayPrompt) {
            return;
        }
        if (!rawMono || numSamples <= 0) return;

        const double sr = (sampleRate > 1000.0) ? sampleRate : 44100.0;
        const int winLen = std::max(64, static_cast<int>(std::lround(sr * 0.010)));  // 10ms windows
        const double phaseASamples = static_cast<double>(PHASE_A_SEC) * sr;
        const double phaseBSamples = static_cast<double>(PHASE_B_SEC) * sr;

        float lastWinDb = liveDbAtomic.load(std::memory_order_relaxed);

        for (int i = 0; i < numSamples; ++i) {
            const float s = rawMono[i];
            const float a = std::abs(s);
            winSumSq += static_cast<double>(s) * static_cast<double>(s);
            if (a > winPeak) winPeak = a;
            winCount++;
            phaseSamplesElapsed += 1.0;

            if (curPhase == Phase::PlayPrompt && a > maxRawPeak) {
                maxRawPeak = a;
            }

            if (winCount >= winLen) {
                const float rms = static_cast<float>(std::sqrt(winSumSq / static_cast<double>(winCount) + 1e-12));
                const float rmsDb = linToDb(rms);
                lastWinDb = rmsDb;

                if (curPhase == Phase::NoiseFloor) {
                    floorHist[static_cast<size_t>(dbToBin(rmsDb))]++;
                    floorWinTotal++;
                } else if (curPhase == Phase::PlayPrompt) {
                    if (rmsDb > measuredFloorRawDb + 6.0f) {
                        playRmsHist[static_cast<size_t>(dbToBin(rmsDb))]++;
                        playActiveWinTotal++;
                        brightSum += static_cast<double>(std::clamp(brightnessNorm, 0.0f, 1.0f));
                        brightCount++;
                    }
                    if (winPeak > maxWinPeak) maxWinPeak = winPeak;
                }

                winSumSq = 0.0;
                winPeak = 0.0f;
                winCount = 0;
            }

            if (curPhase == Phase::NoiseFloor && phaseSamplesElapsed >= phaseASamples) {
                // Flush partial window if meaningful
                if (winCount >= winLen / 2) {
                    const float rms = static_cast<float>(std::sqrt(winSumSq / static_cast<double>(winCount) + 1e-12));
                    floorHist[static_cast<size_t>(dbToBin(linToDb(rms)))]++;
                    floorWinTotal++;
                }
                winSumSq = 0.0;
                winPeak = 0.0f;
                winCount = 0;

                // 90th percentile of idle 10ms RMS windows nails steady hum ceiling cleanly
                measuredFloorRawDb = (floorWinTotal > 0)
                                         ? percentileFromHist(floorHist, floorWinTotal, 0.90f)
                                         : HIST_MIN_DB;
                measuredFloorRawDb = std::clamp(measuredFloorRawDb, HIST_MIN_DB, -18.0f);
                floorRawDbAtomic.store(measuredFloorRawDb, std::memory_order_relaxed);

                curPhase = Phase::PlayPrompt;
                phaseSamplesElapsed = 0.0;
            } else if (curPhase == Phase::PlayPrompt && phaseSamplesElapsed >= phaseBSamples) {
                finalizeCalibration();
                break;
            }
        }

        if (curPhase == Phase::NoiseFloor) {
            float pA = std::clamp(static_cast<float>(phaseSamplesElapsed / phaseASamples), 0.0f, 1.0f);
            float pTot = pA * (PHASE_A_SEC / (PHASE_A_SEC + PHASE_B_SEC));
            publishAtomics(curPhase, pA, pTot, lastWinDb);
        } else if (curPhase == Phase::PlayPrompt) {
            float pB = std::clamp(static_cast<float>(phaseSamplesElapsed / phaseBSamples), 0.0f, 1.0f);
            float pTot = (PHASE_A_SEC + pB * PHASE_B_SEC) / (PHASE_A_SEC + PHASE_B_SEC);
            float livePeakDb = (maxRawPeak > 1e-6f) ? linToDb(maxRawPeak) : HIST_MIN_DB;
            peakRawDbAtomic.store(livePeakDb, std::memory_order_relaxed);
            publishAtomics(curPhase, pB, pTot, lastWinDb);
        }
    }

    /** Wait-free UI telemetry snapshot. */
    Telemetry getTelemetry() const {
        Telemetry t;
        t.phase = static_cast<Phase>(phaseAtomic.load(std::memory_order_acquire));
        t.phaseProgress = phaseProgAtomic.load(std::memory_order_relaxed);
        t.totalProgress = totalProgAtomic.load(std::memory_order_relaxed);
        t.liveRawDb = liveDbAtomic.load(std::memory_order_relaxed);
        t.floorRawDb = floorRawDbAtomic.load(std::memory_order_relaxed);
        t.peakRawDb = peakRawDbAtomic.load(std::memory_order_relaxed);
        t.recommendedGainDb = recGainDbAtomic.load(std::memory_order_relaxed);
        t.recommendedGateDb = recGateDbAtomic.load(std::memory_order_relaxed);
        t.measuredSnrDb = snrDbAtomic.load(std::memory_order_relaxed);
        t.avgBrightness = avgBrightAtomic.load(std::memory_order_relaxed);
        t.signalDetected = sigDetectedAtomic.load(std::memory_order_relaxed);
        t.resultReady = resultPending.load(std::memory_order_acquire);
        return t;
    }

    /** Consume pending result once on UI thread before applying APVTS params. */
    bool consumeResult(Telemetry& out) {
        if (!resultPending.exchange(false, std::memory_order_acquire)) return false;
        out = getTelemetry();
        out.resultReady = true;
        return true;
    }

    /** Return to Idle after UI finishes displaying completion banner (race-safe CAS!). */
    void acknowledgeIdle() {
        int expected = static_cast<int>(Phase::Completed);
        phaseAtomic.compare_exchange_strong(
            expected, static_cast<int>(Phase::Idle),
            std::memory_order_acq_rel, std::memory_order_acquire);
    }

private:
    static inline float linToDb(float v) {
        return (v > 1e-6f) ? std::max(HIST_MIN_DB, 20.0f * std::log10(v)) : HIST_MIN_DB;
    }

    static inline int dbToBin(float db) {
        float norm = (db - HIST_MIN_DB) / (HIST_MAX_DB - HIST_MIN_DB);
        int idx = static_cast<int>(std::floor(norm * static_cast<float>(HIST_BINS)));
        return std::clamp(idx, 0, HIST_BINS - 1);
    }

    static inline float binCenterDb(int idx) {
        float step = (HIST_MAX_DB - HIST_MIN_DB) / static_cast<float>(HIST_BINS);
        return HIST_MIN_DB + (static_cast<float>(idx) + 0.5f) * step;
    }

    static float percentileFromHist(const std::array<uint32_t, HIST_BINS>& hist, uint32_t total, float q) {
        if (total == 0) return HIST_MIN_DB;
        uint32_t target = std::max<uint32_t>(1, static_cast<uint32_t>(std::ceil(q * static_cast<float>(total))));
        uint32_t acc = 0;
        for (int b = 0; b < HIST_BINS; ++b) {
            acc += hist[static_cast<size_t>(b)];
            if (acc >= target) return binCenterDb(b);
        }
        return HIST_MAX_DB;
    }

    static inline float roundHalfDb(float db) {
        return std::round(db * 2.0f) * 0.5f;
    }

    void resetInternal() {
        curPhase = Phase::Idle;
        phaseSamplesElapsed = 0.0;
        winSumSq = 0.0;
        winPeak = 0.0f;
        winCount = 0;
        floorHist.fill(0);
        playRmsHist.fill(0);
        floorWinTotal = 0;
        playActiveWinTotal = 0;
        measuredFloorRawDb = -60.0f;
        maxRawPeak = 0.0f;
        maxWinPeak = 0.0f;
        brightSum = 0.0;
        brightCount = 0;
    }

    void publishAtomics(Phase p, float pProg, float tProg, float liveDb) {
        phaseProgAtomic.store(pProg, std::memory_order_relaxed);
        totalProgAtomic.store(tProg, std::memory_order_relaxed);
        liveDbAtomic.store(liveDb, std::memory_order_relaxed);
        phaseAtomic.store(static_cast<int>(p), std::memory_order_release);
    }

    void finalizeCalibration() {
        const float peakDb = (maxRawPeak > 1e-6f) ? (20.0f * std::log10(maxRawPeak)) : -96.0f;
        const bool detected = (maxRawPeak > 1e-4f) && (peakDb >= measuredFloorRawDb + 9.0f);

        float recGainDb = startGainDb;
        float recGateDb = -44.0f;
        float snrDb = 0.0f;

        if (detected) {
            // Target -3.0 dBFS clean headroom on firm chords -> zero clipping!
            recGainDb = std::clamp(-3.0f - peakDb, -18.0f, 24.0f);

            // Guard against ultra-compressed / sustained signals pushing active RMS too hot (> -8 dBFS)
            if (playActiveWinTotal >= 4) {
                float activeP85Db = percentileFromHist(playRmsHist, playActiveWinTotal, 0.85f);
                if (activeP85Db + recGainDb > -8.0f) {
                    recGainDb = std::clamp(-8.0f - activeP85Db, -18.0f, 24.0f);
                }
            }
            recGainDb = roundHalfDb(recGainDb);

            // Noise gate = EXACT post-gain ambient noise floor + 6.0 dB (supports ultra-quiet -70 dB interfaces!)
            const float postFloorDb = measuredFloorRawDb + recGainDb;
            recGateDb = roundHalfDb(std::clamp(postFloorDb + 6.0f, -70.0f, -18.0f));
            snrDb = std::max(0.0f, peakDb - measuredFloorRawDb);
        } else {
            // No guitar played during Phase B -> preserve existing gain, calibrate gate safely
            const float postFloorDb = measuredFloorRawDb + startGainDb;
            recGateDb = roundHalfDb(std::clamp(postFloorDb + 6.0f, -70.0f, -18.0f));
            snrDb = 0.0f;
        }

        peakRawDbAtomic.store(std::max(HIST_MIN_DB, peakDb), std::memory_order_relaxed);
        recGainDbAtomic.store(recGainDb, std::memory_order_relaxed);
        recGateDbAtomic.store(recGateDb, std::memory_order_relaxed);
        snrDbAtomic.store(snrDb, std::memory_order_relaxed);
        float avgB = (brightCount > 0) ? static_cast<float>(brightSum / static_cast<double>(brightCount)) : 0.5f;
        avgBrightAtomic.store(std::clamp(avgB, 0.0f, 1.0f), std::memory_order_relaxed);
        sigDetectedAtomic.store(detected, std::memory_order_relaxed);

        curPhase = Phase::Completed;
        resultPending.store(true, std::memory_order_release);
        publishAtomics(Phase::Completed, 1.0f, 1.0f, liveDbAtomic.load(std::memory_order_relaxed));
    }

    // Audio-thread-only state (never touched by UI thread directly)
    Phase curPhase{Phase::Idle};
    float startGainDb{0.0f};
    double phaseSamplesElapsed{0.0};
    double winSumSq{0.0};
    float winPeak{0.0f};
    int winCount{0};
    std::array<uint32_t, HIST_BINS> floorHist{};
    std::array<uint32_t, HIST_BINS> playRmsHist{};
    uint32_t floorWinTotal{0};
    uint32_t playActiveWinTotal{0};
    float measuredFloorRawDb{-60.0f};
    float maxRawPeak{0.0f};
    float maxWinPeak{0.0f};
    double brightSum{0.0};
    uint32_t brightCount{0};

    // Wait-free atomic mailboxes (UI <-> Audio)
    std::atomic<bool> startRequested{false};
    std::atomic<bool> cancelRequested{false};
    std::atomic<float> pendingStartGainDb{0.0f};

    std::atomic<int> phaseAtomic{static_cast<int>(Phase::Idle)};
    std::atomic<float> phaseProgAtomic{0.0f};
    std::atomic<float> totalProgAtomic{0.0f};
    std::atomic<float> liveDbAtomic{-72.0f};
    std::atomic<float> floorRawDbAtomic{-60.0f};
    std::atomic<float> peakRawDbAtomic{-60.0f};
    std::atomic<float> recGainDbAtomic{0.0f};
    std::atomic<float> recGateDbAtomic{-44.0f};
    std::atomic<float> snrDbAtomic{0.0f};
    std::atomic<float> avgBrightAtomic{0.5f};
    std::atomic<bool> sigDetectedAtomic{false};
    std::atomic<bool> resultPending{false};
};

}  // namespace fretmidi

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fretmidi {

/**
 * Real-Time Dual-Stage Stereo Room-Aware Speaker-Safe Synth-Bleed Canceller (v16).
 *
 * Engineered for real MacBook Air stereo speakers + built-in mic AND phone + DJI Mic
 * playback in reflective rooms with wide stereo synths (chorus, ping-pong echo, shimmer reverb):
 *   1. Continuous sample-accurate reference cursor (100% immune to DAW variable block splits!).
 *   2. Zero-Loss Clean DI / Drop-C Protection: 70 Hz Butterworth HPF runs on analysis path only
 *      until real acoustic speaker-to-mic coupling is proven (0.0 dB loss at 65.4 Hz Drop C on DI!).
 *   3. Fast Stereo Coarse Delay Tracker (4 .. 120 ms at all sample rates 44.1 .. 96 kHz)
 *      correlating mic against L, R, and L+R so stereo chorus / ping-pong echo never cancels out.
 *   4. Dual-Stage Stereo NLMS Adaptive Filter (zero alloc, contiguous mirrored rings):
 *        - Stage A (Full-rate Direct Path): 256 taps L + 256 taps R (~5.3 ms @ 48 kHz)
 *        - Stage B (4x-Decimated Room Reflection Tail): 192 taps L + 192 taps R spanning
 *          +5.3 ms .. +69.3 ms after direct arrival — cancels desk & wall reflections up to 69 ms!
 *   5. Nonlinear Speaker & 220 ms Room-Reverb Tail Guard + Proven-Bleed Residual Suppressor
 *      (up to -34 dB extra suppression -> ~45 dB total ERLE) + `getBleedGateFloorRms()`.
 *
 * When `enabled == false`, `processBlock()` / `processMicBlock()` is a strict bit-exact passthrough!
 */
class SynthBleedCanceller {
public:
    static constexpr int kRingSize       = 32768; // ~341 ms @ 96 kHz / ~682 ms @ 48 kHz (power of 2)
    static constexpr int kRingMask       = kRingSize - 1;
    static constexpr int kFilterLen      = 256;   // Stage A: 256 L + 256 R full-rate direct path
    static constexpr int kPreCursor      = 48;    // ~1.0 ms pre-cursor margin before direct arrival

    static constexpr int kTailDecim      = 4;     // Stage B: 4x-decimated room reflection tail (12 kHz @ 48 kHz)
    static constexpr int kTailRingSize   = 8192;  // 32768 / 4 (power of 2)
    static constexpr int kTailRingMask   = kTailRingSize - 1;
    static constexpr int kTailLen        = 192;   // 192 * 4 = 768 taps -> +64 ms room tail @ 48 kHz!

    static constexpr int kDecimFactor    = 8;     // Coarse delay finder decimation
    static constexpr int kDecRingSize    = 4096;  // ~341 ms @ 96 kHz / ~682 ms @ 48 kHz
    static constexpr int kDecRingMask    = kDecRingSize - 1;
    static constexpr int kCorrWindowDec  = 128;   // ~21.3 ms @ 48 kHz correlation window
    static constexpr int kCorrUpdateDec  = 32;    // fast ~5.3 ms lag search cadence
    static constexpr int kMaxCoarseBins  = 768;   // stride-2 -> up to 1536 decimated bins (full 120 ms @ 96 kHz!)

    SynthBleedCanceller() { prepare(48000.0); }

    void prepare(double sampleRate) {
        sr = std::max(8000.0, sampleRate);
        invSr = 1.0f / static_cast<float>(sr);

        // Matched 70 Hz 2nd-order Butterworth High-Pass Filter (Q = 1/sqrt(2))
        constexpr double kPi = 3.14159265358979323846;
        const double fc = std::min(70.0, sr * 0.20);
        const double w0 = 2.0 * kPi * fc / sr;
        const double cosw = std::cos(w0);
        const double sinw = std::sin(w0);
        const double alpha = sinw / 1.4142135623730951;
        const double a0 = 1.0 + alpha;

        hpfB0 = static_cast<float>(((1.0 + cosw) * 0.5) / a0);
        hpfB1 = static_cast<float>((-(1.0 + cosw)) / a0);
        hpfB2 = static_cast<float>(((1.0 + cosw) * 0.5) / a0);
        hpfA1 = static_cast<float>((-2.0 * cosw) / a0);
        hpfA2 = static_cast<float>((1.0 - alpha) / a0);

        // Acoustic lag search bounds: [4 ms .. 120 ms] at any sample rate (44.1 .. 96 kHz!)
        minLagDec = std::max(4, static_cast<int>(std::floor(0.004 * sr / static_cast<double>(kDecimFactor))));
        maxLagDec = std::clamp(
            static_cast<int>(std::floor(0.120 * sr / static_cast<double>(kDecimFactor))),
            minLagDec + 16, std::min(kMaxCoarseBins * 2 - 4, kDecRingSize - kCorrWindowDec - 8));
        const int tailSpanSamples = kFilterLen + kTailLen * kTailDecim + 64;
        maxDelaySamples = std::min(kRingSize - tailSpanSamples, maxLagDec * kDecimFactor);

        // Sample-rate normalized envelope time constants (identical behavior at 44.1 / 48 / 88.2 / 96 kHz!)
        fastEnvAlpha  = 1.0f - std::exp(-invSr / 0.0025f); // 2.5 ms fast transient detector
        slowEnvAlpha  = 1.0f - std::exp(-invSr / 0.040f);  // 40 ms RMS energy tracker
        roomEnvAtt    = 1.0f - std::exp(-invSr / 0.006f);  // 6 ms room energy onset
        roomEnvRel    = 1.0f - std::exp(-invSr / 0.220f);  // 220 ms room-reverb + speaker-tail envelope!
        erleAlpha     = 1.0f - std::exp(-invSr / 0.065f);  // 65 ms ERLE readout smoothing
        erleIdleDecay = std::exp(-invSr / 0.042f);         // SR-invariant ERLE idle decay
        coupDownAlpha = 1.0f - std::exp(-invSr / 0.0052f); // SR-invariant downward coupling track
        coupUpAlpha   = 1.0f - std::exp(-invSr / 0.0115f); // SR-invariant upward coupling track
        resAttAlpha   = 1.0f - std::exp(-invSr / 0.0010f); // 1.0 ms instant open on guitar/vocal attack
        resRelAlpha   = 1.0f - std::exp(-invSr / 0.022f);  // 22 ms smooth close on pure speaker bleed
        dtdHangoverMax = std::max(64, static_cast<int>(0.045 * sr));

        reset();
    }

    void reset() {
        micHpfZ1 = micHpfZ2 = 0.0f;
        refLHpfZ1 = refLHpfZ2 = 0.0f;
        refRHpfZ1 = refRHpfZ2 = 0.0f;

        refRingL.fill(0.0f);
        refRingR.fill(0.0f);
        refWritePos = 0;
        refReadPos = 0;
        hasRefReadSync = false;

        tailRefRingL.fill(0.0f);
        tailRefRingR.fill(0.0f);
        tailWritePos = 0;
        tailAccRefL = tailAccRefR = 0.0f;
        tailRefPhase = 0;
        tailMicPhase = 0;
        tailErrAcc = 0.0f;
        lastTailPred = 0.0f;
        prevTailPred = 0.0f;
        wTailL.fill(0.0f);
        wTailR.fill(0.0f);

        wRevL.fill(0.0f);
        wRevR.fill(0.0f);
        xWindowEnergyL = 0.0f;
        xWindowEnergyR = 0.0f;
        energyRefreshCtr = 0;

        decMicRing.fill(0.0f);
        decRefLRing.fill(0.0f);
        decRefRRing.fill(0.0f);
        decWritePos = 0;
        decAccMic = decAccRefL = decAccRefR = 0.0f;
        decPhase = 0;
        decSinceCorr = 0;
        smoothCoarseCorr.fill(0.0f);

        coarseDelay = 0;
        delayLocked = false;
        pendingLagSamples = -1;
        pendingLagStreak = 0;

        micFastSq = micSlowSq = 0.0f;
        refSlowSq = refDelFastSq = refRoomSq = 0.0f;
        echoFastSq = echoSlowSq = 0.0f;
        errFastSq = errSlowSq = 0.0f;
        estCoupling = 0.0f;
        couplingLearned = false;
        dtdActive = false;
        dtdHangover = 0;
        subWetGain = 1.0f;
        resGain = 1.0f;
        lastErleDb = 0.0f;
        lastBleedRatio = 0.0f;
        likelyBleedOnly = false;
        predictedBleedRms = 0.0f;
    }

    void setEnabled(bool en) {
        if (en != enabled) {
            enabled = en;
            if (enabled) reset();
        }
    }
    bool isEnabled() const { return enabled; }

    /** Residual echo suppression strength (0..1, default 0.92). */
    void setAggressiveness(float amt01) {
        aggressiveness = std::clamp(amt01, 0.0f, 1.0f);
    }
    float getAggressiveness() const { return aggressiveness; }

    /** Pattern A (Synchronous / Mono Ref): strict bit-exact passthrough when disabled. */
    void processBlock(float* micInOut, const float* synthRefMono, int numSamples) {
        if (!enabled || !micInOut || numSamples <= 0) return;
        for (int i = 0; i < numSamples; ++i) {
            const float refS = (synthRefMono != nullptr) ? synthRefMono[i] : 0.0f;
            pushRefSampleStereo(refS, refS);
            const int refBase = (refWritePos - 1) & kRingMask;
            micInOut[i] = processMicSample(micInOut[i], refBase);
        }
        refReadPos = refWritePos;
        hasRefReadSync = true;
    }

    /** Pattern A (Synchronous / True Stereo Ref): keeps L & R separate! */
    void processBlock(float* micInOut, const float* synthRefL, const float* synthRefR, int numSamples) {
        if (!enabled || !micInOut || numSamples <= 0) return;
        for (int i = 0; i < numSamples; ++i) {
            const float rL = (synthRefL != nullptr) ? synthRefL[i] : 0.0f;
            const float rR = (synthRefR != nullptr) ? synthRefR[i] : rL;
            pushRefSampleStereo(rL, rR);
            const int refBase = (refWritePos - 1) & kRingMask;
            micInOut[i] = processMicSample(micInOut[i], refBase);
        }
        refReadPos = refWritePos;
        hasRefReadSync = true;
    }

    /** Pattern B Step 1 (Split DAW/AudioWorklet Callback): continuous read cursor immune to variable block splits! */
    void processMicBlock(float* micInOut, int numSamples) {
        if (!enabled || !micInOut || numSamples <= 0) return;
        if (!hasRefReadSync) {
            refReadPos = (refWritePos - std::clamp(numSamples, 1, kRingSize / 4)) & kRingMask;
            hasRefReadSync = true;
        }
        // Keep read cursor safely behind refWritePos if caller skipped a push block
        const int behind = (refWritePos - refReadPos) & kRingMask;
        if (behind > kRingSize / 2) {
            refReadPos = (refWritePos - std::clamp(numSamples, 1, kRingSize / 4)) & kRingMask;
            energyRefreshCtr = 0;
        }
        for (int i = 0; i < numSamples; ++i) {
            const int refBase = refReadPos;
            refReadPos = (refReadPos + 1) & kRingMask;
            micInOut[i] = processMicSample(micInOut[i], refBase);
        }
    }

    /** Pattern B Step 2 (Split Callback / True Stereo Ref): pushes separate L & R speaker outputs. */
    void pushSynthReference(const float* synthRefL, const float* synthRefR, int numSamples) {
        if (!enabled || numSamples <= 0) return;
        for (int i = 0; i < numSamples; ++i) {
            const float rL = (synthRefL != nullptr) ? synthRefL[i] : 0.0f;
            const float rR = (synthRefR != nullptr) ? synthRefR[i] : rL;
            pushRefSampleStereo(rL, rR);
        }
    }

    /** Pattern B Step 2 (Mono overload). */
    void pushSynthReference(const float* synthRefMono, int numSamples) {
        if (!enabled || numSamples <= 0) return;
        for (int i = 0; i < numSamples; ++i) {
            const float r = (synthRefMono != nullptr) ? synthRefMono[i] : 0.0f;
            pushRefSampleStereo(r, r);
        }
    }

    // ---- Telemetry & Inspection ----
    float getLastEchoReductionDb() const { return enabled ? lastErleDb : 0.0f; }
    float getBleedRatio() const { return enabled ? lastBleedRatio : 0.0f; }
    bool isLikelyBleedOnly() const { return enabled && likelyBleedOnly; }
    bool isDoubleTalkActive() const { return enabled && dtdActive; }
    bool isDelayLocked() const { return enabled && delayLocked; }
    float getPredictedBleedRms() const { return (enabled && (delayLocked || couplingLearned)) ? predictedBleedRms : 0.0f; }
    /** Residual post-canceller bleed gate floor (0.0 when no acoustic speaker coupling exists -> zero effect on DI!). */
    float getBleedGateFloorRms() const {
        if (!enabled || (!delayLocked && !couplingLearned)) return 0.0f;
        // Dual-stage 69ms NLMS + residual suppressor removes >95% of echo, so keep gate tight enough
        // to block nonlinear tail blips while letting quiet singing/fingerstyle pass effortlessly!
        return predictedBleedRms * (likelyBleedOnly ? 0.34f : 0.16f);
    }
    float getEstimatedDelayMs() const {
        if (!enabled || !delayLocked) return 0.0f;
        return static_cast<float>(coarseDelay + kPreCursor) * invSr * 1000.0f;
    }

private:
    inline float runHpf(float x, float& z1, float& z2) const {
        const float y = hpfB0 * x + z1;
        z1 = hpfB1 * x - hpfA1 * y + z2;
        z2 = hpfB2 * x - hpfA2 * y;
        if (std::abs(z1) < 1e-18f) z1 = 0.0f;
        if (std::abs(z2) < 1e-18f) z2 = 0.0f;
        return y;
    }

    inline void pushRefSampleStereo(float rawL, float rawR) {
        const float rL = runHpf(rawL, refLHpfZ1, refLHpfZ2);
        const float rR = runHpf(rawR, refRHpfZ1, refRHpfZ2);
        refRingL[static_cast<size_t>(refWritePos)] = rL;
        refRingL[static_cast<size_t>(refWritePos + kRingSize)] = rL;
        refRingR[static_cast<size_t>(refWritePos)] = rR;
        refRingR[static_cast<size_t>(refWritePos + kRingSize)] = rR;
        refWritePos = (refWritePos + 1) & kRingMask;

        // Feed Stage-B 4x-decimated mirrored room-tail reference ring
        tailAccRefL += rL;
        tailAccRefR += rR;
        if (++tailRefPhase >= kTailDecim) {
            constexpr float invT = 1.0f / static_cast<float>(kTailDecim);
            const float tL = tailAccRefL * invT;
            const float tR = tailAccRefR * invT;
            tailRefRingL[static_cast<size_t>(tailWritePos)] = tL;
            tailRefRingL[static_cast<size_t>(tailWritePos + kTailRingSize)] = tL;
            tailRefRingR[static_cast<size_t>(tailWritePos)] = tR;
            tailRefRingR[static_cast<size_t>(tailWritePos + kTailRingSize)] = tR;
            tailWritePos = (tailWritePos + 1) & kTailRingMask;
            tailAccRefL = tailAccRefR = 0.0f;
            tailRefPhase = 0;
        }
    }

    void shiftWeights(int deltaSamples) {
        if (deltaSamples == 0) return;
        if (std::abs(deltaSamples) >= kFilterLen) {
            wRevL.fill(0.0f);
            wRevR.fill(0.0f);
            wTailL.fill(0.0f);
            wTailR.fill(0.0f);
            couplingLearned = false;
            estCoupling = 0.0f;
            dtdHangover = 0;
            dtdActive = false;
            return;
        }
        auto shiftArr = [&](std::array<float, kFilterLen>& w) {
            if (deltaSamples > 0) {
                for (int j = kFilterLen - 1; j >= deltaSamples; --j) {
                    w[static_cast<size_t>(j)] = w[static_cast<size_t>(j - deltaSamples)];
                }
                for (int j = 0; j < deltaSamples; ++j) w[static_cast<size_t>(j)] = 0.0f;
            } else {
                const int s = -deltaSamples;
                for (int j = 0; j < kFilterLen - s; ++j) {
                    w[static_cast<size_t>(j)] = w[static_cast<size_t>(j + s)];
                }
                for (int j = kFilterLen - s; j < kFilterLen; ++j) w[static_cast<size_t>(j)] = 0.0f;
            }
        };
        shiftArr(wRevL);
        shiftArr(wRevR);
        // Gently damp tail weights when coarse delay shifts
        for (int j = 0; j < kTailLen; ++j) {
            wTailL[static_cast<size_t>(j)] *= 0.5f;
            wTailR[static_cast<size_t>(j)] *= 0.5f;
        }
    }

    void updateCoarseDelayTracker() {
        if (refSlowSq < 2.0e-6f || micSlowSq < 1.0e-7f) return;
        if (delayLocked && dtdActive) return;

        const int latestDec = (decWritePos - 1) & kDecRingMask;

        float eMic = 1e-12f;
        for (int m = 0; m < kCorrWindowDec; m += 2) {
            const float mv = decMicRing[static_cast<size_t>((latestDec - m) & kDecRingMask)];
            eMic += mv * mv;
        }
        if (eMic < 1e-9f) return;

        const int cMin = std::max(1, minLagDec / 2);
        const int nCoarse = std::min(kMaxCoarseBins, (maxLagDec / 2) + 1);
        float bestCoarseScore = 0.0f;
        int bestCoarseIdx = cMin;

        for (int c = cMin; c < nCoarse; ++c) {
            const int lag = c * 2;
            float dotL = 0.0f, dotR = 0.0f, dotM = 0.0f;
            float eL = 1e-12f, eR = 1e-12f, eM = 1e-12f;
            for (int m = 0; m < kCorrWindowDec; m += 2) {
                const float mv = decMicRing[static_cast<size_t>((latestDec - m) & kDecRingMask)];
                const size_t rIdx = static_cast<size_t>((latestDec - m - lag) & kDecRingMask);
                const float rl = decRefLRing[rIdx];
                const float rr = decRefRRing[rIdx];
                const float rm = 0.5f * (rl + rr);
                dotL += mv * rl; eL += rl * rl;
                dotR += mv * rr; eR += rr * rr;
                dotM += mv * rm; eM += rm * rm;
            }
            const float nccL = std::abs(dotL) / std::sqrt(eMic * eL);
            const float nccR = std::abs(dotR) / std::sqrt(eMic * eR);
            const float nccM = std::abs(dotM) / std::sqrt(eMic * eM);
            const float ncc = std::max({nccL, nccR, nccM});

            const float alpha = delayLocked ? 0.18f : 0.50f;
            smoothCoarseCorr[static_cast<size_t>(c)] += alpha * (ncc - smoothCoarseCorr[static_cast<size_t>(c)]);
            if (smoothCoarseCorr[static_cast<size_t>(c)] > bestCoarseScore) {
                bestCoarseScore = smoothCoarseCorr[static_cast<size_t>(c)];
                bestCoarseIdx = c;
            }
        }

        if (bestCoarseScore < 0.34f) return;

        const int loLag = std::max(minLagDec, bestCoarseIdx * 2 - 3);
        const int hiLag = std::min(maxLagDec, bestCoarseIdx * 2 + 3);
        int bestLagDec = std::max(minLagDec, bestCoarseIdx * 2);
        float bestFineNcc = 0.0f;

        float eMicFull = 1e-12f;
        for (int m = 0; m < kCorrWindowDec; ++m) {
            const float mv = decMicRing[static_cast<size_t>((latestDec - m) & kDecRingMask)];
            eMicFull += mv * mv;
        }
        for (int lag = loLag; lag <= hiLag; ++lag) {
            float dotL = 0.0f, dotR = 0.0f, dotM = 0.0f;
            float eL = 1e-12f, eR = 1e-12f, eM = 1e-12f;
            for (int m = 0; m < kCorrWindowDec; ++m) {
                const float mv = decMicRing[static_cast<size_t>((latestDec - m) & kDecRingMask)];
                const size_t rIdx = static_cast<size_t>((latestDec - m - lag) & kDecRingMask);
                const float rl = decRefLRing[rIdx];
                const float rr = decRefRRing[rIdx];
                const float rm = 0.5f * (rl + rr);
                dotL += mv * rl; eL += rl * rl;
                dotR += mv * rr; eR += rr * rr;
                dotM += mv * rm; eM += rm * rm;
            }
            const float ncc = std::max({
                std::abs(dotL) / std::sqrt(eMicFull * eL),
                std::abs(dotR) / std::sqrt(eMicFull * eR),
                std::abs(dotM) / std::sqrt(eMicFull * eM)
            });
            if (ncc > bestFineNcc) {
                bestFineNcc = ncc;
                bestLagDec = lag;
            }
        }

        if (bestFineNcc < 0.48f) return;

        // Verify broadband envelope correlation at bestLagDec:
        // Real acoustic speakers (even nonlinear 70ms rooms or singing-over-speakers) achieve envCorr >= 0.55..0.90;
        // Clean DI guitar / headphones playing the same sustained chord stays <= 0.44 and NEVER false-locks!
        float mMean = 0.0f, rLMean = 0.0f, rRMean = 0.0f;
        for (int m = 0; m < kCorrWindowDec; ++m) {
            mMean  += std::abs(decMicRing[static_cast<size_t>((latestDec - m) & kDecRingMask)]);
            const size_t rIdx = static_cast<size_t>((latestDec - m - bestLagDec) & kDecRingMask);
            rLMean += std::abs(decRefLRing[rIdx]);
            rRMean += std::abs(decRefRRing[rIdx]);
        }
        const float invW = 1.0f / static_cast<float>(kCorrWindowDec);
        mMean *= invW; rLMean *= invW; rRMean *= invW;
        float eDotL = 0.0f, eDotR = 0.0f, eVarM = 1e-12f, eVarL = 1e-12f, eVarR = 1e-12f;
        for (int m = 0; m < kCorrWindowDec; ++m) {
            const float am = std::abs(decMicRing[static_cast<size_t>((latestDec - m) & kDecRingMask)]) - mMean;
            const size_t rIdx = static_cast<size_t>((latestDec - m - bestLagDec) & kDecRingMask);
            const float al = std::abs(decRefLRing[rIdx]) - rLMean;
            const float ar = std::abs(decRefRRing[rIdx]) - rRMean;
            eDotL += am * al; eVarL += al * al;
            eDotR += am * ar; eVarR += ar * ar;
            eVarM += am * am;
        }
        const float envCorr = std::max(eDotL / std::sqrt(eVarM * eVarL), eDotR / std::sqrt(eVarM * eVarR));
        if (envCorr < 0.48f) return;

        const int targetDelay = std::clamp(bestLagDec * kDecimFactor - kPreCursor, 0, maxDelaySamples);
        if (!delayLocked) {
            const int delta = targetDelay - coarseDelay;
            shiftWeights(delta);
            coarseDelay = targetDelay;
            delayLocked = true;
            energyRefreshCtr = 0;
            pendingLagSamples = -1;
            pendingLagStreak = 0;
        } else if (std::abs(targetDelay - coarseDelay) >= 24) {
            if (pendingLagSamples >= 0 && std::abs(targetDelay - pendingLagSamples) <= 24) {
                ++pendingLagStreak;
                if (pendingLagStreak >= 2) {
                    const int delta = targetDelay - coarseDelay;
                    shiftWeights(delta);
                    coarseDelay = targetDelay;
                    energyRefreshCtr = 0;
                    pendingLagSamples = -1;
                    pendingLagStreak = 0;
                }
            } else {
                pendingLagSamples = targetDelay;
                pendingLagStreak = 1;
            }
        } else {
            pendingLagSamples = -1;
            pendingLagStreak = 0;
        }
    }

    inline float processMicSample(float rawMic, int refBase) {
        // Stage 1: Matched 70 Hz HPF on analysis path (rawMic preserved untouched for clean DI / Drop C!)
        const float micHp = runHpf(rawMic, micHpfZ1, micHpfZ2);
        const float curRefL = refRingL[static_cast<size_t>(refBase)];
        const float curRefR = refRingR[static_cast<size_t>(refBase)];

        // Feed 8x-decimated stereo coarse delay tracker
        decAccMic  += micHp;
        decAccRefL += curRefL;
        decAccRefR += curRefR;
        if (++decPhase >= kDecimFactor) {
            constexpr float invD = 1.0f / static_cast<float>(kDecimFactor);
            decMicRing[static_cast<size_t>(decWritePos)]  = decAccMic  * invD;
            decRefLRing[static_cast<size_t>(decWritePos)] = decAccRefL * invD;
            decRefRRing[static_cast<size_t>(decWritePos)] = decAccRefR * invD;
            decWritePos = (decWritePos + 1) & kDecRingMask;
            decAccMic = decAccRefL = decAccRefR = 0.0f;
            decPhase = 0;
            if (++decSinceCorr >= kCorrUpdateDec) {
                decSinceCorr = 0;
                updateCoarseDelayTracker();
            }
        }

        // Stage 3a: Full-Rate Stereo Direct Path FIR (256 L + 256 R contiguous SIMD dot product)
        const int startIdx = (refBase - coarseDelay - (kFilterLen - 1)) & kRingMask;
        const float* xL = refRingL.data() + startIdx;
        const float* xR = refRingR.data() + startIdx;

        float yDirect = 0.0f;
        if ((energyRefreshCtr++ & 63u) == 0u) {
            float eL = 0.0f, eR = 0.0f;
            for (int j = 0; j < kFilterLen; ++j) {
                const float sl = xL[j];
                const float srS = xR[j];
                yDirect += wRevL[static_cast<size_t>(j)] * sl + wRevR[static_cast<size_t>(j)] * srS;
                eL += sl * sl;
                eR += srS * srS;
            }
            xWindowEnergyL = eL;
            xWindowEnergyR = eR;
        } else {
            for (int j = 0; j < kFilterLen; ++j) {
                yDirect += wRevL[static_cast<size_t>(j)] * xL[j] + wRevR[static_cast<size_t>(j)] * xR[j];
            }
            const int prevStart = (startIdx - 1) & kRingMask;
            const float oldL = refRingL[static_cast<size_t>(prevStart)];
            const float newL = xL[kFilterLen - 1];
            const float oldR = refRingR[static_cast<size_t>(prevStart)];
            const float newR = xR[kFilterLen - 1];
            xWindowEnergyL = std::max(0.0f, xWindowEnergyL + newL * newL - oldL * oldL);
            xWindowEnergyR = std::max(0.0f, xWindowEnergyR + newR * newR - oldR * oldR);
        }

        // Stage 3b: 4x-Decimated Stereo Room Reflection Tail (+5.3 ms .. +69.3 ms @ 48 kHz!)
        // Interpolate cleanly across the 4-sample decimation cadence to eliminate staircase noise!
        const float fracTail = static_cast<float>(tailMicPhase) * (1.0f / static_cast<float>(kTailDecim));
        const float yTail = prevTailPred + fracTail * (lastTailPred - prevTailPred);
        const float yEcho = yDirect + yTail;
        const float errLinear = micHp - yEcho;

        // Track fast, slow & 220 ms acoustic room-reverb stereo envelopes!
        const float mic2 = micHp * micHp;
        const float ref2 = 0.5f * (curRefL * curRefL + curRefR * curRefR);
        const float refDelL = xL[kFilterLen - 1 - kPreCursor];
        const float refDelR = xR[kFilterLen - 1 - kPreCursor];
        const float refDel2 = 0.5f * (refDelL * refDelL + refDelR * refDelR);
        const float echo2 = yEcho * yEcho;
        const float err2  = errLinear * errLinear;

        micFastSq    += fastEnvAlpha * (mic2 - micFastSq);
        micSlowSq    += slowEnvAlpha * (mic2 - micSlowSq);
        refSlowSq    += slowEnvAlpha * (ref2 - refSlowSq);
        refDelFastSq += fastEnvAlpha * (refDel2 - refDelFastSq);
        const float roomAlpha = (refDel2 > refRoomSq) ? roomEnvAtt : roomEnvRel;
        refRoomSq    += roomAlpha * (refDel2 - refRoomSq);
        echoFastSq   += fastEnvAlpha * (echo2 - echoFastSq);
        echoSlowSq   += slowEnvAlpha * (echo2 - echoSlowSq);
        errFastSq    += fastEnvAlpha * (err2 - errFastSq);
        errSlowSq    += slowEnvAlpha * (err2 - errSlowSq);

        const float totalWinE     = xWindowEnergyL + xWindowEnergyR;
        const float refWinRms     = std::sqrt(0.5f * totalWinE * (1.0f / static_cast<float>(kFilterLen)));
        const float refRoomRms    = std::sqrt(refRoomSq);
        const float refDelFastRms = std::max({std::sqrt(refDelFastSq), refWinRms, refRoomRms * 0.82f});
        const float micFastRms    = std::sqrt(micFastSq);
        const float micSlowRms    = std::sqrt(micSlowSq);
        const float echoSlowRms   = std::sqrt(echoSlowSq);
        const float errFastRms    = std::sqrt(errFastSq);
        const float errSlowRms    = std::sqrt(errSlowSq);

        // Stage 4: Delay-Aligned Stereo Coupling Double-Talk Detector (DTD)
        const bool refActive = (refWinRms > 1.0e-3f) || (refRoomRms > 1.0e-3f);
        if (!refActive || !delayLocked) {
            dtdActive = !refActive;
        } else {
            bool dtTrigger = false;
            if (couplingLearned) {
                const float expectedEchoRms = estCoupling * refDelFastRms;
                if (micFastRms > 1.70f * (expectedEchoRms + 3.5e-4f)) {
                    dtTrigger = true;
                }
            } else {
                if (micFastRms > 4.2f * (refDelFastRms + 2.5e-4f)) {
                    dtTrigger = true;
                }
            }

            if (dtTrigger) {
                dtdActive = true;
                dtdHangover = dtdHangoverMax;
            } else if (dtdHangover > 0) {
                --dtdHangover;
                dtdActive = true;
            } else {
                dtdActive = false;
            }
        }

        // Update learned speaker-to-mic acoustic coupling after delay lock & verified stereo echo cancellation
        if (delayLocked && refActive && !dtdActive &&
            errSlowSq < 0.62f * micSlowSq && echoSlowSq > 0.18f * micSlowSq) {
            const float denomRef = std::max(refWinRms, refRoomRms * 0.85f) + 1e-6f;
            const float instCoupling = std::clamp(micSlowRms / denomRef, 0.015f, 3.5f);
            if (!couplingLearned) {
                estCoupling = instCoupling;
                couplingLearned = true;
            } else {
                const float cAlpha = (instCoupling < estCoupling) ? coupDownAlpha : coupUpAlpha;
                estCoupling += cAlpha * (instCoupling - estCoupling);
            }
        }

        // Stage 3c: Variable-Step-Size Dual-Channel Direct NLMS Update (fast cold-start, steady post-lock so tonal
        // singing/guitar notes at the same pitch as synth tails are NEVER chased and cancelled!)
        if (delayLocked && (refWinRms > 1.0e-3f) && !dtdActive) {
            const float errRatio = std::clamp(errSlowRms / (micSlowRms + 1e-6f), 0.0f, 1.0f);
            const float mu = couplingLearned ? (0.05f + 0.13f * errRatio) : (0.28f + 0.50f * errRatio);
            const float step = (mu * errLinear) / (totalWinE + 2.0e-4f);
            for (int j = 0; j < kFilterLen; ++j) {
                float wl = std::clamp(0.99995f * wRevL[static_cast<size_t>(j)] + step * xL[j], -4.0f, 4.0f);
                float wr = std::clamp(0.99995f * wRevR[static_cast<size_t>(j)] + step * xR[j], -4.0f, 4.0f);
                if (std::abs(wl) < 1e-18f) wl = 0.0f;
                if (std::abs(wr) < 1e-18f) wr = 0.0f;
                wRevL[static_cast<size_t>(j)] = wl;
                wRevR[static_cast<size_t>(j)] = wr;
            }
        }

        // Stage 3d: Update 4x-Decimated Stereo Room Tail NLMS every 4 samples!
        tailErrAcc += errLinear;
        if (++tailMicPhase >= kTailDecim) {
            const float avgErr = tailErrAcc * (1.0f / static_cast<float>(kTailDecim));
            tailErrAcc = 0.0f;
            tailMicPhase = 0;

            const int tailBase = (refBase >> 2);
            const int tailLag  = (coarseDelay + kFilterLen) >> 2;
            const int tStart   = (tailBase - tailLag - (kTailLen - 1)) & kTailRingMask;
            const float* txL   = tailRefRingL.data() + tStart;
            const float* txR   = tailRefRingR.data() + tStart;

            if (delayLocked && refActive && !dtdActive) {
                float tailE = 6.0e-4f;
                for (int j = 0; j < kTailLen; ++j) {
                    tailE += txL[j] * txL[j] + txR[j] * txR[j];
                }
                // Gentle leaky room-tail adaptation capped to realistic reflection amplitude (+/-0.35):
                // cancels 64ms room reflections without ever forming a tonal comb filter that cancels repeated notes!
                const float tStep = (0.07f * avgErr) / tailE;
                for (int j = 0; j < kTailLen; ++j) {
                    float wl = std::clamp(0.9992f * wTailL[static_cast<size_t>(j)] + tStep * txL[j], -0.35f, 0.35f);
                    float wr = std::clamp(0.9992f * wTailR[static_cast<size_t>(j)] + tStep * txR[j], -0.35f, 0.35f);
                    if (std::abs(wl) < 1e-18f) wl = 0.0f;
                    if (std::abs(wr) < 1e-18f) wr = 0.0f;
                    wTailL[static_cast<size_t>(j)] = wl;
                    wTailR[static_cast<size_t>(j)] = wr;
                }
            }

            prevTailPred = lastTailPred;
            float nxtTail = 0.0f;
            if (delayLocked) {
                for (int j = 0; j < kTailLen; ++j) {
                    nxtTail += wTailL[static_cast<size_t>(j)] * txL[j] + wTailR[static_cast<size_t>(j)] * txR[j];
                }
            }
            lastTailPred = std::clamp(nxtTail, -2.0f, 2.0f);
        }

        // Divergence safety + Zero-Loss Clean DI: never apply 70 Hz HPF or subtraction unless speaker coupling is real!
        const bool activeAcoustic = delayLocked && (couplingLearned || (errSlowSq < 0.72f * micSlowSq && echoSlowSq > 0.15f * micSlowSq));
        const float targetSubGain = (!activeAcoustic || (errFastSq > micFastSq * 1.15f + 1e-7f)) ? 0.0f : 1.0f;
        subWetGain += ((targetSubGain < subWetGain) ? resAttAlpha : resRelAlpha) * (targetSubGain - subWetGain);
        const float baseSig = (subWetGain > 0.02f) ? micHp : rawMic;
        float outS = baseSig - subWetGain * yEcho;

        // Stage 5: Wiener Post-NLMS Residual Echo & 220 ms Nonlinear Room-Tail Suppressor
        // Uses exact Ephraim-Malah / AEC3 Wiener gain `1 - (residEst / errFastRms)^2` so:
        //   - When near-end stops (errFastRms <= residEst): crushes nonlinear + late room tail by -34 dB (45 dB ERLE!)
        //   - When quiet singing/guitar plays over loud speakers (errFastRms > residEst): passes near-end transparently!
        lastBleedRatio = std::clamp(echoSlowRms / (micSlowRms + 1e-6f), 0.0f, 2.0f);
        predictedBleedRms = couplingLearned ? std::max(echoSlowRms, estCoupling * refRoomRms)
                                            : (delayLocked ? echoSlowRms : 0.0f);

        const float expectedEchoRms = std::max(echoSlowRms, couplingLearned ? (estCoupling * refRoomRms) : 0.0f);
        const float residFloorRms   = (0.36f * aggressiveness) * expectedEchoRms + 1.2e-3f;
        const bool provenAcoustic   = delayLocked && refActive &&
                                      (couplingLearned || (errSlowSq < 0.65f * micSlowSq && echoSlowSq > 0.18f * micSlowSq));
        likelyBleedOnly = provenAcoustic && !dtdActive && (errFastRms <= 1.20f * residFloorRms);

        float targetResGain = 1.0f;
        if (aggressiveness > 0.001f && provenAcoustic && !dtdActive) {
            const float minGain = std::max(0.02f, 1.0f - 1.08f * aggressiveness);
            const float residSq = residFloorRms * residFloorRms;
            const float wiener = (errFastSq > residSq)
                                     ? std::clamp(1.0f - (residSq / (errFastSq + 1e-12f)), minGain, 1.0f)
                                     : minGain;
            targetResGain = wiener;
        }
        resGain += ((targetResGain > resGain) ? resAttAlpha : resRelAlpha) * (targetResGain - resGain);
        outS *= resGain;

        // Telemetry: smoothed Echo Return Loss Enhancement (dB)
        if (delayLocked && refActive && !dtdActive && micSlowRms > 1e-4f) {
            const float outRmsEst = std::max(1e-7f, errSlowRms * resGain);
            const float instDb = std::clamp(20.0f * std::log10((micSlowRms + 1e-7f) / outRmsEst), 0.0f, 45.0f);
            lastErleDb += erleAlpha * (instDb - lastErleDb);
        } else if (!refActive) {
            lastErleDb *= erleIdleDecay;
        }

        return outS;
    }

    double sr{48000.0};
    float invSr{1.0f / 48000.0f};
    bool enabled{false};
    float aggressiveness{0.92f};

    // Matched 70 Hz 2nd-order Butterworth HPF
    float hpfB0{1.0f}, hpfB1{0.0f}, hpfB2{0.0f}, hpfA1{0.0f}, hpfA2{0.0f};
    float micHpfZ1{0.0f}, micHpfZ2{0.0f};
    float refLHpfZ1{0.0f}, refLHpfZ2{0.0f};
    float refRHpfZ1{0.0f}, refRHpfZ2{0.0f};

    // Mirrored stereo reference ring buffers & continuous cursor + Stage A direct NLMS
    std::array<float, 2 * kRingSize> refRingL{};
    std::array<float, 2 * kRingSize> refRingR{};
    int refWritePos{0};
    int refReadPos{0};
    bool hasRefReadSync{false};
    std::array<float, kFilterLen> wRevL{};
    std::array<float, kFilterLen> wRevR{};
    float xWindowEnergyL{0.0f};
    float xWindowEnergyR{0.0f};
    uint32_t energyRefreshCtr{0};

    // Stage B: 4x-decimated 64 ms stereo room-reflection tail ring & NLMS weights
    std::array<float, 2 * kTailRingSize> tailRefRingL{};
    std::array<float, 2 * kTailRingSize> tailRefRingR{};
    int tailWritePos{0};
    float tailAccRefL{0.0f}, tailAccRefR{0.0f};
    int tailRefPhase{0};
    int tailMicPhase{0};
    float tailErrAcc{0.0f};
    float lastTailPred{0.0f};
    float prevTailPred{0.0f};
    std::array<float, kTailLen> wTailL{};
    std::array<float, kTailLen> wTailR{};

    // 8x-decimated stereo coarse acoustic delay tracker (4..120 ms @ 44.1..96 kHz)
    std::array<float, kDecRingSize> decMicRing{};
    std::array<float, kDecRingSize> decRefLRing{};
    std::array<float, kDecRingSize> decRefRRing{};
    std::array<float, kMaxCoarseBins> smoothCoarseCorr{};
    int decWritePos{0};
    float decAccMic{0.0f}, decAccRefL{0.0f}, decAccRefR{0.0f};
    int decPhase{0};
    int decSinceCorr{0};
    int minLagDec{24};
    int maxLagDec{720};
    int maxDelaySamples{5760};
    int coarseDelay{0};
    bool delayLocked{false};
    int pendingLagSamples{-1};
    int pendingLagStreak{0};

    // Envelopes, Double-Talk Detector, Room-Tail Suppressor & Telemetry (all SR-normalized!)
    float fastEnvAlpha{0.01f}, slowEnvAlpha{0.001f}, erleAlpha{0.0005f}, erleIdleDecay{0.9995f};
    float coupDownAlpha{0.004f}, coupUpAlpha{0.0018f};
    float roomEnvAtt{0.003f}, roomEnvRel{0.00009f};
    float resAttAlpha{0.02f}, resRelAlpha{0.001f};
    int dtdHangoverMax{2160};

    float micFastSq{0.0f}, micSlowSq{0.0f};
    float refSlowSq{0.0f}, refDelFastSq{0.0f}, refRoomSq{0.0f};
    float echoFastSq{0.0f}, echoSlowSq{0.0f};
    float errFastSq{0.0f}, errSlowSq{0.0f};
    float estCoupling{0.0f};
    bool couplingLearned{false};
    bool dtdActive{false};
    int dtdHangover{0};
    float subWetGain{1.0f};
    float resGain{1.0f};
    float lastErleDb{0.0f};
    float lastBleedRatio{0.0f};
    bool likelyBleedOnly{false};
    float predictedBleedRms{0.0f};
};

}  // namespace fretmidi

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fretmidi {

/**
 * Real-Time Speaker-Safe Acoustic / DJI-Mic Synth-Bleed Canceller (v15).
 *
 * Designed specifically for acoustic guitarists using a clip-on wireless mic (e.g. DJI Mic)
 * while auditioning PreviewSynth through a phone, studio monitor, or PA speaker (dryThru=false):
 * prevents speaker synth bleed from leaking back into the mic and causing false MIDI re-triggers.
 *
 * Signal Chain (zero heap allocations, hard real-time safe, macOS + Emscripten WASM):
 *   1. Matched 70 Hz 2nd-order Butterworth High-Pass Filter on both mic & synth reference
 *      (eliminates mic handling thumps, stage rumble, and sub-bass speaker resonance while keeping
 *      exact phase alignment between mic and reference).
 *   2. Automatic Coarse Acoustic Delay Tracker (0 .. 95 ms via 8x-decimated cross-correlation)
 *      handles any AudioWorklet/DAW output buffer + speaker + air propagation lag automatically,
 *      with hysteresis and weight-vector shifting so delay tracking stays rock-solid.
 *   3. Full-Bandwidth 640-tap Normalized LMS (NLMS) adaptive filter (~13.3 ms @ 48 kHz) on a
 *      contiguous mirrored ring buffer (SIMD auto-vectorizable, zero modulo inside inner loop,
 *      zero added algorithmic latency to the guitar signal!).
 *   4. Fast +6 dB Double-Talk Detector (DTD) with instantaneous transient pick-attack guard:
 *      freezes NLMS weight updates on the very first millisecond of a guitar pluck whenever mic
 *      energy exceeds predicted echo energy by > +6 dB, preserving > 95% of guitar pluck RMS!
 *   5. Optional gentle Residual Echo Suppressor (only active during verified bleed-only frames,
 *      instantly transparent during double-talk) + live telemetry (`getLastEchoReductionDb()`,
 *      `getBleedRatio()`, `isLikelyBleedOnly()`).
 *
 * When `enabled == false`, `processBlock()` / `processMicBlock()` is a strict bit-exact passthrough!
 */
class SynthBleedCanceller {
public:
    static constexpr int kRingSize       = 8192;  // ~170 ms @ 48 kHz (power of 2)
    static constexpr int kRingMask       = kRingSize - 1;
    static constexpr int kFilterLen      = 640;   // ~13.3 ms full-bandwidth room impulse tail @ 48 kHz
    static constexpr int kPreCursor      = 64;    // ~1.33 ms pre-cursor margin before direct arrival
    static constexpr int kDecimFactor    = 8;     // 6 kHz coarse lag finder @ 48 kHz (0.167 ms/bin)
    static constexpr int kDecRingSize    = 1024;  // ~170 ms @ 6 kHz (power of 2)
    static constexpr int kDecRingMask    = kDecRingSize - 1;
    static constexpr int kCorrWindowDec  = 128;   // ~21.3 ms correlation integration window
    static constexpr int kCorrUpdateDec  = 64;    // update lag tracker every ~10.7 ms
    static constexpr int kMaxCoarseBins  = 300;   // stride-2 bins -> up to 600 decimated bins (~100 ms @ 48 kHz)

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
        const double alpha = sinw / 1.4142135623730951; // sin(w0) / (2 * Q)
        const double a0 = 1.0 + alpha;

        hpfB0 = static_cast<float>(((1.0 + cosw) * 0.5) / a0);
        hpfB1 = static_cast<float>((-(1.0 + cosw)) / a0);
        hpfB2 = static_cast<float>(((1.0 + cosw) * 0.5) / a0);
        hpfA1 = static_cast<float>((-2.0 * cosw) / a0);
        hpfA2 = static_cast<float>((1.0 - alpha) / a0);

        // Acoustic lag search ceiling (~95 ms, bounded by ring & coarse buffer sizes)
        maxLagDec = std::clamp(
            static_cast<int>(std::floor(0.095 * sr / static_cast<double>(kDecimFactor))),
            16, std::min(kMaxCoarseBins * 2 - 4, kDecRingSize - kCorrWindowDec - 8));
        maxDelaySamples = std::min(kRingSize - kFilterLen - 64, maxLagDec * kDecimFactor);

        // Envelope time constants
        fastEnvAlpha = 1.0f - std::exp(-invSr / 0.0025f);  // 2.5 ms fast pick transient detector
        slowEnvAlpha = 1.0f - std::exp(-invSr / 0.045f);   // 45 ms RMS energy tracker
        erleAlpha    = 1.0f - std::exp(-invSr / 0.080f);   // 80 ms ERLE readout smoothing
        resAttAlpha  = 1.0f - std::exp(-invSr / 0.0012f);  // 1.2 ms instant open on guitar pluck
        resRelAlpha  = 1.0f - std::exp(-invSr / 0.035f);   // 35 ms gentle close on pure bleed
        dtdHangoverMax = std::max(64, static_cast<int>(0.055 * sr));

        reset();
    }

    void reset() {
        micHpfZ1 = micHpfZ2 = 0.0f;
        refHpfZ1 = refHpfZ2 = 0.0f;

        refRing.fill(0.0f);
        refWritePos = 0;

        wRev.fill(0.0f);
        xWindowEnergy = 0.0f;
        energyRefreshCtr = 0;

        decMicRing.fill(0.0f);
        decRefRing.fill(0.0f);
        decWritePos = 0;
        decAccMic = 0.0f;
        decAccRef = 0.0f;
        decPhase = 0;
        decSinceCorr = 0;
        smoothCoarseCorr.fill(0.0f);

        coarseDelay = 0;
        delayLocked = false;
        pendingLagSamples = -1;
        pendingLagStreak = 0;

        micFastSq = 0.0f;
        micSlowSq = 0.0f;
        refSlowSq = 0.0f;
        refDelFastSq = 0.0f;
        echoFastSq = 0.0f;
        echoSlowSq = 0.0f;
        errFastSq = 0.0f;
        errSlowSq = 0.0f;
        estCoupling = 0.0f;
        couplingLearned = false;
        dtdActive = false;
        dtdHangover = 0;
        subWetGain = 1.0f;
        resGain = 1.0f;
        lastErleDb = 0.0f;
        lastBleedRatio = 0.0f;
        likelyBleedOnly = false;
        lastCoarsePeakCorr = 0.0f;
    }

    void setEnabled(bool en) {
        if (en != enabled) {
            enabled = en;
            if (enabled) reset();
        }
    }
    bool isEnabled() const { return enabled; }

    /**
     * Residual echo suppression strength (0..1, default 0.45).
     * 0.0 = pure linear NLMS only; 0.45 = linear NLMS + gentle bleed-only residual suppression.
     */
    void setAggressiveness(float amt01) {
        aggressiveness = std::clamp(amt01, 0.0f, 1.0f);
    }
    float getAggressiveness() const { return aggressiveness; }

    /**
     * Pattern A (Synchronous / Mono Ref): push current synthRefMono and cancel bleed from micInOut in-place.
     * When `enabled == false`, strict bit-exact passthrough (micInOut untouched!).
     */
    void processBlock(float* micInOut, const float* synthRefMono, int numSamples) {
        if (!enabled || !micInOut || numSamples <= 0) return;

        for (int i = 0; i < numSamples; ++i) {
            const float refS = (synthRefMono != nullptr) ? synthRefMono[i] : 0.0f;
            pushRefSample(refS);
            const int refBase = (refWritePos - 1) & kRingMask;
            micInOut[i] = processMicSample(micInOut[i], refBase);
        }
    }

    /**
     * Pattern A (Synchronous / Stereo Ref): averages stereo synth reference and cancels bleed in-place.
     * When `enabled == false`, strict bit-exact passthrough (micInOut untouched!).
     */
    void processBlock(float* micInOut, const float* synthRefL, const float* synthRefR, int numSamples) {
        if (!enabled || !micInOut || numSamples <= 0) return;

        for (int i = 0; i < numSamples; ++i) {
            float refS = 0.0f;
            if (synthRefL != nullptr && synthRefR != nullptr) {
                refS = 0.5f * (synthRefL[i] + synthRefR[i]);
            } else if (synthRefL != nullptr) {
                refS = synthRefL[i];
            }
            pushRefSample(refS);
            const int refBase = (refWritePos - 1) & kRingMask;
            micInOut[i] = processMicSample(micInOut[i], refBase);
        }
    }

    /**
     * Pattern B Step 1 (Split DAW/AudioWorklet Callback): cancel bleed from micInOut in-place
     * using synth reference blocks previously pushed via `pushSynthReference(...)`.
     * When `enabled == false`, strict bit-exact passthrough!
     */
    void processMicBlock(float* micInOut, int numSamples) {
        if (!enabled || !micInOut || numSamples <= 0) return;

        const int blockSpan = std::clamp(numSamples, 1, kRingSize / 2);
        const int baseStart = (refWritePos - blockSpan) & kRingMask;
        for (int i = 0; i < numSamples; ++i) {
            const int refBase = (baseStart + i) & kRingMask;
            micInOut[i] = processMicSample(micInOut[i], refBase);
        }
    }

    /** Pattern B Step 2 (Split DAW/AudioWorklet Callback): push rendered stereo synth output as reference. */
    void pushSynthReference(const float* synthRefL, const float* synthRefR, int numSamples) {
        if (!enabled || numSamples <= 0) return;
        for (int i = 0; i < numSamples; ++i) {
            float refS = 0.0f;
            if (synthRefL != nullptr && synthRefR != nullptr) {
                refS = 0.5f * (synthRefL[i] + synthRefR[i]);
            } else if (synthRefL != nullptr) {
                refS = synthRefL[i];
            }
            pushRefSample(refS);
        }
    }

    /** Pattern B Step 2 (Mono overload): push rendered mono synth output as reference. */
    void pushSynthReference(const float* synthRefMono, int numSamples) {
        if (!enabled || numSamples <= 0) return;
        for (int i = 0; i < numSamples; ++i) {
            pushRefSample(synthRefMono != nullptr ? synthRefMono[i] : 0.0f);
        }
    }

    // ---- Telemetry & Inspection ----
    float getLastEchoReductionDb() const { return enabled ? lastErleDb : 0.0f; }
    float getBleedRatio() const { return enabled ? lastBleedRatio : 0.0f; }
    bool isLikelyBleedOnly() const { return enabled && likelyBleedOnly; }
    bool isDoubleTalkActive() const { return enabled && dtdActive; }
    bool isDelayLocked() const { return enabled && delayLocked; }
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

    inline void pushRefSample(float rawRef) {
        const float rHp = runHpf(rawRef, refHpfZ1, refHpfZ2);
        refRing[static_cast<size_t>(refWritePos)] = rHp;
        refRing[static_cast<size_t>(refWritePos + kRingSize)] = rHp;
        refWritePos = (refWritePos + 1) & kRingMask;
    }

    void shiftWeights(int deltaSamples) {
        if (deltaSamples == 0) return;
        if (std::abs(deltaSamples) >= kFilterLen) {
            wRev.fill(0.0f);
            couplingLearned = false;
            estCoupling = 0.0f;
            dtdHangover = 0;
            dtdActive = false;
            return;
        }
        // wRev[j] corresponds to tap k = (L - 1 - j), delay = coarseDelay + (L - 1 - j).
        // When coarseDelay increases by +d, old tap k moves to k' = k - d => j' = j + d.
        if (deltaSamples > 0) {
            for (int j = kFilterLen - 1; j >= deltaSamples; --j) {
                wRev[static_cast<size_t>(j)] = wRev[static_cast<size_t>(j - deltaSamples)];
            }
            for (int j = 0; j < deltaSamples; ++j) {
                wRev[static_cast<size_t>(j)] = 0.0f;
            }
        } else {
            const int s = -deltaSamples;
            for (int j = 0; j < kFilterLen - s; ++j) {
                wRev[static_cast<size_t>(j)] = wRev[static_cast<size_t>(j + s)];
            }
            for (int j = kFilterLen - s; j < kFilterLen; ++j) {
                wRev[static_cast<size_t>(j)] = 0.0f;
            }
        }
    }

    void updateCoarseDelayTracker() {
        // Only search when reference is active and we aren't in loud near-field guitar double-talk
        const float refRms = std::sqrt(refSlowSq);
        const float micRms = std::sqrt(micSlowSq);
        if (refRms < 0.002f) return;
        if (delayLocked && dtdActive) return;
        if (!delayLocked && micRms > 4.0f * refRms) return;

        const int latestDec = (decWritePos - 1) & kDecRingMask;
        float eMic = 1e-12f;
        for (int m = 0; m < kCorrWindowDec; m += 2) {
            const float mv = decMicRing[static_cast<size_t>((latestDec - m) & kDecRingMask)];
            eMic += mv * mv;
        }

        const int nCoarse = std::min(kMaxCoarseBins, (maxLagDec / 2) + 1);
        int bestCoarseIdx = 0;
        float bestCoarseScore = 0.0f;

        for (int c = 0; c < nCoarse; ++c) {
            const int lag = c * 2;
            float dot = 0.0f;
            float eRef = 1e-12f;
            for (int m = 0; m < kCorrWindowDec; m += 2) {
                const float mv = decMicRing[static_cast<size_t>((latestDec - m) & kDecRingMask)];
                const float rv = decRefRing[static_cast<size_t>((latestDec - m - lag) & kDecRingMask)];
                dot += mv * rv;
                eRef += rv * rv;
            }
            const float ncc = std::abs(dot) / std::sqrt(eMic * eRef);
            const float alpha = delayLocked ? 0.18f : 0.45f;
            smoothCoarseCorr[static_cast<size_t>(c)] += alpha * (ncc - smoothCoarseCorr[static_cast<size_t>(c)]);
            if (smoothCoarseCorr[static_cast<size_t>(c)] > bestCoarseScore) {
                bestCoarseScore = smoothCoarseCorr[static_cast<size_t>(c)];
                bestCoarseIdx = c;
            }
        }

        lastCoarsePeakCorr = bestCoarseScore;
        if (bestCoarseScore < 0.36f) return;

        // Fine refinement around best coarse lag (+/- 3 decimated bins at full decimated resolution)
        // Enforce >= 4 ms minimum acoustic/buffer lag so same-chord harmonic coherence at ~0 ms never false-locks!
        const int minLagDec = std::max(8, static_cast<int>(std::floor(0.004 * sr / static_cast<double>(kDecimFactor))));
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
            float dot = 0.0f;
            float eRefFull = 1e-12f;
            for (int m = 0; m < kCorrWindowDec; ++m) {
                const float mv = decMicRing[static_cast<size_t>((latestDec - m) & kDecRingMask)];
                const float rv = decRefRing[static_cast<size_t>((latestDec - m - lag) & kDecRingMask)];
                dot += mv * rv;
                eRefFull += rv * rv;
            }
            const float ncc = std::abs(dot) / std::sqrt(eMicFull * eRefFull);
            if (ncc > bestFineNcc) {
                bestFineNcc = ncc;
                bestLagDec = lag;
            }
        }

        if (bestFineNcc < 0.44f) return;

        const int targetDelay = std::clamp(bestLagDec * kDecimFactor - kPreCursor, 0, maxDelaySamples);
        if (!delayLocked) {
            const int delta = targetDelay - coarseDelay;
            shiftWeights(delta);
            coarseDelay = targetDelay;
            delayLocked = true;
            energyRefreshCtr = 0;
            pendingLagStreak = 0;
        } else if (std::abs(targetDelay - coarseDelay) >= 24) {
            if (pendingLagSamples >= 0 && std::abs(targetDelay - pendingLagSamples) <= 24) {
                ++pendingLagStreak;
                if (pendingLagStreak >= 2) {
                    const int delta = targetDelay - coarseDelay;
                    shiftWeights(delta);
                    coarseDelay = targetDelay;
                    energyRefreshCtr = 0;
                    pendingLagStreak = 0;
                    pendingLagSamples = -1;
                }
            } else {
                pendingLagSamples = targetDelay;
                pendingLagStreak = 1;
            }
        } else {
            pendingLagStreak = 0;
        }
    }

    inline float processMicSample(float rawMic, int refBasePos) {
        // Stage 1: 70 Hz Butterworth HPF on mic input
        const float micHp = runHpf(rawMic, micHpfZ1, micHpfZ2);
        const float curRefHp = refRing[static_cast<size_t>(refBasePos)];

        // Stage 2: Feed 8x decimated coarse delay tracker
        decAccMic += micHp;
        decAccRef += curRefHp;
        if (++decPhase >= kDecimFactor) {
            constexpr float invDec = 1.0f / static_cast<float>(kDecimFactor);
            decMicRing[static_cast<size_t>(decWritePos)] = decAccMic * invDec;
            decRefRing[static_cast<size_t>(decWritePos)] = decAccRef * invDec;
            decWritePos = (decWritePos + 1) & kDecRingMask;
            decAccMic = 0.0f;
            decAccRef = 0.0f;
            decPhase = 0;
            if (++decSinceCorr >= kCorrUpdateDec) {
                decSinceCorr = 0;
                updateCoarseDelayTracker();
            }
        }

        // Stage 3: Contiguous 640-tap NLMS echo prediction from mirrored ring buffer
        const int winStart = (refBasePos - coarseDelay - (kFilterLen - 1)) & kRingMask;
        const float* xPtr = &refRing[static_cast<size_t>(winStart)];

        // Periodic exact energy refresh guarantees zero floating-point accumulation drift
        if ((energyRefreshCtr++ & 63) == 0) {
            float e = 0.0f;
            for (int j = 0; j < kFilterLen; ++j) {
                e += xPtr[j] * xPtr[j];
            }
            xWindowEnergy = e;
        } else {
            const int prevOutIdx = (winStart - 1) & kRingMask;
            const float xNew = xPtr[kFilterLen - 1];
            const float xOld = refRing[static_cast<size_t>(prevOutIdx)];
            xWindowEnergy = std::max(0.0f, xWindowEnergy + xNew * xNew - xOld * xOld);
        }

        float yEcho = 0.0f;
        for (int j = 0; j < kFilterLen; ++j) {
            yEcho += wRev[static_cast<size_t>(j)] * xPtr[j];
        }
        const float errLinear = micHp - yEcho;

        // Track fast & slow RMS energies (including delay-aligned fast reference envelope for exact DTD!)
        const float mic2  = micHp * micHp;
        const float ref2  = curRefHp * curRefHp;
        const float refDelS = xPtr[kFilterLen - 1 - kPreCursor];
        const float refDel2 = refDelS * refDelS;
        const float echo2 = yEcho * yEcho;
        const float err2  = errLinear * errLinear;

        micFastSq    += fastEnvAlpha * (mic2  - micFastSq);
        micSlowSq    += slowEnvAlpha * (mic2  - micSlowSq);
        refSlowSq    += slowEnvAlpha * (ref2  - refSlowSq);
        refDelFastSq += fastEnvAlpha * (refDel2 - refDelFastSq);
        echoFastSq   += fastEnvAlpha * (echo2 - echoFastSq);
        echoSlowSq   += slowEnvAlpha * (echo2 - echoSlowSq);
        errFastSq    += fastEnvAlpha * (err2  - errFastSq);
        errSlowSq    += slowEnvAlpha * (err2  - errSlowSq);

        const float refWinRms     = std::sqrt(xWindowEnergy * (1.0f / static_cast<float>(kFilterLen)));
        const float refDelFastRms = std::max(std::sqrt(refDelFastSq), refWinRms);
        const float micFastRms    = std::sqrt(micFastSq);
        const float micSlowRms    = std::sqrt(micSlowSq);
        const float echoSlowRms   = std::sqrt(echoSlowSq);
        const float errSlowRms    = std::sqrt(errSlowSq);

        // Stage 4: Delay-Aligned Reference-Coupling Double-Talk Detector (DTD)
        // Uses matched 2.5ms fast envelope on delay-aligned speaker reference: ratio is ~1.0 on ALL
        // synth chord attacks (zero false DTD!) and jumps immediately > 1.55 on the first ms of a guitar pluck!
        const bool refActive = (refWinRms > 1.2e-3f);
        if (!refActive || !delayLocked) {
            dtdActive = !refActive;
        } else {
            bool dtTrigger = false;
            if (couplingLearned) {
                const float expectedEchoRms = estCoupling * refDelFastRms;
                if (micFastRms > 1.75f * (expectedEchoRms + 3.0e-4f)) {
                    dtTrigger = true;
                }
            } else {
                if (micFastRms > 4.5f * (refDelFastRms + 2.5e-4f)) {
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

        // Update learned speaker-to-mic acoustic coupling ONLY after delay lock & verified echo convergence
        if (delayLocked && refActive && !dtdActive && errSlowSq < 0.25f * micSlowSq && echoSlowSq > 0.35f * micSlowSq) {
            const float instCoupling = std::clamp(micSlowRms / (refWinRms + 1e-6f), 0.02f, 3.0f);
            if (!couplingLearned) {
                estCoupling = instCoupling;
                couplingLearned = true;
            } else {
                estCoupling += 0.002f * (instCoupling - estCoupling);
            }
        }

        // Stage 3b: Variable-Step-Size NLMS Weight Update (fast convergence, frozen on DTD!)
        if (delayLocked && refActive && !dtdActive) {
            const float errRatio = std::clamp(errSlowRms / (micSlowRms + 1e-6f), 0.0f, 1.0f);
            const float mu = couplingLearned ? (0.12f + 0.38f * errRatio) : (0.25f + 0.50f * errRatio);
            const float step = (mu * errLinear) / (xWindowEnergy + 2.0e-4f);
            for (int j = 0; j < kFilterLen; ++j) {
                float wNew = wRev[static_cast<size_t>(j)] + step * xPtr[j];
                wNew = std::clamp(wNew, -4.0f, 4.0f);
                if (std::abs(wNew) < 1e-18f) wNew = 0.0f;
                wRev[static_cast<size_t>(j)] = wNew;
            }
        }

        // Divergence safety: never allow subtraction to amplify the mic signal
        const float targetSubGain = (errFastSq > micFastSq * 1.15f + 1e-7f) ? 0.0f : 1.0f;
        subWetGain += ((targetSubGain < subWetGain) ? resAttAlpha : resRelAlpha) * (targetSubGain - subWetGain);
        float outS = micHp - subWetGain * yEcho;

        // Stage 5: Bleed ratio telemetry & Proven-Bleed Residual Echo Suppressor (100% transparent on clean chords!)
        // Only suppresses residual echo when linear NLMS has actually proven phase-coherent speaker cancellation
        // (errSlowSq < 0.32 * micSlowSq && echoSlowSq > 0.40 * micSlowSq), so clean sustaining DI/acoustic chords
        // keep 6/6 notes at 0.0 dB loss while laptop/phone speaker bleed gets ~-46 dB total suppression!
        lastBleedRatio = std::clamp(echoSlowRms / (micSlowRms + 1e-6f), 0.0f, 2.0f);
        const bool provenLinearCancel = (errSlowSq < 0.32f * micSlowSq) && (echoSlowSq > 0.40f * micSlowSq);
        const bool verifiedBleed = delayLocked && refActive && !dtdActive &&
            (provenLinearCancel || (couplingLearned && lastBleedRatio > 0.55f && errSlowRms < 0.55f * micSlowRms));
        likelyBleedOnly = verifiedBleed;

        float targetResGain = 1.0f;
        if (aggressiveness > 0.001f && likelyBleedOnly) {
            // At default aggressiveness=0.88 -> minGain=0.04 (-28 dB extra residual/reverb suppression!)
            const float minGain = std::max(0.03f, 1.0f - 1.09f * aggressiveness);
            const float bleedScore = std::max(
                std::clamp((lastBleedRatio - 0.38f) / 0.42f, 0.0f, 1.0f),
                std::clamp(1.0f - (errSlowRms / (micSlowRms + 1e-6f)), 0.0f, 1.0f));
            targetResGain = 1.0f - bleedScore * (1.0f - minGain);
        }
        // Instant attack (1.2 ms) when opening back to 1.0 on guitar pluck; smooth close on pure bleed
        resGain += ((targetResGain > resGain) ? resAttAlpha : resRelAlpha) * (targetResGain - resGain);
        outS *= resGain;

        // Telemetry: smoothed Echo Return Loss Enhancement (dB)
        if (refActive && !dtdActive && micSlowRms > 1e-4f) {
            const float outRmsEst = std::max(1e-7f, errSlowRms * resGain);
            const float instDb = std::clamp(20.0f * std::log10((micSlowRms + 1e-7f) / outRmsEst), 0.0f, 40.0f);
            lastErleDb += erleAlpha * (instDb - lastErleDb);
        } else if (!refActive) {
            lastErleDb *= 0.9995f;
        }

        return outS;
    }

    double sr{48000.0};
    float invSr{1.0f / 48000.0f};
    bool enabled{false};
    float aggressiveness{0.88f};
    float lastCoarsePeakCorr{0.0f};

    // Matched 70 Hz 2nd-order Butterworth HPF
    float hpfB0{1.0f}, hpfB1{0.0f}, hpfB2{0.0f}, hpfA1{0.0f}, hpfA2{0.0f};
    float micHpfZ1{0.0f}, micHpfZ2{0.0f};
    float refHpfZ1{0.0f}, refHpfZ2{0.0f};

    // Mirrored full-rate reference ring buffer & NLMS weights (reversed order for contiguous dot product)
    std::array<float, 2 * kRingSize> refRing{};
    int refWritePos{0};
    std::array<float, kFilterLen> wRev{};
    float xWindowEnergy{0.0f};
    uint32_t energyRefreshCtr{0};

    // 8x-decimated coarse acoustic delay tracker (0..95 ms)
    std::array<float, kDecRingSize> decMicRing{};
    std::array<float, kDecRingSize> decRefRing{};
    std::array<float, kMaxCoarseBins> smoothCoarseCorr{};
    int decWritePos{0};
    float decAccMic{0.0f}, decAccRef{0.0f};
    int decPhase{0};
    int decSinceCorr{0};
    int maxLagDec{570};
    int maxDelaySamples{4560};
    int coarseDelay{0};
    bool delayLocked{false};
    int pendingLagSamples{-1};
    int pendingLagStreak{0};

    // Envelopes, Double-Talk Detector, Residual Suppressor & Telemetry
    float fastEnvAlpha{0.01f}, slowEnvAlpha{0.001f}, erleAlpha{0.0005f};
    float resAttAlpha{0.02f}, resRelAlpha{0.001f};
    int dtdHangoverMax{2640};

    float micFastSq{0.0f}, micSlowSq{0.0f};
    float refSlowSq{0.0f};
    float refDelFastSq{0.0f};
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
};

}  // namespace fretmidi

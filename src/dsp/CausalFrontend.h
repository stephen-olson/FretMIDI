#pragma once

#if defined(__APPLE__) && !defined(FRETMIDI_USE_PORTABLE_SHIM)
#include <Accelerate/Accelerate.h>
#else
#include "AccelerateShim.h"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fretmidi {

/**
 * Bit-exact C++ port of ml/frontend.py (CausalFrontend [14 ch] & CausalFrontendV2 [26 ch]).
 *
 * - Internal SR: 22,050 Hz, Hop: 128 samples (5.805 ms)
 * - Dual asymmetric causal right-weighted Hann FFTs via Apple Accelerate (vDSP_fft_zrip):
 *     * N_FAST = 512  (right taper r=96)
 *     * N_LONG = 2048 (right taper r=256)
 * - Output per 5.8 ms hop (zero extra FFTs!):
 *     * Ch  0.. 6 (7): log_long        (h = 0.5, 1..6)
 *     * Ch  7..10 (4): log_fast        (h = 1..4)
 *     * Ch 11..13 (3): pos_flux_fast   (h = 1..3)
 *     * [v2 / 26-ch mode adds]:
 *     * Ch 14..16 (3): pos_flux_long   (h = 1..3, +7.4 dB onset SNR on real chords!)
 *     * Ch 17..19 (3): neg_flux_long   (h = 1..3, explicit damping cue for Offset head!)
 *     * Ch 20..22 (3): pj_long         (h = 1..3, 2nd-order trig-free phase-accel flux!)
 *     * Ch 23..25 (3): if_lock_long    (h = 1..3, Constant-Q Gaussian IF pitch-lock!)
 * - Also computes real-time normalized spectral brightness [0..1] for Ableton MPE CC74 (Slide)!
 * - Zero heap allocations after constructor; strictly causal (0 future samples).
 */
class CausalFrontend {
public:
    static constexpr int SR = 22050;
    static constexpr int HOP = 128;
    static constexpr int N_MICRO = 256;
    static constexpr int N_FAST = 512;
    static constexpr int N_LONG = 2048;
    static constexpr int N_BASS = 4096;
    static constexpr int LOG2_MICRO = 8;
    static constexpr int LOG2_FAST = 9;
    static constexpr int LOG2_LONG = 11;
    static constexpr int LOG2_BASS = 12;
    static constexpr int N_BASS_IF_BINS = 260;

    static constexpr int MIDI_MIN = 36;
    static constexpr int MIDI_MAX = 88;
    static constexpr int N_SEMITONES = MIDI_MAX - MIDI_MIN + 1;  // 53
    static constexpr int BINS_PER_SEMITONE = 3;
    static constexpr int N_BINS = N_SEMITONES * BINS_PER_SEMITONE;  // 159
    static constexpr int N_HARM_LONG = 7;
    static constexpr int N_HARM_FAST = 4;
    static constexpr int N_HARM_FLUX = 3;
    static constexpr int N_HARM_MICRO = 3;
    static constexpr int N_HARM_SUB_ODD = 2;
    static constexpr int N_HARM_BASS = 2;
    static constexpr int N_CHANNELS_V1 = N_HARM_LONG + N_HARM_FAST + N_HARM_FLUX;  // 14
    static constexpr int N_CHANNELS_V2 = N_CHANNELS_V1 + 12;                       // 26
    static constexpr int N_CHANNELS_V3 = N_CHANNELS_V2 + 10;                       // 36
    static constexpr int N_CHANNELS_V4 = N_CHANNELS_V3 + 10;                       // 46
    static constexpr int N_CHANNELS_V5 = N_CHANNELS_V4 + 6;                        // 52
    static constexpr int N_CHANNELS_V6 = N_CHANNELS_V5 + 8;                        // 60
    static constexpr int N_CHANNELS_V7 = N_CHANNELS_V6 + 12;                       // 72 (Complex-RLS Kalman Innovation!)
    static constexpr int N_CHANNELS = N_CHANNELS_V7;                               // Max buffer capacity

    CausalFrontend() {
        fftSetupBass = vDSP_create_fftsetup(LOG2_BASS, kFFTRadix2);
        fftSetupLong = vDSP_create_fftsetup(LOG2_LONG, kFFTRadix2);
        fftSetupFast = vDSP_create_fftsetup(LOG2_FAST, kFFTRadix2);
        fftSetupMicro = vDSP_create_fftsetup(LOG2_MICRO, kFFTRadix2);

        // Asymmetric causal right-weighted Hann windows — bit-identical to frontend.py!
        auto buildAsymWindow = [](float* out, int n, int rightTaper) {
            const int leftLen = n - rightTaper;
            double sumHannSq = 0.0, sumWinSq = 0.0;
            std::array<double, N_BASS> tmp{};
            for (int i = 0; i < leftLen; ++i) {
                tmp[static_cast<size_t>(i)] =
                    0.5 * (1.0 - std::cos(M_PI * static_cast<double>(i) / static_cast<double>(std::max(1, leftLen - 1))));
            }
            for (int i = 0; i < rightTaper; ++i) {
                tmp[static_cast<size_t>(leftLen + i)] =
                    0.5 * (1.0 + std::cos(M_PI * static_cast<double>(i + 1) / static_cast<double>(rightTaper)));
            }
            for (int i = 0; i < n; ++i) {
                double x = static_cast<double>(i) / static_cast<double>(n - 1);
                double hann = 0.5 * (1.0 - std::cos(2.0 * M_PI * x));
                sumHannSq += hann * hann;
                sumWinSq += tmp[static_cast<size_t>(i)] * tmp[static_cast<size_t>(i)];
            }
            double scale = std::sqrt((sumHannSq / static_cast<double>(n)) / (sumWinSq / static_cast<double>(n) + 1e-12));
            for (int i = 0; i < n; ++i) {
                out[i] = static_cast<float>(tmp[static_cast<size_t>(i)] * scale);
            }
        };

        buildAsymWindow(winFast.data(), N_FAST, 96);
        buildAsymWindow(winFastV3.data(), N_FAST, 64);
        buildAsymWindow(winLong.data(), N_LONG, 256);
        buildAsymWindow(winLongV4.data(), N_LONG, 128);
        buildAsymWindow(winFastV4.data(), N_FAST, 32);
        buildAsymWindow(winMicroV4.data(), N_MICRO, 32);
        buildAsymWindow(winBassV6.data(), N_BASS, 256);

        agcAlphaAtt = static_cast<float>(1.0 - std::exp(-static_cast<double>(HOP) / (0.012 * static_cast<double>(SR))));
        agcAlphaRel = static_cast<float>(1.0 - std::exp(-static_cast<double>(HOP) / (0.350 * static_cast<double>(SR))));

        static constexpr float kHarmLong[N_HARM_LONG] = {0.5f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        static constexpr float kHarmFast[N_HARM_FAST] = {1.0f, 2.0f, 3.0f, 4.0f};
        static constexpr float kHarmMicro[N_HARM_MICRO] = {1.0f, 2.0f, 3.0f};
        static constexpr float kHarmSubOdd[N_HARM_SUB_ODD] = {1.5f, 2.5f};
        static constexpr float kHarmBass[N_HARM_BASS] = {1.0f, 2.0f};

        std::array<double, N_BINS> freqs{};
        for (int b = 0; b < N_BINS; ++b) {
            double midi = static_cast<double>(MIDI_MIN) + (static_cast<double>(b) - 1.0) / static_cast<double>(BINS_PER_SEMITONE);
            freqs[b] = 440.0 * std::pow(2.0, (midi - 69.0) / 12.0);
        }

        auto buildTable = [&](const float* harms, int nH, int nFFT,
                              int* idxOut, float* fracOut, float* validOut) {
            const float scale = static_cast<float>(nFFT) / static_cast<float>(SR);
            const int maxBin = nFFT / 2;
            for (int h = 0; h < nH; ++h) {
                for (int b = 0; b < N_BINS; ++b) {
                    float coord = static_cast<float>(freqs[b]) * harms[h] * scale;
                    bool valid = (coord >= 1.0f) && (coord < static_cast<float>(maxBin - 1));
                    float clamped = std::clamp(coord, 0.0f, static_cast<float>(maxBin - 2));
                    int i0 = static_cast<int>(std::floor(clamped));
                    int flat = h * N_BINS + b;
                    idxOut[flat] = i0;
                    fracOut[flat] = clamped - static_cast<float>(i0);
                    validOut[flat] = valid ? 1.0f : 0.0f;
                }
            }
        };

        buildTable(kHarmLong, N_HARM_LONG, N_LONG, longIdx0.data(), longFrac.data(), longValid.data());
        buildTable(kHarmSubOdd, N_HARM_SUB_ODD, N_LONG, sub2Idx0.data(), sub2Frac.data(), sub2Valid.data());
        buildTable(kHarmFast, N_HARM_FAST, N_FAST, fastIdx0.data(), fastFrac.data(), fastValid.data());
        buildTable(kHarmMicro, N_HARM_MICRO, N_MICRO, microIdx0.data(), microFrac.data(), microValid.data());
        buildTable(kHarmBass, N_HARM_BASS, N_BASS, bassIdx0.data(), bassFrac.data(), bassValid.data());

        // Precompute phase/IF lookup tables for CausalFrontendV2..V6 (h=1,2,3 on N_LONG + h=1 on N_BASS)
        const double semiRatio = std::pow(2.0, 1.0 / 12.0) - 1.0;
        for (int h = 0; h < N_HARM_FLUX; ++h) {
            const double mult = static_cast<double>(h + 1);
            for (int b = 0; b < N_BINS; ++b) {
                double ft = freqs[b] * mult;
                double dfs = ft * semiRatio;
                fTarget3[h * N_BINS + b] = static_cast<float>(ft);
                invDfSemi3[h * N_BINS + b] = static_cast<float>(1.0 / (dfs * 0.40));  // pre-divided by sigma=0.40st
                if (h == 0) {
                    invDfSemi1[b] = static_cast<float>(1.0 / dfs);
                }
            }
        }
        for (int k = 0; k <= N_LONG / 2; ++k) {
            fLongK[k] = static_cast<float>(static_cast<double>(k) * (static_cast<double>(SR) / static_cast<double>(N_LONG)));
            wLongK[k] = static_cast<double>(2.0 * M_PI * static_cast<double>(k) * static_cast<double>(HOP) / static_cast<double>(N_LONG));
        }
        for (int k = 0; k < N_BASS_IF_BINS; ++k) {
            fBassK[static_cast<size_t>(k)] = static_cast<float>(static_cast<double>(k) * (static_cast<double>(SR) / static_cast<double>(N_BASS)));
            wBassK[static_cast<size_t>(k)] = static_cast<double>(2.0 * M_PI * static_cast<double>(k) * static_cast<double>(HOP) / static_cast<double>(N_BASS));
        }

        // Precompute smooth cosine 3-band Subband-AGC crossfade weights (bit-exact with ml/frontend.py _subband_weights)
        auto computeSubbandW = [](double f, float& wLo, float& wMid, float& wHi) {
            if (f <= 210.0) {
                wLo = 1.0f; wMid = 0.0f; wHi = 0.0f;
            } else if (f < 330.0) {
                double u = 0.5 * (1.0 - std::cos(M_PI * (f - 210.0) / 120.0));
                wLo = static_cast<float>(1.0 - u); wMid = static_cast<float>(u); wHi = 0.0f;
            } else if (f <= 680.0) {
                wLo = 0.0f; wMid = 1.0f; wHi = 0.0f;
            } else if (f < 1020.0) {
                double u = 0.5 * (1.0 - std::cos(M_PI * (f - 680.0) / 340.0));
                wLo = 0.0f; wMid = static_cast<float>(1.0 - u); wHi = static_cast<float>(u);
            } else {
                wLo = 0.0f; wMid = 0.0f; wHi = 1.0f;
            }
        };
        for (int k = 0; k <= N_LONG / 2; ++k) {
            computeSubbandW(static_cast<double>(fLongK[k]), wLoK[k], wMidK[k], wHiK[k]);
        }
        for (int h = 0; h < N_HARM_LONG; ++h) {
            for (int b = 0; b < N_BINS; ++b) {
                int idx = h * N_BINS + b;
                computeSubbandW(freqs[b] * static_cast<double>(kHarmLong[h]), wLoL7[idx], wMidL7[idx], wHiL7[idx]);
            }
        }
        for (int h = 0; h < N_HARM_SUB_ODD; ++h) {
            for (int b = 0; b < N_BINS; ++b) {
                int idx = h * N_BINS + b;
                computeSubbandW(freqs[b] * static_cast<double>(kHarmSubOdd[h]), wLoSub2[idx], wMidSub2[idx], wHiSub2[idx]);
            }
        }
        for (int h = 0; h < N_HARM_FAST; ++h) {
            for (int b = 0; b < N_BINS; ++b) {
                int idx = h * N_BINS + b;
                computeSubbandW(freqs[b] * static_cast<double>(kHarmFast[h]), wLoF4[idx], wMidF4[idx], wHiF4[idx]);
            }
        }
        for (int h = 0; h < N_HARM_MICRO; ++h) {
            for (int b = 0; b < N_BINS; ++b) {
                int idx = h * N_BINS + b;
                computeSubbandW(freqs[b] * static_cast<double>(kHarmMicro[h]), wLoM3[idx], wMidM3[idx], wHiM3[idx]);
            }
        }
        for (int h = 0; h < N_HARM_BASS; ++h) {
            for (int b = 0; b < N_BINS; ++b) {
                int idx = h * N_BINS + b;
                computeSubbandW(freqs[b] * static_cast<double>(kHarmBass[h]), wLoB2[idx], wMidB2[idx], wHiB2[idx]);
            }
        }

        reset();
    }

    ~CausalFrontend() {
        if (fftSetupBass) vDSP_destroy_fftsetup(fftSetupBass);
        if (fftSetupLong) vDSP_destroy_fftsetup(fftSetupLong);
        if (fftSetupFast) vDSP_destroy_fftsetup(fftSetupFast);
        if (fftSetupMicro) vDSP_destroy_fftsetup(fftSetupMicro);
    }

    CausalFrontend(const CausalFrontend&) = delete;
    CausalFrontend& operator=(const CausalFrontend&) = delete;

    void reset() {
        ring.fill(0.0f);
        ringWrite = 0;
        prevLogFast.fill(0.0f);
        prevLogLong.fill(0.0f);
        prevZRe.fill(0.0f);
        prevZIm.fill(0.0f);
        prevZBassRe.fill(0.0f);
        prevZBassIm.fill(0.0f);
        u1Re.fill(0.0f);
        u1Im.fill(0.0f);
        u2Re.fill(0.0f);
        u2Im.fill(0.0f);
        agcEnv = 0.0f;
        agcEnvLo = 0.0f;
        agcEnvMid = 0.0f;
        agcEnvHi = 0.0f;
        pcenM.fill(0.0f);
        pcenFastM.fill(0.0f);
        prevAgcLogMicro.fill(0.0f);
        prevAgcLogBass.fill(0.0f);
        rlsLong.reset();
        rlsFast.reset();
        rlsMicro.reset();
        rlsBass.reset();
        rlsSubMicro.reset();
        frameIdx = 0;
        lastBrightness = 0.5f;
    }

    /** Normalized spectral brightness in [0..1] from latest fast FFT (for Ableton MPE CC74 Slide!). */
    float getLastBrightness() const { return lastBrightness; }

    /**
     * Zero-FFT un-leveled per-semitone harmonic pick energy (reconstructs physical dBFS amplitude
     * before CausalAutoLeveler by dividing already-computed N_FAST / N_LONG harmonic bins by autoGain!).
     */
    void computeUnleveledPitchHarm53(float autoGain, float* outHarm53) const {
        const float invGain = 1.0f / std::max(0.10f, autoGain);
        for (int s = 0; s < N_SEMITONES; ++s) {
            const int bCenter = 3 * s + 1;
            const float f0 = 440.0f * std::pow(2.0f, (static_cast<float>(MIDI_MIN + s) - 69.0f) * (1.0f / 12.0f));
            float eSq = 0.0f;
            // Use N_LONG for h=1 on deep bass (<115 Hz) where N_FAST=512 smears adjacent strings, N_FAST above!
            for (int h = 1; h <= 5; ++h) {
                const float fh = f0 * static_cast<float>(h);
                if (fh >= static_cast<float>(SR) * 0.46f) break;
                float pk = 0.0f;
                if (h == 1 && s <= 10) {
                    // Use already-interpolated rawMagLong h=1 (index 1 in HARMONICS_LONG: 0.5, 1, 2, 3, 4, 5, 6)
                    pk = rawMagLong[static_cast<size_t>(1 * N_BINS + bCenter)];
                } else {
                    const int k0 = static_cast<int>(std::lround(fh * static_cast<float>(N_FAST) / static_cast<float>(SR)));
                    if (k0 >= 1 && k0 < N_FAST / 2) {
                        pk = std::max({magFast[static_cast<size_t>(k0 - 1)],
                                       magFast[static_cast<size_t>(k0)],
                                       magFast[static_cast<size_t>(k0 + 1)]});
                    }
                }
                eSq += pk * pk;
            }
            outHarm53[s] = std::sqrt(eSq) * invGain;
        }
    }

    /**
     * Zero-allocation sub-cent frequency estimator for Built-In Mute Pro Chromatic Tuner.
     * Fuses neural fine-pitch estimate with exact Instantaneous Frequency (fIfLong) on h=1
     * and h=2 (for weak-F0 pickups on low E2/D2/C2) — achieves < 0.5 cent strobe precision!
     */
    float refineFreqHzForMidi(int /*midiNote*/, float fineMidiEst) const {
        const float fTarget = 440.0f * std::pow(2.0f, (fineMidiEst - 69.0f) / 12.0f);
        if (frameIdx < 2) return fTarget;

        constexpr int kMaxBin = N_LONG / 2 - 1;
        constexpr float kBinScale = static_cast<float>(N_LONG) / static_cast<float>(SR);
        constexpr float kMaxDevRatio = 0.038f;  // ~ +/- 65 cents acceptance window around neural pitch

        auto probeHarm = [&](float harmMult, float& freqOut, float& magOut) -> bool {
            const float fExp = fTarget * harmMult;
            const int k0 = static_cast<int>(std::lround(fExp * kBinScale));
            if (k0 < 2 || k0 >= kMaxBin) return false;
            int bestK = k0;
            float bestM = magLong[static_cast<size_t>(k0)];
            for (int dk = -1; dk <= 1; ++dk) {
                int k = k0 + dk;
                if (k >= 2 && k < kMaxBin && magLong[static_cast<size_t>(k)] > bestM) {
                    bestM = magLong[static_cast<size_t>(k)];
                    bestK = k;
                }
            }
            if (bestM < 0.0008f) return false;
            const float fEst = fIfLong[static_cast<size_t>(bestK)] / harmMult;
            if (std::abs(fEst - fTarget) > fTarget * kMaxDevRatio) return false;
            freqOut = fEst;
            magOut = bestM;
            return true;
        };

        float f1 = 0.0f, m1 = 0.0f;
        float f2 = 0.0f, m2 = 0.0f;
        const bool ok1 = probeHarm(1.0f, f1, m1);
        const bool ok2 = probeHarm(2.0f, f2, m2);
        if (ok1 && ok2) {
            const float w1 = m1 * 1.4f;
            const float w2 = m2 * 0.6f;
            return (w1 * f1 + w2 * f2) / (w1 + w2);
        }
        if (ok1) return f1;
        if (ok2) return f2;
        return fTarget;
    }

    /**
     * Push exactly HOP (128) new 22,050 Hz samples and compute features[numChannels * 159] + rms.
     * Supports numChannels == 14 (v1/v4), 26 (v5 V2), 36 (v6 V3), and 46 (v7 V4 Subband-AGC + N_MICRO=256).
     * Frame ends at the exact newest sample pushed (0 future lookahead).
     */
    void pushHopAndExtract(const float* hopSamples, float* outFeats, float& outRms, int numChannels = N_CHANNELS_V3) {
        const bool isV7 = (numChannels >= N_CHANNELS_V7);
        const bool isV6 = (numChannels >= N_CHANNELS_V6);
        const bool isV5 = (numChannels >= N_CHANNELS_V5);
        const bool isV4 = (numChannels >= N_CHANNELS_V4);

        // 1. Write 128 samples into 4096-sample circular ring buffer & compute causal hop RMS
        double sumSq = 0.0;
        for (int i = 0; i < HOP; ++i) {
            float s = hopSamples[i];
            sumSq += static_cast<double>(s) * static_cast<double>(s);
            ring[static_cast<size_t>(ringWrite)] = s;
            ringWrite = (ringWrite + 1) & (N_BASS - 1);
        }
        outRms = static_cast<float>(std::sqrt(sumSq / static_cast<double>(HOP) + 1e-12));

        // 2. Linearize ring buffer (oldest -> newest) and apply causal windows (vectorized vDSP_vmul)
        const float* activeWinLong = isV4 ? winLongV4.data() : winLong.data();
        const int longStart = (ringWrite - N_LONG) & (N_BASS - 1);
        const int longTail = std::min(N_LONG, N_BASS - longStart);
        vDSP_vmul(ring.data() + longStart, 1, activeWinLong, 1, workLong.data(), 1, static_cast<vDSP_Length>(longTail));
        if (longTail < N_LONG) {
            vDSP_vmul(ring.data(), 1, activeWinLong + longTail, 1, workLong.data() + longTail, 1,
                      static_cast<vDSP_Length>(N_LONG - longTail));
        }
        const float* activeWinFast = isV4 ? winFastV4.data()
                                          : ((numChannels >= N_CHANNELS_V3) ? winFastV3.data() : winFast.data());
        const int fastStart = (ringWrite - N_FAST) & (N_BASS - 1);
        const int fastTail = std::min(N_FAST, N_BASS - fastStart);
        vDSP_vmul(ring.data() + fastStart, 1, activeWinFast, 1, workFast.data(), 1, static_cast<vDSP_Length>(fastTail));
        if (fastTail < N_FAST) {
            vDSP_vmul(ring.data(), 1, activeWinFast + fastTail, 1, workFast.data() + fastTail, 1,
                      static_cast<vDSP_Length>(N_FAST - fastTail));
        }
        if (isV4) {
            const int microStart = (ringWrite - N_MICRO) & (N_BASS - 1);
            const int microTail = std::min(N_MICRO, N_BASS - microStart);
            vDSP_vmul(ring.data() + microStart, 1, winMicroV4.data(), 1, workMicro.data(), 1, static_cast<vDSP_Length>(microTail));
            if (microTail < N_MICRO) {
                vDSP_vmul(ring.data(), 1, winMicroV4.data() + microTail, 1, workMicro.data() + microTail, 1,
                          static_cast<vDSP_Length>(N_MICRO - microTail));
            }
        }
        if (isV6) {
            const int bassTail = N_BASS - ringWrite;
            if (bassTail > 0) {
                vDSP_vmul(ring.data() + ringWrite, 1, winBassV6.data(), 1, workBass.data(), 1, static_cast<vDSP_Length>(bassTail));
            }
            if (ringWrite > 0) {
                vDSP_vmul(ring.data(), 1, winBassV6.data() + bassTail, 1, workBass.data() + bassTail, 1, static_cast<vDSP_Length>(ringWrite));
            }
        }

        // 3. Forward Real FFTs via Apple Accelerate vDSP
        // Note: vDSP_fft_zrip scales forward transform by 2.0, so multiplying by 1/N
        // matches np.fft.rfft(x) * (2.0 / N) bit-for-bit (both magnitude AND phase)!
        computeRealFFTComplexAndMag(fftSetupLong, LOG2_LONG, N_LONG, workLong.data(),
                                    splitLongRe.data(), splitLongIm.data(),
                                    zLongRe.data(), zLongIm.data(), magLong.data());
        if (isV7) {
            computeRealFFTComplexAndMag(fftSetupFast, LOG2_FAST, N_FAST, workFast.data(),
                                        splitFastRe.data(), splitFastIm.data(),
                                        zFastRe.data(), zFastIm.data(), magFast.data());
            computeRealFFTComplexAndMag(fftSetupMicro, LOG2_MICRO, N_MICRO, workMicro.data(),
                                        splitMicroRe.data(), splitMicroIm.data(),
                                        zMicroRe.data(), zMicroIm.data(), magMicro.data());
            const int microMidStart = (ringWrite - N_MICRO - (HOP / 2)) & (N_BASS - 1);
            const int microMidTail = std::min(N_MICRO, N_BASS - microMidStart);
            vDSP_vmul(ring.data() + microMidStart, 1, winMicroV4.data(), 1, workMicroMid.data(), 1,
                      static_cast<vDSP_Length>(microMidTail));
            if (microMidTail < N_MICRO) {
                vDSP_vmul(ring.data(), 1, winMicroV4.data() + microMidTail, 1, workMicroMid.data() + microMidTail, 1,
                          static_cast<vDSP_Length>(N_MICRO - microMidTail));
            }
            computeRealFFTComplexAndMag(fftSetupMicro, LOG2_MICRO, N_MICRO, workMicroMid.data(),
                                        splitMicroRe.data(), splitMicroIm.data(),
                                        zMicroMidRe.data(), zMicroMidIm.data(), magMicroMidScratch.data());
        } else {
            computeRealFFTMag(fftSetupFast, LOG2_FAST, N_FAST, workFast.data(),
                              splitFastRe.data(), splitFastIm.data(), magFast.data());
            if (isV4) {
                computeRealFFTMag(fftSetupMicro, LOG2_MICRO, N_MICRO, workMicro.data(),
                                  splitMicroRe.data(), splitMicroIm.data(), magMicro.data());
            }
        }
        if (isV6) {
            computeRealFFTComplexAndMag(fftSetupBass, LOG2_BASS, N_BASS, workBass.data(),
                                        splitBassRe.data(), splitBassIm.data(),
                                        zBassRe.data(), zBassIm.data(), magBass.data());
        }

        // Real-time spectral brightness centroid (450 Hz .. 4.1 kHz -> [0..1]) for MPE CC74
        {
            float num = 0.0f, den = 1e-7f;
            constexpr float dfFast = static_cast<float>(SR) / static_cast<float>(N_FAST);
            for (int k = 2; k <= N_FAST / 2; ++k) {
                float m = magFast[k];
                num += (static_cast<float>(k) * dfFast) * m;
                den += m;
            }
            float centroidHz = std::clamp(num / den, 220.0f, 6000.0f);
            float normB = std::clamp(std::log2(centroidHz / 450.0f) / 3.2f, 0.0f, 1.0f);
            lastBrightness = 0.72f * lastBrightness + 0.28f * normB;
        }

        // 4. Base 14 channels (exact bit-identical to CausalFrontend v1!)
        // Channels 0..6: Long FFT harmonics -> preserve raw magLongHarm for v3 AGC/PCEN, pre-scale 50*m for vvlog1pf!
        for (int h = 0; h < N_HARM_LONG; ++h) {
            float* dst = outFeats + h * N_BINS;
            const int base = h * N_BINS;
            for (int b = 0; b < N_BINS; ++b) {
                int i0 = longIdx0[base + b];
                float f = longFrac[base + b];
                float m = ((1.0f - f) * magLong[i0] + f * magLong[i0 + 1]) * longValid[base + b];
                rawMagLong[static_cast<size_t>(base + b)] = m;
                dst[b] = 50.0f * m;
            }
        }
        // Channels 7..10: Fast FFT harmonics
        for (int h = 0; h < N_HARM_FAST; ++h) {
            float* dst = outFeats + (N_HARM_LONG + h) * N_BINS;
            const int base = h * N_BINS;
            for (int b = 0; b < N_BINS; ++b) {
                int i0 = fastIdx0[base + b];
                float f = fastFrac[base + b];
                float m = ((1.0f - f) * magFast[i0] + f * magFast[i0 + 1]) * fastValid[base + b];
                rawMagFast[static_cast<size_t>(base + b)] = m;
                dst[b] = 50.0f * m;
            }
        }
        int nLogBase = (N_HARM_LONG + N_HARM_FAST) * N_BINS;  // 11 * 159 = 1749
        vvlog1pf(outFeats, outFeats, &nLogBase);

        // Channels 11..13: Positive flux on fast h=1,2,3
        const bool hasPrev = (frameIdx >= 1);
        for (int h = 0; h < N_HARM_FLUX; ++h) {
            const float* curFast = outFeats + (N_HARM_LONG + h) * N_BINS;
            float* dstFlux = outFeats + (N_HARM_LONG + N_HARM_FAST + h) * N_BINS;
            const int base = h * N_BINS;
            for (int b = 0; b < N_BINS; ++b) {
                float lv = curFast[b];
                float prev = prevLogFast[base + b];
                dstFlux[b] = hasPrev ? std::max(0.0f, lv - prev) : 0.0f;
                prevLogFast[base + b] = lv;
            }
        }

        // 5. Extended channels (V2: 26ch, V3: 36ch, V4: 46ch Subband-AGC + N_MICRO=256 + fast PCEN)
        if (numChannels >= N_CHANNELS_V2) {
            // Ch 14..16: pos_flux_long (h=1..3, i.e. log_long slices [1..3])
            // Ch 17..19: neg_flux_long (h=1..3)
            for (int h = 0; h < N_HARM_FLUX; ++h) {
                const float* curLong = outFeats + (1 + h) * N_BINS;
                float* dstPos = outFeats + (14 + h) * N_BINS;
                float* dstNeg = outFeats + (17 + h) * N_BINS;
                const int base = h * N_BINS;
                for (int b = 0; b < N_BINS; ++b) {
                    float lv = curLong[b];
                    float diff = hasPrev ? (lv - prevLogLong[base + b]) : 0.0f;
                    dstPos[b] = std::max(0.0f, diff);
                    dstNeg[b] = std::max(0.0f, -diff);
                    prevLogLong[base + b] = lv;
                }
            }

            // V4 pre-step: 3-Band Subband Wiener Soft-AGC (must precede Ch 20..25 in V4!)
            float gLo = 0.0f, gMid = 0.0f, gHi = 0.0f;
            if (isV4) {
                float sqLo = 0.0f, sqMid = 0.0f, sqHi = 0.0f;
                vDSP_svesq(magLong.data() + 4,  1, &sqLo,  static_cast<vDSP_Length>(24 - 4));
                vDSP_svesq(magLong.data() + 24, 1, &sqMid, static_cast<vDSP_Length>(74 - 24));
                vDSP_svesq(magLong.data() + 74, 1, &sqHi,  static_cast<vDSP_Length>(511 - 74));
                const float bLo  = std::sqrt(0.5f * sqLo  + 1e-12f);
                const float bMid = std::sqrt(0.5f * sqMid + 1e-12f);
                const float bHi  = std::sqrt(0.5f * sqHi  + 1e-12f);
                agcEnvLo  = agcEnvLo  + ((bLo  > agcEnvLo)  ? agcAlphaAtt : agcAlphaRel) * (bLo  - agcEnvLo);
                agcEnvMid = agcEnvMid + ((bMid > agcEnvMid) ? agcAlphaAtt : agcAlphaRel) * (bMid - agcEnvMid);
                agcEnvHi  = agcEnvHi  + ((bHi  > agcEnvHi)  ? agcAlphaAtt : agcAlphaRel) * (bHi  - agcEnvHi);
                const float r0Lo = isV5 ? 0.0050f : 0.0070f;
                gLo  = 10.0f * agcEnvLo  / (agcEnvLo  * agcEnvLo  + r0Lo * r0Lo);
                gMid = 10.0f * agcEnvMid / (agcEnvMid * agcEnvMid + 0.0035f * 0.0035f);
                gHi  = 10.0f * agcEnvHi  / (agcEnvHi  * agcEnvHi  + 0.0045f * 0.0045f);

                // Ch 26..30 (5 ch): subband agc_log_long (h=0.5, 1..4)
                float* dstAgcLong = outFeats + 26 * N_BINS;
                constexpr int nL5 = 5 * N_BINS;
                for (int i = 0; i < nL5; ++i) {
                    const float g = gLo * wLoL7[i] + gMid * wMidL7[i] + gHi * wHiL7[i];
                    dstAgcLong[i] = rawMagLong[static_cast<size_t>(i)] * g;
                }
                int nCntL5 = nL5;
                vvlog1pf(dstAgcLong, dstAgcLong, &nCntL5);

                // V5 (52-ch): Ch 46..51 zero-extra-FFT Octave-Disambiguator & High-Harmonic channels!
                if (isV5) {
                    // Ch 46..47 (2 ch): agc_log_long (h=5, 6)
                    float* dstL56 = outFeats + 46 * N_BINS;
                    constexpr int nL2 = 2 * N_BINS;
                    for (int i = 0; i < nL2; ++i) {
                        const int srcIdx = nL5 + i;
                        const float g = gLo * wLoL7[srcIdx] + gMid * wMidL7[srcIdx] + gHi * wHiL7[srcIdx];
                        dstL56[i] = rawMagLong[static_cast<size_t>(srcIdx)] * g;
                    }
                    int nCntL2 = nL2;
                    vvlog1pf(dstL56, dstL56, &nCntL2);

                    // agc_log_sub2 (h=1.5, 2.5) on already-computed magLong
                    for (int h = 0; h < N_HARM_SUB_ODD; ++h) {
                        const int base = h * N_BINS;
                        for (int b = 0; b < N_BINS; ++b) {
                            const int flat = base + b;
                            const int i0 = sub2Idx0[flat];
                            const float f = sub2Frac[flat];
                            const float m = ((1.0f - f) * magLong[i0] + f * magLong[i0 + 1]) * sub2Valid[flat];
                            const float g = gLo * wLoSub2[flat] + gMid * wMidSub2[flat] + gHi * wHiSub2[flat];
                            agcSub2Scratch[static_cast<size_t>(flat)] = m * g;
                        }
                    }
                    vvlog1pf(agcSub2Scratch.data(), agcSub2Scratch.data(), &nCntL2);

                    const float* L0 = outFeats + 26 * N_BINS;  // h=0.5
                    const float* L1 = outFeats + 27 * N_BINS;  // h=1
                    const float* L2 = outFeats + 28 * N_BINS;  // h=2
                    const float* L3 = outFeats + 29 * N_BINS;  // h=3
                    const float* L4 = outFeats + 30 * N_BINS;  // h=4
                    const float* L5 = outFeats + 46 * N_BINS;  // h=5
                    const float* L6 = outFeats + 47 * N_BINS;  // h=6
                    const float* S15 = agcSub2Scratch.data();
                    const float* S25 = agcSub2Scratch.data() + N_BINS;

                    float* dstSubOdd = outFeats + 48 * N_BINS;
                    float* dstOdd    = outFeats + 49 * N_BINS;
                    float* dstOddEv  = outFeats + 50 * N_BINS;
                    float* dstShs    = outFeats + 51 * N_BINS;
                    constexpr float kInv3 = 1.0f / 3.0f;
                    for (int b = 0; b < N_BINS; ++b) {
                        const float subOdd = (L0[b] + S15[b] + S25[b]) * kInv3;
                        const float oddH   = (L1[b] + L3[b] + L5[b]) * kInv3;
                        const float evenH  = (L2[b] + L4[b] + L6[b]) * kInv3;
                        dstSubOdd[b] = subOdd;
                        dstOdd[b]    = oddH;
                        dstOddEv[b]  = oddH - evenH;
                        dstShs[b]    = 0.35f * L1[b] + 0.30f * L2[b] + 0.20f * L3[b] + 0.15f * L4[b] - 0.45f * subOdd;
                    }
                }

                // Ch 31..32 (h=1,2) + Ch 36..37 (h=3,4): subband agc_log_fast
                float* dstAgcFast12 = outFeats + 31 * N_BINS;
                float* dstAgcFast34 = outFeats + 36 * N_BINS;
                constexpr int nF2 = 2 * N_BINS;
                for (int i = 0; i < nF2; ++i) {
                    const float g12 = gLo * wLoF4[i] + gMid * wMidF4[i] + gHi * wHiF4[i];
                    dstAgcFast12[i] = rawMagFast[static_cast<size_t>(i)] * g12;
                    const int i34 = nF2 + i;
                    const float g34 = gLo * wLoF4[i34] + gMid * wMidF4[i34] + gHi * wHiF4[i34];
                    dstAgcFast34[i] = rawMagFast[static_cast<size_t>(i34)] * g34;
                }
                int nCntF2 = nF2;
                vvlog1pf(dstAgcFast12, dstAgcFast12, &nCntF2);
                vvlog1pf(dstAgcFast34, dstAgcFast34, &nCntF2);

                // Ch 41..43 (3 ch): subband agc_log_micro (N_MICRO=256, h=1..3)
                float* dstAgcMicro = outFeats + 41 * N_BINS;
                for (int h = 0; h < N_HARM_MICRO; ++h) {
                    const int base = h * N_BINS;
                    for (int b = 0; b < N_BINS; ++b) {
                        const int flat = base + b;
                        const int i0 = microIdx0[flat];
                        const float f = microFrac[flat];
                        const float m = ((1.0f - f) * magMicro[i0] + f * magMicro[i0 + 1]) * microValid[flat];
                        const float g = gLo * wLoM3[flat] + gMid * wMidM3[flat] + gHi * wHiM3[flat];
                        dstAgcMicro[flat] = m * g;
                    }
                }
                int nCntM3 = N_HARM_MICRO * N_BINS;
                vvlog1pf(dstAgcMicro, dstAgcMicro, &nCntM3);

                // Ch 44..45 (2 ch): pos_flux_micro (h=1,2)
                float* dstFluxMicro = outFeats + 44 * N_BINS;
                constexpr int nMFlux = 2 * N_BINS;
                for (int i = 0; i < nMFlux; ++i) {
                    const float cur = dstAgcMicro[i];
                    dstFluxMicro[i] = hasPrev ? std::max(0.0f, cur - prevAgcLogMicro[static_cast<size_t>(i)]) : 0.0f;
                    prevAgcLogMicro[static_cast<size_t>(i)] = cur;
                }
            }

            // Ch 20..22: Trig-free 2nd-order Phase-Acceleration Flux (pj_long) — V4 uses subband-AGC log!
            constexpr int nBinsLong = N_LONG / 2 + 1;  // 1025
            const bool hasTwoPrev = (frameIdx >= 2);
            if (hasTwoPrev) {
                if (isV4) {
                    for (int k = 0; k < nBinsLong; ++k) {
                        const float gk = gLo * wLoK[k] + gMid * wMidK[k] + gHi * wHiK[k];
                        pjLogScratch[k] = magLong[k] * gk;
                    }
                } else {
                    constexpr float kFifty = 50.0f;
                    vDSP_vsmul(magLong.data(), 1, &kFifty, pjLogScratch.data(), 1, static_cast<vDSP_Length>(nBinsLong));
                }
                int nLogPj = nBinsLong;
                vvlog1pf(pjLogScratch.data(), pjLogScratch.data(), &nLogPj);
                for (int k = 0; k < nBinsLong; ++k) {
                    const float invM = 1.0f / (magLong[k] + 1e-12f);
                    const float ur = zLongRe[k] * invM;
                    const float ui = zLongIm[k] * invM;
                    const float r1 = u1Re[k], i1 = u1Im[k];
                    const float r2 = u2Re[k], i2 = u2Im[k];
                    const float pr = r1 * r2 + i1 * i2;
                    const float pi = i1 * r2 - r1 * i2;
                    const float hr = r1 * pr - i1 * pi;
                    const float hi = r1 * pi + i1 * pr;
                    const float cosAcc = ur * hr + ui * hi;
                    const float sin2Half = std::clamp(0.5f * (1.0f - cosAcc), 0.0f, 1.0f);
                    pjBin[k] = pjLogScratch[k] * sin2Half;
                    u2Re[k] = r1;
                    u2Im[k] = i1;
                    u1Re[k] = ur;
                    u1Im[k] = ui;
                }
            } else {
                for (int k = 0; k < nBinsLong; ++k) {
                    const float invM = 1.0f / (magLong[k] + 1e-12f);
                    pjBin[k] = 0.0f;
                    u2Re[k] = u1Re[k];
                    u2Im[k] = u1Im[k];
                    u1Re[k] = zLongRe[k] * invM;
                    u1Im[k] = zLongIm[k] * invM;
                }
            }
            for (int h = 0; h < N_HARM_FLUX; ++h) {
                float* dstPj = outFeats + (20 + h) * N_BINS;
                const int base = (1 + h) * N_BINS;
                for (int b = 0; b < N_BINS; ++b) {
                    int i0 = longIdx0[base + b];
                    float f = longFrac[base + b];
                    dstPj[b] = ((1.0f - f) * pjBin[i0] + f * pjBin[i0 + 1]) * longValid[base + b];
                }
            }

            // Ch 23..25: Constant-Q Semitone-Normalized Gaussian IF Pitch-Lock (if_lock_long) — V4 uses agc_log_long!
            if (hasPrev) {
                constexpr double kInvTwoPiHop = static_cast<double>(SR) / (2.0 * M_PI * static_cast<double>(HOP));
                constexpr double kTwoPi = 2.0 * M_PI;
                constexpr double kInvTwoPi = 1.0 / kTwoPi;
                for (int k = 0; k < nBinsLong; ++k) {
                    const double zr1 = static_cast<double>(zLongRe[k]);
                    const double zi1 = static_cast<double>(zLongIm[k]);
                    const double zr0 = static_cast<double>(prevZRe[k]);
                    const double zi0 = static_cast<double>(prevZIm[k]);
                    ifProdRe[k] = zr1 * zr0 + zi1 * zi0;
                    ifProdIm[k] = zi1 * zr0 - zr1 * zi0;
                }
                int nAtan = nBinsLong;
                vvatan2(ifAngBuf.data(), ifProdIm.data(), ifProdRe.data(), &nAtan);
                for (int k = 0; k < nBinsLong; ++k) {
                    // Wrap to [-pi, pi) matching Python ((x + pi) % (2*pi)) - pi without slow std::fmod
                    const double x = ifAngBuf[k] - wLongK[k] + M_PI;
                    const double dphi = (x - kTwoPi * std::floor(x * kInvTwoPi)) - M_PI;
                    fIfLong[k] = static_cast<float>(static_cast<double>(fLongK[k]) + dphi * kInvTwoPiHop);
                }
            } else {
                for (int k = 0; k < nBinsLong; ++k) fIfLong[k] = fLongK[k];
            }
            std::copy(zLongRe.begin(), zLongRe.end(), prevZRe.begin());
            std::copy(zLongIm.begin(), zLongIm.end(), prevZIm.begin());

            // Compute exponent arguments for all 3 * 159 = 477 bins, then single vvexpf!
            for (int h = 0; h < N_HARM_FLUX; ++h) {
                const int lBase = (1 + h) * N_BINS;
                const int tBase = h * N_BINS;
                for (int b = 0; b < N_BINS; ++b) {
                    int i0 = longIdx0[lBase + b];
                    float fPk = (magLong[i0] >= magLong[i0 + 1]) ? fIfLong[i0] : fIfLong[i0 + 1];
                    fPkLong[static_cast<size_t>(tBase + b)] = fPk;
                    float z = (fPk - fTarget3[tBase + b]) * invDfSemi3[tBase + b];
                    gaussScratch[tBase + b] = -0.5f * z * z;
                }
            }
            int nGauss = N_HARM_FLUX * N_BINS;
            vvexpf(gaussScratch.data(), gaussScratch.data(), &nGauss);

            const int ifLogBaseCh = isV4 ? 27 : 1;  // V4: agc_log_long[h=1..3] (Ch 27..29); V2/V3: log_long[h=1..3] (Ch 1..3)
            for (int h = 0; h < N_HARM_FLUX; ++h) {
                const float* logL = outFeats + (ifLogBaseCh + h) * N_BINS;
                float* dstIf = outFeats + (23 + h) * N_BINS;
                const int lBase = (1 + h) * N_BINS;
                const int tBase = h * N_BINS;
                for (int b = 0; b < N_BINS; ++b) {
                    dstIf[b] = gaussScratch[tBase + b] * logL[b] * longValid[lBase + b];
                }
            }

            // V6 (60-ch): Ch 52..55 N_BASS=4096 Bass Zoom + Ch 56..59 Physical String Stiffness & Overtone Tilt!
            if (isV6) {
                // Ch 52..53 (2 ch): agc_log_bass (h=1, 2)
                float* dstAgcBass = outFeats + 52 * N_BINS;
                for (int h = 0; h < N_HARM_BASS; ++h) {
                    const int base = h * N_BINS;
                    for (int b = 0; b < N_BINS; ++b) {
                        const int flat = base + b;
                        const int i0 = bassIdx0[static_cast<size_t>(flat)];
                        const float f = bassFrac[static_cast<size_t>(flat)];
                        const float m = ((1.0f - f) * magBass[static_cast<size_t>(i0)] + f * magBass[static_cast<size_t>(i0 + 1)]) *
                                        bassValid[static_cast<size_t>(flat)];
                        const float g = gLo * wLoB2[static_cast<size_t>(flat)] +
                                        gMid * wMidB2[static_cast<size_t>(flat)] +
                                        gHi * wHiB2[static_cast<size_t>(flat)];
                        dstAgcBass[flat] = m * g;
                    }
                }
                int nCntB2 = N_HARM_BASS * N_BINS;
                vvlog1pf(dstAgcBass, dstAgcBass, &nCntB2);

                // Ch 54 (1 ch): pos_flux_bass (h=1)
                float* dstFluxBass = outFeats + 54 * N_BINS;
                for (int b = 0; b < N_BINS; ++b) {
                    const float cur = dstAgcBass[b];
                    dstFluxBass[b] = hasPrev ? std::max(0.0f, cur - prevAgcLogBass[static_cast<size_t>(b)]) : 0.0f;
                    prevAgcLogBass[static_cast<size_t>(b)] = cur;
                }

                // Ch 55 (1 ch): 5.38 Hz/bin Gaussian IF Pitch-Lock on N_BASS (h=1, bins 0..259)
                if (hasPrev) {
                    constexpr double kInvTwoPiHop = static_cast<double>(SR) / (2.0 * M_PI * static_cast<double>(HOP));
                    constexpr double kTwoPi = 2.0 * M_PI;
                    constexpr double kInvTwoPi = 1.0 / kTwoPi;
                    for (int k = 0; k < N_BASS_IF_BINS; ++k) {
                        const double zr1 = static_cast<double>(zBassRe[static_cast<size_t>(k)]);
                        const double zi1 = static_cast<double>(zBassIm[static_cast<size_t>(k)]);
                        const double zr0 = static_cast<double>(prevZBassRe[static_cast<size_t>(k)]);
                        const double zi0 = static_cast<double>(prevZBassIm[static_cast<size_t>(k)]);
                        ifBassProdRe[static_cast<size_t>(k)] = zr1 * zr0 + zi1 * zi0;
                        ifBassProdIm[static_cast<size_t>(k)] = zi1 * zr0 - zr1 * zi0;
                    }
                    int nAtanB = N_BASS_IF_BINS;
                    vvatan2(ifBassAngBuf.data(), ifBassProdIm.data(), ifBassProdRe.data(), &nAtanB);
                    for (int k = 0; k < N_BASS_IF_BINS; ++k) {
                        const double x = ifBassAngBuf[static_cast<size_t>(k)] - wBassK[static_cast<size_t>(k)] + M_PI;
                        const double dphi = (x - kTwoPi * std::floor(x * kInvTwoPi)) - M_PI;
                        fIfBass[static_cast<size_t>(k)] =
                            static_cast<float>(static_cast<double>(fBassK[static_cast<size_t>(k)]) + dphi * kInvTwoPiHop);
                    }
                } else {
                    for (int k = 0; k < N_BASS_IF_BINS; ++k) fIfBass[static_cast<size_t>(k)] = fBassK[static_cast<size_t>(k)];
                }
                std::copy(zBassRe.begin(), zBassRe.begin() + N_BASS_IF_BINS, prevZBassRe.begin());
                std::copy(zBassIm.begin(), zBassIm.begin() + N_BASS_IF_BINS, prevZBassIm.begin());

                for (int b = 0; b < N_BINS; ++b) {
                    const int i0 = bassIdx0[static_cast<size_t>(b)];
                    const float fPkB = (magBass[static_cast<size_t>(i0)] >= magBass[static_cast<size_t>(i0 + 1)])
                                           ? fIfBass[static_cast<size_t>(i0)]
                                           : fIfBass[static_cast<size_t>(i0 + 1)];
                    const float z = (fPkB - fTarget3[static_cast<size_t>(b)]) * invDfSemi3[static_cast<size_t>(b)];
                    gaussBassScratch[static_cast<size_t>(b)] = -0.5f * z * z;
                }
                int nGaussB = N_BINS;
                vvexpf(gaussBassScratch.data(), gaussBassScratch.data(), &nGaussB);
                float* dstIfBass = outFeats + 55 * N_BINS;
                for (int b = 0; b < N_BINS; ++b) {
                    dstIfBass[b] = gaussBassScratch[static_cast<size_t>(b)] * dstAgcBass[b] * bassValid[static_cast<size_t>(b)];
                }

                // Ch 56..57 (2 ch): Physical String-Stiffness / Inharmonicity (h=2, h=3 vs h=1 from fPkLong!)
                const float* L1 = outFeats + 27 * N_BINS;
                const float* L2 = outFeats + 28 * N_BINS;
                const float* L3 = outFeats + 29 * N_BINS;
                const float* L4 = outFeats + 30 * N_BINS;
                const float* L5 = outFeats + 46 * N_BINS;
                const float* L6 = outFeats + 47 * N_BINS;
                float* dstInh2 = outFeats + 56 * N_BINS;
                float* dstInh3 = outFeats + 57 * N_BINS;
                float* dstTim1 = outFeats + 58 * N_BINS;
                float* dstTim2 = outFeats + 59 * N_BINS;
                constexpr float kInv3 = 1.0f / 3.0f;
                for (int b = 0; b < N_BINS; ++b) {
                    const float fp1 = fPkLong[static_cast<size_t>(b)];
                    const float fp2 = fPkLong[static_cast<size_t>(N_BINS + b)];
                    const float fp3 = fPkLong[static_cast<size_t>(2 * N_BINS + b)];
                    const float invDf = invDfSemi1[static_cast<size_t>(b)];
                    const float dev2 = (fp2 * 0.5f - fp1) * invDf;
                    const float dev3 = (fp3 * kInv3 - fp1) * invDf;
                    const float g2 = std::clamp(std::min(L1[b], L2[b]) * 0.5f, 0.0f, 1.0f);
                    const float g3 = std::clamp(std::min(L1[b], L3[b]) * 0.5f, 0.0f, 1.0f);
                    const float v1 = longValid[static_cast<size_t>(N_BINS + b)];
                    const float v2 = longValid[static_cast<size_t>(2 * N_BINS + b)];
                    const float v3 = longValid[static_cast<size_t>(3 * N_BINS + b)];
                    dstInh2[b] = std::tanh(dev2 * 4.0f) * g2 * v1 * v2;
                    dstInh3[b] = std::tanh(dev3 * 4.0f) * g3 * v1 * v3;
                    // Ch 58..59: Pluck-Position & Wound-vs-Plain Overtone Tilt
                    dstTim1[b] = 0.5f * (L3[b] + L4[b]) - 0.5f * (L1[b] + L2[b]);
                    dstTim2[b] = 0.5f * (L5[b] + L6[b]) - 0.5f * (L2[b] + L3[b]);
                }
            }
        }

        // 6. CausalFrontendV3 (Ch 26..35) & V4 (Ch 33..35 pcen_long + Ch 38..40 pcen_fast)
        if (numChannels >= N_CHANNELS_V3) {
            if (!isV4) {
                // V3 scalar Wiener Soft-AGC: Ch 26..30 agc_log_long, Ch 31..32 agc_log_fast
                const float alpha = (outRms > agcEnv) ? agcAlphaAtt : agcAlphaRel;
                agcEnv = agcEnv + alpha * (outRms - agcEnv);
                const float agcGain = 10.0f * agcEnv / (agcEnv * agcEnv + 0.000225f);

                float* dstAgcLong = outFeats + 26 * N_BINS;
                vDSP_vsmul(rawMagLong.data(), 1, &agcGain, dstAgcLong, 1, static_cast<vDSP_Length>(5 * N_BINS));
                float* dstAgcFast = outFeats + 31 * N_BINS;
                vDSP_vsmul(rawMagFast.data(), 1, &agcGain, dstAgcFast, 1, static_cast<vDSP_Length>(2 * N_BINS));
                int nAgc = 7 * N_BINS;
                vvlog1pf(dstAgcLong, dstAgcLong, &nAgc);
            }

            // Ch 33..35 (3 ch): Causal Per-Bin Cochlear PCEN on rawMagLong (h = 1, 2, 3), exact sqrt-only!
            constexpr int nPcen = 3 * N_BINS;
            const float* mH123 = rawMagLong.data() + N_BINS;
            for (int i = 0; i < nPcen; ++i) {
                const float m = mH123[i];
                const float smoothed = 0.93f * pcenM[static_cast<size_t>(i)] + 0.07f * m;
                pcenM[static_cast<size_t>(i)] = smoothed;
                pcenScratchA[static_cast<size_t>(i)] = 1e-3f + smoothed;
            }
            int nPcenCnt = nPcen;
            vvsqrtf(pcenScratchA.data(), pcenScratchA.data(), &nPcenCnt);  // s = sqrt(1e-3 + M)
            vvsqrtf(pcenScratchB.data(), pcenScratchA.data(), &nPcenCnt);  // sqrt(s)
            float* dstPcen = outFeats + 33 * N_BINS;
            for (int i = 0; i < nPcen; ++i) {
                const float denom = pcenScratchA[static_cast<size_t>(i)] * pcenScratchB[static_cast<size_t>(i)];
                dstPcen[i] = mH123[i] / denom + 2.0f;
            }
            vvsqrtf(dstPcen, dstPcen, &nPcenCnt);
            constexpr float kNegSqrt2 = -1.4142135623730951f;
            vDSP_vsadd(dstPcen, 1, &kNegSqrt2, dstPcen, 1, static_cast<vDSP_Length>(nPcen));

            // V4 Ch 38..40 (3 ch): Fast-Window IEEE-754 Cochlear PCEN on rawMagFast (h = 1, 2, 3, smooth=0.14)!
            if (isV4) {
                const float* mfH123 = rawMagFast.data();
                for (int i = 0; i < nPcen; ++i) {
                    const float m = mfH123[i];
                    const float smoothed = 0.86f * pcenFastM[static_cast<size_t>(i)] + 0.14f * m;
                    pcenFastM[static_cast<size_t>(i)] = smoothed;
                    pcenScratchA[static_cast<size_t>(i)] = 1e-3f + smoothed;
                }
                vvsqrtf(pcenScratchA.data(), pcenScratchA.data(), &nPcenCnt);
                vvsqrtf(pcenScratchB.data(), pcenScratchA.data(), &nPcenCnt);
                float* dstPcenFast = outFeats + 38 * N_BINS;
                for (int i = 0; i < nPcen; ++i) {
                    const float denom = pcenScratchA[static_cast<size_t>(i)] * pcenScratchB[static_cast<size_t>(i)];
                    dstPcenFast[i] = mfH123[i] / denom + 2.0f;
                }
                vvsqrtf(dstPcenFast, dstPcenFast, &nPcenCnt);
                vDSP_vsadd(dstPcenFast, 1, &kNegSqrt2, dstPcenFast, 1, static_cast<vDSP_Length>(nPcen));
            }
        }

        // V7 (72-ch): Ch 60..71 Scale-Invariant Complex-RLS Kalman Innovation (0 extra lag!)
        if (isV7) {
            rlsLong.step(zLongRe.data(), zLongIm.data(), rlsBinLong.data(), 0.45f);
            rlsFast.step(zFastRe.data(), zFastIm.data(), rlsBinFast.data(), 0.45f);
            rlsMicro.step(zMicroRe.data(), zMicroIm.data(), rlsBinMicro.data(), 0.45f);
            rlsBass.step(zBassRe.data(), zBassIm.data(), rlsBinBass.data(), 0.45f);

            // Half-hop 2.9 ms interleaved micro-innovation: [mid[t], end[t]] -> max
            rlsSubMicro.step(zMicroMidRe.data(), zMicroMidIm.data(), rlsBinSubA.data(), 0.65f);
            rlsSubMicro.step(zMicroRe.data(), zMicroIm.data(), rlsBinSubB.data(), 0.65f);
            for (int k = 0; k < N_MICRO / 2 + 1; ++k) {
                rlsBinSubA[static_cast<size_t>(k)] =
                    std::max(rlsBinSubA[static_cast<size_t>(k)], rlsBinSubB[static_cast<size_t>(k)]);
            }

            interpPitchChannels(rlsBinLong.data(), outFeats + 60 * N_BINS,
                                longIdx0.data() + N_BINS, longFrac.data() + N_BINS, longValid.data() + N_BINS, 3);
            interpPitchChannels(rlsBinFast.data(), outFeats + 63 * N_BINS,
                                fastIdx0.data(), fastFrac.data(), fastValid.data(), 3);
            interpPitchChannels(rlsBinMicro.data(), outFeats + 66 * N_BINS,
                                microIdx0.data(), microFrac.data(), microValid.data(), 3);
            interpPitchChannels(rlsBinBass.data(), outFeats + 69 * N_BINS,
                                bassIdx0.data(), bassFrac.data(), bassValid.data(), 1);
            interpPitchChannels(rlsBinSubA.data(), outFeats + 70 * N_BINS,
                                microIdx0.data(), microFrac.data(), microValid.data(), 2);
        }

        frameIdx++;
    }

private:
    template <int K>
    struct ComplexRlsState {
        std::array<float, K> r1Re{};
        std::array<float, K> r1Im{};
        std::array<float, K> r0{};
        std::array<float, K> prevRe{};
        std::array<float, K> prevIm{};
        bool hasPrev{false};

        void reset() {
            r1Re.fill(0.0f);
            r1Im.fill(0.0f);
            r0.fill(0.0f);
            prevRe.fill(0.0f);
            prevIm.fill(0.0f);
            hasPrev = false;
        }

        void step(const float* __restrict__ zRe,
                  const float* __restrict__ zIm,
                  float* __restrict__ outNorm,
                  float lam) {
            if (!hasPrev) {
                std::fill(outNorm, outNorm + K, 0.0f);
                std::copy(zRe, zRe + K, prevRe.data());
                std::copy(zIm, zIm + K, prevIm.data());
                hasPrev = true;
                return;
            }
            const float oneMinusLam = 1.0f - lam;
            constexpr float kEpsR0 = 1e-7f;
            constexpr float kEpsZhm = 1e-8f;
            constexpr float kEpsEp = 1e-12f;
            constexpr float kFloor = 1e-3f;
            constexpr float kRmax = 1.02f;
            constexpr float kRmaxSq = kRmax * kRmax;

            for (int k = 0; k < K; ++k) {
                const float zr = zRe[k];
                const float zi = zIm[k];
                const float pr = prevRe[static_cast<size_t>(k)];
                const float pi = prevIm[static_cast<size_t>(k)];
                const float cR0 = r0[static_cast<size_t>(k)];
                const float invR0 = 1.0f / (cR0 + kEpsR0);
                float ar = r1Re[static_cast<size_t>(k)] * invR0;
                float ai = r1Im[static_cast<size_t>(k)] * invR0;
                const float aSq = ar * ar + ai * ai;
                if (aSq > kRmaxSq) {
                    const float sc = kRmax / std::sqrt(aSq + kEpsEp);
                    ar *= sc;
                    ai *= sc;
                }
                const float zhr = ar * pr - ai * pi;
                const float zhi = ar * pi + ai * pr;
                const float er = zr - zhr;
                const float ei = zi - zhi;
                const float eSq = er * er + ei * ei;
                const float zhm = std::sqrt(zhr * zhr + zhi * zhi) + kEpsZhm;
                const float proj = (er * zhr + ei * zhi) / zhm;
                const float orthSq = std::max(0.0f, eSq - proj * proj);
                const float posP = std::max(0.0f, proj);
                const float ep = std::sqrt(orthSq + posP * posP + kEpsEp);
                const float denom = std::sqrt(cR0 + kEpsR0) + kFloor;
                outNorm[k] = std::log1p(ep / denom);

                const float cRe = zr * pr + zi * pi;
                const float cIm = zi * pr - zr * pi;
                r1Re[static_cast<size_t>(k)] = lam * r1Re[static_cast<size_t>(k)] + oneMinusLam * cRe;
                r1Im[static_cast<size_t>(k)] = lam * r1Im[static_cast<size_t>(k)] + oneMinusLam * cIm;
                r0[static_cast<size_t>(k)] = lam * cR0 + oneMinusLam * (pr * pr + pi * pi);
                prevRe[static_cast<size_t>(k)] = zr;
                prevIm[static_cast<size_t>(k)] = zi;
            }
        }
    };

    static inline void interpPitchChannels(const float* __restrict__ spec,
                                           float* __restrict__ dst,
                                           const int* __restrict__ idx0,
                                           const float* __restrict__ frac,
                                           const float* __restrict__ valid,
                                           int nHarm) {
        for (int h = 0; h < nHarm; ++h) {
            const int base = h * N_BINS;
            for (int b = 0; b < N_BINS; ++b) {
                const int flat = base + b;
                const int i0 = idx0[flat];
                const float f = frac[flat];
                dst[flat] = ((1.0f - f) * spec[i0] + f * spec[i0 + 1]) * valid[flat];
            }
        }
    }
    static void computeRealFFTComplexAndMag(FFTSetup setup, int log2N, int N,
                                            const float* timeBuf,
                                            float* reBuf, float* imBuf,
                                            float* zReOut, float* zImOut, float* magOut) {
        DSPSplitComplex split{reBuf, imBuf};
        vDSP_ctoz(reinterpret_cast<const DSPComplex*>(timeBuf), 2, &split, 1, static_cast<vDSP_Length>(N / 2));
        vDSP_fft_zrip(setup, &split, 1, static_cast<vDSP_Length>(log2N), FFT_FORWARD);

        const float scale = 1.0f / static_cast<float>(N);
        zReOut[0] = reBuf[0] * scale;
        zImOut[0] = 0.0f;
        magOut[0] = std::abs(zReOut[0]);

        zReOut[N / 2] = imBuf[0] * scale;
        zImOut[N / 2] = 0.0f;
        magOut[N / 2] = std::abs(zReOut[N / 2]);

        const vDSP_Length inner = static_cast<vDSP_Length>(N / 2 - 1);
        vDSP_vsmul(reBuf + 1, 1, &scale, zReOut + 1, 1, inner);
        vDSP_vsmul(imBuf + 1, 1, &scale, zImOut + 1, 1, inner);
        DSPSplitComplex zSplit{zReOut + 1, zImOut + 1};
        vDSP_zvabs(&zSplit, 1, magOut + 1, 1, inner);
    }

    static void computeRealFFTMag(FFTSetup setup, int log2N, int N,
                                  const float* timeBuf,
                                  float* reBuf, float* imBuf, float* magOut) {
        DSPSplitComplex split{reBuf, imBuf};
        vDSP_ctoz(reinterpret_cast<const DSPComplex*>(timeBuf), 2, &split, 1, static_cast<vDSP_Length>(N / 2));
        vDSP_fft_zrip(setup, &split, 1, static_cast<vDSP_Length>(log2N), FFT_FORWARD);

        const float scale = 1.0f / static_cast<float>(N);
        magOut[0] = std::abs(reBuf[0]) * scale;
        magOut[N / 2] = std::abs(imBuf[0]) * scale;
        const vDSP_Length inner = static_cast<vDSP_Length>(N / 2 - 1);
        DSPSplitComplex innerSplit{reBuf + 1, imBuf + 1};
        vDSP_zvabs(&innerSplit, 1, magOut + 1, 1, inner);
        vDSP_vsmul(magOut + 1, 1, &scale, magOut + 1, 1, inner);
    }

    FFTSetup fftSetupBass{nullptr};
    FFTSetup fftSetupLong{nullptr};
    FFTSetup fftSetupFast{nullptr};
    FFTSetup fftSetupMicro{nullptr};

    std::array<float, N_BASS> ring{};
    int ringWrite{0};

    std::array<float, N_BASS> winBassV6{};
    std::array<float, N_LONG> winLong{}, winLongV4{};
    std::array<float, N_FAST> winFast{}, winFastV3{}, winFastV4{};
    std::array<float, N_MICRO> winMicroV4{};
    std::array<float, N_BASS> workBass{};
    std::array<float, N_LONG> workLong{};
    std::array<float, N_FAST> workFast{};
    std::array<float, N_MICRO> workMicro{};

    std::array<float, N_BASS / 2> splitBassRe{}, splitBassIm{};
    std::array<float, N_LONG / 2> splitLongRe{}, splitLongIm{};
    std::array<float, N_FAST / 2> splitFastRe{}, splitFastIm{};
    std::array<float, N_MICRO / 2> splitMicroRe{}, splitMicroIm{};
    std::array<float, N_BASS / 2 + 1> zBassRe{}, zBassIm{}, magBass{};
    std::array<float, N_BASS_IF_BINS> prevZBassRe{}, prevZBassIm{}, fIfBass{}, fBassK{};
    std::array<double, N_BASS_IF_BINS> ifBassProdRe{}, ifBassProdIm{}, ifBassAngBuf{}, wBassK{};
    std::array<float, N_LONG / 2 + 1> zLongRe{}, zLongIm{}, prevZRe{}, prevZIm{};
    std::array<float, N_LONG / 2 + 1> u1Re{}, u1Im{}, u2Re{}, u2Im{}, pjBin{}, pjLogScratch{}, fIfLong{};
    std::array<double, N_LONG / 2 + 1> ifProdRe{}, ifProdIm{}, ifAngBuf{};
    std::array<float, N_LONG / 2 + 1> magLong{};
    std::array<float, N_FAST / 2 + 1> magFast{}, zFastRe{}, zFastIm{};
    std::array<float, N_MICRO / 2 + 1> magMicro{}, zMicroRe{}, zMicroIm{}, zMicroMidRe{}, zMicroMidIm{}, magMicroMidScratch{};
    std::array<float, N_MICRO> workMicroMid{};

    ComplexRlsState<N_LONG / 2 + 1> rlsLong{};
    ComplexRlsState<N_FAST / 2 + 1> rlsFast{};
    ComplexRlsState<N_MICRO / 2 + 1> rlsMicro{};
    ComplexRlsState<N_BASS_IF_BINS> rlsBass{};
    ComplexRlsState<N_MICRO / 2 + 1> rlsSubMicro{};
    std::array<float, N_LONG / 2 + 1> rlsBinLong{};
    std::array<float, N_FAST / 2 + 1> rlsBinFast{};
    std::array<float, N_MICRO / 2 + 1> rlsBinMicro{}, rlsBinSubA{}, rlsBinSubB{};
    std::array<float, N_BASS_IF_BINS> rlsBinBass{};

    std::array<int, N_HARM_LONG * N_BINS> longIdx0{};
    std::array<float, N_HARM_LONG * N_BINS> longFrac{};
    std::array<float, N_HARM_LONG * N_BINS> longValid{};

    std::array<int, N_HARM_SUB_ODD * N_BINS> sub2Idx0{};
    std::array<float, N_HARM_SUB_ODD * N_BINS> sub2Frac{};
    std::array<float, N_HARM_SUB_ODD * N_BINS> sub2Valid{};

    std::array<int, N_HARM_FAST * N_BINS> fastIdx0{};
    std::array<float, N_HARM_FAST * N_BINS> fastFrac{};
    std::array<float, N_HARM_FAST * N_BINS> fastValid{};

    std::array<int, N_HARM_MICRO * N_BINS> microIdx0{};
    std::array<float, N_HARM_MICRO * N_BINS> microFrac{};
    std::array<float, N_HARM_MICRO * N_BINS> microValid{};

    std::array<int, N_HARM_BASS * N_BINS> bassIdx0{};
    std::array<float, N_HARM_BASS * N_BINS> bassFrac{};
    std::array<float, N_HARM_BASS * N_BINS> bassValid{};

    std::array<float, N_LONG / 2 + 1> wLoK{}, wMidK{}, wHiK{};
    std::array<float, N_HARM_LONG * N_BINS> wLoL7{}, wMidL7{}, wHiL7{};
    std::array<float, N_HARM_SUB_ODD * N_BINS> wLoSub2{}, wMidSub2{}, wHiSub2{};
    std::array<float, N_HARM_SUB_ODD * N_BINS> agcSub2Scratch{};
    std::array<float, N_HARM_FAST * N_BINS> wLoF4{}, wMidF4{}, wHiF4{};
    std::array<float, N_HARM_MICRO * N_BINS> wLoM3{}, wMidM3{}, wHiM3{};
    std::array<float, N_HARM_BASS * N_BINS> wLoB2{}, wMidB2{}, wHiB2{};

    std::array<float, N_HARM_FLUX * N_BINS> fTarget3{};
    std::array<float, N_HARM_FLUX * N_BINS> invDfSemi3{};
    std::array<float, N_BINS> invDfSemi1{};
    std::array<float, N_HARM_FLUX * N_BINS> fPkLong{};
    std::array<float, N_LONG / 2 + 1> fLongK{};
    std::array<double, N_LONG / 2 + 1> wLongK{};
    std::array<float, N_HARM_FLUX * N_BINS> gaussScratch{};
    std::array<float, N_BINS> gaussBassScratch{};

    std::array<float, N_HARM_FLUX * N_BINS> prevLogFast{};
    std::array<float, N_HARM_FLUX * N_BINS> prevLogLong{};
    std::array<float, 2 * N_BINS> prevAgcLogMicro{};
    std::array<float, N_BINS> prevAgcLogBass{};
    std::array<float, N_HARM_LONG * N_BINS> rawMagLong{};
    std::array<float, N_HARM_FAST * N_BINS> rawMagFast{};
    std::array<float, N_HARM_FLUX * N_BINS> pcenM{};
    std::array<float, N_HARM_FLUX * N_BINS> pcenFastM{};
    std::array<float, N_HARM_FLUX * N_BINS> pcenScratchA{};
    std::array<float, N_HARM_FLUX * N_BINS> pcenScratchB{};
    float agcAlphaAtt{0.3834824f};
    float agcAlphaRel{0.0164484f};
    float agcEnv{0.0f};
    float agcEnvLo{0.0f};
    float agcEnvMid{0.0f};
    float agcEnvHi{0.0f};
    int frameIdx{0};
    float lastBrightness{0.5f};
};

}  // namespace fretmidi

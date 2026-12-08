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

class CausalFrontend {
public:
    static constexpr int SR = 22050, HOP = 128;
    static constexpr int N_MICRO = 256, N_FAST = 512, N_LONG = 2048, N_BASS = 4096;
    static constexpr int LOG2_MICRO = 8, LOG2_FAST = 9, LOG2_LONG = 11, LOG2_BASS = 12, N_BASS_IF_BINS = 260;
    static constexpr int MIDI_MIN = 36, MIDI_MAX = 88, N_SEMITONES = MIDI_MAX - MIDI_MIN + 1;
    static constexpr int BINS_PER_SEMITONE = 3, N_BINS = N_SEMITONES * BINS_PER_SEMITONE;
    static constexpr int N_HARM_LONG = 7, N_HARM_FAST = 4, N_HARM_FLUX = 3, N_HARM_MICRO = 3, N_HARM_SUB_ODD = 2, N_HARM_BASS = 2;
    static constexpr int N_CHANNELS_V7 = 72, N_CHANNELS = N_CHANNELS_V7;

    CausalFrontend() {
        fftSetupBass  = vDSP_create_fftsetup(LOG2_BASS, kFFTRadix2);
        fftSetupLong  = vDSP_create_fftsetup(LOG2_LONG, kFFTRadix2);
        fftSetupFast  = vDSP_create_fftsetup(LOG2_FAST, kFFTRadix2);
        fftSetupMicro = vDSP_create_fftsetup(LOG2_MICRO, kFFTRadix2);

        buildAsymWindow(winLong.data(), N_LONG, 128);
        buildAsymWindow(winFast.data(), N_FAST, 32);
        buildAsymWindow(winMicro.data(), N_MICRO, 32);
        buildAsymWindow(winBass.data(), N_BASS, 256);

        agcAlphaAtt = static_cast<float>(1.0 - std::exp(-static_cast<double>(HOP) / (0.012 * static_cast<double>(SR))));
        agcAlphaRel = static_cast<float>(1.0 - std::exp(-static_cast<double>(HOP) / (0.350 * static_cast<double>(SR))));

        std::array<double, N_BINS> freqs{};
        for (int b = 0; b < N_BINS; ++b) {
            const double midi = static_cast<double>(MIDI_MIN) + (static_cast<double>(b) - 1.0) / static_cast<double>(BINS_PER_SEMITONE);
            freqs[static_cast<size_t>(b)] = 440.0 * std::pow(2.0, (midi - 69.0) / 12.0);
        }

        static constexpr float kHarmLong[N_HARM_LONG]      = {0.5f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        static constexpr float kHarmSubOdd[N_HARM_SUB_ODD] = {1.5f, 2.5f};
        static constexpr float kHarmFast[N_HARM_FAST]      = {1.0f, 2.0f, 3.0f, 4.0f};
        static constexpr float kHarmMicro[N_HARM_MICRO]    = {1.0f, 2.0f, 3.0f};
        static constexpr float kHarmBass[N_HARM_BASS]      = {1.0f, 2.0f};
        gLong.init(freqs, kHarmLong, N_LONG); gSub2.init(freqs, kHarmSubOdd, N_LONG);
        gFast.init(freqs, kHarmFast, N_FAST); gMicro.init(freqs, kHarmMicro, N_MICRO); gBass.init(freqs, kHarmBass, N_BASS);

        const double semiRatio = std::pow(2.0, 1.0 / 12.0) - 1.0;
        for (int h = 0; h < N_HARM_FLUX; ++h) {
            const double mult = static_cast<double>(h + 1);
            for (int b = 0; b < N_BINS; ++b) {
                const double ft = freqs[static_cast<size_t>(b)] * mult, dfs = ft * semiRatio;
                const size_t idx = static_cast<size_t>(h * N_BINS + b);
                fTarget3[idx] = static_cast<float>(ft);
                invDfSemi3[idx] = static_cast<float>(1.0 / (dfs * 0.40));
                if (h == 0) invDfSemi1[static_cast<size_t>(b)] = static_cast<float>(1.0 / dfs);
            }
        }
        for (int k = 0; k <= N_LONG / 2; ++k) {
            const size_t ku = static_cast<size_t>(k);
            fLongK[ku] = static_cast<float>(static_cast<double>(k) * (static_cast<double>(SR) / static_cast<double>(N_LONG)));
            wLongK[ku] = 2.0 * M_PI * static_cast<double>(k) * static_cast<double>(HOP) / static_cast<double>(N_LONG);
            computeSubbandW(static_cast<double>(fLongK[ku]), wLoK[ku], wMidK[ku], wHiK[ku]);
        }
        for (int k = 0; k < N_BASS_IF_BINS; ++k) {
            const size_t ku = static_cast<size_t>(k);
            fBassK[ku] = static_cast<float>(static_cast<double>(k) * (static_cast<double>(SR) / static_cast<double>(N_BASS)));
            wBassK[ku] = 2.0 * M_PI * static_cast<double>(k) * static_cast<double>(HOP) / static_cast<double>(N_BASS);
        }
        reset();
    }

    ~CausalFrontend() {
        for (FFTSetup s : {fftSetupBass, fftSetupLong, fftSetupFast, fftSetupMicro}) if (s) vDSP_destroy_fftsetup(s);
    }

    CausalFrontend(const CausalFrontend&) = delete;
    CausalFrontend& operator=(const CausalFrontend&) = delete;

    void reset() {
        ring.fill(0.0f); ringWrite = 0;
        prevLogFast.fill(0.0f); prevLogLong.fill(0.0f);
        prevZRe.fill(0.0f); prevZIm.fill(0.0f); prevZBassRe.fill(0.0f); prevZBassIm.fill(0.0f);
        u1Re.fill(0.0f); u1Im.fill(0.0f); u2Re.fill(0.0f); u2Im.fill(0.0f);
        agcEnvLo = agcEnvMid = agcEnvHi = 0.0f;
        pcenM.fill(0.0f); pcenFastM.fill(0.0f);
        prevAgcLogMicro.fill(0.0f); prevAgcLogBass.fill(0.0f);
        rlsLong.reset(); rlsFast.reset(); rlsMicro.reset(); rlsBass.reset(); rlsSubMicro.reset();
        frameIdx = 0; lastBrightness = 0.5f;
    }

    float getLastBrightness() const { return lastBrightness; }

    void computeUnleveledPitchHarm53(float autoGain, float* outHarm53) const {
        const float invGain = 1.0f / std::max(0.10f, autoGain);
        for (int s = 0; s < N_SEMITONES; ++s) {
            const int bCenter = 3 * s + 1;
            const float f0 = 440.0f * std::pow(2.0f, (static_cast<float>(MIDI_MIN + s) - 69.0f) * (1.0f / 12.0f));
            float eSq = 0.0f;
            for (int h = 1; h <= 5; ++h) {
                const float fh = f0 * static_cast<float>(h);
                if (fh >= static_cast<float>(SR) * 0.46f) break;
                float pk = 0.0f;
                if (h == 1 && s <= 10) pk = rawMagLong[static_cast<size_t>(N_BINS + bCenter)];
                else if (const int k0 = static_cast<int>(std::lround(fh * static_cast<float>(N_FAST) / static_cast<float>(SR))); k0 >= 1 && k0 < N_FAST / 2)
                    pk = std::max({magFast[static_cast<size_t>(k0 - 1)], magFast[static_cast<size_t>(k0)], magFast[static_cast<size_t>(k0 + 1)]});
                eSq += pk * pk;
            }
            outHarm53[s] = std::sqrt(eSq) * invGain;
        }
    }

    float refineFreqHzForMidi(int, float fineMidiEst) const {
        const float fTarget = 440.0f * std::pow(2.0f, (fineMidiEst - 69.0f) / 12.0f);
        if (frameIdx < 2) return fTarget;
        constexpr int kMaxBin = N_LONG / 2 - 1;
        constexpr float kBinScale = static_cast<float>(N_LONG) / static_cast<float>(SR);
        auto probeHarm = [&](float harmMult, float& freqOut, float& magOut) -> bool {
            const int k0 = static_cast<int>(std::lround(fTarget * harmMult * kBinScale));
            if (k0 < 2 || k0 >= kMaxBin) return false;
            int bestK = k0;
            float bestM = magLong[static_cast<size_t>(k0)];
            for (int dk = -1; dk <= 1; ++dk) {
                const int k = k0 + dk;
                if (magLong[static_cast<size_t>(k)] > bestM) { bestM = magLong[static_cast<size_t>(k)]; bestK = k; }
            }
            const float fEst = fIfLong[static_cast<size_t>(bestK)] / harmMult;
            if (bestM < 0.0008f || std::abs(fEst - fTarget) > fTarget * 0.038f) return false;
            freqOut = fEst; magOut = bestM;
            return true;
        };
        float f1 = 0.0f, m1 = 0.0f, f2 = 0.0f, m2 = 0.0f;
        const bool ok1 = probeHarm(1.0f, f1, m1), ok2 = probeHarm(2.0f, f2, m2);
        if (ok1 && ok2) return (1.4f * m1 * f1 + 0.6f * m2 * f2) / (1.4f * m1 + 0.6f * m2);
        const float fb[2] = {fTarget, f2}, fa[2] = {fb[static_cast<size_t>(ok2)], f1};
        return fa[static_cast<size_t>(ok1)];
    }

    void pushHopAndExtract(const float* hopSamples, float* outFeats, float& outRms, int = N_CHANNELS) {
        double sumSq = 0.0;
        for (int i = 0; i < HOP; ++i) {
            const float s = hopSamples[i];
            sumSq += static_cast<double>(s) * static_cast<double>(s);
            ring[static_cast<size_t>(ringWrite)] = s;
            ringWrite = (ringWrite + 1) & (N_BASS - 1);
        }
        outRms = static_cast<float>(std::sqrt(sumSq / static_cast<double>(HOP) + 1e-12));

        windowFromRing(N_LONG, 0, winLong.data(), workLong.data());
        windowFromRing(N_FAST, 0, winFast.data(), workFast.data());
        windowFromRing(N_MICRO, 0, winMicro.data(), workMicro.data());
        windowFromRing(N_MICRO, HOP / 2, winMicro.data(), workMicroMid.data());
        windowFromRing(N_BASS, 0, winBass.data(), workBass.data());

        runRealFFT(fftSetupLong,  LOG2_LONG,  N_LONG,  workLong.data(),     splitLongRe.data(),  splitLongIm.data(),  zLongRe.data(),     zLongIm.data(),     magLong.data());
        runRealFFT(fftSetupFast,  LOG2_FAST,  N_FAST,  workFast.data(),     splitFastRe.data(),  splitFastIm.data(),  zFastRe.data(),     zFastIm.data(),     magFast.data());
        runRealFFT(fftSetupMicro, LOG2_MICRO, N_MICRO, workMicro.data(),    splitMicroRe.data(), splitMicroIm.data(), zMicroRe.data(),    zMicroIm.data(),    magMicro.data());
        runRealFFT(fftSetupMicro, LOG2_MICRO, N_MICRO, workMicroMid.data(), splitMicroRe.data(), splitMicroIm.data(), zMicroMidRe.data(), zMicroMidIm.data(), magMicroMidScratch.data());
        runRealFFT(fftSetupBass,  LOG2_BASS,  N_BASS,  workBass.data(),     splitBassRe.data(),  splitBassIm.data(),  zBassRe.data(),     zBassIm.data(),     magBass.data());

        {
            float num = 0.0f, den = 1e-7f;
            constexpr float dfFast = static_cast<float>(SR) / static_cast<float>(N_FAST);
            for (int k = 2; k <= N_FAST / 2; ++k) {
                const float m = magFast[static_cast<size_t>(k)];
                num += (static_cast<float>(k) * dfFast) * m; den += m;
            }
            lastBrightness = 0.72f * lastBrightness + 0.28f * std::clamp(std::log2(std::clamp(num / den, 220.0f, 6000.0f) / 450.0f) / 3.2f, 0.0f, 1.0f);
        }

        gLong.interpScaled(magLong.data(), rawMagLong.data(), outFeats, 50.0f, N_HARM_LONG);
        gFast.interpScaled(magFast.data(), rawMagFast.data(), outFeats + N_HARM_LONG * N_BINS, 50.0f, N_HARM_FAST);
        int nLogBase = (N_HARM_LONG + N_HARM_FAST) * N_BINS;
        vvlog1pf(outFeats, outFeats, &nLogBase);

        const bool hasPrev = (frameIdx >= 1);
        const size_t hp = static_cast<size_t>(hasPrev);
        for (int i = 0; i < N_HARM_FLUX * N_BINS; ++i) {
            const size_t iu = static_cast<size_t>(i);
            const float lvF = outFeats[N_HARM_LONG * N_BINS + i];
            const float dF[2] = {0.0f, std::max(0.0f, lvF - prevLogFast[iu])};
            outFeats[(N_HARM_LONG + N_HARM_FAST) * N_BINS + i] = dF[hp];
            prevLogFast[iu] = lvF;

            const float lvL = outFeats[N_BINS + i];
            const float dLs[2] = {0.0f, lvL - prevLogLong[iu]};
            const float dL = dLs[hp];
            outFeats[14 * N_BINS + i] = std::max(0.0f, dL);
            outFeats[17 * N_BINS + i] = std::max(0.0f, -dL);
            prevLogLong[iu] = lvL;
        }

        float sqLo = 0.0f, sqMid = 0.0f, sqHi = 0.0f;
        vDSP_svesq(magLong.data() + 4,  1, &sqLo,  20);
        vDSP_svesq(magLong.data() + 24, 1, &sqMid, 50);
        vDSP_svesq(magLong.data() + 74, 1, &sqHi,  437);
        const float bLo = std::sqrt(0.5f * sqLo + 1e-12f), bMid = std::sqrt(0.5f * sqMid + 1e-12f), bHi = std::sqrt(0.5f * sqHi + 1e-12f);
        const float agcA[2] = {agcAlphaRel, agcAlphaAtt};
        agcEnvLo  += agcA[static_cast<size_t>(bLo  > agcEnvLo)]  * (bLo  - agcEnvLo);
        agcEnvMid += agcA[static_cast<size_t>(bMid > agcEnvMid)] * (bMid - agcEnvMid);
        agcEnvHi  += agcA[static_cast<size_t>(bHi  > agcEnvHi)]  * (bHi  - agcEnvHi);
        const float gLo  = 10.0f * agcEnvLo  / (agcEnvLo  * agcEnvLo  + 0.0050f * 0.0050f);
        const float gMid = 10.0f * agcEnvMid / (agcEnvMid * agcEnvMid + 0.0035f * 0.0035f);
        const float gHi  = 10.0f * agcEnvHi  / (agcEnvHi  * agcEnvHi  + 0.0045f * 0.0045f);

        gLong.applyAgcLogFromRaw(rawMagLong.data(), 0, 5, gLo, gMid, gHi, outFeats + 26 * N_BINS);
        gLong.applyAgcLogFromRaw(rawMagLong.data(), 5, 2, gLo, gMid, gHi, outFeats + 46 * N_BINS);
        gSub2.interpAgcLog(magLong.data(), 0, N_HARM_SUB_ODD, gLo, gMid, gHi, agcSub2Scratch.data());
        {
            const float *L0 = outFeats + 26 * N_BINS, *L1 = outFeats + 27 * N_BINS, *L2 = outFeats + 28 * N_BINS;
            const float *L3 = outFeats + 29 * N_BINS, *L4 = outFeats + 30 * N_BINS, *L5 = outFeats + 46 * N_BINS, *L6 = outFeats + 47 * N_BINS;
            const float *S15 = agcSub2Scratch.data(), *S25 = S15 + N_BINS;
            constexpr float kInv3 = 1.0f / 3.0f;
            for (int b = 0; b < N_BINS; ++b) {
                const float subOdd = (L0[b] + S15[b] + S25[b]) * kInv3;
                const float oddH = (L1[b] + L3[b] + L5[b]) * kInv3, evenH = (L2[b] + L4[b] + L6[b]) * kInv3;
                outFeats[48 * N_BINS + b] = subOdd;
                outFeats[49 * N_BINS + b] = oddH;
                outFeats[50 * N_BINS + b] = oddH - evenH;
                outFeats[51 * N_BINS + b] = 0.35f * L1[b] + 0.30f * L2[b] + 0.20f * L3[b] + 0.15f * L4[b] - 0.45f * subOdd;
            }
        }

        gFast.applyAgcLogFromRaw(rawMagFast.data(), 0, 2, gLo, gMid, gHi, outFeats + 31 * N_BINS);
        gFast.applyAgcLogFromRaw(rawMagFast.data(), 2, 2, gLo, gMid, gHi, outFeats + 36 * N_BINS);
        float* dstAgcMicro = outFeats + 41 * N_BINS;
        gMicro.interpAgcLog(magMicro.data(), 0, N_HARM_MICRO, gLo, gMid, gHi, dstAgcMicro);
        for (int i = 0; i < 2 * N_BINS; ++i) {
            const size_t iu = static_cast<size_t>(i);
            const float cur = dstAgcMicro[i], dm[2] = {0.0f, std::max(0.0f, cur - prevAgcLogMicro[iu])};
            outFeats[44 * N_BINS + i] = dm[hp];
            prevAgcLogMicro[iu] = cur;
        }

        constexpr int nBinsLong = N_LONG / 2 + 1;
        if (frameIdx >= 2) {
            for (int k = 0; k < nBinsLong; ++k) {
                const size_t ku = static_cast<size_t>(k);
                pjLogScratch[ku] = magLong[ku] * (gLo * wLoK[ku] + gMid * wMidK[ku] + gHi * wHiK[ku]);
            }
            int nLogPj = nBinsLong;
            vvlog1pf(pjLogScratch.data(), pjLogScratch.data(), &nLogPj);
            for (int k = 0; k < nBinsLong; ++k) {
                const size_t ku = static_cast<size_t>(k);
                const float invM = 1.0f / (magLong[ku] + 1e-12f), ur = zLongRe[ku] * invM, ui = zLongIm[ku] * invM;
                const float r1 = u1Re[ku], i1 = u1Im[ku], r2 = u2Re[ku], i2 = u2Im[ku];
                const float pr = r1 * r2 + i1 * i2, pi = i1 * r2 - r1 * i2;
                const float cosAcc = ur * (r1 * pr - i1 * pi) + ui * (r1 * pi + i1 * pr);
                pjBin[ku] = pjLogScratch[ku] * std::clamp(0.5f * (1.0f - cosAcc), 0.0f, 1.0f);
                u2Re[ku] = r1; u2Im[ku] = i1; u1Re[ku] = ur; u1Im[ku] = ui;
            }
        } else {
            for (int k = 0; k < nBinsLong; ++k) {
                const size_t ku = static_cast<size_t>(k);
                const float invM = 1.0f / (magLong[ku] + 1e-12f);
                pjBin[ku] = 0.0f;
                u2Re[ku] = u1Re[ku]; u2Im[ku] = u1Im[ku];
                u1Re[ku] = zLongRe[ku] * invM; u1Im[ku] = zLongIm[ku] * invM;
            }
        }
        gLong.interpSlice(pjBin.data(), outFeats + 20 * N_BINS, 1, N_HARM_FLUX);

        stepInstFreq(zLongRe.data(), zLongIm.data(), prevZRe.data(), prevZIm.data(), wLongK.data(), fLongK.data(), fIfLong.data(), nBinsLong, hasPrev);
        for (int h = 0; h < N_HARM_FLUX; ++h) {
            const int lBase = (1 + h) * N_BINS, tBase = h * N_BINS;
            for (int b = 0; b < N_BINS; ++b) {
                const size_t i0 = static_cast<size_t>(gLong.idx0[static_cast<size_t>(lBase + b)]);
                const float fPk = fIfLong[i0 + static_cast<size_t>(!(magLong[i0] >= magLong[i0 + 1]))];
                const size_t tu = static_cast<size_t>(tBase + b);
                fPkLong[tu] = fPk;
                const float z = (fPk - fTarget3[tu]) * invDfSemi3[tu];
                gaussScratch[tu] = -0.5f * z * z;
            }
        }
        int nGauss = N_HARM_FLUX * N_BINS;
        vvexpf(gaussScratch.data(), gaussScratch.data(), &nGauss);
        for (int h = 0; h < N_HARM_FLUX; ++h) {
            const float* logL = outFeats + (27 + h) * N_BINS;
            float* dstIf = outFeats + (23 + h) * N_BINS;
            for (int b = 0; b < N_BINS; ++b) dstIf[b] = gaussScratch[static_cast<size_t>(h * N_BINS + b)] * logL[b] * gLong.valid[static_cast<size_t>((1 + h) * N_BINS + b)];
        }

        float* dstAgcBass = outFeats + 52 * N_BINS;
        gBass.interpAgcLog(magBass.data(), 0, N_HARM_BASS, gLo, gMid, gHi, dstAgcBass);
        stepInstFreq(zBassRe.data(), zBassIm.data(), prevZBassRe.data(), prevZBassIm.data(), wBassK.data(), fBassK.data(), fIfBass.data(), N_BASS_IF_BINS, hasPrev);
        for (int b = 0; b < N_BINS; ++b) {
            const size_t bu = static_cast<size_t>(b);
            const float cur = dstAgcBass[b], db[2] = {0.0f, std::max(0.0f, cur - prevAgcLogBass[bu])};
            outFeats[54 * N_BINS + b] = db[hp];
            prevAgcLogBass[bu] = cur;
            const size_t i0 = static_cast<size_t>(gBass.idx0[bu]);
            const float fPkB = fIfBass[i0 + static_cast<size_t>(!(magBass[i0] >= magBass[i0 + 1]))];
            const float z = (fPkB - fTarget3[bu]) * invDfSemi3[bu];
            gaussBassScratch[bu] = -0.5f * z * z;
        }
        int nGaussB = N_BINS;
        vvexpf(gaussBassScratch.data(), gaussBassScratch.data(), &nGaussB);
        {
            const float *L1 = outFeats + 27 * N_BINS, *L2 = outFeats + 28 * N_BINS, *L3 = outFeats + 29 * N_BINS;
            const float *L4 = outFeats + 30 * N_BINS, *L5 = outFeats + 46 * N_BINS, *L6 = outFeats + 47 * N_BINS;
            constexpr float kInv3 = 1.0f / 3.0f;
            for (int b = 0; b < N_BINS; ++b) {
                const size_t bu = static_cast<size_t>(b);
                outFeats[55 * N_BINS + b] = gaussBassScratch[bu] * dstAgcBass[b] * gBass.valid[bu];
                const float fp1 = fPkLong[bu], fp2 = fPkLong[N_BINS + bu], fp3 = fPkLong[2 * N_BINS + bu], invDf = invDfSemi1[bu];
                const float g2 = std::clamp(std::min(L1[b], L2[b]) * 0.5f, 0.0f, 1.0f), g3 = std::clamp(std::min(L1[b], L3[b]) * 0.5f, 0.0f, 1.0f);
                const float v1 = gLong.valid[N_BINS + bu], v2 = gLong.valid[2 * N_BINS + bu], v3 = gLong.valid[3 * N_BINS + bu];
                outFeats[56 * N_BINS + b] = std::tanh((fp2 * 0.5f - fp1) * invDf * 4.0f) * g2 * v1 * v2;
                outFeats[57 * N_BINS + b] = std::tanh((fp3 * kInv3 - fp1) * invDf * 4.0f) * g3 * v1 * v3;
                outFeats[58 * N_BINS + b] = 0.5f * (L3[b] + L4[b]) - 0.5f * (L1[b] + L2[b]);
                outFeats[59 * N_BINS + b] = 0.5f * (L5[b] + L6[b]) - 0.5f * (L2[b] + L3[b]);
            }
        }

        runPcen(rawMagLong.data() + N_BINS, pcenM.data(), 0.07f, outFeats + 33 * N_BINS);
        runPcen(rawMagFast.data(), pcenFastM.data(), 0.14f, outFeats + 38 * N_BINS);

        rlsLong.step(zLongRe.data(), zLongIm.data(), rlsBinLong.data(), 0.45f);
        rlsFast.step(zFastRe.data(), zFastIm.data(), rlsBinFast.data(), 0.45f);
        rlsMicro.step(zMicroRe.data(), zMicroIm.data(), rlsBinMicro.data(), 0.45f);
        rlsBass.step(zBassRe.data(), zBassIm.data(), rlsBinBass.data(), 0.45f);
        rlsSubMicro.step(zMicroMidRe.data(), zMicroMidIm.data(), rlsBinSubA.data(), 0.65f);
        rlsSubMicro.step(zMicroRe.data(), zMicroIm.data(), rlsBinSubB.data(), 0.65f);
        for (size_t k = 0; k < N_MICRO / 2 + 1; ++k) rlsBinSubA[k] = std::max(rlsBinSubA[k], rlsBinSubB[k]);
        gLong.interpSlice(rlsBinLong.data(),   outFeats + 60 * N_BINS, 1, 3);
        gFast.interpSlice(rlsBinFast.data(),   outFeats + 63 * N_BINS, 0, 3);
        gMicro.interpSlice(rlsBinMicro.data(), outFeats + 66 * N_BINS, 0, 3);
        gBass.interpSlice(rlsBinBass.data(),   outFeats + 69 * N_BINS, 0, 1);
        gMicro.interpSlice(rlsBinSubA.data(),  outFeats + 70 * N_BINS, 0, 2);
        ++frameIdx;
    }

private:
    static void computeSubbandW(double f, float& wLo, float& wMid, float& wHi) {
        const double u1 = 0.5 * (1.0 - std::cos(M_PI * std::clamp((f - 210.0) / 120.0, 0.0, 1.0)));
        const double u2 = 0.5 * (1.0 - std::cos(M_PI * std::clamp((f - 680.0) / 340.0, 0.0, 1.0)));
        wLo = static_cast<float>(1.0 - u1);
        wMid = static_cast<float>(u1 - u2);
        wHi = static_cast<float>(u2);
    }

    static void buildAsymWindow(float* out, int n, int rightTaper) {
        const int leftLen = n - rightTaper;
        double sumHannSq = 0.0, sumWinSq = 0.0;
        std::array<double, N_BASS> tmp{};
        for (int i = 0; i < leftLen; ++i) tmp[static_cast<size_t>(i)] = 0.5 * (1.0 - std::cos(M_PI * static_cast<double>(i) / static_cast<double>(std::max(1, leftLen - 1))));
        for (int i = 0; i < rightTaper; ++i) tmp[static_cast<size_t>(leftLen + i)] = 0.5 * (1.0 + std::cos(M_PI * static_cast<double>(i + 1) / static_cast<double>(rightTaper)));
        for (int i = 0; i < n; ++i) {
            const double hann = 0.5 * (1.0 - std::cos(2.0 * M_PI * static_cast<double>(i) / static_cast<double>(n - 1)));
            sumHannSq += hann * hann;
            sumWinSq += tmp[static_cast<size_t>(i)] * tmp[static_cast<size_t>(i)];
        }
        const double scale = std::sqrt((sumHannSq / static_cast<double>(n)) / (sumWinSq / static_cast<double>(n) + 1e-12));
        for (int i = 0; i < n; ++i) out[i] = static_cast<float>(tmp[static_cast<size_t>(i)] * scale);
    }

    template <int NH>
    struct HarmGrid {
        std::array<int, NH * N_BINS> idx0{};
        std::array<float, NH * N_BINS> frac{}, valid{}, wLo{}, wMid{}, wHi{};

        void init(const std::array<double, N_BINS>& freqs, const float* harms, int nFFT) {
            const float scale = static_cast<float>(nFFT) / static_cast<float>(SR);
            const int maxBin = nFFT / 2;
            for (int h = 0; h < NH; ++h) {
                for (int b = 0; b < N_BINS; ++b) {
                    const float coord = static_cast<float>(freqs[static_cast<size_t>(b)]) * harms[h] * scale;
                    const float clamped = std::clamp(coord, 0.0f, static_cast<float>(maxBin - 2));
                    const int i0 = static_cast<int>(std::floor(clamped));
                    const size_t flat = static_cast<size_t>(h * N_BINS + b);
                    idx0[flat] = i0;
                    frac[flat] = clamped - static_cast<float>(i0);
                    valid[flat] = static_cast<float>((coord >= 1.0f) && (coord < static_cast<float>(maxBin - 1)));
                    computeSubbandW(freqs[static_cast<size_t>(b)] * static_cast<double>(harms[h]), wLo[flat], wMid[flat], wHi[flat]);
                }
            }
        }

        void interpScaled(const float* mag, float* rawOut, float* dst, float scale, int countH) const {
            const int total = countH * N_BINS;
            for (int i = 0; i < total; ++i) {
                const size_t iu = static_cast<size_t>(i);
                const int i0 = idx0[iu];
                const float f = frac[iu], m = ((1.0f - f) * mag[i0] + f * mag[i0 + 1]) * valid[iu];
                rawOut[iu] = m; dst[i] = scale * m;
            }
        }

        void interpSlice(const float* spec, float* dst, int hStart, int countH) const {
            const int off = hStart * N_BINS, total = countH * N_BINS;
            for (int i = 0; i < total; ++i) {
                const size_t iu = static_cast<size_t>(off + i);
                const int i0 = idx0[iu];
                const float f = frac[iu];
                dst[i] = ((1.0f - f) * spec[i0] + f * spec[i0 + 1]) * valid[iu];
            }
        }

        void applyAgcLogFromRaw(const float* rawIn, int hStart, int countH, float gLo, float gMid, float gHi, float* dst) const {
            const int off = hStart * N_BINS;
            int nCnt = countH * N_BINS;
            for (int i = 0; i < nCnt; ++i) {
                const size_t iu = static_cast<size_t>(off + i);
                dst[i] = rawIn[iu] * (gLo * wLo[iu] + gMid * wMid[iu] + gHi * wHi[iu]);
            }
            vvlog1pf(dst, dst, &nCnt);
        }

        void interpAgcLog(const float* mag, int hStart, int countH, float gLo, float gMid, float gHi, float* dst) const {
            const int off = hStart * N_BINS;
            int nCnt = countH * N_BINS;
            for (int i = 0; i < nCnt; ++i) {
                const size_t iu = static_cast<size_t>(off + i);
                const int i0 = idx0[iu];
                const float f = frac[iu], m = ((1.0f - f) * mag[i0] + f * mag[i0 + 1]) * valid[iu];
                dst[i] = m * (gLo * wLo[iu] + gMid * wMid[iu] + gHi * wHi[iu]);
            }
            vvlog1pf(dst, dst, &nCnt);
        }
    };

    template <int K>
    struct ComplexRlsState {
        std::array<float, K> r1Re{}, r1Im{}, r0{}, prevRe{}, prevIm{};
        bool hasPrev{false};

        void reset() { r1Re.fill(0.f); r1Im.fill(0.f); r0.fill(0.f); prevRe.fill(0.f); prevIm.fill(0.f); hasPrev = false; }

        void step(const float* __restrict__ zRe, const float* __restrict__ zIm, float* __restrict__ outNorm, float lam) {
            if (!hasPrev) {
                std::fill(outNorm, outNorm + K, 0.0f);
                std::copy(zRe, zRe + K, prevRe.data());
                std::copy(zIm, zIm + K, prevIm.data());
                hasPrev = true;
                return;
            }
            const float oneMinusLam = 1.0f - lam;
            constexpr float kRmax = 1.02f, kRmaxSq = kRmax * kRmax;
            for (int k = 0; k < K; ++k) {
                const size_t ku = static_cast<size_t>(k);
                const float zr = zRe[k], zi = zIm[k], pr = prevRe[ku], pi = prevIm[ku], cR0 = r0[ku];
                const float invR0 = 1.0f / (cR0 + 1e-7f);
                float ar = r1Re[ku] * invR0, ai = r1Im[ku] * invR0;
                const float aSq = ar * ar + ai * ai;
                if (aSq > kRmaxSq) { const float sc = kRmax / std::sqrt(aSq + 1e-12f); ar *= sc; ai *= sc; }
                const float zhr = ar * pr - ai * pi, zhi = ar * pi + ai * pr, er = zr - zhr, ei = zi - zhi;
                const float proj = (er * zhr + ei * zhi) / (std::sqrt(zhr * zhr + zhi * zhi) + 1e-8f);
                const float orthSq = std::max(0.0f, (er * er + ei * ei) - proj * proj), posP = std::max(0.0f, proj);
                outNorm[k] = std::log1p(std::sqrt(orthSq + posP * posP + 1e-12f) / (std::sqrt(cR0 + 1e-7f) + 1e-3f));
                r1Re[ku] = lam * r1Re[ku] + oneMinusLam * (zr * pr + zi * pi);
                r1Im[ku] = lam * r1Im[ku] + oneMinusLam * (zi * pr - zr * pi);
                r0[ku] = lam * cR0 + oneMinusLam * (pr * pr + pi * pi);
                prevRe[ku] = zr; prevIm[ku] = zi;
            }
        }
    };

    void windowFromRing(int n, int lagSamples, const float* win, float* dst) const {
        const int start = (ringWrite - n - lagSamples) & (N_BASS - 1), tail = std::min(n, N_BASS - start);
        if (tail > 0) vDSP_vmul(ring.data() + start, 1, win, 1, dst, 1, static_cast<vDSP_Length>(tail));
        if (tail < n) vDSP_vmul(ring.data(), 1, win + tail, 1, dst + tail, 1, static_cast<vDSP_Length>(n - tail));
    }

    void stepInstFreq(const float* zRe, const float* zIm, float* prevRe, float* prevIm,
                      const double* wK, const float* fK, float* fIfOut, int nBins, bool hasPrev) {
        if (hasPrev) {
            constexpr double kInvTwoPiHop = static_cast<double>(SR) / (2.0 * M_PI * static_cast<double>(HOP));
            constexpr double kTwoPi = 2.0 * M_PI, kInvTwoPi = 1.0 / kTwoPi;
            for (int k = 0; k < nBins; ++k) {
                const double zr1 = zRe[k], zi1 = zIm[k], zr0 = prevRe[k], zi0 = prevIm[k];
                ifProdRe[static_cast<size_t>(k)] = zr1 * zr0 + zi1 * zi0;
                ifProdIm[static_cast<size_t>(k)] = zi1 * zr0 - zr1 * zi0;
            }
            vvatan2(ifAngBuf.data(), ifProdIm.data(), ifProdRe.data(), &nBins);
            for (int k = 0; k < nBins; ++k) {
                const double x = ifAngBuf[static_cast<size_t>(k)] - wK[k] + M_PI;
                fIfOut[k] = static_cast<float>(static_cast<double>(fK[k]) + ((x - kTwoPi * std::floor(x * kInvTwoPi)) - M_PI) * kInvTwoPiHop);
            }
        } else {
            std::copy(fK, fK + nBins, fIfOut);
        }
        std::copy(zRe, zRe + nBins, prevRe);
        std::copy(zIm, zIm + nBins, prevIm);
    }

    void runPcen(const float* rawMag, float* stateM, float alpha, float* dst) {
        constexpr int nPcen = 3 * N_BINS;
        const float keep = 1.0f - alpha;
        for (int i = 0; i < nPcen; ++i) {
            const float sm = keep * stateM[i] + alpha * rawMag[i];
            stateM[i] = sm;
            pcenScratchA[static_cast<size_t>(i)] = 1e-3f + sm;
        }
        int cnt = nPcen;
        vvsqrtf(pcenScratchA.data(), pcenScratchA.data(), &cnt);
        vvsqrtf(pcenScratchB.data(), pcenScratchA.data(), &cnt);
        for (int i = 0; i < nPcen; ++i) dst[i] = rawMag[i] / (pcenScratchA[static_cast<size_t>(i)] * pcenScratchB[static_cast<size_t>(i)]) + 2.0f;
        vvsqrtf(dst, dst, &cnt);
        constexpr float kNegSqrt2 = -1.4142135623730951f;
        vDSP_vsadd(dst, 1, &kNegSqrt2, dst, 1, static_cast<vDSP_Length>(nPcen));
    }

    static void runRealFFT(FFTSetup setup, int log2N, int N, const float* timeBuf,
                           float* reBuf, float* imBuf, float* zReOut, float* zImOut, float* magOut) {
        DSPSplitComplex split{reBuf, imBuf};
        vDSP_ctoz(reinterpret_cast<const DSPComplex*>(timeBuf), 2, &split, 1, static_cast<vDSP_Length>(N / 2));
        vDSP_fft_zrip(setup, &split, 1, static_cast<vDSP_Length>(log2N), FFT_FORWARD);
        const float scale = 1.0f / static_cast<float>(N);
        zReOut[0] = reBuf[0] * scale;     zImOut[0] = 0.0f;     magOut[0] = std::abs(zReOut[0]);
        zReOut[N / 2] = imBuf[0] * scale; zImOut[N / 2] = 0.0f; magOut[N / 2] = std::abs(zReOut[N / 2]);
        const vDSP_Length inner = static_cast<vDSP_Length>(N / 2 - 1);
        vDSP_vsmul(reBuf + 1, 1, &scale, zReOut + 1, 1, inner);
        vDSP_vsmul(imBuf + 1, 1, &scale, zImOut + 1, 1, inner);
        DSPSplitComplex zSplit{zReOut + 1, zImOut + 1};
        vDSP_zvabs(&zSplit, 1, magOut + 1, 1, inner);
    }

    FFTSetup fftSetupBass{nullptr}, fftSetupLong{nullptr}, fftSetupFast{nullptr}, fftSetupMicro{nullptr};
    std::array<float, N_BASS> ring{}, winBass{}, workBass{};
    int ringWrite{0}, frameIdx{0};
    std::array<float, N_LONG> winLong{}, workLong{};
    std::array<float, N_FAST> winFast{}, workFast{};
    std::array<float, N_MICRO> winMicro{}, workMicro{}, workMicroMid{};
    std::array<float, N_BASS / 2> splitBassRe{}, splitBassIm{};
    std::array<float, N_LONG / 2> splitLongRe{}, splitLongIm{};
    std::array<float, N_FAST / 2> splitFastRe{}, splitFastIm{};
    std::array<float, N_MICRO / 2> splitMicroRe{}, splitMicroIm{};
    std::array<float, N_BASS / 2 + 1> zBassRe{}, zBassIm{}, magBass{};
    std::array<float, N_BASS_IF_BINS> prevZBassRe{}, prevZBassIm{}, fIfBass{}, fBassK{}, rlsBinBass{};
    std::array<double, N_BASS_IF_BINS> wBassK{};
    std::array<float, N_LONG / 2 + 1> zLongRe{}, zLongIm{}, prevZRe{}, prevZIm{}, magLong{}, rlsBinLong{};
    std::array<float, N_LONG / 2 + 1> u1Re{}, u1Im{}, u2Re{}, u2Im{}, pjBin{}, pjLogScratch{}, fIfLong{}, fLongK{}, wLoK{}, wMidK{}, wHiK{};
    std::array<double, N_LONG / 2 + 1> ifProdRe{}, ifProdIm{}, ifAngBuf{}, wLongK{};
    std::array<float, N_FAST / 2 + 1> magFast{}, zFastRe{}, zFastIm{}, rlsBinFast{};
    std::array<float, N_MICRO / 2 + 1> magMicro{}, zMicroRe{}, zMicroIm{}, zMicroMidRe{}, zMicroMidIm{}, magMicroMidScratch{}, rlsBinMicro{}, rlsBinSubA{}, rlsBinSubB{};
    ComplexRlsState<N_LONG / 2 + 1> rlsLong{};
    ComplexRlsState<N_FAST / 2 + 1> rlsFast{};
    ComplexRlsState<N_MICRO / 2 + 1> rlsMicro{}, rlsSubMicro{};
    ComplexRlsState<N_BASS_IF_BINS> rlsBass{};
    HarmGrid<N_HARM_LONG> gLong{};
    HarmGrid<N_HARM_SUB_ODD> gSub2{};
    HarmGrid<N_HARM_FAST> gFast{};
    HarmGrid<N_HARM_MICRO> gMicro{};
    HarmGrid<N_HARM_BASS> gBass{};
    std::array<float, N_HARM_SUB_ODD * N_BINS> agcSub2Scratch{};
    std::array<float, N_HARM_FLUX * N_BINS> fTarget3{}, invDfSemi3{}, fPkLong{}, gaussScratch{}, prevLogFast{}, prevLogLong{}, pcenM{}, pcenFastM{}, pcenScratchA{}, pcenScratchB{};
    std::array<float, N_BINS> invDfSemi1{}, gaussBassScratch{}, prevAgcLogBass{};
    std::array<float, 2 * N_BINS> prevAgcLogMicro{};
    std::array<float, N_HARM_LONG * N_BINS> rawMagLong{};
    std::array<float, N_HARM_FAST * N_BINS> rawMagFast{};
    float agcAlphaAtt{0.3834824f}, agcAlphaRel{0.0164484f}, agcEnvLo{0.0f}, agcEnvMid{0.0f}, agcEnvHi{0.0f}, lastBrightness{0.5f};
};

}  // namespace fretmidi

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace fretmidi {

class SynthBleedCanceller {
public:
    static constexpr int kRingSize = 32768, kRingMask = kRingSize - 1;
    static constexpr int kMaxFilterLen = 768, kMaxPreCursor = 384, kMaxNlFilterLen = 256;
    static constexpr int kTailDecim = 4, kTailRingSize = 16384, kTailRingMask = kTailRingSize - 1, kMaxTailLen = 384;
    static constexpr int kMdfBlock = 128, kMdfFft = 256, kMdfBins = 129, kMaxMdfParts = 20;
    static constexpr int kDecimFactor = 8, kDecRingSize = 4096, kDecRingMask = kDecRingSize - 1;
    static constexpr int kCorrWindowDec = 256, kCorrUpdateDec = 48, kMaxCoarseBins = 1280, kNumBands = 4;

    SynthBleedCanceller() { prepare(48000.0); }

    void prepare(double sampleRate) {
        sr = std::max(8000.0, sampleRate);
        invSr = 1.0f / static_cast<float>(sr);
        constexpr double kPi = 3.14159265358979323846;
        const double w0 = 2.0 * kPi * std::min(70.0, sr * 0.20) / sr;
        const double cosw = std::cos(w0), alpha = std::sin(w0) / 1.4142135623730951, a0 = 1.0 + alpha;
        hpfB0 = hpfB2 = static_cast<float>(((1.0 + cosw) * 0.5) / a0);
        hpfB1 = static_cast<float>((-(1.0 + cosw)) / a0);
        hpfA1 = static_cast<float>((-2.0 * cosw) / a0);
        hpfA2 = static_cast<float>((1.0 - alpha) / a0);

        activePreCursor = std::clamp(static_cast<int>(std::lround(0.0042 * sr)), 48, kMaxPreCursor);
        activeFilterLen = std::min(kMaxFilterLen, (std::clamp(static_cast<int>(std::lround(0.0095 * sr)), 384, kMaxFilterLen) + 3) & ~3);
        activeNlLen   = std::clamp(static_cast<int>(std::lround(0.0040 * sr)), 96, std::min(kMaxNlFilterLen, activeFilterLen));
        activeTailLen = std::clamp(static_cast<int>(std::lround(0.068 * sr / kTailDecim)), 192, kMaxTailLen);
        activeMdfParts = std::clamp(static_cast<int>(std::lround(0.175 * sr / (kTailDecim * kMdfBlock))), 8, kMaxMdfParts);
        initMdfFftTables();

        tailAaAlpha = static_cast<float>(1.0 - std::exp(-2.0 * kPi * std::min(sr * 0.105, 7200.0) / sr));
        constexpr double kBandHz[3] = {320.0, 1200.0, 3500.0};
        for (size_t b = 0; b < 3; ++b) bandAlpha[b] = static_cast<float>(1.0 - std::exp(-2.0 * kPi * std::min(kBandHz[b], sr * 0.40) / sr));

        minLagDec = std::max(2, static_cast<int>(std::floor(0.002 * sr / kDecimFactor)));
        maxLagDec = std::clamp(static_cast<int>(std::floor(0.200 * sr / kDecimFactor)), minLagDec + 16, std::min(kMaxCoarseBins * 2 - 4, kDecRingSize - kCorrWindowDec - 16));
        maxDelaySamples = std::min(kRingSize - (activeFilterLen + activeTailLen * kTailDecim + 128), maxLagDec * kDecimFactor);

        fastEnvAlpha = 1.0f - std::exp(-invSr / 0.0025f); slowEnvAlpha = 1.0f - std::exp(-invSr / 0.040f);
        nccAlpha = 1.0f - std::exp(-invSr / 0.032f);      roomEnvAtt = 1.0f - std::exp(-invSr / 0.006f);
        roomEnvRel = 1.0f - std::exp(-invSr / 0.220f);    erleAlpha = 1.0f - std::exp(-invSr / 0.065f);
        erleIdleDecay = std::exp(-invSr / 0.042f);        coupDownAlpha = 1.0f - std::exp(-invSr / 0.0052f);
        coupUpAlpha = 1.0f - std::exp(-invSr / 0.0115f);  resAttAlpha = 1.0f - std::exp(-invSr / 0.0010f);
        resRelAlpha = 1.0f - std::exp(-invSr / 0.022f);   wLeakDirect = std::exp(-invSr / 2.2f);
        wLeakTail = std::exp(-(invSr * static_cast<float>(kTailDecim)) / 0.16f);

        dtdHangoverMax = std::max(64, static_cast<int>(0.045 * sr));
        dtdEscapeSamples = std::max(512, static_cast<int>(0.120 * sr));
        poorErleResetSamples = std::max(4096, static_cast<int>(1.10 * sr));
        divResetSamples = std::max(512, static_cast<int>(0.095 * sr));
        reset();
    }

    void reset() {
        micHpfZ1 = micHpfZ2 = refLHpfZ1 = refLHpfZ2 = refRHpfZ1 = refRHpfZ2 = nlEvenDc = 0.0f;
        refRingM.fill(0.0f); refRingS.fill(0.0f); refRingOdd.fill(0.0f); refRingEven.fill(0.0f);
        refWritePos = 0; totalRefSamples = totalMicSamples = 0;
        tailRefRingM.fill(0.0f); tailRefRingS.fill(0.0f);
        tailAaM1 = tailAaM2 = tailAaS1 = tailAaS2 = tailErrAa1 = tailErrAa2 = lastTailPred = prevTailPred = 0.0f;
        wTailM.fill(0.0f); wTailS.fill(0.0f);
        resetMdfState();
        wRevM.fill(0.0f); wRevS.fill(0.0f); wNlOdd.fill(0.0f); wNlEven.fill(0.0f);
        xWindowEnergyM = xWindowEnergyS = 0.0f; energyRefreshCtr = 0;
        decMicRing.fill(0.0f); decMicEnvRing.fill(0.0f); decRefLRing.fill(0.0f); decRefRRing.fill(0.0f);
        decRefLEnvRing.fill(0.0f); decRefREnvRing.fill(0.0f);
        decMicWritePos = decRefWritePos = decMicPhase = decRefPhase = decSinceCorr = scannedCoarseBins = 0;
        decMicTotal = decRefTotal = 0;
        decAccMic = decAccMicAbs = decAccRefL = decAccRefR = decAccRefLAbs = decAccRefRAbs = 0.0f;
        prevDecMic = prevDecRefL = prevDecRefR = prevDecMicD1 = prevDecRefLD1 = prevDecRefRD1 = 0.0f;
        smoothCoarseScore.fill(0.0f);
        coarseDelay = pendingLagStreak = 0; pendingLagSamples = -1; delayLocked = false;
        micFastSq = micSlowSq = refSlowSq = refDelFastSq = refRoomSq = echoFastSq = echoSlowSq = errFastSq = errSlowSq = 0.0f;
        nccEchoDot = nccDotM = nccDotS = nccMicE = nccEchoE = nccRefME = nccRefSE = 0.0f;
        nccEnvDot = nccEnvMic = nccEnvRef = nccEnvMicSq = nccEnvRefSq = 0.0f;
        dtdContinuousCtr = poorErleCtr = divGuardCtr = bleedOnlyHoldSamples = dtdHangover = 0;
        errLpState.fill(0.0f); echoLpState.fill(0.0f);
        errBandFastSq.fill(0.0f); echoBandSlowSq.fill(0.0f); echoBandRoomSq.fill(0.0f); bandResGain.fill(1.0f);
        postResOutSq = estCoupling = subWetGain = lastErleDb = predictedBleedRms = 0.0f;
        resGain = 1.0f;
        couplingLearned = dtdActive = likelyBleedOnly = false;
    }

    void setEnabled(bool en) { if (en != enabled) { enabled = en; if (enabled) reset(); } }
    bool isEnabled() const { return enabled; }
    void setVocalMode(bool v) { vocalMode = v; }
    void setAggressiveness(float amt01) { aggressiveness = std::clamp(amt01, 0.0f, 1.0f); }

    void processMicBlock(float* micInOut, int numSamples) {
        if (!enabled || !micInOut || numSamples <= 0) return;
        if (const int64_t skew = totalMicSamples - totalRefSamples; skew > kRingSize / 4 || skew < -kRingSize / 4) {
            totalMicSamples = totalRefSamples; decMicTotal = decRefTotal; decMicWritePos = decRefWritePos; energyRefreshCtr = 0;
        }
        for (int i = 0; i < numSamples; ++i) {
            const int unreadAhead = static_cast<int>(std::max<int64_t>(0, (totalMicSamples + 1) - totalRefSamples));
            micInOut[i] = processMicSample(micInOut[i], static_cast<int>(totalMicSamples & kRingMask), unreadAhead);
        }
    }

    void pushSynthReference(const float* synthRefL, const float* synthRefR, int numSamples) {
        if (!enabled || numSamples <= 0) return;
        const float zero = 0.0f;
        const int sL = static_cast<int>(synthRefL != nullptr), sR = static_cast<int>(synthRefR != nullptr), stepR = sR + (1 - sR) * sL;
        const float* pL = synthRefL; if (!pL) pL = &zero;
        const float* pR = synthRefR; if (!pR) pR = pL;
        for (int i = 0; i < numSamples; ++i) pushRefSampleStereo(pL[i * sL], pR[i * stepR]);
    }

    float getLastEchoReductionDb() const { return static_cast<float>(enabled) * lastErleDb; }
    bool isDelayLocked() const { return enabled && delayLocked; }

    float getBleedGateFloorRms() const {
        if (!enabled || (!delayLocked && !couplingLearned)) return 0.0f;
        static constexpr float kMult[2][2] = {{0.16f, 0.34f}, {0.10f, 0.28f}}, kCap[2][2] = {{0.012f, 0.018f}, {0.016f, 0.024f}};
        const size_t vm = static_cast<size_t>(vocalMode), bo = static_cast<size_t>(likelyBleedOnly);
        float out = std::min(predictedBleedRms * kMult[vm][bo], kCap[vm][bo]);
        if (likelyBleedOnly && bleedOnlyHoldSamples >= static_cast<int>(0.14f * static_cast<float>(sr)))
            out = std::max(out, std::min(0.052f, std::sqrt(postResOutSq) * 1.45f));
        return out;
    }

private:
    static inline float flush18(float x) noexcept { return x * static_cast<float>(std::abs(x) >= 1e-18f); }
    static inline void asymSmooth(float& cur, float tgt, float up, float dn) noexcept { cur += (dn + (up - dn) * static_cast<float>(tgt > cur)) * (tgt - cur); }

    template <size_t N>
    static inline void scalePair(std::array<float, N>& a, std::array<float, N>& b, int len, float g, float lim) noexcept {
        for (int j = 0; j < len; ++j) {
            const size_t ju = static_cast<size_t>(j);
            a[ju] = std::clamp(a[ju] * g, -lim, lim);
            b[ju] = std::clamp(b[ju] * g, -lim, lim);
        }
    }

    inline float runHpf(float x, float& z1, float& z2) const noexcept {
        const float y = hpfB0 * x + z1;
        z1 = flush18(hpfB1 * x - hpfA1 * y + z2);
        z2 = flush18(hpfB2 * x - hpfA2 * y);
        return y;
    }

    inline void split4Band(float x, std::array<float, 3>& st, float out[4]) const noexcept {
        for (size_t k = 0; k < 3; ++k) st[k] += bandAlpha[k] * (x - st[k]);
        out[0] = st[0]; out[1] = st[1] - st[0]; out[2] = st[2] - st[1]; out[3] = x - st[2];
    }

    template <size_t N>
    static inline void stepDualNlms(int len, float leak, float stepA, float stepB, float lim, const float* xA, const float* xB,
                                    std::array<float, N>& wA, std::array<float, N>& wB) noexcept {
        for (int j = 0; j < len; ++j) {
            const size_t ju = static_cast<size_t>(j);
            wA[ju] = flush18(std::clamp(leak * wA[ju] + stepA * xA[j], -lim, lim));
            wB[ju] = flush18(std::clamp(leak * wB[ju] + stepB * xB[j], -lim, lim));
        }
    }

    inline void pushRefSampleStereo(float rawL, float rawR) {
        const float rL = runHpf(rawL, refLHpfZ1, refLHpfZ2), rR = runHpf(rawR, refRHpfZ1, refRHpfZ2);
        const float rM = 0.5f * (rL + rR), rS = 0.5f * (rL - rR);
        const size_t wu = static_cast<size_t>(refWritePos), wu2 = wu + kRingSize;
        refRingM[wu] = refRingM[wu2] = rM;
        refRingS[wu] = refRingS[wu2] = rS;

        const float rawEv = rM * rM + 0.65f * rM * std::abs(rM);
        nlEvenDc += 0.004f * (rawEv - nlEvenDc);
        refRingOdd[wu] = refRingOdd[wu2] = std::tanh(2.2f * rM) - 1.92f * rM;
        refRingEven[wu] = refRingEven[wu2] = rawEv - nlEvenDc - 0.16f * rM;
        refSlowSq += slowEnvAlpha * ((rM * rM + rS * rS) - refSlowSq);

        tailAaM1 += tailAaAlpha * (rM - tailAaM1); tailAaM2 += tailAaAlpha * (tailAaM1 - tailAaM2);
        tailAaS1 += tailAaAlpha * (rS - tailAaS1); tailAaS2 += tailAaAlpha * (tailAaS1 - tailAaS2);
        if ((refWritePos & (kTailDecim - 1)) == (kTailDecim - 1)) {
            const size_t tu = static_cast<size_t>((refWritePos >> 2) & kTailRingMask);
            tailRefRingM[tu] = tailRefRingM[tu + kTailRingSize] = tailAaM2;
            tailRefRingS[tu] = tailRefRingS[tu + kTailRingSize] = tailAaS2;
        }

        decAccRefL += rL; decAccRefR += rR;
        decAccRefLAbs += std::abs(rL); decAccRefRAbs += std::abs(rR);
        if (++decRefPhase >= kDecimFactor) {
            constexpr float invD = 1.0f / static_cast<float>(kDecimFactor);
            const float avgL = decAccRefL * invD, avgR = decAccRefR * invD;
            const float d1L = avgL - 0.90f * prevDecRefL, d1R = avgR - 0.90f * prevDecRefR;
            const size_t du = static_cast<size_t>(decRefWritePos);
            decRefLRing[du] = d1L - 0.90f * prevDecRefLD1; decRefRRing[du] = d1R - 0.90f * prevDecRefRD1;
            prevDecRefL = avgL; prevDecRefR = avgR; prevDecRefLD1 = d1L; prevDecRefRD1 = d1R;
            decRefLEnvRing[du] = decAccRefLAbs * invD; decRefREnvRing[du] = decAccRefRAbs * invD;
            decRefWritePos = (decRefWritePos + 1) & kDecRingMask;
            ++decRefTotal;
            decAccRefL = decAccRefR = decAccRefLAbs = decAccRefRAbs = 0.0f;
            decRefPhase = 0;
        }
        refWritePos = (refWritePos + 1) & kRingMask;
        ++totalRefSamples;
    }

    void shiftWeights(int deltaSamples) {
        if (deltaSamples == 0) return;
        const int ad = std::abs(deltaSamples);
        if (ad >= activeFilterLen) {
            wRevM.fill(0.0f); wRevS.fill(0.0f); wNlOdd.fill(0.0f); wNlEven.fill(0.0f); wTailM.fill(0.0f); wTailS.fill(0.0f);
            resetMdfState();
            couplingLearned = dtdActive = false; estCoupling = 0.0f;
            dtdHangover = dtdContinuousCtr = poorErleCtr = 0;
            return;
        }
        const int dstOff = std::max(0, deltaSamples), srcOff = std::max(0, -deltaSamples), keep = activeFilterLen - ad;
        const int zOff = keep * static_cast<int>(deltaSamples < 0);
        for (auto* w : {&wRevM, &wRevS}) {
            std::memmove(w->data() + dstOff, w->data() + srcOff, static_cast<size_t>(keep) * sizeof(float));
            std::fill_n(w->data() + zOff, ad, 0.0f);
        }
        wNlOdd.fill(0.0f); wNlEven.fill(0.0f);
        scalePair(wTailM, wTailS, activeTailLen, 0.5f, 1e9f);
        if (ad >= 32) resetMdfState();
    }

    void initMdfFftTables() {
        constexpr double kTwoPi = 6.28318530717958647692;
        for (int i = 0; i < kMdfFft; ++i) {
            int rev = 0;
            for (int b = 0; b < 8; ++b) rev = (rev << 1) | ((i >> b) & 1);
            mdfBitRev[static_cast<size_t>(i)] = static_cast<uint8_t>(rev);
        }
        for (int k = 0; k < kMdfBlock; ++k) {
            const double ang = -kTwoPi * static_cast<double>(k) / static_cast<double>(kMdfFft);
            mdfTwidCos[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            mdfTwidSin[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
    }

    void resetMdfState() {
        mdfXRe.fill(0.0f); mdfXIm.fill(0.0f); mdfWRe.fill(0.0f); mdfWIm.fill(0.0f);
        mdfPow.fill(8.0e-3f); mdfPartRms.fill(0.0f); mdfWindowRefRms = 0.0f;
        mdfOutBuf.fill(0.0f); mdfErrBuf.fill(0.0f);
        mdfPos = mdfHead = mdfConstrainIdx = 0; mdfPrimed = false;
    }

    inline void scaleMdfWeights(float g) {
        for (size_t i = 0; i < mdfWRe.size(); ++i) { mdfWRe[i] *= g; mdfWIm[i] *= g; }
        for (float& v : mdfOutBuf) v *= g;
    }

    inline void fft256(float* re, float* im, bool inverse) const {
        for (int i = 0; i < kMdfFft; ++i) {
            const int j = static_cast<int>(mdfBitRev[static_cast<size_t>(i)]);
            if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
        }
        const float sign = 1.0f - 2.0f * static_cast<float>(inverse);
        for (int half = 1, step = kMdfBlock; half < kMdfFft; half <<= 1, step >>= 1) {
            for (int base = 0; base < kMdfFft; base += (half << 1)) {
                for (int k = 0, tw = 0; k < half; ++k, tw += step) {
                    const float wr = mdfTwidCos[static_cast<size_t>(tw)], wi = sign * mdfTwidSin[static_cast<size_t>(tw)];
                    const int i0 = base + k, i1 = i0 + half;
                    const float tr = wr * re[i1] - wi * im[i1], ti = wr * im[i1] + wi * re[i1];
                    re[i1] = re[i0] - tr; im[i1] = im[i0] - ti;
                    re[i0] += tr;         im[i0] += ti;
                }
            }
        }
        if (inverse) {
            constexpr float kInvN = 1.0f / static_cast<float>(kMdfFft);
            for (int i = 0; i < kMdfFft; ++i) { re[i] *= kInvN; im[i] *= kInvN; }
        }
    }

    void stepMdfBlock(int tailBase0, int unreadAhead, bool canAdapt) {
        const int K = activeMdfParts;
        float re[kMdfFft], im[kMdfFft];
        if (mdfPrimed && canAdapt) {
            for (int i = 0; i < kMdfBlock; ++i) { re[i] = im[i] = im[kMdfBlock + i] = 0.0f; re[kMdfBlock + i] = mdfErrBuf[static_cast<size_t>(i)]; }
            fft256(re, im, false);
            for (int p = 0; p < K; ++p) {
                const float muNum = 0.44f * std::max(0.35f, 1.0f - 0.03f * static_cast<float>(p));
                const size_t xOff = static_cast<size_t>(((mdfHead - p + kMaxMdfParts) % kMaxMdfParts) * kMdfBins), wOff = static_cast<size_t>(p * kMdfBins);
                for (size_t k = 0; k < kMdfBins; ++k) {
                    const float step = muNum / (mdfPow[k] + 8.0e-3f), er = re[k], ei = im[k], xr = mdfXRe[xOff + k], xi = mdfXIm[xOff + k];
                    mdfWRe[wOff + k] = flush18(0.9992f * mdfWRe[wOff + k] + step * (er * xr + ei * xi));
                    mdfWIm[wOff + k] = flush18(0.9992f * mdfWIm[wOff + k] + step * (ei * xr - er * xi));
                }
            }
            const int cp = mdfConstrainIdx % K;
            mdfConstrainIdx = (cp + 1) % K;
            const size_t cwOff = static_cast<size_t>(cp * kMdfBins);
            re[0] = mdfWRe[cwOff]; im[0] = 0.0f; re[kMdfBlock] = mdfWRe[cwOff + kMdfBlock]; im[kMdfBlock] = 0.0f;
            for (int k = 1; k < kMdfBlock; ++k) {
                re[k] = re[kMdfFft - k] = mdfWRe[cwOff + static_cast<size_t>(k)];
                im[k] = mdfWIm[cwOff + static_cast<size_t>(k)]; im[kMdfFft - k] = -im[k];
            }
            fft256(re, im, true);
            for (int i = 0; i < kMdfBlock; ++i) { re[i] = std::clamp(re[i], -1.20f, 1.20f); im[i] = re[kMdfBlock + i] = im[kMdfBlock + i] = 0.0f; }
            fft256(re, im, false);
            for (int k = 0; k < kMdfBins; ++k) {
                mdfWRe[cwOff + static_cast<size_t>(k)] = re[k];
                mdfWIm[cwOff + static_cast<size_t>(k)] = im[k] * static_cast<float>(k != 0 && k != kMdfBlock);
            }
        }

        const int dMdf = ((coarseDelay + activeFilterLen) >> 2) + activeTailLen, maxValidIdx = tailBase0 - ((unreadAhead + 3) >> 2);
        mdfHead = (mdfHead + 1) % kMaxMdfParts;
        const size_t newOff = static_cast<size_t>(mdfHead * kMdfBins);
        float blkSq = 0.0f;
        for (int m = 0; m < kMdfFft; ++m) {
            const int absIdx = tailBase0 - dMdf - kMdfBlock + m;
            const float sv = static_cast<float>(absIdx <= maxValidIdx) * tailRefRingM[static_cast<size_t>(absIdx & kTailRingMask)];
            re[m] = sv; im[m] = 0.0f;
            blkSq += static_cast<float>(m >= kMdfBlock) * sv * sv;
        }
        mdfPartRms[static_cast<size_t>(mdfHead)] = std::sqrt(blkSq * (1.0f / static_cast<float>(kMdfBlock)));
        float winMax = 0.0f;
        for (int p = 0; p < K; ++p) winMax = std::max(winMax, mdfPartRms[static_cast<size_t>((mdfHead - p + kMaxMdfParts) % kMaxMdfParts)] * std::max(0.28f, 1.0f - 0.038f * static_cast<float>(p)));
        mdfWindowRefRms = winMax;
        fft256(re, im, false);

        for (size_t k = 0; k < kMdfBins; ++k) {
            mdfXRe[newOff + k] = re[k]; mdfXIm[newOff + k] = im[k];
            float pSum = 0.0f, yr = 0.0f, yi = 0.0f;
            for (int p = 0; p < K; ++p) {
                const size_t xOff = static_cast<size_t>(((mdfHead - p + kMaxMdfParts) % kMaxMdfParts) * kMdfBins) + k, wOff = static_cast<size_t>(p * kMdfBins) + k;
                const float xr = mdfXRe[xOff], xi = mdfXIm[xOff], wr = mdfWRe[wOff], wi = mdfWIm[wOff];
                pSum += xr * xr + xi * xi;
                yr += wr * xr - wi * xi; yi += wr * xi + wi * xr;
            }
            mdfPow[k] = 0.82f * mdfPow[k] + 0.18f * pSum;
            re[k] = yr; im[k] = yi * static_cast<float>(k != 0u && k != static_cast<size_t>(kMdfBlock));
        }
        for (int k = 1; k < kMdfBlock; ++k) { re[kMdfFft - k] = re[k]; im[kMdfFft - k] = -im[k]; }
        fft256(re, im, true);
        for (int r = 0; r < kMdfBlock; ++r) mdfOutBuf[static_cast<size_t>(r)] = static_cast<float>(delayLocked) * std::clamp(re[kMdfBlock + r], -2.5f, 2.5f);
        mdfPrimed = delayLocked;
    }

    void evalStereoLagNcc(int micHead, int refHead, int stride, bool includeMidEnv, bool computeEnv, float& outWaveNcc, float& outEnvNcc) const {
        const float invSamples = static_cast<float>(stride) / static_cast<float>(kCorrWindowDec);
        float dotL = 0.0f, dotR = 0.0f, dotM = 0.0f, eMic = 1e-12f, eL = 1e-12f, eR = 1e-12f, eM = 1e-12f, mMean = 0.0f, rLMean = 0.0f, rRMean = 0.0f;
        for (int m = 0; m < kCorrWindowDec; m += stride) {
            const size_t mIdx = static_cast<size_t>((micHead - m) & kDecRingMask), rIdx = static_cast<size_t>((refHead - m) & kDecRingMask);
            const float mv = decMicRing[mIdx], rl = decRefLRing[rIdx], rr = decRefRRing[rIdx], rm = 0.5f * (rl + rr);
            eMic += mv * mv; dotL += mv * rl; eL += rl * rl; dotR += mv * rr; eR += rr * rr; dotM += mv * rm; eM += rm * rm;
            if (computeEnv) { mMean += decMicEnvRing[mIdx]; rLMean += decRefLEnvRing[rIdx]; rRMean += decRefREnvRing[rIdx]; }
        }
        outWaveNcc = static_cast<float>(eMic >= 1e-10f) * std::max({std::abs(dotL) / std::sqrt(eMic * eL), std::abs(dotR) / std::sqrt(eMic * eR), std::abs(dotM) / std::sqrt(eMic * eM)});
        if (!computeEnv || eMic < 1e-10f) { outEnvNcc = 0.0f; return; }

        mMean *= invSamples; rLMean *= invSamples; rRMean *= invSamples;
        const float rMMean = 0.5f * (rLMean + rRMean);
        float mVar = 1e-12f, eDotL = 0.0f, eDotR = 0.0f, eDotM = 0.0f, eVarL = 1e-12f, eVarR = 1e-12f, eVarM = 1e-12f;
        for (int m = 0; m < kCorrWindowDec; m += stride) {
            const size_t mIdx = static_cast<size_t>((micHead - m) & kDecRingMask), rIdx = static_cast<size_t>((refHead - m) & kDecRingMask);
            const float am = decMicEnvRing[mIdx] - mMean, al = decRefLEnvRing[rIdx] - rLMean, ar = decRefREnvRing[rIdx] - rRMean;
            mVar += am * am; eDotL += am * al; eVarL += al * al; eDotR += am * ar; eVarR += ar * ar;
            if (includeMidEnv) {
                const float amR = 0.5f * (decRefLEnvRing[rIdx] + decRefREnvRing[rIdx]) - rMMean;
                eDotM += am * amR; eVarM += amR * amR;
            }
        }
        outEnvNcc = std::max({0.0f, eDotL / std::sqrt(mVar * eVarL), eDotR / std::sqrt(mVar * eVarR), static_cast<float>(includeMidEnv) * (eDotM / std::sqrt(mVar * eVarM))});
    }

    void updateCoarseDelayTracker() {
        const int initLagDec = std::min(maxLagDec, static_cast<int>(std::ceil(0.060 * sr / kDecimFactor)));
        if (refSlowSq < 2.0e-6f || micSlowSq < 1.0e-7f || decMicTotal < kCorrWindowDec + initLagDec + 4 || decRefTotal < kCorrWindowDec + initLagDec + 4) return;
        if (delayLocked && poorErleCtr < poorErleResetSamples / 3 && ((couplingLearned && errSlowSq < 0.45f * micSlowSq) || (dtdActive && dtdContinuousCtr < dtdEscapeSamples * 2))) return;

        const int micAheadDec = static_cast<int>(std::clamp<int64_t>(decMicTotal - decRefTotal, 0, 512));
        const int latestMicDec = (decMicWritePos - 1) & kDecRingMask, effMinLagDec = std::max(minLagDec, micAheadDec + 1);
        const int maxAvailLag = static_cast<int>(std::min<int64_t>(maxLagDec, decRefTotal - kCorrWindowDec - 2));
        if (maxAvailLag <= effMinLagDec + 4) return;

        const size_t dl = static_cast<size_t>(delayLocked);
        static constexpr float kSmoothA[2] = {0.55f, 0.22f};
        const int cMin = std::max(1, (effMinLagDec + 1) / 2), nCoarse = std::min(kMaxCoarseBins, (maxAvailLag / 2) + 1);
        float maxSmoothScore = 0.0f;
        int maxSmoothIdx = cMin;
        const float msPerDec = static_cast<float>(kDecimFactor) * invSr * 1000.0f;

        for (int c = cMin; c < nCoarse; ++c) {
            const int lag = c * 2, refOff = lag - micAheadDec;
            if (refOff < 1) continue;
            float wNcc = 0.0f, eNcc = 0.0f;
            evalStereoLagNcc(latestMicDec, (decRefWritePos - 1 - refOff) & kDecRingMask, 2, true, true, wNcc, eNcc);
            const float joint = (0.55f * wNcc + 0.45f * eNcc) * std::max(0.84f, 1.0f - 0.0006f * (static_cast<float>(lag) * msPerDec));
            const size_t cu = static_cast<size_t>(c);
            const float alphas[2] = {kSmoothA[dl], 1.0f};
            smoothCoarseScore[cu] += alphas[static_cast<size_t>(c >= scannedCoarseBins)] * (joint - smoothCoarseScore[cu]);
            if (smoothCoarseScore[cu] > maxSmoothScore) { maxSmoothScore = smoothCoarseScore[cu]; maxSmoothIdx = c; }
        }
        scannedCoarseBins = std::max(scannedCoarseBins, nCoarse);
        if (maxSmoothScore < 0.42f) return;

        int bestCoarseIdx = maxSmoothIdx;
        for (int c = cMin + 1; c < nCoarse - 1; ++c) {
            const float s = smoothCoarseScore[static_cast<size_t>(c)];
            const float ratioFloor = 0.82f + 0.10f * static_cast<float>((static_cast<float>(c * 2) * msPerDec) < 12.0f);
            if (s >= std::max(0.48f, ratioFloor * maxSmoothScore) && s >= smoothCoarseScore[static_cast<size_t>(c - 1)] && s >= smoothCoarseScore[static_cast<size_t>(c + 1)]) {
                bestCoarseIdx = c; break;
            }
        }

        const int loLag = std::max(effMinLagDec, bestCoarseIdx * 2 - 3), hiLag = std::min(maxAvailLag, bestCoarseIdx * 2 + 3);
        int bestLagDec = std::clamp(bestCoarseIdx * 2, loLag, hiLag);
        float bestFineJoint = 0.0f, bestFineWNcc = 0.0f, bestFineENcc = 0.0f;
        for (int lag = loLag; lag <= hiLag; ++lag) {
            const int refOff = lag - micAheadDec;
            if (refOff < 1) continue;
            float wNcc = 0.0f, eNcc = 0.0f;
            evalStereoLagNcc(latestMicDec, (decRefWritePos - 1 - refOff) & kDecRingMask, 1, false, true, wNcc, eNcc);
            const float joint = 0.55f * eNcc + 0.45f * wNcc;
            if (joint > bestFineJoint) { bestFineJoint = joint; bestFineWNcc = wNcc; bestFineENcc = eNcc; bestLagDec = lag; }
        }

        float revWNcc = 0.0f, revENcc = 0.0f;
        const int revMinDec = std::max(1, static_cast<int>(std::lround(2.0f / msPerDec))), revMaxDec = std::min(kDecRingSize / 4, static_cast<int>(std::lround(55.0f / msPerDec)));
        const int latestRefDec = (decRefWritePos - 1) & kDecRingMask;
        for (int rLag = revMinDec; rLag <= revMaxDec; ++rLag) {
            const int micOff = rLag + micAheadDec;
            if (micOff < 1 || micOff >= kDecRingSize / 2) continue;
            float wRev = 0.0f, eRev = 0.0f;
            const bool checkEnv = (((rLag - revMinDec) & 1) == 0);
            evalStereoLagNcc((latestMicDec - micOff) & kDecRingMask, latestRefDec, 1, false, checkEnv, wRev, eRev);
            revWNcc = std::max(revWNcc, wRev);
            revENcc = std::max(revENcc, eRev * static_cast<float>(checkEnv));
        }

        static constexpr float kDomW[2] = {0.52f, 0.36f}, kDomDW[2] = {0.10f, 0.05f}, kDomDE[2] = {0.03f, 0.00f};
        static constexpr float kRevE[2] = {0.58f, 0.48f}, kRevW[2] = {0.28f, 0.22f}, kRevJ[2] = {0.45f, 0.38f}, kRevDW[2] = {0.02f, 0.00f}, kRevDE[2] = {0.04f, 0.01f};
        const bool causalDominant = (bestFineWNcc >= kDomW[dl]) && (bestFineENcc >= 0.52f) && (bestFineJoint >= 0.48f) && (bestFineWNcc > revWNcc + kDomDW[dl]) && (bestFineENcc > revENcc + kDomDE[dl]);
        const bool strongWaveCausal = (bestFineWNcc >= 0.62f) && (bestFineENcc >= 0.50f) && (bestFineWNcc > revWNcc + 0.10f) && (bestFineENcc >= revENcc);
        const bool tonalFeedbackLock = ((bestFineWNcc >= 0.74f && bestFineENcc >= 0.72f) || (bestFineWNcc >= 0.60f && bestFineENcc >= 0.88f)) && (bestFineWNcc >= revWNcc) && (bestFineENcc >= revENcc);
        const bool reverberantEnvCausal = (bestFineENcc >= kRevE[dl]) && (bestFineWNcc >= kRevW[dl]) && (bestFineJoint >= kRevJ[dl]) && (bestFineWNcc > revWNcc + kRevDW[dl]) && (bestFineENcc > revENcc + kRevDE[dl]);

        const bool strongLock = causalDominant || strongWaveCausal || tonalFeedbackLock;
        if (!strongLock && !reverberantEnvCausal) {
            if (!delayLocked) { pendingLagSamples = -1; pendingLagStreak = 0; }
            return;
        }

        const int targetDelay = std::clamp(bestLagDec * kDecimFactor - activePreCursor, 0, maxDelaySamples), jump = std::abs(targetDelay - coarseDelay);
        if (delayLocked && jump < kDecimFactor) { pendingLagSamples = -1; pendingLagStreak = 0; return; }

        static constexpr int kTolLocked[2] = {kDecimFactor, 24}, kReqLocked[2] = {8, 5};
        const size_t bj = static_cast<size_t>(jump >= 24);
        const int tols[2] = {48, kTolLocked[bj]}, reqs[2] = {3 - static_cast<int>(strongLock), kReqLocked[bj]};
        if (pendingLagSamples >= 0 && std::abs(targetDelay - pendingLagSamples) <= tols[dl]) {
            if (++pendingLagStreak >= reqs[dl]) {
                shiftWeights(targetDelay - coarseDelay);
                coarseDelay = targetDelay; delayLocked = true; energyRefreshCtr = 0;
                pendingLagSamples = -1; pendingLagStreak = 0;
            }
        } else {
            pendingLagSamples = targetDelay; pendingLagStreak = 1;
        }
    }

    inline float processMicSample(float rawMic, int virtualRefBase, int unreadAhead) {
        const float micHp = runHpf(rawMic, micHpfZ1, micHpfZ2);
        ++totalMicSamples;

        decAccMic += micHp; decAccMicAbs += std::abs(micHp);
        if (++decMicPhase >= kDecimFactor) {
            constexpr float invD = 1.0f / static_cast<float>(kDecimFactor);
            const float avgM = decAccMic * invD, d1M = avgM - 0.90f * prevDecMic;
            decMicRing[static_cast<size_t>(decMicWritePos)] = d1M - 0.90f * prevDecMicD1;
            prevDecMic = avgM; prevDecMicD1 = d1M;
            decMicEnvRing[static_cast<size_t>(decMicWritePos)] = decAccMicAbs * invD;
            decMicWritePos = (decMicWritePos + 1) & kDecRingMask;
            ++decMicTotal;
            decAccMic = decAccMicAbs = 0.0f; decMicPhase = 0;
            if (++decSinceCorr >= kCorrUpdateDec) { decSinceCorr = 0; updateCoarseDelayTracker(); }
        }

        const int flen = activeFilterLen, validLen = std::clamp(flen - std::max(0, unreadAhead - coarseDelay), 0, flen);
        const int startIdx = (virtualRefBase - coarseDelay - (flen - 1)) & kRingMask;
        const float *xM = refRingM.data() + startIdx, *xS = refRingS.data() + startIdx;

        float yDirect = 0.0f;
        if ((energyRefreshCtr++ & 63u) == 0u || validLen != flen) {
            float eM = 0.0f, eS = 0.0f;
            for (int j = 0; j < validLen; ++j) {
                yDirect += wRevM[static_cast<size_t>(j)] * xM[j] + wRevS[static_cast<size_t>(j)] * xS[j];
                eM += xM[j] * xM[j]; eS += xS[j] * xS[j];
            }
            xWindowEnergyM = eM; xWindowEnergyS = eS;
        } else {
            for (int j = 0; j < flen; ++j) yDirect += wRevM[static_cast<size_t>(j)] * xM[j] + wRevS[static_cast<size_t>(j)] * xS[j];
            const size_t prevU = static_cast<size_t>((startIdx - 1) & kRingMask);
            xWindowEnergyM = std::max(0.0f, xWindowEnergyM + xM[flen - 1] * xM[flen - 1] - refRingM[prevU] * refRingM[prevU]);
            xWindowEnergyS = std::max(0.0f, xWindowEnergyS + xS[flen - 1] * xS[flen - 1] - refRingS[prevU] * refRingS[prevU]);
        }

        const int nllen = activeNlLen, nlPreOff = activePreCursor - std::min(activePreCursor, nllen / 3);
        const int validNlLen = std::clamp(nllen - std::max(0, unreadAhead - coarseDelay - nlPreOff), 0, nllen);
        const int nlStartIdx = (virtualRefBase - coarseDelay - nlPreOff - (nllen - 1)) & kRingMask;
        const float *xOdd = refRingOdd.data() + nlStartIdx, *xEven = refRingEven.data() + nlStartIdx;
        float yNonlin = 0.0f, nlEnergy = 2.5e-4f;
        if (delayLocked && validNlLen > 0) {
            for (int j = 0; j < validNlLen; ++j) {
                yNonlin += wNlOdd[static_cast<size_t>(j)] * xOdd[j] + wNlEven[static_cast<size_t>(j)] * xEven[j];
                nlEnergy += xOdd[j] * xOdd[j] + xEven[j] * xEven[j];
            }
        }

        const int tailSubPhase = virtualRefBase & (kTailDecim - 1);
        const float yTail = prevTailPred + (static_cast<float>(tailSubPhase) * (1.0f / static_cast<float>(kTailDecim))) * (lastTailPred - prevTailPred);
        const float yEcho = yDirect + yNonlin + yTail, errLinear = micHp - yEcho;

        const float mic2 = micHp * micHp, echo2 = yEcho * yEcho, err2 = errLinear * errLinear;
        const int refDelIdx = std::clamp(flen - 1 - activePreCursor, 0, std::max(0, validLen - 1));
        const float vMask = static_cast<float>(validLen > 0), refDelM = vMask * xM[refDelIdx], refDelS = vMask * xS[refDelIdx];
        const float refDel2 = refDelM * refDelM + refDelS * refDelS;

        micFastSq += fastEnvAlpha * (mic2 - micFastSq);    micSlowSq += slowEnvAlpha * (mic2 - micSlowSq);
        refDelFastSq += fastEnvAlpha * (refDel2 - refDelFastSq);
        asymSmooth(refRoomSq, refDel2, roomEnvAtt, roomEnvRel);
        echoFastSq += fastEnvAlpha * (echo2 - echoFastSq); echoSlowSq += slowEnvAlpha * (echo2 - echoSlowSq);
        errFastSq += fastEnvAlpha * (err2 - errFastSq);    errSlowSq += slowEnvAlpha * (err2 - errSlowSq);

        const float absMic = std::abs(micHp), absRef = std::sqrt(refDel2);
        nccEchoDot += nccAlpha * (micHp * yEcho - nccEchoDot); nccEchoE += nccAlpha * (echo2 - nccEchoE);
        nccDotM += nccAlpha * (micHp * refDelM - nccDotM);     nccDotS += nccAlpha * (micHp * refDelS - nccDotS);
        nccMicE += nccAlpha * (mic2 - nccMicE);
        nccRefME += nccAlpha * (refDelM * refDelM - nccRefME); nccRefSE += nccAlpha * (refDelS * refDelS - nccRefSE);
        nccEnvDot += nccAlpha * (absMic * absRef - nccEnvDot);
        nccEnvMic += nccAlpha * (absMic - nccEnvMic);          nccEnvRef += nccAlpha * (absRef - nccEnvRef);
        nccEnvMicSq += nccAlpha * (mic2 - nccEnvMicSq);        nccEnvRefSq += nccAlpha * (refDel2 - nccEnvRefSq);

        const float refWinRms = std::sqrt((xWindowEnergyM + xWindowEnergyS) / static_cast<float>(flen));
        const float refRoomRms = std::max(std::sqrt(refRoomSq), static_cast<float>(delayLocked) * mdfWindowRefRms * 0.52f);
        const float refDelFastRms = std::max({std::sqrt(refDelFastSq), refWinRms, refRoomRms * 0.82f});
        const float micFastRms = std::sqrt(micFastSq), micSlowRms = std::sqrt(micSlowSq);
        const float echoSlowRms = std::sqrt(echoSlowSq), errFastRms = std::sqrt(errFastSq), errSlowRms = std::sqrt(errSlowSq);

        const bool refActive = (refWinRms > 1.0e-3f) || (refRoomRms > 1.0e-3f);
        bool nlmsSoftFreeze = false;
        if (!refActive || !delayLocked) {
            dtdActive = !refActive; dtdContinuousCtr = 0;
        } else {
            bool dtTrigger = (micFastRms > 4.2f * (refDelFastRms + 2.5e-4f));
            if (couplingLearned) {
                const float expEcho = std::max(estCoupling * refDelFastRms, std::sqrt(echoFastSq));
                dtTrigger = (micFastRms > 1.50f * (expEcho + 3.5e-4f)) && (errFastRms > 0.32f * micFastRms);
                nlmsSoftFreeze = (micFastRms > 1.07f * (expEcho + 3.5e-4f)) && (errFastRms > 0.24f * (expEcho + 3.5e-4f));
            }
            if (dtTrigger) { dtdActive = true; dtdHangover = dtdHangoverMax; dtdContinuousCtr = std::min(1000000, dtdContinuousCtr + 1); }
            else { dtdActive = (dtdHangover > 0); dtdHangover = std::max(0, dtdHangover - 1); dtdContinuousCtr = 0; }

            if (dtdActive && dtdContinuousCtr >= dtdEscapeSamples) {
                const float echoFastRms = std::sqrt(echoFastSq);
                const float echoNcc = static_cast<float>(nccEchoE > 1e-10f) * (nccEchoDot / std::sqrt(nccMicE * nccEchoE + 1e-12f));
                const float waveNcc = std::max(std::abs(nccDotM) / std::sqrt(nccMicE * nccRefME + 1e-12f), std::abs(nccDotS) / std::sqrt(nccMicE * nccRefSE + 1e-12f));
                const float envNcc = (nccEnvDot - nccEnvMic * nccEnvRef) /
                    std::sqrt(std::max(1e-12f, nccEnvMicSq - nccEnvMic * nccEnvMic) * std::max(1e-12f, nccEnvRefSq - nccEnvRef * nccEnvRef));
                if (micFastRms > 1.45f * (echoFastRms + 5.0e-4f) && micSlowRms > 1.40f * (echoSlowRms + 5.0e-4f) && ((echoNcc > 0.80f) || (waveNcc > 0.78f && envNcc > 0.76f))) {
                    dtdActive = false; dtdHangover = dtdContinuousCtr = 0;
                    if (echoNcc > 0.80f && echoSlowRms > 1.0e-4f && echoFastRms > 1.0e-4f) {
                        const float gScale = std::clamp(std::min(micFastRms / echoFastRms, micSlowRms / echoSlowRms), 1.15f, 3.8f);
                        scalePair(wRevM, wRevS, flen, gScale, 4.0f);
                        scalePair(wTailM, wTailS, activeTailLen, gScale, 1.80f);
                        scaleMdfWeights(gScale);
                        estCoupling = std::clamp(estCoupling * gScale, 0.02f, 4.0f);
                    } else {
                        estCoupling = std::max(estCoupling, std::clamp(micSlowRms / (std::max(refWinRms, refRoomRms * 0.85f) + 1e-6f), 0.02f, 4.0f));
                        couplingLearned = false;
                    }
                }
            }
        }

        const bool badErle = delayLocked && refActive && !dtdActive && micSlowRms > 1.5e-3f && errSlowSq > 0.78f * micSlowSq;
        poorErleCtr = std::max(0, poorErleCtr + 3 * static_cast<int>(badErle) - 2);
        if (poorErleCtr >= poorErleResetSamples) { couplingLearned = false; poorErleCtr = 0; }

        if (delayLocked && refActive && !dtdActive && errSlowSq < 0.78f * micSlowSq && echoSlowSq > 0.14f * micSlowSq) {
            const float instCoupling = std::clamp(micSlowRms / (std::max(refWinRms, refRoomRms * 0.85f) + 1e-6f), 0.015f, 4.0f);
            if (!couplingLearned) { estCoupling = instCoupling; couplingLearned = true; }
            else asymSmooth(estCoupling, instCoupling, coupUpAlpha, coupDownAlpha);
        }

        if (delayLocked && (refWinRms > 1.0e-3f) && !dtdActive && !nlmsSoftFreeze && validLen > 0) {
            static constexpr float kMuB[2] = {0.32f, 0.045f}, kMuS[2] = {0.52f, 0.055f};
            const size_t cl = static_cast<size_t>(couplingLearned);
            const float muM = kMuB[cl] + kMuS[cl] * std::clamp(errSlowRms / (micSlowRms + 1e-6f), 0.0f, 1.0f);
            stepDualNlms(validLen, wLeakDirect, (muM * errLinear) / (xWindowEnergyM + 0.15f * xWindowEnergyS + 2.0e-4f),
                         (muM * 0.85f * errLinear) / (xWindowEnergyS + 0.25f * xWindowEnergyM + 3.5e-4f), 4.0f, xM, xS, wRevM, wRevS);
            if (validNlLen > 0) {
                const float stepNl = (muM * 0.40f * errLinear) / (nlEnergy + 0.12f * xWindowEnergyM + 3.0e-4f);
                stepDualNlms(validNlLen, 0.99988f, stepNl, stepNl, 2.5f, xOdd, xEven, wNlOdd, wNlEven);
            }
        }

        tailErrAa1 += tailAaAlpha * (errLinear - tailErrAa1);
        tailErrAa2 += tailAaAlpha * (tailErrAa1 - tailErrAa2);
        if (tailSubPhase == (kTailDecim - 1)) {
            const int tlen = activeTailLen, tailBase = virtualRefBase >> 2, tStart = (tailBase - ((coarseDelay + flen) >> 2) - (tlen - 1)) & kTailRingMask;
            const float *txM = tailRefRingM.data() + tStart, *txS = tailRefRingS.data() + tStart;
            const bool causalOk = (coarseDelay + flen) > unreadAhead;
            mdfErrBuf[static_cast<size_t>(mdfPos)] = tailErrAa2;
            if (++mdfPos >= kMdfBlock) {
                mdfPos = 0;
                stepMdfBlock(tailBase, unreadAhead, delayLocked && (refActive || mdfWindowRefRms > 1.2e-3f) && !dtdActive && causalOk);
            }
            if (delayLocked && refActive && !dtdActive && !nlmsSoftFreeze && causalOk) {
                float tailEM = 6.0e-4f, tailES = 6.0e-4f;
                for (int j = 0; j < tlen; ++j) { tailEM += txM[j] * txM[j]; tailES += txS[j] * txS[j]; }
                stepDualNlms(tlen, wLeakTail, (0.13f * tailErrAa2) / (tailEM + 0.20f * tailES), (0.10f * tailErrAa2) / (tailES + 0.35f * tailEM), 1.80f, txM, txS, wTailM, wTailS);
            }
            prevTailPred = lastTailPred;
            float nxtTail = 0.0f;
            if (delayLocked) {
                for (int j = 0; j < tlen; ++j) nxtTail += wTailM[static_cast<size_t>(j)] * txM[j] + wTailS[static_cast<size_t>(j)] * txS[j];
                nxtTail += mdfOutBuf[static_cast<size_t>(mdfPos)];
            }
            lastTailPred = std::clamp(nxtTail, -3.5f, 3.5f);
        }

        const bool activeAcoustic = delayLocked && (couplingLearned || (errSlowSq < 0.72f * micSlowSq && echoSlowSq > 0.15f * micSlowSq));
        const bool diverged = !dtdActive && (errFastSq > micFastSq * 1.15f + 1e-7f);
        asymSmooth(subWetGain, static_cast<float>(activeAcoustic && !diverged), resRelAlpha, resAttAlpha);

        divGuardCtr = static_cast<int>(delayLocked && refActive && !dtdActive && diverged) * (divGuardCtr + 1);
        if (divGuardCtr >= divResetSamples) {
            scalePair(wRevM, wRevS, flen, 0.5f, 1e9f); scalePair(wTailM, wTailS, activeTailLen, 0.35f, 1e9f); scaleMdfWeights(0.35f);
            couplingLearned = false; divGuardCtr = 0;
        }

        const float micSrc[2] = {rawMic, micHp};
        const float outLin = micSrc[static_cast<size_t>(subWetGain > 0.02f)] - subWetGain * yEcho;
        const size_t cl = static_cast<size_t>(couplingLearned);
        const float expectedEchoRms = std::max(echoSlowRms, static_cast<float>(cl) * estCoupling * refRoomRms);
        predictedBleedRms = static_cast<float>(couplingLearned || delayLocked) * expectedEchoRms;
        const float nlScales[2] = {1.0f, std::clamp(estCoupling, 0.85f, 2.4f)};
        const float nlCouplingScale = nlScales[cl];
        const float residFloorRms = (0.38f * aggressiveness * nlCouplingScale) * expectedEchoRms + 1.2e-3f;
        const bool provenAcoustic = delayLocked && refActive && (couplingLearned || (errSlowSq < 0.78f * micSlowSq && echoSlowSq > 0.14f * micSlowSq));
        likelyBleedOnly = provenAcoustic && !dtdActive && (errFastRms <= 1.28f * residFloorRms);
        bleedOnlyHoldSamples = static_cast<int>(likelyBleedOnly) * std::min(1000000, bleedOnlyHoldSamples + 1);

        float eb[kNumBands], yb[kNumBands];
        split4Band(outLin, errLpState, eb);
        split4Band(yEcho, echoLpState, yb);

        static constexpr float kBandFloorScale[kNumBands] = {0.42f, 0.36f, 0.44f, 0.56f}, kBandRoomShare[kNumBands] = {0.26f, 0.30f, 0.24f, 0.20f}, kNlSpillCoeff[kNumBands] = {0.065f, 0.028f, 0.055f, 0.055f};
        const float minGain = std::max(0.015f, 1.0f - 1.08f * aggressiveness);
        const float roomEchos[2] = {echoSlowSq * 1.15f, estCoupling * estCoupling * refRoomSq};
        const float roomEchoSq = roomEchos[cl], nlBoostSq = nlCouplingScale * nlCouplingScale * echoSlowSq;

        float outS = 0.0f, gainSum = 0.0f;
        for (size_t b = 0; b < kNumBands; ++b) {
            const float yb2 = yb[b] * yb[b];
            errBandFastSq[b] += fastEnvAlpha * (eb[b] * eb[b] - errBandFastSq[b]);
            echoBandSlowSq[b] += slowEnvAlpha * (yb2 - echoBandSlowSq[b]);
            asymSmooth(echoBandRoomSq[b], yb2, roomEnvAtt, roomEnvRel);
            float targetG = 1.0f;
            if (aggressiveness > 0.001f && provenAcoustic) {
                const float expBandSq = std::max({echoBandSlowSq[b], echoBandRoomSq[b] * 0.72f, roomEchoSq * kBandRoomShare[b]}) + kNlSpillCoeff[b] * nlBoostSq;
                const float bandResid = (kBandFloorScale[b] * aggressiveness) * std::sqrt(expBandSq) + 6.0e-4f, bandResidSq = bandResid * bandResid;
                targetG = std::clamp(1.0f - (bandResidSq / std::max(bandResidSq, errBandFastSq[b] + 1e-12f)), minGain, 1.0f);
            }
            asymSmooth(bandResGain[b], targetG, resAttAlpha, resRelAlpha);
            outS += eb[b] * bandResGain[b];
            gainSum += bandResGain[b];
        }
        resGain = 0.25f * gainSum;
        postResOutSq += slowEnvAlpha * (outS * outS - postResOutSq);

        if (delayLocked && refActive && !dtdActive && micSlowRms > 1e-4f)
            lastErleDb += erleAlpha * (std::clamp(20.0f * std::log10((micSlowRms + 1e-7f) / std::max(1e-7f, errSlowRms * resGain)), 0.0f, 45.0f) - lastErleDb);
        else if (!refActive)
            lastErleDb *= erleIdleDecay;
        return outS;
    }

    double sr{48000.0};
    float invSr{1.0f / 48000.0f}, aggressiveness{0.92f};
    bool enabled{false}, vocalMode{false}, mdfPrimed{false}, delayLocked{false}, couplingLearned{false}, dtdActive{false}, likelyBleedOnly{false};
    float hpfB0{1.0f}, hpfB1{0.0f}, hpfB2{0.0f}, hpfA1{0.0f}, hpfA2{0.0f};
    float micHpfZ1{0.0f}, micHpfZ2{0.0f}, refLHpfZ1{0.0f}, refLHpfZ2{0.0f}, refRHpfZ1{0.0f}, refRHpfZ2{0.0f};
    int activePreCursor{58}, activeFilterLen{288}, activeNlLen{192}, activeTailLen{192}, activeMdfParts{16}, mdfPos{0}, mdfHead{0}, mdfConstrainIdx{0};
    float tailAaAlpha{0.42f}, wLeakDirect{0.999990f}, wLeakTail{0.9995f}, nlEvenDc{0.0f}, xWindowEnergyM{0.0f}, xWindowEnergyS{0.0f}, mdfWindowRefRms{0.0f};
    std::array<float, 2 * kRingSize> refRingM{}, refRingS{}, refRingOdd{}, refRingEven{};
    int refWritePos{0}, decMicWritePos{0}, decRefWritePos{0}, decMicPhase{0}, decRefPhase{0}, decSinceCorr{0}, scannedCoarseBins{0};
    int64_t totalRefSamples{0}, totalMicSamples{0}, decMicTotal{0}, decRefTotal{0};
    std::array<float, kMaxFilterLen> wRevM{}, wRevS{};
    std::array<float, kMaxNlFilterLen> wNlOdd{}, wNlEven{};
    uint32_t energyRefreshCtr{0};
    std::array<float, 2 * kTailRingSize> tailRefRingM{}, tailRefRingS{};
    float tailAaM1{0.0f}, tailAaM2{0.0f}, tailAaS1{0.0f}, tailAaS2{0.0f}, tailErrAa1{0.0f}, tailErrAa2{0.0f}, lastTailPred{0.0f}, prevTailPred{0.0f};
    std::array<float, kMaxTailLen> wTailM{}, wTailS{};
    std::array<uint8_t, kMdfFft> mdfBitRev{};
    std::array<float, kMdfBlock> mdfTwidCos{}, mdfTwidSin{}, mdfOutBuf{}, mdfErrBuf{};
    std::array<float, kMaxMdfParts * kMdfBins> mdfXRe{}, mdfXIm{}, mdfWRe{}, mdfWIm{};
    std::array<float, kMdfBins> mdfPow{};
    std::array<float, kMaxMdfParts> mdfPartRms{};
    std::array<float, kDecRingSize> decMicRing{}, decMicEnvRing{}, decRefLRing{}, decRefRRing{}, decRefLEnvRing{}, decRefREnvRing{};
    std::array<float, kMaxCoarseBins> smoothCoarseScore{};
    float decAccMic{0.0f}, decAccMicAbs{0.0f}, decAccRefL{0.0f}, decAccRefR{0.0f}, decAccRefLAbs{0.0f}, decAccRefRAbs{0.0f};
    float prevDecMic{0.0f}, prevDecRefL{0.0f}, prevDecRefR{0.0f}, prevDecMicD1{0.0f}, prevDecRefLD1{0.0f}, prevDecRefRD1{0.0f};
    int minLagDec{12}, maxLagDec{1200}, maxDelaySamples{9600}, coarseDelay{0}, pendingLagSamples{-1}, pendingLagStreak{0};
    float fastEnvAlpha{0.01f}, slowEnvAlpha{0.001f}, nccAlpha{0.0007f}, erleAlpha{0.0005f}, erleIdleDecay{0.9995f};
    float coupDownAlpha{0.004f}, coupUpAlpha{0.0018f}, roomEnvAtt{0.003f}, roomEnvRel{0.00009f}, resAttAlpha{0.02f}, resRelAlpha{0.001f};
    int dtdHangoverMax{2160}, dtdEscapeSamples{5760}, poorErleResetSamples{52800}, divResetSamples{4560};
    float micFastSq{0.0f}, micSlowSq{0.0f}, refSlowSq{0.0f}, refDelFastSq{0.0f}, refRoomSq{0.0f}, echoFastSq{0.0f}, echoSlowSq{0.0f}, errFastSq{0.0f}, errSlowSq{0.0f};
    float nccEchoDot{0.0f}, nccDotM{0.0f}, nccDotS{0.0f}, nccMicE{0.0f}, nccEchoE{0.0f}, nccRefME{0.0f}, nccRefSE{0.0f};
    float nccEnvDot{0.0f}, nccEnvMic{0.0f}, nccEnvRef{0.0f}, nccEnvMicSq{0.0f}, nccEnvRefSq{0.0f};
    int dtdContinuousCtr{0}, poorErleCtr{0}, divGuardCtr{0}, bleedOnlyHoldSamples{0}, dtdHangover{0};
    std::array<float, 3> bandAlpha{0.04f, 0.14f, 0.36f}, errLpState{}, echoLpState{};
    std::array<float, kNumBands> errBandFastSq{}, echoBandSlowSq{}, echoBandRoomSq{}, bandResGain{1.0f, 1.0f, 1.0f, 1.0f};
    float postResOutSq{0.0f}, estCoupling{0.0f}, subWetGain{0.0f}, resGain{1.0f}, lastErleDb{0.0f}, predictedBleedRms{0.0f};
};

}  // namespace fretmidi

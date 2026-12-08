#pragma once

#if defined(__APPLE__) && !defined(FRETMIDI_USE_PORTABLE_SHIM)
#include <Accelerate/Accelerate.h>
#else
#include "AccelerateShim.h"
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define FRETMIDI_USE_NEON 1
#else
#define FRETMIDI_USE_NEON 0
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>

#include "CausalFrontend.h"

namespace fretmidi {

class StreamingNet {
public:
    static constexpr int ARCH_VERSION = 10, F_FINE = CausalFrontend::N_BINS, F_SEMI = CausalFrontend::N_SEMITONES;
    static constexpr int BINS_PER_SEMI = CausalFrontend::BINS_PER_SEMITONE, MAX_T_RINGS = 9;

    struct Layer { int cOut{0}, cIn{0}, kF{0}, kT{0}; std::vector<float> wPacked, bias; };

#if FRETMIDI_USE_NEON
    static inline float32x4_t exp4Neon(float32x4_t x) {
        x = vmaxq_f32(vdupq_n_f32(-87.33654475f), vminq_f32(vdupq_n_f32(88.37626266f), x));
        const float32x4_t kf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
        const int32x4_t ki = vcvtq_s32_f32(kf);
        float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, vdupq_n_f32(0.693359375f)), kf, vdupq_n_f32(-2.12194440e-4f));
        const float32x4_t r2 = vmulq_f32(r, r), p01 = vaddq_f32(vdupq_n_f32(1.0f), r);
        const float32x4_t p23 = vfmaq_f32(vdupq_n_f32(0.5f), vdupq_n_f32(1.66666667e-1f), r);
        const float32x4_t p45 = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), vdupq_n_f32(8.33333333e-3f), r);
        return vmulq_f32(vfmaq_f32(p01, r2, vfmaq_f32(p23, r2, p45)), vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23)));
    }
    static inline float32x4_t rcp4Neon(float32x4_t d)     { const float32x4_t r = vrecpeq_f32(d); return vmulq_f32(r, vrecpsq_f32(d, r)); }
    static inline float32x4_t silu4Neon(float32x4_t v)    { return vmulq_f32(v, rcp4Neon(vaddq_f32(vdupq_n_f32(1.0f), exp4Neon(vnegq_f32(v))))); }
    static inline float32x4_t sigmoid4Neon(float32x4_t v) { return rcp4Neon(vaddq_f32(vdupq_n_f32(1.0f), exp4Neon(vnegq_f32(v)))); }
    static inline float32x4_t tanh4Neon(float32x4_t v) {
        return vsubq_f32(vmulq_f32(vdupq_n_f32(2.0f), rcp4Neon(vaddq_f32(vdupq_n_f32(1.0f), exp4Neon(vmulq_f32(vdupq_n_f32(-2.0f), v))))), vdupq_n_f32(1.0f));
    }
    static inline float exp1Fast(float x)     { return vgetq_lane_f32(exp4Neon(vdupq_n_f32(x)), 0); }
    static inline float silu1Fast(float x)    { return vgetq_lane_f32(silu4Neon(vdupq_n_f32(x)), 0); }
    static inline float sigmoid1Fast(float x) { return vgetq_lane_f32(sigmoid4Neon(vdupq_n_f32(x)), 0); }
    static inline float tanh1Fast(float x)    { return vgetq_lane_f32(tanh4Neon(vdupq_n_f32(x)), 0); }
#else
    static inline float exp1Fast(float x)     { return std::exp(x); }
    static inline float silu1Fast(float x)    { return x / (1.0f + std::exp(-x)); }
    static inline float sigmoid1Fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
    static inline float tanh1Fast(float x)    { return std::tanh(x); }
#endif

    static inline void addChannelBias(float* __restrict__ mat, const float* __restrict__ bias, int C, int F) {
        for (int c = 0; c < C; ++c) {
            const float b = bias[c];
            float* __restrict__ row = mat + static_cast<size_t>(c * F);
#if FRETMIDI_USE_NEON
            const float32x4_t vb = vdupq_n_f32(b);
            int f = 0;
            for (; f + 3 < F; f += 4) vst1q_f32(row + f, vaddq_f32(vld1q_f32(row + f), vb));
            for (; f < F; ++f) row[f] += b;
#else
            for (int f = 0; f < F; ++f) row[f] += b;
#endif
        }
    }

    static inline void linearBias(int M, int N, int K, const float* W, const float* X, const float* B, float* Y, float beta = 0.0f) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f, W, K, X, N, beta, Y, N);
        addChannelBias(Y, B, M, N);
    }

    static inline void layerNormCF(const float* __restrict__ in, float* __restrict__ out,
                                   const float* __restrict__ g, const float* __restrict__ b, int D_, int N_) {
        const float invD = 1.0f / static_cast<float>(D_);
        alignas(16) float meanBuf[64]{}, invStdBuf[64]{};
        for (int d = 0; d < D_; ++d) {
            const float* __restrict__ row = in + static_cast<size_t>(d * N_);
#if FRETMIDI_USE_NEON
            int f = 0;
            for (; f + 3 < N_; f += 4) {
                const float32x4_t x0 = vld1q_f32(row + f);
                vst1q_f32(meanBuf + f, vaddq_f32(vld1q_f32(meanBuf + f), x0));
                vst1q_f32(invStdBuf + f, vfmaq_f32(vld1q_f32(invStdBuf + f), x0, x0));
            }
            for (; f < N_; ++f) { meanBuf[f] += row[f]; invStdBuf[f] += row[f] * row[f]; }
#else
            for (int f = 0; f < N_; ++f) { meanBuf[f] += row[f]; invStdBuf[f] += row[f] * row[f]; }
#endif
        }
        for (int f = 0; f < N_; ++f) {
            const float mu = meanBuf[f] * invD;
            meanBuf[f] = mu;
            invStdBuf[f] = 1.0f / std::sqrt(std::max(0.0f, invStdBuf[f] * invD - mu * mu) + 1e-5f);
        }
        for (int d = 0; d < D_; ++d) {
            const float* __restrict__ src = in + static_cast<size_t>(d * N_);
            float* __restrict__ dst = out + static_cast<size_t>(d * N_);
            const float gd = g[d], bd = b[d];
#if FRETMIDI_USE_NEON
            const float32x4_t vg = vdupq_n_f32(gd), vb = vdupq_n_f32(bd);
            int f = 0;
            for (; f + 3 < N_; f += 4)
                vst1q_f32(dst + f, vfmaq_f32(vb, vmulq_f32(vsubq_f32(vld1q_f32(src + f), vld1q_f32(meanBuf + f)), vld1q_f32(invStdBuf + f)), vg));
            for (; f < N_; ++f) dst[f] = (src[f] - meanBuf[f]) * invStdBuf[f] * gd + bd;
#else
            for (int f = 0; f < N_; ++f) dst[f] = (src[f] - meanBuf[f]) * invStdBuf[f] * gd + bd;
#endif
        }
    }

    static inline void softmaxRows(float* __restrict__ mat, int rows, int cols, const float* __restrict__ biasOpt, bool fastNeonExp = false) {
        for (int r = 0; r < rows; ++r) {
            float* __restrict__ row = mat + static_cast<size_t>(r * cols);
            float mx = -1e30f;
            if (biasOpt) {
                const float* __restrict__ bRow = biasOpt + static_cast<size_t>(r * cols);
                for (int c = 0; c < cols; ++c) { row[c] += bRow[c]; mx = std::max(mx, row[c]); }
            } else {
                for (int c = 0; c < cols; ++c) mx = std::max(mx, row[c]);
            }
            float sum = 0.0f;
#if FRETMIDI_USE_NEON
            if (fastNeonExp) {
                const float32x4_t vmx = vdupq_n_f32(mx);
                float32x4_t vs = vdupq_n_f32(0.0f);
                int c = 0;
                for (; c + 3 < cols; c += 4) { const float32x4_t e0 = exp4Neon(vsubq_f32(vld1q_f32(row + c), vmx)); vst1q_f32(row + c, e0); vs = vaddq_f32(vs, e0); }
                sum = vaddvq_f32(vs);
                for (; c < cols; ++c) { const float e = exp1Fast(row[c] - mx); row[c] = e; sum += e; }
            } else
#endif
            {
                (void)fastNeonExp;
                for (int c = 0; c < cols; ++c) { const float e = std::exp(row[c] - mx); row[c] = e; sum += e; }
            }
            const float inv = static_cast<float>(sum > 1e-12f) / std::max(1e-12f, sum);
            for (int c = 0; c < cols; ++c) row[c] *= inv;
        }
    }

    static inline void runMha(int H, int dh, int Nq, int Nk, float sc, const float* Q, const float* K, const float* V,
                              float* scores, const float* bias, int biasStep, float* out, bool fastExp = false) {
        const float* bPtr = bias;
        for (int h = 0; h < H; ++h) {
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, Nq, Nk, dh, sc, Q + static_cast<size_t>(h * dh * Nq), Nq, K + static_cast<size_t>(h * dh * Nk), Nk, 0.0f, scores, Nk);
            softmaxRows(scores, Nq, Nk, bPtr, fastExp);
            if (bPtr) bPtr += biasStep;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dh, Nq, Nk, 1.0f, V + static_cast<size_t>(h * dh * Nk), Nk, scores, Nk, 0.0f, out + static_cast<size_t>(h * dh * Nq), Nq);
        }
    }

    struct AxialAttnBlock {
        int D{64}, H{4}, dh{16}, dff{128}, nPitch{F_SEMI};
        std::vector<float> ln1G, ln1B, wQKV, bQKV, wOut, bOut, relBias, ln2G, ln2B, wF1, bF1, wF2, bF2, normCF, qkvCF, attnScores, ctxCF, ffnCF;

        void allocateScratch() {
            for (auto [v, sz] : std::initializer_list<std::pair<std::vector<float>*, int>>{
                     {&normCF, D * nPitch}, {&qkvCF, 3 * D * nPitch}, {&attnScores, nPitch * nPitch}, {&ctxCF, D * nPitch}, {&ffnCF, dff * nPitch}})
                v->assign(static_cast<size_t>(sz), 0.0f);
        }

        void runInPlace(float* __restrict__ cfBuf) {
            const int N = nPitch;
            layerNormCF(cfBuf, normCF.data(), ln1G.data(), ln1B.data(), D, N);
            linearBias(3 * D, N, D, wQKV.data(), normCF.data(), bQKV.data(), qkvCF.data());
            runMha(H, dh, N, N, 1.0f / std::sqrt(static_cast<float>(dh)), qkvCF.data(), qkvCF.data() + D * N, qkvCF.data() + 2 * D * N,
                   attnScores.data(), relBias.data(), N * N, ctxCF.data(), true);
            linearBias(D, N, D, wOut.data(), ctxCF.data(), bOut.data(), cfBuf, 1.0f);
            layerNormCF(cfBuf, normCF.data(), ln2G.data(), ln2B.data(), D, N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dff, N, D, 1.0f, wF1.data(), D, normCF.data(), N, 0.0f, ffnCF.data(), N);
            applyBiasResSiLU(ffnCF.data(), bF1.data(), nullptr, dff, N);
            linearBias(D, N, dff, wF2.data(), ffnCF.data(), bF2.data(), cfBuf, 1.0f);
        }
    };

    struct CausalPitchGRU {
        int D{64}, nPitch{F_SEMI};
        std::vector<float> lnG, lnB, wIh, bIh, wHh, bHh, bRZ, wProj, bProj, hState, normCF, gx, gh;

        void allocateScratch() {
            for (auto [v, sz] : std::initializer_list<std::pair<std::vector<float>*, int>>{
                     {&hState, D * nPitch}, {&normCF, D * nPitch}, {&gx, 3 * D * nPitch}, {&gh, 3 * D * nPitch}})
                v->assign(static_cast<size_t>(sz), 0.0f);
            bRZ.resize(static_cast<size_t>(2 * D));
            for (int j = 0; j < 2 * D; ++j) bRZ[static_cast<size_t>(j)] = bIh[static_cast<size_t>(j)] + bHh[static_cast<size_t>(j)];
        }
        void reset() { std::fill(hState.begin(), hState.end(), 0.0f); }

        void runInPlace(float* __restrict__ cfBuf) {
            const int N = nPitch;
            layerNormCF(cfBuf, normCF.data(), lnG.data(), lnB.data(), D, N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 3 * D, N, D, 1.0f, wIh.data(), D, normCF.data(), N, 0.0f, gx.data(), N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 3 * D, N, D, 1.0f, wHh.data(), D, hState.data(), N, 0.0f, gh.data(), N);
            for (int d = 0; d < D; ++d) {
                const float *gxR = gx.data() + static_cast<size_t>(d * N), *gxZ = gxR + D * N, *gxN = gxZ + D * N;
                const float *ghR = gh.data() + static_cast<size_t>(d * N), *ghZ = ghR + D * N, *ghN = ghZ + D * N;
                float* hRow = hState.data() + static_cast<size_t>(d * N);
                const float bR = bRZ[static_cast<size_t>(d)], bZ = bRZ[static_cast<size_t>(D + d)];
                const float bIn = bIh[static_cast<size_t>(2 * D + d)], bHn = bHh[static_cast<size_t>(2 * D + d)];
#if FRETMIDI_USE_NEON
                const float32x4_t one = vdupq_n_f32(1.0f), vbR = vdupq_n_f32(bR), vbZ = vdupq_n_f32(bZ), vbIn = vdupq_n_f32(bIn), vbHn = vdupq_n_f32(bHn);
                int f = 0;
                for (; f + 3 < N; f += 4) {
                    const float32x4_t r0 = sigmoid4Neon(vaddq_f32(vaddq_f32(vld1q_f32(gxR + f), vld1q_f32(ghR + f)), vbR));
                    const float32x4_t z0 = sigmoid4Neon(vaddq_f32(vaddq_f32(vld1q_f32(gxZ + f), vld1q_f32(ghZ + f)), vbZ));
                    const float32x4_t n0 = tanh4Neon(vfmaq_f32(vaddq_f32(vld1q_f32(gxN + f), vbIn), r0, vaddq_f32(vld1q_f32(ghN + f), vbHn)));
                    vst1q_f32(hRow + f, vfmaq_f32(vmulq_f32(vsubq_f32(one, z0), n0), z0, vld1q_f32(hRow + f)));
                }
                for (; f < N; ++f) {
                    const float r = sigmoid1Fast(gxR[f] + ghR[f] + bR), z = sigmoid1Fast(gxZ[f] + ghZ[f] + bZ);
                    hRow[f] = (1.0f - z) * tanh1Fast((gxN[f] + bIn) + r * (ghN[f] + bHn)) + z * hRow[f];
                }
#else
                for (int f = 0; f < N; ++f) {
                    const float r = sigmoid1Fast(gxR[f] + ghR[f] + bR), z = sigmoid1Fast(gxZ[f] + ghZ[f] + bZ);
                    hRow[f] = (1.0f - z) * tanh1Fast((gxN[f] + bIn) + r * (ghN[f] + bHn)) + z * hRow[f];
                }
#endif
            }
            linearBias(D, N, D, wProj.data(), hState.data(), bProj.data(), cfBuf, 1.0f);
        }
    };

    struct HexSlotSSM {
        static constexpr int K_SLOTS = 6;
        int D{80}, S{64}, H{4}, dh{16}, dff{128};
        float scale{0.25f}, rezeroGamma{0.15f};
        std::vector<float> slotQCF, inNormG, inNormB, wKIn, bKIn, wVIn, bVIn, wIh, bIh, wHh, bHh, bRZ;
        std::vector<float> strNorm1G, strNorm1B, wStrQkv, bStrQkv, wStrProj, bStrProj;
        std::vector<float> strNorm2G, strNorm2B, wStrFfn1, bStrFfn1, wStrFfn2, bStrFfn2;
        std::vector<float> wQOut, bQOut, wKOut, bKOut, wVOut, bVOut, wOutProj, bOutProj;
        std::array<float, K_SLOTS * F_SEMI> readBias{}, attnIn{}, attnOut{};
        std::array<float, K_SLOTS * K_SLOTS> attnStr{};
        std::vector<float> hState, hCF, kInCF, vInCF, slotsCF, sfCF, gx, gh, hsCF, qkvCF, ctxCF, ffnCF, qOutCF, kOutCF, vOutCF, upCF, dxCF;

        void allocateScratch(const std::vector<float>& rawSlotQ, const std::array<std::array<bool, 6>, F_SEMI>& rMask) {
            dh = S / std::max(1, H); scale = 1.0f / std::sqrt(static_cast<float>(dh));
            slotQCF.assign(static_cast<size_t>(S * K_SLOTS), 0.0f);
            for (int k = 0; k < K_SLOTS; ++k) {
                for (int c = 0; c < S; ++c) slotQCF[static_cast<size_t>(c * K_SLOTS + k)] = rawSlotQ[static_cast<size_t>(k * S + c)];
                for (int p = 0; p < F_SEMI; ++p) readBias[static_cast<size_t>(k * F_SEMI + p)] = -1e4f * static_cast<float>(!rMask[static_cast<size_t>(p)][static_cast<size_t>(k)]);
            }
            bRZ.resize(static_cast<size_t>(2 * S));
            for (int j = 0; j < 2 * S; ++j) bRZ[static_cast<size_t>(j)] = bIh[static_cast<size_t>(j)] + bHh[static_cast<size_t>(j)];
            for (auto [v, sz] : std::initializer_list<std::pair<std::vector<float>*, int>>{
                     {&hState, S * K_SLOTS}, {&hCF, D * F_SEMI}, {&kInCF, S * F_SEMI}, {&vInCF, S * F_SEMI},
                     {&slotsCF, S * K_SLOTS}, {&sfCF, S * K_SLOTS}, {&gx, 3 * S * K_SLOTS}, {&gh, 3 * S * K_SLOTS},
                     {&hsCF, S * K_SLOTS}, {&qkvCF, 3 * S * K_SLOTS}, {&ctxCF, S * K_SLOTS}, {&ffnCF, dff * K_SLOTS},
                     {&qOutCF, S * F_SEMI}, {&kOutCF, S * K_SLOTS}, {&vOutCF, S * K_SLOTS}, {&upCF, S * F_SEMI}, {&dxCF, D * F_SEMI}})
                v->assign(static_cast<size_t>(sz), 0.0f);
        }
        void reset() { std::fill(hState.begin(), hState.end(), 0.0f); }

        void runInPlace(float* __restrict__ cfBuf) {
            constexpr int P = F_SEMI;
            layerNormCF(cfBuf, hCF.data(), inNormG.data(), inNormB.data(), D, P);
            linearBias(S, P, D, wKIn.data(), hCF.data(), bKIn.data(), kInCF.data());
            linearBias(S, P, D, wVIn.data(), hCF.data(), bVIn.data(), vInCF.data());
            runMha(H, dh, K_SLOTS, P, scale, slotQCF.data(), kInCF.data(), vInCF.data(), attnIn.data(), readBias.data(), 0, slotsCF.data());
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 3 * S, K_SLOTS, S, 1.0f, wIh.data(), S, slotsCF.data(), K_SLOTS, 0.0f, gx.data(), K_SLOTS);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 3 * S, K_SLOTS, S, 1.0f, wHh.data(), S, hState.data(), K_SLOTS, 0.0f, gh.data(), K_SLOTS);
            for (int d = 0; d < S; ++d) {
                const float *gxR = gx.data() + static_cast<size_t>(d * K_SLOTS), *gxZ = gxR + S * K_SLOTS, *gxN = gxZ + S * K_SLOTS;
                const float *ghR = gh.data() + static_cast<size_t>(d * K_SLOTS), *ghZ = ghR + S * K_SLOTS, *ghN = ghZ + S * K_SLOTS;
                float *hRow = hState.data() + static_cast<size_t>(d * K_SLOTS), *sfRow = sfCF.data() + static_cast<size_t>(d * K_SLOTS);
                const float *sRow = slotsCF.data() + static_cast<size_t>(d * K_SLOTS);
                const float bR = bRZ[static_cast<size_t>(d)], bZ = bRZ[static_cast<size_t>(S + d)];
                const float bIn = bIh[static_cast<size_t>(2 * S + d)], bHn = bHh[static_cast<size_t>(2 * S + d)];
                for (int k = 0; k < K_SLOTS; ++k) {
                    const float r = 1.0f / (1.0f + std::exp(-(gxR[k] + ghR[k] + bR))), z = 1.0f / (1.0f + std::exp(-(gxZ[k] + ghZ[k] + bZ)));
                    const float hNew = (1.0f - z) * std::tanh((gxN[k] + bIn) + r * (ghN[k] + bHn)) + z * hRow[k];
                    hRow[k] = hNew; sfRow[k] = sRow[k] + hNew;
                }
            }
            layerNormCF(sfCF.data(), hsCF.data(), strNorm1G.data(), strNorm1B.data(), S, K_SLOTS);
            linearBias(3 * S, K_SLOTS, S, wStrQkv.data(), hsCF.data(), bStrQkv.data(), qkvCF.data());
            runMha(H, dh, K_SLOTS, K_SLOTS, scale, qkvCF.data(), qkvCF.data() + S * K_SLOTS, qkvCF.data() + 2 * S * K_SLOTS, attnStr.data(), nullptr, 0, ctxCF.data());
            linearBias(S, K_SLOTS, S, wStrProj.data(), ctxCF.data(), bStrProj.data(), sfCF.data(), 1.0f);
            layerNormCF(sfCF.data(), hsCF.data(), strNorm2G.data(), strNorm2B.data(), S, K_SLOTS);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dff, K_SLOTS, S, 1.0f, wStrFfn1.data(), S, hsCF.data(), K_SLOTS, 0.0f, ffnCF.data(), K_SLOTS);
            applyBiasResSiLU(ffnCF.data(), bStrFfn1.data(), nullptr, dff, K_SLOTS);
            linearBias(S, K_SLOTS, dff, wStrFfn2.data(), ffnCF.data(), bStrFfn2.data(), sfCF.data(), 1.0f);

            linearBias(S, P, D, wQOut.data(), hCF.data(), bQOut.data(), qOutCF.data());
            linearBias(S, K_SLOTS, S, wKOut.data(), sfCF.data(), bKOut.data(), kOutCF.data());
            linearBias(S, K_SLOTS, S, wVOut.data(), sfCF.data(), bVOut.data(), vOutCF.data());
            runMha(H, dh, P, K_SLOTS, scale, qOutCF.data(), kOutCF.data(), vOutCF.data(), attnOut.data(), nullptr, 0, upCF.data());
            linearBias(D, P, S, wOutProj.data(), upCF.data(), bOutProj.data(), dxCF.data());
            for (int i = 0; i < D * P; ++i) cfBuf[i] += rezeroGamma * dxCF[static_cast<size_t>(i)];
        }
    };

    bool loadFromMemory(const uint8_t* data, size_t sizeBytes) {
        if (!data || sizeBytes < 20 || std::memcmp(data, "FMTW", 4) != 0) return false;
        size_t pos = 4;
        auto readU32 = [&]() -> uint32_t { uint32_t v = 0; std::memcpy(&v, data + pos, 4); pos += 4; return v; };
        auto readMany = [&](std::initializer_list<std::pair<std::vector<float>*, size_t>> list) -> bool {
            for (const auto& [dst, count] : list) {
                if (pos + count * sizeof(float) > sizeBytes) return false;
                dst->resize(count); std::memcpy(dst->data(), data + pos, count * sizeof(float)); pos += count * sizeof(float);
            }
            return true;
        };

        if (readU32() != ARCH_VERSION) return false;
        cFine = static_cast<int>(readU32()); cSemi = static_cast<int>(readU32());
        const uint32_t numLayers = readU32();
        if (numLayers != 32u && numLayers != 33u) return false;
        numTBlocks = 4 + static_cast<int>(numLayers == 33u);

        size_t maxColElems = 0;
        auto readLayer = [&](Layer& dst, int maxF) -> bool {
            if (pos + 24 > sizeBytes) return false;
            dst.cOut = static_cast<int>(readU32()); dst.cIn = static_cast<int>(readU32());
            dst.kF = static_cast<int>(readU32());   dst.kT = static_cast<int>(readU32());
            const uint32_t wCount = readU32(), bCount = readU32();
            if (pos + static_cast<size_t>(wCount + bCount) * sizeof(float) > sizeBytes) return false;
            const float* rawW = reinterpret_cast<const float*>(data + pos);
            pos += static_cast<size_t>(wCount) * sizeof(float);
            const int K = dst.kT * dst.kF * dst.cIn;
            dst.wPacked.assign(static_cast<size_t>(dst.cOut * K), 0.0f);
            for (int co = 0; co < dst.cOut; ++co)
                for (int kt = 0; kt < dst.kT; ++kt)
                    for (int kf = 0; kf < dst.kF; ++kf)
                        for (int ci = 0; ci < dst.cIn; ++ci)
                            dst.wPacked[static_cast<size_t>(co * K + (kt * dst.kF + kf) * dst.cIn + ci)] =
                                rawW[(((static_cast<size_t>(co) * dst.cIn + ci) * dst.kF + kf) * dst.kT) + kt];
            maxColElems = std::max(maxColElems, static_cast<size_t>(K) * static_cast<size_t>(maxF));
            dst.bias.resize(bCount);
            std::memcpy(dst.bias.data(), data + pos, static_cast<size_t>(bCount) * sizeof(float));
            pos += static_cast<size_t>(bCount) * sizeof(float);
            return true;
        };

        struct LSpec { Layer* l; int f; };
        const LSpec preT[] = {{&inConv, F_FINE}, {&fLocal, F_FINE}, {&fOctave, F_FINE}, {&fFifth, F_FINE}, {&fastSkipProj, F_SEMI}, {&semiProj, F_SEMI}};
        const LSpec postT[] = {
            {&sLocal, F_SEMI}, {&preFrameHead, F_SEMI}, {&onsetConv, F_SEMI}, {&onsetRefConv, F_SEMI}, {&onsetHead, F_SEMI},
            {&offsetConv, F_SEMI}, {&offsetHead, F_SEMI}, {&frameFuse, F_SEMI}, {&frameHead, F_SEMI}, {&fineFuse, F_FINE},
            {&fineHead, F_FINE}, {&stringConv, F_SEMI}, {&stringFourth, F_SEMI}, {&stringThird, F_SEMI}, {&stringHead, F_SEMI},
            {&velConv, F_SEMI}, {&velHead, F_SEMI}, {&articConv, F_SEMI}, {&articHead, F_SEMI}, {&rlsConv, F_SEMI}, {&rlsHead, F_SEMI}, {&ageHead, F_SEMI}};
        for (auto s : preT) if (!readLayer(*s.l, s.f)) return false;
        for (int i = 0; i < numTBlocks; ++i) if (!readLayer(tBlocks[static_cast<size_t>(i)], F_SEMI)) return false;
        for (auto s : postT) if (!readLayer(*s.l, s.f)) return false;

        static constexpr int kOpenMidi[6] = {40, 45, 50, 55, 59, 64};
        setOpenStrings(kOpenMidi);

        if (pos + 8 > sizeBytes) return false;
        cSkip = static_cast<int>(readU32());
        pitchAttnBlocks.resize(readU32());
        for (auto& blk : pitchAttnBlocks) {
            if (pos + 16 > sizeBytes) return false;
            blk.D = static_cast<int>(readU32()); blk.H = static_cast<int>(readU32());
            blk.dh = blk.D / std::max(1, blk.H); blk.dff = static_cast<int>(readU32()); blk.nPitch = static_cast<int>(readU32());
            const size_t D = static_cast<size_t>(blk.D), DF = static_cast<size_t>(blk.dff);
            if (!readMany({{&blk.ln1G, D}, {&blk.ln1B, D}, {&blk.wQKV, 3 * D * D}, {&blk.bQKV, 3 * D}, {&blk.wOut, D * D}, {&blk.bOut, D},
                           {&blk.relBias, static_cast<size_t>(blk.H * blk.nPitch * blk.nPitch)}, {&blk.ln2G, D}, {&blk.ln2B, D},
                           {&blk.wF1, DF * D}, {&blk.bF1, DF}, {&blk.wF2, D * DF}, {&blk.bF2, D}})) return false;
            blk.allocateScratch();
        }

        if (pos + 8 > sizeBytes) return false;
        pitchGru.D = static_cast<int>(readU32()); pitchGru.nPitch = static_cast<int>(readU32());
        const size_t gD = static_cast<size_t>(pitchGru.D);
        if (!readMany({{&pitchGru.lnG, gD}, {&pitchGru.lnB, gD}, {&pitchGru.wIh, 3 * gD * gD}, {&pitchGru.bIh, 3 * gD},
                       {&pitchGru.wHh, 3 * gD * gD}, {&pitchGru.bHh, 3 * gD}, {&pitchGru.wProj, gD * gD}, {&pitchGru.bProj, gD}})) return false;
        pitchGru.allocateScratch();

        if (pos + 16 > sizeBytes) return false;
        hexSlot.D = static_cast<int>(readU32()); hexSlot.S = static_cast<int>(readU32());
        hexSlot.H = static_cast<int>(readU32()); hexSlot.dff = static_cast<int>(readU32());
        const size_t hD = static_cast<size_t>(hexSlot.D), hS = static_cast<size_t>(hexSlot.S), hFFN = static_cast<size_t>(hexSlot.dff);
        std::vector<float> rawSlotQ, rawGamma;
        if (!readMany({{&rawSlotQ, 6u * hS}, {&hexSlot.inNormG, hD}, {&hexSlot.inNormB, hD}, {&hexSlot.wKIn, hS * hD}, {&hexSlot.bKIn, hS},
                       {&hexSlot.wVIn, hS * hD}, {&hexSlot.bVIn, hS}, {&hexSlot.wIh, 3u * hS * hS}, {&hexSlot.bIh, 3u * hS},
                       {&hexSlot.wHh, 3u * hS * hS}, {&hexSlot.bHh, 3u * hS}, {&hexSlot.strNorm1G, hS}, {&hexSlot.strNorm1B, hS},
                       {&hexSlot.wStrQkv, 3u * hS * hS}, {&hexSlot.bStrQkv, 3u * hS}, {&hexSlot.wStrProj, hS * hS}, {&hexSlot.bStrProj, hS},
                       {&hexSlot.strNorm2G, hS}, {&hexSlot.strNorm2B, hS}, {&hexSlot.wStrFfn1, hFFN * hS}, {&hexSlot.bStrFfn1, hFFN},
                       {&hexSlot.wStrFfn2, hS * hFFN}, {&hexSlot.bStrFfn2, hS}, {&hexSlot.wQOut, hS * hD}, {&hexSlot.bQOut, hS},
                       {&hexSlot.wKOut, hS * hS}, {&hexSlot.bKOut, hS}, {&hexSlot.wVOut, hS * hS}, {&hexSlot.bVOut, hS},
                       {&hexSlot.wOutProj, hD * hS}, {&hexSlot.bOutProj, hD}, {&rawGamma, 1u}})) return false;
        hexSlot.rezeroGamma = rawGamma[0];
        hexSlot.allocateScratch(rawSlotQ, strOutReachMask);

        fineFuseFineW.assign(static_cast<size_t>(cFine * 3 * cFine), 0.0f);
        fineFuseSemiW.assign(static_cast<size_t>(3 * cFine * cSemi), 0.0f);
        const int ffK = 3 * (cFine + cSemi);
        for (int co = 0; co < cFine; ++co) {
            const float* wRow = fineFuse.wPacked.data() + static_cast<size_t>(co * ffK);
            for (int kf = 0; kf < 3; ++kf) {
                const float* tap = wRow + static_cast<size_t>(kf * (cFine + cSemi));
                std::memcpy(fineFuseFineW.data() + static_cast<size_t>(co * 3 * cFine + kf * cFine), tap, static_cast<size_t>(cFine) * sizeof(float));
                std::memcpy(fineFuseSemiW.data() + static_cast<size_t>((kf * cFine + co) * cSemi), tap + cFine, static_cast<size_t>(cSemi) * sizeof(float));
            }
        }

        for (auto [v, sz] : std::initializer_list<std::pair<std::vector<float>*, size_t>>{
                 {&bufFineA, static_cast<size_t>(cFine * F_FINE)}, {&bufFineB, static_cast<size_t>(cFine * F_FINE)},
                 {&bufSemiA, static_cast<size_t>(cSemi * F_SEMI)}, {&bufSemiB, static_cast<size_t>(cSemi * F_SEMI)},
                 {&bufSkip, static_cast<size_t>(std::max(1, cSkip) * F_SEMI)}, {&bufOffsetHidden, static_cast<size_t>(32 * F_SEMI)},
                 {&bufFrameCat, static_cast<size_t>((cSemi + cSkip + 2) * F_SEMI)}, {&bufFineSemiABC, static_cast<size_t>(3 * cFine * F_SEMI)},
                 {&bufStrideIn, static_cast<size_t>(cFine * 3 * F_SEMI)}, {&bufCol, std::max<size_t>(maxColElems, static_cast<size_t>(3 * cFine * F_FINE))},
                 {&bufPreOnsetH, static_cast<size_t>(cSemi * F_SEMI)}, {&bufOnsetRefCat, static_cast<size_t>((cSemi + 5) * F_SEMI)},
                 {&bufOnsetXo, static_cast<size_t>(cSemi * F_SEMI)}, {&bufStrHidden, static_cast<size_t>(std::max(1, stringConv.cOut) * F_SEMI)},
                 {&bufStrHiddenB, static_cast<size_t>(std::max(1, stringConv.cOut) * F_SEMI)}, {&bufStrLogits, static_cast<size_t>(6 * F_SEMI)},
                 {&bufVelCat, static_cast<size_t>((cSemi + 3) * F_SEMI)}, {&bufVelHidden, static_cast<size_t>(std::max(1, velConv.cOut) * F_SEMI)},
                 {&bufArticCat, static_cast<size_t>((cSemi + cSkip) * F_SEMI)}, {&bufArticHidden, static_cast<size_t>(std::max(1, articConv.cOut) * F_SEMI)},
                 {&bufArticLogits, static_cast<size_t>(4 * F_SEMI)}, {&bufRlsHidden, static_cast<size_t>(std::max(1, rlsConv.cOut) * F_SEMI)},
                 {&bufRlsOut, static_cast<size_t>(4 * F_SEMI)}})
            v->assign(sz, 0.0f);

        static constexpr int kRingDilations[MAX_T_RINGS] = {1, 2, 4, 8, 16, 1, 1, 1, 1};
        const int ringCh[MAX_T_RINGS] = {cSemi, cSemi, cSemi, cSemi, cSemi, cSemi + cSkip, cSemi, cSemi + cSkip + 4, cSemi + cSkip + 15};
        for (int i = 0; i < MAX_T_RINGS; ++i) {
            const size_t iu = static_cast<size_t>(i);
            tRingLen[iu] = 2 * kRingDilations[i] + 1; tRingElems[iu] = ringCh[i] * F_SEMI;
            tRing[iu].assign(static_cast<size_t>(tRingLen[iu] * tRingElems[iu]), 0.0f); tWritePos[iu] = 0;
        }
        loaded = true; reset();
        return true;
    }

    bool isLoaded() const { return loaded; }
    int getArchVersion() const { return ARCH_VERSION; }
    int getInputChannels() const { return CausalFrontend::N_CHANNELS; }
    bool hasDualHeadV14() const { return true; }

    void setOpenStrings(const int openMidi[6]) noexcept {
        if (!openMidi) return;
        for (int s = 0; s < F_SEMI; ++s) {
            const int m = CausalFrontend::MIDI_MIN + s;
            for (int k = 0; k < 6; ++k) {
                const int lo = static_cast<int>(k == 0) * std::min(36, openMidi[0]) + static_cast<int>(k != 0) * openMidi[k];
                strOutReachMask[static_cast<size_t>(s)][static_cast<size_t>(k)] = (m >= lo && m <= openMidi[k] + 24);
            }
        }
    }

    void reset() {
        for (size_t i = 0; i < MAX_T_RINGS; ++i) { std::fill(tRing[i].begin(), tRing[i].end(), 0.0f); tWritePos[i] = 0; }
        for (auto& row : preFrameRing) row.fill(0.0f);
        pfRingPos = 0; pitchGru.reset(); hexSlot.reset();
    }

    void step(const float* inFeats, float* frameOut, float* onsetOut, float* fineOut,
              bool applySigmoid = true, float* offsetOut = nullptr, float* stringOut = nullptr,
              float* velOut = nullptr, float* articOut = nullptr, float* reattackOut = nullptr, float* ageOut = nullptr) {
        if (!loaded) return;
        auto pool3 = [&](int chStart, int nCh, float* dst) {
            constexpr float kInv3 = 1.0f / 3.0f;
            for (int c = 0; c < nCh; ++c) {
                const float* src = inFeats + static_cast<size_t>((chStart + c) * F_FINE);
                float* row = dst + static_cast<size_t>(c * F_SEMI);
                for (int s = 0; s < F_SEMI; ++s) row[s] = (src[3 * s] + src[3 * s + 1] + src[3 * s + 2]) * kInv3;
            }
        };
        std::array<float, 3 * F_SEMI> rawAbsH123{};
        std::array<float, 4 * F_SEMI> rawStrTimbre{};
        std::array<float, 12 * F_SEMI> rawRls53{};
        if (velOut)    pool3(1, 3, rawAbsH123.data());
        if (stringOut) pool3(56, 4, rawStrTimbre.data());
        pool3(60, 12, rawRls53.data());

        convFreq1D(inConv, inFeats, bufFineA.data(), F_FINE, 1, nullptr);
        convFreq1D(fLocal, bufFineA.data(), bufFineB.data(), F_FINE, 1, bufFineA.data());
        convFreq1D(fOctave, bufFineB.data(), bufFineA.data(), F_FINE, 36, bufFineB.data());
        convFreq1D(fFifth, bufFineA.data(), bufFineB.data(), F_FINE, 21, bufFineA.data());

        for (int c = 0; c < cFine; ++c) {
            const float* src = bufFineB.data() + static_cast<size_t>(c * F_FINE);
            float *d0 = bufStrideIn.data() + static_cast<size_t>(c * F_SEMI), *d1 = d0 + cFine * F_SEMI, *d2 = d1 + cFine * F_SEMI;
            for (int s = 0; s < F_SEMI; ++s) { d0[s] = src[3 * s]; d1[s] = src[3 * s + 1]; d2[s] = src[3 * s + 2]; }
        }
        const int strideK = 3 * cFine;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, cSkip, F_SEMI, strideK, 1.0f, fastSkipProj.wPacked.data(), strideK, bufStrideIn.data(), F_SEMI, 0.0f, bufSkip.data(), F_SEMI);
        applyBiasResSiLU(bufSkip.data(), fastSkipProj.bias.data(), nullptr, cSkip, F_SEMI);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, cSemi, F_SEMI, strideK, 1.0f, semiProj.wPacked.data(), strideK, bufStrideIn.data(), F_SEMI, 0.0f, bufSemiA.data(), F_SEMI);
        applyBiasResSiLU(bufSemiA.data(), semiProj.bias.data(), nullptr, cSemi, F_SEMI);

        static constexpr int kDilations[5] = {1, 2, 4, 8, 16};
        float *curS = bufSemiA.data(), *nxtS = bufSemiB.data();
        for (int i = 0; i < 2; ++i) { causalTempBlock(i, tBlocks[static_cast<size_t>(i)], kDilations[i], curS, nxtS, curS); std::swap(curS, nxtS); }
        if (!pitchAttnBlocks.empty()) pitchAttnBlocks[0].runInPlace(curS);
        for (int i = 2; i < numTBlocks; ++i) { causalTempBlock(i, tBlocks[static_cast<size_t>(i)], kDilations[i], curS, nxtS, curS); std::swap(curS, nxtS); }
        pitchGru.runInPlace(curS); hexSlot.runInPlace(curS);

        convFreq1D(sLocal, curS, nxtS, F_SEMI, 1, curS); std::swap(curS, nxtS);
        for (size_t a = 1u; a < pitchAttnBlocks.size(); ++a) pitchAttnBlocks[a].runInPlace(curS);

        std::array<float, F_SEMI> pfBuf{}, offsetLogitsLocal{};
        conv1x1ToSingle(preFrameHead, curS, pfBuf.data(), F_SEMI);
        applySigmoidInPlace(pfBuf.data(), F_SEMI);
        const auto &pfLag1 = preFrameRing[static_cast<size_t>((pfRingPos + 4) % 5)], &pfLag2 = preFrameRing[static_cast<size_t>((pfRingPos + 3) % 5)], &pfLag4 = preFrameRing[static_cast<size_t>((pfRingPos + 1) % 5)];

        causalTempBlock(6, offsetConv, 1, curS, bufOffsetHidden.data(), nullptr);
        conv1x1ToSingle(offsetHead, bufOffsetHidden.data(), offsetLogitsLocal.data(), F_SEMI);
        if (offsetOut) std::memcpy(offsetOut, offsetLogitsLocal.data(), F_SEMI * sizeof(float));
        std::array<float, F_SEMI> offProbLocal = offsetLogitsLocal;
        applySigmoidInPlace(offProbLocal.data(), F_SEMI);

        {
            float* dst = writeRingHead(5);
            std::memcpy(dst, curS, static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
            std::memcpy(dst + cSemi * F_SEMI, bufSkip.data(), static_cast<size_t>(cSkip * F_SEMI) * sizeof(float));
            causalTempBlockRun(5, onsetConv, 1, bufPreOnsetH.data(), curS);
        }

        std::memcpy(bufOnsetRefCat.data(), bufPreOnsetH.data(), static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
        float *rowPf = bufOnsetRefCat.data() + cSemi * F_SEMI, *rowD1 = rowPf + F_SEMI, *rowD2 = rowD1 + F_SEMI, *rowD4 = rowD2 + F_SEMI, *rowOff = rowD4 + F_SEMI;
        for (size_t s = 0; s < F_SEMI; ++s) {
            const float p = pfBuf[s];
            rowPf[s] = p; rowD1[s] = std::max(0.0f, p - pfLag1[s]); rowD2[s] = std::max(0.0f, p - pfLag2[s]);
            rowD4[s] = std::max(0.0f, p - pfLag4[s]); rowOff[s] = offProbLocal[s];
        }
        preFrameRing[static_cast<size_t>(pfRingPos)] = pfBuf; pfRingPos = (pfRingPos + 1) % 5;

        convFreq1D(onsetRefConv, bufOnsetRefCat.data(), bufOnsetXo.data(), F_SEMI, 1, bufPreOnsetH.data());
        conv1x1ToSingle(onsetHead, bufOnsetXo.data(), onsetOut, F_SEMI);

        std::memcpy(bufFrameCat.data(), curS, static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
        std::memcpy(bufFrameCat.data() + cSemi * F_SEMI, bufSkip.data(), static_cast<size_t>(cSkip * F_SEMI) * sizeof(float));
        float *onProbRow = bufFrameCat.data() + (cSemi + cSkip) * F_SEMI, *offProbRow = onProbRow + F_SEMI;
        std::memcpy(onProbRow, onsetOut, F_SEMI * sizeof(float));
        applySigmoidInPlace(onProbRow, F_SEMI);
        std::memcpy(offProbRow, offProbLocal.data(), F_SEMI * sizeof(float));
        convFreq1D(frameFuse, bufFrameCat.data(), nxtS, F_SEMI, 1, nullptr);
        conv1x1ToSingle(frameHead, nxtS, frameOut, F_SEMI);
        float* fineContextSemi = nxtS;

        {
            std::array<float, F_SEMI> frProbLocal{};
            std::memcpy(frProbLocal.data(), frameOut, F_SEMI * sizeof(float));
            applySigmoidInPlace(frProbLocal.data(), F_SEMI);
            float* dst = writeRingHead(8);
            size_t off = 0;
            for (auto [src, cnt] : std::initializer_list<std::pair<const float*, int>>{
                     {fineContextSemi, cSemi * F_SEMI}, {bufSkip.data(), cSkip * F_SEMI}, {rawRls53.data(), 12 * F_SEMI},
                     {onProbRow, F_SEMI}, {frProbLocal.data(), F_SEMI}, {offProbLocal.data(), F_SEMI}}) {
                std::memcpy(dst + off, src, static_cast<size_t>(cnt) * sizeof(float)); off += static_cast<size_t>(cnt);
            }
            causalTempBlockRun(8, rlsConv, 1, bufRlsHidden.data(), nullptr);
            linearBias(4, F_SEMI, rlsConv.cOut, rlsHead.wPacked.data(), bufRlsHidden.data(), rlsHead.bias.data(), bufRlsOut.data());
            for (int s = 0; s < F_SEMI; ++s) {
                frameOut[s] += bufRlsOut[static_cast<size_t>(s)]; onsetOut[s] += bufRlsOut[static_cast<size_t>(F_SEMI + s)];
                if (offsetOut)   offsetOut[s] += bufRlsOut[static_cast<size_t>(2 * F_SEMI + s)];
                if (reattackOut) reattackOut[s] = onsetOut[s] + bufRlsOut[static_cast<size_t>(3 * F_SEMI + s)];
            }
            if (ageOut) conv1x1ToSingle(ageHead, bufRlsHidden.data(), ageOut, F_SEMI);
        }

        if (stringOut) {
            float* dst7 = writeRingHead(7);
            std::memcpy(dst7, fineContextSemi, static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
            std::memcpy(dst7 + cSemi * F_SEMI, bufSkip.data(), static_cast<size_t>(cSkip * F_SEMI) * sizeof(float));
            std::memcpy(dst7 + (cSemi + cSkip) * F_SEMI, rawStrTimbre.data(), 4 * F_SEMI * sizeof(float));
            causalTempBlockRun(7, stringConv, 1, bufStrHidden.data(), nullptr);
            convFreq1D(stringFourth, bufStrHidden.data(), bufStrHiddenB.data(), F_SEMI, 5, bufStrHidden.data());
            convFreq1D(stringThird, bufStrHiddenB.data(), bufStrHidden.data(), F_SEMI, 4, bufStrHiddenB.data());
            linearBias(6, F_SEMI, stringConv.cOut, stringHead.wPacked.data(), bufStrHidden.data(), stringHead.bias.data(), bufStrLogits.data());
            for (int s = 0; s < F_SEMI; ++s) {
                float* dst = stringOut + static_cast<size_t>(s * 6);
                float mx = -1e30f;
                for (int k = 0; k < 6; ++k) {
                    const float ok = static_cast<float>(strOutReachMask[static_cast<size_t>(s)][static_cast<size_t>(k)]);
                    dst[k] = ok * bufStrLogits[static_cast<size_t>(k * F_SEMI + s)] + (1.0f - ok) * -1e4f; mx = std::max(mx, dst[k]);
                }
                if (applySigmoid) {
                    float sum = 0.0f;
                    for (int k = 0; k < 6; ++k) { dst[k] = static_cast<float>(strOutReachMask[static_cast<size_t>(s)][static_cast<size_t>(k)]) * exp1Fast(dst[k] - mx); sum += dst[k]; }
                    const float inv = static_cast<float>(sum > 1e-12f) / std::max(1e-12f, sum);
                    for (int k = 0; k < 6; ++k) dst[k] *= inv;
                }
            }
        }

        if (velOut) {
            std::memcpy(bufVelCat.data(), bufOnsetXo.data(), static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
            std::memcpy(bufVelCat.data() + cSemi * F_SEMI, rawAbsH123.data(), 3 * F_SEMI * sizeof(float));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, velConv.cOut, F_SEMI, cSemi + 3, 1.0f, velConv.wPacked.data(), cSemi + 3, bufVelCat.data(), F_SEMI, 0.0f, bufVelHidden.data(), F_SEMI);
            applyBiasResSiLU(bufVelHidden.data(), velConv.bias.data(), nullptr, velConv.cOut, F_SEMI);
            conv1x1ToSingle(velHead, bufVelHidden.data(), velOut, F_SEMI);
            if (applySigmoid) applySigmoidInPlace(velOut, F_SEMI);
        }

        if (articOut) {
            std::memcpy(bufArticCat.data(), fineContextSemi, static_cast<size_t>(cSemi * F_SEMI) * sizeof(float));
            std::memcpy(bufArticCat.data() + cSemi * F_SEMI, bufSkip.data(), static_cast<size_t>(cSkip * F_SEMI) * sizeof(float));
            convFreq1D(articConv, bufArticCat.data(), bufArticHidden.data(), F_SEMI, 1, nullptr);
            linearBias(4, F_SEMI, articConv.cOut, articHead.wPacked.data(), bufArticHidden.data(), articHead.bias.data(), bufArticLogits.data());
            for (int s = 0; s < F_SEMI; ++s) {
                float* dst = articOut + static_cast<size_t>(s * 4);
                float mx = -1e30f;
                for (int k = 0; k < 4; ++k) { dst[k] = bufArticLogits[static_cast<size_t>(k * F_SEMI + s)]; mx = std::max(mx, dst[k]); }
                if (applySigmoid) {
                    float sum = 0.0f;
                    for (int k = 0; k < 4; ++k) { dst[k] = exp1Fast(dst[k] - mx); sum += dst[k]; }
                    const float inv = static_cast<float>(sum > 1e-12f) / std::max(1e-12f, sum);
                    for (int k = 0; k < 4; ++k) dst[k] *= inv;
                }
            }
        }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 3 * cFine, F_SEMI, cSemi, 1.0f, fineFuseSemiW.data(), cSemi, fineContextSemi, F_SEMI, 0.0f, bufFineSemiABC.data(), F_SEMI);
        for (int co = 0; co < cFine; ++co) {
            const float *A = bufFineSemiABC.data() + static_cast<size_t>(co * F_SEMI), *B = A + cFine * F_SEMI, *C = B + cFine * F_SEMI;
            float* dst = bufFineA.data() + static_cast<size_t>(co * F_FINE);
            for (int s = 0; s < F_SEMI; ++s) {
                const float aPrev = static_cast<float>(s > 0) * A[std::max(0, s - 1)], cNext = static_cast<float>(s + 1 < F_SEMI) * C[std::min(F_SEMI - 1, s + 1)];
                dst[3 * s] = aPrev + B[s] + C[s]; dst[3 * s + 1] = A[s] + B[s] + C[s]; dst[3 * s + 2] = A[s] + B[s] + cNext;
            }
        }
        const int fineSlice = cFine * F_FINE;
        for (int k = -1; k <= 1; ++k) packShiftedSlice(bufFineB.data(), bufCol.data() + (k + 1) * fineSlice, cFine, F_FINE, k);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, cFine, F_FINE, 3 * cFine, 1.0f, fineFuseFineW.data(), 3 * cFine, bufCol.data(), F_FINE, 1.0f, bufFineA.data(), F_FINE);
        applyBiasResSiLU(bufFineA.data(), fineFuse.bias.data(), nullptr, cFine, F_FINE);
        conv1x1ToSingle(fineHead, bufFineA.data(), fineOut, F_FINE);

        if (applySigmoid) {
            applySigmoidInPlace(frameOut, F_SEMI); applySigmoidInPlace(onsetOut, F_SEMI); applySigmoidInPlace(fineOut, F_FINE);
            for (float* p : {offsetOut, reattackOut, ageOut}) if (p) applySigmoidInPlace(p, F_SEMI);
        }
    }

private:
    float* writeRingHead(int idx) { return tRing[static_cast<size_t>(idx)].data() + static_cast<size_t>(tWritePos[static_cast<size_t>(idx)] * tRingElems[static_cast<size_t>(idx)]); }

    static inline void applySigmoidInPlace(float* __restrict__ x, int n) {
#if FRETMIDI_USE_NEON
        int i = 0;
        for (; i + 3 < n; i += 4) vst1q_f32(x + i, sigmoid4Neon(vld1q_f32(x + i)));
        for (; i < n; ++i) x[i] = sigmoid1Fast(x[i]);
#else
        for (int i = 0; i < n; ++i) x[i] = sigmoid1Fast(x[i]);
#endif
    }

    static inline void applyBiasResSiLU(float* __restrict__ out, const float* __restrict__ bias,
                                        const float* __restrict__ residual, int cOut, int F) {
        for (int c = 0; c < cOut; ++c) {
            const float b = bias[c];
            float* __restrict__ row = out + static_cast<size_t>(c * F);
            const float* __restrict__ res = residual ? (residual + static_cast<size_t>(c * F)) : nullptr;
#if FRETMIDI_USE_NEON
            const float32x4_t vb = vdupq_n_f32(b);
            int f = 0;
            if (res) {
                for (; f + 3 < F; f += 4) vst1q_f32(row + f, silu4Neon(vaddq_f32(vaddq_f32(vld1q_f32(row + f), vb), vld1q_f32(res + f))));
                for (; f < F; ++f) row[f] = silu1Fast(row[f] + b + res[f]);
            } else {
                for (; f + 3 < F; f += 4) vst1q_f32(row + f, silu4Neon(vaddq_f32(vld1q_f32(row + f), vb)));
                for (; f < F; ++f) row[f] = silu1Fast(row[f] + b);
            }
#else
            if (res) { for (int f = 0; f < F; ++f) row[f] = silu1Fast(row[f] + b + res[f]); }
            else     { for (int f = 0; f < F; ++f) row[f] = silu1Fast(row[f] + b); }
#endif
        }
    }

    static inline void packShiftedSlice(const float* __restrict__ in, float* __restrict__ dstSlice, int cIn, int F, int shift) {
        if (shift == 0) { std::memcpy(dstSlice, in, static_cast<size_t>(cIn * F) * sizeof(float)); return; }
        const int outStart = std::max(0, -shift), outEnd = std::min(F, F - shift), len = outEnd - outStart, inStart = outStart + shift, tailPad = F - outEnd;
        for (int c = 0; c < cIn; ++c) {
            const float* srcRow = in + static_cast<size_t>(c * F);
            float* dstRow = dstSlice + static_cast<size_t>(c * F);
            std::memset(dstRow, 0, static_cast<size_t>(outStart) * sizeof(float));
            std::memcpy(dstRow + outStart, srcRow + inStart, static_cast<size_t>(len) * sizeof(float));
            std::memset(dstRow + outEnd, 0, static_cast<size_t>(tailPad) * sizeof(float));
        }
    }

    void convFreq1D(const Layer& L, const float* in, float* out, int F, int dF, const float* residual) {
        const int half = (L.kF - 1) / 2, sliceElems = L.cIn * F, K = L.kF * L.cIn;
        for (int kf = 0; kf < L.kF; ++kf) packShiftedSlice(in, bufCol.data() + static_cast<size_t>(kf * sliceElems), L.cIn, F, (kf - half) * dF);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, L.cOut, F, K, 1.0f, L.wPacked.data(), K, bufCol.data(), F, 0.0f, out, F);
        applyBiasResSiLU(out, L.bias.data(), residual, L.cOut, F);
    }

    void causalTempBlock(int idx, const Layer& L, int dT, const float* in, float* out, const float* residual) {
        std::memcpy(writeRingHead(idx), in, static_cast<size_t>(tRingElems[static_cast<size_t>(idx)]) * sizeof(float));
        causalTempBlockRun(idx, L, dT, out, residual);
    }

    void causalTempBlockRun(int idx, const Layer& L, int dT, float* out, const float* residual) {
        const size_t iu = static_cast<size_t>(idx);
        const int inElems = tRingElems[iu], ringLen = tRingLen[iu], wPos = tWritePos[iu], halfF = (L.kF - 1) / 2, K = 3 * L.kF * L.cIn;
        const float* ringBase = tRing[iu].data();
        for (int kt = 0; kt < 3; ++kt) {
            const float* srcFrame = ringBase + static_cast<size_t>(((wPos - (2 - kt) * dT + ringLen) % ringLen) * inElems);
            for (int kf = 0; kf < L.kF; ++kf) packShiftedSlice(srcFrame, bufCol.data() + static_cast<size_t>((kt * L.kF + kf) * inElems), L.cIn, F_SEMI, kf - halfF);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, L.cOut, F_SEMI, K, 1.0f, L.wPacked.data(), K, bufCol.data(), F_SEMI, 0.0f, out, F_SEMI);
        applyBiasResSiLU(out, L.bias.data(), residual, L.cOut, F_SEMI);
        tWritePos[iu] = (wPos + 1) % ringLen;
    }

    static void conv1x1ToSingle(const Layer& L, const float* __restrict__ in, float* __restrict__ out, int F) {
        std::fill(out, out + F, L.bias[0]);
        cblas_sgemv(CblasRowMajor, CblasTrans, L.cIn, F, 1.0f, in, F, L.wPacked.data(), 1, 1.0f, out, 1);
    }

    bool loaded{false};
    int cFine{48}, cSemi{80}, cSkip{20}, numTBlocks{5}, pfRingPos{0};
    Layer inConv, fLocal, fOctave, fFifth, fastSkipProj, semiProj;
    std::array<Layer, 5> tBlocks;
    Layer sLocal, preFrameHead, onsetConv, onsetRefConv, onsetHead, offsetConv, offsetHead;
    Layer frameFuse, frameHead, fineFuse, fineHead, stringConv, stringFourth, stringThird, stringHead;
    Layer velConv, velHead, articConv, articHead, rlsConv, rlsHead, ageHead;
    std::vector<AxialAttnBlock> pitchAttnBlocks;
    CausalPitchGRU pitchGru;
    HexSlotSSM hexSlot;

    std::vector<float> fineFuseFineW, fineFuseSemiW, bufFineA, bufFineB, bufSemiA, bufSemiB, bufSkip, bufOffsetHidden;
    std::vector<float> bufFrameCat, bufFineSemiABC, bufStrideIn, bufCol, bufPreOnsetH, bufOnsetRefCat, bufOnsetXo;
    std::vector<float> bufStrHidden, bufStrHiddenB, bufStrLogits, bufVelCat, bufVelHidden;
    std::vector<float> bufArticCat, bufArticHidden, bufArticLogits, bufRlsHidden, bufRlsOut;
    std::array<std::array<float, F_SEMI>, 5> preFrameRing{};
    std::array<std::array<bool, 6>, F_SEMI> strOutReachMask{};
    std::array<std::vector<float>, MAX_T_RINGS> tRing;
    std::array<int, MAX_T_RINGS> tRingLen{}, tRingElems{}, tWritePos{};
};

}  // namespace fretmidi
